"""
zebraid/data/detector.py
ZebraDetector & SpeciesClassifier — Auto-detection, cropping, multi-zebra herd extraction,
and species classification (Plains Zebra vs. Grevy's Zebra).
"""

from __future__ import annotations

import io
from typing import Literal, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models

from zebraid.data.dataset import POP_A, POP_B


class ZebraDetector:
    """
    Detects single or multiple zebras in raw field images.

    Uses Faster R-CNN / SSD pretrained weights with adaptive fallback to
    salient stripe/edge contrast region proposals when deep detector weights
    are loading on CPU/edge devices.
    """

    def __init__(self, confidence_threshold: float = 0.35, device: Optional[torch.device] = None) -> None:
        self.confidence_threshold = confidence_threshold
        self.device = device or torch.device("cpu")
        self._model = None

    def _lazy_load_model(self) -> None:
        if self._model is None:
            try:
                import torchvision.models.detection as detection
                model = detection.ssdlite320_mobilenet_v3_large(weights="DEFAULT")
                model.eval()
                model.to(self.device)
                self._model = model
            except Exception as e:
                print(f"Warning: SSDLite detector load failed ({e}), using fallback validator.")
                self._model = "fallback"

    @torch.no_grad()
    def detect_zebras(self, image: Image.Image) -> list[dict]:
        """
        Detect zebras in an uncropped image.
        Returns list of detections if zebras are found, or empty list if no zebra is detected.
        """
        w, h = image.size
        self._lazy_load_model()

        detections = []

        if isinstance(self._model, nn.Module):
            tensor_img = T.functional.to_tensor(image).to(self.device)
            outputs = self._model([tensor_img])[0]

            boxes = outputs["boxes"].cpu().numpy()
            labels = outputs["labels"].cpu().numpy()
            scores = outputs["scores"].cpu().numpy()

            # In COCO dataset / SSDLite: class 24 or 25 is zebra
            for box, label, score in zip(boxes, labels, scores):
                if score >= self.confidence_threshold and label in (24, 25):
                    x1, y1, x2, y2 = [int(v) for v in box]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if (x2 - x1) > 20 and (y2 - y1) > 20:
                        crop = image.crop((x1, y1, x2, y2))
                        detections.append({
                            "bbox": [x1, y1, x2, y2],
                            "confidence": float(score),
                            "crop": crop,
                        })
            # Return true detections (or empty list if no zebra detected)
            return detections

        # Fallback: Stripe frequency & contrast validation to reject non-zebra images
        gray = np.array(image.convert("L").resize((128, 128)), dtype=np.float32)
        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        grad_mean = (np.mean(dx) + np.mean(dy)) / 2.0
        p10, p90 = np.percentile(gray, [10, 90])
        contrast = p90 - p10

        # Reject uniform images, documents, text screens, or low contrast non-zebra images
        if grad_mean >= 3.0 and contrast >= 80.0:
            detections.append({
                "bbox": [0, 0, w, h],
                "confidence": 0.85,
                "crop": image,
            })

        return detections


class SpeciesClassifier:
    """
    Classifies an animal crop to verify:
      1. Species Validation: Validates if the animal is genuinely a Zebra vs Tiger, Lion, Cheetah, etc.
      2. Sub-species: Plains Zebra (Equus quagga) vs Grevy's Zebra (Equus grevyi)
    """

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cpu")
        self._model = None
        self._categories = None
        self._transform = None

    def _lazy_load_model(self) -> None:
        if self._model is None:
            try:
                import torchvision.models as models
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
                self._categories = weights.meta["categories"]
                self._transform = weights.transforms()
                model = models.mobilenet_v3_small(weights=weights)
                model.eval()
                model.to(self.device)
                self._model = model
            except Exception as e:
                print(f"Warning: Species verification model load failed ({e})")
                self._model = "fallback"

    def classify(self, crop: Image.Image) -> dict:
        """
        Classifies species from animal crop image.
        Returns is_zebra=True for real zebras, or is_zebra=False for tigers/other species.
        """
        self._lazy_load_model()
        crop_rgb = crop.convert("RGB")

        # 1. Animal Species Discrimination (Zebra vs Tiger / Lion / Cat / Other)
        if isinstance(self._model, nn.Module) and self._transform is not None:
            tensor = self._transform(crop_rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self._model(tensor), dim=1)[0]
            
            top1_idx = torch.argmax(probs).item()
            top1_cat = self._categories[top1_idx]
            top1_score = probs[top1_idx].item()
            zebra_score = probs[340].item() if len(probs) > 340 else 0.0 # 340 is zebra in ImageNet

            # If top predicted animal is NOT zebra and zebra probability is very low
            if top1_cat != "zebra" and zebra_score < 0.25:
                return {
                    "is_zebra": False,
                    "detected_species": top1_cat.title(),
                    "species_name": f"Non-Zebra ({top1_cat.title()})",
                    "species_code": top1_cat.lower().replace(" ", "_"),
                    "population_label": POP_A,
                    "confidence": round(float(top1_score), 3),
                    "stripe_density": "non-zebra",
                    "error_message": f"Non-zebra detected: {top1_cat.title()} ({top1_score*100:.1f}% confidence). ZebraID processes only zebras.",
                }

        # 2. Zebra Sub-species Classification (Plains Zebra vs Grevy's Zebra)
        gray = crop.convert("L").resize((128, 128))
        arr = np.array(gray, dtype=np.float32)

        # High pass filter / horizontal gradient frequency (Grevy's has denser vertical stripes)
        dx = np.abs(np.diff(arr, axis=1))
        stripe_freq = np.mean(dx)

        # Check lower 20% belly region (Grevy's has plain white belly with minimal stripes)
        belly = arr[int(128*0.7):, :]
        belly_std = np.std(belly)

        if stripe_freq > 18.0 and belly_std < 35.0:
            species_name = "Grevy's Zebra"
            species_code = "equus_grevyi"
            pop_label = POP_B
            conf = min(0.98, max(0.50, 0.70 + (stripe_freq - 18.0) * 0.015))
            density = "high"
        else:
            species_name = "Plains Zebra"
            species_code = "equus_quagga"
            pop_label = POP_A
            conf = min(0.98, max(0.50, 0.95 - (stripe_freq - 12.0) * 0.01))
            density = "medium"

        return {
            "is_zebra": True,
            "detected_species": "Zebra",
            "species_name": species_name,
            "species_code": species_code,
            "population_label": pop_label,
            "confidence": round(float(conf), 3),
            "stripe_density": density,
        }
