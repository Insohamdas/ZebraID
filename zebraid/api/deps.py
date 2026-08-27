"""
zebraid/api/deps.py
Dependency Injection and Shared Engine State for FastAPI endpoints.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from zebraid.config import settings
from zebraid.data.detector import SpeciesClassifier, ZebraDetector
from zebraid.data.transforms import eval_transforms
from zebraid.federation.federation_client import FederationClient
from zebraid.matching.index import ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder, build_embedder
from zebraid.models.zhash import ZHashEncoder
from zebraid.visualization.geo_map import GeoMigrationTracker
from zebraid.visualization.heatmaps import StripeHeatmapGenerator

logger = logging.getLogger("zebraid.engine")


class BiometricEngine:
    """
    Thread-safe biometric engine managing deep learning models,
    hash quantization, object detectors, and vector database indices.
    """

    def __init__(self) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.model: Optional[ZebraEmbedder] = None
        self.zhash_encoder: Optional[ZHashEncoder] = None
        self.detector: Optional[ZebraDetector] = None
        self.species_classifier: Optional[SpeciesClassifier] = None
        self.heatmap_generator: Optional[StripeHeatmapGenerator] = None
        self.geo_tracker: Optional[GeoMigrationTracker] = None
        self.registry: Optional[ZebraRegistry] = None
        self.federation_client: Optional[FederationClient] = None
        self.eval_transform = eval_transforms(384)
        self._is_initialized = False

    def initialize(self) -> None:
        """Initializes models and database connections with memory optimization."""
        if self._is_initialized:
            return

        import gc
        logger.info(f"Initializing Biometric Engine on {self.device}...")

        # Limit CPU threads to prevent memory explosion on cloud instances
        if self.device.type == "cpu":
            torch.set_num_threads(1)

        # 1. Registry & FAISS Vector Index
        self.registry = ZebraRegistry(
            db_path=str(settings.db_path),
            index_path=str(settings.index_path),
            code_size_bytes=32,
            confidence_threshold=settings.confirm_threshold,
            review_threshold=settings.review_threshold,
            top_k=15,
        )

        # 2. Zebra Detector & Species Classifier
        try:
            self.detector = ZebraDetector(confidence_threshold=settings.detector_confidence_threshold, device=self.device)
        except Exception as e:
            logger.warning(f"Could not load detector: {e}")
            self.detector = None

        try:
            self.species_classifier = SpeciesClassifier(device=self.device)
        except Exception as e:
            logger.warning(f"Could not load species classifier: {e}")
            self.species_classifier = None

        # 3. Visualization & Geo Trackers
        self.heatmap_generator = StripeHeatmapGenerator()
        self.geo_tracker = GeoMigrationTracker()

        # 4. Federation Client
        self.federation_client = FederationClient(
            requester_org_id="OrgA",
        )

        # 5. Z-Hash Encoder
        if settings.zhash_path.exists():
            try:
                self.zhash_encoder = ZHashEncoder.load(str(settings.zhash_path))
                logger.info(f"Loaded Z-Hash encoder ({self.zhash_encoder.size_bits}b, {self.zhash_encoder.backend})")
            except Exception as exc:
                logger.warning(f"Could not load fitted Z-Hash encoder ({exc}), using dynamic PCA")
                self.zhash_encoder = None
        else:
            self.zhash_encoder = None

        # 6. Deep Embedder Model
        ckpt_candidate = Path("models/zebraid_mega_seed43/best_model.pt")
        if not ckpt_candidate.exists():
            ckpt_candidate = settings.model_weights_path

        if ckpt_candidate.exists():
            try:
                self.model = ZebraEmbedder.load_from_checkpoint(ckpt_candidate).to(self.device)
                self.model.eval()
                logger.info(f"Loaded MegaDescriptor checkpoint from {ckpt_candidate}")
            except Exception as exc:
                logger.warning(f"Failed loading checkpoint {ckpt_candidate}: {exc}")
                self.model = None
        else:
            try:
                self.model = build_embedder(backbone_name="megadescriptor", device=self.device)
                self.model.eval()
                logger.info("MegaDescriptor backbone active")
            except Exception as exc:
                logger.warning(f"MegaDescriptor weights not found ({exc}), using CPU fallback backbone")
                self.model = None

        gc.collect()
        self._is_initialized = True

    def run_inference(self, pil_image: Image.Image) -> np.ndarray:
        """Extracts 512-dim L2-normalized embedding from image."""
        if not self._is_initialized:
            self.initialize()

        if self.model is not None:
            tensor = self.eval_transform(pil_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.model(tensor).cpu().numpy()[0]
            norm = np.linalg.norm(emb)
            return emb / (norm + 1e-8) if norm > 0 else emb

        # Fallback high-entropy spatial frequency embedding
        gray = np.array(pil_image.convert("L").resize((64, 64)), dtype=np.float32)
        dx = np.diff(gray, axis=1)
        dy = np.diff(gray, axis=0)
        grad_feat = np.concatenate([dx.mean(axis=0), dy.mean(axis=1)])
        if len(grad_feat) < 512:
            pad = np.zeros(512 - len(grad_feat), dtype=np.float32)
            grad_feat = np.concatenate([grad_feat, pad])
        else:
            grad_feat = grad_feat[:512]
        norm = np.linalg.norm(grad_feat)
        return (grad_feat / (norm + 1e-8)).astype(np.float32)

    def encode_zhash(self, embedding: np.ndarray) -> bytes:
        """Encodes 512-dim float embedding to 256-bit (32 bytes) Z-Hash."""
        if self.zhash_encoder is not None:
            return self.zhash_encoder.encode(embedding)
        sign_bits = (embedding[:256] > 0).astype(np.uint8)
        packed = np.packbits(sign_bits)
        if len(packed) < 32:
            packed = np.pad(packed, (0, 32 - len(packed)), mode="constant")
        return bytes(packed[:32])


# Engine singleton (lazy initialized via lifespan / dependency)
engine = BiometricEngine()


def get_engine() -> BiometricEngine:
    """FastAPI Dependency for accessing the BiometricEngine."""
    if not engine._is_initialized:
        engine.initialize()
    return engine
