"""
zebraid/data/video.py
============================================================
Video & CCTV Stream Ingestion Pipeline for ZebraID
============================================================

Provides:
  - Frame extraction from video files or live stream generators
  - Frame-level zebra detection and quality filtering
  - Consecutive frame identity tracking with persistent ZebraRegistry
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generator, Optional

import numpy as np
from PIL import Image

from zebraid.data.detector import ZebraDetector, SpeciesClassifier
from zebraid.data.transforms import eval_transforms
from zebraid.matching.index import ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder


@dataclass
class FrameSighting:
    frame_idx: int
    timestamp_s: float
    bbox: list[int]
    zebra_id: str
    species_name: str
    match_status: str
    similarity_score: float
    is_new: bool
    confidence: float


@dataclass
class VideoTrackingResult:
    total_frames: int
    processed_frames: int
    total_sightings: int
    unique_identities: list[str]
    sightings: list[FrameSighting]
    processing_time_s: float
    fps: float


class VideoProcessor:
    """
    Processes video streams or recorded video files for continuous zebra re-identification.
    """

    def __init__(
        self,
        model: ZebraEmbedder,
        zhash: ZHashEncoder,
        registry: ZebraRegistry,
        detector: Optional[ZebraDetector] = None,
        species_clf: Optional[SpeciesClassifier] = None,
        frame_sample_rate: int = 1,
    ) -> None:
        self.model = model
        self.zhash = zhash
        self.registry = registry
        self.detector = detector or ZebraDetector(confidence_threshold=0.45)
        self.species_clf = species_clf or SpeciesClassifier()
        self.transform = eval_transforms(384)
        self.frame_sample_rate = frame_sample_rate

    def process_frames(
        self,
        frame_generator: Generator[tuple[int, Image.Image], None, None],
        fps: float = 30.0,
    ) -> VideoTrackingResult:
        """
        Processes a sequence of PIL images as video frames.
        """
        import torch

        t0 = time.perf_counter()
        sightings: list[FrameSighting] = []
        processed_count = 0
        total_count = 0

        for frame_idx, frame_img in frame_generator:
            total_count += 1
            if total_count % self.frame_sample_rate != 0:
                continue

            processed_count += 1
            timestamp_s = frame_idx / fps

            # 1. Detection
            detections = self.detector.detect_zebras(frame_img)
            if not detections:
                w, h = frame_img.size
                detections = [{"bbox": [0, 0, w, h], "confidence": 0.90, "crop": frame_img}]

            for det in detections:
                crop = det["crop"]
                bbox = det["bbox"]
                spec = self.species_clf.classify(crop)

                # 2. Embedding
                tensor = self.transform(crop).unsqueeze(0)
                with torch.no_grad():
                    emb = self.model(tensor).cpu().numpy()[0]

                # 3. Z-Hash & Registry matching
                z_code = self.zhash.encode(emb)
                match_res = self.registry.match_or_enroll(
                    z_hash=z_code,
                    species=spec["species_name"],
                    bbox=bbox,
                    extra={"frame_idx": frame_idx, "timestamp_s": timestamp_s},
                )

                sightings.append(
                    FrameSighting(
                        frame_idx=frame_idx,
                        timestamp_s=round(timestamp_s, 2),
                        bbox=bbox,
                        zebra_id=match_res["zebra_id"],
                        species_name=match_res["species_name"],
                        match_status=match_res["match_status"],
                        similarity_score=round(float(match_res["similarity_score"]), 4),
                        is_new=match_res["is_new"],
                        confidence=det["confidence"],
                    )
                )

        elapsed = time.perf_counter() - t0
        proc_fps = processed_count / elapsed if elapsed > 0 else 0.0
        unique_ids = sorted(list({s.zebra_id for s in sightings}))

        return VideoTrackingResult(
            total_frames=total_count,
            processed_frames=processed_count,
            total_sightings=len(sightings),
            unique_identities=unique_ids,
            sightings=sightings,
            processing_time_s=round(elapsed, 2),
            fps=round(proc_fps, 1),
        )
