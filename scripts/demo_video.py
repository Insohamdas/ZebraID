#!/usr/bin/env python3
"""
scripts/demo_video.py
============================================================
ZebraID — Recorded Video & Stream Re-Identification Demo
============================================================

Simulates or processes video frames to demonstrate continuous
identity tracking across consecutive video frames.

Usage:
    python scripts/demo_video.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ZEBRAID_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image

from zebraid.data.video import VideoProcessor
from zebraid.matching.index import ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder

CKPT_PATH = Path("models/zebraid_mega_seed43/best_model.pt")
ZHASH_PATH = Path("checkpoints/zhash_256b.pkl")
REG_DB = Path("checkpoints/registry.db")
REG_INDEX = Path("checkpoints/registry.index")


def generate_simulated_video_stream():
    """
    Generates simulated consecutive video frames from real query images.
    Sequence:
      Frames 0-9:   Zebra A moving across the camera field (query_01, query_02, query_03)
      Frames 10-19: Zebra B entering field (query_01, query_02, query_03)
    """
    q_dir = Path("demo_data/queries")
    seq_a = sorted(list((q_dir / "ZEBRA_A").glob("*.jpg")))
    seq_b = sorted(list((q_dir / "ZEBRA_B").glob("*.jpg")))

    frames = []
    # Zebra A sequence: 10 frames
    for i in range(10):
        img_p = seq_a[i % len(seq_a)]
        img = Image.open(img_p).convert("RGB")
        frames.append((i, img))

    # Zebra B sequence: 10 frames
    for i in range(10):
        img_p = seq_b[i % len(seq_b)]
        img = Image.open(img_p).convert("RGB")
        frames.append((10 + i, img))

    for frame_idx, img in frames:
        yield frame_idx, img


def main():
    print("\n" + "=" * 70)
    print("  ZebraID Recorded Video & Stream Re-Identification Demo")
    print("=" * 70)

    model = ZebraEmbedder.load_from_checkpoint(CKPT_PATH)
    model.eval()
    zhash = ZHashEncoder.load(str(ZHASH_PATH))
    registry = ZebraRegistry(
        db_path=REG_DB,
        index_path=REG_INDEX,
        code_size_bytes=32,
        confidence_threshold=0.565,
        top_k=5,
    )

    processor = VideoProcessor(
        model=model,
        zhash=zhash,
        registry=registry,
        frame_sample_rate=1,
    )

    print(f"  Loaded registry with {len(registry)} existing enrolled identities.")
    print("  Processing 20-frame video sequence (Zebra A followed by Zebra B)...\n")

    result = processor.process_frames(generate_simulated_video_stream(), fps=10.0)

    print("-" * 70)
    print("  Frame | Timestamp | Detected ZebraID | Species       | Score  | Status")
    print("-" * 70)
    for s in result.sightings:
        print(f"  {s.frame_idx:5d} | {s.timestamp_s:8.1f}s | {s.zebra_id:16s} | {s.species_name:13s} | {s.similarity_score:.4f} | {s.match_status}")

    print("-" * 70)
    print(f"  Total frames processed: {result.processed_frames}")
    print(f"  Total sightings:        {result.total_sightings}")
    print(f"  Unique identities seen: {result.unique_identities}")
    print(f"  Total processing time:  {result.processing_time_s:.2f}s ({result.fps} FPS on CPU)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
