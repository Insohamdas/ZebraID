#!/usr/bin/env python3
"""
scripts/seed_demo_gallery.py
============================================================
ZebraID — Demo Gallery Seeding Script (Idempotent)
============================================================

Enrolls approved real zebra reference images into the persistent
ZebraRegistry (FAISS index + SQLite metadata store).

Usage:
    python scripts/seed_demo_gallery.py
    python scripts/seed_demo_gallery.py --clear  # start fresh
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ZEBRAID_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from PIL import Image

from zebraid.matching.index import ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder
from zebraid.data.transforms import eval_transforms

CKPT_PATH = Path("models/zebraid_mega_seed43/best_model.pt")
ZHASH_PATH = Path("checkpoints/zhash_256b.pkl")
REG_DB = Path("checkpoints/registry.db")
REG_INDEX = Path("checkpoints/registry.index")
GALLERY_DIR = Path("demo_data/gallery")


def seed_demo_gallery(clear: bool = False) -> None:
    print("\n" + "=" * 60)
    print("  ZebraID — Seeding Persistent Demo Registry")
    print("=" * 60)

    # 1. Load Registry
    registry = ZebraRegistry(
        db_path=REG_DB,
        index_path=REG_INDEX,
        code_size_bytes=32,
        confidence_threshold=0.75,
        top_k=5,
    )

    if clear:
        print("  [Action] Clearing existing registry...")
        registry.clear()

    # 2. Check if already seeded
    existing_zebras = registry.get_all_zebras()
    existing_names = {z["individual_name"] for z in existing_zebras}
    print(f"  Existing enrolled identities: {len(existing_zebras)}")

    # 3. Load Model and ZHash
    print("  Loading MegaDescriptor model and ZHash encoder...")
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {CKPT_PATH}")
    if not ZHASH_PATH.exists():
        raise FileNotFoundError(f"ZHash encoder not found at: {ZHASH_PATH}")

    model = ZebraEmbedder.load_from_checkpoint(CKPT_PATH)
    model.eval()
    zhash = ZHashEncoder.load(str(ZHASH_PATH))
    transform = eval_transforms(384)

    # 4. Read Gallery Images
    if not GALLERY_DIR.exists():
        raise FileNotFoundError(f"Gallery directory not found at: {GALLERY_DIR}")

    zebra_dirs = sorted([d for d in GALLERY_DIR.iterdir() if d.is_dir() and d.name.startswith("ZEBRA_")])
    print(f"  Found {len(zebra_dirs)} gallery identity directories in {GALLERY_DIR}/\n")

    enrolled_count = 0
    t0 = time.perf_counter()

    for idx, z_dir in enumerate(zebra_dirs):
        zebra_name = z_dir.name
        img_files = sorted(list(z_dir.glob("*.jpg")) + list(z_dir.glob("*.png")))
        if not img_files:
            continue

        ref_img_path = img_files[0]

        # Check idempotency
        if zebra_name in existing_names:
            print(f"  [Skip] {zebra_name} already enrolled in registry.")
            continue

        # Inference
        img = Image.open(ref_img_path).convert("RGB")
        tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            emb = model(tensor).cpu().numpy()[0]
        
        # ZHash
        z_code = zhash.encode(emb)

        # Assigned ID: ZEB-0001, ZEB-0002...
        assigned_id = f"ZEB-{len(registry)+1:04d}"

        # Enroll in registry
        enrolled_id = registry.enroll(
            z_hash=z_code,
            zebra_id=assigned_id,
            individual_name=zebra_name,
            species="Plains Zebra",
            reference_image_path=str(ref_img_path),
            extra={"source": "demo_gallery", "original_image": str(ref_img_path.name)},
        )

        print(f"  [Enrolled] {enrolled_id} → {zebra_name} (from {ref_img_path.name})")
        enrolled_count += 1

    total_time = (time.perf_counter() - t0) * 1000

    print("\n" + "-" * 60)
    print("ZebraID Demo Gallery Summary")
    print("-" * 60)
    print(f"  Loaded identities:     {len(zebra_dirs)}")
    print(f"  New embeddings added:  {enrolled_count}")
    print(f"  Total FAISS entries:   {len(registry)}")
    print(f"  Total Registry rows:   {len(registry)}")
    print(f"  DB path:               {REG_DB}")
    print(f"  Index path:            {REG_INDEX}")
    print(f"  Elapsed time:          {total_time:.1f} ms")
    print("-" * 60)

    # Print table
    zebras = registry.get_all_zebras()
    for z in zebras:
        print(f"  {z['zebra_id']} → {z['individual_name']} (species: {z['species']}, sightings: {z['observation_count']})")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed ZebraID demo gallery.")
    parser.add_argument("--clear", action="store_true", help="Clear existing registry before seeding.")
    args = parser.parse_args()
    seed_demo_gallery(clear=args.clear)
