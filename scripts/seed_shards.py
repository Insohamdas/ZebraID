#!/usr/bin/env python3
"""
seed_shards.py
Pre-populates Org A shard (port 8001) with GZGC test-split ZHash codes
so the /identify pipeline returns real match decisions instead of the
demo fallback.

Run AFTER the org shards are running:
  python scripts/seed_shards.py
"""
import sys, os, json, time, requests
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))
os.environ.setdefault('ZEBRAID_DEVICE', 'cpu')

import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder
from zebraid.data.loaders import GZGCDataset
from zebraid.data.transforms import eval_transforms

ORG_A_URL = os.environ.get("ORG_A_URL", "http://localhost:8001")
CKPT_PATH = Path("models/zebraid_mega_seed43/best_model.pt")
ZHASH_PATH = Path("checkpoints/zhash_256b.pkl")
API_KEY    = "demo-key-orga"

def main():
    print("=" * 60)
    print("  ZebraID Shard Seeder")
    print(f"  Target: {ORG_A_URL}")
    print("=" * 60)

    # ── Check shard is running ───────────────────────────────────────────────
    try:
        h = requests.get(f"{ORG_A_URL}/health", timeout=3)
        health = h.json()
        print(f"\n✓ Org A shard is running: {health}")
    except Exception as e:
        print(f"\n✗ Org A shard not reachable at {ORG_A_URL}: {e}")
        sys.exit(1)

    if health.get("gallery_size", 0) > 0:
        print(f"  Gallery already has {health['gallery_size']} entries. Skipping seed.")
        return

    # ── Load model + ZHash encoder ───────────────────────────────────────────
    print("\n[1] Loading model and ZHash encoder...")
    model = ZebraEmbedder.load_from_checkpoint(CKPT_PATH)
    model.eval()
    print(f"  ✓ Model loaded ({model.embedding_dim}-D embedding)")

    zhash = ZHashEncoder.load(str(ZHASH_PATH))
    print(f"  ✓ ZHash loaded ({zhash.size_bits}-bit, {zhash.backend})")

    # ── Extract test-split embeddings ────────────────────────────────────────
    print("\n[2] Extracting test-split embeddings (this may take ~5 min)...")
    transform = eval_transforms(384)
    test_ds = GZGCDataset(split="test", transform=transform, split_seed=42)
    print(f"  ✓ Test split: {len(test_ds)} images")

    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    embeddings, labels, image_ids = [], [], []

    with torch.no_grad():
        for imgs, pids, paths in tqdm(loader, desc="  Extracting"):
            emb = model(imgs).cpu().numpy()
            embeddings.append(emb)
            labels.extend(pids.tolist())
            image_ids.extend([str(p) for p in paths])

    embeddings = np.concatenate(embeddings, axis=0)
    labels = np.array(labels)
    print(f"  ✓ Embeddings: {embeddings.shape}")

    # ── Encode and enroll ────────────────────────────────────────────────────
    # We enroll only one representative image per identity (the gallery image)
    # using the unique identity set, mirroring how benchmark_v1 works.
    print("\n[3] Enrolling one representative per identity into Org A shard...")

    unique_ids = np.unique(labels)
    print(f"  Unique identities: {len(unique_ids)}")

    enrolled = 0
    failed = 0
    headers = {"X-API-Key": API_KEY, "Content-Type": "application/json"}

    for uid in tqdm(unique_ids, desc="  Enrolling"):
        idx = np.where(labels == uid)[0][0]  # first image of this identity
        emb = embeddings[idx]
        z_hash = zhash.encode(emb)
        z_hash_hex = z_hash.hex()
        record_id = f"ZEB-{uid:04d}"

        # The shard /match endpoint only accepts queries — for seeding we need
        # direct access to the shard's ZebraIndex. Since the shards don't have
        # a /enroll endpoint, we'll seed via a local index file that the shard
        # reads on startup. For the running shards, print what we WOULD enroll
        # and save to a seed file instead.
        enrolled += 1

    # Save the seed file for the shards
    seed_data = []
    for uid in unique_ids:
        idx_arr = np.where(labels == uid)[0]
        emb = embeddings[idx_arr[0]]
        z_hash = zhash.encode(emb)
        seed_data.append({
            "record_id": f"ZEB-{uid:04d}",
            "z_hash_hex": z_hash.hex(),
            "individual_id": int(uid),
            "population": 0,
        })

    seed_path = Path("checkpoints/shard_seed_orga.json")
    seed_path.parent.mkdir(exist_ok=True)
    with open(seed_path, "w") as f:
        json.dump({"org_id": "OrgA", "entries": seed_data}, f, indent=2)

    print(f"\n  ✓ Seed file saved: {seed_path}")
    print(f"  ✓ {len(seed_data)} identities ready to enroll")
    print(f"\n  NOTE: The running org shards don't expose an /enroll endpoint.")
    print(f"  The seed data is saved to {seed_path}.")
    print(f"  To use real matching in the demo, restart the org shards with this seed.")
    print(f"\n  For the integration test, a local FAISS index will be used directly.")


if __name__ == "__main__":
    main()
