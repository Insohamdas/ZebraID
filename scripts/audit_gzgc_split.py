"""Summarize a GZGC split and optionally export its reproducible manifest."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

from zebraid.data.splits import gzgc_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        default=Path("data/gzgc.coco/annotations/instances_train2020.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--min-images", type=int, default=2)
    parser.add_argument("--source-photo-disjoint", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    splits, _ = gzgc_split(
        args.annotations, args.seed, args.train_ratio, args.val_ratio, args.min_images,
        args.source_photo_disjoint,
    )
    counts = {}
    photos = {}
    manifest = []
    for split, identities in splits.items():
        photos[split] = set()
        for identity, rows in identities.items():
            for row in rows:
                photos[split].add(row["file_name"])
                manifest.append((split, identity, row["ann_id"], row["image_id"], row["file_name"]))
        counts[split] = {
            "identities": len(identities),
            "annotations": sum(len(rows) for rows in identities.values()),
            "source_photos": len(photos[split]),
        }
    overlap = {f"{a}_{b}": len(photos[a] & photos[b]) for a, b in combinations(splits, 2)}
    print(json.dumps({"splits": counts, "shared_source_photos": overlap}, indent=2))

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("split", "identity", "annotation_id", "source_image_id", "file_name"))
            writer.writerows(manifest)


if __name__ == "__main__":
    main()
