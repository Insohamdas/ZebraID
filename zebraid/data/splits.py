"""Reproducible identity and source-photo splits for GZGC."""

from collections import defaultdict
import json
from pathlib import Path
import random

GZGC_CATEGORY_ID_ZEBRA = 1


def gzgc_split(ann_file, split_seed=42, train_ratio=0.70, val_ratio=0.15,
               min_images=2, source_photo_disjoint=False):
    """Return the split rows and stable ID names from the GZGC COCO annotations."""
    with Path(ann_file).open() as handle:
        coco = json.load(handle)
    filenames = {image["id"]: image["file_name"] for image in coco["images"]}
    samples = defaultdict(list)
    for ann in coco["annotations"]:
        image_id = ann["image_id"]
        if ann.get("category_id") == GZGC_CATEGORY_ID_ZEBRA and image_id in filenames:
            samples[ann["name"]].append({
                "image_id": image_id,
                "file_name": filenames[image_id],
                "bbox": ann.get("bbox"),
                "viewpoint": ann.get("viewpoint", ""),
                "ann_id": ann["id"],
            })

    names = sorted(name for name, rows in samples.items() if len(rows) >= min_images)
    shuffled = names.copy()
    random.Random(split_seed).shuffle(shuffled)
    train_end = int(len(names) * train_ratio)
    val_end = train_end + int(len(names) * val_ratio)
    splits = {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }

    if source_photo_disjoint:
        photo_splits = defaultdict(set)
        for split, identities in splits.items():
            for name in identities:
                for row in samples[name]:
                    photo_splits[row["file_name"]].add(split)
        for name in names:
            # Keep one crop per source photo for each identity.
            unique_photos = {}
            for row in samples[name]:
                photo = row["file_name"]
                if len(photo_splits[photo]) == 1:
                    unique_photos.setdefault(photo, row)
            samples[name] = list(unique_photos.values())

    return {
        split: {name: samples[name] for name in identities if len(samples[name]) >= min_images}
        for split, identities in splits.items()
    }, names


def dataset_split_options(config):
    """Shared dataset options for training and held-out evaluation."""
    dataset = config.get("datasets", {})
    data = config.get("data", {})
    return {
        "train_ratio": dataset.get("train_ratio", 0.70),
        "val_ratio": dataset.get("val_ratio", 0.15),
        "source_photo_disjoint": data.get("source_photo_disjoint", False),
    }
