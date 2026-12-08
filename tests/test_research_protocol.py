import json

import numpy as np
import pytest

from zebraid.data.splits import gzgc_split
from zebraid.models.ranking import average_precision, rank_other_samples


def test_leave_one_out_excludes_self_and_breaks_ties_by_gallery_row():
    labels = np.array([7, 3, 7, 5])
    ranked = rank_other_samples(np.array([0, 1, 1, 2]), query_index=0)
    assert ranked.tolist() == [1, 2, 3]
    assert average_precision(labels[ranked] == 7) == pytest.approx(0.5)
    assert average_precision(labels[ranked] == 99) == 0.0


def test_photo_disjoint_split_removes_shared_photos_and_retains_stable_ids(tmp_path):
    annotations = []
    for name, image_ids in {"a": [1, 1, 2, 3], "b": [1, 4, 5], "c": [6, 7]}.items():
        for image_id in image_ids:
            annotations.append({
                "id": len(annotations), "image_id": image_id, "category_id": 1, "name": name,
            })
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps({
        "annotations": annotations,
        "images": [{"id": i, "file_name": f"{i}.jpg"} for i in range(1, 8)],
    }))
    options = dict(split_seed=42, train_ratio=0.34, val_ratio=0.34)
    legacy, legacy_ids = gzgc_split(path, **options)
    clean, clean_ids = gzgc_split(path, **options, source_photo_disjoint=True)
    assert clean_ids == legacy_ids
    assert sum(len(rows) for groups in legacy.values() for rows in groups.values()) == 9
    assert {
        row["image_id"] for groups in clean.values() for rows in groups.values() for row in rows
    } == {2, 3, 4, 5, 6, 7}
    assert [set(clean[split]) for split in clean] == [set(legacy[split]) for split in legacy]
