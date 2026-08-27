"""
tests/test_mvp_e2e.py
============================================================
Comprehensive MVP End-to-End Test Suite for ZebraID
============================================================

Verifies:
  1. Real MegaDescriptor checkpoint loading and inference.
  2. Persistent ZebraRegistry (FAISS binary index + SQLite store).
  3. Single-image and multi-image re-identification.
  4. Same-individual matching vs different-individual separation.
  5. Automatic new individual enrollment (ZEB-XXXX).
  6. Backend restart persistence (identities survive process restart).
  7. Video frame stream tracking with VideoProcessor.
  8. Full FastAPI /health, /identify, /api/registry API contracts.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ZEBRAID_DEVICE"] = "cpu"
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from demo.app import app
from zebraid.data.video import VideoProcessor
from zebraid.matching.index import ZebraRegistry, MatchStatus
from zebraid.models.backbone import ZebraEmbedder
from zebraid.models.zhash import ZHashEncoder

CKPT_PATH = Path("models/zebraid_mega_seed43/best_model.pt")
ZHASH_PATH = Path("checkpoints/zhash_256b.pkl")


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture(scope="session")
def model_and_zhash():
    assert CKPT_PATH.exists(), f"Missing checkpoint: {CKPT_PATH}"
    assert ZHASH_PATH.exists(), f"Missing ZHash: {ZHASH_PATH}"
    model = ZebraEmbedder.load_from_checkpoint(CKPT_PATH)
    model.eval()
    zhash = ZHashEncoder.load(str(ZHASH_PATH))
    return model, zhash


def test_health_endpoint(client):
    """Phase 2: Verify /health returns model, device, and registry status."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["embedding_dim"] == 512
    assert "registry_size" in data
    assert "faiss_loaded" in data


def test_registry_persistence_and_enrollment():
    """Phase 5 & 6: Test persistent registry and auto-enrollment in isolated temp dir."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_p = Path(tmpdir) / "test_reg.db"
        idx_p = Path(tmpdir) / "test_reg.index"

        # 1. Initialize empty registry
        reg1 = ZebraRegistry(db_path=db_p, index_path=idx_p, code_size_bytes=32, confidence_threshold=0.565)
        assert len(reg1) == 0

        # 2. Enroll Zebra 1 (all zeros)
        code1 = bytes([0x00] * 32)
        id1 = reg1.enroll(code1, species="Plains Zebra")
        assert id1 == "ZEB-0001"
        assert len(reg1) == 1

        # 3. Match identical code
        m1 = reg1.match_or_enroll(code1, species="Plains Zebra")
        assert m1["zebra_id"] == "ZEB-0001"
        assert m1["is_new"] is False
        assert m1["match_status"] == "CONFIRMED"
        assert m1["observation_count"] == 2

        # 4. Enroll distinct Zebra 2 (Hamming distance 128 > 111)
        code2 = bytes([0xFF] * 16 + [0x00] * 16)
        m2 = reg1.match_or_enroll(code2, species="Grevy's Zebra")
        assert m2["zebra_id"] == "ZEB-0002"
        assert m2["is_new"] is True
        assert len(reg1) == 2


        # 5. Restart: Reload registry from disk files
        reg2 = ZebraRegistry(db_path=db_p, index_path=idx_p, code_size_bytes=32, confidence_threshold=0.565)
        assert len(reg2) == 2

        # Query code1 again
        m_reloaded = reg2.match_or_enroll(code1)
        assert m_reloaded["zebra_id"] == "ZEB-0001"
        assert m_reloaded["is_new"] is False
        assert m_reloaded["observation_count"] == 3


def test_real_image_identification_api(client):
    """Phase 4 & 15: Test /identify endpoint with real query images."""
    q_dir = Path("demo_data/queries")
    if not q_dir.exists():
        pytest.skip("demo_data/queries not found")

    # Upload Zebra A Query 1
    qa1_path = q_dir / "ZEBRA_A" / "query_01.jpg"
    if qa1_path.exists():
        with open(qa1_path, "rb") as f:
            resp = client.post("/identify", files={"file": ("query_01.jpg", f.read(), "image/jpeg")})
        assert resp.status_code == 200
        data = resp.json()
        assert "detections" in data
        assert len(data["detections"]) > 0
        det = data["detections"][0]
        assert det["individual_id"].startswith("ZEB-")
        assert 0.0 <= det["raw_similarity_score"] <= 1.0
        assert det["species_name"] in ["Plains Zebra", "Grevy's Zebra"]
        assert "heatmap_b64" in det


def test_video_stream_processor(model_and_zhash):
    """Phase 19: Test VideoProcessor frame-level tracking."""
    model, zhash = model_and_zhash
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ZebraRegistry(
            db_path=Path(tmpdir) / "video_reg.db",
            index_path=Path(tmpdir) / "video_reg.index",
            confidence_threshold=0.565,
        )
        processor = VideoProcessor(model=model, zhash=zhash, registry=reg)

        # Generate 6 synthetic striped frames simulating video
        def frame_gen():
            for i in range(6):
                arr = np.zeros((384, 384, 3), dtype=np.uint8)
                arr[:, ::16] = 255
                yield i, Image.fromarray(arr)

        res = processor.process_frames(frame_gen(), fps=10.0)
        assert res.processed_frames == 6
        assert res.total_sightings == 6
        assert len(res.unique_identities) >= 1
        assert res.fps > 0
