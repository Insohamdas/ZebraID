"""
tests/test_model_integration.py
Comprehensive integration test suite for the trained MegaDescriptor seed-43 model.

Covers tests A through L:
  A. Model file exists
  B. Model loads with strict state_dict matching
  C. Model fails cleanly if missing
  D. Correct device selection
  E. Correct input preprocessing
  F. Correct embedding dimension (512)
  G. Embedding normalization (L2 norm == 1.0)
  H. FAISS dimension compatibility
  I. Single-image inference
  J. Matching
  K. API /health and /identify endpoints
  L. Registry persistence
"""

import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from zebraid.data.transforms import eval_transforms
from zebraid.matching.index import MatchStatus, ZebraIndex
from zebraid.models.backbone import ZebraEmbedder, get_default_device
from zebraid.models.zhash import ZHashEncoder

MODEL_PATH = "models/zebraid_mega_seed43/best_model.pt"
SAMPLE_IMAGE_PATH = "assets/media/hero_biometric_scan.jpg"


# ── Test A: Model file exists ──────────────────────────────────────────────────
def test_a_model_file_exists():
    """Verify that the trained seed-43 model checkpoint exists at the organized path."""
    p = Path(MODEL_PATH)
    assert p.exists(), f"Model checkpoint missing at {MODEL_PATH}"
    assert p.stat().st_size > 100_000_000, "Checkpoint file size is suspiciously small"


# ── Test B: Model loads with strict state_dict matching ──────────────────────
def test_b_model_loads_strict():
    """Verify that the model architecture exactly matches the checkpoint weights."""
    model = ZebraEmbedder.load_from_checkpoint(MODEL_PATH, device=torch.device("cpu"))
    assert isinstance(model, ZebraEmbedder)
    assert model.embedding_dim == 512
    assert model.backbone_name == "megadescriptor"


# ── Test C: Model fails cleanly if missing ───────────────────────────────────
def test_c_model_fails_cleanly_if_missing():
    """Verify that attempting to load a non-existent checkpoint raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        ZebraEmbedder.load_from_checkpoint("models/non_existent/model.pt")


# ── Test D: Correct device selection ─────────────────────────────────────────
def test_d_device_selection():
    """Verify get_default_device respects ZEBRAID_DEVICE environment variable."""
    old_val = os.environ.get("ZEBRAID_DEVICE")
    try:
        os.environ["ZEBRAID_DEVICE"] = "cpu"
        dev = get_default_device()
        assert dev == torch.device("cpu")
    finally:
        if old_val is not None:
            os.environ["ZEBRAID_DEVICE"] = old_val
        else:
            os.environ.pop("ZEBRAID_DEVICE", None)


# ── Test E: Correct input preprocessing ──────────────────────────────────────
def test_e_input_preprocessing():
    """Verify that eval_transforms produces a (3, 384, 384) float32 tensor."""
    t = eval_transforms(384)
    img = Image.new("RGB", (640, 480), color=(128, 128, 128))
    tensor = t(img)
    assert tensor.shape == (3, 384, 384)
    assert tensor.dtype == torch.float32


# ── Test F & G: Embedding dimension and L2 normalization ─────────────────────
def test_f_and_g_embedding_dimension_and_normalization():
    """Verify that model output has shape (B, 512) and unit L2 norm."""
    model = ZebraEmbedder.load_from_checkpoint(MODEL_PATH, device=torch.device("cpu"))
    dummy_input = torch.randn(2, 3, 384, 384)
    with torch.no_grad():
        embeddings = model(dummy_input)

    assert embeddings.shape == (2, 512)
    norms = torch.norm(embeddings, p=2, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)


# ── Test H: FAISS dimension compatibility ────────────────────────────────────
def test_h_faiss_dimension_compatibility():
    """Verify that Z-Hash encoder and FAISS index are bit-compatible (256-bit / 32 bytes)."""
    # 512-dim embedding -> 256-bit Z-Hash (32 bytes)
    mock_embeddings = np.random.randn(20, 512).astype(np.float32)
    mock_embeddings /= np.linalg.norm(mock_embeddings, axis=1, keepdims=True)

    encoder = ZHashEncoder(size_bits=256, backend="pca_binarize")
    encoder.fit(mock_embeddings)

    code = encoder.encode(mock_embeddings[0])
    assert len(code) == 32  # 256 bits = 32 bytes

    index = ZebraIndex(code_size_bytes=32, index_type="flat_l2", db_path=":memory:")
    fid = index.add(code, record_id="ZEBRA-001", individual_id=1, population=0)
    assert fid == 0
    assert len(index) == 1


# ── Test I: Single-image inference ───────────────────────────────────────────
def test_i_single_image_inference():
    """Verify single-image inference produces deterministic 512-d embedding."""
    if not Path(SAMPLE_IMAGE_PATH).exists():
        pytest.skip(f"Sample image {SAMPLE_IMAGE_PATH} not found")

    model = ZebraEmbedder.load_from_checkpoint(MODEL_PATH, device=torch.device("cpu"))
    t = eval_transforms(384)
    img = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    tensor = t(img).unsqueeze(0)

    with torch.no_grad():
        emb1 = model(tensor).cpu().numpy()[0]
        emb2 = model(tensor).cpu().numpy()[0]

    assert emb1.shape == (512,)
    assert np.allclose(emb1, emb2, atol=1e-6)
    assert np.isclose(np.linalg.norm(emb1), 1.0, atol=1e-5)


# ── Test J: Matching logic ───────────────────────────────────────────────────
def test_j_matching_logic():
    """Verify exact match returns CONFIRMED status and near 1.0 similarity."""
    mock_embeddings = np.random.randn(10, 512).astype(np.float32)
    mock_embeddings /= np.linalg.norm(mock_embeddings, axis=1, keepdims=True)

    encoder = ZHashEncoder(size_bits=256, backend="pca_binarize")
    encoder.fit(mock_embeddings)

    index = ZebraIndex(code_size_bytes=32, confidence_threshold=0.75, db_path=":memory:")
    code_target = encoder.encode(mock_embeddings[0])
    index.add(code_target, record_id="INDIV_TARGET", individual_id=42, population=0)

    # Search with identical code
    result = index.search(code_target)
    assert result.status == MatchStatus.CONFIRMED
    assert len(result.top_k) >= 1
    assert result.top_k[0]["record_id"] == "INDIV_TARGET"
    assert result.top_k[0]["score"] == 1.0


# ── Test K: API endpoints (/health and /identify) ─────────────────────────────
@pytest.mark.asyncio
async def test_k_api_endpoints():
    """Verify /health and /identify endpoints return expected schema."""
    import demo.app as demo_app

    # 1. Health
    health_res = await demo_app.health()
    assert health_res["status"] == "ok"
    assert health_res["model_loaded"] is True
    assert health_res["embedding_dim"] == 512

    # 2. Identify with sample image
    if Path(SAMPLE_IMAGE_PATH).exists():
        from starlette.datastructures import UploadFile
        with open(SAMPLE_IMAGE_PATH, "rb") as f:
            content = f.read()

        upload = UploadFile(filename="test_zebra.jpg", file=io.BytesIO(content))
        id_res = await demo_app.identify(file=upload, query_org_b=False)
        assert "pipeline" in id_res
        assert id_res["pipeline"]["embedding_dim"] == 512
        assert "detections" in id_res


# ── Test L: Registry persistence ─────────────────────────────────────────────
def test_l_registry_persistence():
    """Verify that ZebraIndex with persistent SQLite DB retains records across instances."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tmp:
        db_file = tmp.name

    try:
        # Instance 1: write record
        idx1 = ZebraIndex(code_size_bytes=32, db_path=db_file)
        dummy_code = bytes([128] * 32)
        idx1.add(dummy_code, record_id="PERSIST_ZEBRA_099", individual_id=99, population=0)
        assert len(idx1) == 1

        # Instance 2: read from the same DB
        import sqlite3
        conn = sqlite3.connect(db_file)
        row = conn.execute("SELECT record_id, individual_id FROM gallery WHERE faiss_id=0").fetchone()
        conn.close()
        assert row is not None
        assert row[0] == "PERSIST_ZEBRA_099"
        assert row[1] == 99
    finally:
        if os.path.exists(db_file):
            os.remove(db_file)
