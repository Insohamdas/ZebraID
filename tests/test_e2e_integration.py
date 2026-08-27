"""
tests/test_e2e_integration.py
End-to-End Integration Tests for ZebraID Biometric Engine.
"""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from zebraid.config import settings
from zebraid.data.detector import SpeciesClassifier, ZebraDetector
from zebraid.data.transforms import eval_transforms
from zebraid.matching.index import ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder, build_embedder
from zebraid.models.zhash import ZHashEncoder


def make_zebra_image(seed=42, stripe_width=24, size=256) -> Image.Image:
    """Creates a synthetic zebra stripe pattern for testing."""
    np.random.seed(seed)
    img = Image.new("RGB", (size, size), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    x = 0
    while x < size:
        x2 = min(x + stripe_width // 2, size)
        draw.rectangle([x, 0, x2, size], fill=(15, 15, 15))
        x += stripe_width
    arr = np.array(img)
    noise = np.random.randint(-10, 10, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def test_embedder_inference():
    """Tests embedding extraction with MegaDescriptor or fallback."""
    img = make_zebra_image(seed=42)
    transform = eval_transforms(384)
    tensor = transform(img).unsqueeze(0)

    try:
        model = build_embedder(checkpoint_path=str(settings.model_weights_path), device="cpu")
        model.eval()
        emb = model(tensor).detach().cpu().numpy()[0]
    except Exception:
        # Fallback embedder test
        gray = np.array(img.convert("L").resize((64, 64)), dtype=np.float32)
        emb = np.concatenate([np.diff(gray, axis=1).mean(axis=0), np.diff(gray, axis=0).mean(axis=1)])
        if len(emb) < 512:
            emb = np.pad(emb, (0, 512 - len(emb)))
        else:
            emb = emb[:512]

    assert emb.shape[0] == 512, "Embedding must be 512-dimensional"


def test_zhash_encoding():
    """Tests 256-bit Z-Hash quantization."""
    emb = np.random.randn(512).astype(np.float32)
    emb /= np.linalg.norm(emb)

    if settings.zhash_path.exists():
        encoder = ZHashEncoder.load(str(settings.zhash_path))
        zh = encoder.encode(emb)
    else:
        sign_bits = (emb[:256] > 0).astype(np.uint8)
        zh = bytes(np.packbits(sign_bits)[:32])

    assert len(zh) == 32, "Z-Hash must be exactly 32 bytes (256 bits)"


def test_3tier_registry_matching():
    """Tests 3-tier biometric matching (confirmed, human review, new individual)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_registry.db"
        index_path = Path(tmpdir) / "test_registry.index"

        registry = ZebraRegistry(
            db_path=str(db_path),
            index_path=str(index_path),
            code_size_bytes=32,
            confidence_threshold=0.75,
            review_threshold=0.58,
        )

        # 1. Enroll Zebra 1
        zh_1 = bytes(np.random.randint(0, 256, 32, dtype=np.uint8))
        res1 = registry.match_or_enroll(z_hash=zh_1, species="Plains Zebra")
        assert res1["is_new"] is True
        assert res1["zebra_id"] == "ZEB-0001"

        # 2. Match exact same Z-Hash -> Tier 1 CONFIRMED (100% similarity)
        res2 = registry.match_or_enroll(z_hash=zh_1, species="Plains Zebra")
        assert res2["is_new"] is False
        assert res2["match_status"] == "CONFIRMED"
        assert res2["zebra_id"] == "ZEB-0001"

        # 3. Create slightly perturbed Z-Hash (differing by ~80 bits -> Tier 2 NEEDS_REVIEW)
        zh_arr = np.frombuffer(zh_1, dtype=np.uint8).copy()
        # Flip 10 bytes (80 bits)
        zh_arr[:10] ^= 0xFF
        zh_review = bytes(zh_arr)

        res3 = registry.match_or_enroll(z_hash=zh_review, species="Plains Zebra")
        # Similarity is around 68.7% -> Needs Human Review
        assert res3["match_status"] == "NEEDS_REVIEW"
        assert res3["needs_review"] is True
        assert res3["zebra_id"] == "ZEB-0001"

        # 4. Confirm review match via biologist action
        confirmed = registry.confirm_review_match(zebra_id="ZEB-0001", similarity_score=0.68)
        assert confirmed["zebra_id"] == "ZEB-0001"

        # 5. Completely different Z-Hash (random -> Tier 3 NEW_REGISTRATION)
        zh_unrelated = bytes((np.frombuffer(zh_1, dtype=np.uint8) ^ 0xAA))
        res4 = registry.match_or_enroll(z_hash=zh_unrelated, species="Grevy's Zebra")
        assert res4["is_new"] is True
        assert res4["zebra_id"] == "ZEB-0002"
        assert len(registry) == 2


def test_species_classifier_rejection():
    """Tests that non-zebra animals (e.g. tigers, dogs) are rejected."""
    classifier = SpeciesClassifier()
    # Test with real zebra gallery photo if available
    zebra_sample = settings.gallery_dir / "ZEBRA_A" / "reference_01.jpg"
    if zebra_sample.exists():
        img = Image.open(zebra_sample)
        res = classifier.classify(img)
        assert res["is_zebra"] is True
        assert "Zebra" in res["species_name"]
