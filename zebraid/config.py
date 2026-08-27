"""
zebraid/config.py
Centralized Configuration and Settings for ZebraID Biometric Engine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ZebraConfig:
    """
    Immutable application configuration with environment variable overrides.
    """

    # Environment
    env: str = field(
        default_factory=lambda: os.getenv("ZEBRAID_ENV", "production")
    )
    debug: bool = field(
        default_factory=lambda: os.getenv("ZEBRAID_DEBUG", "false").lower()
        in ("1", "true", "yes")
    )

    # Server Network Bindings
    host: str = field(
        default_factory=lambda: os.getenv("ZEBRAID_HOST", "0.0.0.0")
    )
    port: int = field(
        default_factory=lambda: int(os.getenv("PORT", os.getenv("ZEBRAID_PORT", "7860")))
    )
    org_a_url: str = field(
        default_factory=lambda: os.getenv("ORG_A_URL", "http://localhost:8001")
    )
    org_b_url: str = field(
        default_factory=lambda: os.getenv("ORG_B_URL", "http://localhost:8002")
    )

    # Biometric Verification Thresholds (3-Tier Architecture)
    # Tier 1: Auto-Confirmed Match (>= 0.68 / <= 81 differing bits)
    confirm_threshold: float = field(
        default_factory=lambda: float(
            os.getenv("ZEBRAID_CONFIRM_THRESHOLD", "0.68")
        )
    )
    # Tier 2: Needs Human Review (0.58 - 0.67 / 82 - 107 differing bits)
    review_threshold: float = field(
        default_factory=lambda: float(
            os.getenv("ZEBRAID_REVIEW_THRESHOLD", "0.58")
        )
    )
    # Tier 3: New Individual Registration (< 0.58 / >= 108 differing bits)

    # Object Detection Confidence
    detector_confidence_threshold: float = field(
        default_factory=lambda: float(
            os.getenv("ZEBRAID_DETECTOR_CONF", "0.35")
        )
    )

    # File System Paths
    base_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "ZEBRAID_BASE_DIR",
                str(Path(__file__).resolve().parent.parent),
            )
        )
    )

    @property
    def checkpoint_dir(self) -> Path:
        return self.base_dir / "checkpoints"

    @property
    def db_path(self) -> Path:
        return self.checkpoint_dir / "registry.db"

    @property
    def index_path(self) -> Path:
        return self.checkpoint_dir / "registry.index"

    @property
    def zhash_path(self) -> Path:
        return self.checkpoint_dir / "zhash_256b.pkl"

    @property
    def model_weights_path(self) -> Path:
        return self.checkpoint_dir / "megadescriptor_vits.pth"

    @property
    def enrolled_dir(self) -> Path:
        return self.base_dir / "demo_data" / "enrolled"

    @property
    def gallery_dir(self) -> Path:
        return self.base_dir / "demo_data" / "gallery"

    @property
    def queries_dir(self) -> Path:
        return self.base_dir / "demo_data" / "queries"


# Global singleton instance
settings = ZebraConfig()
