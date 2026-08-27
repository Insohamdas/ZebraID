"""
ZebraID — Zero-Knowledge Biometric Re-Identification & Federated Conservation Platform.
"""

from __future__ import annotations

from zebraid.config import ZebraConfig, settings
from zebraid.data.detector import SpeciesClassifier, ZebraDetector
from zebraid.matching.index import ZebraIndex, ZebraRegistry
from zebraid.models.backbone import ZebraEmbedder, build_embedder
from zebraid.models.zhash import ZHashEncoder

__version__ = "1.0.0"
__author__ = "Soham Das"

__all__ = [
    "__version__",
    "__author__",
    "settings",
    "ZebraConfig",
    "ZebraEmbedder",
    "build_embedder",
    "ZHashEncoder",
    "ZebraRegistry",
    "ZebraIndex",
    "ZebraDetector",
    "SpeciesClassifier",
]
