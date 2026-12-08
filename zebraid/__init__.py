"""
ZebraID — Zero-Knowledge Biometric Re-Identification & Federated Conservation Platform.
"""

from __future__ import annotations

from zebraid.config import ZebraConfig, settings
from importlib import import_module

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

_LAZY_EXPORTS = {
    "SpeciesClassifier": "zebraid.data.detector",
    "ZebraDetector": "zebraid.data.detector",
    "ZebraIndex": "zebraid.matching.index",
    "ZebraRegistry": "zebraid.matching.index",
    "ZebraEmbedder": "zebraid.models.backbone",
    "build_embedder": "zebraid.models.backbone",
    "ZHashEncoder": "zebraid.models.zhash",
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_EXPORTS[name]), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _LAZY_EXPORTS.keys())
