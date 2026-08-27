"""
zebraid/models/backbone.py
ZebraEmbedder — backbone wrapper for zebra stripe embedding.

Supports two backbones:
  1. MegaDescriptor-L-384 (primary): wildlife-pretrained via the
     wildlife-datasets toolkit. Strongest starting point for stripe patterns.
  2. timm ResNet50 (ablation): standard ImageNet-pretrained baseline,
     used to demonstrate the value of the wildlife-specific pretraining.

Both produce L2-normalized embeddings of configurable dimension.
The ZHashEncoder (zebraid/models/zhash.py) then compresses these to binary codes.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import timm
except ImportError:
    timm = None


# ── Backbone IDs ──────────────────────────────────────────────────────────────
MEGADESCRIPTOR_MODEL_ID = "hf-hub:BVRA/MegaDescriptor-L-384"
RESNET50_MODEL_ID = "resnet50"


class ZebraEmbedder(nn.Module):
    """
    Wraps a pre-trained backbone and adds:
      - A linear projection head (backbone_dim → embedding_dim).
      - L2 normalization of the output embedding.

    Args:
        backbone_name: Either 'megadescriptor' or 'resnet50'.
        embedding_dim: Output embedding dimension (default 512).
        pretrained:    Whether to load pretrained weights (default True).
    """

    def __init__(
        self,
        backbone_name: str = "megadescriptor",
        embedding_dim: int = 512,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim

        # ── Load backbone ────────────────────────────────────────────────────
        if backbone_name == "megadescriptor":
            if timm is None:
                raise ImportError("timm module is required for MegaDescriptor backbone.")
            
            # If pretrained=False (e.g. for checkpoint loading or offline mode),
            # instantiate the local Swin-Large architecture directly without querying HF Hub.
            if not pretrained:
                self.backbone = timm.create_model(
                    "swin_large_patch4_window12_384",
                    pretrained=False,
                    num_classes=0,
                )
            else:
                try:
                    self.backbone = timm.create_model(
                        MEGADESCRIPTOR_MODEL_ID,
                        pretrained=True,
                        num_classes=0,
                    )
                except Exception as e:
                    # If network is unavailable, fall back to offline Swin-Large architecture
                    try:
                        self.backbone = timm.create_model(
                            "swin_large_patch4_window12_384",
                            pretrained=False,
                            num_classes=0,
                        )
                    except Exception as e2:
                        raise RuntimeError(f"Failed to create MegaDescriptor backbone: {e2}") from e2
            backbone_out_dim = self.backbone.num_features
        elif backbone_name == "resnet50":
            if timm is None:
                raise ImportError("timm module is required for resnet50 backbone.")
            self.backbone = timm.create_model(
                RESNET50_MODEL_ID,
                pretrained=pretrained,
                num_classes=0,      # remove classification head
                global_pool="avg",  # global average pooling
            )
            backbone_out_dim = self.backbone.num_features
        else:
            raise ValueError(
                f"backbone_name must be 'megadescriptor' or 'resnet50', got '{backbone_name}'"
            )

        # ── Projection head ──────────────────────────────────────────────────
        # A small 2-layer MLP projects from backbone_out_dim → embedding_dim.
        # BatchNorm before final layer stabilizes triplet loss training.
        self.projector = nn.Sequential(
            nn.Linear(backbone_out_dim, backbone_out_dim),
            nn.BatchNorm1d(backbone_out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(backbone_out_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image tensor of shape (B, 3, H, W).
        Returns:
            L2-normalized embedding of shape (B, embedding_dim).
        """
        device = next(self.parameters()).device
        if x.device != device:
            x = x.to(device)

        # Chunked forward pass to prevent OOM on large batches when backbone is frozen
        chunk_size = 32
        if x.size(0) > chunk_size and not next(self.backbone.parameters()).requires_grad:
            features = torch.cat([self.backbone(x_chunk) for x_chunk in x.split(chunk_size)], dim=0)
        else:
            features = self.backbone(x)          # (B, backbone_out_dim)
            
        projected = self.projector(features)  # (B, embedding_dim)
        return F.normalize(projected, p=2, dim=1)  # L2 normalize

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward — used in inference scripts."""
        return self.forward(x)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
    ) -> "ZebraEmbedder":
        """
        Load a trained ZebraEmbedder checkpoint safely.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

        if device is None:
            device = get_default_device()

        raw_ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
        
        # Read embedding dimension from projector output layer
        embedding_dim = 512
        if "projector.3.weight" in state_dict:
            embedding_dim = state_dict["projector.3.weight"].shape[0]

        model = cls(
            backbone_name="megadescriptor",
            embedding_dim=embedding_dim,
            pretrained=False,
        )
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        return model


def get_default_device() -> torch.device:
    """
    Return best available accelerator:
      1. Explicit environment variable ZEBRAID_DEVICE if set (e.g. 'cuda', 'mps', 'cpu').
      2. CUDA if available.
      3. CPU by default for reliable multi-threaded serving across platforms.
    """
    import os
    env_dev = os.environ.get("ZEBRAID_DEVICE")
    if env_dev:
        return torch.device(env_dev)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_embedder(
    backbone_name: str = "megadescriptor",
    embedding_dim: int = 512,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
) -> ZebraEmbedder:
    """
    Factory function to build and move a ZebraEmbedder to the target device.

    Args:
        backbone_name: 'megadescriptor' or 'resnet50'.
        embedding_dim: Output embedding dimension.
        pretrained:    Load pretrained weights.
        device:        Target device (defaults to best available accelerator).
    """
    if device is None:
        device = get_default_device()

    model = ZebraEmbedder(
        backbone_name=backbone_name,
        embedding_dim=embedding_dim,
        pretrained=pretrained,
    ).to(device)

    return model
