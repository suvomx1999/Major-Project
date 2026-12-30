"""
Swin Transformer Backbone (Tiny variant) for multi-scale feature extraction.

Wraps the timm implementation to extract hierarchical features at 4 stages,
producing feature maps at {1/4, 1/8, 1/16, 1/32} of input resolution.

Output channels per stage (Swin-T):
    C1=96, C2=192, C3=384, C4=768

Reference:
    Liu et al., "Swin Transformer: Hierarchical Vision Transformer using
    Shifted Windows", ICCV 2021
"""
import torch
import torch.nn as nn
from typing import Dict, List, Tuple

try:
    import timm
except ImportError:
    raise ImportError("Please install timm: pip install timm>=0.9.0")


class SwinTransformerBackbone(nn.Module):
    """
    Multi-scale Swin-T backbone that returns features from all 4 stages.

    Features are returned in (B, C, H, W) format, suitable for FPN input.

    Args:
        pretrained: Whether to load ImageNet-pretrained weights
        out_indices: Which stages to return features from (0-indexed)
        frozen_stages: Number of stages to freeze (-1 = none)
    """

    STAGE_CHANNELS = (96, 192, 384, 768)

    def __init__(
        self,
        pretrained: bool = True,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
        frozen_stages: int = -1,
    ):
        super().__init__()
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages

        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
            dynamic_img_size=True,
        )

        self.out_channels = tuple(
            self.STAGE_CHANNELS[i] for i in out_indices
        )

        if frozen_stages >= 0:
            self._freeze_stages()

    def _freeze_stages(self):
        """Freeze early stages for fine-tuning efficiency."""
        if hasattr(self.swin, 'patch_embed'):
            self.swin.patch_embed.eval()
            for param in self.swin.patch_embed.parameters():
                param.requires_grad = False

        for i in range(self.frozen_stages):
            layer_name = f'layers_{i}'
            if hasattr(self.swin, layer_name):
                layer = getattr(self.swin, layer_name)
                layer.eval()
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass extracting multi-scale features.

        Args:
            x: (B, 3, H, W) input images (arbitrary resolution, must be divisible by 32)

        Returns:
            List of feature tensors in (B, C, H, W) format:
                C1: (B, 96,  H/4,  W/4)
                C2: (B, 192, H/8,  W/8)
                C3: (B, 384, H/16, W/16)
                C4: (B, 768, H/32, W/32)
        """
        features = self.swin(x)

        # timm Swin returns (B, H, W, C) — convert to (B, C, H, W)
        output = []
        for feat in features:
            if feat.dim() == 4 and feat.shape[-1] in self.STAGE_CHANNELS:
                feat = feat.permute(0, 3, 1, 2).contiguous()
            output.append(feat)

        return output

    def get_param_groups(self, backbone_lr: float) -> List[dict]:
        """
        Create parameter groups with layer-wise learning rate decay.

        Earlier layers get smaller learning rates (standard practice
        when fine-tuning pretrained vision transformers).
        """
        param_groups = []
        lr_scales = {
            "patch_embed": 0.1,
            "layers_0": 0.1,
            "layers_1": 0.25,
            "layers_2": 0.5,
            "layers_3": 1.0,
        }

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            lr_scale = 1.0
            for key, scale in lr_scales.items():
                if key in name:
                    lr_scale = scale
                    break

            param_groups.append({
                "params": [param],
                "lr": backbone_lr * lr_scale,
                "name": name,
            })

        return param_groups

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
