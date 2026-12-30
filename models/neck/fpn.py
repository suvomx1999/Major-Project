"""
Feature Pyramid Network (FPN) for multi-scale feature fusion.

Builds a standard top-down FPN on the four Swin-T feature levels:
    1. Lateral connections: 1×1 conv reducing each level to 256 channels
    2. Top-down pathway: nearest-neighbor upsampling + element-wise addition
    3. Smoothing: 3×3 conv on each merged level
    4. Optional P6, P7 via stride-2 convolutions on P5 (RetinaNet-style)

Output: {P2, P3, P4, P5} (or up to P7) all with 256 channels.

Reference:
    Lin et al., "Feature Pyramid Networks for Object Detection", CVPR 2017
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict


class FeaturePyramidNetwork(nn.Module):
    """
    Standard FPN with optional extra levels for anchor-based detection.

    Args:
        in_channels_list: Number of channels for each input feature level
                          (e.g., [96, 192, 384, 768] for Swin-T)
        out_channels: Number of output channels for all FPN levels (default: 256)
        extra_levels: Number of extra levels beyond P5 (0, 1, or 2 for P6, P7)
        norm_layer: Optional normalization layer after lateral/output convolutions
    """

    def __init__(
        self,
        in_channels_list: Tuple[int, ...] = (96, 192, 384, 768),
        out_channels: int = 256,
        extra_levels: int = 0,
        norm_layer: nn.Module = None,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.extra_levels = extra_levels
        self.num_input_levels = len(in_channels_list)

        # Lateral connections: 1×1 convolutions to reduce channel dims
        self.lateral_convs = nn.ModuleList()
        for in_ch in in_channels_list:
            lateral = nn.Sequential(
                nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels) if norm_layer is None else norm_layer(out_channels),
            )
            self.lateral_convs.append(lateral)

        # Smoothing convolutions: 3×3 conv on each merged feature map
        self.output_convs = nn.ModuleList()
        for _ in in_channels_list:
            output = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels) if norm_layer is None else norm_layer(out_channels),
            )
            self.output_convs.append(output)

        # Extra levels (P6, P7) via stride-2 convolutions
        self.extra_convs = nn.ModuleList()
        for i in range(extra_levels):
            if i == 0:
                # P6 from P5
                extra = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            else:
                # P7 from P6
                extra = nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            self.extra_convs.append(extra)

        self._init_weights()

    def _init_weights(self):
        """Initialize all conv layers with Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Build the feature pyramid from backbone features.

        Args:
            features: List of tensors [C1, C2, C3, C4] from backbone
                      C1: (B, 96,  H/4,  W/4)
                      C2: (B, 192, H/8,  W/8)
                      C3: (B, 384, H/16, W/16)
                      C4: (B, 768, H/32, W/32)

        Returns:
            Dict mapping level names to feature tensors:
                'P2': (B, 256, H/4,  W/4)
                'P3': (B, 256, H/8,  W/8)
                'P4': (B, 256, H/16, W/16)
                'P5': (B, 256, H/32, W/32)
                'P6': (B, 256, H/64, W/64)   [if extra_levels >= 1]
                'P7': (B, 256, H/128,W/128)  [if extra_levels >= 2]
        """
        assert len(features) == self.num_input_levels, \
            f"Expected {self.num_input_levels} features, got {len(features)}"

        # Step 1: Apply lateral convolutions
        laterals = [
            self.lateral_convs[i](features[i])
            for i in range(self.num_input_levels)
        ]

        # Step 2: Top-down pathway with nearest-neighbor upsampling
        # Start from the coarsest level and work upwards
        for i in range(self.num_input_levels - 1, 0, -1):
            # Upsample coarser level to match finer level's spatial size
            upsampled = F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[2:],
                mode="nearest",
            )
            # Element-wise addition
            laterals[i - 1] = laterals[i - 1] + upsampled

        # Step 3: Apply smoothing convolutions
        outputs = [
            self.output_convs[i](laterals[i])
            for i in range(self.num_input_levels)
        ]

        # Build output dict: P2, P3, P4, P5
        result = OrderedDict()
        for i in range(self.num_input_levels):
            result[f"P{i + 2}"] = outputs[i]

        # Step 4: Extra levels (P6, P7) via stride-2 convolutions
        last_feat = outputs[-1]  # P5
        for i, extra_conv in enumerate(self.extra_convs):
            last_feat = extra_conv(last_feat)
            result[f"P{self.num_input_levels + 2 + i}"] = last_feat

        return result

    @property
    def num_output_levels(self) -> int:
        return self.num_input_levels + self.extra_levels


from collections import OrderedDict
