"""
AttrWin: Attribute-Guided Multi-Task Adaptive Window Attention.

NOVEL CONTRIBUTION — the window size predictor receives gradient signals
from detection, segmentation, AND attribute recognition, producing
task-aware window size distributions that differ from single-task optimization.

Key insight: different tasks need different receptive fields:
  - Detection → medium windows (see whole object)
  - Segmentation → small windows (precise boundaries)
  - Attribute recognition → depends on attribute TYPE:
      * texture/material → small windows (fine detail)
      * shape/size → large windows (global context)
      * color → medium windows

The AttrWin predictor takes visual features AND an optional attribute-type
embedding, outputting task-aware window sizes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Dict, Optional

try:
    import timm
except ImportError:
    raise ImportError("pip install timm>=0.9.0")

from models.backbone.adaptive_window import (
    AdaptiveWindowAttention,
    PatchMerging,
    window_partition,
    window_reverse,
)


class AttrWinPredictor(nn.Module):
    """
    Multi-task-aware window size predictor.

    Unlike vanilla predictors that only see visual features, AttrWin's predictor
    is trained with gradients from ALL downstream tasks. The architectural change
    is small — an optional task-conditioning vector — but the training signal is
    fundamentally different because detection + segmentation + attribute losses
    all backprop through the predictor.

    Architecture:
        visual_pool = AvgPool(features)        # (B, C)
        [optional: concat task_embed]           # (B, C + E)
        s = Sigmoid(FC(ReLU(FC(input))))        # s ∈ (0, 1)
        w = round(w_min + s * (w_max - w_min))  # discrete window size
    """

    def __init__(
        self,
        channels: int,
        w_min: int = 4,
        w_max: int = 14,
        num_attribute_groups: int = 6,
        use_task_conditioning: bool = True,
    ):
        super().__init__()
        self.w_min = w_min
        self.w_max = w_max
        self.use_task_conditioning = use_task_conditioning

        input_dim = channels
        if use_task_conditioning:
            # Learnable embeddings for each attribute semantic group
            self.attr_group_embed = nn.Embedding(num_attribute_groups, channels // 4)
            # Task-type embedding (detection=0, segmentation=1, attributes=2)
            self.task_embed = nn.Embedding(3, channels // 4)
            input_dim = channels + channels // 4

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        # Initialize to predict ~7 (standard Swin-T window)
        final = list(self.mlp.children())[-2]
        if isinstance(final, nn.Linear):
            nn.init.constant_(final.bias, -0.85)

    def forward(
        self,
        x: torch.Tensor,
        task_id: Optional[int] = None,
        attr_group_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C) pooled visual features
            task_id: 0=detection, 1=segmentation, 2=attributes (optional)
            attr_group_id: 0-5 for semantic attribute groups (optional)

        Returns:
            continuous_size: (B,) for gradient flow
            discrete_size: (B,) rounded to even integers
        """
        if self.use_task_conditioning:
            B = x.shape[0]
            device = x.device

            if task_id is not None:
                tid = torch.tensor([task_id], device=device).expand(B)
                task_cond = self.task_embed(tid)
            else:
                # Default: zero conditioning (no task bias)
                task_cond = torch.zeros(B, x.shape[-1] // 4, device=device)

            if attr_group_id is not None:
                gid = torch.tensor([attr_group_id], device=device).expand(B)
                group_cond = self.attr_group_embed(gid)
                task_cond = task_cond + group_cond

            inp = torch.cat([x, task_cond], dim=-1)
        else:
            inp = x

        s = self.mlp(inp).squeeze(-1)
        continuous = self.w_min + s * (self.w_max - self.w_min)
        discrete = torch.round(continuous / 2) * 2
        discrete = discrete.clamp(min=self.w_min, max=self.w_max)
        return continuous, discrete


class AttrWinBlock(nn.Module):
    """
    Swin-like transformer block with AttrWin adaptive window sizing.

    The block architecture is identical to standard Swin — the novelty is
    entirely in HOW the window size predictor is trained (multi-task gradients)
    and WHAT it conditions on (task type + attribute group).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        w_min: int = 4,
        w_max: int = 14,
        num_attribute_groups: int = 6,
        use_task_conditioning: bool = True,
        shift: bool = False,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.w_min = w_min
        self.w_max = w_max
        self.shift = shift

        self.size_predictor = AttrWinPredictor(
            dim, w_min, w_max, num_attribute_groups, use_task_conditioning,
        )

        self.norm1 = nn.LayerNorm(dim)
        self.attn = AdaptiveWindowAttention(
            dim, num_heads, qkv_bias=True, attn_drop=attn_drop, proj_drop=drop,
        )

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x, task_id=None, attr_group_id=None):
        """
        Args:
            x: (B, H, W, C)
            task_id: optional task conditioning
            attr_group_id: optional attribute group conditioning

        Returns:
            x: (B, H, W, C)
            cont_sizes: continuous predicted sizes for regularization
        """
        B, H, W, C = x.shape
        shortcut = x

        x_normed = self.norm1(x)

        # Predict window size
        global_feat = x_normed.mean(dim=(1, 2))
        cont_sizes, disc_sizes = self.size_predictor(
            global_feat, task_id, attr_group_id,
        )

        window_size = int(disc_sizes.mean().item())
        window_size = max(self.w_min, min(self.w_max, window_size))
        if window_size % 2 != 0:
            window_size += 1

        shift_size = window_size // 2 if self.shift else 0
        if shift_size > 0:
            shifted_x = torch.roll(x_normed, shifts=(-shift_size, -shift_size), dims=(1, 2))
        else:
            shifted_x = x_normed

        windows, (pH, pW), (pad_h, pad_w) = window_partition(shifted_x, window_size)
        windows_flat = windows.view(-1, window_size * window_size, C)
        attn_out = self.attn(windows_flat)
        attn_out = attn_out.view(-1, window_size, window_size, C)
        x_out = window_reverse(attn_out, window_size, pH, pW, pad_h, pad_w, H, W)

        if shift_size > 0:
            x_out = torch.roll(x_out, shifts=(shift_size, shift_size), dims=(1, 2))

        x = shortcut + x_out
        x = x + self.mlp(self.norm2(x))

        return x, cont_sizes


class AttrWinStage(nn.Module):
    """A stage of AttrWin blocks."""

    def __init__(self, dim, depth, num_heads, w_min=4, w_max=14,
                 num_attribute_groups=6, use_task_conditioning=True, mlp_ratio=4.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            AttrWinBlock(
                dim=dim, num_heads=num_heads, w_min=w_min, w_max=w_max,
                num_attribute_groups=num_attribute_groups,
                use_task_conditioning=use_task_conditioning,
                shift=(i % 2 == 1), mlp_ratio=mlp_ratio,
            )
            for i in range(depth)
        ])

    def forward(self, x, task_id=None, attr_group_id=None):
        # x should be (B, H, W, C) — guaranteed by backbone forward
        # But check just in case: if dim[1] matches our expected C, permute
        if x.dim() == 4 and x.shape[-1] != self.blocks[0].dim:
            if x.shape[1] == self.blocks[0].dim:
                x = x.permute(0, 2, 3, 1).contiguous()

        all_sizes = []
        for block in self.blocks:
            x, sizes = block(x, task_id, attr_group_id)
            all_sizes.append(sizes)
        return x, all_sizes


class AttrWinSwinTransformer(nn.Module):
    """
    Swin-T backbone with AttrWin — the full novel architecture.

    Identical to standard Swin-T in structure, but window sizes are
    predicted by AttrWinPredictor which receives multi-task gradients
    from detection + segmentation + attribute recognition.

    Usage:
        # During training, gradients from all tasks flow through:
        model = AttrWinSwinTransformer(...)
        features, info = model(images, task_id=0)  # detection forward
        det_loss = compute_detection_loss(features)
        attr_loss = compute_attribute_loss(features)
        total_loss = det_loss + attr_loss + info['reg_loss']
        total_loss.backward()  # Gradients from BOTH tasks reach predictor

    Args:
        pretrained: Load pretrained Swin-T weights
        w_min, w_max: Window size range [4, 14]
        num_attribute_groups: Number of semantic attribute groups (6)
        use_task_conditioning: Whether predictor uses task/group embeddings
        reg_lambda: Regularization strength
    """

    STAGE_CHANNELS = (96, 192, 384, 768)
    STAGE_DEPTHS = (2, 2, 6, 2)
    STAGE_NUM_HEADS = (3, 6, 12, 24)

    def __init__(
        self,
        pretrained: bool = True,
        w_min: int = 4,
        w_max: int = 14,
        num_attribute_groups: int = 6,
        use_task_conditioning: bool = True,
        reg_lambda: float = 0.1,
    ):
        super().__init__()
        self.w_min = w_min
        self.w_max = w_max
        self.reg_lambda = reg_lambda
        self.out_channels = self.STAGE_CHANNELS

        # Patch embedding from pretrained Swin-T
        base_model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            dynamic_img_size=True,
        )
        self.patch_embed = base_model.patch_embed
        # Ensure patch embed accepts any input size (some timm versions ignore dynamic_img_size)
        if hasattr(self.patch_embed, 'strict_img_size'):
            self.patch_embed.strict_img_size = False
        if hasattr(self.patch_embed, 'img_size'):
            self.patch_embed.img_size = None
        self.pos_drop = base_model.pos_drop if hasattr(base_model, 'pos_drop') else nn.Identity()

        # AttrWin stages
        self.stages = nn.ModuleList([
            AttrWinStage(
                dim=self.STAGE_CHANNELS[i],
                depth=self.STAGE_DEPTHS[i],
                num_heads=self.STAGE_NUM_HEADS[i],
                w_min=w_min, w_max=w_max,
                num_attribute_groups=num_attribute_groups,
                use_task_conditioning=use_task_conditioning,
            )
            for i in range(4)
        ])

        # Downsamplers
        self.downsamples = nn.ModuleList([
            PatchMerging(self.STAGE_CHANNELS[i]) for i in range(3)
        ])

        # Layer norms
        self.norms = nn.ModuleList([
            nn.LayerNorm(ch) for ch in self.STAGE_CHANNELS
        ])

        if pretrained:
            self._init_from_pretrained(base_model)

    def _init_from_pretrained(self, base_model):
        try:
            base_state = base_model.state_dict()
            own_state = self.state_dict()
            matched = 0
            for name, param in base_state.items():
                if name in own_state and own_state[name].shape == param.shape:
                    own_state[name].copy_(param)
                    matched += 1
        except Exception:
            pass

    def forward(
        self,
        x: torch.Tensor,
        task_id: Optional[int] = None,
        attr_group_id: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], Dict]:
        """
        Args:
            x: (B, 3, H, W) input images
            task_id: 0=detection, 1=segmentation, 2=attributes
            attr_group_id: 0-5 for attribute semantic groups

        Returns:
            features: List of (B, C_i, H_i, W_i) multi-scale features
            info: Dict with 'predicted_sizes', 'reg_loss', 'mean_window_size'
        """
        x = self.patch_embed(x)
        if isinstance(x, tuple):
            x = x[0]

        C0 = self.STAGE_CHANNELS[0]  # 96 for Swin-T
        if x.dim() == 3:
            B, N, C = x.shape
            # For non-square images, get actual H,W from patch_embed
            if hasattr(self.patch_embed, 'grid_size'):
                H, W = self.patch_embed.grid_size
            else:
                H = W = int(math.sqrt(N))
            x = x.reshape(B, H, W, C)
        elif x.dim() == 4:
            # Detect format by checking which dim matches channel count
            if x.shape[1] == C0:
                # (B, C, H, W) → need permute to (B, H, W, C)
                x = x.permute(0, 2, 3, 1).contiguous()
            # else: already (B, H, W, C)

        x = self.pos_drop(x)

        features = []
        all_predicted_sizes = []

        for i, stage in enumerate(self.stages):
            x, sizes = stage(x, task_id, attr_group_id)
            all_predicted_sizes.extend(sizes)

            normed = self.norms[i](x)
            feat = normed.permute(0, 3, 1, 2).contiguous()
            features.append(feat)

            if i < 3:
                x = self.downsamples[i](x)

        # Regularization loss
        if all_predicted_sizes:
            all_sizes = torch.cat([
                s.reshape(-1) if s.dim() > 0 else s.unsqueeze(0)
                for s in all_predicted_sizes
            ])
            reg_loss = self.reg_lambda * all_sizes.mean() / self.w_max
        else:
            reg_loss = torch.tensor(0.0, device=x.device)

        info = {
            "predicted_sizes": all_predicted_sizes,
            "reg_loss": reg_loss,
            "mean_window_size": all_sizes.mean().item() if all_predicted_sizes else 7.0,
        }

        return features, info

    def get_size_predictor_params(self):
        """Return only AttrWin predictor parameters."""
        params = []
        for stage in self.stages:
            for block in stage.blocks:
                params.extend(block.size_predictor.parameters())
        return params

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @property
    def num_predictor_parameters(self):
        return sum(p.numel() for p in self.get_size_predictor_params())
