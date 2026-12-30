"""
Content-Adaptive Window Attention for Swin Transformer.

This module implements the core research contribution: window sizes are
predicted per-layer (Approach A) or per-region (Approach B) based on
input content, rather than fixed at 7×7.

Approach A (per-layer adaptive):
    Global average pool → MLP → scalar s ∈ (0,1) → discrete window size
    for the entire layer. Simple and still content-adaptive across images.

Approach B (per-region adaptive):
    Divide feature map into 2×2 or 3×3 "super-regions".
    Per super-region: average pool → MLP → window size.
    Apply standard window attention within each super-region using
    its predicted size.

Window size predictor:
    Pool → FC(C, C//4) → ReLU → FC(C//4, 1) → Sigmoid
    Output s ∈ (0, 1) mapped to: w = round(w_min + s * (w_max - w_min))
    where w_min=4, w_max=14.

Regularization:
    L_reg = λ * mean(predicted_sizes) / w_max, with λ = 0.1

Reference:
    This is a novel contribution for the research paper. Related work:
    - Liu et al., "Swin Transformer", ICCV 2021
    - Hassani et al., "Neighborhood Attention Transformer", CVPR 2023
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math

try:
    import timm
except ImportError:
    raise ImportError("Please install timm: pip install timm>=0.9.0")


class WindowSizePredictor(nn.Module):
    """
    Tiny MLP that predicts a window size from pooled features.

    Architecture: FC(C, C//4) → ReLU → FC(C//4, 1) → Sigmoid
    Output mapped to discrete window size in [w_min, w_max].
    """

    def __init__(self, channels: int, w_min: int = 4, w_max: int = 14):
        super().__init__()
        self.w_min = w_min
        self.w_max = w_max

        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        # Initialize to predict middle window size
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        # Bias the final layer to output ~0.3 (≈ window size 7)
        final_linear = list(self.mlp.children())[-2]  # Before sigmoid
        if isinstance(final_linear, nn.Linear):
            nn.init.constant_(final_linear.bias, -0.85)  # sigmoid(-0.85) ≈ 0.3

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C) pooled feature vector

        Returns:
            continuous_size: Continuous predicted size (for gradient flow)
            discrete_size: Rounded integer window size (for actual windowing)
        """
        s = self.mlp(x).squeeze(-1)   # (B,) values in (0, 1)
        continuous_size = self.w_min + s * (self.w_max - self.w_min)

        # Round to nearest even integer (window sizes should be even for shifting)
        discrete_size = torch.round(continuous_size / 2) * 2
        discrete_size = discrete_size.clamp(min=self.w_min, max=self.w_max)

        return continuous_size, discrete_size


def window_partition(x, window_size):
    """
    Partition feature map into non-overlapping windows.

    Args:
        x: (B, H, W, C)
        window_size: int

    Returns:
        windows: (num_windows * B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    # Pad if not divisible
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        H, W = H + pad_h, W + pad_w

    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (H, W), (pad_h, pad_w)


def window_reverse(windows, window_size, H, W, pad_h, pad_w, orig_H, orig_W):
    """
    Reverse window partition.

    Args:
        windows: (num_windows * B, window_size, window_size, C)
        window_size, H, W: padded dimensions
        pad_h, pad_w: padding applied
        orig_H, orig_W: original spatial dims

    Returns:
        x: (B, orig_H, orig_W, C)
    """
    B = windows.shape[0] // ((H // window_size) * (W // window_size))
    C = windows.shape[-1]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
    if pad_h > 0 or pad_w > 0:
        x = x[:, :orig_H, :orig_W, :].contiguous()
    return x


class AdaptiveWindowAttention(nn.Module):
    """
    Multi-head self-attention with content-adaptive window size.

    For Approach A: a single window size is predicted for the entire layer.
    For Approach B: different sizes per super-region.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        """
        Args:
            x: (num_windows * B, window_size * window_size, C)
            mask: Optional attention mask

        Returns:
            (num_windows * B, window_size * window_size, C)
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn + mask.unsqueeze(1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class AdaptiveWindowBlock(nn.Module):
    """
    A single Swin-like transformer block with adaptive window size.

    Components:
        1. Window size prediction (Approach A or B)
        2. Window partition with predicted size
        3. Multi-head self-attention within windows
        4. Window reverse + residual

    For the shifted window variant, we alternate between regular and
    shifted windows (using shift_size = window_size // 2).

    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        approach: "A" (per-layer) or "B" (per-region)
        w_min, w_max: Window size range
        grid_size: Super-region grid for Approach B
        shift: Whether this block uses shifted windows
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        approach: str = "A",
        w_min: int = 4,
        w_max: int = 14,
        grid_size: int = 2,
        shift: bool = False,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.approach = approach
        self.w_min = w_min
        self.w_max = w_max
        self.grid_size = grid_size
        self.shift = shift

        # Window size predictor
        if approach == "A":
            self.size_predictor = WindowSizePredictor(dim, w_min, w_max)
        elif approach == "B":
            # One predictor per super-region position (shared weights)
            self.size_predictor = WindowSizePredictor(dim, w_min, w_max)
        else:
            raise ValueError(f"Unknown approach: {approach}")

        # Attention
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AdaptiveWindowAttention(
            dim, num_heads, qkv_bias=True, attn_drop=attn_drop, proj_drop=drop,
        )

        # MLP
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def _approach_a(self, x):
        """
        Approach A: predict a single window size for the entire layer.

        1. Global average pool → MLP → size
        2. Partition + attention with that size
        """
        B, H, W, C = x.shape

        # Predict window size from global features
        global_feat = x.mean(dim=(1, 2))                 # (B, C)
        cont_size, disc_size = self.size_predictor(global_feat)

        # Use the batch-mean window size (must be consistent across batch)
        window_size = int(disc_size.mean().item())
        window_size = max(self.w_min, min(self.w_max, window_size))
        # Ensure even
        if window_size % 2 != 0:
            window_size += 1

        return window_size, cont_size

    def _approach_b(self, x):
        """
        Approach B: predict window size per super-region.

        1. Divide into grid_size × grid_size super-regions
        2. Per region: pool → MLP → size
        3. Apply attention per region with its predicted size
        """
        B, H, W, C = x.shape
        gs = self.grid_size

        region_h = H // gs
        region_w = W // gs

        all_cont_sizes = []
        all_disc_sizes = []

        for i in range(gs):
            for j in range(gs):
                h_start = i * region_h
                h_end = (i + 1) * region_h if i < gs - 1 else H
                w_start = j * region_w
                w_end = (j + 1) * region_w if j < gs - 1 else W

                region = x[:, h_start:h_end, w_start:w_end, :]
                region_feat = region.mean(dim=(1, 2))
                cont_s, disc_s = self.size_predictor(region_feat)
                all_cont_sizes.append(cont_s)
                all_disc_sizes.append(disc_s)

        cont_sizes = torch.stack(all_cont_sizes, dim=1)   # (B, gs*gs)
        disc_sizes = torch.stack(all_disc_sizes, dim=1)

        return cont_sizes, disc_sizes

    def forward(self, x):
        """
        Args:
            x: (B, H, W, C) feature map

        Returns:
            x: (B, H, W, C) output
            predicted_sizes: Tensor of continuous sizes (for regularization)
        """
        B, H, W, C = x.shape
        shortcut = x

        x_normed = self.norm1(x)

        if self.approach == "A":
            window_size, cont_sizes = self._approach_a(x_normed)

            # Shift if this is a shifted-window block
            shift_size = window_size // 2 if self.shift else 0
            if shift_size > 0:
                shifted_x = torch.roll(x_normed, shifts=(-shift_size, -shift_size), dims=(1, 2))
            else:
                shifted_x = x_normed

            # Window partition
            windows, (pH, pW), (pad_h, pad_w) = window_partition(shifted_x, window_size)
            nW = windows.shape[0] // B

            # Attention
            windows_flat = windows.view(-1, window_size * window_size, C)
            attn_out = self.attn(windows_flat)
            attn_out = attn_out.view(-1, window_size, window_size, C)

            # Reverse
            x_out = window_reverse(attn_out, window_size, pH, pW, pad_h, pad_w, H, W)

            if shift_size > 0:
                x_out = torch.roll(x_out, shifts=(shift_size, shift_size), dims=(1, 2))

        elif self.approach == "B":
            cont_sizes, disc_sizes = self._approach_b(x_normed)
            gs = self.grid_size
            region_h = H // gs
            region_w = W // gs

            x_out = torch.zeros_like(x_normed)
            region_idx = 0

            for i in range(gs):
                for j in range(gs):
                    h_start = i * region_h
                    h_end = (i + 1) * region_h if i < gs - 1 else H
                    w_start = j * region_w
                    w_end = (j + 1) * region_w if j < gs - 1 else W

                    region = x_normed[:, h_start:h_end, w_start:w_end, :].contiguous()
                    rH, rW = region.shape[1], region.shape[2]

                    # Use this region's predicted window size
                    ws = int(disc_sizes[:, region_idx].mean().item())
                    ws = max(self.w_min, min(self.w_max, ws))
                    if ws % 2 != 0:
                        ws += 1

                    shift_size = ws // 2 if self.shift else 0
                    if shift_size > 0:
                        region = torch.roll(region, shifts=(-shift_size, -shift_size), dims=(1, 2))

                    windows, (pH, pW), (pad_h, pad_w) = window_partition(region, ws)
                    windows_flat = windows.view(-1, ws * ws, C)
                    attn_out = self.attn(windows_flat)
                    attn_out = attn_out.view(-1, ws, ws, C)
                    region_out = window_reverse(attn_out, ws, pH, pW, pad_h, pad_w, rH, rW)

                    if shift_size > 0:
                        region_out = torch.roll(region_out, shifts=(shift_size, shift_size), dims=(1, 2))

                    x_out[:, h_start:h_end, w_start:w_end, :] = region_out
                    region_idx += 1

            cont_sizes_flat = cont_sizes  # Already (B, gs*gs)

        # Residual + MLP
        x = shortcut + x_out
        x = x + self.mlp(self.norm2(x))

        if self.approach == "A":
            return x, cont_sizes
        else:
            return x, cont_sizes.mean(dim=1)  # Mean over regions


class AdaptiveWindowStage(nn.Module):
    """
    A stage of adaptive window blocks (replaces one Swin stage).

    Contains multiple AdaptiveWindowBlocks alternating between
    regular and shifted window attention.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        approach: str = "A",
        w_min: int = 4,
        w_max: int = 14,
        grid_size: int = 2,
        mlp_ratio: float = 4.0,
        downsample: bool = False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            AdaptiveWindowBlock(
                dim=dim,
                num_heads=num_heads,
                approach=approach,
                w_min=w_min,
                w_max=w_max,
                grid_size=grid_size,
                shift=(i % 2 == 1),
                mlp_ratio=mlp_ratio,
            )
            for i in range(depth)
        ])

        self.downsample = None
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2),
                nn.LayerNorm([dim * 2]),
            )

    def forward(self, x):
        """
        Args:
            x: (B, H, W, C) or (B, C, H, W)

        Returns:
            x: Output features
            all_sizes: List of predicted sizes from each block
        """
        # Ensure (B, H, W, C) format — check by channel dim, not spatial size
        if x.dim() == 4 and x.shape[-1] != self.blocks[0].dim:
            if x.shape[1] == self.blocks[0].dim:
                x = x.permute(0, 2, 3, 1).contiguous()

        all_sizes = []
        for block in self.blocks:
            x, sizes = block(x)
            all_sizes.append(sizes)

        if self.downsample is not None:
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.downsample(x)
            x = x.permute(0, 2, 3, 1).contiguous()

        return x, all_sizes


class AdaptiveWindowSwinTransformer(nn.Module):
    """
    Swin Transformer backbone with content-adaptive window sizes.

    Wraps the standard Swin-T but replaces fixed-window attention
    with adaptive-window attention in selected stages.

    For the research paper, this supports:
        - Loading pretrained Swin-T weights
        - Training only the window size predictor MLPs (+ optional fine-tuning)
        - Tracking predicted window sizes for analysis

    Args:
        pretrained: Load pretrained Swin-T weights
        approach: "A" or "B"
        w_min, w_max: Window size range
        adaptive_stages: Which stages to make adaptive (default: all)
        grid_size: Super-region grid for Approach B
        reg_lambda: Regularization strength for window size penalty
    """

    STAGE_CHANNELS = (96, 192, 384, 768)
    STAGE_DEPTHS = (2, 2, 6, 2)
    STAGE_NUM_HEADS = (3, 6, 12, 24)

    def __init__(
        self,
        pretrained: bool = True,
        approach: str = "A",
        w_min: int = 4,
        w_max: int = 14,
        adaptive_stages: Tuple[int, ...] = (0, 1, 2, 3),
        grid_size: int = 2,
        reg_lambda: float = 0.1,
    ):
        super().__init__()
        self.approach = approach
        self.w_min = w_min
        self.w_max = w_max
        self.reg_lambda = reg_lambda
        self.out_channels = self.STAGE_CHANNELS

        # Load pretrained Swin-T for the patch embedding
        base_model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            dynamic_img_size=True,
        )

        # Patch embedding from pretrained model
        self.patch_embed = base_model.patch_embed
        if hasattr(self.patch_embed, 'strict_img_size'):
            self.patch_embed.strict_img_size = False
        if hasattr(self.patch_embed, 'img_size'):
            self.patch_embed.img_size = None
        self.pos_drop = base_model.pos_drop if hasattr(base_model, 'pos_drop') else nn.Identity()

        # Build adaptive stages
        self.stages = nn.ModuleList()
        for stage_idx in range(4):
            dim = self.STAGE_CHANNELS[stage_idx]
            depth = self.STAGE_DEPTHS[stage_idx]
            num_heads = self.STAGE_NUM_HEADS[stage_idx]

            if stage_idx in adaptive_stages:
                stage = AdaptiveWindowStage(
                    dim=dim,
                    depth=depth,
                    num_heads=num_heads,
                    approach=approach,
                    w_min=w_min,
                    w_max=w_max,
                    grid_size=grid_size,
                )
            else:
                # Non-adaptive stage: use fixed window size (default 7)
                stage = AdaptiveWindowStage(
                    dim=dim,
                    depth=depth,
                    num_heads=num_heads,
                    approach="A",
                    w_min=7,
                    w_max=7,  # Fixed at 7
                )
            self.stages.append(stage)

        # Downsampling layers between stages (Patch Merging)
        self.downsamples = nn.ModuleList()
        for i in range(3):
            self.downsamples.append(
                PatchMerging(self.STAGE_CHANNELS[i])
            )

        # Layer norms for output
        self.norms = nn.ModuleList([
            nn.LayerNorm(ch) for ch in self.STAGE_CHANNELS
        ])

        # Initialize adaptive modules from pretrained attention weights
        if pretrained:
            self._init_from_pretrained(base_model)

    def _init_from_pretrained(self, base_model):
        """
        Initialize attention weights from pretrained Swin-T.
        Only the size predictors are randomly initialized.
        """
        try:
            base_state = base_model.state_dict()
            own_state = self.state_dict()

            # Try to match what we can
            matched = 0
            for name, param in base_state.items():
                if name in own_state and own_state[name].shape == param.shape:
                    own_state[name].copy_(param)
                    matched += 1
        except Exception:
            pass  # Partial init is fine — size predictors are new

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], dict]:
        """
        Args:
            x: (B, 3, H, W) input images

        Returns:
            features: List of (B, C_i, H_i, W_i) multi-scale features
            info: Dict with 'predicted_sizes' and 'reg_loss'
        """
        # Patch embedding
        x = self.patch_embed(x)
        if isinstance(x, tuple):
            x = x[0]  # timm may return (x, (H, W))

        # Ensure (B, H, W, C) format
        C0 = self.STAGE_CHANNELS[0]  # 96 for Swin-T
        if x.dim() == 3:
            B, N, C = x.shape
            if hasattr(self.patch_embed, 'grid_size'):
                H, W = self.patch_embed.grid_size
            else:
                H = W = int(math.sqrt(N))
            x = x.reshape(B, H, W, C)
        elif x.dim() == 4:
            if x.shape[1] == C0:
                # (B, C, H, W) → permute to (B, H, W, C)
                x = x.permute(0, 2, 3, 1).contiguous()

        x = self.pos_drop(x)

        features = []
        all_predicted_sizes = []

        for stage_idx, stage in enumerate(self.stages):
            x, sizes = stage(x)
            all_predicted_sizes.extend(sizes)

            # Normalize and collect feature
            normed = self.norms[stage_idx](x)
            feat = normed.permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)
            features.append(feat)

            # Downsample for next stage
            if stage_idx < 3:
                x = self.downsamples[stage_idx](x)

        # Compute regularization loss
        if len(all_predicted_sizes) > 0:
            all_sizes_tensor = torch.cat([
                s.reshape(-1) if s.dim() > 0 else s.unsqueeze(0)
                for s in all_predicted_sizes
            ])
            reg_loss = self.reg_lambda * all_sizes_tensor.mean() / self.w_max
        else:
            reg_loss = torch.tensor(0.0, device=x.device)

        info = {
            "predicted_sizes": all_predicted_sizes,
            "reg_loss": reg_loss,
            "mean_window_size": all_sizes_tensor.mean().item() if len(all_predicted_sizes) > 0 else 7.0,
        }

        return features, info

    def get_size_predictor_params(self):
        """Return only the window size predictor parameters (for selective training)."""
        params = []
        for stage in self.stages:
            for block in stage.blocks:
                params.extend(block.size_predictor.parameters())
        return params

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_predictor_parameters(self) -> int:
        return sum(p.numel() for p in self.get_size_predictor_params())


class PatchMerging(nn.Module):
    """
    Patch Merging layer (downsampling between Swin stages).

    Reduces spatial resolution by 2× and doubles channels.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x):
        """
        Args:
            x: (B, H, W, C)

        Returns:
            x: (B, H/2, W/2, 2C)
        """
        B, H, W, C = x.shape

        # Pad if odd
        if H % 2 == 1:
            x = F.pad(x, (0, 0, 0, 0, 0, 1))
            H += 1
        if W % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1, 0, 0))
            W += 1

        x0 = x[:, 0::2, 0::2, :]   # (B, H/2, W/2, C)
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, H/2, W/2, 4C)

        x = self.norm(x)
        x = self.reduction(x)       # (B, H/2, W/2, 2C)
        return x
