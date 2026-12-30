"""
Mask2Former Head for universal image segmentation.

Architecture:
    Pixel Decoder: Multi-scale deformable attention on FPN features
    Transformer Decoder: 100 learnable object queries, 6 layers,
        each with masked cross-attention + self-attention + FFN
    Output: 100 (mask, class) predictions matched to GT via Hungarian matching

Losses: Cross-entropy (cls) + Binary CE + Dice (masks).

Reference:
    Cheng et al., "Masked-attention Mask Transformer for Universal
    Image Segmentation", CVPR 2022
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math


class MultiScalePixelDecoder(nn.Module):
    """
    Pixel decoder that fuses multi-scale FPN features using
    self-attention at the highest resolution level.

    Simplified version: uses convolution-based upsampling instead of
    full deformable attention (for tractability on T4 GPU).
    """

    def __init__(
        self,
        in_channels_list: Tuple[int, ...] = (256, 256, 256, 256),
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Input projections for each FPN level
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(32, hidden_dim),
            )
            for in_ch in in_channels_list
        ])

        # Lateral fusion convs (top-down)
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(32, hidden_dim),
                nn.ReLU(inplace=True),
            )
            for _ in range(len(in_channels_list) - 1)
        ])

        # Output projection
        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Multi-scale output for transformer decoder
        self.ms_output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
                nn.GroupNorm(32, hidden_dim),
            )
            for _ in in_channels_list
        ])

    def forward(self, features: Dict[str, torch.Tensor]):
        """
        Args:
            features: FPN features {P2: ..., P3: ..., P4: ..., P5: ...}

        Returns:
            mask_features: (B, hidden_dim, H/4, W/4) for mask prediction
            multi_scale_features: List of (B, hidden_dim, H_i, W_i) for decoder
        """
        feature_list = [features[k] for k in sorted(features.keys())]
        projected = [proj(f) for proj, f in zip(self.input_projs, feature_list)]

        # Top-down fusion
        for i in range(len(projected) - 1, 0, -1):
            upsampled = F.interpolate(
                projected[i], size=projected[i - 1].shape[2:], mode="bilinear",
                align_corners=False,
            )
            projected[i - 1] = projected[i - 1] + upsampled
            projected[i - 1] = self.lateral_convs[i - 1](projected[i - 1])

        # Highest resolution output for mask prediction
        mask_features = self.output_conv(projected[0])

        # Multi-scale features for decoder cross-attention
        multi_scale_features = [
            conv(feat) for conv, feat in zip(self.ms_output_convs, projected)
        ]

        return mask_features, multi_scale_features


class MaskedCrossAttention(nn.Module):
    """
    Masked cross-attention: queries attend to pixel features,
    but attention is restricted to the predicted mask regions.
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None):
        """
        Args:
            query: (B, Q, C)
            key: (B, N, C)
            value: (B, N, C)
            attn_mask: (B, Q, N) attention mask (True = masked/ignored)
        """
        B, Q, C = query.shape
        N = key.shape[1]

        q = self.q_proj(query).reshape(B, Q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(key).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(value).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Q, N)

        if attn_mask is not None:
            # Expand mask: (B, Q, N) -> (B, 1, Q, N)
            attn_mask = attn_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            attn = attn.masked_fill(attn_mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)                               # (B, H, Q, D)
        out = out.permute(0, 2, 1, 3).reshape(B, Q, C)
        return self.out_proj(out)


class TransformerDecoderLayer(nn.Module):
    """
    One Mask2Former decoder layer:
        1. Masked cross-attention (queries attend to pixel features)
        2. Self-attention among queries
        3. Feed-forward network
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.masked_cross_attn = MaskedCrossAttention(hidden_dim, num_heads, dropout)
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)

        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, queries, pixel_features, attn_mask=None):
        """
        Args:
            queries: (B, Q, C)
            pixel_features: (B, N, C)
            attn_mask: (B, Q, N) mask for cross-attention

        Returns:
            queries: (B, Q, C)
        """
        # Masked cross-attention
        q = self.cross_attn_norm(queries)
        queries = queries + self.masked_cross_attn(q, pixel_features, pixel_features, attn_mask)

        # Self-attention
        q = self.self_attn_norm(queries)
        sa_out, _ = self.self_attn(q, q, q)
        queries = queries + sa_out

        # FFN
        q = self.ffn_norm(queries)
        queries = queries + self.ffn(q)

        return queries


class Mask2FormerHead(nn.Module):
    """
    Mask2Former segmentation head.

    Combines a pixel decoder (multi-scale feature fusion) with a
    transformer decoder (learnable object queries matched to GT
    via Hungarian matching).

    Args:
        in_channels_list: FPN channel counts per level
        hidden_dim: Hidden dimension for decoder
        num_queries: Number of learnable object queries (100)
        num_decoder_layers: Number of transformer decoder layers (6)
        num_heads: Attention heads (8)
        dim_feedforward: FFN intermediate dimension (2048)
        num_classes: Number of object classes (no background)
    """

    def __init__(
        self,
        in_channels_list: Tuple[int, ...] = (256, 256, 256, 256),
        hidden_dim: int = 256,
        num_queries: int = 100,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        num_classes: int = 80,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.num_decoder_layers = num_decoder_layers

        # Pixel decoder
        self.pixel_decoder = MultiScalePixelDecoder(in_channels_list, hidden_dim)

        # Learnable object queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_feat = nn.Embedding(num_queries, hidden_dim)

        # Transformer decoder layers
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(hidden_dim, num_heads, dim_feedforward)
            for _ in range(num_decoder_layers)
        ])

        # Prediction heads (shared across decoder layers for auxiliary losses)
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)  # +1 for no-object
        self.mask_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.decoder_norm = nn.LayerNorm(hidden_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.query_embed.weight, std=0.02)
        nn.init.normal_(self.query_feat.weight, std=0.02)
        nn.init.normal_(self.class_embed.weight, std=0.01)
        nn.init.zeros_(self.class_embed.bias)

    def _get_mask_predictions(self, queries, mask_features):
        """
        Generate mask predictions from query embeddings and pixel features.

        Args:
            queries: (B, Q, C)
            mask_features: (B, C, H, W)

        Returns:
            mask_preds: (B, Q, H, W)
        """
        mask_embed = self.mask_embed(queries)   # (B, Q, C)
        # Dot product between mask embeddings and pixel features
        mask_preds = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        return mask_preds

    def _get_attention_mask(self, mask_preds, target_size):
        """
        Create attention mask from predicted masks (for masked cross-attention).

        Regions where the predicted mask is below 0.5 are masked out.
        """
        # Downsample masks to target feature map size
        masks_downsampled = F.interpolate(
            mask_preds, size=target_size, mode="bilinear", align_corners=False,
        )
        # Binarize: True means "do not attend"
        attn_mask = (masks_downsampled.sigmoid() < 0.5)
        B, Q, H, W = attn_mask.shape
        attn_mask = attn_mask.reshape(B, Q, H * W)
        # Ensure at least one position is attended per query
        attn_mask[attn_mask.all(dim=-1)] = False
        return attn_mask

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[List[Dict]] = None,
    ):
        """
        Args:
            features: FPN features {P2: ..., P3: ..., P4: ..., P5: ...}
            targets: List of dicts with 'labels' and 'masks' (training only)

        Returns:
            pred_logits: (B, Q, num_classes+1)
            pred_masks: (B, Q, H/4, W/4)
            aux_outputs: List of (pred_logits, pred_masks) from intermediate layers
            losses: Dict (training only, requires external Hungarian matching)
        """
        # Pixel decoder
        mask_features, multi_scale_features = self.pixel_decoder(features)

        B = mask_features.shape[0]

        # Initialize queries
        queries = self.query_feat.weight.unsqueeze(0).expand(B, -1, -1)
        query_pos = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        queries = queries + query_pos

        # Initial mask prediction for first attention mask
        mask_preds = self._get_mask_predictions(queries, mask_features)

        aux_outputs = []

        # Run through decoder layers with multi-scale features (round-robin)
        for layer_idx, decoder_layer in enumerate(self.decoder_layers):
            # Select feature level (round-robin from coarse to fine)
            level_idx = layer_idx % len(multi_scale_features)
            pixel_feat = multi_scale_features[level_idx]

            # Flatten spatial dims for attention
            B_pf, C_pf, H_pf, W_pf = pixel_feat.shape
            pixel_feat_flat = pixel_feat.flatten(2).permute(0, 2, 1)  # (B, H*W, C)

            # Compute attention mask from current mask predictions
            attn_mask = self._get_attention_mask(mask_preds, (H_pf, W_pf))

            # Decoder layer
            queries = decoder_layer(queries, pixel_feat_flat, attn_mask)

            # Update mask predictions
            normed_queries = self.decoder_norm(queries)
            mask_preds = self._get_mask_predictions(normed_queries, mask_features)
            cls_logits = self.class_embed(normed_queries)

            # Auxiliary outputs for deep supervision
            if layer_idx < self.num_decoder_layers - 1:
                aux_outputs.append({
                    "pred_logits": cls_logits,
                    "pred_masks": mask_preds,
                })

        # Final predictions
        final_queries = self.decoder_norm(queries)
        pred_logits = self.class_embed(final_queries)      # (B, Q, num_classes+1)
        pred_masks = self._get_mask_predictions(final_queries, mask_features)

        output = {
            "pred_logits": pred_logits,
            "pred_masks": pred_masks,
            "aux_outputs": aux_outputs,
        }

        # Loss computation requires external Hungarian matching (see utils/losses.py)
        # The training script composes matching + losses externally

        return output
