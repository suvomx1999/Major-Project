"""
Attribute Recognition Head — multi-label classifier on frozen RoI features.

Architecture:
    RoI Feature (1024-d, frozen from box head)
      → LayerNorm
      → FC(1024, 512) + GELU + Dropout(0.3)
      → FC(512, 512) + GELU + Dropout(0.3)
      → FC(512, num_attributes)   # num_attributes = 200
      → Sigmoid

Key design decisions (documented for the research paper):
    1. Frozen backbone & detection head during attribute training —
       only the attribute MLP is trained. Prevents detection head
       degradation and reduces GPU memory on T4.
    2. Asymmetric Loss (ASL) handles severe positive-negative imbalance
       in multi-label classification.
    3. Class-frequency re-weighting boosts rare attributes.
    4. Optional semantic grouping: splits 200 attributes into
       6 semantic groups (color, material, etc.) with group-specific
       sub-heads. Attributes within a group share visual cues.

Reference:
    Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple


class AttributeMLP(nn.Module):
    """
    Simple 3-layer MLP for attribute prediction.

    Input: 1024-d frozen RoI features
    Output: num_attributes logits (pre-sigmoid)
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        num_attributes: int = 200,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_attributes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 1024) frozen RoI features

        Returns:
            logits: (N, num_attributes) pre-sigmoid
        """
        return self.net(x)


class SemanticGroupHead(nn.Module):
    """
    Group-specific attribute sub-heads.

    Splits the 200 attributes into semantic groups (e.g., color, material,
    texture, shape, action, state) and applies a separate small MLP per group.
    Concatenates outputs for the full prediction.

    Motivation: attributes within a group share visual cues (e.g., all
    color attributes rely on similar feature patterns). Group-specific
    parameters can specialize.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        semantic_groups: Dict[str, List[int]] = None,
        dropout: float = 0.3,
    ):
        super().__init__()

        if semantic_groups is None:
            # Default: 6 groups of ~33 attributes each
            semantic_groups = {
                "color": list(range(0, 34)),
                "material": list(range(34, 67)),
                "texture": list(range(67, 100)),
                "shape": list(range(100, 134)),
                "action": list(range(134, 167)),
                "state": list(range(167, 200)),
            }

        self.semantic_groups = semantic_groups
        self.total_attributes = sum(len(v) for v in semantic_groups.values())
        self.group_names = sorted(semantic_groups.keys())

        # Shared feature projection
        self.shared_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Group-specific heads
        self.group_heads = nn.ModuleDict()
        for name in self.group_names:
            num_attrs = len(semantic_groups[name])
            self.group_heads[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_attrs),
            )

        # Store the index mapping for assembling the output
        self._build_index_map()
        self._init_weights()

    def _build_index_map(self):
        """Build mapping from group outputs to global attribute indices."""
        self.output_indices = {}
        for name in self.group_names:
            self.output_indices[name] = torch.tensor(
                self.semantic_groups[name], dtype=torch.long
            )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 1024) frozen RoI features

        Returns:
            logits: (N, total_attributes) pre-sigmoid
        """
        shared = self.shared_proj(x)

        # Allocate output tensor
        output = torch.zeros(
            x.shape[0], self.total_attributes,
            device=x.device, dtype=x.dtype,
        )

        for name in self.group_names:
            group_logits = self.group_heads[name](shared)
            indices = self.output_indices[name].to(x.device)
            output[:, indices] = group_logits

        return output


class AttributeHead(nn.Module):
    """
    Complete attribute recognition head with configurable architecture.

    This module is designed to be trained with the backbone and detection
    head FROZEN — only the attribute parameters are updated.

    Args:
        input_dim: Dimension of input RoI features (1024)
        hidden_dim: Hidden layer dimension (512)
        num_attributes: Number of attributes to predict (200)
        dropout: Dropout rate (0.3)
        use_semantic_groups: Whether to use group-specific sub-heads
        semantic_groups: Dict mapping group names to attribute index lists
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        num_attributes: int = 200,
        dropout: float = 0.3,
        use_semantic_groups: bool = False,
        semantic_groups: Optional[Dict[str, List[int]]] = None,
    ):
        super().__init__()
        self.num_attributes = num_attributes
        self.use_semantic_groups = use_semantic_groups

        if use_semantic_groups:
            self.head = SemanticGroupHead(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                semantic_groups=semantic_groups,
                dropout=dropout,
            )
        else:
            self.head = AttributeMLP(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_attributes=num_attributes,
                dropout=dropout,
            )

    def forward(
        self,
        roi_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            roi_features: (N, 1024) FROZEN features from RoI Head's FC2

        Returns:
            logits: (N, num_attributes) pre-sigmoid logits
        """
        return self.head(roi_features)

    def predict(self, roi_features: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Convenience method for inference.

        Returns:
            predictions: (N, num_attributes) binary predictions
        """
        logits = self.forward(roi_features)
        return (torch.sigmoid(logits) >= threshold).float()

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
