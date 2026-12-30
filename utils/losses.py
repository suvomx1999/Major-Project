"""
Custom loss functions for the research project.

Includes:
- Asymmetric Loss (ASL) for multi-label attribute classification
- Dice Loss for mask segmentation (Mask2Former)
- Hungarian Matching Loss (Mask2Former)
- Window Size Regularization Loss (Content-Adaptive Attention)

References:
    [1] Ridnik et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021
    [2] Milletari et al., "V-Net: Fully Convolutional Neural Networks for
        Volumetric Medical Image Segmentation", 3DV 2016
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification.

    ASL addresses the positive-negative imbalance in multi-label tasks by
    applying different focusing parameters to positive and negative samples.

    Args:
        gamma_pos: Focusing parameter for positive samples (default: 0)
        gamma_neg: Focusing parameter for negative samples (default: 4)
        clip: Probability margin for hard thresholding negatives (default: 0.05)
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw predictions (pre-sigmoid)
            targets: (B, C) binary ground truth
            weights: (C,) optional per-class weights for frequency re-weighting
        Returns:
            Scalar loss
        """
        probs = torch.sigmoid(logits)
        # Positive part
        p_pos = probs
        # Negative part with probability shifting (hard thresholding)
        p_neg = 1.0 - probs
        if self.clip > 0:
            # Shift probabilities for negatives — this is the asymmetric clipping
            p_neg = (p_neg + self.clip).clamp(max=1.0)

        # Cross-entropy components
        loss_pos = targets * torch.log(p_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log(p_neg.clamp(min=1e-8))

        # Asymmetric focusing
        if self.gamma_pos > 0:
            loss_pos = loss_pos * ((1 - p_pos) ** self.gamma_pos)
        if self.gamma_neg > 0:
            # For negatives, the "easy" ones have high (1-p), so we focus on hard negatives
            loss_neg = loss_neg * (probs ** self.gamma_neg)

        loss = -(loss_pos + loss_neg)

        if weights is not None:
            loss = loss * weights.unsqueeze(0)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class DiceLoss(nn.Module):
    """
    Dice loss for binary mask prediction.

    Used in Mask2Former for mask quality optimization alongside BCE.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred: (N, H, W) sigmoid probabilities
            target: (N, H, W) binary masks
        """
        pred = pred.flatten(1)
        target = target.flatten(1)

        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1.0 - dice).mean()


class HungarianMatcher(nn.Module):
    """
    Bipartite matching between predictions and ground truth for Mask2Former.

    Computes optimal assignment using the Hungarian algorithm on a cost matrix
    composed of classification cost, mask BCE cost, and mask dice cost.
    """

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_mask: float = 5.0,
        cost_dice: float = 5.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, pred_logits, pred_masks, targets):
        """
        Args:
            pred_logits: (B, Q, num_classes+1) classification logits
            pred_masks: (B, Q, H, W) predicted masks
            targets: list of dicts with 'labels' (N,) and 'masks' (N, H, W)
        Returns:
            List of (pred_indices, gt_indices) tuples per batch element
        """
        bs, num_queries = pred_logits.shape[:2]
        indices = []

        for b in range(bs):
            out_prob = pred_logits[b].softmax(-1)       # (Q, C+1)
            out_mask = pred_masks[b]                      # (Q, H, W)

            tgt_ids = targets[b]["labels"]                # (N,)
            tgt_mask = targets[b]["masks"]                # (N, H, W)

            if len(tgt_ids) == 0:
                indices.append((torch.tensor([], dtype=torch.long),
                                torch.tensor([], dtype=torch.long)))
                continue

            # Classification cost: -prob of target class
            cost_cls = -out_prob[:, tgt_ids]              # (Q, N)

            # Mask costs: downsample for efficiency
            out_m = out_mask.flatten(1).float()            # (Q, H*W)
            tgt_m = tgt_mask.flatten(1).float()            # (N, H*W)

            # BCE cost
            cost_bce = F.binary_cross_entropy_with_logits(
                out_m.unsqueeze(1).expand(-1, tgt_m.shape[0], -1),
                tgt_m.unsqueeze(0).expand(out_m.shape[0], -1, -1),
                reduction="none",
            ).mean(dim=2)                                 # (Q, N)

            # Dice cost
            out_m_sig = out_m.sigmoid()
            numerator = 2 * torch.einsum("qh,nh->qn", out_m_sig, tgt_m)
            denominator = out_m_sig.sum(-1).unsqueeze(1) + tgt_m.sum(-1).unsqueeze(0)
            cost_dice = 1.0 - (numerator + 1) / (denominator + 1)

            # Total cost
            C = (self.cost_class * cost_cls
                 + self.cost_mask * cost_bce
                 + self.cost_dice * cost_dice)

            C = C.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(C)
            indices.append((
                torch.as_tensor(row_ind, dtype=torch.long),
                torch.as_tensor(col_ind, dtype=torch.long),
            ))

        return indices


class WindowSizeRegularization(nn.Module):
    """
    Regularization loss penalizing large predicted window sizes to control FLOPs.

    L_reg = lambda * mean(predicted_sizes) / w_max
    """

    def __init__(self, w_max: int = 14, reg_lambda: float = 0.1):
        super().__init__()
        self.w_max = w_max
        self.reg_lambda = reg_lambda

    def forward(self, predicted_sizes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predicted_sizes: Tensor of predicted window sizes (any shape)
        """
        return self.reg_lambda * predicted_sizes.float().mean() / self.w_max
