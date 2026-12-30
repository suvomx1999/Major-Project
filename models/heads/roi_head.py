"""
RoI Head (Box Head) for Mask R-CNN.

Architecture:
    RoI Align (7×7, sampling ratio 2)
    → Flatten
    → FC(256*7*7, 1024) + ReLU
    → FC(1024, 1024) + ReLU      ← "shared features" (used by attribute head)
    → Classification: FC(1024, num_classes+1)
    → Box regression: FC(1024, num_classes × 4)

Loss: Cross-entropy (cls) + Smooth L1 (box regression).

Reference:
    He et al., "Mask R-CNN", ICCV 2017
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from typing import Dict, List, Tuple, Optional


class RoIHead(nn.Module):
    """
    Two-stage box classification and regression head.

    Args:
        in_channels: FPN output channels (256)
        roi_output_size: RoI Align spatial output size (7)
        roi_sampling_ratio: RoI Align sampling ratio (2)
        fc_dim: Hidden dimension of FC layers (1024)
        num_classes: Number of classes + background (81 for COCO)
        cls_loss_weight: Weight for classification loss
        reg_loss_weight: Weight for regression loss
    """

    def __init__(
        self,
        in_channels: int = 256,
        roi_output_size: int = 7,
        roi_sampling_ratio: int = 2,
        fc_dim: int = 1024,
        num_classes: int = 81,
        cls_loss_weight: float = 1.0,
        reg_loss_weight: float = 1.0,
        pos_iou_thresh: float = 0.5,
        neg_iou_thresh: float = 0.5,
        batch_size_per_image: int = 512,
        positive_fraction: float = 0.25,
    ):
        super().__init__()
        self.roi_output_size = roi_output_size
        self.roi_sampling_ratio = roi_sampling_ratio
        self.num_classes = num_classes
        self.cls_loss_weight = cls_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.pos_iou_thresh = pos_iou_thresh
        self.neg_iou_thresh = neg_iou_thresh
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction

        # FC layers (shared representation)
        input_dim = in_channels * roi_output_size * roi_output_size
        self.fc1 = nn.Linear(input_dim, fc_dim)
        self.fc2 = nn.Linear(fc_dim, fc_dim)

        # Prediction heads
        self.cls_score = nn.Linear(fc_dim, num_classes)
        self.bbox_pred = nn.Linear(fc_dim, num_classes * 4)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.fc1, self.fc2]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.zeros_(self.cls_score.bias)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.zeros_(self.bbox_pred.bias)

    def extract_roi_features(
        self,
        features: Dict[str, torch.Tensor],
        proposals: List[torch.Tensor],
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Extract RoI-aligned features from FPN levels.

        Uses the standard FPN level assignment:
            k = floor(k0 + log2(sqrt(w*h) / 224))
        where k0=4, clamped to [2, 5].

        Args:
            features: FPN features {P2: ..., P5: ...}
            proposals: List of (N, 4) proposals per image
            image_size: (H, W)

        Returns:
            roi_features: (total_rois, C, pool_h, pool_w)
        """
        feature_levels = sorted(features.keys())
        feature_list = [features[k] for k in feature_levels]

        # Build batch_indices + concatenated boxes
        all_rois = []
        for batch_idx, props in enumerate(proposals):
            batch_indices = torch.full(
                (props.shape[0], 1), batch_idx,
                dtype=props.dtype, device=props.device,
            )
            all_rois.append(torch.cat([batch_indices, props], dim=1))

        if len(all_rois) == 0:
            device = feature_list[0].device
            return torch.zeros(0, feature_list[0].shape[1],
                               self.roi_output_size, self.roi_output_size,
                               device=device)

        all_rois = torch.cat(all_rois, dim=0)  # (total_rois, 5)

        # Assign each RoI to an FPN level
        boxes = all_rois[:, 1:]
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights

        # k = floor(k0 + log2(sqrt(area) / 224)), k0=4
        k0 = 4
        levels = torch.floor(k0 + torch.log2(torch.sqrt(areas + 1e-6) / 224.0))
        levels = levels.clamp(min=2, max=2 + len(feature_list) - 1).long()

        # RoI Align per level
        roi_features_list = []
        roi_order = []

        for level_idx, level_name in enumerate(feature_levels):
            level_num = int(level_name[1])  # P2->2, P3->3, ...
            mask = levels == level_num
            if mask.sum() == 0:
                continue

            level_rois = all_rois[mask]
            spatial_scale = feature_list[level_idx].shape[2] / image_size[0]

            level_features = roi_align(
                feature_list[level_idx],
                level_rois,
                output_size=self.roi_output_size,
                spatial_scale=spatial_scale,
                sampling_ratio=self.roi_sampling_ratio,
            )
            roi_features_list.append(level_features)
            roi_order.append(mask.nonzero(as_tuple=False).squeeze(1))

        if len(roi_features_list) == 0:
            device = feature_list[0].device
            return torch.zeros(0, feature_list[0].shape[1],
                               self.roi_output_size, self.roi_output_size,
                               device=device)

        # Re-order to original RoI order
        roi_features = torch.cat(roi_features_list, dim=0)
        roi_indices = torch.cat(roi_order, dim=0)
        _, restore_order = roi_indices.sort()
        roi_features = roi_features[restore_order]

        return roi_features

    def forward_features(self, roi_features: torch.Tensor) -> torch.Tensor:
        """
        Pass RoI features through FC layers.

        Returns the 1024-d shared features (penultimate layer) —
        these are reused by the attribute head.

        Args:
            roi_features: (N, C, 7, 7)

        Returns:
            shared_features: (N, 1024) — the FC2 output before prediction heads
        """
        x = roi_features.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        proposals: List[torch.Tensor],
        image_size: Tuple[int, int],
        gt_boxes: Optional[List[torch.Tensor]] = None,
        gt_labels: Optional[List[torch.Tensor]] = None,
    ):
        """
        Args:
            features: FPN features
            proposals: List of (N, 4) proposals per image
            image_size: (H, W)
            gt_boxes: List of (N_gt, 4) per image (training only)
            gt_labels: List of (N_gt,) class labels per image (training only)

        Returns:
            cls_scores: (total_rois, num_classes)
            bbox_preds: (total_rois, num_classes*4)
            shared_features: (total_rois, 1024) for attribute head
            losses: Dict (training only)
        """
        # During training, sample proposals with GT assignment
        if self.training and gt_boxes is not None:
            proposals, labels, regression_targets = self._sample_proposals(
                proposals, gt_boxes, gt_labels
            )

        roi_features = self.extract_roi_features(features, proposals, image_size)
        shared_features = self.forward_features(roi_features)

        cls_scores = self.cls_score(shared_features)
        bbox_preds = self.bbox_pred(shared_features)

        losses = {}
        if self.training and gt_boxes is not None:
            all_labels = torch.cat(labels, dim=0)
            all_regression_targets = torch.cat(regression_targets, dim=0)

            cls_loss = F.cross_entropy(cls_scores, all_labels)

            # Regression loss only on positive samples
            pos_mask = all_labels > 0
            if pos_mask.sum() > 0:
                pos_labels = all_labels[pos_mask]
                pos_bbox_preds = bbox_preds[pos_mask]
                pos_targets = all_regression_targets[pos_mask]

                # Gather class-specific predictions
                pos_bbox_preds = pos_bbox_preds.reshape(-1, self.num_classes, 4)
                indices = pos_labels.unsqueeze(1).unsqueeze(2).expand(-1, 1, 4)
                pos_bbox_preds = pos_bbox_preds.gather(1, indices).squeeze(1)

                reg_loss = F.smooth_l1_loss(pos_bbox_preds, pos_targets, beta=1.0)
            else:
                reg_loss = torch.tensor(0.0, device=cls_scores.device)

            losses["roi_cls_loss"] = cls_loss * self.cls_loss_weight
            losses["roi_reg_loss"] = reg_loss * self.reg_loss_weight

        return cls_scores, bbox_preds, shared_features, proposals, losses

    def _sample_proposals(self, proposals, gt_boxes, gt_labels):
        """Sample proposals and assign GT labels/boxes for training."""
        from models.heads.rpn import box_iou, box_encode

        sampled_proposals = []
        sampled_labels = []
        sampled_regression_targets = []

        for props, gt_b, gt_l in zip(proposals, gt_boxes, gt_labels):
            if gt_b.numel() == 0:
                # No GT — all proposals are background
                labels = torch.zeros(props.shape[0], dtype=torch.long, device=props.device)
                regression_targets = torch.zeros(props.shape[0], 4, device=props.device)
                sampled_proposals.append(props)
                sampled_labels.append(labels)
                sampled_regression_targets.append(regression_targets)
                continue

            # Concat GT boxes with proposals (guarantees GT are included)
            proposals_with_gt = torch.cat([props, gt_b], dim=0)
            gt_labels_with_gt = torch.cat([
                torch.zeros(props.shape[0], dtype=torch.long, device=props.device),
                gt_l,
            ])

            iou_matrix = box_iou(proposals_with_gt, gt_b)
            max_iou, matched_idx = iou_matrix.max(dim=1)

            labels = gt_l[matched_idx]
            labels[max_iou < self.neg_iou_thresh] = 0  # Background

            # Sample
            positive = torch.where(labels > 0)[0]
            negative = torch.where(labels == 0)[0]

            num_pos = int(self.batch_size_per_image * self.positive_fraction)
            num_pos = min(num_pos, positive.numel())
            num_neg = self.batch_size_per_image - num_pos
            num_neg = min(num_neg, negative.numel())

            perm_pos = torch.randperm(positive.numel(), device=labels.device)[:num_pos]
            perm_neg = torch.randperm(negative.numel(), device=labels.device)[:num_neg]

            sampled_idx = torch.cat([positive[perm_pos], negative[perm_neg]])
            sampled_proposals.append(proposals_with_gt[sampled_idx])
            sampled_labels.append(labels[sampled_idx])

            # Compute regression targets
            matched_gt_boxes = gt_b[matched_idx[sampled_idx]]
            reg_targets = box_encode(matched_gt_boxes, proposals_with_gt[sampled_idx])
            sampled_regression_targets.append(reg_targets)

        return sampled_proposals, sampled_labels, sampled_regression_targets
