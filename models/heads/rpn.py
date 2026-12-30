"""
Region Proposal Network (RPN) for Mask R-CNN.

Architecture:
    3×3 conv → 256-d → two sibling 1×1 convs:
        - Objectness: 2 classes (object / not-object) per anchor
        - Box regression: 4 values (dx, dy, dw, dh) per anchor

Anchors: 3 scales × 3 aspect ratios at each FPN level.
Training: 256 anchors sampled per image (1:1 pos/neg ratio).
Inference: NMS with IoU threshold 0.7, top-1000 proposals.

Reference:
    Ren et al., "Faster R-CNN: Towards Real-Time Object Detection
    with Region Proposal Networks", NeurIPS 2015
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math


class AnchorGenerator(nn.Module):
    """
    Generate anchors at each FPN level.

    For each FPN level, generates anchors centered at every spatial location
    with the specified sizes and aspect ratios.

    Args:
        sizes: Base anchor sizes per FPN level, e.g. ((32,), (64,), (128,), (256,), (512,))
        aspect_ratios: Aspect ratios shared across all levels
    """

    def __init__(
        self,
        sizes: Tuple[Tuple[int, ...], ...] = ((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0),
    ):
        super().__init__()
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.num_anchors_per_location = len(aspect_ratios) * max(len(s) for s in sizes)

        # Pre-compute base anchors for each level
        self._cell_anchors = None

    def _generate_base_anchors(self, sizes, aspect_ratios, device):
        """Generate base anchor boxes (centered at origin) for one FPN level."""
        anchors = []
        for size in sizes:
            area = size ** 2
            for ratio in aspect_ratios:
                w = math.sqrt(area / ratio)
                h = ratio * w
                anchors.append([-w / 2, -h / 2, w / 2, h / 2])
        return torch.tensor(anchors, dtype=torch.float32, device=device)

    def forward(
        self,
        feature_maps: Dict[str, torch.Tensor],
        image_size: Tuple[int, int],
    ) -> List[torch.Tensor]:
        """
        Generate anchors for all FPN levels.

        Args:
            feature_maps: Dict of FPN features {level_name: (B, C, H, W)}
            image_size: (H, W) of the original image

        Returns:
            List of anchor tensors, one per level, each (num_anchors, 4) in xyxy format
        """
        device = next(iter(feature_maps.values())).device
        all_anchors = []

        for idx, (level_name, feat) in enumerate(feature_maps.items()):
            _, _, feat_h, feat_w = feat.shape
            stride_h = image_size[0] / feat_h
            stride_w = image_size[1] / feat_w

            # Level-specific anchor sizes
            level_sizes = self.sizes[idx] if idx < len(self.sizes) else self.sizes[-1]
            base_anchors = self._generate_base_anchors(
                level_sizes, self.aspect_ratios, device
            )

            # Grid of anchor centers
            shift_y = (torch.arange(feat_h, device=device) + 0.5) * stride_h
            shift_x = (torch.arange(feat_w, device=device) + 0.5) * stride_w
            shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([shift_x, shift_y, shift_x, shift_y], dim=-1).reshape(-1, 4)

            # Broadcast: (num_locations, 1, 4) + (1, num_base_anchors, 4)
            anchors = shifts.unsqueeze(1) + base_anchors.unsqueeze(0)
            anchors = anchors.reshape(-1, 4)  # (num_locations * num_base_anchors, 4)

            all_anchors.append(anchors)

        return all_anchors


class RPNHead(nn.Module):
    """
    Classification and regression head for RPN.

    Shared 3×3 conv followed by two parallel 1×1 convs for
    objectness scores and bounding box deltas.
    """

    def __init__(self, in_channels: int = 256, num_anchors: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.objectness = nn.Conv2d(in_channels, num_anchors * 2, kernel_size=1)
        self.box_regression = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.conv, self.objectness, self.box_regression]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, feature: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feature: (B, C, H, W) single FPN level feature

        Returns:
            objectness: (B, num_anchors*2, H, W)
            box_deltas: (B, num_anchors*4, H, W)
        """
        t = F.relu(self.conv(feature))
        return self.objectness(t), self.box_regression(t)


def box_decode(anchors, deltas):
    """Decode box deltas relative to anchors into absolute xyxy boxes."""
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    cx = anchors[:, 0] + 0.5 * widths
    cy = anchors[:, 1] + 0.5 * heights

    dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]

    pred_cx = dx * widths + cx
    pred_cy = dy * heights + cy
    pred_w = torch.exp(dw.clamp(max=math.log(1000.0 / 16))) * widths
    pred_h = torch.exp(dh.clamp(max=math.log(1000.0 / 16))) * heights

    x1 = pred_cx - 0.5 * pred_w
    y1 = pred_cy - 0.5 * pred_h
    x2 = pred_cx + 0.5 * pred_w
    y2 = pred_cy + 0.5 * pred_h

    return torch.stack([x1, y1, x2, y2], dim=-1)


def box_encode(reference_boxes, anchors):
    """Encode GT boxes as deltas relative to anchors."""
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    cx = anchors[:, 0] + 0.5 * widths
    cy = anchors[:, 1] + 0.5 * heights

    gt_widths = reference_boxes[:, 2] - reference_boxes[:, 0]
    gt_heights = reference_boxes[:, 3] - reference_boxes[:, 1]
    gt_cx = reference_boxes[:, 0] + 0.5 * gt_widths
    gt_cy = reference_boxes[:, 1] + 0.5 * gt_heights

    dx = (gt_cx - cx) / widths
    dy = (gt_cy - cy) / heights
    dw = torch.log(gt_widths / widths)
    dh = torch.log(gt_heights / heights)

    return torch.stack([dx, dy, dw, dh], dim=-1)


def box_iou(boxes1, boxes2):
    """Compute pairwise IoU between two sets of boxes in xyxy format."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter

    return inter / (union + 1e-6)


def batched_nms(boxes, scores, iou_threshold):
    """Non-maximum suppression on boxes sorted by scores."""
    keep = []
    order = scores.argsort(descending=True)

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        remaining = order[1:]
        ious = box_iou(boxes[i:i+1], boxes[remaining]).squeeze(0)
        order = remaining[ious <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


class RegionProposalNetwork(nn.Module):
    """
    Full RPN module combining anchor generation, head, loss, and proposal filtering.

    Args:
        in_channels: FPN output channels (256)
        anchor_sizes: Anchor sizes per FPN level
        aspect_ratios: Aspect ratios for anchors
        nms_thresh: IoU threshold for NMS during inference
        pre_nms_top_n_train: Pre-NMS proposals during training
        post_nms_top_n_train: Post-NMS proposals during training
        pre_nms_top_n_test: Pre-NMS proposals during inference
        post_nms_top_n_test: Post-NMS proposals during inference
        batch_size_per_image: Number of anchors sampled per image for training
        positive_fraction: Fraction of positive anchors in training sample
    """

    def __init__(
        self,
        in_channels: int = 256,
        anchor_sizes: Tuple[Tuple[int, ...], ...] = ((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0),
        nms_thresh: float = 0.7,
        pre_nms_top_n_train: int = 2000,
        post_nms_top_n_train: int = 1000,
        pre_nms_top_n_test: int = 1000,
        post_nms_top_n_test: int = 1000,
        batch_size_per_image: int = 256,
        positive_fraction: float = 0.5,
        pos_iou_thresh: float = 0.7,
        neg_iou_thresh: float = 0.3,
    ):
        super().__init__()

        self.anchor_generator = AnchorGenerator(anchor_sizes, aspect_ratios)
        num_anchors = len(aspect_ratios) * max(len(s) for s in anchor_sizes)
        self.head = RPNHead(in_channels, num_anchors)

        self.nms_thresh = nms_thresh
        self.pre_nms_top_n_train = pre_nms_top_n_train
        self.post_nms_top_n_train = post_nms_top_n_train
        self.pre_nms_top_n_test = pre_nms_top_n_test
        self.post_nms_top_n_test = post_nms_top_n_test
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.pos_iou_thresh = pos_iou_thresh
        self.neg_iou_thresh = neg_iou_thresh
        self.num_anchors = num_anchors

    def _get_top_n(self):
        if self.training:
            return self.pre_nms_top_n_train, self.post_nms_top_n_train
        return self.pre_nms_top_n_test, self.post_nms_top_n_test

    def _sample_anchors(self, labels):
        """Sample 256 anchors with 1:1 pos/neg ratio for training loss."""
        positive = torch.where(labels == 1)[0]
        negative = torch.where(labels == 0)[0]

        num_pos = int(self.batch_size_per_image * self.positive_fraction)
        num_pos = min(num_pos, positive.numel())
        num_neg = self.batch_size_per_image - num_pos
        num_neg = min(num_neg, negative.numel())

        perm_pos = torch.randperm(positive.numel(), device=labels.device)[:num_pos]
        perm_neg = torch.randperm(negative.numel(), device=labels.device)[:num_neg]

        pos_idx = positive[perm_pos]
        neg_idx = negative[perm_neg]

        return pos_idx, neg_idx

    def assign_targets(self, anchors, gt_boxes):
        """
        Assign ground truth to anchors based on IoU.

        Returns:
            labels: 1 (pos), 0 (neg), -1 (ignore)
            matched_gt_boxes: GT box matched to each anchor
        """
        if gt_boxes.numel() == 0:
            labels = torch.zeros(anchors.shape[0], dtype=torch.long, device=anchors.device)
            matched_gt_boxes = torch.zeros_like(anchors)
            return labels, matched_gt_boxes

        iou_matrix = box_iou(anchors, gt_boxes)      # (N_anchors, N_gt)
        max_iou, matched_idx = iou_matrix.max(dim=1)  # (N_anchors,)

        labels = torch.full((anchors.shape[0],), -1, dtype=torch.long, device=anchors.device)
        labels[max_iou >= self.pos_iou_thresh] = 1
        labels[max_iou < self.neg_iou_thresh] = 0

        # Ensure each GT box has at least one positive anchor
        gt_max_iou, gt_argmax = iou_matrix.max(dim=0)
        labels[gt_argmax] = 1
        matched_idx[gt_argmax] = torch.arange(gt_boxes.shape[0], device=anchors.device)

        matched_gt_boxes = gt_boxes[matched_idx]
        return labels, matched_gt_boxes

    def compute_loss(self, objectness_all, box_deltas_all, anchors_all, gt_boxes_list):
        """
        Compute RPN classification and regression losses.

        Args:
            objectness_all: List of (B, num_anchors*2, H, W) per level
            box_deltas_all: List of (B, num_anchors*4, H, W) per level
            anchors_all: List of (N_anchors, 4) per level
            gt_boxes_list: List of (N_gt, 4) per batch element

        Returns:
            rpn_cls_loss, rpn_reg_loss
        """
        device = objectness_all[0].device
        batch_size = objectness_all[0].shape[0]

        # Concatenate across levels
        all_objectness = []
        all_box_deltas = []
        for obj, reg in zip(objectness_all, box_deltas_all):
            B, _, H, W = obj.shape
            # Reshape: (B, A*2, H, W) -> (B, H*W*A, 2)
            obj = obj.reshape(B, self.num_anchors, 2, H, W)
            obj = obj.permute(0, 3, 4, 1, 2).reshape(B, -1, 2)
            all_objectness.append(obj)

            reg = reg.reshape(B, self.num_anchors, 4, H, W)
            reg = reg.permute(0, 3, 4, 1, 2).reshape(B, -1, 4)
            all_box_deltas.append(reg)

        all_objectness = torch.cat(all_objectness, dim=1)   # (B, total_anchors, 2)
        all_box_deltas = torch.cat(all_box_deltas, dim=1)   # (B, total_anchors, 4)
        all_anchors = torch.cat(anchors_all, dim=0)          # (total_anchors, 4)

        total_cls_loss = 0.0
        total_reg_loss = 0.0

        for b in range(batch_size):
            labels, matched_gt = self.assign_targets(all_anchors, gt_boxes_list[b])
            pos_idx, neg_idx = self._sample_anchors(labels)

            sampled_idx = torch.cat([pos_idx, neg_idx])
            sampled_labels = labels[sampled_idx]
            sampled_obj = all_objectness[b][sampled_idx]

            cls_loss = F.cross_entropy(sampled_obj, sampled_labels)
            total_cls_loss += cls_loss

            if pos_idx.numel() > 0:
                pos_deltas = all_box_deltas[b][pos_idx]
                pos_gt_deltas = box_encode(matched_gt[pos_idx], all_anchors[pos_idx])
                reg_loss = F.smooth_l1_loss(pos_deltas, pos_gt_deltas, beta=1.0 / 9)
                total_reg_loss += reg_loss

        total_cls_loss /= batch_size
        total_reg_loss /= batch_size

        return total_cls_loss, total_reg_loss

    def filter_proposals(self, objectness_all, box_deltas_all, anchors_all, image_size):
        """
        Filter proposals via top-K selection and NMS.

        Returns:
            List of (proposals, scores) per batch element
        """
        pre_nms_top_n, post_nms_top_n = self._get_top_n()
        device = objectness_all[0].device
        batch_size = objectness_all[0].shape[0]

        # Concatenate
        all_scores = []
        all_deltas = []
        for obj, reg in zip(objectness_all, box_deltas_all):
            B, _, H, W = obj.shape
            obj = obj.reshape(B, self.num_anchors, 2, H, W)
            obj = obj.permute(0, 3, 4, 1, 2).reshape(B, -1, 2)
            scores = obj.softmax(dim=-1)[:, :, 1]  # Objectness probability
            all_scores.append(scores)

            reg = reg.reshape(B, self.num_anchors, 4, H, W)
            reg = reg.permute(0, 3, 4, 1, 2).reshape(B, -1, 4)
            all_deltas.append(reg)

        all_scores = torch.cat(all_scores, dim=1)     # (B, total_anchors)
        all_deltas = torch.cat(all_deltas, dim=1)     # (B, total_anchors, 4)
        all_anchors = torch.cat(anchors_all, dim=0)   # (total_anchors, 4)

        proposals_list = []
        scores_list = []

        for b in range(batch_size):
            scores = all_scores[b]
            deltas = all_deltas[b]

            # Pre-NMS top-K
            if scores.numel() > pre_nms_top_n:
                top_k_scores, top_k_idx = scores.topk(pre_nms_top_n)
                deltas = deltas[top_k_idx]
                anchors_sel = all_anchors[top_k_idx]
                scores = top_k_scores
            else:
                anchors_sel = all_anchors

            # Decode proposals
            proposals = box_decode(anchors_sel, deltas)

            # Clip to image bounds (non-in-place to avoid autograd issues)
            proposals = torch.cat([
                proposals[:, 0:1].clamp(0, image_size[1]),
                proposals[:, 1:2].clamp(0, image_size[0]),
                proposals[:, 2:3].clamp(0, image_size[1]),
                proposals[:, 3:4].clamp(0, image_size[0]),
            ], dim=1)

            # Remove tiny boxes
            widths = proposals[:, 2] - proposals[:, 0]
            heights = proposals[:, 3] - proposals[:, 1]
            keep = (widths >= 1) & (heights >= 1)
            proposals = proposals[keep]
            scores = scores[keep]

            # NMS
            if proposals.numel() > 0:
                keep_nms = batched_nms(proposals, scores, self.nms_thresh)
                keep_nms = keep_nms[:post_nms_top_n]
                proposals = proposals[keep_nms]
                scores = scores[keep_nms]

            proposals_list.append(proposals)
            scores_list.append(scores)

        return proposals_list, scores_list

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        image_size: Tuple[int, int],
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ):
        """
        Args:
            features: FPN output dict {P2: ..., P3: ..., P4: ..., P5: ...}
            image_size: (H, W)
            gt_boxes: List of (N_gt, 4) tensors per image (training only)

        Returns:
            proposals: List of (N_proposals, 4) per image
            losses: Dict with 'rpn_cls_loss' and 'rpn_reg_loss' (training only)
        """
        # Generate anchors
        anchors_all = self.anchor_generator(features, image_size)

        # Run RPN head on each level
        objectness_all = []
        box_deltas_all = []
        for level_name, feat in features.items():
            obj, reg = self.head(feat)
            objectness_all.append(obj)
            box_deltas_all.append(reg)

        # Filter proposals (detached — proposals don't need gradients)
        with torch.no_grad():
            proposals, scores = self.filter_proposals(
                objectness_all, box_deltas_all, anchors_all, image_size
            )

        losses = {}
        if self.training and gt_boxes is not None:
            cls_loss, reg_loss = self.compute_loss(
                objectness_all, box_deltas_all, anchors_all, gt_boxes
            )
            losses["rpn_cls_loss"] = cls_loss
            losses["rpn_reg_loss"] = reg_loss

        return proposals, losses
