"""
Mask Head for Mask R-CNN instance segmentation.

Architecture:
    RoI Align (14×14, sampling ratio 2)
    → 4 × (3×3 conv, 256ch, ReLU)
    → Deconv(2×2, stride 2, 256ch)
    → 1×1 conv → (num_classes) channels
    → 28×28 binary mask per class

Loss: Binary cross-entropy on the GT-class channel only.

Reference:
    He et al., "Mask R-CNN", ICCV 2017
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from typing import Dict, List, Tuple, Optional


class MaskHead(nn.Module):
    """
    Mask prediction head producing per-class 28×28 binary masks.

    Args:
        in_channels: FPN output channels (256)
        mask_roi_output_size: RoI Align spatial size (14)
        roi_sampling_ratio: RoI Align sampling ratio (2)
        conv_channels: Conv layer channels (256)
        num_convs: Number of 3×3 conv layers (4)
        num_classes: Number of object classes (80 for COCO, no background)
        mask_output_size: Final mask spatial size (28)
    """

    def __init__(
        self,
        in_channels: int = 256,
        mask_roi_output_size: int = 14,
        roi_sampling_ratio: int = 2,
        conv_channels: int = 256,
        num_convs: int = 4,
        num_classes: int = 80,
        mask_output_size: int = 28,
    ):
        super().__init__()
        self.mask_roi_output_size = mask_roi_output_size
        self.roi_sampling_ratio = roi_sampling_ratio
        self.num_classes = num_classes
        self.mask_output_size = mask_output_size

        # 4 × (3×3 conv + BN + ReLU)
        conv_layers = []
        for i in range(num_convs):
            ch_in = in_channels if i == 0 else conv_channels
            conv_layers.extend([
                nn.Conv2d(ch_in, conv_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(conv_channels),
                nn.ReLU(inplace=True),
            ])
        self.conv_layers = nn.Sequential(*conv_layers)

        # Deconv: upsample from 14×14 to 28×28
        self.deconv = nn.ConvTranspose2d(
            conv_channels, conv_channels,
            kernel_size=2, stride=2, padding=0,
        )
        self.deconv_relu = nn.ReLU(inplace=True)

        # Final 1×1 conv: per-class mask prediction
        self.mask_predictor = nn.Conv2d(conv_channels, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def extract_mask_roi_features(
        self,
        features: Dict[str, torch.Tensor],
        proposals: List[torch.Tensor],
        image_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Extract 14×14 RoI-aligned features for mask prediction.

        Same FPN level assignment as the box head, but with larger RoI output.
        """
        feature_levels = sorted(features.keys())
        feature_list = [features[k] for k in feature_levels]

        all_rois = []
        for batch_idx, props in enumerate(proposals):
            batch_indices = torch.full(
                (props.shape[0], 1), batch_idx,
                dtype=props.dtype, device=props.device,
            )
            all_rois.append(torch.cat([batch_indices, props], dim=1))

        if len(all_rois) == 0 or all(r.shape[0] == 0 for r in all_rois):
            device = feature_list[0].device
            return torch.zeros(
                0, feature_list[0].shape[1],
                self.mask_roi_output_size, self.mask_roi_output_size,
                device=device,
            )

        all_rois = torch.cat(all_rois, dim=0)
        boxes = all_rois[:, 1:]
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights

        k0 = 4
        levels = torch.floor(k0 + torch.log2(torch.sqrt(areas + 1e-6) / 224.0))
        levels = levels.clamp(min=2, max=2 + len(feature_list) - 1).long()

        roi_features_list = []
        roi_order = []

        for level_idx, level_name in enumerate(feature_levels):
            level_num = int(level_name[1])
            mask = levels == level_num
            if mask.sum() == 0:
                continue

            level_rois = all_rois[mask]
            spatial_scale = feature_list[level_idx].shape[2] / image_size[0]

            level_features = roi_align(
                feature_list[level_idx],
                level_rois,
                output_size=self.mask_roi_output_size,
                spatial_scale=spatial_scale,
                sampling_ratio=self.roi_sampling_ratio,
            )
            roi_features_list.append(level_features)
            roi_order.append(mask.nonzero(as_tuple=False).squeeze(1))

        if len(roi_features_list) == 0:
            device = feature_list[0].device
            return torch.zeros(
                0, feature_list[0].shape[1],
                self.mask_roi_output_size, self.mask_roi_output_size,
                device=device,
            )

        roi_features = torch.cat(roi_features_list, dim=0)
        roi_indices = torch.cat(roi_order, dim=0)
        _, restore_order = roi_indices.sort()
        roi_features = roi_features[restore_order]

        return roi_features

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        proposals: List[torch.Tensor],
        image_size: Tuple[int, int],
        gt_labels: Optional[List[torch.Tensor]] = None,
        gt_masks: Optional[List[torch.Tensor]] = None,
    ):
        """
        Args:
            features: FPN features
            proposals: List of (N, 4) proposals per image (positive proposals only during training)
            image_size: (H, W)
            gt_labels: List of (N,) class labels for each proposal (training only)
            gt_masks: List of (N, 28, 28) ground truth masks (training only)

        Returns:
            mask_logits: (total_rois, num_classes, 28, 28)
            losses: Dict with 'mask_loss' (training only)
        """
        roi_features = self.extract_mask_roi_features(features, proposals, image_size)

        if roi_features.shape[0] == 0:
            return torch.zeros(0, self.num_classes,
                               self.mask_output_size, self.mask_output_size,
                               device=roi_features.device), {}

        # 4 × conv + deconv + predictor
        x = self.conv_layers(roi_features)
        x = self.deconv_relu(self.deconv(x))
        mask_logits = self.mask_predictor(x)   # (N, num_classes, 28, 28)

        losses = {}
        if self.training and gt_labels is not None and gt_masks is not None:
            all_labels = torch.cat(gt_labels, dim=0)
            all_gt_masks = torch.cat(gt_masks, dim=0)

            # Only compute loss on positive (foreground) proposals
            pos_mask = all_labels > 0
            if pos_mask.sum() > 0:
                pos_labels = all_labels[pos_mask]
                pos_logits = mask_logits[pos_mask]
                pos_gt_masks = all_gt_masks[pos_mask]

                # Select the class-specific mask channel
                indices = pos_labels.long() - 1   # Shift: class 1 -> channel 0
                indices = indices.clamp(min=0, max=self.num_classes - 1)
                selected_logits = pos_logits[
                    torch.arange(pos_logits.shape[0], device=pos_logits.device),
                    indices,
                ]  # (N_pos, 28, 28)

                mask_loss = F.binary_cross_entropy_with_logits(
                    selected_logits, pos_gt_masks.float(),
                )
                losses["mask_loss"] = mask_loss
            else:
                losses["mask_loss"] = torch.tensor(0.0, device=mask_logits.device)

        return mask_logits, losses
