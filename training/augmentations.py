"""
Data augmentation pipelines for detection and attribute training.

Detection augmentations:
    - Random horizontal flip (p=0.5)
    - Random resize: shortest side ∈ {480, 512, 544, 576, 608, 640}, longest ≤ 1333
    - Color jitter: brightness/contrast/saturation ±0.2
    - Random crop (must contain at least one GT box)
    - Normalize: ImageNet mean/std

Attribute augmentations:
    - RoI crops resized to 224×224
    - Random horizontal flip (p=0.5)
    - RandAugment(N=2, M=9)
    - Random erasing (p=0.25)
    - Normalize: ImageNet mean/std

All augmentations preserve bounding box and mask annotations.
"""
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
import math
from typing import Dict, List, Tuple, Optional


# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DetectionAugmentation:
    """
    Augmentation pipeline for detection training.

    All transforms jointly modify images, boxes, and masks.

    Args:
        min_sizes: List of target shortest-side sizes
        max_size: Maximum longest-side size
        flip_prob: Horizontal flip probability
        brightness, contrast, saturation: Color jitter ranges
        crop_enabled: Whether to apply random cropping
    """

    def __init__(
        self,
        min_sizes: List[int] = None,
        max_size: int = 1333,
        flip_prob: float = 0.5,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        crop_enabled: bool = True,
    ):
        if min_sizes is None:
            min_sizes = [480, 512, 544, 576, 608, 640]
        self.min_sizes = min_sizes
        self.max_size = max_size
        self.flip_prob = flip_prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.crop_enabled = crop_enabled

        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __call__(self, image, target):
        """
        Args:
            image: PIL Image or (C, H, W) tensor
            target: Dict with 'boxes' (N, 4) xyxy, 'labels' (N,),
                    'masks' (N, H, W) optional

        Returns:
            image: (C, H, W) normalized tensor
            target: Updated target dict
        """
        if not isinstance(image, torch.Tensor):
            image = TF.to_tensor(image)

        # Random horizontal flip
        if random.random() < self.flip_prob:
            image, target = self._hflip(image, target)

        # Random resize
        image, target = self._random_resize(image, target)

        # Color jitter (applied to image only)
        image = self._color_jitter(image)

        # Random crop (preserving at least one GT box)
        if self.crop_enabled and 'boxes' in target and target['boxes'].shape[0] > 0:
            image, target = self._random_crop(image, target)

        # Normalize
        image = self.normalize(image)

        return image, target

    def _hflip(self, image, target):
        """Horizontal flip with box and mask adjustment."""
        image = TF.hflip(image)
        _, H, W = image.shape

        if 'boxes' in target:
            boxes = target['boxes'].clone()
            boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
            target['boxes'] = boxes

        if 'masks' in target:
            target['masks'] = target['masks'].flip(-1)

        return image, target

    def _random_resize(self, image, target):
        """Resize shortest side to random target, keeping aspect ratio."""
        _, H, W = image.shape
        target_size = random.choice(self.min_sizes)

        # Compute scale
        min_side = min(H, W)
        max_side = max(H, W)
        scale = target_size / min_side

        # Clamp to max_size
        if scale * max_side > self.max_size:
            scale = self.max_size / max_side

        new_H = int(round(H * scale))
        new_W = int(round(W * scale))

        image = TF.resize(image, [new_H, new_W], antialias=True)

        if 'boxes' in target:
            target['boxes'] = target['boxes'] * torch.tensor(
                [new_W / W, new_H / H, new_W / W, new_H / H],
                dtype=target['boxes'].dtype,
            )

        if 'masks' in target and target['masks'].numel() > 0:
            masks = target['masks'].unsqueeze(1).float()
            masks = torch.nn.functional.interpolate(
                masks, size=(new_H, new_W), mode='nearest',
            )
            target['masks'] = masks.squeeze(1).byte()

        return image, target

    def _color_jitter(self, image):
        """Apply random color jittering."""
        if self.brightness > 0:
            factor = 1.0 + random.uniform(-self.brightness, self.brightness)
            image = TF.adjust_brightness(image, factor)
        if self.contrast > 0:
            factor = 1.0 + random.uniform(-self.contrast, self.contrast)
            image = TF.adjust_contrast(image, factor)
        if self.saturation > 0:
            factor = 1.0 + random.uniform(-self.saturation, self.saturation)
            image = TF.adjust_saturation(image, factor)
        return image

    def _random_crop(self, image, target, max_attempts=50):
        """
        Random crop that must contain at least one GT box.

        Tries up to max_attempts random crops, falls back to original.
        """
        _, H, W = image.shape
        boxes = target['boxes']

        # Crop size: 80-100% of image area
        for _ in range(max_attempts):
            area_ratio = random.uniform(0.8, 1.0)
            aspect_ratio = random.uniform(0.75, 1.33)

            crop_h = int(math.sqrt(H * W * area_ratio / aspect_ratio))
            crop_w = int(crop_h * aspect_ratio)
            crop_h = min(crop_h, H)
            crop_w = min(crop_w, W)

            top = random.randint(0, H - crop_h)
            left = random.randint(0, W - crop_w)

            # Check if any box center is inside the crop
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
            inside = (cx >= left) & (cx < left + crop_w) & \
                     (cy >= top) & (cy < top + crop_h)

            if inside.any():
                image = image[:, top:top+crop_h, left:left+crop_w]

                # Adjust boxes
                boxes_new = boxes.clone()
                boxes_new[:, [0, 2]] -= left
                boxes_new[:, [1, 3]] -= top
                boxes_new[:, [0, 2]] = boxes_new[:, [0, 2]].clamp(0, crop_w)
                boxes_new[:, [1, 3]] = boxes_new[:, [1, 3]].clamp(0, crop_h)

                # Keep boxes that are still valid (non-degenerate)
                keep = (boxes_new[:, 2] > boxes_new[:, 0] + 1) & \
                       (boxes_new[:, 3] > boxes_new[:, 1] + 1) & inside

                target['boxes'] = boxes_new[keep]
                if 'labels' in target:
                    target['labels'] = target['labels'][keep]
                if 'masks' in target and target['masks'].numel() > 0:
                    target['masks'] = target['masks'][keep, top:top+crop_h, left:left+crop_w]

                return image, target

        return image, target  # Fallback: no crop


class DetectionValidationAugmentation:
    """Minimal augmentation for validation: resize + normalize only."""

    def __init__(self, min_size: int = 640, max_size: int = 1333):
        self.min_size = min_size
        self.max_size = max_size
        self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __call__(self, image, target):
        if not isinstance(image, torch.Tensor):
            image = TF.to_tensor(image)

        _, H, W = image.shape
        scale = self.min_size / min(H, W)
        if scale * max(H, W) > self.max_size:
            scale = self.max_size / max(H, W)

        new_H = int(round(H * scale))
        new_W = int(round(W * scale))
        image = TF.resize(image, [new_H, new_W], antialias=True)

        if 'boxes' in target:
            target['boxes'] = target['boxes'] * torch.tensor(
                [new_W / W, new_H / H, new_W / W, new_H / H],
                dtype=target['boxes'].dtype,
            )
        if 'masks' in target and target['masks'].numel() > 0:
            masks = target['masks'].unsqueeze(1).float()
            masks = torch.nn.functional.interpolate(masks, size=(new_H, new_W), mode='nearest')
            target['masks'] = masks.squeeze(1).byte()

        image = self.normalize(image)
        return image, target


class AttributeAugmentation:
    """
    Augmentation pipeline for attribute recognition training.

    Operates on RoI crop images (not full images).

    Args:
        input_size: Target crop size (224)
        flip_prob: Horizontal flip probability
        randaugment_n: RandAugment number of transforms
        randaugment_m: RandAugment magnitude
        random_erasing_prob: Random erasing probability
    """

    def __init__(
        self,
        input_size: int = 224,
        flip_prob: float = 0.5,
        randaugment_n: int = 2,
        randaugment_m: int = 9,
        random_erasing_prob: float = 0.25,
    ):
        self.transform = T.Compose([
            T.Resize((input_size, input_size), antialias=True),
            T.RandomHorizontalFlip(p=flip_prob),
            T.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            T.RandomErasing(p=random_erasing_prob, scale=(0.02, 0.33)),
        ])

    def __call__(self, image):
        """
        Args:
            image: PIL Image or tensor of RoI crop

        Returns:
            (C, 224, 224) normalized tensor
        """
        if isinstance(image, torch.Tensor) and image.dtype == torch.float32:
            # Already float — convert to uint8 for RandAugment
            image = (image * 255).byte()
        return self.transform(image)


class AttributeValidationAugmentation:
    """Minimal augmentation for attribute validation."""

    def __init__(self, input_size: int = 224):
        self.transform = T.Compose([
            T.Resize((input_size, input_size), antialias=True),
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __call__(self, image):
        if isinstance(image, torch.Tensor) and image.dtype == torch.float32:
            image = (image * 255).byte()
        return self.transform(image)
