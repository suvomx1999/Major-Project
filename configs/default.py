"""
Master configuration for the research project.
All hyperparameters and architectural choices are centralized here
for reproducibility — a core requirement for any research paper.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class BackboneConfig:
    name: str = "swin_tiny"
    pretrained: bool = True
    # Swin-T output channels at each stage
    out_channels: Tuple[int, ...] = (96, 192, 384, 768)
    # Window attention
    window_size: int = 7
    # Content-adaptive window attention
    adaptive_window: bool = False
    adaptive_approach: str = "A"          # "A" (per-layer) or "B" (per-region)
    adaptive_w_min: int = 4
    adaptive_w_max: int = 14
    adaptive_grid_size: int = 2           # For approach B: 2x2 or 3x3 super-regions
    adaptive_reg_lambda: float = 0.1      # Regularization weight for window sizes


@dataclass
class FPNConfig:
    in_channels_list: Tuple[int, ...] = (96, 192, 384, 768)
    out_channels: int = 256
    extra_levels: int = 0                 # Set to 2 for P6, P7 (RetinaNet-style)


@dataclass
class RPNConfig:
    in_channels: int = 256
    anchor_sizes: Tuple[Tuple[int, ...], ...] = (
        (32,), (64,), (128,), (256,), (512,),
    )
    aspect_ratios: Tuple[float, ...] = (0.5, 1.0, 2.0)
    nms_thresh: float = 0.7
    pre_nms_top_n_train: int = 2000
    post_nms_top_n_train: int = 1000
    pre_nms_top_n_test: int = 1000
    post_nms_top_n_test: int = 1000
    batch_size_per_image: int = 256       # Anchors sampled per image
    positive_fraction: float = 0.5


@dataclass
class RoIHeadConfig:
    # Box head
    roi_output_size: int = 7
    roi_sampling_ratio: int = 2
    fc_dim: int = 1024
    num_classes: int = 81                  # COCO: 80 + background
    # Mask head
    mask_roi_output_size: int = 14
    mask_channels: int = 256
    mask_num_convs: int = 4
    mask_output_size: int = 28


@dataclass
class Mask2FormerConfig:
    enabled: bool = False                  # Config flag: False = Mask R-CNN, True = Mask2Former
    num_queries: int = 100
    hidden_dim: int = 256
    num_decoder_layers: int = 6
    num_heads: int = 8
    dim_feedforward: int = 2048
    num_classes: int = 80                  # No background class — Hungarian matching


@dataclass
class AttributeConfig:
    num_attributes: int = 200
    input_dim: int = 1024                  # From box head FC
    hidden_dim: int = 512
    dropout: float = 0.3
    # ASL loss parameters
    gamma_pos: float = 0.0
    gamma_neg: float = 4.0
    clip: float = 0.05
    # Semantic grouping
    use_semantic_groups: bool = False
    semantic_groups: Optional[dict] = None  # e.g. {"color": [0..30], "material": [31..60], ...}


@dataclass
class AugmentationConfig:
    # Detection augmentations
    det_min_sizes: List[int] = field(default_factory=lambda: [480, 512, 544, 576, 608, 640])
    det_max_size: int = 1333
    det_flip_prob: float = 0.5
    det_brightness: float = 0.2
    det_contrast: float = 0.2
    det_saturation: float = 0.2
    # Attribute augmentations
    attr_input_size: int = 224
    attr_flip_prob: float = 0.5
    attr_randaugment_n: int = 2
    attr_randaugment_m: int = 9
    attr_random_erasing_prob: float = 0.25
    # ImageNet normalization
    pixel_mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    pixel_std: Tuple[float, ...] = (0.229, 0.224, 0.225)


@dataclass
class TrainingConfig:
    # Optimizer
    optimizer: str = "adamw"
    backbone_lr: float = 1e-4
    head_lr: float = 2e-4
    weight_decay: float = 0.05
    # LR schedule
    lr_schedule: str = "cosine"
    warmup_steps: int = 500
    # Batch
    batch_size: int = 2
    gradient_accumulation_steps: int = 4   # Effective batch size = 8
    # Epochs
    num_epochs: int = 12                   # 1x schedule; set 24 for 2x
    val_interval: int = 2
    # Mixed precision
    use_amp: bool = True
    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9999
    # Gradient clipping
    max_grad_norm: float = 1.0
    # Attribute training (Phase 2)
    attr_epochs: int = 20
    attr_lr: float = 1e-3
    attr_batch_size: int = 64
    # Paths
    data_root: str = "data/coco"
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    # Reproducibility
    seed: int = 42


@dataclass
class ExperimentConfig:
    """Top-level config aggregating all sub-configs."""
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    fpn: FPNConfig = field(default_factory=FPNConfig)
    rpn: RPNConfig = field(default_factory=RPNConfig)
    roi_head: RoIHeadConfig = field(default_factory=RoIHeadConfig)
    mask2former: Mask2FormerConfig = field(default_factory=Mask2FormerConfig)
    attribute: AttributeConfig = field(default_factory=AttributeConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # Detection head mode
    @property
    def detection_head(self) -> str:
        return "mask2former" if self.mask2former.enabled else "mask_rcnn"


def get_config(**overrides) -> ExperimentConfig:
    """Create config with optional overrides for experiments."""
    cfg = ExperimentConfig()
    for key, value in overrides.items():
        parts = key.split(".")
        obj = cfg
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
    return cfg
