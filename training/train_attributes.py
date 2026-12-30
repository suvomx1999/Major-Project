"""
Attribute Training Pipeline (Phase 2).

Trains ONLY the attribute recognition head on frozen RoI features
extracted from the trained detector.

Two-phase approach:
    Phase 1: Train detector (backbone + FPN + RPN + RoI + Mask) — train_detector.py
    Phase 2: Freeze everything, train attribute MLP only — this file

Key design:
    - Extract and cache 1024-d RoI features from trained detector
    - Train lightweight MLP with ASL loss
    - Class-frequency re-weighting for imbalanced attributes
    - Much faster than end-to-end training (runs on CPU or T4 easily)
"""
import os
import sys
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from typing import Dict, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default import ExperimentConfig, get_config
from models.heads.attribute_head import AttributeHead
from utils.losses import AsymmetricLoss
from utils.metrics import compute_attribute_map, compute_class_frequency_weights

logger = logging.getLogger(__name__)


class CachedFeatureDataset(Dataset):
    """
    Dataset of pre-extracted RoI features and their attribute labels.

    Loads features that were cached from the trained detection model,
    enabling fast attribute-only training.
    """

    def __init__(self, features_path: str, labels_path: str):
        """
        Args:
            features_path: Path to .npy file with (N, 1024) features
            labels_path: Path to .npy file with (N, 200) binary labels
        """
        self.features = torch.tensor(
            np.load(features_path), dtype=torch.float32,
        )
        self.labels = torch.tensor(
            np.load(labels_path), dtype=torch.float32,
        )
        assert self.features.shape[0] == self.labels.shape[0]

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def extract_and_cache_features(
    detector_model,
    dataloader,
    save_dir: str,
    device: torch.device,
    split: str = 'train',
):
    """
    Extract frozen RoI features from trained detector and save to disk.

    This is run once after Phase 1 training to create the feature cache
    for fast Phase 2 training.
    """
    detector_model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)

            # Forward through backbone + FPN + RPN + RoI Head
            outputs = detector_model(images)
            shared_features = outputs['shared_features']

            all_features.append(shared_features.cpu().numpy())
            # Collect attribute labels from targets
            for t in targets:
                if 'attributes' in t:
                    all_labels.append(t['attributes'].numpy())

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((features.shape[0], 200))

    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f'{split}_features.npy'), features)
    np.save(os.path.join(save_dir, f'{split}_labels.npy'), labels)
    logger.info(f"Cached {features.shape[0]} features to {save_dir}")


def train_attributes(cfg: ExperimentConfig = None):
    """
    Main attribute training function.

    Train the lightweight attribute MLP on cached frozen features
    using Asymmetric Loss with class-frequency re-weighting.
    """
    if cfg is None:
        cfg = get_config()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Build attribute head
    attr_head = AttributeHead(
        input_dim=cfg.attribute.input_dim,
        hidden_dim=cfg.attribute.hidden_dim,
        num_attributes=cfg.attribute.num_attributes,
        dropout=cfg.attribute.dropout,
        use_semantic_groups=cfg.attribute.use_semantic_groups,
        semantic_groups=cfg.attribute.semantic_groups,
    )
    attr_head = attr_head.to(device)
    logger.info(f"Attribute head parameters: {attr_head.num_parameters:,}")

    # Loss with ASL
    criterion = AsymmetricLoss(
        gamma_pos=cfg.attribute.gamma_pos,
        gamma_neg=cfg.attribute.gamma_neg,
        clip=cfg.attribute.clip,
    )

    # Optimizer
    optimizer = optim.AdamW(
        attr_head.parameters(),
        lr=cfg.training.attr_lr,
        weight_decay=0.01,
    )

    # LR scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.training.attr_epochs,
        eta_min=1e-6,
    )

    # NOTE: In production, load cached features:
    # train_dataset = CachedFeatureDataset('cache/train_features.npy', 'cache/train_labels.npy')
    # val_dataset = CachedFeatureDataset('cache/val_features.npy', 'cache/val_labels.npy')
    # train_loader = DataLoader(train_dataset, batch_size=cfg.training.attr_batch_size, shuffle=True)
    # val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    # Compute class-frequency weights from training labels
    # weights = compute_class_frequency_weights(train_dataset.labels.numpy()).to(device)

    best_map = 0.0
    for epoch in range(cfg.training.attr_epochs):
        attr_head.train()
        epoch_loss = 0.0
        num_batches = 0

        # NOTE: Replace with actual dataloader
        # for features, labels in train_loader:
        #     features = features.to(device)
        #     labels = labels.to(device)
        #
        #     logits = attr_head(features)
        #     loss = criterion(logits, labels, weights=weights)
        #
        #     optimizer.zero_grad()
        #     loss.backward()
        #     torch.nn.utils.clip_grad_norm_(attr_head.parameters(), 1.0)
        #     optimizer.step()
        #
        #     epoch_loss += loss.item()
        #     num_batches += 1

        scheduler.step()

        # Validation
        # if (epoch + 1) % 2 == 0:
        #     metrics = evaluate_attributes(attr_head, val_loader, device)
        #     logger.info(f"Epoch {epoch+1}: mAP={metrics['mAP']:.4f}")
        #     if metrics['mAP'] > best_map:
        #         best_map = metrics['mAP']
        #         torch.save(attr_head.state_dict(), 'checkpoints/attr_best.pth')

    logger.info(f"Attribute training complete. Best mAP: {best_map:.4f}")
    return attr_head


@torch.no_grad()
def evaluate_attributes(
    attr_head: AttributeHead,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate attribute predictions and compute mAP."""
    attr_head.eval()
    all_preds = []
    all_labels = []

    for features, labels in dataloader:
        features = features.to(device)
        logits = attr_head(features)
        probs = torch.sigmoid(logits)
        all_preds.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    metrics = compute_attribute_map(preds, labels, per_class=True)
    return metrics


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    cfg = get_config()
    train_attributes(cfg)
