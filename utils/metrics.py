"""
Evaluation metrics for detection, segmentation, and attribute recognition.

Provides:
- COCO-style AP computation (wrapping pycocotools)
- Multi-label attribute mAP computation
- FLOPs and latency measurement utilities
- Memory profiling utility
"""
import time
import numpy as np
import torch
from typing import Dict, List, Optional


def compute_attribute_map(
    predictions: np.ndarray,
    targets: np.ndarray,
    per_class: bool = True,
) -> Dict[str, float]:
    """
    Compute mean Average Precision for multi-label attribute classification.

    Args:
        predictions: (N, C) array of prediction scores in [0, 1]
        targets: (N, C) binary array of ground truth
        per_class: If True, also return per-class AP

    Returns:
        Dictionary with 'mAP' and optionally 'per_class_ap'
    """
    from sklearn.metrics import average_precision_score

    num_classes = targets.shape[1]
    aps = []
    per_class_aps = {}

    for c in range(num_classes):
        # Skip classes with no positive samples
        if targets[:, c].sum() == 0:
            continue
        ap = average_precision_score(targets[:, c], predictions[:, c])
        aps.append(ap)
        if per_class:
            per_class_aps[c] = ap

    result = {"mAP": np.mean(aps) if aps else 0.0}
    if per_class:
        result["per_class_ap"] = per_class_aps
    return result


def compute_class_frequency_weights(
    targets: np.ndarray,
    num_attributes: int = 200,
) -> torch.Tensor:
    """
    Compute per-attribute re-weighting based on positive frequency.

    Rare attributes get higher weights. Uses inverse square-root frequency.

    Args:
        targets: (N, C) binary ground truth array
        num_attributes: Number of attribute classes

    Returns:
        (C,) tensor of per-class weights
    """
    pos_freq = targets.sum(axis=0) / targets.shape[0]           # (C,)
    pos_freq = np.clip(pos_freq, 1e-6, 1.0)                     # Avoid div-by-zero
    weights = 1.0 / np.sqrt(pos_freq)
    weights = weights / weights.mean()                           # Normalize to mean=1
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def measure_flops(model: torch.nn.Module, input_shape=(1, 3, 800, 800)) -> int:
    """
    Estimate FLOPs of a model using fvcore.

    Args:
        model: PyTorch model
        input_shape: Input tensor shape

    Returns:
        Total FLOPs (int)
    """
    try:
        from fvcore.nn import FlopCountAnalysis
        dummy_input = torch.randn(*input_shape).to(next(model.parameters()).device)
        flops = FlopCountAnalysis(model, dummy_input)
        return flops.total()
    except ImportError:
        print("fvcore not installed — cannot compute FLOPs")
        return -1


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    input_shape=(1, 3, 800, 800),
    num_warmup: int = 10,
    num_runs: int = 50,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Measure inference latency statistics.

    Returns:
        Dict with 'mean_ms', 'std_ms', 'median_ms'
    """
    model.eval()
    dummy = torch.randn(*input_shape).to(device)

    # Warmup
    for _ in range(num_warmup):
        _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()

    times = []
    for _ in range(num_runs):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    times = np.array(times)
    return {
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "median_ms": float(np.median(times)),
    }


@torch.no_grad()
def measure_peak_memory(
    model: torch.nn.Module,
    input_shape=(1, 3, 800, 800),
) -> float:
    """
    Measure peak GPU memory during inference.

    Returns:
        Peak memory in MB
    """
    if not torch.cuda.is_available():
        return -1.0

    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    dummy = torch.randn(*input_shape).to(device)
    _ = model(dummy)
    torch.cuda.synchronize()

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return peak_mb
