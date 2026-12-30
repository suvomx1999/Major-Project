"""
Comparison Experiment: Fixed vs Adaptive Window Attention.

Runs the four configurations specified in the paper:

| Config       | Window Size              | Description                     |
|-------------|-------------------------|---------------------------------|
| fixed-7     | 7×7 everywhere          | Baseline (standard Swin-T)      |
| fixed-14    | 14×14 everywhere        | Larger receptive field           |
| adaptive-A  | Per-layer adaptive (4-14)| Approach A                      |
| adaptive-B  | Per-region adaptive (4-14)| Approach B (optional)           |

Evaluates each on:
    - Box AP, Mask AP on COCO val subset
    - Attribute mAP (after re-training attribute head on new features)
    - Average predicted window size (for adaptive configs)
    - FLOPs and wall-clock inference time
    - Memory usage (peak GPU memory at 800×800)

Outputs a LaTeX-ready comparison table for the paper.
"""
import os
import sys
import json
import time
import torch
import numpy as np
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.default import get_config
from training.train_detector import DetectionModel
from utils.metrics import measure_flops, measure_latency, measure_peak_memory


CONFIGS = {
    "fixed-7": {
        "backbone.adaptive_window": False,
        "backbone.window_size": 7,
    },
    "fixed-14": {
        "backbone.adaptive_window": False,
        "backbone.window_size": 14,
    },
    "adaptive-A": {
        "backbone.adaptive_window": True,
        "backbone.adaptive_approach": "A",
        "backbone.adaptive_w_min": 4,
        "backbone.adaptive_w_max": 14,
    },
    "adaptive-B": {
        "backbone.adaptive_window": True,
        "backbone.adaptive_approach": "B",
        "backbone.adaptive_w_min": 4,
        "backbone.adaptive_w_max": 14,
        "backbone.adaptive_grid_size": 2,
    },
}


def run_comparison(
    device: str = "cuda",
    input_size: int = 800,
    output_dir: str = "experiments/results",
):
    """
    Run the full comparison experiment.

    For each configuration:
        1. Build model
        2. Measure FLOPs
        3. Measure inference latency
        4. Measure memory usage
        5. (If trained weights available) Evaluate AP metrics

    Results are saved to JSON and formatted as a LaTeX table.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for config_name, overrides in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"Configuration: {config_name}")
        print(f"{'='*60}")

        cfg = get_config(**overrides)
        model = DetectionModel(cfg)
        model.eval()

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {num_params:,}")

        result = {
            "config_name": config_name,
            "num_params": num_params,
            "overrides": {k: str(v) for k, v in overrides.items()},
        }

        if torch.cuda.is_available() and device == "cuda":
            model = model.to(device)

            # FLOPs
            print("  Measuring FLOPs...")
            try:
                flops = measure_flops(model, input_shape=(1, 3, input_size, input_size))
                result["flops"] = flops
                print(f"  FLOPs: {flops / 1e9:.2f} GFLOPs")
            except Exception as e:
                result["flops"] = -1
                print(f"  FLOPs: Error ({e})")

            # Latency
            print("  Measuring latency...")
            try:
                latency = measure_latency(
                    model, input_shape=(1, 3, input_size, input_size),
                    device=device,
                )
                result["latency_ms"] = latency
                print(f"  Latency: {latency['mean_ms']:.1f} ± {latency['std_ms']:.1f} ms")
            except Exception as e:
                result["latency_ms"] = {"mean_ms": -1, "std_ms": -1}
                print(f"  Latency: Error ({e})")

            # Memory
            print("  Measuring memory...")
            try:
                peak_mb = measure_peak_memory(model, input_shape=(1, 3, input_size, input_size))
                result["peak_memory_mb"] = peak_mb
                print(f"  Peak memory: {peak_mb:.1f} MB")
            except Exception as e:
                result["peak_memory_mb"] = -1
                print(f"  Memory: Error ({e})")

            model = model.cpu()
        else:
            print("  (GPU not available — skipping perf measurements)")
            result["flops"] = -1
            result["latency_ms"] = {"mean_ms": -1}
            result["peak_memory_mb"] = -1

        # Adaptive window stats
        if overrides.get("backbone.adaptive_window"):
            print("  Checking adaptive window sizes...")
            with torch.no_grad():
                dummy = torch.randn(1, 3, 56, 56)
                if hasattr(model.backbone, 'forward'):
                    feats, info = model.backbone(dummy)
                    result["mean_window_size"] = info.get("mean_window_size", -1)
                    print(f"  Mean window size: {result['mean_window_size']:.2f}")
        else:
            ws = overrides.get("backbone.window_size", 7)
            result["mean_window_size"] = ws
            print(f"  Window size: {ws} (fixed)")

        # Placeholder for AP metrics (would be filled after training)
        result["box_ap"] = "—"
        result["mask_ap"] = "—"
        result["attr_map"] = "—"

        results[config_name] = result

    # Save results
    results_path = os.path.join(output_dir, "window_comparison.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # Generate LaTeX table
    latex = generate_latex_table(results)
    latex_path = os.path.join(output_dir, "window_comparison_table.tex")
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"LaTeX table saved to {latex_path}")

    return results


def generate_latex_table(results: Dict) -> str:
    """Generate a publication-ready LaTeX table from results."""
    header = r"""
\begin{table}[t]
\centering
\caption{Comparison of fixed vs.\ content-adaptive window attention
strategies on COCO val subset. All models use Swin-T backbone with FPN.}
\label{tab:window_comparison}
\begin{tabular}{lcccccc}
\toprule
Config & Win.\ Size & Box AP & Mask AP & Attr.\ mAP & Latency (ms) & Memory (MB) \\
\midrule
"""
    rows = []
    for name, r in results.items():
        ws = r.get("mean_window_size", "—")
        if isinstance(ws, float):
            ws = f"{ws:.1f}"
        lat = r.get("latency_ms", {}).get("mean_ms", -1)
        lat_str = f"{lat:.1f}" if lat > 0 else "—"
        mem = r.get("peak_memory_mb", -1)
        mem_str = f"{mem:.0f}" if mem > 0 else "—"

        row = f"{name} & {ws} & {r['box_ap']} & {r['mask_ap']} & {r['attr_map']} & {lat_str} & {mem_str}"
        rows.append(row)

    body = " \\\\\n".join(rows)
    footer = r"""
\\
\bottomrule
\end{tabular}
\end{table}
"""
    return header + body + footer


if __name__ == '__main__':
    run_comparison(device="cpu", input_size=800)
