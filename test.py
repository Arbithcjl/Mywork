from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.configs.config import load_config_with_overrides
from src.data.photon_dataset import C_LIGHT_M_PER_NS, PhotonHistogramDataset, NormalizationStats
from src.models.model_factory import build_model
from src.utils.metrics import regression_metrics
from src.utils.seed import get_device, set_seed
from src.visualization.plots import plot_test_results, plot_sample_predictions
import time

def safe_torch_load(path: str | Path, device):
    """Compatible with PyTorch 2.6+ weights_only behavior."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def build_dataset(path: str, data_cfg: dict, stats):
    return PhotonHistogramDataset(
        path,
        stats=stats,
        use_log1p=data_cfg.get("use_log1p", True),
        normalize_x=data_cfg.get("normalize_x", True),
        normalize_y=data_cfg.get("normalize_y", True),
        add_time_channel=data_cfg.get("add_time_channel", True),
        auxiliary_channel=data_cfg.get("auxiliary_channel", "residual"),
        residual_window_bins=data_cfg.get("residual_window_bins", 51),
        matched_filter_sigma_ns=data_cfg.get("matched_filter_sigma_ns", 1.0),
        heatmap_sigma_ns=data_cfg.get("heatmap_sigma_ns", 1.2),
        gate_min_ns=data_cfg.get("gate_min_ns", 30.0),
        gate_max_ns=data_cfg.get("gate_max_ns", 360.0),
    )


@torch.no_grad()
def predict(model, loader, device, bin_width_ns: float, gate_min_ns: float, gate_max_ns: float):
    model.eval()
    preds_soft, preds_argmax, targets, max_probs = [], [], [], []

    for x, y_depth_m, _ in loader:
        x = x.to(device)
        logits = model(x)

        T = logits.shape[-1]
        t_ns = torch.arange(T, device=device, dtype=torch.float32) * float(bin_width_ns)
        depth_axis = C_LIGHT_M_PER_NS * t_ns / 2.0
        mask = (t_ns >= float(gate_min_ns)) & (t_ns <= float(gate_max_ns))
        logits = logits.masked_fill(~mask.unsqueeze(0), -1.0e9)
        prob = torch.softmax(logits, dim=-1)

        pred_soft = torch.sum(prob * depth_axis.unsqueeze(0), dim=-1)
        argmax_idx = torch.argmax(prob, dim=-1)
        pred_argmax = depth_axis[argmax_idx]
        max_prob = torch.max(prob, dim=-1).values

        preds_soft.append(pred_soft.cpu().numpy())
        preds_argmax.append(pred_argmax.cpu().numpy())
        targets.append(y_depth_m.numpy())
        max_probs.append(max_prob.cpu().numpy())

    return (
        np.concatenate(preds_soft),
        np.concatenate(preds_argmax),
        np.concatenate(targets),
        np.concatenate(max_probs),
    )


def main() -> None:
    config, _ = load_config_with_overrides("configs/photon_config.yaml")
    seed_cfg = config["project"].get("train_seed", 2026)
    if seed_cfg is None or str(seed_cfg).lower() == "random":
        test_seed = int(time.time() * 1000) % 1_000_000_000
    else:
        test_seed = int(seed_cfg)
    print("Testing seed:", test_seed)

    set_seed(test_seed)
    device = get_device(config["project"].get("device", "auto"))
    print("Using device:", device)

    ckpt_path = Path(config["output"]["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = safe_torch_load(ckpt_path, device)
    stats = NormalizationStats.from_dict(checkpoint["stats"])

    # Use the data config stored in checkpoint when available, preventing train-test preprocessing mismatch.
    data_cfg = checkpoint.get("data_config", config["data"])
    test_dataset = build_dataset(config["data"]["test_path"], data_cfg, stats=stats)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["data"].get("batch_size", 16),
        shuffle=False,
        num_workers=config["data"].get("num_workers", 0),
    )

    model = build_model({**config, "model": checkpoint.get("model_config", config["model"])}).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    y_pred_soft, y_pred_argmax, y_true, max_prob = predict(
        model,
        test_loader,
        device,
        bin_width_ns=float(test_dataset.bin_width_ns),
        gate_min_ns=float(data_cfg.get("gate_min_ns", config["data"].get("gate_min_ns", 33.5))),
        gate_max_ns=float(data_cfg.get("gate_max_ns", config["data"].get("gate_max_ns", 360.0))),
    )

    metrics_soft = regression_metrics(y_true, y_pred_soft)
    metrics_argmax = regression_metrics(y_true, y_pred_argmax)

    print("\nTest metrics, soft-argmax:")
    for k, v in metrics_soft.items():
        print(f"  {k}: {v:.6f}")
    print("\nTest metrics, argmax:")
    for k, v in metrics_argmax.items():
        print(f"  {k}: {v:.6f}")

    rows = []
    for i, (true_d, pred_soft, pred_arg, pmax) in enumerate(zip(y_true, y_pred_soft, y_pred_argmax, max_prob)):
        rows.append({
            "test_sample_idx": i,
            "original_sample_idx": int(test_dataset.original_indices[i]),
            "true_depth_m": float(true_d),
            "pred_depth_m": float(pred_arg),
            "pred_depth_argmax_m": float(pred_arg),
            "pred_depth_soft_m": float(pred_soft),
            "error_m": float(pred_arg - true_d),
            "abs_error_m": float(abs(pred_arg - true_d)),
            "soft_error_m": float(pred_soft - true_d),
            "soft_abs_error_m": float(abs(pred_soft - true_d)),
            "max_probability": float(pmax),
        })

    df = pd.DataFrame(rows)
    result_path = Path(config["output"]["test_result_csv"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print("\nSample predictions:")
    print(df.head(20).to_string(index=False))
    print("\nSaved test results to:", result_path)

    plot_test_results(result_path, config["output"]["figure_dir"])
    plot_sample_predictions(test_dataset, y_true, y_pred_argmax, config["output"]["figure_dir"], num_samples=5)
    print("Saved figures to:", config["output"]["figure_dir"])


if __name__ == "__main__":
    main()
