from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_training_curves(log_csv: str | Path, figure_dir: str | Path) -> None:
    log_csv = Path(log_csv)
    if not log_csv.exists():
        return
    fig_dir = ensure_dir(figure_dir)
    df = pd.read_csv(log_csv)
    if df.empty:
        return

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], label="Train loss")
    plt.plot(df["epoch"], df["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "loss_curve.png", dpi=200)
    plt.close()

    if "val_mae_argmax_m" in df.columns and "val_rmse_argmax_m" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(df["epoch"], df["val_mae_argmax_m"], label="Val MAE argmax")
        plt.plot(df["epoch"], df["val_rmse_argmax_m"], label="Val RMSE argmax")
        if "val_mae_soft_m" in df.columns:
            plt.plot(df["epoch"], df["val_mae_soft_m"], label="Val MAE soft")
        plt.xlabel("Epoch")
        plt.ylabel("Error / m")
        plt.title("Validation distance error")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "val_error_curve.png", dpi=200)
        plt.close()


def plot_test_results(result_csv: str | Path, figure_dir: str | Path) -> None:
    result_csv = Path(result_csv)
    if not result_csv.exists():
        return
    fig_dir = ensure_dir(figure_dir)
    df = pd.read_csv(result_csv)
    if df.empty:
        return

    y_true = df["true_depth_m"].to_numpy()
    y_pred = df["pred_depth_m"].to_numpy()
    err = df["error_m"].to_numpy()

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=25, alpha=0.75)
    mn = min(float(y_true.min()), float(y_pred.min()))
    mx = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([mn, mx], [mn, mx], "k--", linewidth=1.2, label="Ideal")
    plt.xlabel("True depth / m")
    plt.ylabel("Predicted depth / m")
    plt.title("Predicted vs true depth")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "pred_vs_true.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(err, bins=30, edgecolor="black", alpha=0.75)
    plt.axvline(0, color="k", linestyle="--", linewidth=1.2)
    plt.xlabel("Error / m")
    plt.ylabel("Count")
    plt.title("Test error distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "error_histogram.png", dpi=200)
    plt.close()


def plot_sample_predictions(dataset, y_true, y_pred, figure_dir: str | Path, num_samples: int = 5) -> None:
    fig_dir = ensure_dir(figure_dir)
    if len(dataset) == 0:
        return
    rng = np.random.default_rng(2026)
    idxs = rng.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    t = np.arange(dataset.X_raw.shape[1]) * dataset.bin_width_ns
    for idx in idxs:
        hist = dataset.X_raw[idx]
        plt.figure(figsize=(10, 4))
        plt.step(t, hist, where="mid", linewidth=1.0)
        plt.xlabel("Time / ns")
        plt.ylabel("Photon counts")
        plt.title(f"Sample {idx}: true={y_true[idx]:.2f} m, pred={y_pred[idx]:.2f} m")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / f"sample_hist_{idx}.png", dpi=200)
        plt.close()
