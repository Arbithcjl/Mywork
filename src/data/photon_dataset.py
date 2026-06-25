from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


C_LIGHT_M_PER_NS = 0.299792458


@dataclass
class NormalizationStats:
    """Normalization statistics computed on training set only."""

    x_mean: list[float]
    x_std: list[float]
    y_mean: float
    y_std: float
    use_log1p: bool
    normalize_x: bool
    normalize_y: bool
    add_time_channel: bool
    auxiliary_channel: str

    def to_dict(self) -> dict:
        return {
            "x_mean": [float(v) for v in self.x_mean],
            "x_std": [float(v) for v in self.x_std],
            "y_mean": float(self.y_mean),
            "y_std": float(self.y_std),
            "use_log1p": bool(self.use_log1p),
            "normalize_x": bool(self.normalize_x),
            "normalize_y": bool(self.normalize_y),
            "add_time_channel": bool(self.add_time_channel),
            "auxiliary_channel": str(self.auxiliary_channel),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormalizationStats":
        # Compatible with older scalar stats.
        x_mean = d.get("x_mean", 0.0)
        x_std = d.get("x_std", 1.0)
        if not isinstance(x_mean, (list, tuple)):
            x_mean = [float(x_mean)]
        if not isinstance(x_std, (list, tuple)):
            x_std = [float(x_std)]
        return cls(
            x_mean=[float(v) for v in x_mean],
            x_std=[float(v) for v in x_std],
            y_mean=float(d.get("y_mean", 0.0)),
            y_std=float(d.get("y_std", 1.0)),
            use_log1p=bool(d.get("use_log1p", True)),
            normalize_x=bool(d.get("normalize_x", True)),
            normalize_y=bool(d.get("normalize_y", True)),
            add_time_channel=bool(d.get("add_time_channel", False)),
            auxiliary_channel=str(d.get("auxiliary_channel", "none")),
        )


def _moving_average_1d(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge padding. Input shape: (T,)."""
    window = int(window)
    if window <= 1:
        return x.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(xp, kernel, mode="valid").astype(np.float32)


def _gaussian_kernel_1d(sigma_bins: float, truncate: float = 4.0) -> np.ndarray:
    sigma_bins = max(float(sigma_bins), 1e-6)
    radius = max(1, int(truncate * sigma_bins + 0.5))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / sigma_bins) ** 2)
    k = k / (k.sum() + 1e-12)
    return k.astype(np.float32)


def _matched_filter_response(x: np.ndarray, sigma_bins: float) -> np.ndarray:
    """
    Simple Gaussian matched filter response.
    This uses only the histogram shape, not the true depth, so no label leakage.
    """
    k = _gaussian_kernel_1d(sigma_bins)
    pad = len(k) // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, k[::-1], mode="valid").astype(np.float32)


class PhotonHistogramDataset(Dataset):
    """
    Dataset for single-photon timing histograms.

    Expected npz keys:
      X: shape (N, T), photon-count histograms
      y: shape (N,), depth labels in meters

    Network input x shape: (T, C), where C can be:
      1: log/normalized histogram
      2: histogram + time coordinate
      3: histogram + time coordinate + residual or matched-filter response

    Training target:
      y_depth_m: scalar depth in meters
      y_heatmap: shape (T,), Gaussian probability distribution centered at true echo bin
    """

    def __init__(
        self,
        npz_path: str | Path,
        stats: Optional[NormalizationStats] = None,
        use_log1p: bool = True,
        normalize_x: bool = True,
        normalize_y: bool = True,
        add_time_channel: bool = True,
        auxiliary_channel: str = "residual",  # none / residual / matched_filter
        residual_window_bins: int = 51,
        matched_filter_sigma_ns: float = 1.0,
        heatmap_sigma_ns: float = 1.2,
        gate_min_ns: float = 33.5,
        gate_max_ns: float = 360.0,
    ):
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.npz_path}")

        data = np.load(self.npz_path, allow_pickle=False)
        if "X" not in data or "y" not in data:
            raise KeyError("Dataset must contain keys 'X' and 'y'.")

        self.X_raw = data["X"].astype(np.float32)
        self.y_raw = data["y"].astype(np.float32)
        self.envs = data["envs"].astype(np.float32) if "envs" in data else None
        self.hist_stats = data["hist_stats"].astype(np.float32) if "hist_stats" in data else None
        self.original_indices = data["original_indices"].astype(np.int64) if "original_indices" in data else np.arange(len(self.y_raw))
        self.bin_width_ns = float(data["bin_width_ns"]) if "bin_width_ns" in data else 1.0

        if self.X_raw.ndim != 2:
            raise ValueError(f"X must be 2D with shape (N, T), got {self.X_raw.shape}")
        if self.y_raw.ndim != 1:
            raise ValueError(f"y must be 1D with shape (N,), got {self.y_raw.shape}")
        if len(self.X_raw) != len(self.y_raw):
            raise ValueError("X and y have inconsistent sample counts.")

        self.num_bins = int(self.X_raw.shape[1])
        self.time_ns = np.arange(self.num_bins, dtype=np.float32) * float(self.bin_width_ns)
        self.depth_axis_m = C_LIGHT_M_PER_NS * self.time_ns / 2.0

        if stats is not None:
            use_log1p = stats.use_log1p
            normalize_x = stats.normalize_x
            normalize_y = stats.normalize_y
            add_time_channel = stats.add_time_channel
            auxiliary_channel = stats.auxiliary_channel

        self.use_log1p = bool(use_log1p)
        self.normalize_x = bool(normalize_x)
        self.normalize_y = bool(normalize_y)
        self.add_time_channel = bool(add_time_channel)
        self.auxiliary_channel = str(auxiliary_channel).lower()
        self.residual_window_bins = int(residual_window_bins)
        self.matched_filter_sigma_ns = float(matched_filter_sigma_ns)
        self.heatmap_sigma_ns = float(heatmap_sigma_ns)
        self.gate_min_ns = float(gate_min_ns)
        self.gate_max_ns = float(gate_max_ns)

        X_channels = self._build_input_channels(self.X_raw)

        if stats is None:
            if normalize_x:
                # Per-channel statistics over samples and time.
                x_mean = X_channels.mean(axis=(0, 1)).astype(np.float64)
                x_std = X_channels.std(axis=(0, 1)).astype(np.float64) + 1e-8
            else:
                x_mean = np.zeros(X_channels.shape[-1], dtype=np.float64)
                x_std = np.ones(X_channels.shape[-1], dtype=np.float64)

            if normalize_y:
                y_mean = float(self.y_raw.mean())
                y_std = float(self.y_raw.std() + 1e-8)
            else:
                y_mean, y_std = 0.0, 1.0

            self.stats = NormalizationStats(
                x_mean=[float(v) for v in x_mean],
                x_std=[float(v) for v in x_std],
                y_mean=y_mean,
                y_std=y_std,
                use_log1p=self.use_log1p,
                normalize_x=self.normalize_x,
                normalize_y=self.normalize_y,
                add_time_channel=self.add_time_channel,
                auxiliary_channel=self.auxiliary_channel,
            )
        else:
            self.stats = stats

        if self.normalize_x:
            mean = np.asarray(self.stats.x_mean, dtype=np.float32).reshape(1, 1, -1)
            std = np.asarray(self.stats.x_std, dtype=np.float32).reshape(1, 1, -1)
            if mean.shape[-1] != X_channels.shape[-1]:
                raise ValueError(
                    f"Stats channel count {mean.shape[-1]} does not match input channel count {X_channels.shape[-1]}."
                )
            X_channels = (X_channels - mean) / std

        self.X = X_channels.astype(np.float32)
        self.y_depth_m = self.y_raw.astype(np.float32)
        self.y_heatmap = self._build_heatmaps(self.y_raw).astype(np.float32)

    def _build_input_channels(self, X_raw: np.ndarray) -> np.ndarray:
        X = X_raw.astype(np.float32)
        if self.use_log1p:
            base = np.log1p(X)
        else:
            base = X.copy()

        channels = [base]

        if self.add_time_channel:
            denom = max(float(self.time_ns[-1]), 1e-6)
            time_coord = (self.time_ns / denom).astype(np.float32)
            channels.append(np.broadcast_to(time_coord[None, :], base.shape).astype(np.float32))

        if self.auxiliary_channel not in ("none", "", "null"):
            aux = np.empty_like(base, dtype=np.float32)
            if self.auxiliary_channel == "residual":
                for i in range(base.shape[0]):
                    bg = _moving_average_1d(base[i], self.residual_window_bins)
                    aux[i] = base[i] - bg
            elif self.auxiliary_channel == "matched_filter":
                sigma_bins = self.matched_filter_sigma_ns / max(float(self.bin_width_ns), 1e-6)
                for i in range(base.shape[0]):
                    # Use residual before matched filtering to suppress slow scattering background.
                    bg = _moving_average_1d(base[i], self.residual_window_bins)
                    residual = base[i] - bg
                    aux[i] = _matched_filter_response(residual, sigma_bins)
            else:
                raise ValueError("auxiliary_channel must be one of: none, residual, matched_filter")
            channels.append(aux)

        return np.stack(channels, axis=-1).astype(np.float32)  # (N, T, C)

    def _build_heatmaps(self, y_depth_m: np.ndarray) -> np.ndarray:
        """Build soft target distributions over time bins.

        The gate index calculation must be consistent with the trainer mask:
            t_ns >= gate_min_ns and t_ns <= gate_max_ns

        Earlier versions used floor(gate_min/bin_width), which could leave a tiny
        amount of target probability in bins later masked to -inf by the trainer.
        That makes KL/CE loss explode to 1e5~1e6 and cannot be learned away.
        """
        T = self.num_bins
        sigma_bins = max(self.heatmap_sigma_ns / max(float(self.bin_width_ns), 1e-6), 1.0)
        idx = np.arange(T, dtype=np.float32)
        heatmaps = np.zeros((len(y_depth_m), T), dtype=np.float32)

        gate_i0 = max(0, int(np.ceil(self.gate_min_ns / self.bin_width_ns)))
        gate_i1 = min(T, int(np.floor(self.gate_max_ns / self.bin_width_ns)) + 1)
        if gate_i1 <= gate_i0:
            raise ValueError(
                f"Invalid gate range: gate_min_ns={self.gate_min_ns}, "
                f"gate_max_ns={self.gate_max_ns}, bin_width_ns={self.bin_width_ns}"
            )

        gate_mask = np.zeros(T, dtype=np.float32)
        gate_mask[gate_i0:gate_i1] = 1.0

        for n, depth_m in enumerate(y_depth_m):
            true_t_ns = 2.0 * float(depth_m) / C_LIGHT_M_PER_NS
            true_bin = true_t_ns / float(self.bin_width_ns)
            h = np.exp(-0.5 * ((idx - true_bin) / sigma_bins) ** 2).astype(np.float32)
            h *= gate_mask
            s = float(h.sum())
            if s <= 0:
                tb = int(np.clip(round(true_bin), gate_i0, gate_i1 - 1))
                h[tb] = 1.0
            else:
                h /= s
            heatmaps[n] = h
        return heatmaps

    def __len__(self) -> int:
        return len(self.y_depth_m)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.X[idx]).float()                     # (T, C)
        y_depth = torch.tensor(self.y_depth_m[idx], dtype=torch.float32)  # meters
        y_heatmap = torch.from_numpy(self.y_heatmap[idx]).float()     # (T,)
        return x, y_depth, y_heatmap

    def denormalize_y(self, y):
        # Kept for compatibility with older scripts.
        if isinstance(y, torch.Tensor):
            return y * self.stats.y_std + self.stats.y_mean
        return np.asarray(y) * self.stats.y_std + self.stats.y_mean
