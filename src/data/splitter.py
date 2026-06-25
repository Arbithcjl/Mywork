from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


def split_npz_dataset(
    raw_npz_path: str | Path,
    split_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 2026,
) -> Dict[str, Path]:
    raw_npz_path = Path(raw_npz_path)
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.")

    data = np.load(raw_npz_path, allow_pickle=False)
    if "X" not in data or "y" not in data:
        raise KeyError("Raw dataset must contain 'X' and 'y'.")

    X = data["X"]
    y = data["y"]
    N = len(y)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(N)

    train_len = int(N * train_ratio)
    val_len = int(N * val_ratio)
    train_idx = indices[:train_len]
    val_idx = indices[train_len:train_len + val_len]
    test_idx = indices[train_len + val_len:]

    keys_to_keep = [k for k in data.files if k not in []]

    def save_subset(name: str, idx: np.ndarray) -> Path:
        out = {"original_indices": idx.astype(np.int64)}
        for key in keys_to_keep:
            arr = data[key]
            if key in ["X", "y", "envs", "hist_stats"] and len(arr) == N:
                out[key] = arr[idx]
            elif key not in ["original_indices"]:
                out[key] = arr
        path = split_dir / f"{name}.npz"
        np.savez_compressed(path, **out)
        return path

    train_path = save_subset("train", train_idx)
    val_path = save_subset("val", val_idx)
    test_path = save_subset("test", test_idx)
    np.savez_compressed(
        split_dir / "split_indices.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    return {"train": train_path, "val": val_path, "test": test_path}
