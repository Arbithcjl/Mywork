from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader

from src.configs.config import load_config_with_overrides, save_config
from src.data.photon_dataset import PhotonHistogramDataset
from src.models.model_factory import build_model
from src.trainers.trainer import DepthTrainer
from src.utils.seed import get_device, set_seed
import time

def build_dataset(path: str, data_cfg: dict, stats=None):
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


def main() -> None:
    config, _ = load_config_with_overrides("configs/photon_config.yaml")

    seed_cfg = config["project"].get("train_seed", 2026)
    if seed_cfg is None or str(seed_cfg).lower() == "random":
        train_seed = int(time.time() * 1000) % 1_000_000_000
    else:
        train_seed = int(seed_cfg)
    print("Training seed:", train_seed)

    set_seed(train_seed)

    config["project"]["actual_seed"] = train_seed

    device = get_device(config["project"].get("device", "auto"))
    print("Using device:", device)

    out_dir = Path(config["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, out_dir / "used_config.yaml")

    data_cfg = config["data"]
    train_dataset = build_dataset(data_cfg["train_path"], data_cfg, stats=None)
    val_dataset = build_dataset(data_cfg["val_path"], data_cfg, stats=train_dataset.stats)

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))
    print("Raw X shape:", train_dataset.X_raw.shape)
    print("Model input shape per sample:", train_dataset.X[0].shape)
    print("Depth range train:", float(train_dataset.y_raw.min()), "~", float(train_dataset.y_raw.max()))
    print("Input channel stats mean:", train_dataset.stats.x_mean)
    print("Input channel stats std :", train_dataset.stats.x_std)

    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 16),
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg.get("batch_size", 16),
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=True,
    )

    model = build_model(config).to(device)
    print(model)

    trainer = DepthTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_dataset=train_dataset,
        config=config,
        device=device,
    )
    trainer.train()


if __name__ == "__main__":
    main()
