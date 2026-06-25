from __future__ import annotations

from src.configs.config import load_config_with_overrides
from src.data.splitter import split_npz_dataset
from src.utils.seed import set_seed

def main() -> None:
    config, _ = load_config_with_overrides("configs/photon_config.yaml")
    set_seed(config["project"].get("seed", 2026))
    paths = split_npz_dataset(
        raw_npz_path=config["data"]["raw_npz_path"],
        split_dir=config["data"]["split_dir"],
        train_ratio=config["data"].get("train_ratio", 0.7),
        val_ratio=config["data"].get("val_ratio", 0.15),
        test_ratio=config["data"].get("test_ratio", 0.15),
        seed=config["project"].get("seed", 2026),
    )
    print("Dataset split completed:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
