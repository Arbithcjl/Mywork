from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)


def update_nested(config: Dict[str, Any], key_path: str, value: Any) -> None:
    """Update config by a dotted key, e.g. data.batch_size=32."""
    keys = key_path.split(".")
    cur = config
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def parse_unknown_overrides(unknown_args: list[str]) -> dict[str, Any]:
    """
    Parse CLI overrides like:
      --data.batch_size 32 --training.epochs 50 --data.use_log1p false
    """
    overrides = {}
    i = 0
    while i < len(unknown_args):
        key = unknown_args[i]
        if not key.startswith("--"):
            i += 1
            continue
        key = key[2:]
        if i + 1 >= len(unknown_args):
            raise ValueError(f"Missing value for override --{key}")
        raw = unknown_args[i + 1]
        value = _parse_value(raw)
        overrides[key] = value
        i += 2
    return overrides


def _parse_value(raw: str) -> Any:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none" or low == "null":
        return None
    try:
        if "." in raw or "e" in low:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def get_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=str,
        default="configs/photon_config.yaml",
        help="Path to YAML config file.",
    )
    return parser


def load_config_with_overrides(description: str):
    parser = get_arg_parser(description)
    args, unknown = parser.parse_known_args()
    config = load_config(args.config)
    overrides = parse_unknown_overrides(unknown)
    for key, value in overrides.items():
        update_nested(config, key, value)
    return config, args
