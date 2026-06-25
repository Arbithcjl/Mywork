from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.utils.metrics import regression_metrics
from src.visualization.plots import plot_training_curves


C_LIGHT_M_PER_NS = 0.299792458


class DepthTrainer:
    """Trainer for heatmap-based photon echo localization."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_dataset,
        config: dict,
        device: torch.device,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.train_dataset = train_dataset
        self.config = config
        self.device = device
        self.training_cfg = config["training"]
        self.data_cfg = config["data"]
        self.output_cfg = config["output"]

        self.output_dir = Path(self.output_cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir = Path(self.output_cfg["figure_dir"])
        self.figure_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.writer = None
        if self.output_cfg.get("use_tensorboard", True):
            self.writer = SummaryWriter(log_dir=self.output_cfg["tensorboard_dir"])

        self.bin_width_ns = float(train_dataset.bin_width_ns)
        self.gate_min_ns = float(self.data_cfg.get("gate_min_ns", 33.5))
        self.gate_max_ns = float(self.data_cfg.get("gate_max_ns", 360.0))
        self.depth_loss_weight = float(self.training_cfg.get("depth_loss_weight", 0.2))
        self.depth_loss_normalized = bool(self.training_cfg.get("depth_loss_normalized", True))

        self.best_val_loss = float("inf")
        self.no_improve_epochs = 0
        self.history = []

    def _build_optimizer(self):
        opt_name = self.training_cfg.get("optimizer", "adamw").lower()
        lr = self.training_cfg["learning_rate"]
        wd = self.training_cfg.get("weight_decay", 0.0)
        if opt_name == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        if opt_name == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    def _build_scheduler(self):
        sched_name = self.training_cfg.get("scheduler", "plateau")
        if sched_name is None or str(sched_name).lower() == "none":
            return None
        if str(sched_name).lower() == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.training_cfg.get("scheduler_factor", 0.5),
                patience=self.training_cfg.get("scheduler_patience", 8),
            )
        raise ValueError(f"Unsupported scheduler: {sched_name}")

    def _depth_axis(self, num_bins: int) -> torch.Tensor:
        t_ns = torch.arange(num_bins, device=self.device, dtype=torch.float32) * self.bin_width_ns
        return C_LIGHT_M_PER_NS * t_ns / 2.0

    def _gate_mask(self, num_bins: int) -> torch.Tensor:
        t_ns = torch.arange(num_bins, device=self.device, dtype=torch.float32) * self.bin_width_ns
        return (t_ns >= self.gate_min_ns) & (t_ns <= self.gate_max_ns)

    def _masked_logits(self, logits: torch.Tensor) -> torch.Tensor:
        mask = self._gate_mask(logits.shape[-1]).unsqueeze(0)
        # -1e4 is sufficiently small for softmax while avoiding enormous losses
        # if a target distribution has tiny numerical mass outside the gate.
        return logits.masked_fill(~mask, -1.0e4)

    def _masked_target_heatmap(self, y_heatmap: torch.Tensor, num_bins: int) -> torch.Tensor:
        """Mask and renormalize target heatmaps with the exact trainer gate.

        This keeps the loss finite even when dataset/config gate rounding differs
        by one bin. It also guarantees zero supervision outside the global task gate.
        """
        mask = self._gate_mask(num_bins).unsqueeze(0).to(y_heatmap.device)
        target = y_heatmap * mask.float()
        denom = target.sum(dim=-1, keepdim=True)
        if torch.any(denom <= 0):
            # Fallback: put a one-hot target at the nearest valid bin from y_depth
            # is not available here, so use uniform over the gate. This should not
            # happen for normal 5~50 m labels.
            target = mask.float().expand_as(y_heatmap)
            denom = target.sum(dim=-1, keepdim=True)
        target = target / denom.clamp_min(1e-12)
        return target

    def _predict_depths(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return soft depth, argmax depth and probability distribution."""
        logits = self._masked_logits(logits)
        prob = torch.softmax(logits, dim=-1)
        depth_axis = self._depth_axis(logits.shape[-1]).unsqueeze(0)
        pred_soft = torch.sum(prob * depth_axis, dim=-1)
        pred_idx = torch.argmax(prob, dim=-1)
        pred_argmax = depth_axis.squeeze(0)[pred_idx]
        return pred_soft, pred_argmax, prob

    def _compute_loss(self, logits: torch.Tensor, y_depth_m: torch.Tensor, y_heatmap: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        masked_logits = self._masked_logits(logits)
        log_prob = F.log_softmax(masked_logits, dim=-1)

        # Soft-label cross entropy over time bins.
        # Expected initial scale is about log(number_of_valid_bins), usually 6~7,
        # not 1e5~1e6.
        target_heatmap = self._masked_target_heatmap(y_heatmap, logits.shape[-1])
        heatmap_loss = -(target_heatmap * log_prob).sum(dim=-1).mean()

        pred_soft, pred_argmax, _ = self._predict_depths(logits)
        if self.depth_loss_normalized:
            y_mean = float(self.train_dataset.stats.y_mean)
            y_std = float(self.train_dataset.stats.y_std)
            pred_for_loss = (pred_soft - y_mean) / y_std
            target_for_loss = (y_depth_m - y_mean) / y_std
        else:
            pred_for_loss = pred_soft
            target_for_loss = y_depth_m
        depth_loss = F.smooth_l1_loss(pred_for_loss, target_for_loss)
        total_loss = heatmap_loss + self.depth_loss_weight * depth_loss

        return total_loss, {
            "heatmap_loss": float(heatmap_loss.detach().cpu()),
            "depth_loss": float(depth_loss.detach().cpu()),
            "pred_soft": pred_soft.detach(),
            "pred_argmax": pred_argmax.detach(),
        }

    def train(self) -> None:
        epochs = int(self.training_cfg["epochs"])
        for epoch in range(1, epochs + 1):
            train_stats = self._train_one_epoch()
            val_stats = self._evaluate(self.val_loader)
            val_loss = val_stats["loss"]

            if self.scheduler is not None:
                self.scheduler.step(val_loss)

            metrics_soft = regression_metrics(val_stats["targets"], val_stats["preds_soft"])
            metrics_argmax = regression_metrics(val_stats["targets"], val_stats["preds_argmax"])

            row = {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_heatmap_loss": train_stats["heatmap_loss"],
                "train_depth_loss": train_stats["depth_loss"],
                "val_loss": val_stats["loss"],
                "val_heatmap_loss": val_stats["heatmap_loss"],
                "val_depth_loss": val_stats["depth_loss"],
                "val_mae_soft_m": metrics_soft["mae"],
                "val_rmse_soft_m": metrics_soft["rmse"],
                "val_mae_argmax_m": metrics_argmax["mae"],
                "val_rmse_argmax_m": metrics_argmax["rmse"],
                "lr": float(self.optimizer.param_groups[0]["lr"]),
            }
            self.history.append(row)
            self._write_log(row)

            print(
                f"Epoch [{epoch:03d}/{epochs}] | "
                f"train_loss={train_stats['loss']:.4f} "
                f"(hm={train_stats['heatmap_loss']:.4f}, dep={train_stats['depth_loss']:.4f}) | "
                f"val_loss={val_loss:.4f} "
                f"(hm={val_stats['heatmap_loss']:.4f}, dep={val_stats['depth_loss']:.4f}) | "
                f"val_MAE_soft={metrics_soft['mae']:.4f} m | "
                f"val_MAE_argmax={metrics_argmax['mae']:.4f} m | "
                f"val_RMSE_argmax={metrics_argmax['rmse']:.4f} m"
            )

            # Use total validation loss for checkpointing; it combines localization and depth error.
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.no_improve_epochs = 0
                self._save_checkpoint(epoch, val_loss)
                print("Saved best checkpoint.")
            else:
                self.no_improve_epochs += 1

            patience = self.training_cfg.get("early_stopping_patience", None)
            if patience is not None and self.no_improve_epochs >= int(patience):
                print(f"Early stopping triggered after {epoch} epochs.")
                break

        self._save_train_log()
        plot_training_curves(self.output_cfg["train_log_csv"], self.output_cfg["figure_dir"])
        if self.writer is not None:
            self.writer.close()

    def _train_one_epoch(self) -> dict:
        self.model.train()
        n = 0
        sums = {"loss": 0.0, "heatmap_loss": 0.0, "depth_loss": 0.0}
        grad_clip = self.training_cfg.get("grad_clip_norm", None)

        for x, y_depth_m, y_heatmap in tqdm(self.train_loader, desc="Training", leave=False):
            x = x.to(self.device)
            y_depth_m = y_depth_m.to(self.device)
            y_heatmap = y_heatmap.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(x)
            loss, parts = self._compute_loss(logits, y_depth_m, y_heatmap)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(grad_clip))
            self.optimizer.step()

            bs = x.size(0)
            n += bs
            sums["loss"] += float(loss.item()) * bs
            sums["heatmap_loss"] += parts["heatmap_loss"] * bs
            sums["depth_loss"] += parts["depth_loss"] * bs

        return {k: v / max(n, 1) for k, v in sums.items()}

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        n = 0
        sums = {"loss": 0.0, "heatmap_loss": 0.0, "depth_loss": 0.0}
        preds_soft, preds_argmax, targets = [], [], []

        for x, y_depth_m, y_heatmap in loader:
            x = x.to(self.device)
            y_depth_m = y_depth_m.to(self.device)
            y_heatmap = y_heatmap.to(self.device)

            logits = self.model(x)
            loss, parts = self._compute_loss(logits, y_depth_m, y_heatmap)
            pred_soft, pred_argmax, _ = self._predict_depths(logits)

            bs = x.size(0)
            n += bs
            sums["loss"] += float(loss.item()) * bs
            sums["heatmap_loss"] += parts["heatmap_loss"] * bs
            sums["depth_loss"] += parts["depth_loss"] * bs

            preds_soft.append(pred_soft.cpu().numpy())
            preds_argmax.append(pred_argmax.cpu().numpy())
            targets.append(y_depth_m.cpu().numpy())

        out = {k: v / max(n, 1) for k, v in sums.items()}
        out["preds_soft"] = np.concatenate(preds_soft)
        out["preds_argmax"] = np.concatenate(preds_argmax)
        out["targets"] = np.concatenate(targets)
        return out

    def _write_log(self, row: dict) -> None:
        if self.writer is None:
            return
        epoch = row["epoch"]
        for key, value in row.items():
            if key != "epoch":
                self.writer.add_scalar(key, value, epoch)

    def _save_train_log(self) -> None:
        pd.DataFrame(self.history).to_csv(self.output_cfg["train_log_csv"], index=False, encoding="utf-8-sig")

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        ckpt_path = Path(self.output_cfg["checkpoint_path"])
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        stats = self.train_dataset.stats.to_dict()
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "stats": stats,
            "model_config": self.config["model"],
            "data_config": self.config["data"],
            "training_config": self.config["training"],
            "bin_width_ns": float(self.train_dataset.bin_width_ns),
            "project_config": self.config["project"]
        }
        torch.save(checkpoint, ckpt_path)
