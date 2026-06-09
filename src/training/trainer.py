import time
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from omegaconf import DictConfig

from .losses import compute_action_loss
from .metrics import compute_metrics
from ..experiments.tracker import ExperimentTracker


class Trainer:
    """Training loop for VLA models with MLflow logging and checkpointing."""

    def __init__(self, model: nn.Module, cfg: DictConfig,
                 train_loader: DataLoader, val_loader: DataLoader,
                 tracker: Optional[ExperimentTracker] = None,
                 on_epoch_end: Optional[Callable] = None):
        self.model = model
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tracker = tracker
        self.on_epoch_end = on_epoch_end  # callback for live UI updates

        t_cfg = cfg.training
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=t_cfg.learning_rate,
            weight_decay=t_cfg.weight_decay,
        )
        total_steps = t_cfg.max_epochs * len(train_loader)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=t_cfg.learning_rate,
            total_steps=total_steps,
            pct_start=t_cfg.warmup_steps / total_steps,
        )
        self.scaler = GradScaler(enabled=t_cfg.mixed_precision and self.device.type == "cuda")
        self.checkpoint_dir = Path(t_cfg.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.global_step = 0
        self.best_val_loss = float("inf")
        self.history: list[dict] = []

    # ------------------------------------------------------------------

    def train(self) -> list[dict]:
        t_cfg = self.cfg.training
        for epoch in range(1, t_cfg.max_epochs + 1):
            train_metrics = self._train_epoch(epoch)
            val_metrics = {}
            if epoch % t_cfg.val_every_n_epochs == 0:
                val_metrics = self._val_epoch(epoch)
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self._save_checkpoint(epoch, tag="best")

            record = {"epoch": epoch, **train_metrics, **val_metrics}
            self.history.append(record)

            if self.tracker:
                self.tracker.log_metrics(record, step=epoch)

            if self.on_epoch_end:
                self.on_epoch_end(record)

            if epoch % 10 == 0:
                self._save_checkpoint(epoch)

        return self.history

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        t_cfg = self.cfg.training
        total_loss, n_batches = 0.0, 0
        t0 = time.time()

        for batch in self.train_loader:
            images = batch["image"].to(self.device)
            language = batch["language"]
            actions = batch["actions"].to(self.device)

            self.optimizer.zero_grad()
            with autocast(enabled=self.scaler.is_enabled()):
                out = self.model(images, language, actions)
                if "loss" in out:          # diffusion head returns loss directly
                    loss = out["loss"]
                else:
                    loss = compute_action_loss(out["actions"], actions,
                                               loss_type="l1")

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), t_cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            n_batches += 1
            self.global_step += 1

        return {
            "train_loss": total_loss / max(n_batches, 1),
            "epoch_time_s": time.time() - t0,
            "lr": self.scheduler.get_last_lr()[0],
        }

    @torch.no_grad()
    def _val_epoch(self, epoch: int) -> dict:
        self.model.eval()
        all_pred, all_target, total_loss, n = [], [], 0.0, 0

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            language = batch["language"]
            actions = batch["actions"].to(self.device)

            out = self.model(images, language)
            if "actions" in out:
                pred = out["actions"]
                loss = compute_action_loss(pred, actions).item()
                all_pred.append(pred.cpu())
                all_target.append(actions.cpu())
            else:
                loss = 0.0
            total_loss += loss
            n += 1

        val_loss = total_loss / max(n, 1)
        metrics = {"val_loss": val_loss}
        if all_pred:
            extra = compute_metrics(torch.cat(all_pred), torch.cat(all_target))
            metrics.update({f"val_{k}": v for k, v in extra.items()
                            if not isinstance(v, list)})
        return metrics

    def _save_checkpoint(self, epoch: int, tag: str = "") -> None:
        name = f"epoch_{epoch:04d}{'_' + tag if tag else ''}.pt"
        torch.save({
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }, self.checkpoint_dir / name)

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.global_step = ckpt.get("global_step", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        return ckpt["epoch"]
