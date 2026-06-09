"""Training entry-point.

Usage:
    python scripts/train.py                           # default config
    python scripts/train.py training.max_epochs=50    # override any key
    python scripts/train.py model.action_head.type=diffusion
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table

from src.data.dataset import VLADataset
from src.data.transforms import get_image_transforms
from src.experiments.tracker import ExperimentTracker
from src.models.vla import VLAModel
from src.training.trainer import Trainer

console = Console()


def main():
    cfg_path = Path(__file__).parent.parent / "config" / "default.yaml"
    cfg = OmegaConf.load(cfg_path)

    # Allow CLI overrides: key=value pairs after the script name
    overrides = [a for a in sys.argv[1:] if "=" in a]
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    console.print("[bold cyan]VLA Training[/bold cyan]")
    console.print(OmegaConf.to_yaml(cfg))

    # Datasets
    transform_train = get_image_transforms(cfg.data.image_size, "train")
    transform_val = get_image_transforms(cfg.data.image_size, "val")

    ds_train = VLADataset(
        cfg.data.root, split="train", transform=transform_train,
        action_dim=cfg.data.action_dim,
        obs_horizon=cfg.data.obs_horizon,
        pred_horizon=cfg.data.pred_horizon,
    )
    ds_val = VLADataset(
        cfg.data.root, split="val", transform=transform_val,
        action_dim=cfg.data.action_dim,
        obs_horizon=cfg.data.obs_horizon,
        pred_horizon=cfg.data.pred_horizon,
    )

    train_loader = DataLoader(ds_train, batch_size=cfg.data.batch_size,
                              shuffle=True, num_workers=cfg.data.num_workers,
                              pin_memory=cfg.data.pin_memory)
    val_loader = DataLoader(ds_val, batch_size=cfg.data.batch_size,
                            shuffle=False, num_workers=cfg.data.num_workers)

    console.print(f"Train: {len(ds_train)} samples | Val: {len(ds_val)} samples")

    # Model
    model = VLAModel(cfg)
    param_info = model.count_parameters()
    table = Table("Component", "Params")
    table.add_row("Total", f"{param_info['total']:,}")
    table.add_row("Trainable", f"{param_info['trainable']:,}")
    console.print(table)

    # Train
    with ExperimentTracker(
        tracking_uri=cfg.experiment.tracking_uri,
        experiment_name=cfg.experiment.name,
        tags=dict(cfg.experiment.tags),
    ) as tracker:
        tracker.log_config(cfg)
        trainer = Trainer(model, cfg, train_loader, val_loader, tracker=tracker)

        def on_epoch(record):
            parts = [f"epoch={record['epoch']}"]
            if "train_loss" in record:
                parts.append(f"loss={record['train_loss']:.4f}")
            if "val_loss" in record:
                parts.append(f"val_loss={record['val_loss']:.4f}")
            console.print("  ".join(parts))

        trainer.on_epoch_end = on_epoch
        history = trainer.train()

    console.print(f"[bold green]Done. Best val loss: {trainer.best_val_loss:.4f}[/bold green]")
    return history


if __name__ == "__main__":
    main()
