"""Evaluation entry-point.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/epoch_0050_best.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table

from src.data.dataset import VLADataset
from src.data.transforms import get_image_transforms
from src.models.vla import VLAModel
from src.training.metrics import compute_metrics
from src.training.losses import compute_action_loss

console = Console()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=False,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--config", type=str,
                        default="config/default.yaml")
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    transform = get_image_transforms(cfg.data.image_size, args.split)
    dataset = VLADataset(
        cfg.data.root, split=args.split, transform=transform,
        action_dim=cfg.data.action_dim,
        obs_horizon=cfg.data.obs_horizon,
        pred_horizon=cfg.data.pred_horizon,
    )
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size,
                        shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VLAModel(cfg).to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        console.print(f"[green]Loaded checkpoint: {args.checkpoint}[/green]")
    else:
        console.print("[yellow]No checkpoint provided — evaluating untrained model[/yellow]")

    model.eval()
    all_pred, all_target = [], []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            language = batch["language"]
            actions = batch["actions"].to(device)
            out = model(images, language)
            if "actions" in out:
                all_pred.append(out["actions"].cpu())
                all_target.append(actions.cpu())

    if not all_pred:
        console.print("[red]No predictions collected (diffusion model in training mode?)[/red]")
        return

    pred = torch.cat(all_pred)
    target = torch.cat(all_target)
    metrics = compute_metrics(pred, target)

    table = Table("Metric", "Value")
    for k, v in metrics.items():
        if not isinstance(v, list):
            table.add_row(k, f"{v:.4f}")
    console.print(table)

    # Per-dimension MAE
    if "per_dim_mae" in metrics:
        dim_table = Table("Action dim", "MAE")
        for i, mae in enumerate(metrics["per_dim_mae"]):
            dim_table.add_row(str(i), f"{mae:.4f}")
        console.print(dim_table)


if __name__ == "__main__":
    main()
