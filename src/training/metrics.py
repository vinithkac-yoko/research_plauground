import torch
import numpy as np


def mean_absolute_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    return (pred - target).abs().mean().item()


def mean_squared_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    return ((pred - target) ** 2).mean().item()


def per_dim_mae(pred: torch.Tensor, target: torch.Tensor) -> list[float]:
    """MAE per action dimension. pred/target shape: (B, T, A) or (B, A)."""
    err = (pred - target).abs()
    if err.dim() == 3:
        err = err.mean(dim=1)  # avg over time horizon
    return err.mean(dim=0).tolist()


def action_accuracy(pred: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.05) -> float:
    """Fraction of predictions within `threshold` of the target."""
    return ((pred - target).abs() <= threshold).float().mean().item()


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    return {
        "mae": mean_absolute_error(pred, target),
        "mse": mean_squared_error(pred, target),
        "rmse": mean_squared_error(pred, target) ** 0.5,
        "acc_5pct": action_accuracy(pred, target, 0.05),
        "acc_10pct": action_accuracy(pred, target, 0.10),
        "per_dim_mae": per_dim_mae(pred, target),
    }
