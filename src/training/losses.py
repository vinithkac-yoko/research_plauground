import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionLoss(nn.Module):
    """Combined action prediction loss."""

    def __init__(self, loss_type: str = "l1", reduction: str = "mean"):
        super().__init__()
        self.loss_type = loss_type
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   (B, T, A) predicted actions
            target: (B, T, A) ground-truth actions
        """
        if self.loss_type == "l1":
            return F.l1_loss(pred, target, reduction=self.reduction)
        elif self.loss_type == "mse":
            return F.mse_loss(pred, target, reduction=self.reduction)
        elif self.loss_type == "huber":
            return F.huber_loss(pred, target, reduction=self.reduction)
        raise ValueError(f"Unknown loss type: {self.loss_type}")


def compute_action_loss(pred: torch.Tensor, target: torch.Tensor,
                        loss_type: str = "l1") -> torch.Tensor:
    return ActionLoss(loss_type)(pred, target)
