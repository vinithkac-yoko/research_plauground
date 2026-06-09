import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPActionHead(nn.Module):
    """MLP action prediction head."""

    def __init__(self, input_dim: int, action_dim: int, pred_horizon: int = 1,
                 hidden_dims: list[int] = None, dropout: float = 0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        self.action_dim = action_dim
        self.pred_horizon = pred_horizon

        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim * pred_horizon))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """(B, input_dim) -> (B, pred_horizon, action_dim)"""
        return self.net(features).reshape(-1, self.pred_horizon, self.action_dim)


class DiffusionActionHead(nn.Module):
    """DDPM-style denoising diffusion action head."""

    def __init__(self, input_dim: int, action_dim: int, pred_horizon: int = 1,
                 hidden_dim: int = 256, n_steps: int = 100):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.n_steps = n_steps
        self.act_flat = action_dim * pred_horizon

        self.time_emb = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.noise_net = nn.Sequential(
            nn.Linear(self.act_flat + input_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, self.act_flat),
        )

        betas = torch.linspace(1e-4, 0.02, n_steps)
        alphas = 1.0 - betas
        alphas_cum = torch.cumprod(alphas, 0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cum", alphas_cum)

    def forward_loss(self, features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        B = features.shape[0]
        flat = actions.reshape(B, -1)
        t = torch.randint(0, self.n_steps, (B,), device=features.device)
        noise = torch.randn_like(flat)
        a = self.alphas_cum[t].unsqueeze(1)
        noisy = a.sqrt() * flat + (1 - a).sqrt() * noise
        t_emb = self.time_emb((t.float() / self.n_steps).unsqueeze(1))
        pred = self.noise_net(torch.cat([noisy, features, t_emb], dim=1))
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def forward(self, features: torch.Tensor, n_inference_steps: int = 20) -> torch.Tensor:
        B, device = features.shape[0], features.device
        x = torch.randn(B, self.act_flat, device=device)
        step = self.n_steps // n_inference_steps
        for t_val in range(self.n_steps - 1, -1, -step):
            t_emb = self.time_emb(torch.full((B, 1), t_val / self.n_steps, device=device))
            pred_noise = self.noise_net(torch.cat([x, features, t_emb], dim=1))
            alpha, alpha_cum, beta = self.alphas[t_val], self.alphas_cum[t_val], self.betas[t_val]
            x = (x - (1 - alpha) / (1 - alpha_cum).sqrt() * pred_noise) / alpha.sqrt()
            if t_val > 0:
                x += beta.sqrt() * torch.randn_like(x)
        return x.reshape(B, self.pred_horizon, self.action_dim)


def build_action_head(cfg, input_dim: int) -> nn.Module:
    head_cfg = cfg.model.action_head
    if head_cfg.type == "mlp":
        return MLPActionHead(
            input_dim=input_dim,
            action_dim=head_cfg.action_dim,
            pred_horizon=head_cfg.pred_horizon,
            hidden_dims=list(head_cfg.hidden_dims),
            dropout=head_cfg.dropout,
        )
    elif head_cfg.type == "diffusion":
        return DiffusionActionHead(
            input_dim=input_dim,
            action_dim=head_cfg.action_dim,
            pred_horizon=head_cfg.pred_horizon,
        )
    raise ValueError(f"Unknown action head: {head_cfg.type}")
