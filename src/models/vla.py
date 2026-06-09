import torch
import torch.nn as nn
from omegaconf import DictConfig

from .vision import VisionEncoder
from .language import LanguageEncoder
from .action_head import build_action_head


class ConcatMLPFusion(nn.Module):
    def __init__(self, vis_dim: int, lang_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vis_dim + lang_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, vis: torch.Tensor, lang: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([vis, lang], dim=-1))


class CrossAttentionFusion(nn.Module):
    def __init__(self, vis_dim: int, lang_dim: int, out_dim: int, n_heads: int = 8):
        super().__init__()
        self.vis_proj = nn.Linear(vis_dim, out_dim)
        self.lang_proj = nn.Linear(lang_dim, out_dim)
        self.attn = nn.MultiheadAttention(out_dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(out_dim)
        self.ff = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2), nn.SiLU(), nn.Linear(out_dim * 2, out_dim)
        )

    def forward(self, vis: torch.Tensor, lang: torch.Tensor) -> torch.Tensor:
        q = self.vis_proj(vis).unsqueeze(1)   # (B, 1, D)
        kv = self.lang_proj(lang).unsqueeze(1)  # (B, 1, D)
        attn_out, _ = self.attn(q, kv, kv)
        out = self.norm(attn_out.squeeze(1))
        return out + self.ff(out)


class VLAModel(nn.Module):
    """Vision-Language-Action model.

    Encodes an image observation and a language instruction, fuses them,
    then predicts robot actions.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        vis_cfg = cfg.model.vision_encoder
        lang_cfg = cfg.model.language_encoder
        fuse_cfg = cfg.model.fusion

        self.vision_enc = VisionEncoder(
            encoder_type=vis_cfg.type,
            pretrained=vis_cfg.pretrained,
            hidden_dim=vis_cfg.hidden_dim,
            freeze=vis_cfg.freeze,
        )
        self.lang_enc = LanguageEncoder(
            encoder_type=lang_cfg.type,
            pretrained=lang_cfg.pretrained,
            hidden_dim=lang_cfg.hidden_dim,
            freeze=lang_cfg.freeze,
        )

        if fuse_cfg.type == "concat_mlp":
            self.fusion = ConcatMLPFusion(
                vis_cfg.hidden_dim, lang_cfg.hidden_dim,
                fuse_cfg.hidden_dim, fuse_cfg.dropout
            )
        elif fuse_cfg.type == "cross_attn":
            self.fusion = CrossAttentionFusion(
                vis_cfg.hidden_dim, lang_cfg.hidden_dim, fuse_cfg.hidden_dim
            )
        else:
            raise ValueError(f"Unknown fusion type: {fuse_cfg.type}")

        self.action_head = build_action_head(cfg, fuse_cfg.hidden_dim)
        self._head_type = cfg.model.action_head.type

    def encode(self, images: torch.Tensor, language: list[str]) -> torch.Tensor:
        """Return fused visual-language feature vector."""
        return self.fusion(self.vision_enc(images), self.lang_enc(language))

    def forward(self, images: torch.Tensor, language: list[str],
                actions: torch.Tensor = None) -> dict:
        fused = self.encode(images, language)

        if self._head_type == "diffusion":
            if self.training and actions is not None:
                loss = self.action_head.forward_loss(fused, actions)
                return {"loss": loss, "features": fused}
            pred = self.action_head(fused)
            return {"actions": pred, "features": fused}

        pred = self.action_head(fused)
        return {"actions": pred, "features": fused}

    @torch.no_grad()
    def predict(self, images: torch.Tensor, language: list[str]) -> torch.Tensor:
        """Inference-only forward pass. Returns (B, pred_horizon, action_dim)."""
        was_training = self.training
        self.eval()
        out = self.forward(images, language)
        if was_training:
            self.train()
        return out["actions"]

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}
