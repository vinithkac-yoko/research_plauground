import torch
import torch.nn as nn


class VisionEncoder(nn.Module):
    """Vision encoder with CLIP ViT or ResNet backends."""

    def __init__(self, encoder_type: str = "clip",
                 pretrained: str = "openai/clip-vit-base-patch32",
                 hidden_dim: int = 512, freeze: bool = False):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim

        if encoder_type == "clip":
            self._build_clip(pretrained, freeze)
        elif encoder_type == "resnet":
            self._build_resnet(freeze)
        else:
            raise ValueError(f"Unknown vision encoder type: {encoder_type}")

    def _build_clip(self, pretrained: str, freeze: bool) -> None:
        from transformers import CLIPVisionModel
        try:
            self.backbone = CLIPVisionModel.from_pretrained(pretrained)
        except Exception:
            from transformers import CLIPVisionConfig
            self.backbone = CLIPVisionModel(CLIPVisionConfig())

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        clip_dim = self.backbone.config.hidden_size
        self.proj = nn.Linear(clip_dim, self.hidden_dim) if clip_dim != self.hidden_dim else nn.Identity()

    def _build_resnet(self, freeze: bool) -> None:
        from torchvision.models import resnet50, ResNet50_Weights
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.proj = nn.Linear(2048, self.hidden_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, C, H, W) or (B, T, C, H, W) for multi-frame obs
        Returns:
            features: (B, hidden_dim)
        """
        if images.dim() == 5:
            B, T, C, H, W = images.shape
            features = self._encode(images.reshape(B * T, C, H, W))
            return features.reshape(B, T, -1).mean(dim=1)
        return self._encode(images)

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "clip":
            out = self.backbone(pixel_values=images)
            return self.proj(out.pooler_output)
        else:
            feat = self.backbone(images).flatten(1)
            return self.proj(feat)
