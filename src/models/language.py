import torch
import torch.nn as nn


class LanguageEncoder(nn.Module):
    """Language encoder with CLIP text or DistilBERT backends."""

    def __init__(self, encoder_type: str = "clip",
                 pretrained: str = "openai/clip-vit-base-patch32",
                 hidden_dim: int = 512, freeze: bool = False,
                 max_length: int = 77):
        super().__init__()
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        self.max_length = max_length

        if encoder_type == "clip":
            self._build_clip(pretrained, freeze)
        elif encoder_type == "distilbert":
            self._build_distilbert(freeze)
        else:
            raise ValueError(f"Unknown language encoder type: {encoder_type}")

    def _build_clip(self, pretrained: str, freeze: bool) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer
        try:
            self.tokenizer = CLIPTokenizer.from_pretrained(pretrained)
            self.backbone = CLIPTextModel.from_pretrained(pretrained)
        except Exception:
            from transformers import CLIPTextConfig
            self.backbone = CLIPTextModel(CLIPTextConfig())
            self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        text_dim = self.backbone.config.hidden_size
        self.proj = nn.Linear(text_dim, self.hidden_dim) if text_dim != self.hidden_dim else nn.Identity()

    def _build_distilbert(self, freeze: bool) -> None:
        from transformers import AutoTokenizer, AutoModel
        model_id = "distilbert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.backbone = AutoModel.from_pretrained(model_id)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.proj = nn.Linear(self.backbone.config.hidden_size, self.hidden_dim)

    def forward(self, texts: list[str]) -> torch.Tensor:
        """
        Args:
            texts: list of B instruction strings
        Returns:
            features: (B, hidden_dim)
        """
        device = next(self.parameters()).device
        tokens = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt"
        ).to(device)

        if self.encoder_type == "clip":
            out = self.backbone(**tokens)
            feat = out.pooler_output
        else:
            out = self.backbone(**tokens)
            feat = out.last_hidden_state[:, 0]  # [CLS]

        return self.proj(feat)
