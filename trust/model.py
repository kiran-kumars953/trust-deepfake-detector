"""Detector: CLIP vision encoder + L2-normalised features + linear head.

Only the LayerNorm parameters of the encoder (a tiny fraction of the weights)
and the head are trained; everything else stays frozen. This keeps the general
visual knowledge of the pre-trained encoder, trains fast on a single GPU, and
overfits far less than full fine-tuning on small deepfake datasets.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

DEFAULT_ENCODER = "openai/clip-vit-base-patch16"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class TrustDetector(nn.Module):
    def __init__(self, encoder: CLIPVisionModel, scale: float = 16.0):
        super().__init__()
        self.encoder = encoder
        dim = encoder.config.hidden_size
        self.head = nn.Linear(dim, 1)
        self.scale = scale  # temperature for the normalised features
        self.freeze_all_but_layernorm()

    @classmethod
    def from_pretrained(cls, name: str = DEFAULT_ENCODER) -> TrustDetector:
        return cls(CLIPVisionModel.from_pretrained(name, use_safetensors=True))

    @classmethod
    def from_config(cls, config: CLIPVisionConfig) -> TrustDetector:
        """Randomly initialised encoder (used for tests and for loading checkpoints offline)."""
        return cls(CLIPVisionModel(config))

    def freeze_all_but_layernorm(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        for module in self.encoder.modules():
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def trainable_fraction(self) -> float:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable / total

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder(pixel_values=pixels).pooler_output
        return F.normalize(pooled, dim=-1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return one logit per image; sigmoid(logit) is the probability of FAKE."""
        return self.head(self.features(pixels) * self.scale).squeeze(-1)


def save_checkpoint(model: TrustDetector, path: str, extra: dict | None = None) -> None:
    torch.save(
        {
            "config": model.encoder.config.to_dict(),
            "state_dict": model.state_dict(),
            "scale": model.scale,
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path: str, device: str = "cpu") -> tuple[TrustDetector, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TrustDetector(CLIPVisionModel(CLIPVisionConfig.from_dict(ckpt["config"])), ckpt.get("scale", 16.0))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt.get("extra", {})
