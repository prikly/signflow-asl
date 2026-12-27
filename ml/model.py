"""PyTorch Residual MLP architecture for 88-dim ASL hand landmark classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ASLResNetMLP(nn.Module):
    """Compact residual MLP with input standardization baked into model buffers."""

    def __init__(
        self,
        in_features: int = 88,
        num_classes: int = 26,
        hidden_dim: int = 256,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        # Baked-in z-score normalization so PyTorch & ONNX share zero external scaler state.
        self.register_buffer("feat_mean", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_features, dtype=torch.float32))

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResidualBlock(hidden_dim, dropout=dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
            ResidualBlock(hidden_dim, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.to(self.feat_mean.dtype))
        self.feat_std.copy_(torch.clamp(std, min=1e-5).to(self.feat_std.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.feat_mean) / self.feat_std
        h = self.input_proj(x_norm)
        h = self.blocks(h)
        return self.head(h)
