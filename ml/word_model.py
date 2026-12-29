"""ONNX-friendly Temporal Conv1D + Transformer network for conversational ASL signs."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ml.word_config import CONVERSATIONAL_SIGNS, SEQ_LEN, WORD_FEATURE_DIM


class TemporalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float = 0.2) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        y = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.act(x + y)


class SimpleSelfAttention(nn.Module):
    """Explicit MHA using only standard ops for clean single-file ONNX/WASM export."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, T, D)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        return self.proj_drop(self.proj(out))


class SimpleTransformerBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.2
    ) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SimpleSelfAttention(d_model, n_heads=n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ASLConversationNet(nn.Module):
    """Compact multi-scale Conv1D + Transformer with baked normalization buffers."""

    def __init__(
        self,
        in_features: int = WORD_FEATURE_DIM,
        num_classes: int = len(CONVERSATIONAL_SIGNS),
        seq_len: int = SEQ_LEN,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.d_model = d_model

        # Baked scaler statistics eliminate train/serve normalization drift
        self.register_buffer("feat_mean", torch.zeros(in_features))
        self.register_buffer("feat_std", torch.ones(in_features))

        self.stem = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.conv3 = TemporalConvBlock(d_model, kernel_size=3, dropout=dropout)
        self.conv5 = TemporalConvBlock(d_model, kernel_size=5, dropout=dropout)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                SimpleTransformerBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout + 0.05),
            nn.Linear(d_model, num_classes),
        )

    def set_scaler(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(torch.clamp(std, min=1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        x = (x - self.feat_mean) / self.feat_std
        x = torch.clamp(x, -8.0, 8.0)
        h = self.stem(x)
        h = self.conv3(h)
        h = self.conv5(h)
        h = h + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        w = torch.softmax(self.attn_pool(h), dim=1)  # (B, T, 1)
        attn_pooled = torch.sum(h * w, dim=1)
        mean_pooled = torch.mean(h, dim=1)
        pooled = torch.cat([attn_pooled, mean_pooled], dim=-1)
        return self.head(pooled)
