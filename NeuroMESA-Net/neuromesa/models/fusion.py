
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityAlignment(nn.Module):

    def __init__(self, in_dims: list[int], embed_dim: int):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, embed_dim) for d in in_dims])
        self.missing_tokens = nn.Parameter(torch.zeros(len(in_dims), embed_dim))
        nn.init.normal_(self.missing_tokens, std=0.02)
        self.scale = embed_dim ** 0.5  # keeps unit-norm tokens on a scale suited to LayerNorm/attention

    def project(self, m: int, feat: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj[m](feat), dim=-1) * self.scale

    def forward(self, feats: list[torch.Tensor], availability: torch.Tensor) -> torch.Tensor:
        tokens = [self.project(m, f) for m, f in enumerate(feats)]
        H = torch.stack(tokens, dim=1)  # B x M x d
        miss = self.missing_tokens.unsqueeze(0).expand_as(H)
        a = availability.unsqueeze(-1)
        return a * H + (1 - a) * miss


def cross_modal_similarity(H: torch.Tensor, availability: torch.Tensor | None = None) -> torch.Tensor:
    
    Hn = F.normalize(H, dim=-1)
    C = Hn @ Hn.transpose(1, 2)  # B x M x M
    if availability is None:
        return C.mean(0)
    w = availability.unsqueeze(2) * availability.unsqueeze(1)
    return (C * w).sum(0) / w.sum(0).clamp_min(1)


class SpatialAttention3D(nn.Module):


    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, fmap: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        A_s = torch.sigmoid(self.conv(fmap.mean(dim=1, keepdim=True)))  # B x 1 x D x H x W
        attended = (A_s * fmap).flatten(2).mean(-1)  # pooled, B x C
        return attended, A_s


class ChannelAttention(nn.Module):


    def __init__(self, embed_dim: int, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(embed_dim // reduction, embed_dim))

    def forward(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        A_c = torch.sigmoid(self.mlp(H))
        return A_c * H, A_c


class CrossModalAttention(nn.Module):
    """A_cross = softmax(QK^T / sqrt(d)) V over the M modality tokens, with missing keys masked."""

    def __init__(self, embed_dim: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True)

    def forward(self, H: torch.Tensor, key_padding_mask: torch.Tensor):
        X, w = self.attn(H, H, H, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=True)
        return X, w


class HybridAttentionFusion(nn.Module):

    def __init__(self, embed_dim: int, heads: int, dropout: float = 0.1,
                 use_spatial: bool = True, use_channel: bool = True, use_cross: bool = True):
        super().__init__()
        self.spatial = nn.ModuleList([SpatialAttention3D(), SpatialAttention3D()])  # MRI, PET
        self.channel = ChannelAttention(embed_dim)
        self.cross = CrossModalAttention(embed_dim, heads, dropout)
        self.theta = nn.Parameter(torch.zeros(3))  # alpha = beta = gamma = 1/3 at initialisation
        self.enabled = torch.tensor([use_spatial, use_channel, use_cross], dtype=torch.bool)
        self.norm = nn.LayerNorm(embed_dim)

    def weights(self) -> torch.Tensor:
        logits = self.theta.masked_fill(~self.enabled.to(self.theta.device), float("-inf"))
        return torch.softmax(logits, dim=0)

    def forward(self, H: torch.Tensor, S: torch.Tensor, key_padding_mask: torch.Tensor) -> dict:
        w = self.weights()
        C, A_c = self.channel(H)
        X, attn = self.cross(H, key_padding_mask)
        fused = w[0] * S + w[1] * C + w[2] * X
        return {"H_fusion": self.norm(fused), "A_c": A_c, "cross_attention": attn, "weights": w}
