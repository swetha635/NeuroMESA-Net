
from __future__ import annotations

import torch
import torch.nn as nn

from .encoders import ResNet18Encoder3D, TabularEncoder


# ----------------------------------------------------------------------------- 3D CNN
class CNN3D(nn.Module):
    def __init__(self, n_classes=4, width=32, dropout=0.3, **_):
        super().__init__()
        chans = [1, width, width * 2, width * 4, width * 8]
        blocks = []
        for i in range(4):
            blocks += [nn.Conv3d(chans[i], chans[i + 1], 3, padding=1), nn.BatchNorm3d(chans[i + 1]),
                       nn.ReLU(inplace=True), nn.MaxPool3d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(chans[-1], n_classes))

    def forward(self, batch):
        return {"logits": self.head(self.features(batch["mri"]))}


# ----------------------------------------------------------------------------- 3D ResNet-50
class Bottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, in_ch, mid, stride=1):
        super().__init__()
        out = mid * 4
        self.body = nn.Sequential(
            nn.Conv3d(in_ch, mid, 1, bias=False), nn.BatchNorm3d(mid), nn.ReLU(inplace=True),
            nn.Conv3d(mid, mid, 3, stride, 1, bias=False), nn.BatchNorm3d(mid), nn.ReLU(inplace=True),
            nn.Conv3d(mid, out, 1, bias=False), nn.BatchNorm3d(out))
        self.down = None if (stride == 1 and in_ch == out) else nn.Sequential(
            nn.Conv3d(in_ch, out, 1, stride, bias=False), nn.BatchNorm3d(out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(x) + (x if self.down is None else self.down(x)))


class ResNet50_3D(nn.Module):
    def __init__(self, n_classes=4, dropout=0.3, **_):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool3d(3, 2, 1))
        layers, ch = [], 64
        for mid, n, stride in [(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)]:
            for i in range(n):
                layers.append(Bottleneck3D(ch, mid, stride if i == 0 else 1))
                ch = mid * 4
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(ch, n_classes))

    def forward(self, batch):
        return {"logits": self.head(self.layers(self.stem(batch["mri"])))}


# ----------------------------------------------------------------------------- 3D DenseNet-121
class DenseLayer3D(nn.Module):
    def __init__(self, in_ch, growth=32, bn_size=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm3d(in_ch), nn.ReLU(inplace=True), nn.Conv3d(in_ch, bn_size * growth, 1, bias=False),
            nn.BatchNorm3d(bn_size * growth), nn.ReLU(inplace=True),
            nn.Conv3d(bn_size * growth, growth, 3, padding=1, bias=False))

    def forward(self, x):
        return torch.cat([x, self.net(x)], 1)


class DenseNet121_3D(nn.Module):
    def __init__(self, n_classes=4, growth=32, dropout=0.3, **_):
        super().__init__()
        ch = 64
        mods = [nn.Conv3d(1, ch, 7, 2, 3, bias=False), nn.BatchNorm3d(ch), nn.ReLU(inplace=True), nn.MaxPool3d(3, 2, 1)]
        for i, n in enumerate([6, 12, 24, 16]):
            for _ in range(n):
                mods.append(DenseLayer3D(ch, growth))
                ch += growth
            if i < 3:
                mods += [nn.BatchNorm3d(ch), nn.ReLU(inplace=True), nn.Conv3d(ch, ch // 2, 1, bias=False), nn.AvgPool3d(2)]
                ch //= 2
        mods += [nn.BatchNorm3d(ch), nn.ReLU(inplace=True), nn.AdaptiveAvgPool3d(1), nn.Flatten()]
        self.features = nn.Sequential(*mods)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch, n_classes))

    def forward(self, batch):
        return {"logits": self.head(self.features(batch["mri"]))}


# ----------------------------------------------------------------------------- 3D ViT
class ViT3D(nn.Module):
    def __init__(self, n_classes=4, image_size=128, patch=16, embed_dim=384, depth=6, heads=6, dropout=0.1, **_):
        super().__init__()
        n_patches = (image_size // patch) ** 3
        self.patch = nn.Conv3d(1, embed_dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, 4 * embed_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)

    def forward(self, batch):
        x = self.patch(batch["mri"]).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], 1) + self.pos[:, : x.size(1) + 1]
        return {"logits": self.head(self.norm(self.encoder(x))[:, 0])}


# ----------------------------------------------------------------------------- tabular Transformer
class TabularTransformer(nn.Module):
    """Each clinical, biomarker and cognitive variable becomes a token (value * w_j + b_j)."""

    def __init__(self, n_clinical, n_biomarker, n_cognitive, n_classes=4, embed_dim=128, depth=4, heads=8,
                 dropout=0.1, **_):
        super().__init__()
        n = n_clinical + n_biomarker + n_cognitive
        self.w = nn.Parameter(torch.randn(n, embed_dim) * 0.02)
        self.b = nn.Parameter(torch.zeros(n, embed_dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(embed_dim, heads, 4 * embed_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, n_classes))

    def forward(self, batch):
        x = torch.cat([batch["clinical"], batch["biomarker"], batch["cognitive"]], 1)
        tok = x.unsqueeze(-1) * self.w + self.b
        tok = torch.cat([self.cls.expand(x.size(0), -1, -1), tok], 1)
        return {"logits": self.head(self.encoder(tok)[:, 0])}


# ----------------------------------------------------------------------------- multimodal concatenation CNN
class MultimodalConcatCNN(nn.Module):
    def __init__(self, n_clinical, n_biomarker, n_cognitive, n_classes=4, dropout=0.3, **_):
        super().__init__()
        self.mri, self.pet = CNN3D(width=32).features, CNN3D(width=32).features
        self.tab = nn.ModuleDict({k: TabularEncoder(n, (128, 128), dropout) for k, n in
                                  [("clinical", n_clinical), ("biomarker", n_biomarker), ("cognitive", n_cognitive)]})
        self.head = nn.Sequential(nn.Linear(256 * 2 + 128 * 3, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(256, n_classes))

    def forward(self, batch):
        a = batch["availability"]
        parts = [self.mri(batch["mri"]) * a[:, 0:1], self.pet(batch["pet"]) * a[:, 1:2]]
        parts += [self.tab[k](batch[k]) * a[:, i + 2:i + 3] for i, k in enumerate(["clinical", "biomarker", "cognitive"])]
        return {"logits": self.head(torch.cat(parts, 1))}


# ----------------------------------------------------------------------------- hierarchical multimodal fusion
class HierarchicalMultimodalFusion(nn.Module):
    """Level 1: modality-specific representations; level 2: imaging-imaging and tabular-tabular
    fusion; level 3: joint fusion of the two group representations with a gated combination."""

    def __init__(self, n_clinical, n_biomarker, n_cognitive, n_classes=4, dropout=0.3, d=256, **_):
        super().__init__()
        self.mri, self.pet = ResNet18Encoder3D(), ResNet18Encoder3D()
        self.tab = nn.ModuleDict({k: TabularEncoder(n, (256, d), dropout) for k, n in
                                  [("clinical", n_clinical), ("biomarker", n_biomarker), ("cognitive", n_cognitive)]})
        self.img_proj = nn.Linear(512, d)
        self.img_fuse = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True))
        self.tab_fuse = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(inplace=True))
        self.gate = nn.Sequential(nn.Linear(2 * d, 2), nn.Softmax(-1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * d, n_classes))

    def forward(self, batch):
        a = batch["availability"]
        m = self.img_proj(self.mri(batch["mri"]).flatten(2).mean(-1)) * a[:, 0:1]
        p = self.img_proj(self.pet(batch["pet"]).flatten(2).mean(-1)) * a[:, 1:2]
        t = [self.tab[k](batch[k]) * a[:, i + 2:i + 3] for i, k in enumerate(["clinical", "biomarker", "cognitive"])]
        gi, gt = self.img_fuse(torch.cat([m, p], 1)), self.tab_fuse(torch.cat(t, 1))
        g = self.gate(torch.cat([gi, gt], 1))
        joint = g[:, :1] * gi + g[:, 1:] * gt
        return {"logits": self.head(torch.cat([gi, gt, joint], 1))}


BASELINES = {
    "CNN": CNN3D,
    "ResNet": ResNet50_3D,
    "DenseNet": DenseNet121_3D,
    "ViT": ViT3D,
    "Transformer": TabularTransformer,
    "MultimodalCNN": MultimodalConcatCNN,
    "HierarchicalFusion": HierarchicalMultimodalFusion,
}


def build_baseline(name: str, n_features: dict, n_classes: int = 4, **kw) -> nn.Module:
    return BASELINES[name](n_clinical=n_features["clinical"], n_biomarker=n_features["biomarker"],
                           n_cognitive=n_features["cognitive"], n_classes=n_classes, **kw)
