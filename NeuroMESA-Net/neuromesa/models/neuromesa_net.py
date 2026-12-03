
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import ResNet18Encoder3D, TabularEncoder
from .fusion import HybridAttentionFusion, ModalityAlignment


class EncoderLayer(nn.Module):
  
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, H, key_padding_mask):
        a, w = self.mha(H, H, H, key_padding_mask=key_padding_mask, need_weights=True, average_attn_weights=True)
        H = self.n1(H + self.drop(a))
        H = self.n2(H + self.drop(self.ffn(H)))
        return H, w


class ContextTransformer(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, dropout: float, n_tokens: int = 5):
        super().__init__()
        # learnable modality-type embedding (one vector per modality, not a sinusoidal position code)
        self.type_embedding = nn.Parameter(torch.zeros(1, n_tokens, d))
        nn.init.normal_(self.type_embedding, std=0.02)
        self.layers = nn.ModuleList([EncoderLayer(d, heads, dropout) for _ in range(layers)])

    def forward(self, H, key_padding_mask):
        H = H + self.type_embedding
        weights = []
        for layer in self.layers:
            H, w = layer(H, key_padding_mask)
            weights.append(w)
        return H, weights


class NeuroMESANet(nn.Module):
    def __init__(self, n_clinical: int, n_biomarker: int, n_cognitive: int, n_classes: int = 4,
                 n_endpoints: int = 3, embed_dim: int = 512, transformer_layers: int = 6, heads: int = 8,
                 dropout: float = 0.3, tabular_hidden=(256, 512), pretrained_imaging_weights: str | None = None,
                 use_hybrid_attention: bool = True, use_transformer: bool = True, use_cross_modal: bool = True):
        super().__init__()
        self.mri_encoder = ResNet18Encoder3D(1, pretrained_imaging_weights)
        self.pet_encoder = ResNet18Encoder3D(1, pretrained_imaging_weights)  # not weight-shared
        self.tab_encoders = nn.ModuleDict({
            "clinical": TabularEncoder(n_clinical, tabular_hidden, dropout),
            "biomarker": TabularEncoder(n_biomarker, tabular_hidden, dropout),
            "cognitive": TabularEncoder(n_cognitive, tabular_hidden, dropout),
        })
        img_c = ResNet18Encoder3D.out_channels
        self.align = ModalityAlignment([img_c, img_c, tabular_hidden[1], tabular_hidden[1], tabular_hidden[1]], embed_dim)
        self.use_haf = use_hybrid_attention
        self.use_transformer = use_transformer
        self.haf = HybridAttentionFusion(embed_dim, heads, 0.1, True, True, use_cross_modal)
        self.context = ContextTransformer(embed_dim, transformer_layers, heads, dropout) if use_transformer else None
        self.no_context_norm = nn.LayerNorm(embed_dim)
        self.diagnosis_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, n_classes))
        self.risk_head = nn.Linear(embed_dim, n_endpoints)  # r_i = w_s^T h_i + b_s, one output per endpoint

    # ------------------------------------------------------------------
    def encode(self, batch: dict) -> dict:
        a = batch["availability"]
        f_mri = self.mri_encoder(batch["mri"])
        f_pet = self.pet_encoder(batch["pet"])
        pooled = [f_mri.flatten(2).mean(-1), f_pet.flatten(2).mean(-1)]
        tab = [self.tab_encoders[m](batch[m]) for m in ("clinical", "biomarker", "cognitive")]
        H = self.align(pooled + tab, a)
        out = {"H": H, "fmap_mri": f_mri, "fmap_pet": f_pet, "tab_feats": tab}
        if self.use_haf:
            att_mri, A_s_mri = self.haf.spatial[0](f_mri)
            att_pet, A_s_pet = self.haf.spatial[1](f_pet)
            S = H.clone()
            s_mri = self.align.project(0, att_mri)
            s_pet = self.align.project(1, att_pet)
            S[:, 0] = a[:, 0:1] * s_mri + (1 - a[:, 0:1]) * H[:, 0]
            S[:, 1] = a[:, 1:2] * s_pet + (1 - a[:, 1:2]) * H[:, 1]
            out.update({"S": S, "A_s_mri": A_s_mri, "A_s_pet": A_s_pet})
        return out

    def forward(self, batch: dict) -> dict:
        a = batch["availability"]
        key_padding_mask = a < 0.5  # True = masked (set to -inf before softmax)
        enc = self.encode(batch)
        H = enc["H"]
        if self.use_haf:
            fus = self.haf(H, enc["S"], key_padding_mask)
            H_fusion = fus["H_fusion"]
        else:
            fus, H_fusion = {}, H
        if self.use_transformer:
            H_ctx, layer_attn = self.context(H_fusion, key_padding_mask)
        else:
            H_ctx, layer_attn = self.no_context_norm(H_fusion), []
        w = a.unsqueeze(-1)
        h = (H_ctx * w).sum(1) / w.sum(1).clamp_min(1.0)  # pooled over available modality tokens
        return {
            "logits": self.diagnosis_head(h),
            "risk": self.risk_head(h),
            "embedding": h,
            "H_aligned": H,
            "H_context": H_ctx,
            "layer_attention": layer_attn,
            "fusion": fus,
            **{k: v for k, v in enc.items() if k.startswith("A_s") or k.startswith("fmap")},
        }

    def predict_proba(self, batch: dict) -> torch.Tensor:
        return F.softmax(self.forward(batch)["logits"], dim=-1)

    def l2_penalty(self) -> torch.Tensor:
        return sum((p ** 2).sum() for n, p in self.named_parameters() if p.requires_grad and p.dim() > 1)


def build_model(cfg: dict, n_features: dict, **overrides) -> NeuroMESANet:
    m = cfg["model"]
    kwargs = dict(
        n_clinical=n_features["clinical"], n_biomarker=n_features["biomarker"], n_cognitive=n_features["cognitive"],
        n_classes=len(cfg["data"]["classes"]), n_endpoints=len(cfg["progression"]["endpoints"]),
        embed_dim=m["embed_dim"], transformer_layers=m["transformer_layers"], heads=m["attention_heads"],
        dropout=m["dropout"], tabular_hidden=tuple(m["tabular_hidden"]),
        pretrained_imaging_weights=m.get("pretrained_imaging_weights"),
        use_hybrid_attention=m.get("use_hybrid_attention", True), use_transformer=m.get("use_transformer", True),
        use_cross_modal=m.get("use_cross_modal", True))
    kwargs.update(overrides)
    return NeuroMESANet(**kwargs)
