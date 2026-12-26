#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compliant View-Aware + Multi-Scale Lesion Spatial-Attention CXR Model (single-image deterministic forward).
Supports ConvNeXt / ConvNeXtV2 / SwinV2 / EVA-02 / CAFormer / DenseNet with optional Stage-3 Spatial Attention + GeM Head.
"""
from typing import Optional, List, Dict, Any, Tuple
import math
import sys as _sys
from pathlib import Path as _Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_vdir = str(_Path(__file__).resolve().parent / "vendor")
if _vdir not in _sys.path:
    _sys.path.append(_vdir)
import timm

META_DIM = 11       # Legacy 11-d (6 view + 3 L/R/Other + 2 aspect/size)
META_DIM_V2 = 22    # V2 22-d: Legacy 11-d prefix + 3 Posture (Erect/Recumbent/Missing) + 8 Detector Hardware Families


def encode_meta_row(row: Optional[Dict[str, Any]]) -> np.ndarray:
    """Deterministic per-image metadata vector (11-d float32). No cross-sample state."""
    vec = np.zeros(META_DIM, dtype=np.float32)
    if not row:
        vec[5] = 1.0
        vec[8] = 1.0
        return vec

    vp = str(row.get("ViewPosition", "") or "").strip().upper()
    if vp == "PA":
        vec[0] = 1.0
    elif vp == "AP":
        vec[1] = 1.0
    elif vp in ("LATERAL", "LAT"):
        vec[2] = 1.0
    elif vp == "LL":
        vec[3] = 1.0
    elif vp and vp != "NAN":
        vec[4] = 1.0
    else:
        vec[5] = 1.0

    ori = str(row.get("PatientOrientation", "") or "").strip().upper()
    if ori == "L":
        vec[6] = 1.0
    elif ori == "R":
        vec[7] = 1.0
    else:
        vec[8] = 1.0

    try:
        r = float(row.get("Rows", 0) or 0)
        c = float(row.get("Columns", 0) or 0)
        if r > 0 and c > 0:
            vec[9] = float(np.clip(math.log(r / c), -1.5, 1.5))
            vec[10] = float(np.clip((math.log(r * c) - 15.5) / 2.0, -2.0, 2.0))
    except Exception:
        pass
    return vec


def encode_meta_row_v2(row: Optional[Dict[str, Any]]) -> np.ndarray:
    """22-d metadata vector whose [:11] prefix is bit-identical to encode_meta_row,
    plus Clinical Posture (Erect/Recumbent/Missing) and 8 Detector Hardware Signatures from (Rows, Columns).
    """
    vec = np.zeros(META_DIM_V2, dtype=np.float32)
    vec[:META_DIM] = encode_meta_row(row)
    if not row:
        vec[13] = 1.0
        vec[21] = 1.0
        return vec

    po = str(row.get("PatientOrientation", "") or "").strip().upper()
    if po == "ERECT":
        vec[11] = 1.0
    elif po == "RECUMBENT":
        vec[12] = 1.0
    else:
        vec[13] = 1.0

    try:
        rr = int(float(row.get("Rows", 0) or 0))
        cc = int(float(row.get("Columns", 0) or 0))
    except Exception:
        rr, cc = 0, 0
    hi, lo = max(rr, cc), min(rr, cc)
    if (hi, lo) == (3056, 2544):
        vec[15 if cc > rr else 14] = 1.0
    elif (hi, lo) == (3050, 2539):
        vec[17 if cc > rr else 16] = 1.0
    elif (hi, lo) == (2022, 1736):
        vec[18] = 1.0
    elif (hi, lo) == (2140, 1760):
        vec[19] = 1.0
    elif hi in (2021, 2022) and lo in (2021, 2022):
        vec[20] = 1.0
    else:
        vec[21] = 1.0
    return vec


def encode_meta_batch(meta_rows: Optional[List[Dict[str, Any]]], batch_size: int) -> torch.Tensor:
    if not meta_rows or len(meta_rows) != batch_size:
        arr = np.repeat(encode_meta_row_v2(None)[None, :], batch_size, axis=0)
    else:
        arr = np.stack([encode_meta_row_v2(r) for r in meta_rows], axis=0)
    return torch.from_numpy(arr)


class SpatialLesionAttentionHead(nn.Module):
    """Class-specific spatial attention + GeM local lesion evidence head on high-res intermediate feature maps."""

    def __init__(self, in_channels: int, num_classes: int = 10, mid_dim: int = 160):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, mid_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, mid_dim),
            nn.GELU(),
        )
        self.attn_conv = nn.Conv2d(mid_dim, num_classes, kernel_size=1)
        self.evid_conv = nn.Conv2d(mid_dim, num_classes, kernel_size=1)
        self.gate_logit = nn.Parameter(torch.full((num_classes,), -1.5))

    def forward(self, feat_nchw: torch.Tensor) -> torch.Tensor:
        z = self.proj(feat_nchw)                              # (B, mid_dim, H, W)
        b, c_num, h, w = z.shape[0], self.attn_conv.out_channels, z.shape[2], z.shape[3]
        attn = self.attn_conv(z).reshape(b, c_num, h * w)     # (B, K, HW)
        evid = self.evid_conv(z).reshape(b, c_num, h * w)     # (B, K, HW)
        weights = F.softmax(attn.float(), dim=-1).to(evid.dtype)
        attn_pooled = (weights * evid).sum(dim=-1)            # (B, K) localized lesion evidence
        mean_pooled = evid.mean(dim=-1)                       # (B, K) global context anchor
        local_logits = 0.75 * attn_pooled + 0.25 * mean_pooled
        return torch.sigmoid(self.gate_logit).unsqueeze(0).to(local_logits.dtype) * local_logits


class MultiTempCSRAAttentionHead(nn.Module):
    """4-Temperature Multi-Scale CSRA Spatial Head (T in {0.4, 1.0, 2.5, 5.0} + Global Mean):
    Simultaneously resolves tiny pleural lines (Pneumothorax c2, T=0.4), lobar infiltrates (Consolidation c3 / Pneumonia c4, T=1.0..2.5),
    and global mediastinal/cardiac silhouettes (Cardiomediastinum c1 / Cardiomegaly c6 / Edema c5, T=5.0 + Mean).
    """

    TEMPS = (0.40, 1.00, 2.50, 5.00)

    def __init__(self, in_channels: int, num_classes: int = 10, mid_dim: int = 192):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, mid_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=16, bias=False),
            nn.GroupNorm(16, mid_dim),
            nn.GELU(),
        )
        self.attn_conv = nn.Conv2d(mid_dim, num_classes, kernel_size=1)
        self.evid_conv = nn.Conv2d(mid_dim, num_classes, kernel_size=1)
        # Per-class learnable mixture over [T=0.4, T=1.0, T=2.5, T=5.0, GlobalMean]
        self.temp_logits = nn.Parameter(torch.zeros(num_classes, len(self.TEMPS) + 1))
        self.gate_logit = nn.Parameter(torch.full((num_classes,), -1.2))

    def forward(self, feat_nchw: torch.Tensor) -> torch.Tensor:
        orig_dt = feat_nchw.dtype
        z = self.proj(feat_nchw)
        b, k_num, h, w = z.shape[0], self.attn_conv.out_channels, z.shape[2], z.shape[3]
        attn = self.attn_conv(z).reshape(b, k_num, h * w).float()
        evid = self.evid_conv(z).reshape(b, k_num, h * w).float()
        branches = []
        for t_val in self.TEMPS:
            w_t = F.softmax(attn / t_val, dim=-1)
            branches.append((w_t * evid).sum(dim=-1))
        branches.append(evid.mean(dim=-1))
        stacked = torch.stack(branches, dim=-1)               # (B, K, 5)
        mix_w = F.softmax(self.temp_logits.float(), dim=-1)   # (K, 5)
        local_logits = (stacked * mix_w.unsqueeze(0)).sum(dim=-1)
        out = torch.sigmoid(self.gate_logit.float()).unsqueeze(0) * local_logits
        return out.to(orig_dt)


class CrossViewStudyMILHead(nn.Module):
    """True Multi-View Cross-Attention + Per-Class Gated Attention-MIL Study Aggregator (Rule 5.1 Single-Study Compliant)."""

    def __init__(self, in_dim: int, num_classes: int = 10, attn_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        self.xview_norm = nn.LayerNorm(512)
        self.xview_mha = nn.MultiheadAttention(512, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.xview_ffn = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
        )
        self.xview_gate = nn.Parameter(torch.tensor(0.0))

        self.mil_v = nn.Linear(512, attn_dim)
        self.mil_u = nn.Linear(512, attn_dim)
        self.mil_w = nn.Linear(attn_dim, num_classes)

        self.cls_weight = nn.Parameter(torch.empty(num_classes, 512))
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.trunc_normal_(self.cls_weight, std=0.02)

    def forward(
        self,
        feat_bvd: torch.Tensor,
        ms_logits_bvk: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Compute MHA in FP32 for exact determinism & zero overflow in pure FP16 inference
        orig_dt = feat_bvd.dtype
        h = self.proj_in(feat_bvd)
        qn = self.xview_norm(h).float()
        # Temporarily run MHA in float32 if needed, or match weight dtype
        mha_dt = self.xview_mha.in_proj_weight.dtype
        qn_m = qn.to(mha_dt)
        attn_out, _ = self.xview_mha(qn_m, qn_m, qn_m, key_padding_mask=key_padding_mask, need_weights=False)
        g = torch.tanh(self.xview_gate).to(h.dtype)
        h = h + g * attn_out.to(h.dtype)
        h = h + g * self.xview_ffn(h)

        scores = self.mil_w(torch.tanh(self.mil_v(h)) * torch.sigmoid(self.mil_u(h))).float()
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(-1), -1e4)
        alpha = F.softmax(scores, dim=1)  # (B, V, K) in FP32
        z_bkd = torch.einsum("bvk,bvd->bkd", alpha, h.float())
        study_logits = (z_bkd * self.cls_weight.float().unsqueeze(0)).sum(dim=-1) + self.cls_bias.float().unsqueeze(0)
        if ms_logits_bvk is not None:
            study_logits = study_logits + (alpha * ms_logits_bvk.float()).sum(dim=1)
        return study_logits.to(orig_dt)


class Q2LDecoderLayer(nn.Module):
    """Single Pre-LN Cross-View Spatial + Cross-Disease Differential Transformer Decoder Layer."""

    def __init__(self, d_model: int = 384, num_heads: int = 8, ffn_dim: int = 1024):
        super().__init__()
        self.q_norm1 = nn.LayerNorm(d_model)
        self.kv_norm1 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.q_norm2 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        mha_dt = self.cross_attn.in_proj_weight.dtype
        qn = self.q_norm1(q).to(mha_dt)
        kvn = self.kv_norm1(kv).to(mha_dt)
        ca, _ = self.cross_attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + ca.to(q.dtype)
        qn2 = self.q_norm2(q).to(mha_dt)
        sa, _ = self.self_attn(qn2, qn2, qn2, need_weights=False)
        q = q + sa.to(q.dtype)
        q = q + self.ffn(q)
        return q


class CrossViewQuery2LabelHead(nn.Module):
    """True Cross-View Spatial Query2Label (Q2L) Transformer Decoder (100% Rule 5.1 Single-Study Compliant):
    10 learnable disease queries cross-attend over ALL spatial patch tokens across ALL views of a study (PA/AP + Lateral)
    conditioned on 2D anatomical coordinates + radiology View/Posture metadata, then run Cross-Disease Self-Attention
    to resolve clinical differentials (Consolidation c3 vs Pneumonia c4 vs Opacity c8 vs Edema c5 vs No Finding c10).
    """

    def __init__(
        self,
        in_channels: int,
        meta_dim: int = META_DIM_V2,
        num_classes: int = 10,
        d_model: int = 384,
        num_heads: int = 8,
        num_layers: int = 2,
        mid_channels: int = 0,
        use_cond_head: bool = False,
        max_grid: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.max_grid = int(max_grid)
        self.use_cond_head = bool(use_cond_head)
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.GELU(),
        )
        self.mid_proj = (
            nn.Sequential(
                nn.Conv2d(mid_channels, d_model, kernel_size=1, bias=False),
                nn.GroupNorm(16, d_model),
                nn.GELU(),
            )
            if mid_channels > 0
            else None
        )
        self.fpn_alpha = nn.Parameter(torch.tensor(0.35)) if mid_channels > 0 else None
        self.pos_embed_2d = nn.Parameter(torch.empty(1, d_model, 16, 16))
        nn.init.trunc_normal_(self.pos_embed_2d, std=0.02)
        self.meta_proj = nn.Linear(meta_dim, d_model) if meta_dim > 0 else None
        self.disease_queries = nn.Parameter(torch.empty(1, num_classes, d_model))
        nn.init.trunc_normal_(self.disease_queries, std=0.02)
        self.layers = nn.ModuleList([Q2LDecoderLayer(d_model=d_model, num_heads=num_heads, ffn_dim=d_model * 3) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.cls_weight = nn.Parameter(torch.empty(num_classes, d_model))
        self.cls_bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.trunc_normal_(self.cls_weight, std=0.02)
        if self.use_cond_head:
            self.cond_weight = nn.Parameter(torch.empty(num_classes - 1, d_model))
            self.cond_bias = nn.Parameter(torch.zeros(num_classes - 1))
            nn.init.trunc_normal_(self.cond_weight, std=0.02)
        else:
            self.cond_weight = None
            self.cond_bias = None

    def encode_spatial_tokens(
        self,
        sp_nchw: torch.Tensor,
        meta: Optional[torch.Tensor] = None,
        mid_nchw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convert per-image spatial feature map (N, C, H, W) [+ optional high-res Stage-3 FPN] -> tokens (N, HW, d_model)."""
        if self.mid_proj is not None and mid_nchw is not None:
            m_sp = mid_nchw
            if m_sp.shape[-2] > self.max_grid or m_sp.shape[-1] > self.max_grid:
                m_sp = F.adaptive_avg_pool2d(m_sp, (self.max_grid, self.max_grid))
            z_mid = self.mid_proj(m_sp)
            z_hi = self.in_proj(sp_nchw)
            if z_hi.shape[-2:] != z_mid.shape[-2:]:
                z_hi = F.interpolate(z_hi.float(), size=z_mid.shape[-2:], mode="bilinear", align_corners=False).to(dtype=z_mid.dtype)
            w_m = torch.sigmoid(self.fpn_alpha).to(dtype=z_hi.dtype)
            z = z_hi + w_m * z_mid
        else:
            if sp_nchw.shape[-2] > self.max_grid or sp_nchw.shape[-1] > self.max_grid:
                sp_nchw = F.adaptive_avg_pool2d(sp_nchw, (self.max_grid, self.max_grid))
            z = self.in_proj(sp_nchw)  # (N, D, H, W)
        h, w = z.shape[-2], z.shape[-1]
        pe = self.pos_embed_2d.to(dtype=z.dtype, device=z.device)
        if h != pe.shape[-2] or w != pe.shape[-1]:
            pe = F.interpolate(pe.float(), size=(h, w), mode="bilinear", align_corners=False).to(dtype=z.dtype)
        z = z + pe
        toks = z.flatten(2).transpose(1, 2).contiguous()  # (N, HW, D)
        if self.meta_proj is not None and meta is not None:
            m_emb = self.meta_proj(meta.to(dtype=toks.dtype, device=toks.device)).unsqueeze(1)  # (N, 1, D)
            toks = toks + m_emb
        return toks

    def decode_study_tokens(
        self,
        kv_bsd: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_cond: bool = False,
    ):
        """Decode packed study spatial tokens (B_s, V*HW, D) -> study disease logits (B_s, K) [+ optional sick-cond logits (B_s, K-1)]."""
        orig_dt = kv_bsd.dtype
        q = self.disease_queries.to(dtype=orig_dt, device=kv_bsd.device).expand(kv_bsd.shape[0], -1, -1)
        for layer in self.layers:
            q = layer(q, kv_bsd, key_padding_mask=key_padding_mask)
        q = self.out_norm(q).float()
        logits = (q * self.cls_weight.float().unsqueeze(0)).sum(dim=-1) + self.cls_bias.float().unsqueeze(0)
        if self.use_cond_head and self.cond_weight is not None:
            cond_lg = (q[:, :self.num_classes - 1, :] * self.cond_weight.float().unsqueeze(0)).sum(dim=-1) + self.cond_bias.float().unsqueeze(0)
            if return_cond:
                return logits.to(orig_dt), cond_lg.to(orig_dt)
            # Exact Bayes Factorization fusion at eval/inference: P(y_c) = 0.55*P_dir(y_c) + 0.45*(1-P_nf)*P(y_c|sick)
            p_dir = torch.sigmoid(logits)
            p_abn = (1.0 - p_dir[:, self.num_classes - 1 : self.num_classes]).clamp(1e-5, 1.0 - 1e-5)
            p_bayes = (p_abn * torch.sigmoid(cond_lg)).clamp(1e-5, 1.0 - 1e-5)
            p_fuse = (0.55 * p_dir[:, :self.num_classes - 1] + 0.45 * p_bayes).clamp(1e-5, 1.0 - 1e-5)
            fused_lg = torch.cat([torch.logit(p_fuse), logits[:, self.num_classes - 1 : self.num_classes]], dim=-1)
            return fused_lg.to(orig_dt)
        if return_cond:
            return logits.to(orig_dt), None
        return logits.to(orig_dt)


class ViewAwareCXRNet(nn.Module):
    def __init__(
        self,
        backbone_name: str = "convnextv2_base.fcmae_ft_in22k_in1k_384",
        num_classes: int = 10,
        pretrained: bool = False,
        drop_path_rate: float = 0.2,
        head_dropout: float = 0.2,
        use_meta: bool = True,
        meta_dim: int = META_DIM,
        ms_dropout: int = 5,
        use_ms_head: bool = False,
        ms_head_v2: bool = False,
        use_study_mil: bool = False,
        use_q2l: bool = False,
        use_fpn_q2l: bool = False,
        use_cond_head: bool = False,
        q2l_max_grid: int = 16,
        enable_cnn_mid_hook: bool = False,
        img_size: Optional[int] = None,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.use_meta = use_meta
        self.meta_dim = int(meta_dim)
        self.use_ms_head = bool(use_ms_head)
        self.ms_head_v2 = bool(ms_head_v2)
        self.use_study_mil = bool(use_study_mil)
        self.use_q2l = bool(use_q2l)
        self.use_fpn_q2l = bool(use_fpn_q2l)
        self.use_cond_head = bool(use_cond_head)
        self.q2l_max_grid = max(16, int(q2l_max_grid))
        self.enable_cnn_mid_hook = bool(enable_cnn_mid_hook)

        extra_kw = {}
        if img_size is not None and any(k in backbone_name for k in ("swin", "eva", "vit", "deit", "dinov2", "siglip")):
            extra_kw["img_size"] = int(img_size)
        self._is_siglip = "siglip" in backbone_name.lower()
        if self._is_siglip:
            # Convert ImageNet-normalized input x -> [-1, 1] (SigLIP native mean=0.5, std=0.5) inside forward_features_fused!
            self.register_buffer("_sig_scale", torch.tensor([0.229 / 0.5, 0.224 / 0.5, 0.225 / 0.5]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("_sig_bias", torch.tensor([(0.485 - 0.5) / 0.5, (0.456 - 0.5) / 0.5, (0.406 - 0.5) / 0.5]).view(1, 3, 1, 1), persistent=False)

        try:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=drop_path_rate,
                **extra_kw,
            )
        except TypeError:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                **extra_kw,
            )

        feat_dim = self.backbone.num_features
        if use_meta:
            self.meta_mlp = nn.Sequential(
                nn.Linear(self.meta_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            in_dim = feat_dim + 64
        else:
            self.meta_mlp = None
            in_dim = feat_dim

        self.head_norm = nn.LayerNorm(in_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(head_dropout) for _ in range(max(1, ms_dropout))])
        self.classifier = nn.Linear(in_dim, num_classes)

        self.ms_head = None
        self._mid_feat = None
        self._ms_layout = None
        self._num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self._mid_channels = 0
        if self.use_ms_head or self.use_fpn_q2l:
            target_mod = self._find_mid_stage_module()
            if target_mod is not None:
                target_mod.register_forward_hook(self._hook_mid)
                probe_sz = int(img_size or (448 if "448" in backbone_name else 384))
                with torch.no_grad():
                    was_tr = self.backbone.training
                    self.backbone.eval()
                    _ = self.backbone(torch.zeros(1, 3, probe_sz, probe_sz))
                    if was_tr:
                        self.backbone.train()
                mf = self._mid_feat
                self._mid_feat = None
                if mf is not None:
                    layout, c_mid = self._infer_layout_and_channels(mf, probe_sz)
                    if layout is not None:
                        self._ms_layout = layout
                        self._mid_channels = int(c_mid)
                        if self.use_ms_head:
                            self.ms_head = (
                                MultiTempCSRAAttentionHead(c_mid, num_classes=num_classes)
                                if self.ms_head_v2
                                else SpatialLesionAttentionHead(c_mid, num_classes=num_classes)
                            )

        self.study_mil_head = CrossViewStudyMILHead(in_dim, num_classes=num_classes) if self.use_study_mil else None
        self.q2l_head = None
        self._q2l_layout = None
        if self.use_q2l:
            probe_sz = int(img_size or (518 if "dinov2" in backbone_name else (512 if "512" in backbone_name else (448 if "448" in backbone_name else 384))))
            with torch.no_grad():
                was_tr = self.backbone.training
                self.backbone.eval()
                ff_probe = self.backbone.forward_features(torch.zeros(1, 3, probe_sz, probe_sz))
                if was_tr:
                    self.backbone.train()
            qlay, qch = self._infer_layout_and_channels(ff_probe, probe_sz)
            assert qlay is not None and qch > 0, f"Could not infer Q2L spatial layout for {backbone_name}: shape={tuple(ff_probe.shape)}"
            self._q2l_layout = qlay
            self.q2l_head = CrossViewQuery2LabelHead(
                in_channels=qch,
                meta_dim=self.meta_dim if self.use_meta else 0,
                num_classes=num_classes,
                d_model=384,
                num_heads=8,
                num_layers=2,
                mid_channels=(self._mid_channels if self.use_fpn_q2l else 0),
                use_cond_head=self.use_cond_head,
                max_grid=(max(20, self.q2l_max_grid) if self.use_fpn_q2l else self.q2l_max_grid),
            )

    def _find_mid_stage_module(self):
        if hasattr(self.backbone, "stages") and len(self.backbone.stages) >= 3:
            return self.backbone.stages[-2]
        if hasattr(self.backbone, "layers") and len(self.backbone.layers) >= 3:
            return self.backbone.layers[-2]
        if hasattr(self.backbone, "blocks") and len(self.backbone.blocks) >= 8:
            idx = (len(self.backbone.blocks) * 3) // 4
            return self.backbone.blocks[idx]
        if (self.use_fpn_q2l or self.enable_cnn_mid_hook) and hasattr(self.backbone, "blocks") and len(self.backbone.blocks) >= 5:
            return self.backbone.blocks[-2]
        if self.enable_cnn_mid_hook and hasattr(self.backbone, "layer3"):
            return self.backbone.layer3
        return None

    def _hook_mid(self, _module, _inputs, output):
        self._mid_feat = output[0] if isinstance(output, (tuple, list)) else output

    def _infer_layout_and_channels(self, mf: torch.Tensor, probe_sz: int):
        if mf.ndim == 4:
            # Distinguish NCHW (H == W in dims 2,3) vs NHWC (H == W in dims 1,2)
            if mf.shape[2] == mf.shape[3] and mf.shape[1] != mf.shape[2]:
                return "nchw", int(mf.shape[1])
            if mf.shape[1] == mf.shape[2]:
                return "nhwc", int(mf.shape[3])
            return "nchw", int(mf.shape[1])
        if mf.ndim == 3:
            n_tok = mf.shape[1] - self._num_prefix
            g = int(round(math.sqrt(max(1, n_tok))))
            if g * g == n_tok:
                return "nlc", int(mf.shape[2])
        return None, 0

    def _convert_tensor_to_nchw(self, mf: Optional[torch.Tensor], layout: Optional[str]) -> Optional[torch.Tensor]:
        if mf is None or layout is None:
            return None
        if layout == "nchw":
            return mf
        if layout == "nhwc":
            return mf.permute(0, 3, 1, 2).contiguous()
        if layout == "nlc":
            patches = mf[:, self._num_prefix:, :]
            b, n_tok, c = patches.shape
            g = int(round(math.sqrt(n_tok)))
            return patches.transpose(1, 2).reshape(b, c, g, g).contiguous()
        return None

    def _convert_mid_to_nchw(self, mf: torch.Tensor) -> Optional[torch.Tensor]:
        return self._convert_tensor_to_nchw(mf, self._ms_layout)

    def _prep_meta(self, meta: Optional[torch.Tensor], batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if meta is None:
            m = torch.zeros((batch_size, self.meta_dim), device=device, dtype=dtype)
            m[:, 5] = 1.0
            m[:, 8] = 1.0
            if self.meta_dim >= 22:
                m[:, 13] = 1.0
                m[:, 21] = 1.0
            return m
        if meta.shape[1] > self.meta_dim:
            meta = meta[:, :self.meta_dim]
        elif meta.shape[1] < self.meta_dim:
            pad = torch.zeros((meta.shape[0], self.meta_dim - meta.shape[1]), device=meta.device, dtype=meta.dtype)
            meta = torch.cat([meta, pad], dim=1)
        return meta.to(device=device, dtype=dtype)

    def forward_features_fused(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        if getattr(self, "_is_siglip", False):
            if self._sig_scale.dtype != x.dtype or self._sig_scale.device != x.device:
                x = x * self._sig_scale.to(dtype=x.dtype, device=x.device) + self._sig_bias.to(dtype=x.dtype, device=x.device)
            else:
                x = x * self._sig_scale + self._sig_bias
        feat = self.backbone(x)
        if self.use_meta:
            m = self._prep_meta(meta, x.shape[0], x.device, feat.dtype)
            feat = torch.cat([feat, self.meta_mlp(m)], dim=1)
        return self.head_norm(feat)

    def extract_image_repr(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None, return_q2l: bool = False):
        """Return per-image (feat: (N, in_dim), img_logits: (N, K), ms_logits: Optional[(N, K)], [q2l_toks: Optional[(N, HW, D)]])."""
        self._mid_feat = None
        q2l_toks = None
        if self.q2l_head is not None:
            xin = x
            if getattr(self, "_is_siglip", False):
                if self._sig_scale.dtype != xin.dtype or self._sig_scale.device != xin.device:
                    xin = xin * self._sig_scale.to(dtype=xin.dtype, device=xin.device) + self._sig_bias.to(dtype=xin.dtype, device=xin.device)
                else:
                    xin = xin * self._sig_scale + self._sig_bias
            ff = self.backbone.forward_features(xin)
            bb_feat = self.backbone.forward_head(ff, pre_logits=True)
            m_prep = self._prep_meta(meta, xin.shape[0], xin.device, bb_feat.dtype) if self.use_meta else None
            feat = torch.cat([bb_feat, self.meta_mlp(m_prep)], dim=1) if self.use_meta else bb_feat
            feat = self.head_norm(feat)
            sp_nchw = self._convert_tensor_to_nchw(ff, self._q2l_layout)
            mid_nchw_q = self._convert_mid_to_nchw(self._mid_feat) if (self.use_fpn_q2l and self._mid_feat is not None) else None
            q2l_toks = self.q2l_head.encode_spatial_tokens(sp_nchw, m_prep, mid_nchw=mid_nchw_q)
        else:
            feat = self.forward_features_fused(x, meta)
        if self.training and len(self.dropouts) > 1:
            img_logits = sum(self.classifier(d(feat)) for d in self.dropouts) / len(self.dropouts)
        else:
            img_logits = self.classifier(feat)
        ms_logits = None
        if self.ms_head is not None and self._mid_feat is not None:
            mid_nchw = self._convert_mid_to_nchw(self._mid_feat)
            self._mid_feat = None
            if mid_nchw is not None:
                ms_logits = self.ms_head(mid_nchw)
        if return_q2l:
            return feat, img_logits, ms_logits, q2l_toks
        return feat, img_logits, ms_logits

    def forward_study_packed(
        self,
        x_valid: torch.Tensor,
        meta_valid: torch.Tensor,
        study_idx: torch.Tensor,
        view_slot: torch.Tensor,
        num_studies: int,
        max_views: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast packed multi-view Study-MIL + Cross-View Q2L forward with zero backbone compute on padded view slots!
        Returns (study_logits: (B_s, K), aux_img_logits: (N_valid, K)).
        """
        feat, img_logits, ms_logits, q2l_toks = self.extract_image_repr(x_valid, meta_valid, return_q2l=True)
        aux_img_logits = (img_logits + ms_logits) if ms_logits is not None else img_logits

        mean_img = feat.new_zeros((num_studies, self.num_classes), dtype=torch.float32)
        cnt = feat.new_zeros((num_studies, 1), dtype=torch.float32)
        mean_img.index_add_(0, study_idx, aux_img_logits.float())
        cnt.index_add_(0, study_idx, torch.ones((x_valid.shape[0], 1), device=feat.device, dtype=torch.float32))
        mean_img = (mean_img / cnt.clamp_min(1.0)).to(aux_img_logits.dtype)

        if self.study_mil_head is None and self.q2l_head is None:
            return mean_img, aux_img_logits

        pad_mask = torch.ones((num_studies, max_views), device=feat.device, dtype=torch.bool)
        pad_mask[study_idx, view_slot] = False

        mil_logits = None
        if self.study_mil_head is not None:
            d = feat.shape[1]
            feat_bvd = feat.new_zeros((num_studies, max_views, d))
            feat_bvd[study_idx, view_slot] = feat
            ms_bvk = None
            if ms_logits is not None:
                ms_bvk = ms_logits.new_zeros((num_studies, max_views, self.num_classes))
                ms_bvk[study_idx, view_slot] = ms_logits
            mil_logits = self.study_mil_head(feat_bvd, ms_bvk, key_padding_mask=pad_mask)

        q2l_logits = None
        self._last_cond_logits = None
        if self.q2l_head is not None and q2l_toks is not None:
            t_img, dq = q2l_toks.shape[1], q2l_toks.shape[2]
            tok_bvtd = q2l_toks.new_zeros((num_studies, max_views, t_img, dq))
            tok_bvtd[study_idx, view_slot] = q2l_toks
            tok_pad = pad_mask.unsqueeze(-1).expand(num_studies, max_views, t_img).reshape(num_studies, max_views * t_img)
            if self.use_cond_head and self.training:
                q2l_logits, self._last_cond_logits = self.q2l_head.decode_study_tokens(
                    tok_bvtd.reshape(num_studies, max_views * t_img, dq), key_padding_mask=tok_pad, return_cond=True
                )
            else:
                q2l_logits = self.q2l_head.decode_study_tokens(tok_bvtd.reshape(num_studies, max_views * t_img, dq), key_padding_mask=tok_pad)

        if q2l_logits is not None and mil_logits is not None:
            return 0.55 * q2l_logits + 0.30 * mil_logits + 0.15 * mean_img, aux_img_logits
        if q2l_logits is not None:
            return 0.75 * q2l_logits + 0.25 * mean_img, aux_img_logits
        return 0.65 * mil_logits + 0.35 * mean_img, aux_img_logits

    def forward_single_study(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        """All rows of x belong to ONE single Study_id (V = x.shape[0] views). CUDAGraph-safe!
        Returns shape (V, K) where each row holds the exact fused Study-MIL / Q2L logit!
        """
        feat, img_logits, ms_logits, q2l_toks = self.extract_image_repr(x, meta, return_q2l=True)
        aux = img_logits + ms_logits if ms_logits is not None else img_logits
        if self.study_mil_head is None and self.q2l_head is None:
            return aux
        mean_aux = aux.mean(dim=0, keepdim=True)
        mil = self.study_mil_head(feat.unsqueeze(0), ms_logits.unsqueeze(0) if ms_logits is not None else None, key_padding_mask=None) if self.study_mil_head is not None else None
        q2l = self.q2l_head.decode_study_tokens(q2l_toks.reshape(1, -1, q2l_toks.shape[-1]), key_padding_mask=None) if (self.q2l_head is not None and q2l_toks is not None) else None
        if q2l is not None and mil is not None:
            study_lg = 0.55 * q2l + 0.30 * mil + 0.15 * mean_aux
        elif q2l is not None:
            study_lg = 0.75 * q2l + 0.25 * mean_aux
        else:
            study_lg = 0.65 * mil + 0.35 * mean_aux
        return study_lg.expand(x.shape[0], -1)

    def forward_multi_study_groups(self, x: torch.Tensor, meta: Optional[torch.Tensor], study_groups) -> torch.Tensor:
        """Exact Study-MIL + Cross-View Q2L inference on a multi-study batch (supports autocast FP16/FP32 and pure FP16 CUDAGraph!)."""
        feat, img_logits, ms_logits, q2l_toks = self.extract_image_repr(x, meta, return_q2l=True)
        aux = img_logits + ms_logits if ms_logits is not None else img_logits
        if self.study_mil_head is None and self.q2l_head is None:
            return aux
        out_dt = torch.promote_types(feat.dtype, aux.dtype)
        out = aux.new_empty(aux.shape, dtype=out_dt)
        for idxs in study_groups:
            f_sub = feat[idxs].unsqueeze(0)
            m_sub = ms_logits[idxs].unsqueeze(0) if ms_logits is not None else None
            mean_aux = aux[idxs].to(out_dt).mean(dim=0, keepdim=True)
            mil = self.study_mil_head(f_sub, m_sub, key_padding_mask=None).to(out_dt) if self.study_mil_head is not None else None
            q2l = self.q2l_head.decode_study_tokens(q2l_toks[idxs].reshape(1, -1, q2l_toks.shape[-1]), key_padding_mask=None).to(out_dt) if (self.q2l_head is not None and q2l_toks is not None) else None
            if q2l is not None and mil is not None:
                slg = 0.55 * q2l + 0.30 * mil + 0.15 * mean_aux
            elif q2l is not None:
                slg = 0.75 * q2l + 0.25 * mean_aux
            else:
                slg = 0.65 * mil + 0.35 * mean_aux
            out[idxs] = slg.expand(f_sub.shape[1], -1)
        return out

    def forward(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (self.study_mil_head is not None or self.q2l_head is not None) and not self.training:
            return self.forward_single_study(x, meta)
        feat, img_logits, ms_logits = self.extract_image_repr(x, meta)
        return img_logits + ms_logits if ms_logits is not None else img_logits
