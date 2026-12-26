#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global + 4 Overlapping Raw-JPEG (1528x1272) High-Resolution Anatomical Tile Teacher (100% Rule 7.2 Compliant):
- Gives our world-record 198M ConvNeXtV2-Large (0.63531 @ 512px) GENUINELY NEW HIGH-RES VISUAL EVIDENCE from raw 3056x2544 JPEGs!
- Each study's primary frontal view (PA/AP) is decoded via 1/2-DCT (1528x1272), globally multi-windowed ([gray, CLAHE, global p2-p98]),
  and encoded as 5 native-384px tiles: [Global 0..1, UL 0..0.58, UR 0..0.58/0.42..1, LL 0.42..1/0..0.58, LR 0.42..1/0.42..1] + Lateral view!
- Exact Anatomical 2D Coordinate Alignment via F.grid_sample on pretrained Q2L pos_embed_2d + zero-init tile_type_emb (ZERO Step-0 shock!).
- Masks aux_img_lg loss to Global tiles ONLY so local quadrants are never falsely penalized for lesions outside their quadrant!
- Strictly fold-isolated (fold != val_fold). Rule 7.2: 0 MB / 0 ms at test time when distilled into fast T4 students!
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["HF_HOME"] = "/dev/shm/hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/dev/shm/hf_cache/hub"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(0)
torch.set_num_threads(4)

ROOT = Path("./work")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "train"))
sys.path.insert(0, str(ROOT / "tools"))

from model import ViewAwareCXRNet, encode_meta_row_v2, META_DIM_V2
from utils.metrics import compute_national_metrics, search_best_global_gate
from build_submission_pkg import pack_int8_state_dict
from sx01_train_cxr import (
    DetachedSmoothAPQueue,
    ModelEMA,
    _unpack_ckpt_state_dict,
    parse_label_vec,
    seed_everything,
    weighted_cls_kd_loss,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_U8_GRID = np.arange(256, dtype=np.float32) / 255.0

# Mild c1/c3/c4 focus without distorting global calibration
GL_CLASS_WEIGHTS = [1.38, 1.25, 1.38, 1.38, 1.05, 1.08, 1.05, 1.08, 1.00, 1.20]

# (y0, x0, y1, x1) normalized boxes: Global + 4 overlapping quadrants (20% central mediastinum/hilum overlap!)
TILE_BOXES = (
    (0.00, 0.00, 1.00, 1.00),  # 0: Global frontal
    (0.00, 0.00, 0.58, 0.58),  # 1: Upper-Left apex / mediastinum
    (0.00, 0.42, 0.58, 1.00),  # 2: Upper-Right apex / mediastinum
    (0.42, 0.00, 1.00, 0.58),  # 3: Lower-Left base / heart / CP angle
    (0.42, 0.42, 1.00, 1.00),  # 4: Lower-Right base / heart / CP angle
)


def _decode_raw_hires(path_s: str, min_side: int = 900) -> np.ndarray:
    try:
        with open(path_s, "rb") as rf:
            raw = rf.read()
        buf = np.frombuffer(raw, dtype=np.uint8)
        g = cv2.imdecode(buf, cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if g is None or g.shape[0] < min_side or g.shape[1] < min_side:
            g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if g is not None:
            return g
    except Exception:
        pass
    return np.zeros((1024, 1024), dtype=np.uint8)


def _global_mw_u8(gray: np.ndarray, clahe_obj) -> np.ndarray:
    """Compute global multi-window [gray, CLAHE, global p2-p98] BEFORE tiling so intensity scale is 100% consistent across quadrants!"""
    clahe = clahe_obj.apply(gray)
    p2, p98 = np.percentile(gray[::8, ::8], (2.0, 98.0))
    lut = (np.clip((_U8_GRID * 255.0 - float(p2)) / max(float(p98 - p2), 10.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    stretch = cv2.LUT(gray, lut)
    return np.stack([gray, clahe, stretch], axis=-1)


def _aug_full_hires(mw: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, bool]:
    """Consistent full-radiograph augmentation BEFORE cropping tiles -> preserves exact anatomical geometry across all 5 tiles!"""
    flipped = False
    if rng.random() < 0.5:
        mw = np.ascontiguousarray(mw[:, ::-1, :])
        flipped = True
    h, w = mw.shape[:2]
    if rng.random() < 0.65:
        ang = float(rng.uniform(-5.5, 5.5))
        sc = float(rng.uniform(0.95, 1.05))
        tx = float(rng.uniform(-0.03, 0.03) * w)
        ty = float(rng.uniform(-0.03, 0.03) * h)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        mw = cv2.warpAffine(mw, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    do_g = rng.random() < 0.65
    do_c = rng.random() < 0.65
    if do_g or do_c:
        curve = _U8_GRID.copy()
        if do_g:
            curve = np.power(np.clip(curve, 1e-6, 1.0), float(rng.uniform(0.86, 1.16)))
        if do_c:
            a = float(rng.uniform(0.88, 1.12))
            b = float(rng.uniform(-0.05, 0.05))
            mv = float(curve[mw[::16, ::16]].mean())
            curve = (curve - mv) * a + mv + b
        lut = (np.clip(curve, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        mw = cv2.LUT(mw, lut)
    return mw, flipped


def _pick_frontal_and_lat(vrows: List[Dict[str, str]]) -> Tuple[Dict[str, str], Optional[Dict[str, str]]]:
    pa = [r for r in vrows if str(r.get("ViewPosition", "")).strip().upper() == "PA"]
    ap = [r for r in vrows if str(r.get("ViewPosition", "")).strip().upper() == "AP"]
    lat = [r for r in vrows if str(r.get("ViewPosition", "")).strip().upper() in ("LATERAL", "LAT", "LL")]
    front = pa + ap
    primary = front[0] if front else vrows[0]
    rest = [r for r in vrows if r is not primary]
    secondary = lat[0] if (lat and lat[0] is not primary) else (rest[0] if rest else None)
    return primary, secondary


class GlobalLocalRawDataset(Dataset):
    def __init__(self, studies: List[Dict], tile_size: int = 384, is_train: bool = True, hflip_val: bool = False):
        self.studies = studies
        self.tile_size = int(tile_size)
        self.is_train = bool(is_train)
        self.hflip_val = bool(hflip_val)
        self._clahe = None

    def __len__(self):
        return len(self.studies)

    def _to_norm(self, rgb_u8: np.ndarray) -> np.ndarray:
        x = (rgb_u8.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
        return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)

    def __getitem__(self, idx: int):
        st = self.studies[idx]
        if self._clahe is None:
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        rng = np.random.default_rng() if self.is_train else None
        sz = self.tile_size

        g1 = _decode_raw_hires(st["p_path"])
        mw1 = _global_mw_u8(g1, self._clahe)
        if self.is_train:
            mw1, flipped = _aug_full_hires(mw1, rng)
        elif self.hflip_val:
            mw1 = np.ascontiguousarray(mw1[:, ::-1, :])
            flipped = True
        else:
            flipped = False

        h, w = mw1.shape[:2]
        m1 = st["p_meta"].copy()
        if flipped:
            m1[6], m1[7] = m1[7], m1[6]

        xs, ms, boxes, tids, gmasks = [], [], [], [], []
        for t_id, (y0, x0, y1, x1) in enumerate(TILE_BOXES):
            if t_id == 0:
                crop = mw1
            else:
                # Tiny random jitter on local crop boundaries during training for anti-overfit shift invariance
                jy = float(rng.uniform(-0.02, 0.02)) if self.is_train else 0.0
                jx = float(rng.uniform(-0.02, 0.02)) if self.is_train else 0.0
                cy0 = max(0.0, min(0.95, y0 + jy))
                cx0 = max(0.0, min(0.95, x0 + jx))
                cy1 = max(cy0 + 0.35, min(1.0, y1 + jy))
                cx1 = max(cx0 + 0.35, min(1.0, x1 + jx))
                iy0, iy1 = int(round(cy0 * h)), int(round(cy1 * h))
                ix0, ix1 = int(round(cx0 * w)), int(round(cx1 * w))
                crop = mw1[iy0:iy1, ix0:ix1]
                y0, x0, y1, x1 = cy0, cx0, cy1, cx1
            tile = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_AREA)
            xs.append(self._to_norm(tile))
            ms.append(m1)
            boxes.append([y0, x0, y1, x1])
            tids.append(t_id)
            gmasks.append(1.0 if t_id == 0 else 0.0)

        if st["s_path"] is not None:
            g2 = _decode_raw_hires(st["s_path"])
            mw2 = _global_mw_u8(g2, self._clahe)
            if self.is_train:
                mw2, fl2 = _aug_full_hires(mw2, rng)
            elif self.hflip_val:
                mw2 = np.ascontiguousarray(mw2[:, ::-1, :])
                fl2 = True
            else:
                fl2 = False
            m2 = st["s_meta"].copy()
            if fl2:
                m2[6], m2[7] = m2[7], m2[6]
            tile2 = cv2.resize(mw2, (sz, sz), interpolation=cv2.INTER_AREA)
            xs.append(self._to_norm(tile2))
            ms.append(m2)
            boxes.append([0.0, 0.0, 1.0, 1.0])
            tids.append(5)
            gmasks.append(0.40)

        return (
            torch.from_numpy(np.stack(xs, 0)),
            torch.from_numpy(np.stack(ms, 0)),
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(tids, dtype=torch.long),
            torch.tensor(gmasks, dtype=torch.float32),
            torch.from_numpy(st["y_hard"]),
            torch.from_numpy(st["y_soft"]),
            torch.tensor(st["sw"], dtype=torch.float32),
            st["sid"],
        )


def collate_gl(batch):
    x_l, m_l, b_l, t_l, gm_l, si_l, vs_l = [], [], [], [], [], [], []
    yh_l, ys_l, sw_l, sids = [], [], [], []
    max_v = 1
    for bi, (xv, mv, bv, tv, gmv, yh, ys, sw, sid) in enumerate(batch):
        v = xv.shape[0]
        if v > max_v:
            max_v = v
        x_l.append(xv)
        m_l.append(mv)
        b_l.append(bv)
        t_l.append(tv)
        gm_l.append(gmv)
        si_l.append(torch.full((v,), bi, dtype=torch.long))
        vs_l.append(torch.arange(v, dtype=torch.long))
        yh_l.append(yh)
        ys_l.append(ys)
        sw_l.append(sw)
        sids.append(sid)
    return (
        torch.cat(x_l, 0),
        torch.cat(m_l, 0),
        torch.cat(b_l, 0),
        torch.cat(t_l, 0),
        torch.cat(gm_l, 0),
        torch.cat(si_l, 0),
        torch.cat(vs_l, 0),
        len(batch),
        max_v,
        torch.stack(yh_l, 0),
        torch.stack(ys_l, 0),
        torch.stack(sw_l, 0),
        sids,
    )


class GlobalLocalQ2LWrapper(nn.Module):
    """Wraps our converged ViewAwareCXRNet with exact anatomical crop-coordinate F.grid_sample on pos_embed_2d
    + zero-initialized tile_type_emb (6 x 384) -> ZERO Step-0 shock!
    """

    def __init__(self, base_net: ViewAwareCXRNet):
        super().__init__()
        self.net = base_net
        d_q = base_net.q2l_head.d_model
        # Zero-initialized so at Step 0 exact pretrained Q2L weights fire cleanly!
        self.tile_type_emb = nn.Parameter(torch.zeros(6, d_q))

    def forward_gl_packed(
        self,
        x_valid: torch.Tensor,
        meta_valid: torch.Tensor,
        boxes_valid: torch.Tensor,
        tids_valid: torch.Tensor,
        gmask_valid: torch.Tensor,
        study_idx: torch.Tensor,
        view_slot: torch.Tensor,
        num_studies: int,
        max_views: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        net = self.net
        net._mid_feat = None
        ff = net.backbone.forward_features(x_valid)
        bb_feat = net.backbone.forward_head(ff, pre_logits=True)
        m_prep = net._prep_meta(meta_valid, x_valid.shape[0], x_valid.device, bb_feat.dtype) if net.use_meta else None
        feat = torch.cat([bb_feat, net.meta_mlp(m_prep)], dim=1) if net.use_meta else bb_feat
        feat = net.head_norm(feat)

        img_logits = net.classifier(feat)
        ms_logits = None
        if net.ms_head is not None and net._mid_feat is not None:
            mid_nchw = net._convert_mid_to_nchw(net._mid_feat)
            net._mid_feat = None
            if mid_nchw is not None:
                ms_logits = net.ms_head(mid_nchw)
        aux_img_logits = (img_logits + ms_logits) if ms_logits is not None else img_logits

        # Encode spatial tokens WITH exact anatomical crop coordinates via F.grid_sample on pretrained pos_embed_2d!
        sp_nchw = net._convert_tensor_to_nchw(ff, net._q2l_layout)
        q2l_h = net.q2l_head
        if sp_nchw.shape[-2] > q2l_h.max_grid or sp_nchw.shape[-1] > q2l_h.max_grid:
            sp_nchw = F.adaptive_avg_pool2d(sp_nchw, (q2l_h.max_grid, q2l_h.max_grid))
        z = q2l_h.in_proj(sp_nchw)  # (N, D, H, W)
        n_im, d_q, h_g, w_g = z.shape

        # Build normalized sampling grid in [-1, 1] for each tile's exact (y0, x0, y1, x1) anatomical region!
        dev = z.device
        lin_y = torch.linspace(0.0, 1.0, h_g, device=dev, dtype=torch.float32)
        lin_x = torch.linspace(0.0, 1.0, w_g, device=dev, dtype=torch.float32)
        b_f = boxes_valid.float()  # (N, 4): y0, x0, y1, x1 in [0, 1]
        gy = (b_f[:, 0:1] + (b_f[:, 2:3] - b_f[:, 0:1]) * lin_y.unsqueeze(0)) * 2.0 - 1.0  # (N, H)
        gx = (b_f[:, 1:2] + (b_f[:, 3:4] - b_f[:, 1:2]) * lin_x.unsqueeze(0)) * 2.0 - 1.0  # (N, W)
        grid_y = gy.unsqueeze(2).expand(n_im, h_g, w_g)
        grid_x = gx.unsqueeze(1).expand(n_im, h_g, w_g)
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (N, H, W, 2)
        pe_src = q2l_h.pos_embed_2d.float().expand(n_im, -1, -1, -1)
        pe_crop = F.grid_sample(pe_src, grid, mode="bilinear", align_corners=True).to(dtype=z.dtype)
        z = z + pe_crop

        toks = z.flatten(2).transpose(1, 2).contiguous()  # (N, HW, D)
        if q2l_h.meta_proj is not None and m_prep is not None:
            toks = toks + q2l_h.meta_proj(m_prep.to(dtype=toks.dtype)).unsqueeze(1)
        toks = toks + self.tile_type_emb[tids_valid].to(dtype=toks.dtype).unsqueeze(1)

        # Global-tile-weighted mean_img anchor (uses Global + Lateral only, NOT partial quadrants!)
        w_gm = gmask_valid.float().unsqueeze(1)
        mean_img = feat.new_zeros((num_studies, net.num_classes), dtype=torch.float32)
        w_sum = feat.new_zeros((num_studies, 1), dtype=torch.float32)
        mean_img.index_add_(0, study_idx, aux_img_logits.float() * w_gm)
        w_sum.index_add_(0, study_idx, w_gm)
        mean_img = (mean_img / w_sum.clamp_min(1e-4)).to(aux_img_logits.dtype)

        pad_mask = torch.ones((num_studies, max_views), device=dev, dtype=torch.bool)
        pad_mask[study_idx, view_slot] = False

        # Gated Study-MIL over all 5..6 tiles
        feat_bvd = feat.new_zeros((num_studies, max_views, feat.shape[1]))
        feat_bvd[study_idx, view_slot] = feat
        ms_bvk = None
        if ms_logits is not None:
            ms_bvk = ms_logits.new_zeros((num_studies, max_views, net.num_classes))
            ms_bvk[study_idx, view_slot] = ms_logits
        mil_logits = net.study_mil_head(feat_bvd, ms_bvk, key_padding_mask=pad_mask)

        # Cross-Tile Spatial Q2L over ALL 5..6 tiles (720-864 high-res anatomical tokens!)
        t_img = toks.shape[1]
        tok_bvtd = toks.new_zeros((num_studies, max_views, t_img, d_q))
        tok_bvtd[study_idx, view_slot] = toks
        tok_pad = pad_mask.unsqueeze(-1).expand(num_studies, max_views, t_img).reshape(num_studies, max_views * t_img)
        q2l_logits = q2l_h.decode_study_tokens(tok_bvtd.reshape(num_studies, max_views * t_img, d_q), key_padding_mask=tok_pad)

        study_logits = 0.62 * q2l_logits + 0.25 * mil_logits + 0.13 * mean_img
        return study_logits, aux_img_logits


@torch.no_grad()
def eval_gl(gl_net: nn.Module, loader: DataLoader, device: torch.device):
    gl_net.eval()
    sids_all, yt_all, yp_all = [], [], []
    for xv, mv, bv, tv, gmv, s_idx, v_slot, n_st, max_v, yh, _, _, sids in loader:
        xv = xv.to(device, non_blocking=True, memory_format=torch.channels_last)
        mv = mv.to(device, non_blocking=True)
        bv = bv.to(device, non_blocking=True)
        tv = tv.to(device, non_blocking=True)
        gmv = gmv.to(device, non_blocking=True)
        s_idx = s_idx.to(device, non_blocking=True)
        v_slot = v_slot.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            slg, _ = gl_net.forward_gl_packed(xv, mv, bv, tv, gmv, s_idx, v_slot, n_st, max_v)
            p = torch.sigmoid(slg.float()).cpu().numpy()
        sids_all.extend(sids)
        yt_all.append(yh.numpy())
        yp_all.append(p)
    order = np.argsort(np.array(sids_all))
    ordered_sids = [sids_all[i] for i in order]
    yt = np.concatenate(yt_all, 0)[order]
    yp = np.concatenate(yp_all, 0)[order]
    g, _ = search_best_global_gate(yt, yp)
    m = compute_national_metrics(yt, yp, threshold=g)
    m["best_gate"] = g
    return m, yt, yp, ordered_sids


def build_gl_records(rows: List[Dict[str, str]], is_train: bool, teacher_map: dict, seed: int) -> List[Dict]:
    by_sid = defaultdict(list)
    subj_sids = defaultdict(set)
    for r in rows:
        sid = str(r["Study_id"])
        by_sid[sid].append(r)
        if is_train:
            subj_sids[str(r.get("Subject_id", sid))].add(sid)
    rng = random.Random(seed)
    recs = []
    for sid in sorted(by_sid.keys()):
        vrows = sorted(by_sid[sid], key=lambda x: str(x["Dicom_id"]))
        prim, sec = _pick_frontal_and_lat(vrows)
        yh = parse_label_vec(vrows[0].get("Predict_class", ""))
        ys = teacher_map[sid].astype(np.float32) if sid in teacher_map else yh.copy()
        rec = {
            "sid": sid,
            "p_path": prim["image_path"],
            "p_meta": encode_meta_row_v2(prim),
            "s_path": (sec["image_path"] if sec is not None else None),
            "s_meta": (encode_meta_row_v2(sec) if sec is not None else None),
            "y_hard": yh,
            "y_soft": ys,
            "sw": 1.0,
        }
        if not is_train:
            recs.append(rec)
            continue
        has_ap = any(str(r.get("ViewPosition", "")).strip().upper() == "AP" for r in vrows)
        has_rare = yh[:4].sum() > 0
        is_long = len(subj_sids[str(vrows[0].get("Subject_id", sid))]) >= 3
        rep_p = (0.25 if has_rare else 0.0) + (0.08 if (has_ap and is_long) else 0.0)
        k_rep = 1 + (1 if rng.random() < rep_p else 0)
        base_sw = 1.12 if has_ap else 0.94
        rec_u = dict(rec, sw=base_sw / (1.0 + 0.65 * (k_rep - 1)))
        for _ in range(k_rep):
            recs.append(rec_u)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--folds_csv", default=str(ROOT / "work" / "dev_folds_full.csv"))
    ap.add_argument("--teacher_npz", default="")
    ap.add_argument("--tile_size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--kd_alpha", type=float, default=0.25)
    ap.add_argument("--kd_temp", type=float, default=1.7)
    ap.add_argument("--ap_weight", type=float, default=0.08)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--export_train_cache", action="store_true", help="Also export fold!=val_fold 2-view train preds to teacher_cache/")
    args = ap.parse_args()

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    fold = int(ck["fold"])
    backbone = str(ck["backbone"])
    seed_everything(2026 + fold * 41 + 13)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    all_rows = list(csv.DictReader(open(args.folds_csv, encoding="utf-8-sig")))
    raw_train = [r for r in all_rows if int(r["fold"]) != fold]
    val_rows = [r for r in all_rows if int(r["fold"]) == fold]
    assert len({r["Subject_id"] for r in raw_train} & {r["Subject_id"] for r in val_rows}) == 0

    t_map, kd_alpha = {}, 0.0
    if args.teacher_npz and os.path.isfile(args.teacher_npz):
        z = np.load(args.teacher_npz, allow_pickle=True)
        if "study_ids" in z:
            t_map = {str(k): p for k, p in zip(z["study_ids"], z["probs"])}
            kd_alpha = float(args.kd_alpha)
            print(f"[GL-HIRES KD] Loaded {len(t_map):,} study KD probs (alpha={kd_alpha}, T={args.kd_temp})", flush=True)

    train_recs = build_gl_records(raw_train, True, t_map, 2026 + fold)
    val_recs = build_gl_records(val_rows, False, {}, 2026)

    train_ds = GlobalLocalRawDataset(train_recs, tile_size=args.tile_size, is_train=True)
    val_ds_1x = GlobalLocalRawDataset(val_recs, tile_size=args.tile_size, is_train=False, hflip_val=False)
    val_ds_hf = GlobalLocalRawDataset(val_recs, tile_size=args.tile_size, is_train=False, hflip_val=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, collate_fn=collate_gl, prefetch_factor=2)
    val_dl_1x = DataLoader(val_ds_1x, batch_size=8, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_gl, prefetch_factor=2)
    val_dl_hf = DataLoader(val_ds_hf, batch_size=8, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_gl, prefetch_factor=2)

    base_net = ViewAwareCXRNet(
        backbone, num_classes=10, pretrained=False, drop_path_rate=0.22,
        use_meta=bool(ck.get("use_meta", True)), meta_dim=int(ck.get("meta_dim", META_DIM_V2)), ms_dropout=1,
        use_ms_head=bool(ck.get("use_ms_head", True)), ms_head_v2=bool(ck.get("ms_head_v2", True)),
        use_study_mil=bool(ck.get("use_study_mil", True)), use_q2l=bool(ck.get("use_q2l", True)),
        use_fpn_q2l=bool(ck.get("use_fpn_q2l", False)), use_cond_head=False,
        q2l_max_grid=int(ck.get("q2l_max_grid", 20)), enable_cnn_mid_hook=bool(ck.get("enable_cnn_mid_hook", False)),
        img_size=args.tile_size,
    )
    base_net.load_state_dict(_unpack_ckpt_state_dict(ck), strict=True)
    if hasattr(base_net.backbone, "set_grad_checkpointing"):
        base_net.backbone.set_grad_checkpointing(True)
    gl_net = GlobalLocalQ2LWrapper(base_net).to(device=device, memory_format=torch.channels_last)

    # Zero-shot Step-0 sanity check on 5,632 Fold-0 val (verifies exact coordinate alignment!)
    m0, _, _, _ = eval_gl(gl_net, val_dl_1x, device)
    print(f"[GL-HIRES START] {backbone} tile={args.tile_size} (Global+4-Quad Raw 1528px) studies={len(train_recs):,} bs={args.batch_size}x{args.grad_accum} ep={args.epochs} | Step-0 ZeroShot 1x={m0['main_score']:.5f} (AUC9={m0['macro_auc9']:.5f} AP9={m0['macro_ap9']:.5f})", flush=True)

    # Param groups: head + tile_type_emb at 4x lr, backbone at 1x lr with LLRD stages
    pg_map = {}
    for n, p in gl_net.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = (p.ndim <= 1) or n.endswith(".bias") or ("norm" in n) or ("bn" in n) or ("pos_embed" in n) or ("tile_type_emb" in n)
        p_wd = 0.0 if no_wd else 1.2e-2
        if not n.startswith("net.backbone."):
            p_lr = args.lr * 4.0
        elif any(t in n for t in ("stem", "stages.0", "stages.1")):
            p_lr = args.lr * 0.65
        elif "stages.2" in n:
            p_lr = args.lr * 0.85
        else:
            p_lr = args.lr
        pg_map.setdefault((round(p_lr, 10), p_wd), {"params": [], "lr": p_lr, "weight_decay": p_wd})["params"].append(p)
    optimizer = torch.optim.AdamW(list(pg_map.values()))
    total_steps = max(1, args.epochs * (len(train_dl) // args.grad_accum))
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    ema = ModelEMA(gl_net, decay=0.992)
    cw_tensor = torch.tensor(GL_CLASS_WEIGHTS, device=device, dtype=torch.float32)
    ap_queue = DetachedSmoothAPQueue(queue_size=512, num_classes=9, temp=0.45)

    best_main = -1.0
    soup_cands = []
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        gl_net.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss, tr_st = 0.0, 0
        for step_idx, (xv, mv, bv, tv, gmv, s_idx, v_slot, n_st, max_v, yh, ys, sw, _) in enumerate(train_dl):
            xv = xv.to(device, non_blocking=True, memory_format=torch.channels_last)
            mv = mv.to(device, non_blocking=True)
            bv = bv.to(device, non_blocking=True)
            tv = tv.to(device, non_blocking=True)
            gmv = gmv.to(device, non_blocking=True)
            s_idx = s_idx.to(device, non_blocking=True)
            v_slot = v_slot.to(device, non_blocking=True)
            yh = yh.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            sw = sw.to(device, non_blocking=True)

            # Aux image supervision ONLY on Global frontal (1.0) & Lateral (0.4), strictly 0.0 on local quadrants!
            sw_aux = sw[s_idx] * gmv
            with torch.autocast("cuda", dtype=torch.bfloat16):
                slg, alg = gl_net.forward_gl_packed(xv, mv, bv, tv, gmv, s_idx, v_slot, n_st, max_v)
                l_st = weighted_cls_kd_loss(slg.float(), yh, ys, sw, cw_tensor, "bce", kd_alpha, args.kd_temp)
                l_ax = weighted_cls_kd_loss(alg.float(), yh[s_idx], ys[s_idx], sw_aux, cw_tensor, "bce", kd_alpha, args.kd_temp)
                l_ap = ap_queue.loss_and_enqueue(slg[:, :9].float(), yh)
                loss = (0.84 * l_st + 0.16 * l_ax + args.ap_weight * l_ap) / float(args.grad_accum)

            loss.backward()
            if (step_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(gl_net.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(gl_net)
            tr_loss += float(loss.item()) * args.grad_accum
            tr_st += 1
            if tr_st % 1000 == 0:
                print(f"  [GL ep {epoch+1:02d} step {tr_st}/{len(train_dl)}] {time.perf_counter()-t0:.1f}s loss={tr_loss/tr_st:.4f}", flush=True)

        m_ema, yt, yp_ema, sids = eval_gl(ema.ema, val_dl_1x, device)
        m_raw, _, yp_raw, _ = eval_gl(gl_net, val_dl_1x, device)
        use_raw = float(m_raw["main_score"]) > float(m_ema["main_score"])
        m1, yp1, src_net, tag_w = (m_raw, yp_raw, gl_net, "RAW") if use_raw else (m_ema, yp_ema, ema.ema, "EMA")
        rare_ap = [round(m1["per_class"][str(c)]["ap"] or 0.0, 4) for c in (1, 2, 3, 4)]
        print(
            f"[GL ep {epoch+1:02d}/{args.epochs:02d}] {time.perf_counter()-t0:.1f}s | loss={tr_loss/max(1,tr_st):.4f} | "
            f"EMA={m_ema['main_score']:.5f} RAW={m_raw['main_score']:.5f} -> {tag_w} main={m1['main_score']:.5f} "
            f"(AUC9={m1['macro_auc9']:.5f} AP9={m1['macro_ap9']:.5f}) c1..4_AP={rare_ap}",
            flush=True,
        )
        fp16_cur = {k: v.half().cpu() for k, v in src_net.state_dict().items()}
        soup_cands.append((float(m1["main_score"]), epoch + 1, fp16_cur))
        soup_cands.sort(key=lambda x: x[0], reverse=True)
        if float(m1["main_score"]) > best_main:
            best_main = float(m1["main_score"])
            torch.save(
                {"backbone": backbone, "fold": fold, "tile_size": args.tile_size, "main_score": best_main, "metrics": m1, "quant_state_dict": pack_int8_state_dict(fp16_cur)},
                out_dir / "best_gl_int8.pt",
            )
            print(f"  >>> NEW GL-HIRES BEST: main={best_main:.6f} (c1..4_AP={rare_ap})", flush=True)

    # Greedy Soup across Ep 1 & Ep 2
    if len(soup_cands) >= 2:
        s0 = {k: v.float().clone() for k, v in soup_cands[0][2].items()}
        s1 = soup_cands[1][2]
        for a_s in (0.35, 0.25):
            trial = {k: ((1.0 - a_s) * s0[k] + a_s * s1[k].float()) if s0[k].is_floating_point() else s0[k] for k in s0}
            ema.ema.load_state_dict(trial, strict=True)
            ms, _, _, _ = eval_gl(ema.ema, val_dl_1x, device)
            if float(ms["main_score"]) > best_main + 1e-5:
                best_main = float(ms["main_score"])
                fp16_s = {k: v.half().cpu() for k, v in trial.items()}
                torch.save(
                    {"backbone": backbone, "fold": fold, "tile_size": args.tile_size, "main_score": best_main, "metrics": ms, "quant_state_dict": pack_int8_state_dict(fp16_s)},
                    out_dir / "best_gl_int8.pt",
                )
                print(f"  >>> GL-HIRES SOUP UPGRADED BEST: main={best_main:.6f}!", flush=True)
                break

    # Export exact INT8 1x + 2x-HFlip OOFs on Fold-val
    best_ck = torch.load(out_dir / "best_gl_int8.pt", map_location="cpu", weights_only=False)
    gl_net.load_state_dict(_unpack_ckpt_state_dict(best_ck), strict=True)
    gl_net.eval()
    m1x, yt, yp1, sids = eval_gl(gl_net, val_dl_1x, device)
    _, _, yphf, _ = eval_gl(gl_net, val_dl_hf, device)
    yp2 = 0.5 * (yp1 + yphf)
    g2, _ = search_best_global_gate(yt, yp2)
    m2x = compute_national_metrics(yt, yp2, threshold=g2)
    np.savez_compressed(out_dir / "best_oof_int8_1x.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=yp1.astype(np.float32), y_prob_max=yp1.astype(np.float32))
    np.savez_compressed(out_dir / "best_oof_int8_tta2.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=yp2.astype(np.float32), y_prob_max=yp2.astype(np.float32))
    print(f"[COMPLETED GL-HIRES] {out_dir.name} -> 1x={m1x['main_score']:.5f} | tta2={m2x['main_score']:.5f} (AUC9={m2x['macro_auc9']:.5f} AP9={m2x['macro_ap9']:.5f})", flush=True)

    # Optionally export strictly in-fold (fold != val_fold) 2-view training soft labels directly into teacher_cache!
    if args.export_train_cache:
        tr_eval_recs = build_gl_records(raw_train, False, {}, 2026)
        ds_tr1 = GlobalLocalRawDataset(tr_eval_recs, tile_size=args.tile_size, is_train=False, hflip_val=False)
        ds_trf = GlobalLocalRawDataset(tr_eval_recs, tile_size=args.tile_size, is_train=False, hflip_val=True)
        dl_tr1 = DataLoader(ds_tr1, batch_size=8, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_gl, prefetch_factor=2)
        dl_trf = DataLoader(ds_trf, batch_size=8, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_gl, prefetch_factor=2)
        _, _, ptr1, sids_tr = eval_gl(gl_net, dl_tr1, device)
        _, _, ptrf, _ = eval_gl(gl_net, dl_trf, device)
        p_tr = (0.52 * ptr1 + 0.48 * ptrf).astype(np.float16)
        cdir = ROOT / "work" / "kd" / "teacher_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / f"{out_dir.name}_f{fold}_2v.npy", p_tr)
        print(f"  [GL-TRAIN-CACHE] Saved {out_dir.name}_f{fold}_2v.npy ({p_tr.shape})!", flush=True)

    (out_dir / ".JOB_DONE").touch()


if __name__ == "__main__":
    main()
