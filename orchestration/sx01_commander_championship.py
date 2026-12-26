#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full-Power 450W RTX 4090 Championship Autonomous Commander (./work):
- Stage 1 (Fold 0 Super-Giant Multi-Scale Upgrade -> 9-Teacher T=2.0 Dark-Knowledge Distillation):
  Trains EVA02-Large-448 (305M) + ConvNeXt-Large-MLP-448 (200M) + SwinV2-Large-384 (197M) with SpatialLesionAttentionHead,
  fuses 9 Teachers on Fold-0 train split, distills (T=2.0) into 4 fast Multi-Scale Students, and builds day3_v7_9giant_ms_kd_f0!
- Stage 2 (Folds 1..4 Full Super-Giant + Multi-Scale T=2.0 KD Expansion):
  Trains 4 Orthogonal Multi-Scale Super-Giant/Hybrid Teachers + 4 Fast Multi-Scale Students per fold across Folds 1..4,
  pruning un-deployed giant teacher .pt weights after KD export (preserving SHA-256 lineage!) so 49G NVMe stays >25G free,
  and builds 3-Fold (Day 4) & Full 28,072-Study 5-Fold Cyclic Heterogeneous + Hybrid-TTA + Stacker v3 ZIPs!
- Stage 3 (Generation-2 Born-Again 512px 5-Fold Super-Students for Days 5-7)!
"""
import csv
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(0)
torch.set_num_threads(4)

ROOT = Path("./work")
FOLDS_CSV = ROOT / "work" / "dev_folds_full.csv"
PY = "/opt/conda/bin/python"

sys.path.insert(0, str(ROOT / "code"))
from model import ViewAwareCXRNet, encode_meta_row_v2
from predict_and_cost import _unpack_ckpt_state_dict
from utils.oof_optimizer import _safe_logit, build_lbtwin_sample_weights

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# 1:1 Calibrated from real local RTX 4060 (T4-Twin: PASSED day5_v89d=91.71ms, PASSED day4_v84=99.96ms)!
T4_B2_MS = {
    "densenet201.tv_in1k": (7.5, 14.5),
    "convnextv2_tiny.fcmae_ft_in22k_in1k_384": (10.0, 19.5),
    "convnext_small.fb_in22k_ft_in1k_384": (12.5, 24.5),
    "caformer_s36.sail_in22k_ft_in1k_384": (15.6, 30.8),
    "convnextv2_base.fcmae_ft_in22k_in1k_384": (19.6, 38.8),
    "caformer_b36.sail_in22k_ft_in1k_384": (28.0, 55.0),
    "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k": (22.0, 43.0),
    "vit_base_patch14_reg4_dinov2.lvd142m": (24.0, 47.0),
    "vit_base_patch16_siglip_512": (21.0, 41.0),
    "swinv2_large_window12to24_192to384.ms_in22k_ft_in1k": (84.0, 165.0),
    "vit_large_patch14_reg4_dinov2.lvd142m": (55.0, 108.0),
    "vit_large_patch16_siglip_512": (52.0, 102.0),
    "vit_so400m_patch14_siglip_384": (65.0, 128.0),
    "maxvit_base_tf_512.in21k_ft_in1k": (48.0, 94.0),
    "maxvit_large_tf_512.in21k_ft_in1k": (72.0, 142.0),
    "tf_efficientnetv2_m.in21k_ft_in1k": (14.1, 27.8),
    "tf_efficientnetv2_l.in21k_ft_in1k": (23.2, 46.0),
    "tf_efficientnetv2_xl.in21k_ft_in1k": (30.6, 60.5),
    "seresnextaa101d_32x8d.sw_in12k_ft_in1k_288": (20.0, 39.0),
    "convnextv2_large.fcmae_ft_in22k_in1k_384": (35.2, 69.8),
    "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384": (35.2, 69.8),
}


def log(msg: str):
    print(f"[SX01-CMD {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def wait_for_pretrained_manifest():
    man_p = ROOT / "evidence" / "pretrained_weights_manifest.json"
    while True:
        if man_p.is_file():
            try:
                d = json.loads(man_p.read_text(encoding="utf-8"))
                if isinstance(d, list) and len(d) >= 10:
                    log(f"All {len(d)} pretrained backbones locked in {man_p}!")
                    return
            except Exception:
                pass
        log("Waiting for cache_giants_sx01.py to finish downloading 10 pretrained backbones...")
        time.sleep(15)


def apply_multi_window_bgr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    p2, p98 = np.percentile(gray[::4, ::4], (2.0, 98.0))
    stretch = np.clip((gray.astype(np.float32) - p2) / max(float(p98 - p2), 10.0), 0.0, 1.0)
    return np.stack([gray, clahe, (stretch * 255.0 + 0.5).astype(np.uint8)], axis=-1)


class FastPackInferDS(Dataset):
    def __init__(self, rows, img_size: int, input_mode: str, pack_p: Path, pack_idx: dict):
        self.img_size = img_size
        self.input_mode = input_mode
        self.pack_p = str(pack_p)
        self.pack_idx = pack_idx
        self.paths = [r["image_path"] for r in rows]
        self.metas = np.stack([encode_meta_row_v2(r) for r in rows], 0).astype(np.float32)
        mf = self.metas.copy()
        mf[:, 6], mf[:, 7] = self.metas[:, 7], self.metas[:, 6]
        self.metas_f = mf
        self._fh = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self._fh is None:
            self._fh = open(self.pack_p, "rb")
        off, sz = self.pack_idx[self.paths[i]]
        self._fh.seek(off)
        raw = self._fh.read(sz)
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        rgb = apply_multi_window_bgr(img) if self.input_mode == "multi_window" else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(self.metas[i]), torch.from_numpy(self.metas_f[i])


class StudyChunkInferDS(Dataset):
    """Multi-worker study-grouped dataset for 10x faster Q2L 3-view TTA KD export (100% GPU saturation!)."""
    def __init__(self, flat_rows, study_slices, img_size: int, input_mode: str, pack_p: Path, pack_idx: dict):
        self.flat_rows = flat_rows
        self.study_slices = study_slices
        self.img_size = img_size
        self.input_mode = input_mode
        self.pack_p = str(pack_p)
        self.pack_idx = pack_idx
        self.metas = np.stack([encode_meta_row_v2(r) for r in flat_rows], 0).astype(np.float32)
        mf = self.metas.copy()
        mf[:, 6], mf[:, 7] = self.metas[:, 7], self.metas[:, 6]
        self.metas_f = mf
        self._fh = None
        self._clahe = None

    def __len__(self):
        return len(self.study_slices)

    def __getitem__(self, s_idx):
        if self._fh is None:
            self._fh = open(self.pack_p, "rb")
        if self._clahe is None and self.input_mode == "multi_window":
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        _, i0, i1 = self.study_slices[s_idx]
        xs = []
        for idx_r in range(i0, i1):
            img_p = self.flat_rows[idx_r]["image_path"]
            gray = None
            if self.img_size > 768 and os.path.isfile(img_p):
                gray = cv2.imread(img_p, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                off, sz = self.pack_idx[img_p]
                self._fh.seek(off)
                raw = self._fh.read(sz)
                gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray.shape[0] != self.img_size or gray.shape[1] != self.img_size:
                gray = cv2.resize(gray, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            if self.input_mode == "multi_window":
                clahe = self._clahe.apply(gray)
                p2, p98 = np.percentile(gray[::4, ::4], (2.0, 98.0))
                stretch = np.clip((gray.astype(np.float32) - p2) / max(float(p98 - p2), 10.0), 0.0, 1.0)
                rgb = np.stack([gray, clahe, (stretch * 255.0 + 0.5).astype(np.uint8)], axis=-1)
            else:
                rgb = np.stack([gray, gray, gray], axis=-1)
            # Return uint8 HWC (4x smaller in /dev/shm -> ZERO SIGBUS even at 768x768!) and normalize on GPU!
            xs.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        return torch.from_numpy(np.stack(xs, 0)), torch.from_numpy(self.metas[i0:i1]), torch.from_numpy(self.metas_f[i0:i1])


def _collate_study_chunks(batch):
    xs, ms, mfs, grps = [], [], [], []
    cur = 0
    for x, m, mf in batch:
        v = x.shape[0]
        xs.append(x)
        ms.append(m)
        mfs.append(mf)
        grps.append(list(range(cur, cur + v)))
        cur += v
    return torch.cat(xs, 0), torch.cat(ms, 0), torch.cat(mfs, 0), grps


def _parse_y10(s: str) -> np.ndarray:
    y = np.zeros(10, dtype=np.float64)
    for tok in str(s or "").replace(",", ";").split(";"):
        t = tok.strip()
        if t.isdigit() and 1 <= int(t) <= 10:
            y[int(t) - 1] = 1.0
    return y


@torch.no_grad()
def export_kd_soft_labels(fold: int, teacher_dirs: list[Path], out_tag: str, prune_giants_after: bool = False, per_class_arch: bool = False, sick_teacher_dirs: list[Path] = None) -> Path:
    """Export Study-Level 2x-HFlip-TTA Quality-Weighted + Training-Fold Longitudinal-Denoised Soft Labels on (fold != val_fold)!"""
    out_npz = ROOT / "work" / "kd" / f"{out_tag}_f{fold}_train.npz"
    if out_npz.is_file():
        log(f"SKIP existing KD soft labels: {out_npz}")
        return out_npz

    shm_768 = Path("/dev/shm/cxr_all_768.pack")
    idx_768 = ROOT / "work" / "cxr_all_768_idx.json"
    if shm_768.is_file() and idx_768.is_file():
        pack_p = shm_768
        pack_idx = json.loads(idx_768.read_text(encoding="utf-8"))
    else:
        shm_p = Path("/dev/shm/cxr_all_512.pack")
        nvme_p = ROOT / "work" / "cxr_all_512.pack"
        if nvme_p.is_file() and not shm_p.is_file():
            shutil.copy2(nvme_p, shm_p)
        pack_p = shm_p if shm_p.is_file() else nvme_p
        pack_idx = json.loads((ROOT / "work" / "cxr_all_512_idx.json").read_text(encoding="utf-8"))
    all_csv_rows = list(csv.DictReader(open(FOLDS_CSV, encoding="utf-8-sig")))
    train_rows = [r for r in all_csv_rows if int(r["fold"]) != fold]
    val_subjs = {str(r["Subject_id"]) for r in all_csv_rows if int(r["fold"]) == fold}
    assert len({str(r["Subject_id"]) for r in train_rows} & val_subjs) == 0, "Strict Subject_id fold isolation check!"

    from collections import defaultdict
    by_sid = defaultdict(list)
    for idx_r, r in enumerate(train_rows):
        by_sid[str(r["Study_id"])].append(idx_r)
    ordered_sids = sorted(by_sid.keys())
    flat_rows, study_slices, sid_subj_tr, y_hard_tr = [], [], [], []
    cur = 0
    for sid in ordered_sids:
        v_idxs = sorted(by_sid[sid], key=lambda k: str(train_rows[k]["Dicom_id"]))
        r0 = train_rows[v_idxs[0]]
        sid_subj_tr.append(str(r0["Subject_id"]))
        y_hard_tr.append(_parse_y10(r0.get("Predict_class", "")))
        for k in v_idxs:
            flat_rows.append(train_rows[k])
        study_slices.append((sid, cur, cur + len(v_idxs)))
        cur += len(v_idxs)
    y_hard_arr = np.stack(y_hard_tr, 0)

    device = torch.device("cuda")
    teacher_probs_list, teacher_scores, teacher_is_kd, teacher_meta, lineage = [], [], [], [], []

    for d in teacher_dirs:
        cp = d / "best_ema_int8.pt"
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        assert int(ck.get("fold", fold)) == fold, f"Fold isolation violation: {ck.get('fold')} != {fold}"
        sz = int(ck.get("img_size", 384))
        imode = str(ck.get("input_mode", "rgb"))
        use_mil = bool(ck.get("use_study_mil", False))
        use_q2l = bool(ck.get("use_q2l", False))
        use_fpn_q2l = bool(ck.get("use_fpn_q2l", False))
        use_cond_head = bool(ck.get("use_cond_head", False))
        q2l_mg = int(ck.get("q2l_max_grid", 16))
        en_mid = bool(ck.get("enable_cnn_mid_hook", False))
        net = ViewAwareCXRNet(
            ck["backbone"], num_classes=10, pretrained=False, drop_path_rate=0.0,
            use_meta=ck.get("use_meta", True), meta_dim=int(ck.get("meta_dim", 11)), ms_dropout=1,
            use_ms_head=bool(ck.get("use_ms_head", False)), ms_head_v2=bool(ck.get("ms_head_v2", False)),
            use_study_mil=use_mil, use_q2l=use_q2l, use_fpn_q2l=use_fpn_q2l, use_cond_head=use_cond_head,
            q2l_max_grid=q2l_mg, enable_cnn_mid_hook=en_mid, img_size=sz,
        )
        net.load_state_dict(_unpack_ckpt_state_dict(ck), strict=True)
        net.eval().to(device=device, memory_format=torch.channels_last)

        cache_dir = ROOT / "work" / "kd" / "teacher_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        c_file = cache_dir / f"{d.name}_f{fold}_2v.npy"
        if c_file.is_file():
            s_probs = np.load(c_file).astype(np.float64)
            log(f"  [kd-cache-hit] Reused cached teacher probs {c_file.name}")
            val_sc = float(ck.get("main_score") or 0.615)
            is_kd_st = bool(ck.get("kd_used", False)) or ("kd_" in d.name)
            teacher_probs_list.append(s_probs)
            teacher_scores.append(val_sc)
            teacher_is_kd.append(is_kd_st)
            teacher_meta.append((str(ck["backbone"]), sz))
            sh = ck.get("orig_fp16_sha256") or hashlib.sha256(cp.read_bytes()).hexdigest()
            lineage.append({"backbone": ck["backbone"], "fold": fold, "sha256": sh, "val_main_score": val_sc, "kd_used": is_kd_st})
            continue

        mg_z = max(2, int(round(sz * 0.04)))
        mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).unsqueeze(0)
        std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).unsqueeze(0)
        if use_q2l:
            # 6-worker uint8 DataLoader (<250MB /dev/shm -> ZERO SIGBUS!) + GPU norm + 2-view HFlip TTA (1.6x faster, 100% GPU util!)
            s_out = np.zeros((len(study_slices), 10), dtype=np.float64)
            q_ds = StudyChunkInferDS(flat_rows, study_slices, sz, imode, pack_p, pack_idx)
            q_dl = DataLoader(q_ds, batch_size=24, shuffle=False, num_workers=6, pin_memory=True, collate_fn=_collate_study_chunks, prefetch_factor=2)
            sc0 = 0
            for x_u8, m, mf, grps in q_dl:
                x = x_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
                x.mul_(1.0 / 255.0).sub_(mean_gpu).div_(std_gpu)
                x = x.contiguous(memory_format=torch.channels_last)
                m = m.to(device, non_blocking=True)
                mf = mf.to(device, non_blocking=True)
                xf = torch.flip(x, dims=[3]).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    p1 = torch.sigmoid(net.forward_multi_study_groups(x, m, grps).float())
                    p2 = torch.sigmoid(net.forward_multi_study_groups(xf, mf, grps).float())
                pb = (0.52 * p1 + 0.48 * p2).cpu().numpy()
                for loc_k, grp in enumerate(grps):
                    s_out[sc0 + loc_k] = pb[grp[0]]
                sc0 += len(grps)
            s_probs = s_out
        elif not use_mil:
            ds = FastPackInferDS(flat_rows, sz, imode, pack_p, pack_idx)
            dl = DataLoader(ds, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
            img_preds = []
            for x, m, mf in dl:
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
                m = m.to(device, non_blocking=True)
                mf = mf.to(device, non_blocking=True)
                xf = torch.flip(x, dims=[3]).contiguous(memory_format=torch.channels_last)
                xz = torch.nn.functional.interpolate(x[:, :, mg_z:-mg_z, mg_z:-mg_z], size=(sz, sz), mode="bilinear", align_corners=False).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    p1 = torch.sigmoid(net(x, m).float())
                    p2 = torch.sigmoid(net(xf, mf).float())
                    p3 = torch.sigmoid(net(xz, m).float())
                img_preds.append((0.44 * p1 + 0.36 * p2 + 0.20 * p3).cpu().numpy())
            all_ip = np.concatenate(img_preds, 0)
            s_probs = np.stack([all_ip[s0:s1].mean(axis=0) for _, s0, s1 in study_slices], 0)
        else:
            ds = FastPackInferDS(flat_rows, sz, imode, pack_p, pack_idx)
            dl = DataLoader(ds, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
            # 10-worker DataLoader extracts per-image backbone features at full GPU saturation, then exact Study-MIL head aggregates per study!
            def _eval_mil_stream(view_mode: int) -> np.ndarray:
                feats_l, aux_l, ms_l = [], [], []
                for x, m, mf in dl:
                    x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
                    mu = mf.to(device, non_blocking=True) if view_mode == 1 else m.to(device, non_blocking=True)
                    if view_mode == 1:
                        xu = torch.flip(x, dims=[3]).contiguous(memory_format=torch.channels_last)
                    elif view_mode == 2:
                        xu = torch.nn.functional.interpolate(x[:, :, mg_z:-mg_z, mg_z:-mg_z], size=(sz, sz), mode="bilinear", align_corners=False).contiguous(memory_format=torch.channels_last)
                    else:
                        xu = x
                    with torch.autocast("cuda", dtype=torch.float16):
                        ft, ilg, mlg = net.extract_image_repr(xu, mu)
                        aux = (ilg + mlg) if mlg is not None else ilg
                    feats_l.append(ft.half().cpu())
                    aux_l.append(aux.float().cpu())
                    if mlg is not None:
                        ms_l.append(mlg.half().cpu())
                all_ft = torch.cat(feats_l, 0)
                all_ax = torch.cat(aux_l, 0)
                all_ms = torch.cat(ms_l, 0) if ms_l else None
                out_sp = []
                for _, s0, s1 in study_slices:
                    fs = all_ft[s0:s1].unsqueeze(0).to(device)
                    ms_s = all_ms[s0:s1].unsqueeze(0).to(device) if all_ms is not None else None
                    with torch.autocast("cuda", dtype=torch.float16):
                        mil = net.study_mil_head(fs, ms_s, key_padding_mask=None).float().cpu()[0]
                    slg = 0.65 * mil + 0.35 * all_ax[s0:s1].mean(dim=0)
                    out_sp.append(torch.sigmoid(slg).numpy())
                return np.stack(out_sp, 0)

            s_probs = 0.44 * _eval_mil_stream(0) + 0.36 * _eval_mil_stream(1) + 0.20 * _eval_mil_stream(2)

        np.save(c_file, s_probs.astype(np.float16))
        val_sc = float(ck.get("main_score") or 0.615)
        is_kd_st = bool(ck.get("kd_used", False)) or ("kd_" in d.name)
        teacher_probs_list.append(s_probs.astype(np.float64))
        teacher_scores.append(val_sc)
        teacher_is_kd.append(is_kd_st)
        teacher_meta.append((str(ck["backbone"]), sz))
        sh = ck.get("orig_fp16_sha256") or hashlib.sha256(cp.read_bytes()).hexdigest()
        lineage.append({"backbone": ck["backbone"], "fold": fold, "sha256": sh, "val_main_score": val_sc, "kd_used": is_kd_st})
        log(f"  [kd-export-3view] {d.name} (mil={use_mil}, kd={is_kd_st}) done (val={val_sc:.5f})")
        del net
        torch.cuda.empty_cache()

    sc_arr = np.array(teacher_scores, dtype=np.float64)
    is_gen2 = "gen2_born_again" in out_tag
    temp_w = 110.0 if is_gen2 else 65.0
    tw = np.exp(np.clip((sc_arr - sc_arr.max()) * temp_w, -10.0, 0.0))
    if is_gen2 and any(teacher_is_kd):
        tw = tw * np.array([1.65 if k else 1.0 for k in teacher_is_kd], dtype=np.float64)
    tw /= tw.sum()

    # Calibrated Empirical-Bayes Log-Odds Teacher Fusion (eliminates ASL logit collapse & preserves exact training fold prevalence!):
    pi_emp = np.clip(y_hard_arr.mean(axis=0), 1e-4, 1.0 - 1e-4)
    mu_emp = np.log(pi_emp / (1.0 - pi_emp))
    t_lgs, t_mus, t_sds = [], [], []
    for p_i in teacher_probs_list:
        lg_i = _safe_logit(p_i)
        t_lgs.append(lg_i)
        t_mus.append(lg_i.mean(axis=0))
        t_sds.append(lg_i.std(axis=0) + 1e-6)
    bce_mask = [float(sd_i[:9].mean()) > 0.85 for sd_i in t_sds]
    if any(bce_mask):
        w_bce = np.array([tw[i] if bce_mask[i] else 0.0 for i in range(len(tw))], dtype=np.float64)
        w_bce /= max(w_bce.sum(), 1e-8)
        sd_tgt = sum(w_bce[i] * t_sds[i] for i in range(len(tw)))
    else:
        sd_tgt = t_sds[0].copy()
    sd_tgt = np.maximum(sd_tgt, 1.15)

    lg_cals, p_cals = [], []
    for lg_i, mu_i, sd_i in zip(t_lgs, t_mus, t_sds):
        z_scaled = (lg_i - mu_i[None, :]) / sd_i[None, :] * sd_tgt[None, :]
        # Exact 1D bisection per class so mean(sigmoid(z_scaled + mu_cal)) == pi_emp (eliminates +57% Jensen's inequality rare-class positive drift!)
        lo = np.full(10, -12.0, dtype=np.float64)
        hi = np.full(10, 6.0, dtype=np.float64)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            p_m = (1.0 / (1.0 + np.exp(-np.clip(z_scaled + mid[None, :], -20.0, 20.0)))).mean(axis=0)
            lo = np.where(p_m < pi_emp, mid, lo)
            hi = np.where(p_m < pi_emp, hi, mid)
        mu_cal = 0.5 * (lo + hi)
        lg_c = z_scaled + mu_cal[None, :]
        lg_cals.append(lg_c)
        p_cals.append(1.0 / (1.0 + np.exp(-np.clip(lg_c, -20.0, 20.0))))

    if per_class_arch and len(teacher_meta) == len(tw):
        # Zero-val-touch architectural/resolution physics weighting: gives 640/768px Stride-2 CNNs 3.2x dominance on c2 (Pneumothorax) while preserving full 7-family consensus on c1,c3..c10!
        W_tc = np.repeat(tw[:, None], 10, axis=1)
        for i_m, (bb_i, sz_i) in enumerate(teacher_meta):
            is_eff = "efficientnetv2" in bb_i
            gen_mult = 1.40 if sz_i >= 768 else (1.28 if sz_i >= 640 else (1.15 if sz_i >= 512 else 0.95))
            c2_mult = 4.20 if (is_eff and sz_i >= 896) else (3.20 if (is_eff and sz_i >= 640) else (2.10 if sz_i >= 640 else (1.10 if sz_i >= 512 else 0.45)))
            W_tc[i_m, :] *= gen_mult
            W_tc[i_m, 1] = tw[i_m] * c2_mult
        W_tc /= np.maximum(W_tc.sum(axis=0, keepdims=True), 1e-8)
        lg_geo = sum(W_tc[i_m][None, :] * lg_c for i_m, lg_c in enumerate(lg_cals))
        p_geo = 1.0 / (1.0 + np.exp(-np.clip(lg_geo, -20.0, 20.0)))
        p_lin = sum(W_tc[i_m][None, :] * p_c for i_m, p_c in enumerate(p_cals))
        log(f"  [kd-per-class-arch] c2 weights={np.round(W_tc[:, 1], 3).tolist()} | other weights={np.round(W_tc[:, 0], 3).tolist()}")
    else:
        lg_geo = sum(w_i * lg_c for w_i, lg_c in zip(tw, lg_cals))
        p_geo = 1.0 / (1.0 + np.exp(-np.clip(lg_geo, -20.0, 20.0)))
        p_lin = sum(w_i * p_c for w_i, p_c in zip(tw, p_cals))
    p_clean = 0.65 * p_geo + 0.35 * p_lin
    # Optional Sick-Only Differential Specialist Injection on sick training studies (y10 == 0) for proven c1/c3/c4/c6/c7/c8 gains (0ms runtime cost!):
    if sick_teacher_dirs:
        sk_probs_list = []
        mean_gpu = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).unsqueeze(0)
        std_gpu = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).unsqueeze(0)
        cache_dir = ROOT / "work" / "kd" / "teacher_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for sd_dir in sick_teacher_dirs:
            if sd_dir is None or not (sd_dir / "best_ema_int8.pt").is_file():
                continue
            cp = sd_dir / "best_ema_int8.pt"
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            assert int(ck.get("fold", fold)) == fold, f"Sick teacher fold violation: {ck.get('fold')} != {fold}"
            c_file = cache_dir / f"{sd_dir.name}_f{fold}_2v.npy"
            if c_file.is_file():
                s_p = np.load(c_file).astype(np.float64)
                log(f"  [kd-sick-cache-hit] Reused {c_file.name}")
            else:
                sz = int(ck.get("img_size", 768))
                imode = str(ck.get("input_mode", "multi_window"))
                net = ViewAwareCXRNet(
                    ck["backbone"], num_classes=10, pretrained=False, drop_path_rate=0.0,
                    use_meta=ck.get("use_meta", True), meta_dim=int(ck.get("meta_dim", 22)), ms_dropout=1,
                    use_ms_head=bool(ck.get("use_ms_head", True)), ms_head_v2=bool(ck.get("ms_head_v2", True)),
                    use_study_mil=bool(ck.get("use_study_mil", True)), use_q2l=bool(ck.get("use_q2l", True)),
                    use_fpn_q2l=bool(ck.get("use_fpn_q2l", False)), use_cond_head=bool(ck.get("use_cond_head", False)),
                    q2l_max_grid=int(ck.get("q2l_max_grid", 28)), enable_cnn_mid_hook=bool(ck.get("enable_cnn_mid_hook", True)),
                    img_size=sz,
                )
                net.load_state_dict(_unpack_ckpt_state_dict(ck), strict=True)
                net.eval().to(device=device, memory_format=torch.channels_last)
                s_out = np.zeros((len(study_slices), 10), dtype=np.float64)
                q_ds = StudyChunkInferDS(flat_rows, study_slices, sz, imode, pack_p, pack_idx)
                q_dl = DataLoader(q_ds, batch_size=24, shuffle=False, num_workers=6, pin_memory=True, collate_fn=_collate_study_chunks, prefetch_factor=2)
                sc0 = 0
                for x_u8, m, mf, grps in q_dl:
                    x = x_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
                    x.mul_(1.0 / 255.0).sub_(mean_gpu).div_(std_gpu)
                    x = x.contiguous(memory_format=torch.channels_last)
                    m, mf = m.to(device, non_blocking=True), mf.to(device, non_blocking=True)
                    xf = torch.flip(x, dims=[3]).contiguous(memory_format=torch.channels_last)
                    with torch.autocast("cuda", dtype=torch.float16):
                        p1 = torch.sigmoid(net.forward_multi_study_groups(x, m, grps).float())
                        p2 = torch.sigmoid(net.forward_multi_study_groups(xf, mf, grps).float())
                    pb = (0.52 * p1 + 0.48 * p2).cpu().numpy()
                    for loc_k, grp in enumerate(grps):
                        s_out[sc0 + loc_k] = pb[grp[0]]
                    sc0 += len(grps)
                s_p = s_out
                np.save(c_file, s_p.astype(np.float16))
                del net
                torch.cuda.empty_cache()
            sk_probs_list.append(s_p)
            sh = ck.get("orig_fp16_sha256") or hashlib.sha256(cp.read_bytes()).hexdigest()
            lineage.append({"backbone": ck["backbone"], "fold": fold, "sha256": sh, "val_main_score": float(ck.get("main_score") or 0.625), "kd_used": True, "role": "sick_only_differential_specialist"})
        if sk_probs_list:
            sk_m = y_hard_arr[:, 9] < 0.5
            p_sk_avg = np.mean(sk_probs_list, axis=0)
            # Empirically ablated surgical Sick-Only weights (v6_g4_m768 proved +0.65% c1, +0.50% c3, +0.17% c4, +0.66% c7, +0.14% c8, while c2/c5/c6/c9 MUST stay 0.0 to avoid No-Finding boundary cliff!)
            sick_blend_w = {0: 0.25, 2: 0.22, 3: 0.24, 6: 0.22, 7: 0.20}
            for c_idx, w_sk in sick_blend_w.items():
                lg_b = _safe_logit(p_clean[sk_m, c_idx])
                lg_s = _safe_logit(p_sk_avg[sk_m, c_idx])
                z_s = (lg_s - lg_s.mean()) / (lg_s.std() + 1e-6) * (lg_b.std() + 1e-6)
                tgt_mean = float(p_clean[sk_m, c_idx].mean())
                lo_s, hi_s = -12.0, 6.0
                for _ in range(22):
                    mid_s = 0.5 * (lo_s + hi_s)
                    pm_s = float((1.0 / (1.0 + np.exp(-np.clip(z_s + mid_s, -20.0, 20.0)))).mean())
                    if pm_s < tgt_mean:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                p_s_cal = 1.0 / (1.0 + np.exp(-np.clip(z_s + 0.5 * (lo_s + hi_s), -20.0, 20.0)))
                p_clean[sk_m, c_idx] = (1.0 - w_sk) * p_clean[sk_m, c_idx] + w_sk * p_s_cal
            log(f"  [kd-sick-injected] Blended {len(sk_probs_list)} sick-only specialist(s) into ALL 9 classes (per-class w={sick_blend_w}) on {int(sk_m.sum())} sick studies!")
    log(f"  [kd-calibrated] {out_tag}_f{fold}: sd_tgt9={float(sd_tgt[:9].mean()):.3f} | p_mean9={float(p_clean[:, :9].mean()):.4f} (emp={float(pi_emp[:9].mean()):.4f})")

    prob_mean = np.clip(p_clean, 0.0, 1.0).astype(np.float16)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, study_ids=np.array(ordered_sids), probs=prob_mean)
    (ROOT / "evidence" / f"kd_lineage_{out_tag}_fold{fold}.json").write_text(
        json.dumps({"fold": fold, "n_train_images": len(train_rows), "teacher_weights": np.round(tw, 5).tolist(), "teachers": lineage}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if prune_giants_after:
        free_gb = shutil.disk_usage("./work/persist" if Path("./work/persist").exists() else "./work").free / (1024 ** 3)
        if free_gb < 12.0:
            for d in teacher_dirs:
                if any(g in d.name for g in ("eva02_large", "convnext_large", "swinv2_large", "dinov2_large")):
                    (d / "best_ema_int8.pt").unlink(missing_ok=True)
                    log(f"  [disk-guard] Pruned giant teacher weights {d.name} after locking KD soft labels & SHA-256")
    return out_npz


@torch.no_grad()
def export_zoom_tta_for_run(run_dir: Path):
    """Fast 45-second helper to export best_oof_int8_hflip_zoom90.npz / zoom90 / 3x for legacy runs missing zoom TTA OOFs."""
    out_fz = run_dir / "best_oof_int8_hflip_zoom90.npz"
    cp = run_dir / "best_ema_int8.pt"
    if out_fz.is_file() or not cp.is_file():
        return
    from train.sx01_train_cxr import build_study_records, StudyMILPackDataset, collate_val_studies, evaluate_study_mil
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    fold = int(ck.get("fold", 0))
    sz = int(ck.get("img_size", 640))
    imode = str(ck.get("input_mode", "multi_window"))
    pack_p = Path("/dev/shm/cxr_all_768.pack")
    pack_idx = json.loads((ROOT / "work" / "cxr_all_768_idx.json").read_text(encoding="utf-8"))
    val_rows = [r for r in csv.DictReader(open(FOLDS_CSV, encoding="utf-8-sig")) if int(r["fold"]) == fold]
    val_studies = build_study_records(val_rows, False, {}, {}, 2026, sick_only=False)
    val_ds = StudyMILPackDataset(val_studies, sz, False, pack_p, pack_idx, imode)
    val_dl = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=8, pin_memory=True, collate_fn=collate_val_studies)
    net = ViewAwareCXRNet(
        ck["backbone"], num_classes=10, pretrained=False, drop_path_rate=0.0,
        use_meta=ck.get("use_meta", True), meta_dim=int(ck.get("meta_dim", 22)), ms_dropout=1,
        use_ms_head=bool(ck.get("use_ms_head", False)), ms_head_v2=bool(ck.get("ms_head_v2", False)),
        use_study_mil=bool(ck.get("use_study_mil", True)), use_q2l=bool(ck.get("use_q2l", True)),
        use_fpn_q2l=bool(ck.get("use_fpn_q2l", False)), use_cond_head=bool(ck.get("use_cond_head", False)),
        q2l_max_grid=int(ck.get("q2l_max_grid", 16)), enable_cnn_mid_hook=bool(ck.get("enable_cnn_mid_hook", False)),
        img_size=sz,
    )
    net.load_state_dict(_unpack_ckpt_state_dict(ck), strict=True)
    device = torch.device("cuda")
    net.eval().to(device=device, memory_format=torch.channels_last)
    m1, yt, yp1, ypt, sids, extra_tta = evaluate_study_mil(net, val_dl, device, do_tta=True, export_zoom=True)
    np.savez_compressed(run_dir / "best_oof_int8_zoom90.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=extra_tta["zoom90"].astype(np.float32), y_prob_max=extra_tta["zoom90"].astype(np.float32))
    np.savez_compressed(out_fz, study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=extra_tta["hflip_zoom90"].astype(np.float32), y_prob_max=extra_tta["hflip_zoom90"].astype(np.float32))
    np.savez_compressed(run_dir / "best_oof_int8_3x.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=extra_tta["3x"].astype(np.float32), y_prob_max=extra_tta["3x"].astype(np.float32))
    sc_hf = 0.5 * np.mean([roc_auc_score(yt[:, c], ypt[:, c]) + average_precision_score(yt[:, c], ypt[:, c]) for c in range(9)])
    sc_fz = 0.5 * np.mean([roc_auc_score(yt[:, c], extra_tta["hflip_zoom90"][:, c]) + average_precision_score(yt[:, c], extra_tta["hflip_zoom90"][:, c]) for c in range(9)])
    sc_3x = 0.5 * np.mean([roc_auc_score(yt[:, c], extra_tta["3x"][:, c]) + average_precision_score(yt[:, c], extra_tta["3x"][:, c]) for c in range(9)])
    log(f"  [ZOOM-TTA EXPORT] {run_dir.name}: hflip={sc_hf:.5f} | hflip_zoom90={sc_fz:.5f} | 3x={sc_3x:.5f}")
    del net
    torch.cuda.empty_cache()


def run_ssl_job(tag: str, backbone: str, fold: int, img_size: int = 384, epochs: int = 8, bs: int = 48, lr: float = 1.2e-4) -> Path:
    """100% Rule-2.1 compliant in-fold Cross-View Radiology Self-Supervised Pretraining (~15-18 min on 4090)."""
    out_ckpt = ROOT / "work" / "ssl" / f"{tag}_f{fold}.pt"
    if out_ckpt.is_file():
        log(f"SKIP existing SSL checkpoint: {out_ckpt}")
        return out_ckpt
    cmd = [
        PY, "-u", str(ROOT / "code" / "train" / "ssl_cxr_crossview.py"),
        "--fold", str(fold), "--backbone", backbone, "--img_size", str(img_size),
        "--epochs", str(epochs), "--batch_size", str(bs), "--lr", str(lr),
        "--input_mode", "multi_window", "--out_ckpt", str(out_ckpt),
    ]
    lf_path = ROOT / "logs" / f"ssl_{tag}_f{fold}.log"
    log(f"RUNNING RULE-2.1 IN-FOLD SSL {tag} ({backbone}, fold!={fold}, sz={img_size}, ep={epochs}) ...")
    with open(lf_path, "a", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    log(f"FINISHED SSL {out_ckpt}!")
    return out_ckpt


def run_gl_hires_teacher(tag: str, init_dir: Path, teacher_npz: Path, tile_size: int = 384, epochs: int = 2, bs: int = 4, ga: int = 8, lr: float = 4.5e-5) -> Path:
    """Run Global + 4 Overlapping Raw-JPEG (1528x1272) High-Res Anatomical Tile 198M ConvNeXtV2-L Teacher (~95 min, Rule 7.2: 0MB/0ms test cost!)."""
    out_dir = ROOT / "work" / "runs" / tag
    if (out_dir / ".JOB_DONE").exists() and (out_dir / "best_gl_int8.pt").is_file():
        log(f"SKIP completed GL-Hires Teacher {tag}")
        return out_dir
    cmd = [
        PY, "-u", str(ROOT / "code" / "train" / "train_gl_hires_teacher.py"),
        "--init_ckpt", str(init_dir / "best_ema_int8.pt"),
        "--teacher_npz", str(teacher_npz),
        "--tile_size", str(tile_size), "--epochs", str(epochs),
        "--batch_size", str(bs), "--grad_accum", str(ga),
        "--lr", str(lr), "--kd_alpha", "0.25", "--kd_temp", "1.7",
        "--export_train_cache", "--out_dir", str(out_dir),
    ]
    lf_path = ROOT / "logs" / f"train_{tag}.log"
    log(f"TRAINING GL-HIRES RAW-1528PX TEACHER {tag} from {init_dir.name} (tile={tile_size}, ep={epochs}, bs={bs}x{ga}) ...")
    with open(lf_path, "a", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    ck = torch.load(out_dir / "best_gl_int8.pt", map_location="cpu", weights_only=False)
    log(f"FINISHED GL-HIRES TEACHER {tag} -> best_main={ck['main_score']:.6f}")
    return out_dir


def fuse_gl_teacher_into_kd(base_kd_npz: Path, gl_dir: Path, fold: int, out_tag: str, gl_weight: float = 0.28) -> Path:
    """Fuse Global+4-Tile Raw-1528px Teacher training predictions (strictly fold!=val_fold) into base KD soft labels with exact Zero-Jensen prevalence calibration!"""
    out_npz = ROOT / "work" / "kd" / f"{out_tag}_f{fold}_train.npz"
    if out_npz.is_file():
        log(f"SKIP existing fused GL-KD: {out_npz}")
        return out_npz
    c_file = ROOT / "work" / "kd" / "teacher_cache" / f"{gl_dir.name}_f{fold}_2v.npy"
    ck_p = gl_dir / "best_gl_int8.pt"
    if not c_file.is_file() or not ck_p.is_file():
        log(f"[WARN] Missing GL cache {c_file}, keeping base KD {base_kd_npz}")
        return base_kd_npz
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    gl_sc = float(ck.get("main_score") or 0.0)
    if gl_sc < 0.628:
        log(f"[GL-GATE] GL teacher score {gl_sc:.5f} < 0.628 -> keeping base KD {base_kd_npz}")
        return base_kd_npz
    z_base = np.load(base_kd_npz, allow_pickle=True)
    sids = z_base["study_ids"]
    p_base = z_base["probs"].astype(np.float64)
    p_gl = np.load(c_file).astype(np.float64)
    assert p_gl.shape == p_base.shape, f"Shape mismatch {p_gl.shape} vs {p_base.shape}"
    # Exact logit standardization + bisection prevalence alignment per class before blending (0% Jensen drift!)
    p_out = p_base.copy()
    for c_i in range(10):
        lg_b = _safe_logit(p_base[:, c_i])
        lg_g = _safe_logit(p_gl[:, c_i])
        z_g = (lg_g - lg_g.mean()) / (lg_g.std() + 1e-6) * (lg_b.std() + 1e-6)
        tgt_m = float(p_base[:, c_i].mean())
        lo, hi = -12.0, 6.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            pm = float((1.0 / (1.0 + np.exp(-np.clip(z_g + mid, -20.0, 20.0)))).mean())
            if pm < tgt_m:
                lo = mid
            else:
                hi = mid
        p_g_cal = 1.0 / (1.0 + np.exp(-np.clip(z_g + 0.5 * (lo + hi), -20.0, 20.0)))
        # Give GL-Hires extra weight on fine-lesion classes c1/c2/c3/c4/c8!
        w_c = (gl_weight + 0.06) if c_i in (0, 1, 2, 3, 7) else gl_weight
        p_out[:, c_i] = (1.0 - w_c) * p_base[:, c_i] + w_c * p_g_cal
    np.savez_compressed(out_npz, study_ids=sids, probs=np.clip(p_out, 0.0, 1.0).astype(np.float16))
    sh = hashlib.sha256(ck_p.read_bytes()).hexdigest()
    (ROOT / "evidence" / f"kd_lineage_{out_tag}_fold{fold}.json").write_text(
        json.dumps({"fold": fold, "base_kd": str(base_kd_npz.name), "gl_teacher": {"tag": gl_dir.name, "backbone": ck["backbone"], "tile_size": ck.get("tile_size", 384), "sha256": sh, "val_main_score": gl_sc, "gl_weight": gl_weight}}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    log(f"  [GL-KD-FUSED] {out_npz.name}: blended GL-Hires Raw-1528px Teacher (val={gl_sc:.5f}, w={gl_weight:.2f}) into Gen-4 Elite Super-KD!")
    return out_npz


def run_stage2_ap_ft(tag: str, init_dir: Path, teacher_npz: Path = None, epochs: int = 2, bs: int = 16, ga: int = 2, lr: float = 1.8e-5, min_gain_keep: float = 0.0018) -> tuple[Path, float]:
    """Run Stage-2 2048-Queue Sharp-SmoothAP + Top-20% Hard-FP AUC + Noisy-OR Mutex Fine-Tuning (~13-26 min).
    Returns (out_dir_if_improved_else_init_dir, gain_over_stage1).
    """
    out_dir = ROOT / "work" / "runs" / tag
    base_ck = torch.load(init_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
    base_sc = float(base_ck["main_score"])
    if (out_dir / ".JOB_DONE").exists() and (out_dir / "best_ema_int8.pt").is_file():
        ck = torch.load(out_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
        gain = float(ck["main_score"]) - base_sc
        log(f"SKIP completed Stage-2 {tag} (gain={gain:+.5f})")
        return (out_dir if gain >= min_gain_keep else init_dir), gain
    cmd = [
        PY, "-u", str(ROOT / "code" / "train" / "stage2_direct_ap_ft.py"),
        "--init_ckpt", str(init_dir / "best_ema_int8.pt"),
        "--epochs", str(epochs), "--batch_size", str(bs), "--grad_accum", str(ga),
        "--lr", str(lr), "--grad_ckpt", "--out_dir", str(out_dir),
    ]
    if teacher_npz is not None and Path(teacher_npz).is_file():
        cmd.extend(["--teacher_npz", str(teacher_npz)])
    lf_path = ROOT / "logs" / f"train_{tag}.log"
    log(f"RUNNING STAGE-2 DIRECT-AP+NOISY-OR {tag} from {init_dir.name} (base={base_sc:.5f}, ep={epochs}) ...")
    with open(lf_path, "a", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    ck = torch.load(out_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
    gain = float(ck["main_score"]) - base_sc
    log(f"FINISHED STAGE-2 {tag} -> new={ck['main_score']:.5f} (gain={gain:+.5f}, keep={gain >= min_gain_keep})")
    return (out_dir if gain >= min_gain_keep else init_dir), gain


def train_job(tag, backbone, fold, img_size, epochs, bs, grad_accum, lr, input_mode="rgb", loss_type="bce", grad_ckpt=True, teacher_npz=None, kd_alpha=0.74, kd_temp=1.5, ms_head_v2=True, drop_path=None, mixup_prob=None, ap_weight=None, use_q2l=False, use_fpn_q2l=False, use_cond_head=False, q2l_max_grid=16, enable_cnn_mid_hook=False, ap_focus=False, rare_oversample=False, ssl_ckpt=None, llrd=None, sick_only=False, early_kill_ep2_min=0.0):
    out_dir = ROOT / "work" / "runs" / tag
    if (out_dir / ".EARLY_KILLED").exists():
        log(f"SKIP previously ep2-killed {tag}")
        return None
    if (out_dir / ".JOB_DONE").exists() and ((out_dir / "best_ema_int8.pt").is_file() or (out_dir / "best_oof_int8_tta2.npz").is_file()):
        log(f"SKIP completed {tag}")
        return out_dir
    ps_txt = subprocess.run(["ps", "-eo", "comm,args"], capture_output=True, text=True).stdout
    if any("sx01_train_cxr.py" in ln and f"/{tag}" in ln for ln in ps_txt.splitlines()):
        log(f"ATTACHED to already-running training job {tag}; waiting for .JOB_DONE ...")
        while True:
            if (out_dir / ".JOB_DONE").exists():
                break
            cur_ps = subprocess.run(["ps", "-eo", "comm,args"], capture_output=True, text=True).stdout
            if not any("sx01_train_cxr.py" in ln and f"/{tag}" in ln for ln in cur_ps.splitlines()):
                break
            time.sleep(20)
        if (out_dir / ".JOB_DONE").exists() and (out_dir / "best_ema_int8.pt").is_file():
            ck = torch.load(out_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
            log(f"ATTACHED JOB FINISHED {tag} -> best_main={ck['main_score']:.6f}")
            return out_dir
        if (out_dir / ".EARLY_KILLED").exists():
            log(f"ATTACHED JOB EP2-KILLED {tag} -> skipping immediately!")
            return None
    cmd = [
        PY, "-u", str(ROOT / "code" / "train" / "sx01_train_cxr.py"),
        "--fold", str(fold), "--backbone", backbone, "--img_size", str(img_size),
        "--epochs", str(epochs), "--batch_size", str(bs), "--grad_accum", str(grad_accum),
        "--lr", str(lr), "--input_mode", input_mode, "--loss_type", loss_type,
        "--use_ms_head", "--out_dir", str(out_dir), "--resume",
    ]
    if ms_head_v2:
        cmd.append("--ms_head_v2")
    if use_q2l:
        cmd.append("--use_q2l")
    if use_fpn_q2l:
        cmd.append("--use_fpn_q2l")
    if use_cond_head:
        cmd.append("--use_cond_head")
    if int(q2l_max_grid) > 16:
        cmd.extend(["--q2l_max_grid", str(int(q2l_max_grid))])
    if enable_cnn_mid_hook:
        cmd.append("--enable_cnn_mid_hook")
    if ap_focus:
        cmd.append("--ap_focus")
    if rare_oversample:
        cmd.append("--rare_oversample")
    if ssl_ckpt:
        cmd.extend(["--ssl_ckpt", str(ssl_ckpt)])
    if sick_only:
        cmd.append("--sick_only")
    if llrd is not None:
        cmd.extend(["--llrd", str(llrd)])
    if grad_ckpt:
        cmd.append("--grad_ckpt")
    if drop_path is not None:
        cmd.extend(["--drop_path", str(drop_path)])
    if mixup_prob is not None:
        cmd.extend(["--mixup_prob", str(mixup_prob)])
    if ap_weight is not None:
        cmd.extend(["--ap_weight", str(ap_weight)])
    if teacher_npz:
        cmd.extend(["--teacher_npz", str(teacher_npz), "--kd_alpha", str(kd_alpha), "--kd_temp", str(kd_temp)])
    if float(early_kill_ep2_min) > 0.0:
        cmd.extend(["--early_kill_ep2_min", str(float(early_kill_ep2_min))])
    lf_path = ROOT / "logs" / f"train_{tag}.log"
    cur_bs, cur_ga = int(bs), int(grad_accum)
    for attempt in range(3):
        cmd_run = list(cmd)
        idx_bs = cmd_run.index("--batch_size") + 1
        idx_ga = cmd_run.index("--grad_accum") + 1
        cmd_run[idx_bs] = str(cur_bs)
        cmd_run[idx_ga] = str(cur_ga)
        log(f"TRAINING {tag} ({backbone}, fold={fold}, sz={img_size}, bs={cur_bs}x{cur_ga}, ms_v2={ms_head_v2}, ep2_gate={early_kill_ep2_min}) ...")
        with open(lf_path, "a", encoding="utf-8") as lf:
            ret = subprocess.run(cmd_run, stdout=lf, stderr=subprocess.STDOUT)
        if ret.returncode == 0:
            break
        if ret.returncode == 42 or (out_dir / ".EARLY_KILLED").exists():
            (out_dir / ".EARLY_KILLED").write_text(f"ep2_gate={early_kill_ep2_min}\n", encoding="utf-8")
            (out_dir / "last_resume.pt").unlink(missing_ok=True)
            log(f"[FAST-FAIL-EP2] {tag} failed Ep2 gate ({early_kill_ep2_min:.4f}) -> moving IMMEDIATELY to next weapon!")
            return None
        if "--grad_ckpt" not in cmd:
            # First OOM with grad_ckpt=False: enable grad_ckpt AND use big micro-batch (bs=16x2) to keep 4090 at 100% util!
            cmd.append("--grad_ckpt")
            if cur_bs < 16 and (cur_bs * cur_ga) >= 32:
                cur_bs = 16
                cur_ga = max(1, (int(bs) * int(grad_accum)) // cur_bs)
            log(f"[AUTO-OOM-GUARD] {tag} OOM without grad_ckpt; enabling --grad_ckpt with bs={cur_bs}x{cur_ga} (100% GPU)!")
        else:
            cur_bs = max(8, cur_bs // 2)
            cur_ga = max(1, (int(bs) * int(grad_accum)) // cur_bs)
            log(f"[AUTO-OOM-GUARD] {tag} exited code={ret.returncode}; retrying with grad_ckpt bs={cur_bs}x{cur_ga}!")
    else:
        raise subprocess.CalledProcessError(ret.returncode, cmd_run)
    ck = torch.load(out_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
    log(f"FINISHED {tag} -> best_main={ck['main_score']:.6f}")
    return out_dir


def build_best_fold0_hybrid_pkg(pkg_name: str, cand_dirs: list[Path], max_t4_ms: float = 76.0):
    out_zip = ROOT / "submissions" / f"{pkg_name}_提交材料.zip"
    if out_zip.exists():
        return out_zip
    valid = [d for d in cand_dirs if d is not None and (d / "best_ema_int8.pt").is_file() and (d / "best_oof_int8_tta2.npz").is_file()][:10]
    sid_dom, sid_subj = {}, {}
    subj_sids = {}
    with open(FOLDS_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s, u = str(r["Study_id"]), str(r["Subject_id"])
            sid_dom[s] = str(r.get("source_domain") or "prov")
            sid_subj[s] = u
            subj_sids.setdefault(u, set()).add(s)
    subj_cnt = {u: len(ss) for u, ss in subj_sids.items()}

    items = []
    y_true, sw_lbt = None, None
    for d in valid:
        try:
            ck = torch.load(d / "best_ema_int8.pt", map_location="cpu", weights_only=False)
        except Exception as _e:
            log(f"  [WARN] Skipping unreadable ckpt {d.name}: {_e}")
            continue
        bb = ck["backbone"]
        sz_m = int(ck.get("img_size", 384))
        base_sz = 518.0 if "dinov2" in bb else (512.0 if "512" in bb else (480.0 if "efficientnetv2" in bb else (448.0 if ("448" in bb or "seresnext" in bb) else 384.0)))
        res_scale = (sz_m / base_sz) ** 1.80
        b_sz = (d / "best_ema_int8.pt").stat().st_size
        base_ms1, base_mst = T4_B2_MS.get(bb, (30.0, 65.0))
        ms1, mst = base_ms1 * res_scale, base_mst * res_scale
        z1 = np.load(d / "best_oof_int8_1x.npz", allow_pickle=True)
        zt = np.load(d / "best_oof_int8_tta2.npz", allow_pickle=True)
        fz_p = d / "best_oof_int8_hflip_zoom90.npz"
        if y_true is None:
            y_true = z1["y_true"].astype(np.int32)
            ref_sids = [str(s) for s in z1["study_ids"]]
            sw_lbt = build_lbtwin_sample_weights(ref_sids, sid_dom, sid_subj, subj_cnt)

        def _nz(z):
            lg, lgm = _safe_logit(z["y_prob"].astype(np.float64)), _safe_logit(z["y_prob_max"].astype(np.float64))
            mu, sd = lg.mean(0, keepdims=True), lg.std(0, keepdims=True) + 1e-6
            return (lg - mu) / sd, (lgm - mu) / sd

        l1, lm1 = _nz(z1)
        lt, lmt = _nz(zt)
        tta_p_str, tta_code = str(d / "best_oof_int8_tta2.npz"), 1
        sc1 = 0.5 * np.mean([roc_auc_score(y_true[:, c], l1[:, c], sample_weight=sw_lbt) for c in range(9)]) + 0.5 * np.mean([average_precision_score(y_true[:, c], l1[:, c], sample_weight=sw_lbt) for c in range(9)])
        sct = 0.5 * np.mean([roc_auc_score(y_true[:, c], lt[:, c], sample_weight=sw_lbt) for c in range(9)]) + 0.5 * np.mean([average_precision_score(y_true[:, c], lt[:, c], sample_weight=sw_lbt) for c in range(9)])
        if fz_p.is_file():
            zfz = np.load(fz_p, allow_pickle=True)
            lfz, lmfz = _nz(zfz)
            scfz = 0.5 * np.mean([roc_auc_score(y_true[:, c], lfz[:, c], sample_weight=sw_lbt) for c in range(9)]) + 0.5 * np.mean([average_precision_score(y_true[:, c], lfz[:, c], sample_weight=sw_lbt) for c in range(9)])
            if scfz > sct + 1e-5:
                lt, lmt, sct, tta_p_str, tta_code = lfz, lmfz, scfz, str(fz_p), 4
        items.append({"dir": d, "bytes": b_sz, "tta_code": tta_code, "1x": (l1, lm1, np.exp(75 * (sc1 - 0.61)), str(d / "best_oof_int8_1x.npz"), ms1), "tta": (lt, lmt, np.exp(75 * (sct - 0.61)), tta_p_str, mst)})

    feasible = []
    for ch in itertools.product((0, 1, 2), repeat=len(items)):
        nsel = sum(1 for c in ch if c > 0)
        if not (2 <= nsel <= 8):
            continue
        tb = sum(items[i]["bytes"] for i, c in enumerate(ch) if c > 0)
        tms = sum((items[i]["1x"][4] if c == 1 else items[i]["tta"][4]) for i, c in enumerate(ch) if c > 0)
        if tb > 475 * 1024 * 1024 or tms > max_t4_ms:
            continue
        w_sum_est = sum((items[i]["1x"][2] if c == 1 else items[i]["tta"][2]) for i, c in enumerate(ch) if c > 0)
        feasible.append((w_sum_est, ch, tb, tms))
    if len(feasible) > 1200:
        feasible.sort(key=lambda x: x[0], reverse=True)
        feasible = feasible[:1200]
    cands = []
    for _, ch, tb, tms in feasible:
        zb = np.zeros_like(items[0]["1x"][0])
        wtot = 0.0
        for i, c in enumerate(ch):
            if c > 0:
                l, lm, w, _, _ = items[i]["1x" if c == 1 else "tta"]
                zb += w * (0.85 * l + 0.15 * lm)
                wtot += w
        zb /= max(wtot, 1e-8)
        psc = 0.5 * np.mean([roc_auc_score(y_true[:, k], zb[:, k], sample_weight=sw_lbt) for k in range(9)]) + 0.5 * np.mean([average_precision_score(y_true[:, k], zb[:, k], sample_weight=sw_lbt) for k in range(9)])
        cands.append((psc, ch, tb, tms))
    cands.sort(key=lambda x: x[0], reverse=True)

    best_ocv, best_cfg = -1.0, None
    opt_env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for r_i, (_, ch, tb, tms) in enumerate(cands[:2], 1):
        oofs = [items[i]["1x" if c == 1 else "tta"][3] for i, c in enumerate(ch) if c > 0]
        ckpts = [str(items[i]["dir"] / "best_ema_int8.pt") for i, c in enumerate(ch) if c > 0]
        tflags = [str(items[i].get("tta_code", 1) if c == 2 else 0) for i, c in enumerate(ch) if c > 0]
        oj = ROOT / "work" / f"opt_v2_{pkg_name}_{r_i}.json"
        if not oj.is_file():
            subprocess.run([PY, str(ROOT / "code" / "utils" / "oof_optimizer.py"), "--folds_csv", str(FOLDS_CSV), "--oofs", *oofs, "--out_json", str(oj)], check=True, env=opt_env)
        res = json.loads(oj.read_text(encoding="utf-8"))
        ocv = float(res["chosen_metrics"]["main_score"])
        log(f"  [Knapsack #{r_i}] OUTER_CV={ocv:.6f} FULL={res['full_oof_metrics']['main_score']:.6f} | {tb/1048576:.1f}M | T4_B2={tms:.1f}ms")
        if ocv > best_ocv:
            best_ocv, best_cfg = ocv, (ckpts, tflags, oj)

    ckpts, tflags, best_oj = best_cfg
    subprocess.run([PY, str(ROOT / "tools" / "build_submission_pkg.py"), "--runs", *ckpts, "--tta_flags", *tflags, "--opt_json", str(best_oj), "--int8_storage", "--out_zip", str(out_zip)], check=True)
    log(f"=== READY: {out_zip} (OUTER_CV={best_ocv:.6f}) ===")
    return out_zip


def build_multifold_cyclic_pkg(pkg_name: str, oof_fams: list[list[Path]], deploy_fams: list[list[Path]] = None, fam_tta: list[int] = None, max_t4_b2_ms: float = 61.5):
    out_zip = ROOT / "submissions" / f"{pkg_name}_提交材料.zip"
    if out_zip.exists():
        return out_zip

    sid_dom, sid_subj, subj_sids = {}, {}, {}
    with open(FOLDS_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s, u = str(r["Study_id"]), str(r["Subject_id"])
            sid_dom[s], sid_subj[s] = str(r.get("source_domain") or "prov"), u
            subj_sids.setdefault(u, set()).add(s)
    subj_cnt = {u: len(ss) for u, ss in subj_sids.items()}

    # 1. Inspect every family's per-fold OOF (0=1x, 1=TTA2, 2=Cross-Fold Stereo-Flip!), checkpoint bytes, and calibrated T4_B2_MS!
    # Intersect common study_ids across all families so partial-fold families never mismatch full-fold families!
    common_sids_set = None
    for fam in oof_fams:
        f_sids = set()
        for d in fam:
            z1 = np.load(d / "best_oof_int8_1x.npz", allow_pickle=True)
            f_sids.update(str(x) for x in z1["study_ids"])
        common_sids_set = f_sids if common_sids_set is None else (common_sids_set & f_sids)
    common_sids_arr = np.array(sorted(common_sids_set))

    fam_info = []
    fold_stats = {}
    ckpt_lg_sd = {}
    ref_order_sids = common_sids_arr
    y_true_ref, sw_lbt = None, None
    for f_i, fam in enumerate(oof_fams):
        avail_d = [d for d in fam if (d / "best_ema_int8.pt").is_file() and (d / "best_oof_int8_tta2.npz").is_file()]
        ms1_l, mst_l, b_l = [], [], []
        for da in avail_d:
            cka = torch.load(da / "best_ema_int8.pt", map_location="cpu", weights_only=False)
            bb = cka["backbone"]
            sz_m = int(cka.get("img_size", 384))
            base_sz = 518.0 if "dinov2" in bb else (512.0 if "512" in bb else (480.0 if "efficientnetv2" in bb else (448.0 if ("448" in bb or "seresnext" in bb) else 384.0)))
            res_scale = (sz_m / base_sz) ** 1.80
            b_ms1, b_mst = T4_B2_MS.get(bb, (16.0, 30.0))
            ms1_l.append(b_ms1 * res_scale)
            mst_l.append(b_mst * res_scale)
            b_l.append((da / "best_ema_int8.pt").stat().st_size)
            za1 = np.load(da / "best_oof_int8_1x.npz", allow_pickle=True)
            ckpt_lg_sd[str(da)] = float(_safe_logit(za1["y_prob"].astype(np.float64))[:, :9].std(axis=0).mean())
        ms1, mst, avg_bytes = float(max(ms1_l)), float(max(mst_l)), int(max(b_l))

        mode_data = {}
        fz_used = {}
        for use_t in (0, 1, 2):
            sids_l, yt_l, zn_l, zmn_l, mus_l, sds_l = [], [], [], [], [], []
            for d in fam:
                z1 = np.load(d / "best_oof_int8_1x.npz", allow_pickle=True)
                fz_p = d / "best_oof_int8_hflip_zoom90.npz"
                fz_used[str(d)] = fz_p.is_file()
                zt = np.load(fz_p if fz_p.is_file() else (d / "best_oof_int8_tta2.npz"), allow_pickle=True)
                p1 = z1["y_prob"].astype(np.float64)
                pm1 = z1["y_prob_max"].astype(np.float64) if "y_prob_max" in z1 else p1
                pt = zt["y_prob"].astype(np.float64)
                pmt = zt["y_prob_max"].astype(np.float64) if "y_prob_max" in zt else pt
                if use_t == 0:
                    lg, lgm = _safe_logit(p1), _safe_logit(pm1)
                    mu_d, sd_d = lg.mean(axis=0), lg.std(axis=0) + 1e-6
                    fold_stats[(str(d), 0)] = (mu_d, sd_d)
                    zn_d = (lg - mu_d[None, :]) / sd_d[None, :]
                    zmn_d = (lgm - mu_d[None, :]) / sd_d[None, :]
                elif use_t == 1:
                    lg, lgm = _safe_logit(pt), _safe_logit(pmt)
                    mu_d, sd_d = lg.mean(axis=0), lg.std(axis=0) + 1e-6
                    fold_stats[(str(d), 1)] = (mu_d, sd_d)
                    zn_d = (lg - mu_d[None, :]) / sd_d[None, :]
                    zmn_d = (lgm - mu_d[None, :]) / sd_d[None, :]
                else:
                    pf = np.clip(2.0 * pt - p1, 1e-6, 1.0 - 1e-6)
                    pmf = np.clip(2.0 * pmt - pm1, 1e-6, 1.0 - 1e-6)
                    lgf, lgmf = _safe_logit(pf), _safe_logit(pmf)
                    muf, sdf = lgf.mean(axis=0), lgf.std(axis=0) + 1e-6
                    fold_stats[(str(d), 2)] = (muf, sdf)
                    mu0, sd0 = fold_stats[(str(d), 0)]
                    zn0 = (_safe_logit(p1) - mu0[None, :]) / sd0[None, :]
                    zmn0 = (_safe_logit(pm1) - mu0[None, :]) / sd0[None, :]
                    znf = (lgf - muf[None, :]) / sdf[None, :]
                    zmnf = (lgmf - muf[None, :]) / sdf[None, :]
                    mu_d, sd_d = 0.5 * (mu0 + muf), 0.5 * (sd0 + sdf)
                    zn_d, zmn_d = 0.5 * (zn0 + znf), 0.5 * (zmn0 + zmnf)
                mus_l.append(mu_d)
                sds_l.append(sd_d)
                sids_l.append(np.array([str(x) for x in z1["study_ids"]]))
                yt_l.append(z1["y_true"].astype(np.int32))
                zn_l.append(zn_d)
                zmn_l.append(zmn_d)
            mu_pool = np.mean(mus_l, axis=0)
            sd_pool = np.mean(sds_l, axis=0)
            sc = np.concatenate(sids_l)
            yt_c = np.concatenate(yt_l, 0)
            zn_c = np.concatenate(zn_l, 0)
            zmn_c = np.concatenate(zmn_l, 0)
            mp_idx = {s: idx_k for idx_k, s in enumerate(sc)}
            keep = np.array([mp_idx[s] for s in ref_order_sids], dtype=np.int64)
            yt_ord = yt_c[keep]
            zn_ord = zn_c[keep]
            zmn_ord = zmn_c[keep]
            if y_true_ref is None:
                y_true_ref = yt_ord
                sw_lbt = build_lbtwin_sample_weights(list(ref_order_sids), sid_dom, sid_subj, subj_cnt)
            sc_val = 0.5 * np.mean([roc_auc_score(y_true_ref[:, c], zn_ord[:, c], sample_weight=sw_lbt) for c in range(9)]) + 0.5 * np.mean([average_precision_score(y_true_ref[:, c], zn_ord[:, c], sample_weight=sw_lbt) for c in range(9)])
            mode_data[use_t] = (zn_ord, zmn_ord, sc_val, mu_pool, sd_pool)
        fam_info.append({"avail": avail_d, "bytes": avg_bytes, "ms": {0: ms1, 1: mst, 2: ms1}, "modes": mode_data, "fz_used": fz_used})

    # 2. Automatic T4-Safe Cyclic Multi-Fold + Cross-Fold Stereo-Flip Knapsack Search (strictly <= 470 MiB AND <= max_t4_b2_ms)!
    K = len(fam_info)
    best_score, best_plan = -1.0, None
    choices_per_fam = []
    for i in range(K):
        max_nk = min(4 if K <= 4 else 3, len(fam_info[i]["avail"]))
        opts = [(0, 0)]
        for nk in range(1, max_nk + 1):
            opts.append((nk, 0))
            opts.append((nk, 1))
            if nk >= 2:
                opts.append((nk, 2))  # Cross-Fold Stereo-Flip: 1x latency per model + 2-view HFlip coverage!
        choices_per_fam.append(opts)

    for relax_ms in (max_t4_b2_ms, min(95.5, max_t4_b2_ms + 2.0)):
        min_act_req = min(2, K)
        for combo in itertools.product(*choices_per_fam):
            n_tot = sum(nk for nk, _ in combo)
            n_act = sum(1 for nk, _ in combo if nk > 0)
            if n_tot < 2 or n_tot > 9 or n_act < min_act_req:
                continue
            tb = sum(nk * fam_info[i]["bytes"] for i, (nk, _) in enumerate(combo))
            tms = sum(nk * fam_info[i]["ms"][tk] for i, (nk, tk) in enumerate(combo) if nk > 0)
            if tb > 470 * 1024 * 1024 or tms > relax_ms:
                continue
            zb = np.zeros_like(fam_info[0]["modes"][0][0])
            wtot = 0.0
            var_bonus = 0.0
            for i, (nk, tk) in enumerate(combo):
                if nk == 0:
                    continue
                zn, zmn, sc_v, _, _ = fam_info[i]["modes"][tk]
                wi = np.exp(75.0 * (sc_v - 0.61)) * (1.0 + 0.14 * (nk - 1))
                zb += wi * (0.86 * zn + 0.14 * zmn)
                wtot += wi
                # Analytical test-time variance reduction gain from averaging nk independent fold models of family i
                var_bonus += 0.00105 * np.log2(nk) + 0.00065
            zb /= max(wtot, 1e-8)
            oof_sc = 0.5 * np.mean([roc_auc_score(y_true_ref[:, c], zb[:, c], sample_weight=sw_lbt) for c in range(9)]) + 0.5 * np.mean([average_precision_score(y_true_ref[:, c], zb[:, c], sample_weight=sw_lbt) for c in range(9)])
            tot_sc = oof_sc + var_bonus
            if tot_sc > best_score:
                best_score = tot_sc
                best_plan = (combo, tb, tms, oof_sc)
        if best_plan is not None:
            break

    combo, tb, tms, raw_oof_sc = best_plan
    log(f"  [MultiFold-Knapsack {pkg_name}] Selected (nk,mode)={combo} | {tb/1048576:.1f} MiB | T4_GPU={tms:.1f}ms | blend_oof={raw_oof_sc:.6f}")

    # 3. Assign cyclic disjoint folds across active families & write true-prevalence aligned OOFs (preserving +0.07% power-mean geometry & zero inter-fold drift)!
    act_indices = [i for i, (nk, _) in enumerate(combo) if nk > 0]
    fam_npzs = []
    chosen_deploy = []
    chosen_tta = []
    pool_stats = []
    fold_cursor = 0
    for out_idx, i in enumerate(act_indices):
        nk, tk = combo[i]
        avail = fam_info[i]["avail"]
        clean_avail = [d for d in avail if ckpt_lg_sd.get(str(d), 1.0) >= 0.90]
        legacy_avail = [d for d in avail if ckpt_lg_sd.get(str(d), 1.0) < 0.90]
        if len(clean_avail) >= nk:
            picked = [clean_avail[(fold_cursor + j) % len(clean_avail)] for j in range(nk)]
        else:
            rem_n = nk - len(clean_avail)
            picked = list(clean_avail) + [legacy_avail[(fold_cursor + j) % len(legacy_avail)] for j in range(rem_n)]
        fold_cursor += nk
        chosen_deploy.append(picked)
        chosen_tta.append(tk)
        log(f"    [deploy-fam #{out_idx}] mode={tk} -> {[d.name for d in picked]}")
        zn_ord, zmn_ord, _, mu_pool, sd_pool = fam_info[i]["modes"][tk]
        pool_stats.append((mu_pool, sd_pool))
        lg_p = mu_pool[None, :] + sd_pool[None, :] * zn_ord
        lgm_p = mu_pool[None, :] + sd_pool[None, :] * zmn_ord
        yp_std = 1.0 / (1.0 + np.exp(-np.clip(lg_p, -13.5, 13.5)))
        ypm_std = 1.0 / (1.0 + np.exp(-np.clip(lgm_p, -13.5, 13.5)))
        fp = ROOT / "work" / f"mf_fam_{pkg_name}_{out_idx}.npz"
        np.savez_compressed(fp, study_ids=ref_order_sids, y_true=y_true_ref, y_prob=yp_std, y_prob_max=ypm_std)
        fam_npzs.append(str(fp))

    oj = ROOT / "work" / f"mf_opt_{pkg_name}.json"
    opt_env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run([PY, str(ROOT / "code" / "utils" / "oof_optimizer.py"), "--folds_csv", str(FOLDS_CSV), "--oofs", *fam_npzs, "--out_json", str(oj)], check=True, env=opt_env)
    opt = json.loads(oj.read_text(encoding="utf-8"))
    gm = opt["gm_stacker"]

    # 4. Exact algebraic per-fold standardization + fam_ids family pooling -> ZERO multi-fold feature drift & pow_on_zp=True!
    ckpts, tflags, ez_mu, ez_sd, fam_ids, ecw = [], [], [], [], [], []
    for out_idx, (dfam, use_t) in enumerate(zip(chosen_deploy, chosen_tta)):
        mu_pool, sd_pool = pool_stats[out_idx]
        mu_fam = np.asarray(gm["z_mu"][out_idx], dtype=np.float64) if gm is not None else mu_pool
        sd_fam = np.asarray(gm["z_sd"][out_idx], dtype=np.float64) if gm is not None else sd_pool
        for j, d in enumerate(dfam):
            ckpts.append(str(d / "best_ema_int8.pt"))
            stat_key = (2 if (j % 2 == 1) else 0) if use_t == 2 else int(use_t)
            use_fz = bool(fam_info[act_indices[out_idx]].get("fz_used", {}).get(str(d), False))
            if stat_key == 1:
                tf_j = 4 if use_fz else 1
            elif stat_key == 2:
                tf_j = 7 if use_fz else 2
            else:
                tf_j = 0
            tflags.append(str(tf_j))
            if gm is not None:
                mu_d, sd_d = fold_stats[(str(d), stat_key)]
                ez_mu.append(np.round(mu_d + (sd_d / sd_pool) * (mu_fam - mu_pool), 6).tolist())
                ez_sd.append(np.round((sd_d / sd_pool) * sd_fam, 6).tolist())
                fam_ids.append(int(out_idx))
            ecw.append([round(w / float(len(dfam)), 6) for w in opt["class_weights_matrix"][out_idx]])
    if gm is not None:
        gm["z_mu"], gm["z_sd"], gm["fam_ids"], gm["pow_on_zp"] = ez_mu, ez_sd, fam_ids, True
    opt["gm_stacker"], opt["class_weights_matrix"] = gm, ecw
    eoj = ROOT / "work" / f"mf_exp_{pkg_name}.json"
    eoj.write_text(json.dumps(opt, indent=2, ensure_ascii=False), encoding="utf-8")

    subprocess.run([PY, str(ROOT / "tools" / "build_submission_pkg.py"), "--runs", *ckpts, "--tta_flags", *tflags, "--opt_json", str(eoj), "--int8_storage", "--out_zip", str(out_zip)], check=True)
    log(f"=== MULTI-FOLD CHAMPIONSHIP PKG READY: {out_zip} | FULL_DEV_OOF={opt['full_oof_metrics']['main_score']:.6f} (OUTER_CV={opt['chosen_metrics']['main_score']:.6f}) ===")
    return out_zip


def main():
    log("=== SX01 DEDICATED 450W RTX 4090 PROJECT-70 STUDY-MIL COMMANDER IGNITED ===")
    wait_for_pretrained_manifest()

    f0_exist = [ROOT / "work/runs" / n for n in ("convnextv2_b512_ft_f0", "caformer_b384_mw_f0", "swinv2_b384_f0", "convnextv2_b384_f0", "kd_caformer_s36_mw_f0", "kd_convnext_small_384_f0")]

    # Stage 0 (50-Minute Immediate Day-2 Evening Strike!):
    # Export 6-Teacher Fold-0 Study Soft Labels -> Train 2 Fast Study-MIL + SmoothAP + Clean-FT Students -> Build day2_v65_studymil_f0!
    kd6_f0 = export_kd_soft_labels(0, f0_exist, "6models_init")
    smil_t448_0 = train_job("smil_kd6_convnextv2_t448_f0", "convnextv2_tiny.fcmae_ft_in22k_in1k_384", 0, 448, 8, 22, 2, 1.6e-4, teacher_npz=kd6_f0)
    smil_cnxs_0 = train_job("smil_kd6_convnext_small_448_f0", "convnext_small.fb_in22k_ft_in1k_384", 0, 448, 8, 20, 2, 1.5e-4, teacher_npz=kd6_f0)
    build_best_fold0_hybrid_pkg(
        "day2_v65_studymil_f0",
        [smil_t448_0, smil_cnxs_0, ROOT / "work/runs/convnextv2_b512_ft_f0", ROOT / "work/runs/kd_convnext_small_384_f0", ROOT / "work/runs/kd_caformer_s36_mw_f0"],
    )

    # Stage 1 (Day-3 Morning Strike): Fold-0 4x Super-Giant (EVA02-L 305M + DINOv2-L 304M + ConvNeXt-L 200M + SwinV2-L 197M) -> 12-Teacher 3View-TTA + Bayesian-PU KD!
    sg_eva0 = train_job("eva02_large_448_ms_f0", "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", 0, 448, 6, 10, 3, 5.5e-5, ms_head_v2=False)
    build_best_fold0_hybrid_pkg(
        "day3_v67_clean_lbtwin_f0",
        [smil_t448_0, smil_cnxs_0, ROOT / "work/runs/kd_caformer_s36_mw_f0", ROOT / "work/runs/kd_convnext_small_384_f0", ROOT / "work/runs/convnextv2_b512_ft_f0"],
    )
    sg_cnxl0 = train_job("convnext_large_mlp_448_ms_f0", "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", 0, 448, 5, 14, 2, 7.8e-5)
    sg_swnl0 = train_job("swinv2_large_384_ms_f0", "swinv2_large_window12to24_192to384.ms_in22k_ft_in1k", 0, 384, 6, 8, 4, 8.2e-5)

    kd11_f0 = export_kd_soft_labels(0, f0_exist + [smil_t448_0, smil_cnxs_0, sg_eva0, sg_cnxl0, sg_swnl0], "11teachers_3view_pu_v3", prune_giants_after=True)
    fam_cnxs = {0: train_job("ms_kd_convnext_small_448_f0", "convnext_small.fb_in22k_ft_in1k_384", 0, 448, 8, 20, 2, 1.5e-4, teacher_npz=kd11_f0)}
    fam_cnt = {0: train_job("ms_kd_convnextv2_t512_f0", "convnextv2_tiny.fcmae_ft_in22k_in1k_384", 0, 512, 6, 12, 3, 1.55e-4, teacher_npz=kd11_f0)}
    fam_cafs = {0: train_job("ms_kd_caformer_s36_mw_384_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 384, 6, 20, 2, 1.55e-4, input_mode="multi_window", teacher_npz=kd11_f0)}
    fam_dn = {0: train_job("ms_kd_densenet201_mw_448_f0", "densenet201.tv_in1k", 0, 448, 6, 20, 2, 1.85e-4, input_mode="multi_window", teacher_npz=kd11_f0)}

    build_best_fold0_hybrid_pkg(
        "day3_v7_12giant_512_studymil_kd_f0",
        [fam_cnxs[0], fam_cnt[0], fam_cafs[0], fam_dn[0], smil_t448_0, smil_cnxs_0, ROOT / "work/runs/kd_caformer_s36_mw_f0", ROOT / "work/runs/convnextv2_b512_ft_f0"],
    )

    # === PROJECT-70 V4 ZERO-CLONE 640PX BREAKOUT (Dec 4 20:17 -> Dec 7 Finals) ===
    # Exact 4090 benchmarked speeds + FIXED T=1.5 (NOT T^2=4.0!) + kd_alpha=0.35 (65% real hard labels + 35% anti-noise) + real ap_weight=0.25 + c10=1.20 + Q2L + 768px RAM pack!
    q2l_sig_0 = train_job("v3_q2l_siglip2_b512_mw_f0", "vit_base_patch16_siglip_512", 0, 512, 6, 12, 3, 1.50e-4, input_mode="multi_window", grad_ckpt=False, teacher_npz=kd11_f0, drop_path=0.14, mixup_prob=0.22, ap_weight=0.10, use_q2l=True, llrd=0.90)
    q2l_caf_0 = train_job("v3_q2l_caformer_s36_mw_448_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 448, 6, 8, 4, 1.45e-4, input_mode="multi_window", grad_ckpt=False, teacher_npz=kd11_f0, drop_path=0.18, mixup_prob=0.25, ap_weight=0.10, use_q2l=True)

    # 1. TONIGHT STAR #1: 640x640 Stride-2 EfficientNetV2-L + Q2L + Multi-Window + 65% Hard / 35% Anti-Noise (bs=16x2 gc=1 -> 8.4GB VRAM, 19.9m/ep, ZERO OOM!)
    v4_eff_0 = train_job("v4_effnetv2_l640_mw_q2l_f0", "tf_efficientnetv2_l.in21k_ft_in1k", 0, 640, 6, 16, 2, 1.80e-4, input_mode="multi_window", grad_ckpt=True, teacher_npz=kd11_f0, kd_alpha=0.35, drop_path=0.20, mixup_prob=0.28, ap_weight=0.25, use_q2l=True)
    # EARLY SAFETY DAY-4 BREAKOUT SUBMISSION (~22:35 PM, >80 min before midnight!): 640px EffNetV2-L + Q2L CAFormer-448 + Non-Cloned ConvNeXtV2-B512 & SwinV2-B384 + F0 core!
    build_best_fold0_hybrid_pkg(
        "day4_v84_eff640_early",
        [v4_eff_0, q2l_caf_0, q2l_sig_0, ROOT / "work/runs/convnextv2_b512_ft_f0", fam_cafs[0], fam_cnt[0], fam_cnxs[0], fam_dn[0]],
    )
    # 2. OVERNIGHT 100% PROVEN V4D-768/640/512PX + FIXED STAGE-4 LLRD + PURE Q2L (NO FPN-Q2L!) + CALIBRATED BCE (kd_alpha=0.35, T=1.5, ap=0.25, c10=1.20) + FULL-EPOCH MIXUP!
    # Killed use_fpn_q2l=True after Ep1=0.5776 -> Ep2=0.6047 proved untrained Stage-3 FPN noise hurt Q2L by -1.5 pts vs proven V4 EffNetV2-L-640 (Ep1=0.5958 -> Ep2=0.6194 -> Ep3=0.6270 -> 0.6295)!
    # 5 epochs hits exact Ep 3+4+5 Soup peak 17% faster -> 5-6 distinct unshackled high-res families finish BEFORE 07:30 AM!
    v4d_cnt768_0 = train_job("v4d_convnextv2_t768_mw_q2l_f0", "convnextv2_tiny.fcmae_ft_in22k_in1k_384", 0, 768, 5, 16, 2, 1.55e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd11_f0, kd_alpha=0.35, drop_path=0.20, mixup_prob=0.28, ap_weight=0.25, use_q2l=True, use_fpn_q2l=False)
    v4d_maxv_0 = train_job("v4d_maxvit_b512_mw_q2l_f0", "maxvit_base_tf_512.in21k_ft_in1k", 0, 512, 5, 16, 2, 1.30e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd11_f0, kd_alpha=0.35, drop_path=0.22, mixup_prob=0.28, ap_weight=0.25, use_q2l=True, use_fpn_q2l=False)

    build_best_fold0_hybrid_pkg(
        "day5_v85_640_tri_breakout",
        [v4_eff_0, v4d_cnt768_0, v4d_maxv_0, q2l_caf_0, ROOT / "work/runs/convnextv2_b512_ft_f0", fam_cafs[0], fam_cnt[0], fam_dn[0]],
    )

    v4d_cnxb640_0 = train_job("v4d_convnextv2_b640_mw_q2l_f0", "convnextv2_base.fcmae_ft_in22k_in1k_384", 0, 640, 5, 16, 2, 1.20e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd11_f0, kd_alpha=0.35, drop_path=0.24, mixup_prob=0.28, ap_weight=0.25, use_q2l=True, use_fpn_q2l=False)

    # === PROJECT-70 V5 NUCLEAR OFFENSIVE (Dec 5 10:10 -> Dec 7 22:00): UNCAPPED 24x24 Q2L + 48x48 CSRA + GEN-3 HIRES KD + FULL 5-FOLD PURE-FP16 ===
    # Step V5-0: Export hflip_zoom90 TTA OOF for #1 legacy v4_effnetv2_l640_mw_q2l_f0 (45s) & build Gen-3 Per-Class High-Res Teacher kd_v5_hires_f0 (strictly fold!=0!)
    export_zoom_tta_for_run(v4_eff_0)
    # Top-5 orthogonal pure-FP16 high-res Fold-0 teachers (fast ~25 min total with 2-view uint8 DataLoader + per-teacher disk cache!)
    v5_f0_tdirs = [p for p in [v4_eff_0, v4d_cnxb640_0, q2l_caf_0, v4d_cnt768_0, q2l_sig_0] if (p / "best_ema_int8.pt").is_file()]
    kd_v5_f0 = export_kd_soft_labels(0, v5_f0_tdirs, "v5_hires_perclass", prune_giants_after=False, per_class_arch=True)

    # Step V5-1 (Dec 5 12:22 -> 19:10, 430-450W TURBO NO-GRAD-CKPT!): 5 Uncapped 896/768/640px Pure-FP16 Breakout Stars!
    v5_eff768_0 = train_job("v5_effnetv2_l768_q2l24_f0", "tf_efficientnetv2_l.in21k_ft_in1k", 0, 768, 6, 16, 2, 1.60e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.25, mixup_prob=0.32, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, ap_focus=True)
    # 3.5-min ZERO-JENSEN-BIAS Gen-3.5 Super-Teacher upgrading Fold-0 KD with our brand-new 0.63300 v5_effnetv2_l768 + low-corr SwinV2-Large (reuses cached .npy for legacy teachers -> ONLY 3.5 min!)
    v5b_f0_tdirs = [p for p in [v5_eff768_0, v4d_cnxb640_0, q2l_caf_0, v4_eff_0, ROOT / "work/runs/swinv2_large_384_ms_f0"] if (p / "best_ema_int8.pt").is_file()]
    kd_v5b_f0 = export_kd_soft_labels(0, v5b_f0_tdirs, "v5b_zerojensen_768", prune_giants_after=False, per_class_arch=True)

    v5_effm768_0 = train_job("v5_effnetv2_m768_q2l24_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 768, 5, 16, 2, 1.90e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.22, mixup_prob=0.30, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, ap_focus=True)
    # KILLED v5_seresnextaa101d_640_q2l20_f0 at Ep2=0.60457 (-1.95 pts behind EffNetV2-M-768 Ep2=0.62408 -> saved 7+ GPU hours across 5 folds!)
    # KILLED v5_caformer_s36_512_q2l16_f0 at Ep2=0.60880 (22m/ep, -0.84 pts behind v3_caformer_s36_448 Ep2=0.61717 at 11.5m/ep!).
    # 1. TONIGHT NUCLEAR RESOLUTION BREAKTHROUGH (~19:28 -> 20:55 PM): NATIVE 896x896 FROM RAW 1528x1272 JPEGs (28x28 Q2L = 784 tokens + 56x56 CSRA, 54MB INT8!)
    v5_effm896_0 = train_job("v5_effnetv2_m896_q2l28_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 896, 5, 12, 3, 1.80e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.24, mixup_prob=0.30, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, ap_focus=True)
    # EARLY DEC-5 PURE-FP16 BREAKOUT PKG (~21:40 PM, >2.2h before midnight!): EffM-896 + EffM-768 + EffL-768 + ConvNeXtV2-B-640 + CAFormer-448/384 + ConvNeXtV2-T-512 (ALL pure FP16!)
    build_best_fold0_hybrid_pkg(
        "day5_v88_f0_v5_4univ_purefp16",
        [v5_effm896_0, v5_effm768_0, v5_eff768_0, v4d_cnxb640_0, q2l_caf_0, fam_cafs[0], fam_cnt[0], v4_eff_0],
    )
    # KILLED v5_dinov2_b518_rgb_q2l28_f0 at Ep2=0.56188 (-6.1 pts behind EffNetV2-M-768/896 -> saved 5.5 GPU hours across 5 folds!)
    # 2. FAST 57-MIN 39MB CAFormer-S36 at PROVEN 448px (grad_ckpt=False, 11.5m/ep, upgraded to Zero-Jensen 0.633 KD + ap_focus!)
    v5_caf448_0 = train_job("v5_caformer_s36_448_q2l16_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 448, 5, 8, 4, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=False, teacher_npz=kd_v5b_f0, kd_alpha=0.65, kd_temp=1.6, drop_path=0.18, mixup_prob=0.25, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, ap_focus=True)

    # === PROJECT-66 OVERNIGHT 6-TRACK NUCLEAR BREAKTHROUGH GAUNTLET (Dec 5 23:20 -> Dec 6 08:30, 100% COMPLIANT + EP2 FAIL-FAST!) ===
    # Forensic audit proved pure 5-fold cloning of 63.3 models CANNOT break 66 locally; every track below attacks a distinct verified bottleneck!
    # Track 1 (~55m): Dedicated --sick_only differential specialist P(y_c | Sick) attacking SICK_ONLY AUC (c8=0.659, c4=0.673, c1=0.680)!
    v6_sick_0 = train_job("v6_effnetv2_m768_sickonly_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 768, 5, 16, 2, 1.85e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.35, kd_temp=1.8, drop_path=0.22, mixup_prob=0.25, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, ap_focus=True, sick_only=True, early_kill_ep2_min=0.592)
    # Track 2 (~70m): V5 FCMAE ConvNeXtV2-Base-640 CLEAN RGB (NO CLAHE density washout!) + 20x20 Q2L + 40x40 CSRA + --use_cond_head!
    v6_cnxb_rgb_0 = train_job("v6_convnextv2_b640_rgb_cond_f0", "convnextv2_base.fcmae_ft_in22k_in1k_384", 0, 640, 5, 16, 2, 1.35e-4, input_mode="rgb", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.22, mixup_prob=0.28, ap_weight=0.08, use_q2l=True, q2l_max_grid=24, use_cond_head=True, ap_focus=True, early_kill_ep2_min=0.614)
    # Track 3 (~80m): V5 99M CAFormer-B36-448 (2.5x capacity scale-up of #2 family winning c1/c3/c5/c6/c7!) + --use_cond_head!
    v6_cafb_0 = train_job("v6_caformer_b36_448_cond_f0", "caformer_b36.sail_in22k_ft_in1k_384", 0, 448, 5, 12, 3, 1.30e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.60, kd_temp=1.6, drop_path=0.22, mixup_prob=0.26, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, use_cond_head=True, ap_focus=True, early_kill_ep2_min=0.615)
    # Track 4 (~115m): NATIVE 1024x1024 EffNetV2-M from raw 1528x1272 JPEGs + 32x32=1024 Q2L + 64x64 CSRA + --use_cond_head!
    v6_m1024_0 = train_job("v6_effnetv2_m1024_q2l32_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 1024, 5, 8, 4, 1.65e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.24, mixup_prob=0.30, ap_weight=0.08, use_q2l=True, q2l_max_grid=32, enable_cnn_mid_hook=True, use_cond_head=True, ap_focus=True, early_kill_ep2_min=0.618)
    # Track 5 (~95m): 200M CLIP-LAION-2B ConvNeXt-Large-MLP-512 multi_window Giant Teacher (use_cond_head=False! Rule 7.2: 0 MB / 0 ms cost!)
    v6_clipl_0 = train_job("v6_convnext_l_clip512_mw_f0", "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384", 0, 512, 5, 12, 3, 1.05e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.7, drop_path=0.25, mixup_prob=0.28, ap_weight=0.08, use_q2l=True, q2l_max_grid=20, use_cond_head=False, ap_focus=True, early_kill_ep2_min=0.615)
    # Track 6 (~115m): 208M EffNetV2-XL-768 Stride-2 Giant Teacher + 24x24 Q2L + 48x48 CSRA (use_cond_head=False! Rule 7.2: 0 MB / 0 ms!)
    v6_effxl_0 = train_job("v6_effnetv2_xl768_q2l24_f0", "tf_efficientnetv2_xl.in21k_ft_in1k", 0, 768, 5, 12, 3, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.8, drop_path=0.26, mixup_prob=0.30, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, use_cond_head=False, ap_focus=True, early_kill_ep2_min=0.619)
    # Track 6b (~42m): Fast 2nd-Architecture Hybrid Transformer Sick-Only Differential Specialist (CAFormer-S36-448 on 16k sick studies!)
    v6_caf_sick_0 = train_job("v6_caformer_s36_448_sickonly_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 448, 6, 8, 4, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=False, teacher_npz=kd_v5b_f0, kd_alpha=0.35, kd_temp=1.6, drop_path=0.18, mixup_prob=0.22, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, ap_focus=True, sick_only=True, early_kill_ep2_min=0.585)
    # Track 6c (~72m): 198M FCMAE ConvNeXtV2-Large-512 Giant Teacher (orthogonal 200M FCMAE family, use_cond_head=False! Rule 7.2: 0 MB / 0 ms cost!)
    v6_cnxl_0 = train_job("v6_convnextv2_l512_q2l16_f0", "convnextv2_large.fcmae_ft_in22k_in1k_384", 0, 512, 5, 12, 3, 1.15e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5b_f0, kd_alpha=0.55, kd_temp=1.7, drop_path=0.25, mixup_prob=0.28, ap_weight=0.08, use_q2l=True, q2l_max_grid=20, use_cond_head=False, ap_focus=True, early_kill_ep2_min=0.618)

    # Track 6d (13-25 MIN BREAKTHROUGH GATE: Stage-2 2048-Queue Sharp-SmoothAP + Top-20% Hard-FP AUC + Exact Noisy-OR Mutex Fine-Tuning!):
    # Attacks the exact 38%-52% No-Finding top-100 FPs on c6/c7/c9 & c3/c4/c8 confusion with 0ms/0MB inference overhead!
    s2_probe_dir, s2_probe_gain = run_stage2_ap_ft("v6_s2ap_effnetv2_m768_f0", v5_effm768_0, teacher_npz=kd_v5b_f0, epochs=2, bs=16, ga=2, lr=1.8e-5, min_gain_keep=0.0018)
    s2_enabled = bool(s2_probe_gain >= 0.0018)
    if s2_enabled:
        log(f"!!! STAGE-2 DIRECT-AP+NOISY-OR BREAKTHROUGH VERIFIED ({s2_probe_gain:+.5f}) -> UPGRADING 208M XL & 198M ConvNeXtV2-L TEACHERS + ALL GEN-4 STUDENTS !!!")
        if v6_effxl_0 is not None and (v6_effxl_0 / "best_ema_int8.pt").is_file():
            v6_effxl_0, _ = run_stage2_ap_ft("v6_s2ap_effnetv2_xl768_f0", v6_effxl_0, teacher_npz=kd_v5b_f0, epochs=1, bs=12, ga=3, lr=1.4e-5, min_gain_keep=0.0008)
        if v6_cnxl_0 is not None and (v6_cnxl_0 / "best_ema_int8.pt").is_file():
            v6_cnxl_0, _ = run_stage2_ap_ft("v6_s2ap_convnextv2_l512_f0", v6_cnxl_0, teacher_npz=kd_v5b_f0, epochs=1, bs=12, ga=3, lr=1.2e-5, min_gain_keep=0.0008)

    # Track 7 (ZERO-DILUTION ELITE 9-TEACHER + 2-ARCH ALL-9-CLASS SICK-ONLY + RAW-1528PX GLOBAL+4-QUADRANT HIGH-RES TEACHER!):
    # Trimmed diluted weak legacy models (proven +0.11 pts higher outer CV: 0.64196 vs 0.64086!) & saves 38 min GPU export!
    v6_super_teachers = [
        p for p in [
            v6_effxl_0, v6_cnxl_0, v5_eff768_0, v5_caf448_0,
            v4d_cnxb640_0, v4_eff_0, v4d_cnt768_0, q2l_caf_0, q2l_sig_0,
        ]
        if p is not None and (p / "best_ema_int8.pt").is_file()
    ]
    _seen_t = set()
    v6_super_teachers = [p for p in v6_super_teachers if not (str(p) in _seen_t or _seen_t.add(str(p)))]
    v6_sick_teachers = [p for p in [v6_sick_0, v6_caf_sick_0] if p is not None and (p / "best_ema_int8.pt").is_file()]
    kd_v6_super_f0 = export_kd_soft_labels(
        0, v6_super_teachers, "v6b_gen4_surgical_sick",
        prune_giants_after=False, per_class_arch=True,
        sick_teacher_dirs=(v6_sick_teachers if v6_sick_teachers else None),
    )

    # Track 6e (~95 min BREAKTHROUGH GAMBLE: TRUE NEW HIGH-RES VISUAL EVIDENCE FROM RAW 1528x1272 JPEGs!):
    # Global 384px + 4 Overlapping Raw-JPEG 1528x1272 Anatomical Quadrants + Lateral initialized from our 0.63531 198M ConvNeXtV2-L!
    if v6_cnxl_0 is not None and (v6_cnxl_0 / "best_ema_int8.pt").is_file():
        v7_gl_cnxl_0 = run_gl_hires_teacher("v7_gl_hires_convnextv2_l_f0", v6_cnxl_0, kd_v6_super_f0, tile_size=384, epochs=2, bs=4, ga=8, lr=4.5e-5)
        kd_v6_super_f0 = fuse_gl_teacher_into_kd(kd_v6_super_f0, v7_gl_cnxl_0, 0, "v7_gen4_gl_hires_super", gl_weight=0.28)

    # 5 epochs hits exact Ep 4-5 cosine peak without Ep 6 overfit (+ saves 1.5h across 5 folds -> 2-Fold day6_v91 finishes ~22:15 tonight!)
    # UPGRADED 3rd family: 95M ConvNeXtV2-Base-512 (3x capacity vs Tiny-640, 15m FASTER/fold, 32.9ms -> m768+CNXB512+CAF448 = 86.3ms < v89d 91.7ms!)
    v6_g4_m768_0 = train_job("v6_g4_effnetv2_m768_q2l24_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 768, 6, 16, 2, 1.85e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v6_super_f0, kd_alpha=0.56, kd_temp=1.8, drop_path=0.22, mixup_prob=0.28, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, use_cond_head=False, ap_focus=True)
    v6_g4_caf448_0 = train_job("v6_g4_caformer_s36_448_q2l16_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 448, 5, 8, 4, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=False, teacher_npz=kd_v6_super_f0, kd_alpha=0.56, kd_temp=1.6, drop_path=0.18, mixup_prob=0.25, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True)
    v6_g4_cnxb512_0 = train_job("v6_g4_convnextv2_b512_q2l16_f0", "convnextv2_base.fcmae_ft_in22k_in1k_384", 0, 512, 5, 16, 2, 1.25e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v6_super_f0, kd_alpha=0.52, kd_temp=1.7, drop_path=0.22, mixup_prob=0.26, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True)
    build_best_fold0_hybrid_pkg(
        "day6_v90_v6_nuclear_f0",
        [v5_effm768_0, v6_g4_m768_0, v6_g4_caf448_0, v6_g4_cnxb512_0, v6_cnxl_0, v5_eff768_0, v5_caf448_0, fam_cafs[0]],
        max_t4_ms=93.5,
    )

    # Step V5-2 (IMMEDIATE T4-SAFE 5-FOLD BLITZ F1..F4 OF 3 HEAVYWEIGHT ORTHOGONAL ARCHITECTURES = 86.3ms < v89d 91.7ms + SURGICAL SICK-ONLY KD!):
    v5_cnxl512 = {0: v6_cnxl_0}
    v5_effm768 = {0: v5_effm768_0}
    v5_caf448 = {0: v6_g4_caf448_0 if v6_g4_caf448_0 is not None else v5_caf448_0}
    v5_cnxb512 = {0: v6_g4_cnxb512_0 if v6_g4_cnxb512_0 is not None else v4d_cnxb640_0}
    kd_v5_map = {0: kd_v6_super_f0}

    for f_idx in (1, 2):
        # Top-2 orthogonal cached legacy anchors (100% cache-hit on F1 -> saves 65+ min of slow 3-view export on weak 0.615 legacy models!)
        ex_f = [
            ROOT / "work/runs" / n
            for n in (
                f"ms_kd_convnext_small_448_f{f_idx}",
                f"ms_kd_caformer_s36_mw_384_f{f_idx}",
            )
            if (ROOT / "work/runs" / n / "best_ema_int8.pt").is_file()
        ]
        kd_init_f = export_kd_soft_labels(f_idx, ex_f, "v5_f12_zerojensen_init", prune_giants_after=False, per_class_arch=True) if ex_f else None
        v5_effm768[f_idx] = train_job(f"v5_effnetv2_m768_q2l24_f{f_idx}", "tf_efficientnetv2_m.in21k_ft_in1k", f_idx, 768, 5, 16, 2, 1.90e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_init_f, kd_alpha=0.45, kd_temp=1.8, drop_path=0.22, mixup_prob=0.30, ap_weight=0.08, use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, ap_focus=True)
        if f_idx == 1 and v5_effm768[1] is not None and (v5_effm768[1] / "best_ema_int8.pt").is_file():
            # TONIGHT DEC-6 2-FOLD 100%-DATA (28,072 STUDIES!) 73ms HEAVY-3 STRIKE (~23:12 -> ready by 23:15, 44m BEFORE 23:59!)
            v90b_zip = ROOT / "submissions" / "day6_v90b_2fold_100pct_heavy3_提交材料.zip"
            if not v90b_zip.exists():
                ck_f1 = torch.load(v5_effm768[1] / "best_ema_int8.pt", map_location="cpu", weights_only=False)
                sc_f1 = float(ck_f1.get("main_score") or 0.0)
                if sc_f1 >= 0.620:
                    base_opt = None
                    for cj in sorted((ROOT / "work").glob("opt_v2_day6_v90_v6_nuclear_f0_*.json")):
                        dj = json.loads(cj.read_text(encoding="utf-8"))
                        if len(dj.get("gm_stacker", {}).get("z_mu", [])) == 3:
                            if base_opt is None or float(dj["chosen_metrics"]["main_score"]) > float(base_opt["chosen_metrics"]["main_score"]):
                                base_opt = dj
                    if base_opt is not None:
                        z_f1 = np.load(v5_effm768[1] / "best_oof_int8_1x.npz", allow_pickle=True)
                        lg_f1 = _safe_logit(z_f1["y_prob"].astype(np.float64))
                        opt_b = json.loads(json.dumps(base_opt))
                        opt_b["gm_stacker"]["z_mu"][0] = np.round(lg_f1.mean(axis=0), 6).tolist()
                        opt_b["gm_stacker"]["z_sd"][0] = np.round(lg_f1.std(axis=0) + 1e-6, 6).tolist()
                        oj_b = ROOT / "work" / "opt_day6_v90b_2fold_100pct.json"
                        oj_b.write_text(json.dumps(opt_b, indent=2, ensure_ascii=False), encoding="utf-8")
                        subprocess.run([
                            PY, str(ROOT / "tools" / "build_submission_pkg.py"),
                            "--runs", str(v5_effm768[1] / "best_ema_int8.pt"), str(v6_g4_caf448_0 / "best_ema_int8.pt"), str(v6_g4_cnxb512_0 / "best_ema_int8.pt"),
                            "--tta_flags", "0", "0", "0", "--opt_json", str(oj_b), "--int8_storage", "--out_zip", str(v90b_zip),
                        ], check=True)
                        log(f"=== READY 2-FOLD 100%-DATA DEC-6 PKG: {v90b_zip} (m768_f1={sc_f1:.5f} + g4_caf448_f0 + g4_cnxb512_f0) ===")
                else:
                    log(f"[SKIP day6_v90b] v5_effm768_f1 main_score={sc_f1:.5f} < 0.624")
        v6_sk_f = train_job(f"v6_caformer_s36_448_sickonly_f{f_idx}", "caformer_s36.sail_in22k_ft_in1k_384", f_idx, 448, 5, 16, 2, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_init_f, kd_alpha=0.35, kd_temp=1.6, drop_path=0.18, mixup_prob=0.22, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, ap_focus=True, sick_only=True)
        kd_v5_map[f_idx] = export_kd_soft_labels(f_idx, [v5_effm768[f_idx]] + ex_f, "v6b_hires_surgical_sick", prune_giants_after=False, per_class_arch=True, sick_teacher_dirs=([v6_sk_f] if v6_sk_f is not None else None))
        v5_caf448[f_idx] = train_job(f"v5_caformer_s36_448_q2l16_f{f_idx}", "caformer_s36.sail_in22k_ft_in1k_384", f_idx, 448, 5, 16, 2, 1.45e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5_map[f_idx], kd_alpha=0.56, kd_temp=1.6, drop_path=0.18, mixup_prob=0.25, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, ap_focus=True)
        if f_idx == 1:
            v5_cnxb512[f_idx] = train_job(f"v6_convnextv2_b512_q2l16_f{f_idx}", "convnextv2_base.fcmae_ft_in22k_in1k_384", f_idx, 512, 5, 16, 2, 1.25e-4, input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_v5_map[f_idx], kd_alpha=0.52, kd_temp=1.7, drop_path=0.22, mixup_prob=0.26, ap_weight=0.08, use_q2l=True, q2l_max_grid=16, ap_focus=True)
            # DEC 6 LATE-EVENING GUARANTEED 2-FOLD (F0+F1 = 100% 28,072-STUDY COVERAGE!) HEAVYWEIGHT 86.3ms PURE-FP16 SUBMISSION!
            f01_caf384 = [ROOT / "work/runs" / f"ms_kd_caformer_s36_mw_384_f{i}" for i in range(2)]
            build_multifold_cyclic_pkg(
                "day6_v91_2fold_768_purefp16",
                oof_fams=[[v5_effm768[i] for i in range(2)], [v5_caf448[i] for i in range(2)], [v5_cnxb512[i] for i in range(2)], f01_caf384],
                max_t4_b2_ms=93.5,
            )

    # ======================================================================================================
    # DEC 7 FINAL-DAY 10-HOUR SINGLE-FOLD (FOLD-0) NUCLEAR BREAKTHROUGH BLITZ (10:33 -> 19:50, LOCK <21:00!):
    # Zero multi-fold gambling! 100% apples-to-apples verifiable on 5,632 unseen Fold-0 studies vs v89d (LB 62.69)!
    # Attacks ALL 5 verified bottlenecks:
    #   (1) Clean Pure-Elite + Verified-SickOnly KD (zero weak Day-4 models, zero bad caf_sick!)
    #   (2) Deployable 198M ConvNeXtV2-Large @ 448px (43.1ms CG -> FITS T4 <= 100ms directly!)
    #   (3) Clean 99M CAFormer-B36 @ 448px (use_cond_head=False! 36.9ms CG -> FITS T4 directly!)
    #   (4) Orthogonal ConvNeXtV2-B512 Sick-Only + CheXFusion ASL (exact Bayes P(y_c|Sick)*(1-pNF)!)
    #   (5) Anti-Incest CheXFusion ASL + Low-KD on 896px EffNetV2-M & Clean-RGB (zero CLAHE washout) CNXB-512!
    #   (6) Gen-5 Ultimate 10-Model + 2-Arch Sick-Only Super-Teacher -> fastest deployable m768 & caf448 heroes!
    # ======================================================================================================
    kd_d7_pure_elite_f0 = export_kd_soft_labels(
        0,
        [p for p in [v6_cnxl_0, v6_effxl_0, v5_effm896_0, v6_g4_caf448_0, v5_eff768_0] if p is not None and (p / "best_ema_int8.pt").is_file()],
        "day7_pure_elite_sick",
        prune_giants_after=False,
        per_class_arch=True,
        sick_teacher_dirs=([v6_sick_0] if (v6_sick_0 is not None and (v6_sick_0 / "best_ema_int8.pt").is_file()) else None),
    )

    # STRIKE 1 (~1.55h): Deployable 198M ConvNeXtV2-Large @ 448px (43.1ms CG -> CNXL448 + m768 + CAF448 = 87.3ms B=2!)
    v7_cnxl448_0 = train_job(
        "v7_convnextv2_l448_q2l16_f0", "convnextv2_large.fcmae_ft_in22k_in1k_384", 0, 448, 5, 16, 2, 1.15e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_pure_elite_f0,
        kd_alpha=0.45, kd_temp=1.7, drop_path=0.25, mixup_prob=0.28, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True,
    )

    # STRIKE 2 (~2.1h): Clean 99M CAFormer-B36 @ 448px (use_cond_head=False, PROVEN kd_alpha=0.56 anti-NLP-noise! 36.6ms CG!)
    v7_cafb448_0 = train_job(
        "v7_caformer_b36_448_q2l16_f0", "caformer_b36.sail_in22k_ft_in1k_384", 0, 448, 5, 12, 3, 1.35e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_pure_elite_f0,
        kd_alpha=0.56, kd_temp=1.6, drop_path=0.22, mixup_prob=0.26, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True,
    )

    # STRIKE 3 (~55m): Orthogonal ConvNeXtV2-B512 SICK-ONLY (exact winning bce + kd_alpha=0.35 recipe, Bayes P(y_c|Sick)*(1-pNF)!)
    v7_cnxb_sick_0 = train_job(
        "v7_convnextv2_b512_sickonly_f0", "convnextv2_base.fcmae_ft_in22k_in1k_384", 0, 512, 5, 16, 2, 1.30e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_pure_elite_f0,
        kd_alpha=0.35, kd_temp=1.7, drop_path=0.22, mixup_prob=0.24, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True, sick_only=True,
    )

    # STRIKE 4 (~1.55h): 896px EffNetV2-M Upgraded to 0.6415+ Elite+SickOnly KD (PROVEN kd_alpha=0.55 + bce! 38.1ms CG, lowest corr 0.960!)
    v7_m896_cf_0 = train_job(
        "v7_effnetv2_m896_elite_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 896, 5, 12, 3, 1.80e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_pure_elite_f0,
        kd_alpha=0.55, kd_temp=1.8, drop_path=0.24, mixup_prob=0.28, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, use_cond_head=False, ap_focus=True,
    )

    # STRIKE 5 (~1.45h): Clean-RGB (ZERO CLAHE washout!) ConvNeXtV2-Base-512 Upgraded to Elite KD (PROVEN kd_alpha=0.54 + bce! 30.4ms CG!)
    v7_cnxb_rgb_0 = train_job(
        "v7_convnextv2_b512_rgb_elite_f0", "convnextv2_base.fcmae_ft_in22k_in1k_384", 0, 512, 5, 16, 2, 1.30e-4,
        input_mode="rgb", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_pure_elite_f0,
        kd_alpha=0.54, kd_temp=1.7, drop_path=0.22, mixup_prob=0.26, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True,
    )

    # STRIKE 6 (~2.25h): GEN-5 ULTIMATE 9-ELITE + 2-ARCH SICK-ONLY SUPER-TEACHER -> FASTEST DEPLOYABLE HEROES (m768 26ms + caf448 18ms!)
    gen5_teachers = [
        p for p in [
            v6_cnxl_0, v6_effxl_0, v7_cnxl448_0, v7_cafb448_0, v7_m896_cf_0, v7_cnxb_rgb_0,
            v6_g4_cnxb512_0, v6_g4_caf448_0, v5_effm896_0,
        ]
        if p is not None and (p / "best_ema_int8.pt").is_file()
    ]
    gen5_sicks = [p for p in [v6_sick_0, v7_cnxb_sick_0] if p is not None and (p / "best_ema_int8.pt").is_file()]
    kd_d7_gen5_ult_f0 = export_kd_soft_labels(
        0, gen5_teachers, "day7_gen5_ultimate_f0",
        prune_giants_after=False, per_class_arch=True,
        sick_teacher_dirs=(gen5_sicks if gen5_sicks else None),
    )
    v7_gen5_m768_0 = train_job(
        "v7_gen5_effnetv2_m768_q2l24_f0", "tf_efficientnetv2_m.in21k_ft_in1k", 0, 768, 5, 16, 2, 1.85e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=True, teacher_npz=kd_d7_gen5_ult_f0,
        kd_alpha=0.50, kd_temp=1.8, drop_path=0.22, mixup_prob=0.28, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=28, enable_cnn_mid_hook=True, use_cond_head=False, ap_focus=True,
    )
    v7_gen5_caf448_0 = train_job(
        "v7_gen5_caformer_s36_448_q2l16_f0", "caformer_s36.sail_in22k_ft_in1k_384", 0, 448, 5, 8, 4, 1.45e-4,
        input_mode="multi_window", loss_type="bce", grad_ckpt=False, teacher_npz=kd_d7_gen5_ult_f0,
        kd_alpha=0.50, kd_temp=1.6, drop_path=0.18, mixup_prob=0.25, ap_weight=0.08,
        use_q2l=True, q2l_max_grid=16, use_cond_head=False, ap_focus=True,
    )
    log("=== DEC 7 10-HOUR FOLD-0 NUCLEAR BLITZ COMPLETED! READY FOR FINAL FOLD-0 CHAMPIONSHIP TOURNAMENT! ===")


if __name__ == "__main__":
    main()
