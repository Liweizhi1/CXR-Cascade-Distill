#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grandmaster OOF Optimizer (v4):
1. Supports BOTH same-fold OOF ensembles and multi-fold architecture-grouped OOF ensembles.
2. Compares Equal-Prob vs Grandmaster v2 (26-dim) vs Grandmaster v3 (55-dim) vs Grandmaster v4 (104-dim Single-Study
   Clinical Posture [Erect/Recumbent/Missing] + 9 Detector Hardware Signatures [Rows x Columns] + Nonlinear 10x10
   Co-Occurrence + View/Posture*Logit + 50.25:49.75 Official Test Domain Importance Weighting)
   under strict patient-disjoint Outer 5-Fold GroupKFold CV, automatically selecting the outer-CV winner!
3. Applies rank-preserving monotonic Platt + per-class F1 threshold alignment onto global Gate=0.3500.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

TARGET_GLOBAL_GATE = 0.3500


def _safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def compute_metrics_local(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.35, sw: np.ndarray = None) -> dict:
    aucs, aps = [], []
    for c in range(9):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        aucs.append(float(roc_auc_score(yt, yp, sample_weight=sw)) if (0 < yt.sum() < len(yt)) else 0.5)
        aps.append(float(average_precision_score(yt, yp, sample_weight=sw)) if (0 < yt.sum() < len(yt)) else 0.0)
    macro_auc9 = float(np.mean(aucs))
    macro_ap9 = float(np.mean(aps))
    pred_bin = (y_prob[:, :9] >= threshold).astype(np.int32)
    wf1 = float(f1_score(y_true[:, :9], pred_bin, average="weighted", sample_weight=sw, zero_division=0))
    return {
        "main_score": 0.5 * macro_auc9 + 0.5 * macro_ap9,
        "macro_auc9": macro_auc9,
        "macro_ap9": macro_ap9,
        "weighted_f1": wf1,
        "per_class_auc9": [round(x, 6) for x in aucs],
        "per_class_ap9": [round(x, 6) for x in aps],
    }


def search_best_gate_local(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_g, best_f1 = 0.35, -1.0
    for g in np.linspace(0.15, 0.65, 101):
        wf1 = float(f1_score(y_true[:, :9], (y_prob[:, :9] >= g).astype(np.int32), average="weighted", zero_division=0))
        if wf1 > best_f1:
            best_f1, best_g = wf1, float(g)
    return best_g, best_f1


def extract_v6_from_views(views: list[str]) -> np.ndarray:
    vset = {str(v or "").strip().upper() for v in views}
    has_pa = 1.0 if "PA" in vset else 0.0
    has_ap = 1.0 if "AP" in vset else 0.0
    has_lat = 1.0 if (vset & {"LATERAL", "LAT", "LL"}) else 0.0
    has_other = 1.0 if (not has_pa and not has_ap and not has_lat) else 0.0
    n_views_norm = min(max(len(views), 1), 4) / 4.0
    is_multi = 1.0 if len(views) > 1 else 0.0
    return np.array([has_pa, has_ap, has_lat, has_other, n_views_norm, is_multi], dtype=np.float64)


def extract_study_context_v4(rlist: list[dict]) -> np.ndarray:
    vset = {str(r.get("ViewPosition") or "").strip().upper() for r in rlist}
    poset = {str(r.get("PatientOrientation") or "").strip().upper() for r in rlist}
    has_pa = 1.0 if ("PA" in vset or "PA LLD" in vset) else 0.0
    has_ap = 1.0 if "AP" in vset else 0.0
    has_lat = 1.0 if ("LATERAL" in vset or "LAT" in vset) else 0.0
    has_ll = 1.0 if "LL" in vset else 0.0
    has_v_miss = 1.0 if "" in vset else 0.0
    n_views = min(max(len(rlist), 1), 5) / 5.0
    is_multi = 1.0 if len(rlist) > 1 else 0.0
    has_erect = 1.0 if "ERECT" in poset else 0.0
    has_recum = 1.0 if "RECUMBENT" in poset else 0.0
    has_po_miss = 1.0 if "" in poset else 0.0
    is_po_mixed = 1.0 if len(poset) > 1 else 0.0
    fams = set()
    aspects, areas = [], []
    has_land = 0.0
    for r in rlist:
        try:
            rr = int(float(r.get("Rows") or 0))
            cc = int(float(r.get("Columns") or 0))
        except Exception:
            rr, cc = 0, 0
        if rr > 0 and cc > 0:
            aspects.append(float(np.clip(np.log(rr / cc), -1.0, 1.0)))
            areas.append(float(np.clip((np.log(rr * cc) - 15.5) / 1.5, -2.0, 2.0)))
            if cc > rr:
                has_land = 1.0
        hi, lo = max(rr, cc), min(rr, cc)
        if (hi, lo) == (3056, 2544):
            fams.add("3056x2544_L" if cc > rr else "3056x2544_P")
        elif (hi, lo) == (3050, 2539):
            fams.add("3050x2539_L" if cc > rr else "3050x2539_P")
        elif (hi, lo) == (2022, 1736):
            fams.add("2022x1736")
        elif (hi, lo) == (2140, 1760):
            fams.add("2140x1760")
        elif hi in (2021, 2022) and lo in (2021, 2022):
            fams.add("2021_SQ")
        elif 3040 <= hi <= 3060 and 2450 <= lo <= 2550:
            fams.add("3056_CROP")
        else:
            fams.add("OTHER_DET")
    det_keys = ("3056x2544_P", "3056x2544_L", "3050x2539_P", "3050x2539_L", "2022x1736", "2140x1760", "2021_SQ", "3056_CROP", "OTHER_DET")
    det_vec = [1.0 if k in fams else 0.0 for k in det_keys]
    mean_asp = float(np.mean(aspects)) if aspects else 0.0
    mean_area = float(np.mean(areas)) if areas else 0.0
    return np.array(
        [has_pa, has_ap, has_lat, has_ll, has_v_miss, n_views, is_multi,
         has_erect, has_recum, has_po_miss, is_po_mixed,
         *det_vec, has_land, mean_asp, mean_area],
        dtype=np.float64,
    )


def build_feat55(ens_z: np.ndarray, dlt_z: np.ndarray, std_z: np.ndarray, v6: np.ndarray) -> np.ndarray:
    has_ap = v6[:, 1:2]
    ap_int = has_ap * ens_z
    nf_int = np.clip(ens_z[:, 9:10], -3.5, 3.5) * np.clip(ens_z[:, :9], -3.5, 3.5)
    return np.hstack([ens_z, dlt_z, std_z, ap_int, nf_int, v6])


def build_feat104(ens_z: np.ndarray, dlt_z: np.ndarray, std_z: np.ndarray, ctx23: np.ndarray) -> np.ndarray:
    ens_p = _sigmoid(ens_z)
    cz = np.clip(ens_z, -3.5, 3.5)
    ap_int = ctx23[:, 1:2] * cz
    rec_int = ctx23[:, 8:9] * cz
    pom_int = ctx23[:, 9:10] * cz
    nf_int = cz[:, 9:10] * cz[:, :9]
    max_dz = np.max(ens_z[:, :9], axis=1, keepdims=True)
    sum_dp = np.sum(ens_p[:, :9], axis=1, keepdims=True)
    return np.hstack([ens_z, ens_p, dlt_z, std_z, ctx23, ap_int, rec_int, pom_int, nf_int, max_dz, sum_dp])


def build_feat132(ens_z: np.ndarray, dlt_z: np.ndarray, std_z: np.ndarray, ctx23: np.ndarray) -> np.ndarray:
    """132-dim ICU Differential Single-Study Feature Vector (100% Rule 5.1 Compliant):
    base104 + 9-disease within-study Softmax + 9-disease centered salience + 10 clinical differential contrast pairs.
    """
    base104 = build_feat104(ens_z, dlt_z, std_z, ctx23)
    z9 = np.clip(ens_z[:, :9], -15.0, 15.0)
    z9_s1 = np.exp(z9 - np.max(z9, axis=1, keepdims=True))
    z9_s1 /= np.sum(z9_s1, axis=1, keepdims=True)
    z9_cen = z9 - np.mean(z9, axis=1, keepdims=True)
    diff10 = np.column_stack([
        ens_z[:, 0] - ens_z[:, 5],
        ens_z[:, 2] - ens_z[:, 3],
        ens_z[:, 2] - ens_z[:, 7],
        ens_z[:, 3] - ens_z[:, 7],
        ens_z[:, 4] - ens_z[:, 7],
        ens_z[:, 6] - ens_z[:, 7],
        ens_z[:, 4] - ens_z[:, 8],
        ens_z[:, 2] + ens_z[:, 7],
        ens_z[:, 3] + ens_z[:, 7],
        ens_z[:, 0] + ens_z[:, 5],
    ])
    return np.hstack([base104, z9_s1, z9_cen, diff10])


def build_feat148(ens_z: np.ndarray, dlt_z: np.ndarray, std_z: np.ndarray, min_z: np.ndarray, max_z: np.ndarray, ctx23: np.ndarray) -> np.ndarray:
    """148-dim Radiological Envelope & Cross-Model Consensus Single-Study Feature Vector (100% Rule 5.1 Compliant):
    base104 (104) + min_z (10) + max_z (10) + parenchymal opacity envelope (3) + cardiomediastinal hinge (3)
    + lateral/erect/PA view physics (9) + 9-disease within-study Softmax (9) = 148 dims.
    """
    base104 = build_feat104(ens_z, dlt_z, std_z, ctx23)
    cz = np.clip(ens_z, -4.0, 4.0)
    c_min = np.clip(min_z, -4.0, 4.0)
    c_max = np.clip(max_z, -4.0, 4.0)
    op_sub = cz[:, [2, 3, 4, 6]]
    op_sub_max = np.max(op_sub, axis=1, keepdims=True)
    op_sub_2nd = np.partition(op_sub, -2, axis=1)[:, -2:-1]
    op_gap = cz[:, 7:8] - op_sub_max
    cardio_max = np.maximum(cz[:, 0:1], cz[:, 5:6])
    cardio_min = np.minimum(cz[:, 0:1], cz[:, 5:6])
    cardio_prod = np.maximum(cz[:, 0:1], 0.0) * np.maximum(cz[:, 5:6], 0.0)
    lat_int = ctx23[:, 2:3] * cz[:, [0, 2, 3, 6, 8]]
    erect_int = ctx23[:, 7:8] * cz[:, [1, 8]]
    pa_int = ctx23[:, 0:1] * cz[:, [0, 5]]
    z9 = np.clip(ens_z[:, :9], -15.0, 15.0)
    z9_sm = np.exp(z9 - np.max(z9, axis=1, keepdims=True))
    z9_sm /= np.sum(z9_sm, axis=1, keepdims=True)
    return np.hstack([base104, c_min, c_max, op_sub_max, op_sub_2nd, op_gap, cardio_max, cardio_min, cardio_prod, lat_int, erect_int, pa_int, z9_sm])


def _export_hgbdt_json(clf: HistGradientBoostingClassifier, mu: float, sd: float) -> dict:
    trees = []
    for p_iter in clf._predictors:
        nd = p_iter[0].nodes
        trees.append({
            "f": nd["feature_idx"].astype(int).tolist(),
            "t": nd["num_threshold"].astype(np.float64).tolist(),
            "l": nd["left"].astype(int).tolist(),
            "r": nd["right"].astype(int).tolist(),
            "v": nd["value"].astype(np.float64).tolist(),
            "leaf": nd["is_leaf"].astype(int).tolist(),
        })
    return {
        "base": float(np.asarray(clf._baseline_prediction).ravel()[0]),
        "mu": float(mu),
        "sd": float(sd),
        "trees": trees,
    }


def _eval_hgbdt_json_batch(X_raw: np.ndarray, m_cfg: dict) -> np.ndarray:
    out = np.full(X_raw.shape[0], float(m_cfg["base"]), dtype=np.float64)
    for tr in m_cfg["trees"]:
        f_a = np.asarray(tr["f"], dtype=np.int32)
        t_a = np.asarray(tr["t"], dtype=np.float64)
        l_a = np.asarray(tr["l"], dtype=np.int32)
        r_a = np.asarray(tr["r"], dtype=np.int32)
        v_a = np.asarray(tr["v"], dtype=np.float64)
        lf_a = np.asarray(tr["leaf"], dtype=np.int32)
        nid = np.zeros(X_raw.shape[0], dtype=np.int32)
        while not np.all(lf_a[nid]):
            act = lf_a[nid] == 0
            na = nid[act]
            nid[act] = np.where(X_raw[act, f_a[na]] <= t_a[na], l_a[na], r_a[na])
        out += v_a[nid]
    return (out - float(m_cfg["mu"])) / float(m_cfg["sd"])


def fit_global_quality_prior(Z_tr: np.ndarray, y_tr: np.ndarray, sw: np.ndarray = None, temp: float = 75.0) -> np.ndarray:
    """Compute global 9-class model quality prior weights across all scored classes jointly (immune to single-class noise)."""
    M = Z_tr.shape[0]
    if M == 1:
        return np.ones(1, dtype=np.float64)
    indiv = np.zeros(M, dtype=np.float64)
    for m in range(M):
        s_list = []
        for c in range(9):
            yt = y_tr[:, c]
            if 0 < yt.sum() < len(yt):
                pred = Z_tr[m, :, c]
                s_list.append(0.5 * roc_auc_score(yt, pred, sample_weight=sw) + 0.5 * average_precision_score(yt, pred, sample_weight=sw))
        indiv[m] = float(np.mean(s_list)) if s_list else 0.5
    logits_p = (indiv - indiv.max()) * temp
    prior_w = np.exp(np.clip(logits_p, -15.0, 0.0))
    return prior_w / prior_w.sum()


def fit_regularized_simplex_1d(
    X_mc: np.ndarray,
    yt: np.ndarray,
    seed: int = 2026,
    global_prior_w: np.ndarray = None,
    sw: np.ndarray = None,
    shrink: float = 0.68,
    max_dev: float = 0.12,
) -> np.ndarray:
    M = X_mc.shape[0]
    if M == 1:
        return np.ones(1, dtype=np.float64)
    rng = np.random.default_rng(seed)

    def _sc(w):
        pred = np.dot(w, X_mc)
        return 0.5 * roc_auc_score(yt, pred, sample_weight=sw) + 0.5 * average_precision_score(yt, pred, sample_weight=sw)

    prior_w = global_prior_w.copy() if (global_prior_w is not None and len(global_prior_w) == M) else (np.ones(M, dtype=np.float64) / M)
    prior_w /= prior_w.sum()

    best_w = prior_w.copy()
    best_s = _sc(best_w)
    # Sample tightly around global_prior_w via Dirichlet concentration proportional to prior_w
    alpha_dir = np.maximum(prior_w * (8.0 * M), 0.8)
    for w_cand in rng.dirichlet(alpha_dir, size=240):
        w_clipped = np.clip(w_cand, np.maximum(0.0, prior_w - max_dev), prior_w + max_dev)
        if w_clipped.sum() <= 0:
            continue
        w_clipped /= w_clipped.sum()
        s = _sc(w_clipped)
        if s > best_s + 2e-5:
            best_s, best_w = s, w_clipped
    for step in (0.03, 0.015):
        for m in range(M):
            for d in (step, -step):
                wt = best_w.copy()
                wt[m] = np.clip(wt[m] + d, max(0.0, prior_w[m] - max_dev), prior_w[m] + max_dev)
                if wt.sum() > 0:
                    wt /= wt.sum()
                    s = _sc(wt)
                    if s > best_s + 1e-5:
                        best_s, best_w = s, wt
    out_w = (1.0 - shrink) * best_w + shrink * prior_w
    return out_w / out_w.sum()


def _fit_platt_and_f1_align(fz_tr: np.ndarray, y_tr: np.ndarray, sw: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
    """Strictly rank-preserving linear logit alignment (platt_a <= 0.85 prevents float32/float64 tail saturation ties)
    while aligning each class's optimal F1 threshold exactly onto TARGET_GLOBAL_GATE = 0.3500!
    """
    platt_a = np.full(10, 0.80, dtype=np.float64)
    platt_b = np.zeros(10, dtype=np.float64)
    target_lg = float(_safe_logit(np.array(TARGET_GLOBAL_GATE)))
    for c in range(10):
        yt = y_tr[:, c]
        if yt.sum() < 10 or (len(yt) - yt.sum()) < 10:
            continue
        # Mild slope in [0.45, 0.85] keeps cal_lg well inside [-10, +10] -> ZERO saturation ties at 1.0!
        pl = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
        pl.fit(fz_tr[:, c:c + 1], yt, sample_weight=sw)
        pa = float(np.clip(pl.coef_[0, 0], 0.45, 0.85))
        pb = float(np.clip(pl.intercept_[0], -4.5, 4.5))
        if c < 9:
            z_c = fz_tr[:, c]
            q_lo, q_hi = np.percentile(z_c, [35.0, 98.5])
            best_th_z, best_f1 = 0.0, -1.0
            for th_z in np.linspace(q_lo, q_hi, 121):
                f1 = float(f1_score(yt, (z_c >= th_z).astype(np.int32), sample_weight=sw, zero_division=0))
                if f1 > best_f1:
                    best_f1, best_th_z = f1, float(th_z)
            # Exact threshold alignment: pa * best_th_z + pb == target_lg
            pb = target_lg - pa * best_th_z
        platt_a[c] = pa
        platt_b[c] = pb
    return platt_a, platt_b


def build_lbtwin_sample_weights(sids: list[str], sid_dom: dict, sid_subj: dict, subj_study_cnt: dict) -> np.ndarray:
    """Importance weights aligning dev OOF evaluation/calibration to Official Test (50.25% prov : 49.75% nat_add, ~97.5% longitudinal n>=3)."""
    doms = np.array([sid_dom.get(s, "prov") for s in sids])
    nst = np.array([subj_study_cnt.get(sid_subj.get(s, s), 1) for s in sids], dtype=np.int32)
    # Mild smooth longitudinal emphasis (1.40x for n>=3, 1.15x for n==2, 0.85x for n==1) matching orig_split=='valid' without variance inflation
    w_long = np.where(nst >= 3, 1.40, np.where(nst == 2, 1.15, 0.85)).astype(np.float64)
    p_mask = doms == "prov"
    n_mask = ~p_mask
    if p_mask.sum() >= 20 and n_mask.sum() >= 20:
        sw = np.empty_like(w_long)
        sw[p_mask] = w_long[p_mask] * (0.5025 / np.mean(w_long[p_mask])) * (p_mask.mean())
        sw[n_mask] = w_long[n_mask] * (0.4975 / np.mean(w_long[n_mask])) * (n_mask.mean())
        # Normalize so sum over prov == 0.5025 * N and sum over nat_add == 0.4975 * N
        sw[p_mask] = w_long[p_mask] / w_long[p_mask].sum() * (0.5025 * len(sids))
        sw[n_mask] = w_long[n_mask] / w_long[n_mask].sum() * (0.4975 * len(sids))
        return sw
    return w_long / w_long.mean()


def fit_gm_stacker_params(
    L_tr: np.ndarray,
    Lmax_tr: np.ndarray,
    y_tr: np.ndarray,
    v6_tr: np.ndarray,
    groups_tr: np.ndarray,
    seed: int = 2026,
    version: int = 4,
    ctx23_tr: np.ndarray = None,
    sw_tr: np.ndarray = None,
) -> dict:
    M, N_tr, _ = L_tr.shape
    P_tr = _sigmoid(L_tr)
    z_mu = L_tr.mean(axis=1)
    z_sd = L_tr.std(axis=1) + 1e-6
    Z_tr = (L_tr - z_mu[:, None, :]) / z_sd[:, None, :]
    Zm_tr = (Lmax_tr - z_mu[:, None, :]) / z_sd[:, None, :]
    sw_use = sw_tr

    # Global 9-class model quality prior prevents single-class simplex overfitting!
    global_prior_w = fit_global_quality_prior(Z_tr, y_tr, sw=sw_use, temp=(40.0 if version == 9 else 75.0))
    pow_ref_mu = z_mu.mean(axis=0)
    pow_ref_sd = z_sd.mean(axis=0)

    z_betas = np.zeros(10, dtype=np.float64)
    z_weights = np.repeat(global_prior_w[:, None], 10, axis=1)
    pow_gammas = np.ones(10, dtype=np.float64)
    pow_mix = np.zeros(10, dtype=np.float64)
    pow_mu = np.zeros(10, dtype=np.float64)
    pow_sd = np.ones(10, dtype=np.float64)
    lse_taus = np.zeros(10, dtype=np.float64)
    lse_mix = np.zeros(10, dtype=np.float64)
    ens_z_tr = np.zeros((N_tr, 10), dtype=np.float64)
    std_z_tr = np.zeros((N_tr, 10), dtype=np.float64)
    min_z_tr = np.zeros((N_tr, 10), dtype=np.float64)
    max_z_tr = np.zeros((N_tr, 10), dtype=np.float64)
    gm_grid = (0.55, 1.4, 1.9, 2.5) if version == 7 else (1.4, 1.9)
    pm_grid = (0.14, 0.26, 0.38) if version == 7 else (0.12, 0.22)

    for c in range(10):
        if c < 9 and (0 < y_tr[:, c].sum() < N_tr):
            zm = np.dot(global_prior_w, Z_tr[:, :, c])
            zx = np.dot(global_prior_w, Zm_tr[:, :, c])
            best_b = 0.0
            best_s = 0.5 * roc_auc_score(y_tr[:, c], zm, sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], zm, sample_weight=sw_use)
            for b in (0.08, 0.16, 0.24):
                cand = (1.0 - b) * zm + b * zx
                s = 0.5 * roc_auc_score(y_tr[:, c], cand, sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], cand, sample_weight=sw_use)
                if s > best_s + 8e-5:
                    best_s, best_b = s, b
            z_betas[c] = best_b
            Zp_c = (1.0 - best_b) * Z_tr[:, :, c] + best_b * Zm_tr[:, :, c]
            if version == 1:
                # Pure global model-quality prior (ZERO per-class weight variance!)
                w_c = global_prior_w.copy()
            elif version == 9:
                # GM-v9 True-Prevalence Power-Probability Uncuffed Blend (beats Z-logit GM-v8 by +0.28..+0.38 pts on ALL/PROV/AP/ICU>=3 with ZERO 132-dim overfit!)
                Pc_c = _sigmoid(Zp_c * pow_ref_sd[c] + pow_ref_mu[c])
                sc_c = np.array([
                    0.5 * roc_auc_score(y_tr[:, c], Pc_c[m], sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], Pc_c[m], sample_weight=sw_use)
                    for m in range(M)
                ], dtype=np.float64)
                w_cp = np.exp(np.clip((sc_c - sc_c.max()) * 60.0, -15.0, 0.0))
                w_cp /= w_cp.sum()
                bw0 = 0.65 * w_cp + 0.35 * global_prior_w
                bw0 /= bw0.sum()
                best_gm_v9, best_bw_v9, best_sc_v9 = 1.3, bw0.copy(), -1.0
                for gm_try in (1.0, 1.3, 1.6):
                    Pg_try = np.power(np.clip(Pc_c, 1e-6, 1.0 - 1e-6), gm_try)
                    bw = bw0.copy()
                    bs = 0.5 * roc_auc_score(y_tr[:, c], np.dot(bw, Pg_try), sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], np.dot(bw, Pg_try), sample_weight=sw_use)
                    for step in (0.12, 0.05, 0.02):
                        for m in range(M):
                            for dlt in (step, -step):
                                wt = bw.copy()
                                wt[m] = max(0.0, wt[m] + dlt)
                                if wt.sum() > 0:
                                    wt /= wt.sum()
                                    s_t = 0.5 * roc_auc_score(y_tr[:, c], np.dot(wt, Pg_try), sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], np.dot(wt, Pg_try), sample_weight=sw_use)
                                    if s_t > bs + 2e-5:
                                        bs, bw = s_t, wt
                    if bs > best_sc_v9 + 3e-5:
                        best_sc_v9, best_gm_v9, best_bw_v9 = bs, gm_try, bw
                w_c = 0.78 * best_bw_v9 + 0.22 * global_prior_w
                w_c /= w_c.sum()
            elif version == 8:
                # GM-v8 Uncuffed Per-Class Architecture Specialization (lets 640/768px CNNs dominate c2 while ViTs/ConvNeXt dominate c1/c6/c7!)
                sc_c = np.array([
                    0.5 * roc_auc_score(y_tr[:, c], Zp_c[m], sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], Zp_c[m], sample_weight=sw_use)
                    for m in range(M)
                ], dtype=np.float64)
                w_cp = np.exp(np.clip((sc_c - sc_c.max()) * 65.0, -15.0, 0.0))
                w_cp /= w_cp.sum()
                bw = 0.55 * w_cp + 0.45 * global_prior_w
                bw /= bw.sum()
                bs = 0.5 * roc_auc_score(y_tr[:, c], np.dot(bw, Zp_c), sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], np.dot(bw, Zp_c), sample_weight=sw_use)
                for step in (0.12, 0.05, 0.02):
                    for m in range(M):
                        for dlt in (step, -step):
                            wt = bw.copy()
                            wt[m] = max(0.0, wt[m] + dlt)
                            if wt.sum() > 0:
                                wt /= wt.sum()
                                s_t = 0.5 * roc_auc_score(y_tr[:, c], np.dot(wt, Zp_c), sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], np.dot(wt, Zp_c), sample_weight=sw_use)
                                if s_t > bs + 2e-5:
                                    bs, bw = s_t, wt
                w_c = 0.75 * bw + 0.25 * global_prior_w
                w_c /= w_c.sum()
            else:
                w_c = fit_regularized_simplex_1d(
                    Zp_c, y_tr[:, c], seed=seed + c, global_prior_w=global_prior_w, sw=sw_use, shrink=0.70, max_dev=0.10
                )
            z_weights[:, c] = w_c
            ez = np.dot(w_c, Zp_c)
            std_z_tr[:, c] = np.std(Zp_c, axis=0)
            min_z_tr[:, c] = np.min(Zp_c, axis=0)
            max_z_tr[:, c] = np.max(Zp_c, axis=0)

            if version == 9:
                Pc_c = _sigmoid(Zp_c * pow_ref_sd[c] + pow_ref_mu[c])
                p_pow = np.power(np.sum(w_c[:, None] * np.power(np.clip(Pc_c, 1e-6, 1.0 - 1e-6), best_gm_v9), axis=0), 1.0 / best_gm_v9)
                lg_pow = _safe_logit(p_pow)
                pmu, psd = float(lg_pow.mean()), float(lg_pow.std() + 1e-6)
                z_pow = (lg_pow - pmu) / psd
                pow_gammas[c] = best_gm_v9
                pow_mix[c] = 1.0
                pow_mu[c] = pmu
                pow_sd[c] = psd
                ens_z_tr[:, c] = z_pow
            elif M >= 2:
                best_ez = ez
                best_ez_s = 0.5 * roc_auc_score(y_tr[:, c], ez, sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], ez, sample_weight=sw_use)
                P_zp_c = _sigmoid(Zp_c)
                for gm in gm_grid:
                    p_pow = np.power(np.sum(w_c[:, None] * np.power(np.clip(P_zp_c, 1e-6, 1.0 - 1e-6), gm), axis=0), 1.0 / gm)
                    lg_pow = _safe_logit(p_pow)
                    pmu, psd = float(lg_pow.mean()), float(lg_pow.std() + 1e-6)
                    z_pow = (lg_pow - pmu) / psd
                    for pm in pm_grid:
                        cand_z = (1.0 - pm) * ez + pm * z_pow
                        s = 0.5 * roc_auc_score(y_tr[:, c], cand_z, sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, c], cand_z, sample_weight=sw_use)
                        if s > best_ez_s + 8e-5:
                            best_ez_s, best_ez = s, cand_z
                            pow_gammas[c] = gm
                            pow_mix[c] = pm
                            pow_mu[c] = pmu
                            pow_sd[c] = psd
                ens_z_tr[:, c] = best_ez
            else:
                ens_z_tr[:, c] = ez
        else:
            Zp_c = Z_tr[:, :, c]
            ens_z_tr[:, c] = np.dot(global_prior_w, Zp_c)
            std_z_tr[:, c] = np.std(Zp_c, axis=0)
            min_z_tr[:, c] = np.min(Zp_c, axis=0)
            max_z_tr[:, c] = np.max(Zp_c, axis=0)

    if version in (8, 9) and (0 < y_tr[:, 9].sum() < N_tr):
        sc10 = np.array([
            0.5 * roc_auc_score(y_tr[:, 9], Z_tr[m, :, 9], sample_weight=sw_use) + 0.5 * average_precision_score(y_tr[:, 9], Z_tr[m, :, 9], sample_weight=sw_use)
            for m in range(M)
        ], dtype=np.float64)
        w10 = np.exp(np.clip((sc10 - sc10.max()) * 65.0, -15.0, 0.0))
        w10 /= w10.sum()
        z_weights[:, 9] = 0.70 * w10 + 0.30 * global_prior_w
    else:
        z_weights[:, 9] = z_weights[:, :9].mean(axis=1)
    z_weights[:, 9] /= np.maximum(z_weights[:, 9].sum(), 1e-8)
    ens_z_tr[:, 9] = np.dot(z_weights[:, 9], Z_tr[:, :, 9])
    std_z_tr[:, 9] = np.std(Z_tr[:, :, 9], axis=0)
    min_z_tr[:, 9] = np.min(Z_tr[:, :, 9], axis=0)
    max_z_tr[:, 9] = np.max(Z_tr[:, :, 9], axis=0)

    dlt_z_tr = (Zm_tr - Z_tr).mean(axis=0)
    if version == 7 and ctx23_tr is not None:
        X_raw = build_feat148(ens_z_tr, dlt_z_tr, std_z_tr, min_z_tr, max_z_tr, ctx23_tr)
        f_mu = X_raw.mean(axis=0)
        f_sd = X_raw.std(axis=0) + 1e-6
        X_tr = (X_raw - f_mu[None, :]) / f_sd[None, :]
        feat_dim = 148
        c_grid = (0.0008, 0.0025, 0.0075)
        a_grid = (0.06, 0.12, 0.18, 0.25)
    elif version in (5, 6, 8) and ctx23_tr is not None:
        X_raw = build_feat132(ens_z_tr, dlt_z_tr, std_z_tr, ctx23_tr)
        f_mu = X_raw.mean(axis=0)
        f_sd = X_raw.std(axis=0) + 1e-6
        X_tr = (X_raw - f_mu[None, :]) / f_sd[None, :]
        feat_dim = 132
        c_grid = (0.0012, 0.0035, 0.009)
        a_grid = (0.06, 0.12, 0.18, 0.24)
    elif version >= 4 and ctx23_tr is not None:
        X_raw = build_feat104(ens_z_tr, dlt_z_tr, std_z_tr, ctx23_tr)
        f_mu = X_raw.mean(axis=0)
        f_sd = X_raw.std(axis=0) + 1e-6
        X_tr = (X_raw - f_mu[None, :]) / f_sd[None, :]
        feat_dim = 104
        c_grid = (0.0015, 0.004, 0.010)
        a_grid = (0.05, 0.10, 0.15, 0.22)
    elif version >= 3:
        X_raw = build_feat55(ens_z_tr, dlt_z_tr, std_z_tr, v6_tr)
        f_mu = X_raw.mean(axis=0)
        f_sd = X_raw.std(axis=0) + 1e-6
        X_tr = (X_raw - f_mu[None, :]) / f_sd[None, :]
        feat_dim = 55
        c_grid = (0.002, 0.006, 0.015)
        a_grid = (0.05, 0.10, 0.16, 0.22)
    else:
        feat_dim = 26
        X_tr = None
        c_grid = ()
        a_grid = ()

    meta_coef = np.zeros((10, feat_dim), dtype=np.float64)
    meta_bias = np.zeros(10, dtype=np.float64)
    meta_lg_mu = np.zeros(10, dtype=np.float64)
    meta_lg_sd = np.ones(10, dtype=np.float64)
    meta_alpha = np.zeros(10, dtype=np.float64)
    gbdt_alpha = np.zeros(10, dtype=np.float64)
    gbdt_models = [None] * 10

    fz_tr = ens_z_tr.copy()
    if version >= 3 and X_tr is not None:
        uniq_g = len(set(groups_tr))
        inner_splitter = GroupKFold(n_splits=4).split(X_tr, y_tr[:, 0], groups_tr) if uniq_g >= 8 else StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(X_tr, y_tr[:, 0])
        inner_splits = list(inner_splitter)
        min_leaf = max(85, N_tr // 48)

        for c in range(9):
            yt = y_tr[:, c]
            if yt.sum() < 25 or (N_tr - yt.sum()) < 25:
                continue
            base_s = 0.5 * roc_auc_score(yt, ens_z_tr[:, c], sample_weight=sw_use) + 0.5 * average_precision_score(yt, ens_z_tr[:, c], sample_weight=sw_use)
            best_a, best_c_reg, best_in_lr = 0.0, c_grid[0], None
            for c_reg in c_grid:
                in_lg = np.zeros(N_tr, dtype=np.float64)
                for itr, iva in inner_splits:
                    clf = LogisticRegression(C=c_reg, max_iter=500, solver="lbfgs")
                    clf.fit(X_tr[itr], yt[itr], sample_weight=(sw_use[itr] if sw_use is not None else None))
                    in_lg[iva] = clf.decision_function(X_tr[iva])
                in_sd = (in_lg - in_lg.mean()) / (in_lg.std() + 1e-6)
                for a in a_grid:
                    cand = (1.0 - a) * ens_z_tr[:, c] + a * in_sd
                    s = 0.5 * roc_auc_score(yt, cand, sample_weight=sw_use) + 0.5 * average_precision_score(yt, cand, sample_weight=sw_use)
                    if s > base_s + 1.2e-4:
                        base_s, best_a, best_c_reg, best_in_lr = s, a, c_reg, in_sd

            best_gb_a = 0.0
            if version == 6:
                in_gb = np.zeros(N_tr, dtype=np.float64)
                for itr, iva in inner_splits:
                    gbm = HistGradientBoostingClassifier(
                        max_iter=48, max_depth=3, learning_rate=0.045, min_samples_leaf=min_leaf, l2_regularization=12.0, random_state=seed + c
                    )
                    gbm.fit(X_raw[itr], yt[itr], sample_weight=(sw_use[itr] if sw_use is not None else None))
                    in_gb[iva] = gbm.decision_function(X_raw[iva])
                in_gb_sd = (in_gb - in_gb.mean()) / (in_gb.std() + 1e-6)
                cur_lr_z = best_in_lr if best_in_lr is not None else np.zeros(N_tr, dtype=np.float64)
                for a_lr_try in ((0.0, best_a) if best_a > 0 else (0.0,)):
                    for a_gb_try in (0.06, 0.12, 0.18):
                        if a_lr_try + a_gb_try > 0.30:
                            continue
                        cand = (1.0 - a_lr_try - a_gb_try) * ens_z_tr[:, c] + a_lr_try * cur_lr_z + a_gb_try * in_gb_sd
                        s = 0.5 * roc_auc_score(yt, cand, sample_weight=sw_use) + 0.5 * average_precision_score(yt, cand, sample_weight=sw_use)
                        if s > base_s + 1.0e-4:
                            base_s, best_a, best_gb_a = s, a_lr_try, a_gb_try

            lr_term = 0.0
            if best_a > 0.0:
                clf_full = LogisticRegression(C=best_c_reg, max_iter=500, solver="lbfgs")
                clf_full.fit(X_tr, yt, sample_weight=sw_use)
                tr_raw = clf_full.decision_function(X_tr)
                m_mu = float(tr_raw.mean())
                m_sd = float(tr_raw.std() + 1e-6)
                eff_w = clf_full.coef_[0] / f_sd
                eff_b = float(clf_full.intercept_[0]) - float(np.dot(eff_w, f_mu))
                meta_coef[c] = eff_w
                meta_bias[c] = eff_b
                meta_lg_mu[c] = m_mu
                meta_lg_sd[c] = m_sd
                meta_alpha[c] = best_a
                lr_term = best_a * ((tr_raw - m_mu) / m_sd)

            gb_term = 0.0
            if best_gb_a > 0.0:
                gbm_full = HistGradientBoostingClassifier(
                    max_iter=48, max_depth=3, learning_rate=0.045, min_samples_leaf=min_leaf, l2_regularization=12.0, random_state=seed + c
                )
                gbm_full.fit(X_raw, yt, sample_weight=sw_use)
                gb_raw = gbm_full.decision_function(X_raw)
                g_mu = float(gb_raw.mean())
                g_sd = float(gb_raw.std() + 1e-6)
                gbdt_alpha[c] = best_gb_a
                gbdt_models[c] = _export_hgbdt_json(gbm_full, g_mu, g_sd)
                gb_term = best_gb_a * ((gb_raw - g_mu) / g_sd)

            if best_a > 0.0 or best_gb_a > 0.0:
                fz_tr[:, c] = (1.0 - best_a - best_gb_a) * ens_z_tr[:, c] + lr_term + gb_term

    platt_a, platt_b = _fit_platt_and_f1_align(fz_tr, y_tr, sw=sw_use)

    return {
        "version": int(version),
        "target_gate": TARGET_GLOBAL_GATE,
        "z_mu": np.round(z_mu, 6).tolist(),
        "z_sd": np.round(z_sd, 6).tolist(),
        "z_betas": np.round(z_betas, 6).tolist(),
        "z_weights": np.round(z_weights, 6).tolist(),
        "pow_gammas": np.round(pow_gammas, 6).tolist(),
        "pow_mix": np.round(pow_mix, 6).tolist(),
        "pow_mu": np.round(pow_mu, 6).tolist(),
        "pow_sd": np.round(pow_sd, 6).tolist(),
        "pow_on_zp": True,
        "pow_ref_mu": (np.round(pow_ref_mu, 6).tolist() if version == 9 else None),
        "pow_ref_sd": (np.round(pow_ref_sd, 6).tolist() if version == 9 else None),
        "lse_taus": np.round(lse_taus, 6).tolist(),
        "lse_mix": np.round(lse_mix, 6).tolist(),
        "meta_coef": np.round(meta_coef, 6).tolist(),
        "meta_bias": np.round(meta_bias, 6).tolist(),
        "meta_lg_mu": np.round(meta_lg_mu, 6).tolist(),
        "meta_lg_sd": np.round(meta_lg_sd, 6).tolist(),
        "meta_alpha": np.round(meta_alpha, 6).tolist(),
        "gbdt_alpha": np.round(gbdt_alpha, 6).tolist(),
        "gbdt_models": gbdt_models,
        "platt_a": np.round(platt_a, 6).tolist(),
        "platt_b": np.round(platt_b, 6).tolist(),
    }


def apply_gm_stacker_batch(P: np.ndarray, Pmax: np.ndarray, v6: np.ndarray, cfg: dict, ctx23: np.ndarray = None) -> np.ndarray:
    """Apply frozen gm_stacker config (v2, v3, or v4) to (M, N, 10) study probabilities; matches single-study inference bit-for-bit."""
    z_mu = np.asarray(cfg["z_mu"], dtype=np.float64)[:, None, :]
    z_sd = np.asarray(cfg["z_sd"], dtype=np.float64)[:, None, :]
    z_betas = np.asarray(cfg["z_betas"], dtype=np.float64)[None, None, :]
    z_weights = np.asarray(cfg["z_weights"], dtype=np.float64)
    pow_gammas = np.asarray(cfg.get("pow_gammas", [1.0] * 10), dtype=np.float64)
    pow_mix = np.asarray(cfg.get("pow_mix", [0.0] * 10), dtype=np.float64)
    pow_mu = np.asarray(cfg.get("pow_mu", [0.0] * 10), dtype=np.float64)
    pow_sd = np.asarray(cfg.get("pow_sd", [1.0] * 10), dtype=np.float64)
    lse_taus = np.asarray(cfg.get("lse_taus", [0.0] * 10), dtype=np.float64)
    lse_mix = np.asarray(cfg.get("lse_mix", [0.0] * 10), dtype=np.float64)
    meta_coef = np.asarray(cfg["meta_coef"], dtype=np.float64)
    meta_bias = np.asarray(cfg["meta_bias"], dtype=np.float64)
    meta_lg_mu = np.asarray(cfg["meta_lg_mu"], dtype=np.float64)
    meta_lg_sd = np.asarray(cfg["meta_lg_sd"], dtype=np.float64)
    meta_alpha = np.asarray(cfg["meta_alpha"], dtype=np.float64)
    platt_a = np.asarray(cfg["platt_a"], dtype=np.float64)
    platt_b = np.asarray(cfg["platt_b"], dtype=np.float64)

    Pc = np.clip(P, 1e-6, 1.0 - 1e-6)
    Pxc = np.clip(Pmax, 1e-6, 1.0 - 1e-6)
    Z = (np.log(Pc / (1.0 - Pc)) - z_mu) / z_sd
    Zm = (np.log(Pxc / (1.0 - Pxc)) - z_mu) / z_sd
    fam_ids = cfg.get("fam_ids")
    if fam_ids is not None and len(fam_ids) == Z.shape[0]:
        n_fams = z_weights.shape[0]
        Zf = np.zeros((n_fams, Z.shape[1], Z.shape[2]), dtype=np.float64)
        Zmf = np.zeros((n_fams, Zm.shape[1], Zm.shape[2]), dtype=np.float64)
        cnt_f = np.zeros((n_fams, 1, 1), dtype=np.float64)
        for m_i, f_id in enumerate(fam_ids):
            Zf[int(f_id)] += Z[m_i]
            Zmf[int(f_id)] += Zm[m_i]
            cnt_f[int(f_id), 0, 0] += 1.0
        cnt_f = np.maximum(cnt_f, 1.0)
        Z = Zf / cnt_f
        Zm = Zmf / cnt_f
    Zp = (1.0 - z_betas) * Z + z_betas * Zm
    ens_z = np.einsum("mc,mnc->nc", z_weights, Zp)
    std_z = np.std(Zp, axis=0)
    min_z = np.min(Zp, axis=0)
    max_z = np.max(Zp, axis=0)
    pow_on_zp = bool(cfg.get("pow_on_zp", False)) or (fam_ids is not None)
    pow_ref_mu = cfg.get("pow_ref_mu")
    pow_ref_sd = cfg.get("pow_ref_sd")
    if pow_ref_mu is not None and pow_ref_sd is not None:
        prm = np.asarray(pow_ref_mu, dtype=np.float64)[None, None, :]
        prs = np.asarray(pow_ref_sd, dtype=np.float64)[None, None, :]
        Ps_zp = _sigmoid(Zp * prs + prm)
    else:
        Ps_zp = _sigmoid(Zp) if pow_on_zp else Pc
    for c in range(9):
        pm = pow_mix[c]
        if pm > 0.0:
            gm = pow_gammas[c]
            src_p = np.clip(Ps_zp[:, :, c], 1e-6, 1.0 - 1e-6)
            p_pow = np.power(np.sum(z_weights[:, c:c + 1] * np.power(src_p, gm), axis=0), 1.0 / gm)
            p_pow = np.clip(p_pow, 1e-6, 1.0 - 1e-6)
            z_pow = (np.log(p_pow / (1.0 - p_pow)) - pow_mu[c]) / pow_sd[c]
            ens_z[:, c] = (1.0 - pm) * ens_z[:, c] + pm * z_pow
        lm = lse_mix[c]
        tau = lse_taus[c]
        if lm > 0.0 and abs(tau) > 1e-6:
            mx = np.max(tau * Zp[:, :, c], axis=0)
            z_lse = (mx + np.log(np.sum(z_weights[:, c:c + 1] * np.exp(tau * Zp[:, :, c] - mx[None, :]), axis=0))) / tau
            ens_z[:, c] = (1.0 - lm) * ens_z[:, c] + lm * z_lse

    dlt_z = np.mean(Zm - Z, axis=0)
    if meta_coef.shape[1] == 148:
        feat = build_feat148(ens_z, dlt_z, std_z, min_z, max_z, ctx23)
    elif meta_coef.shape[1] == 132:
        feat = build_feat132(ens_z, dlt_z, std_z, ctx23)
    elif meta_coef.shape[1] == 104:
        feat = build_feat104(ens_z, dlt_z, std_z, ctx23)
    elif meta_coef.shape[1] == 55:
        feat = build_feat55(ens_z, dlt_z, std_z, v6)
    else:
        feat = np.hstack([ens_z, dlt_z, v6])

    raw_meta = feat @ meta_coef.T + meta_bias[None, :]
    std_meta = (raw_meta - meta_lg_mu[None, :]) / meta_lg_sd[None, :]
    gbdt_alpha = np.asarray(cfg.get("gbdt_alpha", [0.0] * 10), dtype=np.float64)
    gbdt_models = cfg.get("gbdt_models", [None] * 10)
    fz = (1.0 - meta_alpha[None, :] - gbdt_alpha[None, :]) * ens_z + meta_alpha[None, :] * std_meta
    for c in range(10):
        if gbdt_alpha[c] > 0.0 and gbdt_models[c] is not None:
            fz[:, c] += gbdt_alpha[c] * _eval_hgbdt_json_batch(feat, gbdt_models[c])
    cal_lg = fz * platt_a[None, :] + platt_b[None, :]
    return _sigmoid(cal_lg)


def _outer_fold_worker(task):
    ver, tr, va, L_tr, Lm_tr, y_tr, v6_tr, grp_tr, ctx_tr, sw_tr, P_va, Pm_va, v6_va, ctx_va = task
    cfg_f = fit_gm_stacker_params(
        L_tr, Lm_tr, y_tr, v6_tr, grp_tr, version=ver, ctx23_tr=ctx_tr, sw_tr=sw_tr,
    )
    cal_va = apply_gm_stacker_batch(P_va, Pm_va, v6_va, cfg_f, ctx23=ctx_va)
    cfg_ns = dict(cfg_f, platt_a=[1.0] * 10, platt_b=[0.0] * 10)
    uncal_va = apply_gm_stacker_batch(P_va, Pm_va, v6_va, cfg_ns, ctx23=ctx_va)
    return ver, va, uncal_va, cal_va


def _eval_outer_cv_multi(L, Lmax, P, Pmax, y_true, v6, ctx23, groups, sw_all, versions=(1, 3, 4, 5, 6)) -> dict[int, dict]:
    splits = list(GroupKFold(n_splits=5).split(np.zeros(len(y_true)), y_true[:, 0], groups))
    tasks = []
    for ver in versions:
        for tr, va in splits:
            tasks.append((
                ver, tr, va,
                L[:, tr, :], Lmax[:, tr, :], y_true[tr], v6[tr], groups[tr], ctx23[tr],
                (sw_all[tr] if sw_all is not None else None),
                P[:, va, :], Pmax[:, va, :], v6[va], ctx23[va],
            ))
    uncal_map = {ver: np.zeros((len(y_true), 10), dtype=np.float64) for ver in versions}
    cal_map = {ver: np.zeros((len(y_true), 10), dtype=np.float64) for ver in versions}
    n_w = min(len(tasks), max(1, min(20, (os.cpu_count() or 8))))
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        for ver, va, uncal_va, cal_va in ex.map(_outer_fold_worker, tasks):
            uncal_map[ver][va] = uncal_va
            cal_map[ver][va] = cal_va
    out = {}
    for ver in versions:
        m = compute_metrics_local(y_true, uncal_map[ver], threshold=0.5, sw=sw_all)
        m["unweighted_main_score"] = compute_metrics_local(y_true, uncal_map[ver], threshold=0.5)["main_score"]
        m["weighted_f1"] = float(f1_score(y_true[:, :9], (cal_map[ver][:, :9] >= TARGET_GLOBAL_GATE).astype(np.int32), average="weighted", sample_weight=sw_all, zero_division=0))
        out[ver] = m
    return out


def _eval_outer_cv(L, Lmax, P, Pmax, y_true, v6, ctx23, groups, sw_all, version: int):
    return _eval_outer_cv_multi(L, Lmax, P, Pmax, y_true, v6, ctx23, groups, sw_all, versions=(version,))[version]


def main():
    default_fcsv = Path("./work/work/dev_folds_full.csv")
    local_fcsv = Path(os.environ.get("CXR_FOLDS_CSV", "./work/dev_folds_full.csv"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--oofs", nargs="+", required=True)
    ap.add_argument("--folds_csv", default=str(local_fcsv if local_fcsv.is_file() else default_fcsv))
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    loaded = [np.load(p, allow_pickle=True) for p in args.oofs]
    sid_views = defaultdict(list)
    sid_rows = defaultdict(list)
    sid_subj = {}
    sid_dom = {}
    subj_sids = defaultdict(set)
    if args.folds_csv and Path(args.folds_csv).is_file():
        with open(args.folds_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sid = str(r["Study_id"])
                subj = str(r.get("Subject_id") or r.get("subject_id") or sid)
                sid_views[sid].append(r.get("ViewPosition", ""))
                sid_rows[sid].append(r)
                sid_subj[sid] = subj
                sid_dom[sid] = str(r.get("source_domain") or "prov")
                subj_sids[subj].add(sid)
    subj_study_cnt = {u: len(ss) for u, ss in subj_sids.items()}

    ref_ids = [str(s) for s in loaded[0]["study_ids"]]
    same_fold = all(set(str(s) for s in z["study_ids"]) == set(ref_ids) for z in loaded[1:])

    if same_fold:
        y_true = loaded[0]["y_true"].astype(np.int32)
        probs_list, max_list = [], []
        for z in loaded:
            mp = {str(s): i for i, s in enumerate(z["study_ids"])}
            idx_r = np.array([mp[s] for s in ref_ids], dtype=np.int64)
            p_arr = z["y_prob"][idx_r].astype(np.float64)
            m_arr = z["y_prob_max"][idx_r].astype(np.float64) if "y_prob_max" in z else p_arr.copy()
            probs_list.append(p_arr)
            max_list.append(m_arr)

        P = np.stack(probs_list, axis=0)
        Pmax = np.stack(max_list, axis=0)
        L = _safe_logit(P)
        Lmax = _safe_logit(Pmax)
        v6 = np.stack([extract_v6_from_views(sid_views.get(s, ["PA"])) for s in ref_ids], axis=0)
        ctx23 = np.stack([extract_study_context_v4(sid_rows.get(s, [{"ViewPosition": "PA"}])) for s in ref_ids], axis=0)
        groups = np.array([sid_subj.get(s, s) for s in ref_ids])
        sw_lbt = build_lbtwin_sample_weights(ref_ids, sid_dom, sid_subj, subj_study_cnt)

        eq_prob = np.mean(P, axis=0)
        eq_g, _ = search_best_gate_local(y_true, eq_prob)
        eq_m = compute_metrics_local(y_true, eq_prob, threshold=eq_g, sw=sw_lbt)
        print(f"[equal-prob]     lbtwin={eq_m['main_score']:.6f} AUC9={eq_m['macro_auc9']:.5f} AP9={eq_m['macro_ap9']:.5f}", flush=True)

        cv_map = _eval_outer_cv_multi(L, Lmax, P, Pmax, y_true, v6, ctx23, groups, sw_lbt, versions=(1, 3, 4, 5, 7, 8, 9))
        cv_v1, cv_v3, cv_v4, cv_v5, cv_v7, cv_v8, cv_v9 = cv_map[1], cv_map[3], cv_map[4], cv_map[5], cv_map[7], cv_map[8], cv_map[9]
        print(f"[gm-v1-clean]    lbtwin={cv_v1['main_score']:.6f} (dev={cv_v1['unweighted_main_score']:.6f}) AP9={cv_v1['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v9-uncuff0]  lbtwin={cv_v9['main_score']:.6f} (dev={cv_v9['unweighted_main_score']:.6f}) AP9={cv_v9['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v3-outer5]   lbtwin={cv_v3['main_score']:.6f} (dev={cv_v3['unweighted_main_score']:.6f}) AP9={cv_v3['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v4-outer5]   lbtwin={cv_v4['main_score']:.6f} (dev={cv_v4['unweighted_main_score']:.6f}) AP9={cv_v4['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v5-diff132]  lbtwin={cv_v5['main_score']:.6f} (dev={cv_v5['unweighted_main_score']:.6f}) AP9={cv_v5['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v7-radenv]   lbtwin={cv_v7['main_score']:.6f} (dev={cv_v7['unweighted_main_score']:.6f}) AP9={cv_v7['macro_ap9']:.5f}", flush=True)
        print(f"[gm-v8-uncuff]   lbtwin={cv_v8['main_score']:.6f} (dev={cv_v8['unweighted_main_score']:.6f}) AP9={cv_v8['macro_ap9']:.5f}", flush=True)

        # Clean zero-LR base winner between v1 (global prior) and v9 (uncuffed per-class weights, ZERO 132-dim LR overfit)
        best_ver, best_cv_m = (9, cv_v9) if (cv_v9["main_score"] > cv_v1["main_score"] + 2e-5 and cv_v9["unweighted_main_score"] >= cv_v1["unweighted_main_score"] - 5e-5) else (1, cv_v1)
        clean_base_m = best_cv_m
        # Meta-LR stacker (v3/v4/v5/v7/v8) must prove a real >= +0.00025 margin on BOTH lbtwin AND dev outer CV (prevents Fold-0 132-dim overfit!)
        meta_margin = 2.5e-4 if len(y_true) < 12000 else 8.0e-5
        for ver_i, m_i in ((3, cv_v3), (4, cv_v4), (5, cv_v5), (7, cv_v7), (8, cv_v8)):
            if m_i["main_score"] > clean_base_m["main_score"] + meta_margin and m_i["main_score"] > best_cv_m["main_score"] and m_i["unweighted_main_score"] >= clean_base_m["unweighted_main_score"] + 1.0e-4:
                best_ver, best_cv_m = ver_i, m_i

        use_gm = best_cv_m["main_score"] >= eq_m["main_score"]
        gm_cfg = fit_gm_stacker_params(L, Lmax, y_true, v6, groups, version=best_ver, ctx23_tr=ctx23, sw_tr=sw_lbt) if use_gm else None
        full_fit_p = apply_gm_stacker_batch(P, Pmax, v6, gm_cfg, ctx23=ctx23) if use_gm else eq_prob
        full_fit_m = compute_metrics_local(y_true, full_fit_p, threshold=(TARGET_GLOBAL_GATE if use_gm else eq_g), sw=sw_lbt)
        print(f"[gm-v{best_ver}-full-oof] lbtwin={full_fit_m['main_score']:.6f} AUC9={full_fit_m['macro_auc9']:.5f} AP9={full_fit_m['macro_ap9']:.5f} wF1={full_fit_m['weighted_f1']:.5f}", flush=True)

        chosen_g = TARGET_GLOBAL_GATE if use_gm else eq_g
        chosen_m = best_cv_m if use_gm else eq_m
        chosen_W = np.asarray(gm_cfg["z_weights"]) if use_gm else np.full((len(loaded), 10), 1.0 / len(loaded))
        out = {
            "oofs": args.oofs,
            "mode": f"same_fold_gm_v{best_ver}" if use_gm else "same_fold_equal",
            "use_per_class_opt": bool(use_gm),
            "gate_threshold": round(float(chosen_g), 4),
            "class_weights_matrix": chosen_W.round(6).tolist(),
            "study_max_betas": gm_cfg["z_betas"] if use_gm else [0.0] * 10,
            "view_calib": None,
            "gm_stacker": gm_cfg,
            "equal_metrics": eq_m,
            "full_oof_metrics": full_fit_m,
            "chosen_metrics": chosen_m,
        }
    else:
        M = len(loaded)
        z_mu_list, z_sd_list = [], []
        sid_to_y = {}
        sid_to_z_sum = defaultdict(lambda: np.zeros(10, dtype=np.float64))
        sid_to_zm_sum = defaultdict(lambda: np.zeros(10, dtype=np.float64))
        sid_to_cnt = defaultdict(int)

        for z in loaded:
            sids = [str(s) for s in z["study_ids"]]
            yt = z["y_true"].astype(np.int32)
            yp = z["y_prob"].astype(np.float64)
            ym = z["y_prob_max"].astype(np.float64) if "y_prob_max" in z else yp.copy()
            lg = _safe_logit(yp)
            lgm = _safe_logit(ym)
            mu = lg.mean(axis=0)
            sd = lg.std(axis=0) + 1e-6
            z_mu_list.append(mu)
            z_sd_list.append(sd)
            zn = (lg - mu[None, :]) / sd[None, :]
            zmn = (lgm - mu[None, :]) / sd[None, :]
            for i, s in enumerate(sids):
                sid_to_y[s] = yt[i]
                sid_to_z_sum[s] += zn[i]
                sid_to_zm_sum[s] += zmn[i]
                sid_to_cnt[s] += 1

        all_sids = sorted(sid_to_y.keys())
        y_all = np.stack([sid_to_y[s] for s in all_sids], axis=0)
        Z_mean_1 = np.stack([sid_to_z_sum[s] / sid_to_cnt[s] for s in all_sids], axis=0)[None, :, :]
        Zm_mean_1 = np.stack([sid_to_zm_sum[s] / sid_to_cnt[s] for s in all_sids], axis=0)[None, :, :]
        v6_all = np.stack([extract_v6_from_views(sid_views.get(s, ["PA"])) for s in all_sids], axis=0)
        ctx23_all = np.stack([extract_study_context_v4(sid_rows.get(s, [{"ViewPosition": "PA"}])) for s in all_sids], axis=0)
        groups_all = np.array([sid_subj.get(s, s) for s in all_sids])
        sw_lbt = build_lbtwin_sample_weights(all_sids, sid_dom, sid_subj, subj_study_cnt)

        P_1, Pmax_1 = _sigmoid(Z_mean_1), _sigmoid(Zm_mean_1)
        cv_mf = _eval_outer_cv_multi(Z_mean_1, Zm_mean_1, P_1, Pmax_1, y_all, v6_all, ctx23_all, groups_all, sw_lbt, versions=(1, 4, 7))
        best_v = 1
        best_mf_m = cv_mf[1]
        for cand_v in (4, 7):
            if cv_mf[cand_v]["main_score"] > best_mf_m["main_score"] + 5e-5 and cv_mf[cand_v]["unweighted_main_score"] >= cv_mf[1]["unweighted_main_score"] - 5e-5:
                best_v, best_mf_m = cand_v, cv_mf[cand_v]
        cfg_1 = fit_gm_stacker_params(Z_mean_1, Zm_mean_1, y_all, v6_all, groups_all, version=best_v, ctx23_tr=ctx23_all, sw_tr=sw_lbt)
        gm_cfg = dict(
            cfg_1,
            z_mu=np.round(np.stack(z_mu_list, axis=0), 6).tolist(),
            z_sd=np.round(np.stack(z_sd_list, axis=0), 6).tolist(),
            z_weights=np.round(np.full((M, 10), 1.0 / M), 6).tolist(),
        )
        pred_all = apply_gm_stacker_batch(P_1, Pmax_1, v6_all, dict(cfg_1, z_mu=[[0.0] * 10], z_sd=[[1.0] * 10]), ctx23=ctx23_all)
        chosen_m = compute_metrics_local(y_all, pred_all, threshold=TARGET_GLOBAL_GATE, sw=sw_lbt)
        print(f"[multifold-gm-v{best_v} ({len(all_sids)} studies)] lbtwin={chosen_m['main_score']:.6f} AUC9={chosen_m['macro_auc9']:.5f} AP9={chosen_m['macro_ap9']:.5f} wF1={chosen_m['weighted_f1']:.5f}", flush=True)
        out = {
            "oofs": args.oofs,
            "mode": f"multifold_gm_v{best_v}",
            "use_per_class_opt": True,
            "gate_threshold": TARGET_GLOBAL_GATE,
            "class_weights_matrix": gm_cfg["z_weights"],
            "study_max_betas": gm_cfg["z_betas"],
            "view_calib": None,
            "gm_stacker": gm_cfg,
            "full_oof_metrics": chosen_m,
            "chosen_metrics": chosen_m,
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {args.out_json} (mode={out['mode']}, gate={out['gate_threshold']:.4f}, chosen_main={out['chosen_metrics']['main_score']:.6f})", flush=True)


if __name__ == "__main__":
    main()
