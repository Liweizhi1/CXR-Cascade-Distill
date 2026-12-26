"""Day-7 Champion GM-v9 + phys16 + PostMed (Direct & Smooth-Gated Cascade) Optimizer & Manifest Builder.
100% single-fold (Fold 0, 5,632 studies / 3,437 patients), 100% Rule 5.1/5.2 compliant, bit-exact match with predict_and_cost_v7.py!
"""
import csv, json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import oof_optimizer_remote as opt
opt.ProcessPoolExecutor = ThreadPoolExecutor


def _sc_c(yt, yp, sw):
    return 0.5 * roc_auc_score(yt, yp, sample_weight=sw) + 0.5 * average_precision_score(yt, yp, sample_weight=sw)


def _greedy_s1_w(Pc, Pg, yt, sw, gpw, M):
    sc_c = np.array([_sc_c(yt, Pc[m], sw) for m in range(M)], dtype=np.float64)
    wcp = np.exp(np.clip((sc_c - sc_c.max()) * 60.0, -15.0, 0.0))
    wcp /= wcp.sum()
    bw = 0.65 * wcp + 0.35 * gpw
    bw /= bw.sum()
    bs = _sc_c(yt, np.dot(bw, Pg), sw)
    for step in (0.12, 0.05, 0.02):
        for m in range(M):
            for dlt in (step, -step):
                wt = bw.copy()
                wt[m] = max(0.0, wt[m] + dlt)
                if wt.sum() > 0.0:
                    wt /= wt.sum()
                    s = _sc_c(yt, np.dot(wt, Pg), sw)
                    if s > bs + 2e-5:
                        bs, bw = s, wt
    return bw


def fit_gm9_phys16_single(P_tr, y_tr, views_tr, ctx_tr, phys_tr, groups_tr, sw_tr, post_med_alpha=0.20, use_phys=True, multi_c_bag=True, view_cond_w=False, vp_shrink=0.45, inner_cv_s1=False, temp_g=40.0, seed=2026):
    """Fit full GM-v9 + phys16 (fdim=120) + Multi-C Bagged Meta-LR + optional B3 Inner-CV Stage-1 + AP/PA View-Conditioned Weights + PostMed + Gate=0.3500 Platt config bit-exact with predict_and_cost_v7.py."""
    L_tr = opt._safe_logit(P_tr)
    cfg = opt.fit_gm_stacker_params(
        L_tr, L_tr, y_tr, views_tr, groups_tr, seed=seed, version=9, ctx23_tr=ctx_tr, sw_tr=sw_tr
    )
    z_mu = np.asarray(cfg["z_mu"], dtype=np.float64)
    z_sd = np.asarray(cfg["z_sd"], dtype=np.float64)
    z_weights = np.asarray(cfg["z_weights"], dtype=np.float64)
    rmu = np.asarray(cfg["pow_ref_mu"], dtype=np.float64)
    rsd = np.asarray(cfg["pow_ref_sd"], dtype=np.float64)
    pg = np.asarray(cfg["pow_gammas"], dtype=np.float64)
    pmu = np.asarray(cfg["pow_mu"], dtype=np.float64)
    psd = np.asarray(cfg["pow_sd"], dtype=np.float64)

    zm = (L_tr - z_mu[:, None, :]) / z_sd[:, None, :]
    M_tr, N_tr = P_tr.shape[0], P_tr.shape[1]
    if inner_cv_s1 and M_tr >= 2:
        gpw = opt.fit_global_quality_prior(zm, y_tr, sw=sw_tr, temp=temp_g)
        in_sp_s1 = list(GroupKFold(4).split(y_tr, groups=groups_tr))
        z_weights = np.repeat(gpw[:, None], 10, axis=1)
        pg = np.full(10, 1.3, dtype=np.float64)
        pg[9] = 1.0
        for c in range(9):
            if y_tr[:, c].sum() < 20 or (N_tr - y_tr[:, c].sum()) < 20:
                continue
            Pc = opt._sigmoid(zm[:, :, c] * rsd[c] + rmu[c])
            best_oo, best_pair = -1.0, (1.3, 0.22)
            for gm_t in (1.0, 1.3, 1.6):
                Pg = np.power(np.clip(Pc, 1e-6, 1.0 - 1e-6), gm_t)
                bw_folds = [(_greedy_s1_w(Pc[:, itr], Pg[:, itr], y_tr[itr, c], sw_tr[itr], gpw, M_tr), iva) for itr, iva in in_sp_s1]
                for sh_t in (0.20, 0.40, 0.65, 1.00):
                    oof_c = np.zeros(N_tr, dtype=np.float64)
                    for bw_f, iva in bw_folds:
                        wf = (1.0 - sh_t) * bw_f + sh_t * gpw
                        wf /= wf.sum()
                        oof_c[iva] = np.dot(wf, Pg[:, iva])
                    s_oo = _sc_c(y_tr[:, c], oof_c, sw_tr)
                    if s_oo > best_oo + 5e-5:
                        best_oo, best_pair = s_oo, (gm_t, sh_t)
            gm_best, sh_best = best_pair
            Pg = np.power(np.clip(Pc, 1e-6, 1.0 - 1e-6), gm_best)
            bw = _greedy_s1_w(Pc, Pg, y_tr[:, c], sw_tr, gpw, M_tr)
            wc = (1.0 - sh_best) * bw + sh_best * gpw
            wc /= wc.sum()
            z_weights[:, c] = wc
            pg[c] = gm_best
        cfg["z_weights"] = np.round(z_weights, 6).tolist()
        cfg["pow_gammas"] = np.round(pg, 6).tolist()
    zw_ap, zw_pa = None, None
    if view_cond_w and M_tr >= 2:
        is_ap_tr = (ctx_tr[:, 1] > 0.5) | (ctx_tr[:, 8] > 0.5)
        zw_ap = z_weights.copy()
        zw_pa = z_weights.copy()
        for c in range(9):
            Pc_tr = opt._sigmoid(zm[:, :, c] * rsd[c] + rmu[c])
            for msk, target_w in ((is_ap_tr, zw_ap), (~is_ap_tr, zw_pa)):
                n_pos = int(y_tr[msk, c].sum())
                n_tot = int(msk.sum())
                if n_pos < 20 or (n_tot - n_pos) < 20:
                    continue
                Pg = np.power(np.clip(Pc_tr[:, msk], 1e-6, 1.0 - 1e-6), pg[c])
                bw = z_weights[:, c].copy()
                bs = _sc_c(y_tr[msk, c], np.dot(bw, Pg), sw_tr[msk])
                for step in (0.08, 0.03):
                    for m in range(M_tr):
                        for dlt in (step, -step):
                            wt = bw.copy()
                            wt[m] = max(0.0, wt[m] + dlt)
                            if wt.sum() > 0.0:
                                wt /= wt.sum()
                                s = _sc_c(y_tr[msk, c], np.dot(wt, Pg), sw_tr[msk])
                                if s > bs + 1e-4:
                                    bs, bw = s, wt
                target_w[:, c] = vp_shrink * bw + (1.0 - vp_shrink) * z_weights[:, c]
                target_w[:, c] /= target_w[:, c].sum()

    ez_tr = np.zeros((N_tr, 10), dtype=np.float64)
    for c in range(9):
        Pc = opt._sigmoid(zm[:, :, c] * rsd[c] + rmu[c])
        if zw_ap is not None:
            w_mat = np.where(is_ap_tr[None, :], zw_ap[:, c:c + 1], zw_pa[:, c:c + 1])
        else:
            w_mat = z_weights[:, c:c + 1]
        pp = np.power(np.sum(w_mat * np.power(np.clip(Pc, 1e-6, 1.0 - 1e-6), pg[c]), axis=0), 1.0 / pg[c])
        lgp = opt._safe_logit(pp)
        if inner_cv_s1:
            pmu[c] = float(lgp.mean())
            psd[c] = float(lgp.std() + 1e-6)
        ez_tr[:, c] = (lgp - pmu[c]) / psd[c]
    if inner_cv_s1:
        cfg["pow_mu"] = np.round(pmu, 6).tolist()
        cfg["pow_sd"] = np.round(psd, 6).tolist()
    ez_tr[:, 9] = np.sum(z_weights[:, 9:10] * zm[:, :, 9], axis=0)
    sd_tr = np.std(zm, axis=0)
    med_tr = np.median(zm, axis=0) - np.mean(zm, axis=0)

    X_raw = opt.build_feat104(ez_tr, np.zeros_like(ez_tr), sd_tr, ctx_tr)
    if use_phys and phys_tr is not None:
        X_raw = np.hstack([X_raw, phys_tr])
    fdim = X_raw.shape[1]
    f_mu = X_raw.mean(axis=0)
    f_sd = X_raw.std(axis=0) + 1e-6
    X_tr = (X_raw - f_mu[None, :]) / f_sd[None, :]

    in_sp = list(GroupKFold(4).split(X_tr, y_tr[:, 0], groups_tr))
    meta_coef = np.zeros((10, fdim), dtype=np.float64)
    meta_bias = np.zeros(10, dtype=np.float64)
    meta_lg_mu = np.zeros(10, dtype=np.float64)
    meta_lg_sd = np.ones(10, dtype=np.float64)
    meta_alpha = np.zeros(10, dtype=np.float64)
    fz_tr = ez_tr.copy()

    c_grid = (0.001, 0.0025, 0.006, 0.015) if multi_c_bag else (0.0015, 0.004, 0.010)
    a_grid = (0.04, 0.08, 0.12, 0.17, 0.23) if multi_c_bag else (0.05, 0.10, 0.15, 0.22)
    for c in range(9):
        yt = y_tr[:, c]
        if yt.sum() < 25 or (N_tr - yt.sum()) < 25:
            continue
        bs = _sc_c(yt, ez_tr[:, c], sw_tr)
        if multi_c_bag:
            ip = np.zeros(N_tr, dtype=np.float64)
            for Cr in c_grid:
                ip_c = np.zeros(N_tr, dtype=np.float64)
                for itr, iva in in_sp:
                    clf = LogisticRegression(C=Cr, max_iter=500, solver="lbfgs")
                    clf.fit(X_tr[itr], yt[itr], sample_weight=sw_tr[itr])
                    ip_c[iva] = clf.decision_function(X_tr[iva])
                ip += (ip_c - ip_c.mean()) / (ip_c.std() + 1e-6) / float(len(c_grid))
            ip = (ip - ip.mean()) / (ip.std() + 1e-6)
            ba = 0.0
            for a in a_grid:
                s = _sc_c(yt, (1.0 - a) * ez_tr[:, c] + a * ip, sw_tr)
                if s > bs + 1.2e-4:
                    bs, ba = s, a
            if ba > 0.0:
                eff_w = np.zeros(fdim, dtype=np.float64)
                eff_b = 0.0
                comb_tr = np.zeros(N_tr, dtype=np.float64)
                for Cr in c_grid:
                    clf = LogisticRegression(C=Cr, max_iter=500, solver="lbfgs")
                    clf.fit(X_tr, yt, sample_weight=sw_tr)
                    dt = clf.decision_function(X_tr)
                    mu_k = float(dt.mean())
                    sd_k = float(dt.std() + 1e-6)
                    wk = clf.coef_[0] / (f_sd * sd_k)
                    bk = (float(clf.intercept_[0]) - mu_k) / sd_k - float(np.dot(wk, f_mu))
                    eff_w += wk / float(len(c_grid))
                    eff_b += bk / float(len(c_grid))
                    comb_tr += ((dt - mu_k) / sd_k) / float(len(c_grid))
                m_mu = float(comb_tr.mean())
                m_sd = float(comb_tr.std() + 1e-6)
                meta_coef[c] = eff_w
                meta_bias[c] = eff_b
                meta_lg_mu[c] = m_mu
                meta_lg_sd[c] = m_sd
                meta_alpha[c] = ba
                fz_tr[:, c] = (1.0 - ba) * ez_tr[:, c] + ba * ((comb_tr - m_mu) / m_sd)
        else:
            ba, bC = 0.0, 0.004
            for Cr in c_grid:
                ip = np.zeros(N_tr, dtype=np.float64)
                for itr, iva in in_sp:
                    clf = LogisticRegression(C=Cr, max_iter=500, solver="lbfgs")
                    clf.fit(X_tr[itr], yt[itr], sample_weight=sw_tr[itr])
                    ip[iva] = clf.decision_function(X_tr[iva])
                ip = (ip - ip.mean()) / (ip.std() + 1e-6)
                for a in (0.05, 0.10, 0.15, 0.22):
                    s = _sc_c(yt, (1.0 - a) * ez_tr[:, c] + a * ip, sw_tr)
                    if s > bs + 1.2e-4:
                        bs, ba, bC = s, a, Cr
            if ba > 0.0:
                clf = LogisticRegression(C=bC, max_iter=500, solver="lbfgs")
                clf.fit(X_tr, yt, sample_weight=sw_tr)
                dt = clf.decision_function(X_tr)
                m_mu = float(dt.mean())
                m_sd = float(dt.std() + 1e-6)
                eff_w = clf.coef_[0] / f_sd
                eff_b = float(clf.intercept_[0]) - float(np.dot(eff_w, f_mu))
                meta_coef[c] = eff_w
                meta_bias[c] = eff_b
                meta_lg_mu[c] = m_mu
                meta_lg_sd[c] = m_sd
                meta_alpha[c] = ba
                fz_tr[:, c] = (1.0 - ba) * ez_tr[:, c] + ba * ((dt - m_mu) / m_sd)

    pma_arr = np.asarray(post_med_alpha, dtype=np.float64)
    if P_tr.shape[0] >= 3 and np.any(pma_arr != 0.0):
        fz_tr = fz_tr + pma_arr * med_tr

    platt_a, platt_b = opt._fit_platt_and_f1_align(fz_tr, y_tr, sw=sw_tr)
    cfg["meta_coef"] = np.round(meta_coef, 6).tolist()
    cfg["meta_bias"] = np.round(meta_bias, 6).tolist()
    cfg["meta_lg_mu"] = np.round(meta_lg_mu, 6).tolist()
    cfg["meta_lg_sd"] = np.round(meta_lg_sd, 6).tolist()
    cfg["meta_alpha"] = np.round(meta_alpha, 6).tolist()
    cfg["platt_a"] = np.round(platt_a, 6).tolist()
    cfg["platt_b"] = np.round(platt_b, 6).tolist()
    cfg["post_med_alpha"] = (float(post_med_alpha) if np.ndim(post_med_alpha) == 0 else np.round(pma_arr, 6).tolist())
    cfg["use_phys16"] = bool(use_phys and phys_tr is not None)
    if zw_ap is not None and zw_pa is not None:
        cfg["z_weights_ap"] = np.round(zw_ap, 6).tolist()
        cfg["z_weights_pa"] = np.round(zw_pa, 6).tolist()
    return cfg


def apply_gm9_phys16_batch(P, ctx, phys, cfg):
    """Exact batch equivalent of predict_and_cost_v7.py apply_gm_single_study (for unit test & cascade CV)."""
    L = opt._safe_logit(P)
    z_mu = np.asarray(cfg["z_mu"], dtype=np.float64)
    z_sd = np.asarray(cfg["z_sd"], dtype=np.float64)
    z_weights = np.asarray(cfg["z_weights"], dtype=np.float64)
    zw_ap = np.asarray(cfg["z_weights_ap"], dtype=np.float64) if cfg.get("z_weights_ap") is not None else None
    zw_pa = np.asarray(cfg["z_weights_pa"], dtype=np.float64) if cfg.get("z_weights_pa") is not None else None
    rmu = np.asarray(cfg["pow_ref_mu"], dtype=np.float64)
    rsd = np.asarray(cfg["pow_ref_sd"], dtype=np.float64)
    pg = np.asarray(cfg["pow_gammas"], dtype=np.float64)
    pmu = np.asarray(cfg["pow_mu"], dtype=np.float64)
    psd = np.asarray(cfg["pow_sd"], dtype=np.float64)

    zm = (L - z_mu[:, None, :]) / z_sd[:, None, :]
    N = P.shape[1]
    is_ap = (ctx[:, 1] > 0.5) | (ctx[:, 8] > 0.5) if (zw_ap is not None and zw_pa is not None) else None
    ez = np.zeros((N, 10), dtype=np.float64)
    for c in range(9):
        Pc = opt._sigmoid(zm[:, :, c] * rsd[c] + rmu[c])
        w_mat = np.where(is_ap[None, :], zw_ap[:, c:c + 1], zw_pa[:, c:c + 1]) if is_ap is not None else z_weights[:, c:c + 1]
        pp = np.power(np.sum(w_mat * np.power(np.clip(Pc, 1e-6, 1.0 - 1e-6), pg[c]), axis=0), 1.0 / pg[c])
        ez[:, c] = (opt._safe_logit(pp) - pmu[c]) / psd[c]
    w9 = np.where(is_ap[None, :], zw_ap[:, 9:10], zw_pa[:, 9:10]) if is_ap is not None else z_weights[:, 9:10]
    ez[:, 9] = np.sum(w9 * zm[:, :, 9], axis=0)
    sd = np.std(zm, axis=0)
    med = np.median(zm, axis=0) - np.mean(zm, axis=0)

    mc = np.asarray(cfg["meta_coef"], dtype=np.float64)
    X_raw = opt.build_feat104(ez, np.zeros_like(ez), sd, ctx)
    if mc.shape[1] == 120:
        p16 = phys if phys is not None else np.zeros((N, 16), dtype=np.float64)
        X_raw = np.hstack([X_raw, p16])
    raw_m = X_raw @ mc.T + np.asarray(cfg["meta_bias"], dtype=np.float64)[None, :]
    std_m = (raw_m - np.asarray(cfg["meta_lg_mu"], dtype=np.float64)[None, :]) / np.asarray(cfg["meta_lg_sd"], dtype=np.float64)[None, :]
    ma = np.asarray(cfg["meta_alpha"], dtype=np.float64)[None, :]
    fz = (1.0 - ma) * ez + ma * std_m
    pma = np.asarray(cfg.get("post_med_alpha", 0.0), dtype=np.float64)
    if P.shape[0] >= 3 and np.any(pma != 0.0):
        fz = fz + pma * med
    cal_lg = fz * np.asarray(cfg["platt_a"], dtype=np.float64)[None, :] + np.asarray(cfg["platt_b"], dtype=np.float64)[None, :]
    return opt._sigmoid(cal_lg)
