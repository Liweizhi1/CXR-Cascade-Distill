#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Official national CXR metrics (Study-level):
Main metric:  0.5 * Macro-AUC9 + 0.5 * Macro-PR-AUC9 (class 10 excluded)
Tie-breaker:  support-weighted-F1 over classes 1..9 with a single global Gate threshold
"""
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def compute_national_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    assert y_true.ndim == 2 and y_true.shape[1] == 10, f"Expected (N, 10), got {y_true.shape}"
    assert y_prob.shape == y_true.shape, f"Shape mismatch {y_prob.shape} vs {y_true.shape}"

    aucs, aps, f1s, supports = [], [], [], []
    auc9_valid, ap9_valid = [], []
    auc10_valid = []

    for c in range(10):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        pos = int(yt.sum())
        neg = int(len(yt) - pos)
        supports.append(pos)
        if pos > 0 and neg > 0:
            auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aucs.append(auc)
            aps.append(ap)
            auc10_valid.append(auc)
            if c < 9:
                auc9_valid.append(auc)
                ap9_valid.append(ap)
        else:
            aucs.append(None)
            aps.append(None)

        pred = (yp >= threshold).astype(np.int32)
        f1 = float(f1_score(yt, pred, zero_division=0))
        f1s.append(f1)

    macro_auc9 = float(np.mean(auc9_valid)) if auc9_valid else 0.0
    macro_ap9 = float(np.mean(ap9_valid)) if ap9_valid else 0.0
    macro_auc10 = float(np.mean(auc10_valid)) if auc10_valid else 0.0
    main_score = 0.5 * macro_auc9 + 0.5 * macro_ap9

    sup9 = np.array(supports[:9], dtype=np.float64)
    total_pos9 = float(sup9.sum())
    if total_pos9 > 0:
        weighted_f1 = float(np.sum((sup9 / total_pos9) * np.array(f1s[:9], dtype=np.float64)))
    else:
        weighted_f1 = 0.0

    return {
        "main_score": main_score,
        "macro_auc9": macro_auc9,
        "macro_ap9": macro_ap9,
        "macro_auc10": macro_auc10,
        "weighted_f1": weighted_f1,
        "threshold": float(threshold),
        "n_studies": int(len(y_true)),
        "per_class": {
            str(c + 1): {
                "support": supports[c],
                "auc": aucs[c],
                "ap": aps[c],
                "f1": f1s[c],
            }
            for c in range(10)
        },
    }


def search_best_global_gate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray = None,
) -> Tuple[float, float]:
    """Search single global threshold maximizing support-weighted-F1 on isolated validation/OOF."""
    if grid is None:
        grid = np.linspace(0.05, 0.85, 161)
    y_true = np.asarray(y_true, dtype=np.int32)[:, :9]
    y_prob = np.asarray(y_prob, dtype=np.float64)[:, :9]
    sup9 = y_true.sum(axis=0).astype(np.float64)
    total_pos9 = float(sup9.sum())
    if total_pos9 <= 0:
        return 0.5, 0.0
    weights = sup9 / total_pos9
    best_th, best_f1 = 0.5, -1.0
    for th in grid:
        pred = (y_prob >= th)
        tp = (pred & (y_true == 1)).sum(axis=0).astype(np.float64)
        fp = (pred & (y_true == 0)).sum(axis=0).astype(np.float64)
        fn = ((~pred) & (y_true == 1)).sum(axis=0).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        f1s = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
        wf1 = float(np.sum(weights * f1s))
        if wf1 > best_f1:
            best_f1 = wf1
            best_th = float(th)
    return best_th, best_f1
