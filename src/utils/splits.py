#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge provincial + national incremental train/valid sets and create strict
Subject_id-isolated multi-label Iterative Stratified K-Fold splits (Sechidis 2011).
"""
import argparse, csv, hashlib, json, os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_labels(label_str: str) -> np.ndarray:
    y = np.zeros(10, dtype=np.int32)
    if not label_str:
        return y
    for tok in str(label_str).replace(",", ";").split(";"):
        tok = tok.strip()
        if tok.isdigit():
            c = int(tok)
            if 1 <= c <= 10:
                y[c - 1] = 1
    return y


def index_images(roots: List[Path]) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    by_rel = {}
    by_stem = defaultdict(list)
    for root in roots:
        if not root.exists():
            continue
        for dp, _, fns in os.walk(root, followlinks=True):
            for f in fns:
                p = Path(dp) / f
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                parts = p.with_suffix("").parts
                key = "/".join(parts[-3:]).lower() if len(parts) >= 3 else p.stem.lower()
                by_rel.setdefault(key, str(p))
                by_stem[p.stem.lower()].append(str(p))
    return by_rel, by_stem


def resolve_img(row: Dict[str, str], by_rel: Dict[str, str], by_stem: Dict[str, List[str]]) -> str:
    subj = str(row.get("Subject_id", "")).strip()
    study = str(row.get("Study_id", "")).strip()
    dicom = str(row.get("Dicom_id", "")).strip()
    stem = Path(dicom).stem.lower()
    if subj and study and stem:
        k = f"{subj}/{study}/{stem}".lower()
        if k in by_rel:
            return by_rel[k]
    cands = by_stem.get(stem, [])
    if len(cands) == 1:
        return cands[0]
    return ""


def load_csv_rows(csv_path: Path, source_tag: str, split_tag: str) -> List[Dict[str, str]]:
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {k.strip(): (v.strip() if isinstance(v, str) else "") for k, v in r.items() if k}
            r["source_domain"] = source_tag
            r["orig_split"] = split_tag
            rows.append(r)
    return rows


def subject_iterative_stratified_kfold(
    subject_labels: Dict[str, np.ndarray],
    subject_domain: Dict[str, int],
    subject_studies: Dict[str, int],
    n_splits: int = 5,
    seed: int = 2026,
) -> Dict[str, int]:
    """Exact Iterative Stratification at Subject_id level balancing 10 classes + domain + study count."""
    rng = np.random.default_rng(seed)
    subjects = sorted(subject_labels.keys())
    rng.shuffle(subjects)

    # Binary presence matrix (N_subj, 12): 10 classes + 2 domains
    n_subj = len(subjects)
    Y = np.zeros((n_subj, 12), dtype=np.int32)
    weights = np.zeros(n_subj, dtype=np.int32)
    for i, s in enumerate(subjects):
        Y[i, :10] = (subject_labels[s] > 0).astype(np.int32)
        Y[i, 10 + subject_domain[s]] = 1
        weights[i] = max(1, subject_studies[s])

    desired_fold_studies = np.full(n_splits, weights.sum() / float(n_splits), dtype=np.float64)
    desired_fold_label = np.tile(Y.sum(axis=0) / float(n_splits), (n_splits, 1))

    assigned = np.full(n_subj, -1, dtype=np.int32)
    unassigned_mask = np.ones(n_subj, dtype=bool)

    while unassigned_mask.any():
        rem_counts = Y[unassigned_mask].sum(axis=0)
        pos_cols = np.where(rem_counts > 0)[0]
        if len(pos_cols) == 0:
            # Assign any remaining subjects to fold with largest study deficit
            for idx in np.where(unassigned_mask)[0]:
                f = int(np.argmax(desired_fold_studies))
                assigned[idx] = f
                desired_fold_studies[f] -= weights[idx]
                unassigned_mask[idx] = False
            break

        # Pick rarest remaining label
        c = int(pos_cols[np.argmin(rem_counts[pos_cols])])
        cand_indices = np.where(unassigned_mask & (Y[:, c] > 0))[0]
        for idx in cand_indices:
            # Pick fold with largest remaining desire for label c; tie-break by study deficit
            col_desire = desired_fold_label[:, c]
            max_d = col_desire.max()
            best_folds = np.where(np.isclose(col_desire, max_d, atol=1e-6))[0]
            if len(best_folds) > 1:
                f = int(best_folds[np.argmax(desired_fold_studies[best_folds])])
            else:
                f = int(best_folds[0])
            assigned[idx] = f
            desired_fold_label[f] -= Y[idx]
            desired_fold_studies[f] -= weights[idx]
            unassigned_mask[idx] = False

    return {subjects[i]: int(assigned[i]) for i in range(n_subj)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prov_root", default="./work/chest_challenge/cxr_first")
    ap.add_argument("--nat_add_root", default="./data/cxr_national_add")
    ap.add_argument("--out_csv", default="./work/cxr_national/work/dev_folds.csv")
    ap.add_argument("--out_manifest", default="./work/cxr_national/evidence/folds_v1_manifest.json")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    prov = Path(args.prov_root)
    nat = Path(args.nat_add_root)

    all_rows = []
    for sp in ("train", "valid"):
        cp = prov / f"{sp}.csv"
        if cp.is_file():
            all_rows.extend(load_csv_rows(cp, "prov", sp))

    nat_csvs = []
    if nat.exists():
        for cp in sorted(nat.rglob("*.csv")):
            lname = cp.name.lower()
            if "test" in lname:
                continue
            if "train" in lname:
                all_rows.extend(load_csv_rows(cp, "nat_add", "train"))
                nat_csvs.append(str(cp))
            elif "val" in lname:
                all_rows.extend(load_csv_rows(cp, "nat_add", "valid"))
                nat_csvs.append(str(cp))

    seen = set()
    dedup_rows = []
    for r in all_rows:
        key = (r.get("Subject_id", ""), r.get("Study_id", ""), r.get("Dicom_id", ""))
        if key not in seen:
            seen.add(key)
            dedup_rows.append(r)

    img_roots = [prov / "train", prov / "valid"]
    if nat.exists():
        img_roots.append(nat)
    by_rel, by_stem = index_images(img_roots)

    valid_rows = []
    missing_imgs = 0
    for r in dedup_rows:
        ip = resolve_img(r, by_rel, by_stem)
        if not ip:
            missing_imgs += 1
            continue
        r["image_path"] = ip
        valid_rows.append(r)

    study_counts = defaultdict(int)
    study_subj, study_labels, study_domain = {}, {}, {}
    for r in valid_rows:
        sid = r["Study_id"]
        study_counts[sid] += 1
        study_subj[sid] = r["Subject_id"]
        study_labels[sid] = parse_labels(r.get("Predict_class", ""))
        study_domain[sid] = 1 if r["source_domain"] == "nat_add" else 0

    subj_labels = defaultdict(lambda: np.zeros(10, dtype=np.int32))
    subj_domain = {}
    subj_studies = defaultdict(int)
    for sid, subj in study_subj.items():
        subj_labels[subj] += study_labels[sid]
        subj_domain[subj] = max(subj_domain.get(subj, 0), study_domain[sid])
        subj_studies[subj] += 1

    subj_to_fold = subject_iterative_stratified_kfold(
        subj_labels, subj_domain, subj_studies, n_splits=args.n_splits, seed=args.seed
    )

    fold_subjs = defaultdict(set)
    for s, f in subj_to_fold.items():
        fold_subjs[f].add(s)
    for f1 in range(args.n_splits):
        for f2 in range(f1 + 1, args.n_splits):
            assert len(fold_subjs[f1] & fold_subjs[f2]) == 0, "SUBJECT LEAKAGE!"

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Dicom_id", "Subject_id", "Study_id", "ViewPosition", "PatientOrientation",
        "Rows", "Columns", "Predict_class", "source_domain", "orig_split",
        "study_views", "fold", "image_path"
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in valid_rows:
            r["study_views"] = str(study_counts[r["Study_id"]])
            r["fold"] = str(subj_to_fold[r["Subject_id"]])
            w.writerow({k: r.get(k, "") for k in fieldnames})

    csv_sha = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    fold_summary = {}
    for f_idx in range(args.n_splits):
        f_studies = [sid for sid, subj in study_subj.items() if subj_to_fold[subj] == f_idx]
        pos = np.sum([study_labels[sid] for sid in f_studies], axis=0).tolist() if f_studies else [0]*10
        nat_cnt = sum(study_domain[sid] for sid in f_studies)
        fold_summary[str(f_idx)] = {
            "n_subjects": len(fold_subjs[f_idx]),
            "n_studies": len(f_studies),
            "n_nat_add_studies": int(nat_cnt),
            "class_pos_studies": pos,
        }

    manifest = {
        "n_splits": args.n_splits,
        "seed": args.seed,
        "nat_csvs_used": nat_csvs,
        "total_images": len(valid_rows),
        "missing_images": missing_imgs,
        "total_studies": len(study_subj),
        "total_subjects": len(subj_to_fold),
        "out_csv": str(out_csv),
        "out_csv_sha256": csv_sha,
        "zero_subject_overlap_verified": True,
        "folds": fold_summary,
    }
    out_m = Path(args.out_manifest)
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in fold_summary.items():
        print(f"Fold {k}: subj={v['n_subjects']} studies={v['n_studies']} nat_add={v['n_nat_add_studies']} c1..4={v['class_pos_studies'][:4]}")

if __name__ == "__main__":
    main()
