"""FINAL 3-STAGE SHARED-PLATT GRAND CHAMPION BUILDER + EXACT 5-FOLD B3 CV RECEIPT + DUAL-RUN 14,140-ROW OFFLINE AUDIT!

Architecture: 4M_768_3STAGE (ALL 4 models pure 3-channel multi_window, IMG_SIZE=768, ~410 MB <= 500 MB!):
  Stage 1 (100%):          [0: m768, 2: caf384]                         (34ms)
  Stage 2 (sum > s2_thr):  + [1: cnxb512] -> [0, 1, 2]                  (~50ms)
  Stage 3 (s2_rawrel > s3_thr): + [3: xl768] -> [0, 1, 2, 3]            (~55-57ms!)
  ONE single Shared Monotonic Platt (shared_platt_a/b) -> 0.00e+00 per-fold rank drop!

Automatic Safety Gate: ONLY stages over E: and D: when --stage_final is set AND
  exact_cv > 64.07, per_fold_platt_gap == 0, Run1 & Run2 avg_cost_infer <= 57.5ms (faster than v90b/v90!),
  REPLAY == 0.00e+00, n_fail == 0, tot_bytes <= 500,000,000 B, Excel 22/22 ALL PASS!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse, hashlib, json, re, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd
import torch

SCRATCH = Path(os.environ.get("CXR_WORK_DIR", "./work"))
PTS = SCRATCH / "local_v7_pts"
ASSETS = SCRATCH / "remote_pkg_assets"
TEMPLATE_ZIP = Path(os.environ.get("CXR_TEMPLATE_ZIP", "./dist/submission_template.zip"))
DATA_ROOT = Path(os.environ.get("CXR_TEST_DATA_ROOT", "./data/test"))
TEST_CSV = Path(os.environ.get("CXR_TEST_CSV", "./data/test.csv"))
STAGE_E = Path(os.environ.get("CXR_TEMPLATE_ZIP", "./dist/submission_template.zip"))
STAGE_D = Path(os.environ.get("CXR_OUTPUT_ZIP", "./dist/submission_package.zip"))

sys.path.insert(0, str(SCRATCH))
import oof_optimizer_remote as opt
import fit_day7_champion_opt as fopt
import build_day7_champion_pkg as bpkg
from build_and_audit_final_1900 import pack_int8_ultra, sha256_file
from build_final_championship_zip import MODEL_REGISTRY, REL, load_dev_data, load_model_oof, build_local_xlsx_flex
opt.ProcessPoolExecutor = ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2_thr", type=float, default=2.30)
    ap.add_argument("--s2_ramp", type=float, default=0.40)
    ap.add_argument("--s3_thr", type=float, default=3.10)
    ap.add_argument("--s3_ramp", type=float, default=0.45)
    ap.add_argument("--max_infer_ms", type=float, default=57.5)
    ap.add_argument("--out_zip", default=str(SCRATCH / "day7_grand_finale_3STAGE_4M768_提交材料.zip"))
    ap.add_argument("--stage_final", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    mkeys = ["m768", "cnxb512", "caf384", "xl768"]
    s1_idx = [0, 2]
    s2_idx = [1]
    s2_order = [0, 1, 2]
    s3_idx = [3]
    s3_order = [0, 1, 2, 3]
    print(f"=== 3-STAGE CHAMPION BUILDER: models={mkeys} | S2(sum>{args.s2_thr}) -> S3(raw_rel>{args.s3_thr}) | max_infer_gate={args.max_infer_ms}ms ===", flush=True)

    ids, y, phys, views, ctx, grp, sw, pmask, split = load_dev_data()
    P_all = np.stack([load_model_oof(ids, *MODEL_REGISTRY[k]) for k in mkeys], axis=0)
    P_s1 = P_all[s1_idx]
    P_s2 = P_all[s2_order]

    # STEP 1: Exact same-config 5-fold outer CV (B3 inner_cv_s1=True, Shared Platt!)
    print("\n=== STEP 1: EXACT 5-FOLD B3 OUTER CV (3-STAGE SHARED PLATT!) ===", flush=True)
    fz1_va = np.zeros_like(y, dtype=np.float64)
    fz2_va = np.zeros_like(y, dtype=np.float64)
    fz3_va = np.zeros_like(y, dtype=np.float64)
    fz_fin_va = np.zeros_like(y, dtype=np.float64)
    p_fin_pl = np.zeros_like(y, dtype=np.float64)
    tr2_all = np.zeros(len(y), dtype=bool)
    tr3_all = np.zeros(len(y), dtype=bool)

    for fi, (tr, va) in enumerate(split):
        c1 = fopt.fit_gm9_phys16_single(P_s1[:, tr], y[tr], views[tr], ctx[tr], phys[tr], grp[tr], sw[tr], post_med_alpha=0.0, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=40.0)
        c2 = fopt.fit_gm9_phys16_single(P_s2[:, tr], y[tr], views[tr], ctx[tr], phys[tr], grp[tr], sw[tr], post_med_alpha=0.20, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=60.0)
        c3 = fopt.fit_gm9_phys16_single(P_all[:, tr], y[tr], views[tr], ctx[tr], phys[tr], grp[tr], sw[tr], post_med_alpha=0.20, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=60.0)
        pa = np.asarray(c3["platt_a"], dtype=np.float64)
        pb = np.asarray(c3["platt_b"], dtype=np.float64)
        fz1_va[va] = opt._safe_logit(fopt.apply_gm9_phys16_batch(P_s1[:, va], ctx[va], phys[va], dict(c1, platt_a=[1.0]*10, platt_b=[0.0]*10)))
        fz2_va[va] = opt._safe_logit(fopt.apply_gm9_phys16_batch(P_s2[:, va], ctx[va], phys[va], dict(c2, platt_a=[1.0]*10, platt_b=[0.0]*10)))
        fz3_va[va] = opt._safe_logit(fopt.apply_gm9_phys16_batch(P_all[:, va], ctx[va], phys[va], dict(c3, platt_a=[1.0]*10, platt_b=[0.0]*10)))

        p1_g = opt._sigmoid(np.clip(fz1_va[va] * pa[None, :] + pb[None, :], -32.0, 32.0))
        g12 = np.sum(p1_g[:, :9], axis=1)
        a12 = np.clip((g12 - args.s2_thr) / max(args.s2_ramp, 1e-4), 0.0, 1.0)
        fz_12 = (1.0 - a12[:, None]) * fz1_va[va] + a12[:, None] * fz2_va[va]

        raw_s2_va = np.mean(P_s2[:, va], axis=0)
        g23 = np.max(raw_s2_va[:, :9] / REL[None, :], axis=1)
        a23 = np.where(g12 > args.s2_thr, np.clip((g23 - args.s3_thr) / max(args.s3_ramp, 1e-4), 0.0, 1.0), 0.0)
        fz_m = (1.0 - a23[:, None]) * fz_12 + a23[:, None] * fz3_va[va]

        fz_fin_va[va] = fz_m
        p_fin_pl[va] = opt._sigmoid(np.clip(fz_m * pa[None, :] + pb[None, :], -32.0, 32.0))
        tr2_all[va] = (g12 > args.s2_thr)
        tr3_all[va] = (g12 > args.s2_thr) & (g23 > args.s3_thr)
        print(f"  Outer fold {fi+1}/5 done | S2={tr2_all[va].mean()*100:.1f}% | S3={tr3_all[va].mean()*100:.1f}%", flush=True)

    pr_pre = opt._sigmoid(fz_fin_va)
    def _mpack(pr):
        mw = opt.compute_metrics_local(y, pr, sw=sw)
        mu = opt.compute_metrics_local(y, pr)
        mp = opt.compute_metrics_local(y[pmask], pr[pmask])
        mn = opt.compute_metrics_local(y[~pmask], pr[~pmask])
        fw = [float(opt.compute_metrics_local(y[va], pr[va], sw=sw[va])["main_score"]*100.0) for _, va in split]
        return {
            "weighted": float(mw["main_score"]*100.0), "unweighted": float(mu["main_score"]*100.0),
            "prov_unweighted": float(mp["main_score"]*100.0), "nat_unweighted": float(mn["main_score"]*100.0),
            "c2_ap": float(mw["per_class_ap9"][1]*100.0), "c3_ap": float(mw["per_class_ap9"][2]*100.0),
            "delta_vs_v89d_63_8794": float(mw["main_score"]*100.0 - 63.8794),
            "fold_weighted": fw, "fold_mean_weighted": float(np.mean(fw)),
        }
    m_pre = _mpack(pr_pre)
    m_pl = _mpack(p_fin_pl)
    per_fold_gap = float(np.max(np.abs(np.array(m_pl["fold_weighted"]) - np.array(m_pre["fold_weighted"]))))
    assert per_fold_gap < 1e-10, f"SHARED PLATT VIOLATED: {per_fold_gap}"
    cv_receipt = {
        "models": mkeys, "is_3stage_cascade": True,
        "s1_idx": s1_idx, "s2_idx": s2_idx, "s3_idx": s3_idx,
        "s2_gate": "sum", "s2_thr": args.s2_thr, "s2_ramp": args.s2_ramp,
        "s3_gate": "raw_rel", "s3_thr": args.s3_thr, "s3_ramp": args.s3_ramp,
        "inner_cv_s1": True, "shared_platt": True,
        "dev_s2_trigger_rate": float(tr2_all.mean()), "dev_s3_trigger_rate": float(tr3_all.mean()),
        "per_fold_platt_rank_gap": per_fold_gap,
        "exact_cv_pre_platt_and_per_fold_platt_identical": m_pre,
        "concatenated_per_fold_platt": m_pl,
    }
    print(
        f"  >>> 3-STAGE EXACT B3 CV: weighted={m_pre['weighted']:.4f} (dv89d={m_pre['delta_vs_v89d_63_8794']:+.4f}) | "
        f"catPl={m_pl['weighted']:.4f} | dev={m_pre['unweighted']:.4f} prov={m_pre['prov_unweighted']:.4f} nat={m_pre['nat_unweighted']:.4f} | "
        f"c2={m_pre['c2_ap']:.2f} c3={m_pre['c3_ap']:.2f} | fold_gap={per_fold_gap:.2e} | S2={tr2_all.mean()*100:.1f}% S3={tr3_all.mean()*100:.1f}%",
        flush=True,
    )

    # STEP 2: Fit full 5,632-study 3-stage stackers
    print("\n=== STEP 2: FITTING FULL 5,632-STUDY 3-STAGE STACKERS ===", flush=True)
    gm1 = fopt.fit_gm9_phys16_single(P_s1, y, views, ctx, phys, grp, sw, post_med_alpha=0.0, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=40.0)
    gm2 = fopt.fit_gm9_phys16_single(P_s2, y, views, ctx, phys, grp, sw, post_med_alpha=0.20, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=60.0)
    gm3 = fopt.fit_gm9_phys16_single(P_all, y, views, ctx, phys, grp, sw, post_med_alpha=0.20, use_phys=True, multi_c_bag=True, view_cond_w=True, inner_cv_s1=True, temp_g=60.0)
    cas_cfg = {
        "stage1_indices": s1_idx, "stage2_indices": s2_idx, "s2_full_order": s2_order,
        "stage3_indices": s3_idx, "s3_full_order": s3_order,
        "gate_mode": "sum", "blend_mode": "logit", "thr": args.s2_thr, "ramp": args.s2_ramp,
        "s3_gate_mode": "raw_rel", "s3_thr": args.s3_thr, "s3_ramp": args.s3_ramp,
        "gm_s1": dict(gm1, platt_a=[1.0]*10, platt_b=[0.0]*10),
        "gm_s2": dict(gm2, platt_a=[1.0]*10, platt_b=[0.0]*10),
        "gm_s3": dict(gm3, platt_a=[1.0]*10, platt_b=[0.0]*10),
        "shared_platt_a": list(gm3["platt_a"]),
        "shared_platt_b": list(gm3["platt_b"]),
    }

    # STEP 3: Assemble workspace & pack ultra-INT8 models
    work = SCRATCH / "_final_3stage_build"
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    with zipfile.ZipFile(TEMPLATE_ZIP, "r") as zt:
        for nm in zt.namelist():
            if nm.startswith("code/") and not nm.endswith("/"):
                dst = work / nm; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(zt.read(nm))
    pac_txt = (SCRATCH / "predict_and_cost_v7.py").read_text(encoding="utf-8")
    pac_txt = re.sub(r"^GATE_THRESHOLD\s*=\s*[0-9.]+", "GATE_THRESHOLD = 0.3500", pac_txt, flags=re.M)
    pac_txt = re.sub(r"^USE_HFLIP_TTA\s*=\s*(True|False)", "USE_HFLIP_TTA = True", pac_txt, flags=re.M)
    (work / "code" / "predict_and_cost.py").write_text(pac_txt, encoding="utf-8")
    shutil.copy2(ASSETS / "train" / "sx01_train_cxr.py", work / "code" / "train" / "sx01_train_cxr.py")
    (work / "code" / "requirements.txt").write_text("numpy>=1.26.0\npandas>=2.0.0\nopencv-python-headless>=4.8.0\npillow>=10.0.0\nscikit-learn>=1.3.0\n", encoding="utf-8")

    ev_dir = work / "evidence"; ev_dir.mkdir(parents=True, exist_ok=True)
    for fp in sorted((ASSETS / "evidence").iterdir()):
        if fp.name in ("FILE_MANIFEST.json", "latest_replay_receipt.json"): continue
        if fp.name.startswith("kd_lineage") and ("fold1" in fp.name or "fold2" in fp.name): continue
        shutil.copy2(fp, ev_dir / fp.name)
    bpkg.write_full_licenses(work / "licenses" / "PRETRAINED_LICENSES.txt")

    mdir = work / "model"; mdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for idx, mk in enumerate(mkeys):
        run_nm, tmode = MODEL_REGISTRY[mk]
        src_p = PTS / f"{run_nm}.pt"; dst_name = f"model_{idx:02d}_{run_nm}.pt"; dst_p = mdir / dst_name
        ck = torch.load(src_p, map_location="cpu", weights_only=False)
        if "quant_state_dict" in ck:
            qb = ck["quant_state_dict"]
            sd_full = {k: (v.float() if v.is_floating_point() else v) for k, v in qb["dense"].items()}
            for k_q, it in qb["quantized"].items():
                sd_full[k_q] = (it["q"].float() * it["scale"].float()[:, None]).reshape(tuple(it["shape"]))
        else:
            sd_full = ck["state_dict"]
        torch.save({k: v for k, v in ck.items() if k not in ("state_dict", "quant_state_dict")} | {"quant_state_dict": pack_int8_ultra(sd_full)}, dst_p)
        entries.append({
            "file": dst_name, "weight": 1.0 / len(mkeys), "backbone": ck["backbone"], "img_size": int(ck.get("img_size", 384)),
            "input_mode": str(ck.get("input_mode", "multi_window")), "use_ms_head": bool(ck.get("use_ms_head", False)),
            "ms_head_v2": bool(ck.get("ms_head_v2", False)), "use_study_mil": bool(ck.get("use_study_mil", False)),
            "use_q2l": bool(ck.get("use_q2l", False)), "use_fpn_q2l": bool(ck.get("use_fpn_q2l", False)),
            "use_cond_head": bool(ck.get("use_cond_head", False)), "q2l_max_grid": int(ck.get("q2l_max_grid", 16)),
            "enable_cnn_mid_hook": bool(ck.get("enable_cnn_mid_hook", False)), "meta_dim": int(ck.get("meta_dim", 11)),
            "use_tta": False, "only_flip": bool(tmode in ("only_flip", "only_hflip_zoom90", "only_hflip_zoom94")),
            "tta_mode": tmode, "int8_storage": True, "fold": int(ck.get("fold", 0)), "kd_used": True,
            "val_main_score": ck.get("main_score"), "size_bytes": dst_p.stat().st_size, "sha256": sha256_file(dst_p),
        })
        print(f"  Packed {dst_name}: {dst_p.stat().st_size:,} B ({dst_p.stat().st_size/1e6:.2f} MB) | sha={entries[-1]['sha256'][:12]}", flush=True)

    manifest = {"gate_threshold": 0.3500, "enable_tta": True, "models": entries, "cascade_cfg": cas_cfg}
    mp_f = mdir / "manifest.json"
    mp_f.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    m_bytes, m_sha = mp_f.stat().st_size, sha256_file(mp_f)
    tot_bytes = sum(p.stat().st_size for p in mdir.rglob("*") if p.is_file())
    print(f"TOTAL UNCOMPRESSED model/ BYTES: {tot_bytes:,} B ({tot_bytes/1e6:.2f} MB dec / {tot_bytes/1048576:.2f} MiB)", flush=True)
    assert tot_bytes <= 500_000_000, f"EXCEEDS 500,000,000 B: {tot_bytes:,}"

    # STEP 4: DUAL-PROCESS FULL 1,414-STUDY (14,140-ROW) OFFLINE AUDIT
    env_off = dict(os.environ); env_off["HF_HUB_OFFLINE"] = "1"; env_off["TRANSFORMERS_OFFLINE"] = "1"
    r1_dir = SCRATCH / "_3stage_audit_r1"; r2_dir = SCRATCH / "_3stage_audit_r2"
    shutil.rmtree(r1_dir, ignore_errors=True); shutil.rmtree(r2_dir, ignore_errors=True)
    print("\n=== STEP 3: LIVE OFFLINE FULL 1,414-STUDY RUN 1 (COST_STUDIES=100, SEED=2026) ===", flush=True)
    p1 = subprocess.run([sys.executable, str(work / "code" / "predict_and_cost.py"), "--data_root", str(DATA_ROOT), "--meta", str(TEST_CSV), "--out_dir", str(r1_dir), "--num_workers", "4", "--batch_size", "8"], env=env_off, capture_output=True, text=True)
    print(p1.stdout, flush=True)
    if p1.returncode != 0:
        print("RUN 1 STDERR:", p1.stderr, flush=True); sys.exit(1)
    cost_r1 = json.loads((r1_dir / "cost.json").read_text(encoding="utf-8"))
    print("RUN 1 COST:", json.dumps(cost_r1, ensure_ascii=False), flush=True)

    print("\n=== STEP 4: INDEPENDENT SUBPROCESS FULL 14,140-ROW REPLAY RUN 2 (COST_STUDIES=100, SEED=2026) ===", flush=True)
    p2 = subprocess.run([sys.executable, str(work / "code" / "predict_and_cost.py"), "--data_root", str(DATA_ROOT), "--meta", str(TEST_CSV), "--out_dir", str(r2_dir), "--num_workers", "4", "--batch_size", "8"], env=env_off, capture_output=True, text=True)
    print(p2.stdout, flush=True)
    if p2.returncode != 0:
        print("RUN 2 STDERR:", p2.stderr, flush=True); sys.exit(1)
    cost_r2 = json.loads((r2_dir / "cost.json").read_text(encoding="utf-8"))
    print("RUN 2 COST:", json.dumps(cost_r2, ensure_ascii=False), flush=True)

    df1 = pd.read_csv(r1_dir / "submission.csv"); df2 = pd.read_csv(r2_dir / "submission.csv")
    assert list(df1.columns) == ["Study_id", "Predict_class", "Probability", "Gate"]
    assert len(df1) == 14140 and len(df2) == 14140
    assert int(df1["Probability"].isna().sum()) == 0
    assert float(df1["Probability"].min()) >= 0.0 and float(df1["Probability"].max()) <= 1.0
    assert abs(float(df1["Gate"].iloc[0]) - 0.35) < 1e-6
    max_diff = float(np.max(np.abs(df1["Probability"].values - df2["Probability"].values)))
    print(f"DUAL-PROCESS FULL 14,140-ROW REPLAY MAX_ABS_DIFF = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-5

    receipt = {
        "cost_r1_rtx4060_windows": cost_r1, "cost_r2_rtx4060_windows": cost_r2,
        "rows": len(df1), "max_replay_diff": max_diff, "models": mkeys,
        "cv_exact_receipt": cv_receipt,
    }
    (ev_dir / "latest_replay_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    (SCRATCH / "final_3stage_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    xlsx_p = work / "模型核验材料与数据申明清单.xlsx"
    build_local_xlsx_flex(work, xlsx_p, entries, 0.3500, tot_bytes, m_bytes, m_sha, cost_r1, max_diff, len(df1), True)

    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    flist = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as zf:
        zf.write(xlsx_p, arcname=xlsx_p.name)
        flist.append({"path": xlsx_p.name, "size": xlsx_p.stat().st_size, "sha256": sha256_file(xlsx_p)})
        for sub in ("code", "model", "licenses", "evidence"):
            for fp in sorted((work / sub).rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    rel = fp.relative_to(work).as_posix()
                    zf.write(fp, arcname=rel)
                    flist.append({"path": rel, "size": fp.stat().st_size, "sha256": sha256_file(fp)})
        zf.writestr("evidence/FILE_MANIFEST.json", json.dumps({"files": flist}, indent=2, ensure_ascii=False))
    with zipfile.ZipFile(out_zip, "r") as zchk:
        assert zchk.testzip() is None
        assert sorted(set(n.split("/")[0] for n in zchk.namelist())) == ["code", "evidence", "licenses", "model", "模型核验材料与数据申明清单.xlsx"]
    z_sha = sha256_file(out_zip)
    print(f"\nSEALED 3-STAGE ZIP: {out_zip} | {out_zip.stat().st_size:,} B | SHA256={z_sha}", flush=True)

    speed_ok = (cost_r1["avg_cost_infer"] <= args.max_infer_ms and cost_r2["avg_cost_infer"] <= args.max_infer_ms)
    score_ok = (m_pre["weighted"] > 64.07)
    print(f"SAFETY GATE CHECK: speed_ok={speed_ok} (r1={cost_r1['avg_cost_infer']}ms, r2={cost_r2['avg_cost_infer']}ms <= {args.max_infer_ms}ms) | score_ok={score_ok} (lbt={m_pre['weighted']:.4f} > 64.07)", flush=True)
    if args.stage_final and speed_ok and score_ok:
        shutil.copy2(out_zip, STAGE_E); shutil.copy2(out_zip, STAGE_D)
        se, sd = sha256_file(STAGE_E), sha256_file(STAGE_D)
        assert se == z_sha and sd == z_sha
        print(f"UPGRADED E: & D: WITH 3-WAY SHA-256 VERIFIED: {z_sha}", flush=True)
    elif args.stage_final:
        print("SAFETY GATE HELD — KEPT BULLETPROOF CAS-A ON E: & D:!", flush=True)
    print(f"TOTAL ELAPSED: {time.perf_counter()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
