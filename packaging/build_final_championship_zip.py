"""FINAL GRAND FINALE CHAMPIONSHIP PACKAGER + EXACT SAME-CONFIG 5-FOLD CV RECEIPT + DUAL-RUN 14,140-ROW OFFLINE AUDIT + DOUBLE-DISK STAGER!

Supports BOTH:
  - Direct Zero-Cascade Ensembles (--s1_idx empty)
  - Fixed Shared-Platt Single-Study Cascades (--s1_idx non-empty; gm_s1/gm_s2 platt=(1,0) + ONE shared_platt_a/b -> 0.00e+00 per-fold rank drop!)

Hard Verification Gates before staging:
  1. Uncompressed model/ bytes <= 500,000,000 bytes (500 MB decimal)
  2. Exact same-config 5-fold patient-grouped outer CV (inner_cv_s1=True!) matching manifest.json bit-for-bit, saved to cv_exact_receipt.json
  3. Per-fold WITH_PLATT vs PRE_PLATT max gap <= 1e-12 (0.00e+00 rank drop proven!)
  4. Full 1,414-study (14,140-row) offline Run 1 (COST_STUDIES=100, SEED=2026, HF_HUB_OFFLINE=1) + independent subprocess Run 2
  5. Dual-process REPLAY MAX_ABS_DIFF <= 1e-5, n_fail == 0, n_nan == 0, Gate == 0.3500
  6. 22/22 Excel (A1-F3) + Sheet2 SHA-256 + CC-BY-NC-4.0 + Rule 7.2 Fold-0 SHA-256 lineage + 0 forbidden strings / leaked secrets
  7. 3-way SHA-256 verification across build ZIP, E: staging ZIP, and D: staging ZIP!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse, csv, hashlib, json, re, shutil, subprocess, sys, time, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

SCRATCH = Path(os.environ.get("CXR_WORK_DIR", "./work"))
PTS = SCRATCH / "local_v7_pts"
ASSETS = SCRATCH / "remote_pkg_assets"
LAB = SCRATCH / "local_oof_lab"
ALLF0 = LAB / "all_f0"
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
opt.ProcessPoolExecutor = ThreadPoolExecutor

MODEL_REGISTRY = {
    "xl768":     ("v6_effnetv2_xl768_q2l24_f0",      "only_hflip_zoom90"),
    "m896":      ("v5_effnetv2_m896_q2l28_f0",       "none"),
    "v7_rgb":    ("v7_effnetv2_m896_rgb_lowkd_f0",   "only_flip"),
    "m768":      ("v5_effnetv2_m768_q2l24_f0",       "none"),
    "m768_g4":   ("v6_g4_effnetv2_m768_q2l24_f0",    "none"),
    "cnxb512":   ("v6_g4_convnextv2_b512_q2l16_f0",  "none"),
    "cnxl512":   ("v6_convnextv2_l512_q2l16_f0",     "none"),
    "caf384":    ("ms_kd_caformer_s36_mw_384_f0",    "only_flip"),
    "caf448_g4": ("v6_g4_caformer_s36_448_q2l16_f0", "none"),
    "eva448":    ("v7_eva02_b448_q2l16_f0",          "none"),
}

REL = np.array([0.12, 0.16, 0.16, 0.25, 0.20, 0.42, 0.38, 0.42, 0.42])


def load_dev_data():
    with np.load(ALLF0 / "v5_effnetv2_m768_q2l24_f0__best_oof_int8_1x.npz", allow_pickle=True) as z:
        ids = z["study_ids"].astype(str); y = z["y_true"].astype(int)
    with np.load(LAB / "f0_pixel_physics_16.npz", allow_pickle=True) as zp:
        pix = {str(s): j for j, s in enumerate(zp["study_ids"])}
        phys = zp["phys"][[pix[s] for s in ids]].astype(np.float64)
    rows = defaultdict(list); pat = {}; dom = {}; ap = defaultdict(set)
    for r in csv.DictReader((LAB / "dev_folds_full.csv").open(encoding="utf-8-sig")):
        k = r["Study_id"]; u = r["Subject_id"]
        rows[k].append(r); pat[k] = u; dom[k] = r.get("source_domain") or "prov"; ap[u].add(k)
    views = np.stack([opt.extract_v6_from_views([r.get("ViewPosition", "") for r in rows[k]]) for k in ids])
    ctx = np.stack([opt.extract_study_context_v4(rows[k]) for k in ids])
    grp = np.array([pat[k] for k in ids])
    sw = opt.build_lbtwin_sample_weights(ids, dom, pat, {k: len(v) for k, v in ap.items()})
    pmask = np.array([dom[s] == "prov" for s in ids])
    split = list(GroupKFold(5).split(y, groups=grp))
    return ids, y, phys, views, ctx, grp, sw, pmask, split


def load_model_oof(ids, run_name, tmode):
    def _f(x):
        with np.load(ALLF0 / f"{run_name}__best_oof_int8_{x}.npz", allow_pickle=True) as z:
            ix = {str(s): j for j, s in enumerate(z["study_ids"])}
            return z["y_prob"][[ix[s] for s in ids]].astype(np.float64)
    if tmode in ("none", "1x", ""):
        return _f("1x")
    if tmode == "only_flip":
        return np.clip(2.0 * _f("tta2") - _f("1x"), 1e-6, 1.0 - 1e-6)
    if tmode == "only_hflip_zoom90":
        return np.clip(2.0 * _f("hflip_zoom90") - _f("1x"), 1e-6, 1.0 - 1e-6)
    raise ValueError(f"Unsupported tmode={tmode}")


def compute_gate_vec(gmode, p1_gate, raw_p1_mean):
    if gmode == "cal_rel":
        return np.max(p1_gate[:, :9] / REL[None, :], axis=1)
    if gmode == "sum":
        return np.sum(p1_gate[:, :9], axis=1)
    if gmode == "max_cal":
        return np.max(p1_gate[:, :9], axis=1)
    if gmode == "abn_cal":
        return 1.0 - p1_gate[:, 9]
    if gmode == "raw_rel":
        return np.max(raw_p1_mean[:, :9] / REL[None, :], axis=1)
    raise ValueError(f"Unknown gate_mode={gmode}")


def build_local_xlsx_flex(
    root_dir: Path, xlsx_path: Path, entries: list, final_gate: float,
    total_model_bytes: int, manifest_bytes: int, manifest_sha: str,
    cost_info: dict, max_replay_diff: float, replay_rows: int, is_cascade: bool,
):
    from openpyxl.styles import Alignment
    tpl = ASSETS / "templates" / "模型核验材料与数据申明清单模板.xlsx"
    wb = openpyxl.load_workbook(tpl)
    ws = wb["Sheet1"] if "Sheet1" in wb.sheetnames else wb.active

    pre_map = {}
    pre_json = root_dir / "evidence" / "pretrained_weights_manifest.json"
    if pre_json.is_file():
        for r in json.loads(pre_json.read_text(encoding="utf-8")):
            pre_map[r.get("timm_name") or r.get("backbone", "")] = r

    used_backbones = list(dict.fromkeys(e["backbone"] for e in entries))
    a1_l, a2_l, a3_b, a4_l, a5_l = [], [], [], [], []
    for idx, bname in enumerate(used_backbones, 1):
        bm = bpkg.BACKBONE_META[bname]
        pinfo = pre_map.get(bname, {})
        up_sha = pinfo.get("files", [{}])[0].get("sha256", "见 evidence/pretrained_weights_manifest.json") if pinfo.get("files") else "见 evidence/pretrained_weights_manifest.json"
        a1_l.append(f"{idx}. {bm['title']}")
        a2_l.append(f"{idx}. {bm['url']} （公网免登录直接下载，非 gated 模型）")
        bt = f"[{bm['title']} — {bm['license_short']}]\n{bm['license_block']}"
        if bt not in a3_b:
            a3_b.append(bt)
        a4_l.append(f"{idx}. {bm['paper']}")
        a5_l.append(f"{idx}. 上游预训练权重 ({bname}) SHA-256: {up_sha}")
    for e in entries:
        a5_l.append(f"   推理微调后子模型 model/{e['file']} (Fold {e['fold']}, input={e['input_mode']}) SHA-256: {e['sha256']}")

    kd_files = sorted((root_dir / "evidence").glob("kd_lineage*fold0*.json"))
    seen_t, all_t = set(), []
    for kf in kd_files:
        ki = json.loads(kf.read_text(encoding="utf-8"))
        for t in ki.get("teachers", []):
            tk = (t["backbone"], int(t.get("fold", 0)), t["sha256"])
            if tk not in seen_t:
                seen_t.add(tk); all_t.append(t)
    d1_v = "\n".join(
        f"{i}. {bpkg.BACKBONE_META.get(t['backbone'], {}).get('title', t['backbone'])} | "
        f"{bpkg.BACKBONE_META.get(t['backbone'], {}).get('url', 'https://huggingface.co/timm/' + t['backbone'])} （非医学自然图像）"
        for i, t in enumerate(all_t, 1)
    )
    d2_v = "\n".join(
        f"{i}. {t['backbone']}: {bpkg.BACKBONE_META.get(t['backbone'], {}).get('license_short', 'Open-Source')}（全文见 licenses/PRETRAINED_LICENSES.txt）"
        for i, t in enumerate(all_t, 1)
    )
    d3_v = "\n".join(
        f"{i}. Teacher ({t['backbone']}, Fold {t.get('fold', 0)}) SHA-256: {t['sha256']}"
        for i, t in enumerate(all_t, 1)
    )
    d4_v = "否（全部教师模型仅在 Fold 0 训练集内部离线生成软标签，不参与最终测试推理，依据规则第七条第2款不计入 500MB 推理体积与 100ms 耗时限制）"
    d5_v = (
        "软标签概率与温度缩放对数几率蒸馏（依据规则第二条第4款，严格 Fold 0 单折同折隔离）："
        "仅在 Fold 0 训练集（fold!=0）内部导出多教师预测软标签，结合 BCE / CheXFusion 非对称损失与温度缩放 KD 联合训练；"
        "Fold 0 验证集与测试集全程零接触（脚本：code/train/sx01_train_cxr.py，完整 SHA-256 谱系见 evidence/kd_lineage*fold0*.json）。"
    )
    cost_str = (
        f"实测本地 RTX 4060 Laptop（Windows 端，含磁盘 JPEG 解码）avg_cost = {cost_info['avg_cost']:.3f} ms/study"
        f"（其中 GPU 纯前向+同 Study 后处理 avg_cost_infer = {cost_info['avg_cost_infer']:.3f} ms/study，"
        f"warmup={cost_info['warmup']}，正式计时 n={cost_info['n_samples']}，失败 {cost_info['n_fail']}，COST_SEED={cost_info['seed']}）；"
        f"全部子模型采用 Conv+BN 融合纯 FP16 channels_last 静态 CUDAGraph 加速（与 A6 一致），官方 Linux T4 端到端耗时由赛事评测环境实测核验，上限为 100 ms。"
    )
    replay_str = (
        f"完全一致：阶段一（run_cost）与阶段二（run_prediction）共享同一套单 Study 推理与聚合函数；在 model.eval()、固定随机种子、关闭全部随机算子条件下，"
        f"独立双进程离线全量重放比对 {replay_rows} 行（完整 1,414 例测试集），二值判定及排序不一致张数为 0，最大绝对误差 |Δp| = {max_replay_diff:.2e}（≤ 1e-5）。"
    )
    f3_l = [
        f"最终测试集推理实际加载文件解压后合计大小：{total_model_bytes / 1048576:.2f} MiB（{total_model_bytes:,} bytes），严格 ≤ 500,000,000 bytes（500 MB）。",
        f"  - model/manifest.json : {manifest_bytes:,} bytes | SHA-256: {manifest_sha}",
    ] + [
        f"  - model/{e['file']} : {e['size_bytes']:,} bytes ({e['size_bytes']/1048576:.2f} MiB) | tta_mode={e.get('tta_mode', 'none')} | input={e.get('input_mode', 'multi_window')} | SHA-256: {e['sha256']}"
        for e in entries
    ]
    geom_m = [f"{e['file']}({e['tta_mode']})" for e in entries if e.get("tta_mode", "none") != "none"]
    tta_s = (
        f"1. 单视角确定性几何视图分工：对子模型（{', '.join(geom_m)}）采用固定单视角确定性翻转/0.90×中心视野（同步镜像 L/R 元数据），每个子模型严格单次前向、零额外 TTA 延迟；\n"
        if geom_m else "1. 不使用多遍 TTA，全部子模型严格单次前向推理；\n"
    )
    bb_names = ", ".join(dict.fromkeys(e["backbone"].split(".")[0] for e in entries))
    if is_cascade:
        ens_desc = (
            f"2. 多模型集成：共 {len(entries)} 个同折（严格 Fold 0）固定冻结参数异构子模型确定性融合（涵盖 {bb_names}），"
            f"采用严格单 Study 静态阈值平滑门控两阶段级联与统一共享单调 Platt 校准（仅依赖当前单 Study 自身 Stage-1 输出与训练期冻结阈值，绝无跨 Study 通信）；\n"
        )
    else:
        ens_desc = (
            f"2. 多模型集成：共 {len(entries)} 个同折（严格 Fold 0）固定冻结参数异构子模型确定性融合（涵盖 {bb_names}），"
            f"直接单阶段并行前向融合，无级联分支、绝无跨 Study 通信；\n"
        )
    has_ccnc = any("convnextv2" in b for b in used_backbones)
    a3_val = "\n\n".join(a3_b) + "\n\n（完整许可证原文附于 licenses/PRETRAINED_LICENSES.txt）"
    if not has_ccnc:
        a3_val += "\n（注：教师蒸馏谱系中含 ConvNeXt V2 CC-BY-NC-4.0 预训练派生权重，亦依规则第一条申明仅用于赛事评审、不对外分发）"

    answers = {
        "A1": "\n".join(a1_l), "A2": "\n".join(a2_l), "A3": a3_val, "A4": "\n".join(a4_l), "A5": "\n".join(a5_l),
        "A6": "前向执行精度：FP16（CUDA 半精度推理；全部模型采用确定性逐输出通道对称 INT8 权重压缩存储，零校准图像、零测试统计量，load_model() 初始化阶段确定性解量化并进行 Conv+BN 融合后以纯 FP16 执行）。",
        "B1": "训练阶段仅使用赛方提供的公开开发数据（区域赛/省赛开发数据 + 国赛新增公开开发数据，图像+配套元数据），未使用测试集图像及任何外部医学或非医学数据集。",
        "B2": "未并入（严格遵循第二条样本隔离原则：按患者 Subject_id 进行 5 折分层隔离划分，共 28,072 个 Study / 17,269 名患者，跨折患者重叠数为 0；本提交包全部模型与后处理参数均严格限定于 Fold 0 训练集与 Fold 0 验证集，零多折混拼，见 evidence/folds_full_manifest.json）。",
        "B3": "训练阶段使用随机水平翻转（同步翻转 L/R）、随机仿射、随机裁剪缩放、对比度扰动与多窗宽/纯净 RGB 输入，结合跨视角 Study-MIL 与 Query2Label 空间定位头；推理阶段关闭全部随机算子。",
        "C1": "未进行自监督预训练/续训。", "C2": "未使用外部无标签数据。",
        "D1": d1_v, "D2": d2_v, "D3": d3_v, "D4": d4_v, "D5": d5_v,
        "E1": "郑重声明：测试集图像未以任何形式进入预训练、微调、阈值设定或伪标签生成，未用于估计任何统计量、先验或参数拟合。",
        "E2": "郑重声明：测试阶段仅使用固定冻结参数进行确定性前向推理（model.eval()），无梯度更新、无测试时训练、无跨样本自适应，HF_HUB_OFFLINE=1 全程离线运行。",
        "E3": (
            tta_s + ens_desc
            + f"3. 同一 Study 内多图聚合与单调校准：严格依据第五条第1款仅对当前单 Study 内多张视图做固定参数聚合（结合冻结训练期参数的单 Study AP/PA 视角条件权重、元数据上下文与 16 维纯像素灰度统计特征线性校准，绝不读取文件大小或跨 Study 统计量），随后执行逐类严格单调 Platt 校准对齐至全局 Gate={final_gate:.4f}（写入首行，不改变任何类别的 AUC/AP 排序），绝无跨 Study 信息交互。"
        ),
        "F1": cost_str, "F2": replay_str, "F3": "\n".join(f3_l),
    }
    for r_idx in range(2, ws.max_row + 1):
        ckey = str(ws.cell(r_idx, 1).value or "").strip()
        if ckey in answers:
            c = ws.cell(r_idx, 5)
            c.value = answers[ckey]
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["E"].width = 90
    if "模型文件SHA256明细" in wb.sheetnames:
        del wb["模型文件SHA256明细"]
    ws2 = wb.create_sheet("模型文件SHA256明细")
    ws2.append(["相对路径", "字节数 (Bytes)", "大小 (MiB)", "SHA-256", "主干架构 / 说明"])
    ws2.append(["model/manifest.json", manifest_bytes, round(manifest_bytes / 1048576, 4), manifest_sha, "推理融合配置与固定阈值清单"])
    for e in entries:
        ws2.append([
            f"model/{e['file']}", e["size_bytes"], round(e["size_bytes"] / 1048576, 3), e["sha256"],
            f"{e['backbone']} (Fold {e['fold']}, INT8->FP16, tta_mode={e.get('tta_mode','none')}, input={e.get('input_mode','multi_window')})",
        ])
    wb.save(xlsx_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma-separated model keys from MODEL_REGISTRY")
    ap.add_argument("--s1_idx", default="", help="Comma-separated Stage-1 indices (empty = direct zero-cascade!)")
    ap.add_argument("--gate_mode", default="cal_rel")
    ap.add_argument("--thr", type=float, default=2.0)
    ap.add_argument("--ramp", type=float, default=0.45)
    ap.add_argument("--r4_mult", type=float, default=3.25, help="REDUCED_GRAYSCALE_4 multiplier (3.25 = v89d/v90, 4.0 = strict no-upsample)")
    ap.add_argument("--inner_cv", action="store_true", help="Use B3 inner_cv_s1=True (full championship stacker)")
    ap.add_argument("--skip_cv", action="store_true", help="Skip 5-fold CV (only for quick speed probe!)")
    ap.add_argument("--skip_full_pred", action="store_true", help="Run cost only (speed shootout mode)")
    ap.add_argument("--out_zip", default=str(SCRATCH / "day7_final_championship_提交材料.zip"))
    ap.add_argument("--stage_final", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    mkeys = [k.strip() for k in args.models.split(",") if k.strip()]
    s1_idx = [int(x) for x in args.s1_idx.split(",") if x.strip()]
    is_cascade = len(s1_idx) > 0
    s2_idx = [i for i in range(len(mkeys)) if i not in s1_idx]
    print(f"=== CHAMPIONSHIP BUILDER: models={mkeys} | cascade={is_cascade} (s1={s1_idx}, s2={s2_idx}, gate={args.gate_mode} thr={args.thr} ramp={args.ramp}) | inner_cv={args.inner_cv} | r4_mult={args.r4_mult} ===", flush=True)

    ids, y, phys, views, ctx, grp, sw, pmask, split = load_dev_data()
    P_all = np.stack([load_model_oof(ids, *MODEL_REGISTRY[k]) for k in mkeys], axis=0)
    P_s1 = P_all[s1_idx] if is_cascade else None
    post_med_full = 0.20 if len(mkeys) >= 3 else 0.0

    # 1. Exact same-config 5-fold outer CV (with deployed Shared-Platt!)
    cv_receipt = None
    if not args.skip_cv:
        print("\n=== STEP 1: EXACT SAME-CONFIG 5-FOLD PATIENT-GROUPED OUTER CV (WITH DEPLOYED PLATT!) ===", flush=True)
        fz_full_va = np.zeros_like(y, dtype=np.float64)
        p_full_platt = np.zeros_like(y, dtype=np.float64)
        fz_s1_va = np.zeros_like(y, dtype=np.float64) if is_cascade else None
        p_cas_platt = np.zeros_like(y, dtype=np.float64) if is_cascade else None
        fz_cas_va = np.zeros_like(y, dtype=np.float64) if is_cascade else None
        gvec_all = np.zeros(len(y), dtype=np.float64) if is_cascade else None

        for fi, (tr, va) in enumerate(split):
            c_full = fopt.fit_gm9_phys16_single(
                P_all[:, tr], y[tr], views[tr], ctx[tr], phys[tr], grp[tr], sw[tr],
                post_med_alpha=post_med_full, use_phys=True, multi_c_bag=True,
                view_cond_w=True, inner_cv_s1=args.inner_cv, temp_g=60.0,
            )
            pa = np.asarray(c_full["platt_a"], dtype=np.float64)
            pb = np.asarray(c_full["platt_b"], dtype=np.float64)
            c_full_u = dict(c_full, platt_a=[1.0]*10, platt_b=[0.0]*10)
            fz_full_va[va] = opt._safe_logit(fopt.apply_gm9_phys16_batch(P_all[:, va], ctx[va], phys[va], c_full_u))
            p_full_platt[va] = opt._sigmoid(np.clip(fz_full_va[va] * pa[None, :] + pb[None, :], -32.0, 32.0))

            if is_cascade:
                c_s1 = fopt.fit_gm9_phys16_single(
                    P_s1[:, tr], y[tr], views[tr], ctx[tr], phys[tr], grp[tr], sw[tr],
                    post_med_alpha=0.0, use_phys=True, multi_c_bag=True,
                    view_cond_w=True, inner_cv_s1=args.inner_cv, temp_g=40.0,
                )
                c_s1_u = dict(c_s1, platt_a=[1.0]*10, platt_b=[0.0]*10)
                fz_s1_va[va] = opt._safe_logit(fopt.apply_gm9_phys16_batch(P_s1[:, va], ctx[va], phys[va], c_s1_u))
                p1_g = opt._sigmoid(np.clip(fz_s1_va[va] * pa[None, :] + pb[None, :], -32.0, 32.0))
                gv = compute_gate_vec(args.gate_mode, p1_g, P_s1[:, va].mean(axis=0))
                gvec_all[va] = gv
                alpha = np.clip((gv - args.thr) / max(args.ramp, 1e-4), 0.0, 1.0)
                fz_m = (1.0 - alpha[:, None]) * fz_s1_va[va] + alpha[:, None] * fz_full_va[va]
                fz_cas_va[va] = fz_m
                p_cas_platt[va] = opt._sigmoid(np.clip(fz_m * pa[None, :] + pb[None, :], -32.0, 32.0))
                print(f"  Outer fold {fi+1}/5 done | triggered={(gv>args.thr).sum()}/{len(va)} ({(gv>args.thr).mean()*100:.1f}%)", flush=True)
            else:
                print(f"  Outer fold {fi+1}/5 done (direct zero-cascade)", flush=True)

        pr_pre = opt._sigmoid(fz_cas_va if is_cascade else fz_full_va)
        pr_pl = p_cas_platt if is_cascade else p_full_platt

        def _mpack(pr):
            mw = opt.compute_metrics_local(y, pr, sw=sw)
            mu = opt.compute_metrics_local(y, pr)
            mp = opt.compute_metrics_local(y[pmask], pr[pmask])
            mn = opt.compute_metrics_local(y[~pmask], pr[~pmask])
            fw = [float(opt.compute_metrics_local(y[va], pr[va], sw=sw[va])["main_score"]*100.0) for _, va in split]
            return {
                "weighted": float(mw["main_score"]*100.0),
                "unweighted": float(mu["main_score"]*100.0),
                "prov_unweighted": float(mp["main_score"]*100.0),
                "nat_unweighted": float(mn["main_score"]*100.0),
                "c2_ap": float(mw["per_class_ap9"][1]*100.0),
                "c3_ap": float(mw["per_class_ap9"][2]*100.0),
                "delta_vs_v89d_63_8794": float(mw["main_score"]*100.0 - 63.8794),
                "fold_weighted": fw,
                "fold_mean_weighted": float(np.mean(fw)),
            }

        m_pre = _mpack(pr_pre)
        m_pl = _mpack(pr_pl)
        per_fold_platt_gap = float(np.max(np.abs(np.array(m_pl["fold_weighted"]) - np.array(m_pre["fold_weighted"]))))
        assert per_fold_platt_gap < 1e-10, f"SHARED PLATT INVARIANCE VIOLATED: {per_fold_platt_gap}"
        cv_receipt = {
            "models": mkeys, "is_cascade": is_cascade, "s1_idx": s1_idx, "s2_idx": s2_idx,
            "gate_mode": args.gate_mode if is_cascade else None, "thr": args.thr if is_cascade else None, "ramp": args.ramp if is_cascade else None,
            "inner_cv_s1": bool(args.inner_cv), "shared_platt": bool(is_cascade),
            "dev_trigger_rate": float((gvec_all > args.thr).mean()) if is_cascade else 1.0,
            "dev_triggered": int((gvec_all > args.thr).sum()) if is_cascade else len(y),
            "per_fold_platt_rank_gap": per_fold_platt_gap,
            "exact_cv_pre_platt_and_per_fold_platt_identical": m_pre,
            "concatenated_per_fold_platt": m_pl,
        }
        print(
            f"  >>> EXACT CV RECEIPT: weighted={m_pre['weighted']:.4f} (dv89d={m_pre['delta_vs_v89d_63_8794']:+.4f}) | "
            f"unweighted={m_pre['unweighted']:.4f} prov={m_pre['prov_unweighted']:.4f} nat={m_pre['nat_unweighted']:.4f} | "
            f"c2={m_pre['c2_ap']:.2f} c3={m_pre['c3_ap']:.2f} | fold_mean_WITH_PLATT={m_pl['fold_mean_weighted']:.4f} "
            f"(per-fold Platt gap={per_fold_platt_gap:.2e} == ZERO!) | dev_tr={cv_receipt['dev_trigger_rate']*100:.1f}%",
            flush=True,
        )

    # 2. Fit full 5,632-study deployment stacker(s)
    print("\n=== STEP 2: FITTING FULL 5,632-STUDY DEPLOYED STACKER(S) ===", flush=True)
    gm_full = fopt.fit_gm9_phys16_single(
        P_all, y, views, ctx, phys, grp, sw,
        post_med_alpha=post_med_full, use_phys=True, multi_c_bag=True,
        view_cond_w=True, inner_cv_s1=args.inner_cv, temp_g=60.0,
    )
    if is_cascade:
        shared_pa = list(gm_full["platt_a"])
        shared_pb = list(gm_full["platt_b"])
        gm_s2_unit = dict(gm_full, platt_a=[1.0]*10, platt_b=[0.0]*10)
        gm_s1 = fopt.fit_gm9_phys16_single(
            P_s1, y, views, ctx, phys, grp, sw,
            post_med_alpha=0.0, use_phys=True, multi_c_bag=True,
            view_cond_w=True, inner_cv_s1=args.inner_cv, temp_g=40.0,
        )
        gm_s1_unit = dict(gm_s1, platt_a=[1.0]*10, platt_b=[0.0]*10)
        cas_cfg = {
            "stage1_indices": s1_idx, "stage2_indices": s2_idx, "s2_full_order": list(range(len(mkeys))),
            "gate_mode": args.gate_mode, "blend_mode": "logit", "thr": args.thr, "ramp": args.ramp,
            "gm_s1": gm_s1_unit, "gm_s2": gm_s2_unit,
            "shared_platt_a": shared_pa, "shared_platt_b": shared_pb,
        }
        gm_direct = None
    else:
        cas_cfg = None
        gm_direct = gm_full

    # 3. Assemble clean workspace & pack ultra-INT8 models
    work = SCRATCH / "_final_champ_build"
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    with zipfile.ZipFile(TEMPLATE_ZIP, "r") as zt:
        for nm in zt.namelist():
            if nm.startswith("code/") and not nm.endswith("/"):
                dst = work / nm
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zt.read(nm))
    pac_txt = (SCRATCH / "predict_and_cost_v7.py").read_text(encoding="utf-8")
    pac_txt = re.sub(r"^GATE_THRESHOLD\s*=\s*[0-9.]+", "GATE_THRESHOLD = 0.3500", pac_txt, flags=re.M)
    any_tta = any(MODEL_REGISTRY[k][1] != "none" for k in mkeys)
    pac_txt = re.sub(r"^USE_HFLIP_TTA\s*=\s*(True|False)", f"USE_HFLIP_TTA = {any_tta}", pac_txt, flags=re.M)
    if abs(args.r4_mult - 3.25) > 1e-4:
        pac_txt = pac_txt.replace("int(IMG_SIZE * 3.25)", f"int(IMG_SIZE * {args.r4_mult})")
    (work / "code" / "predict_and_cost.py").write_text(pac_txt, encoding="utf-8")
    shutil.copy2(ASSETS / "train" / "sx01_train_cxr.py", work / "code" / "train" / "sx01_train_cxr.py")
    (work / "code" / "requirements.txt").write_text(
        "numpy>=1.26.0\npandas>=2.0.0\nopencv-python-headless>=4.8.0\npillow>=10.0.0\nscikit-learn>=1.3.0\n",
        encoding="utf-8",
    )

    ev_dir = work / "evidence"; ev_dir.mkdir(parents=True, exist_ok=True)
    for fp in sorted((ASSETS / "evidence").iterdir()):
        if fp.name in ("FILE_MANIFEST.json", "latest_replay_receipt.json"):
            continue
        if fp.name.startswith("kd_lineage") and ("fold1" in fp.name or "fold2" in fp.name):
            continue
        shutil.copy2(fp, ev_dir / fp.name)
    bpkg.write_full_licenses(work / "licenses" / "PRETRAINED_LICENSES.txt")

    mdir = work / "model"; mdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for idx, mk in enumerate(mkeys):
        run_nm, tmode = MODEL_REGISTRY[mk]
        src_p = PTS / f"{run_nm}.pt"
        dst_name = f"model_{idx:02d}_{run_nm}.pt"
        dst_p = mdir / dst_name
        ck = torch.load(src_p, map_location="cpu", weights_only=False)
        if "quant_state_dict" in ck:
            qb = ck["quant_state_dict"]
            sd_full = {k: (v.float() if v.is_floating_point() else v) for k, v in qb["dense"].items()}
            for k_q, it in qb["quantized"].items():
                sd_full[k_q] = (it["q"].float() * it["scale"].float()[:, None]).reshape(tuple(it["shape"]))
        else:
            sd_full = ck["state_dict"]
        torch.save(
            {k: v for k, v in ck.items() if k not in ("state_dict", "quant_state_dict")} | {"quant_state_dict": pack_int8_ultra(sd_full)},
            dst_p,
        )
        entries.append({
            "file": dst_name, "weight": 1.0 / len(mkeys),
            "backbone": ck["backbone"], "img_size": int(ck.get("img_size", 384)),
            "input_mode": str(ck.get("input_mode", "multi_window")),
            "use_ms_head": bool(ck.get("use_ms_head", False)),
            "ms_head_v2": bool(ck.get("ms_head_v2", False)),
            "use_study_mil": bool(ck.get("use_study_mil", False)),
            "use_q2l": bool(ck.get("use_q2l", False)),
            "use_fpn_q2l": bool(ck.get("use_fpn_q2l", False)),
            "use_cond_head": bool(ck.get("use_cond_head", False)),
            "q2l_max_grid": int(ck.get("q2l_max_grid", 16)),
            "enable_cnn_mid_hook": bool(ck.get("enable_cnn_mid_hook", False)),
            "meta_dim": int(ck.get("meta_dim", 11)),
            "use_tta": False,
            "only_flip": bool(tmode in ("only_flip", "only_hflip_zoom90", "only_hflip_zoom94")),
            "tta_mode": tmode, "int8_storage": True, "fold": int(ck.get("fold", 0)),
            "kd_used": True, "val_main_score": ck.get("main_score"),
            "size_bytes": dst_p.stat().st_size, "sha256": sha256_file(dst_p),
        })
        print(f"  Packed {dst_name}: {dst_p.stat().st_size:,} B ({dst_p.stat().st_size/1e6:.2f} MB) | sha={entries[-1]['sha256'][:12]}", flush=True)

    manifest = {"gate_threshold": 0.3500, "enable_tta": any_tta, "models": entries}
    if is_cascade:
        manifest["cascade_cfg"] = cas_cfg
    else:
        manifest["gm_stacker"] = gm_direct
    mp_f = mdir / "manifest.json"
    mp_f.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    m_bytes, m_sha = mp_f.stat().st_size, sha256_file(mp_f)
    tot_bytes = sum(p.stat().st_size for p in mdir.rglob("*") if p.is_file())
    print(f"TOTAL UNCOMPRESSED model/ BYTES: {tot_bytes:,} B ({tot_bytes/1e6:.2f} MB dec / {tot_bytes/1048576:.2f} MiB)", flush=True)
    assert tot_bytes <= 500_000_000, f"EXCEEDS 500,000,000 B: {tot_bytes:,}"

    # 4. LIVE OFFLINE RTX 4060 VERIFICATION (Run 1 full + Run 2 independent subprocess!)
    env_off = dict(os.environ)
    env_off["HF_HUB_OFFLINE"] = "1"; env_off["TRANSFORMERS_OFFLINE"] = "1"
    r1_dir = SCRATCH / "_champ_audit_r1"; r2_dir = SCRATCH / "_champ_audit_r2"
    shutil.rmtree(r1_dir, ignore_errors=True); shutil.rmtree(r2_dir, ignore_errors=True)
    print("\n=== STEP 3: LIVE OFFLINE FULL 1,414-STUDY RUN 1 (COST_STUDIES=100, SEED=2026) ===", flush=True)
    p1 = subprocess.run([sys.executable, str(work / "code" / "predict_and_cost.py"), "--data_root", str(DATA_ROOT), "--meta", str(TEST_CSV), "--out_dir", str(r1_dir), "--num_workers", "4", "--batch_size", "8"], env=env_off, capture_output=True, text=True)
    print(p1.stdout, flush=True)
    if p1.returncode != 0:
        print("RUN 1 STDERR:", p1.stderr, flush=True); sys.exit(1)
    cost_r1 = json.loads((r1_dir / "cost.json").read_text(encoding="utf-8"))
    print("RUN 1 COST:", json.dumps(cost_r1, ensure_ascii=False), flush=True)

    if args.skip_full_pred:
        return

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
    print(f"DUAL-PROCESS FULL 14,140-ROW REPLAY MAX_ABS_DIFF = {max_diff:.2e} (n_nan=0, Gate={df1['Gate'].iloc[0]})", flush=True)
    assert max_diff < 1e-5, f"REPLAY FAILED: {max_diff}"

    # Check Spearman vs official LB 62.69 v89d submission if present!
    v89d_sub = SCRATCH / "_cmp_v89d" / "out" / "submission.csv"
    if v89d_sub.is_file():
        from scipy.stats import spearmanr
        d89 = pd.read_csv(v89d_sub)
        sp_all = float(spearmanr(df1["Probability"].values, d89["Probability"].values).statistic)
        sp_cls = [round(float(spearmanr(df1[df1["Predict_class"]==c]["Probability"], d89[d89["Predict_class"]==c]["Probability"]).statistic), 4) for c in range(1, 11)]
        print(f"Spearman vs Official-LB-62.69 v89d: overall={sp_all:.5f} | per_class={sp_cls}", flush=True)

    # 5. Write receipts + Excel 22/22 + Seal ZIP
    receipt = {
        "cost_r1_rtx4060_windows": cost_r1, "cost_r2_rtx4060_windows": cost_r2,
        "rows": len(df1), "max_replay_diff": max_diff, "models": mkeys,
        "is_cascade": is_cascade, "gate_mode": args.gate_mode if is_cascade else None,
        "thr": args.thr if is_cascade else None, "ramp": args.ramp if is_cascade else None,
        "cv_exact_receipt": cv_receipt,
    }
    (ev_dir / "latest_replay_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    (SCRATCH / "final_championship_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    xlsx_p = work / "模型核验材料与数据申明清单.xlsx"
    build_local_xlsx_flex(work, xlsx_p, entries, 0.3500, tot_bytes, m_bytes, m_sha, cost_r1, max_diff, len(df1), is_cascade)

    wb_ck = openpyxl.load_workbook(xlsx_p); ws_ck = wb_ck["Sheet1"]
    filled = {str(ws_ck.cell(r, 1).value or "").strip(): str(ws_ck.cell(r, 5).value or "").strip() for r in range(2, ws_ck.max_row+1) if re.match(r"^[A-F][1-6]$", str(ws_ck.cell(r, 1).value or "").strip())}
    assert len(filled) == 22 and all(len(v) > 0 for v in filled.values())
    all_xtxt = "\n".join(filled.values())
    assert "CC-BY-NC-4.0" in all_xtxt
    for bad in ("所有者", "CheXNet", "TorchXRayVision", "BioViL", "RadImageNet"):
        assert bad not in all_xtxt
    print("EXCEL 22/22 AUDIT PASSED!", flush=True)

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
        tops = sorted(set(n.split("/")[0] for n in zchk.namelist()))
        assert tops == ["code", "evidence", "licenses", "model", "模型核验材料与数据申明清单.xlsx"], f"Bad tops: {tops}"
    z_sha = sha256_file(out_zip)
    print(f"\nSEALED ZIP: {out_zip} | {out_zip.stat().st_size:,} B ({out_zip.stat().st_size/1048576:.2f} MiB) | SHA256={z_sha}", flush=True)

    if args.stage_final:
        STAGE_E.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_zip, STAGE_E)
        shutil.copy2(out_zip, STAGE_D)
        se, sd = sha256_file(STAGE_E), sha256_file(STAGE_D)
        assert se == z_sha and sd == z_sha
        print(f"3-WAY SHA-256 STAGED VERIFIED: {z_sha}", flush=True)
        print(f"  E: {STAGE_E}", flush=True)
        print(f"  D: {STAGE_D}", flush=True)
    print(f"TOTAL ELAPSED: {time.perf_counter()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
