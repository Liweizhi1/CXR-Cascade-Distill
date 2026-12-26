<div align="center">

# CXR-Cascade-Distill

**Multi-Generation Knowledge Distillation, Cross-View Query2Label & 3-Stage CUDAGraph Cascade for Multi-Label Chest X-Ray Diagnosis**

🏆 **2026 National Collegiate Computer Capability Challenge (NCCCU) — AI Track National First Prize (国家一等奖)** 🏆

[![Award](https://img.shields.io/badge/NCCCU_2026-National_First_Prize-D97706?style=for-the-badge)](https://www.ncccu.org.cn/)
[![LB Score](https://img.shields.io/badge/Official_LB-62.85_(Verified)-2563EB?style=for-the-badge)](#benchmark-results)
[![5-Fold CV](https://img.shields.io/badge/Outer_CV-64.0604-0D9488?style=for-the-badge)](#benchmark-results)
[![Package Size](https://img.shields.io/badge/INT8_Payload-424.0_MB_%E2%89%A4_500MB-16A34A?style=for-the-badge)](#zero-calibration-int8-storage--fp16-cudagraph-engine)
[![Latency](https://img.shields.io/badge/Core_Infer-51.92_ms%2Fstudy-DC2626?style=for-the-badge)](#benchmark-results)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-475569?style=for-the-badge)](LICENSE)

[**English**](README.md) | [**简体中文**](README_CN.md) | [**Technical Report**](docs/TECHNICAL_REPORT.md) | [**Reproduction Guide**](docs/REPRODUCTION.md) | [**Backbones & Licenses**](docs/BACKBONES_AND_LICENSES.md)

</div>

---

## Overview

**CXR-Cascade-Distill** is the complete, compliance-verified open-source solution that won the **National First Prize** in the **2026 NCCCU AI Track (Multi-Label Chest X-Ray Diagnosis Challenge)** (`submit_id 8896251`, Official LB **`62.85`**, passed full post-competition code/weight/leakage audit).

Designed under strict clinical deployment constraints — **zero external datasets**, **zero medical-domain pretrained weights**, **strict single-study inference independence (no cross-study communication or TTT)**, **`<= 500 MB` model storage ceiling**, and **real-time GPU latency** — the system combines:

1. **4-Generation Iterative Multi-Architecture Knowledge Distillation (Fold-0 Strictly Isolated)**:
   - Distills **25 heterogeneous teacher checkpoints** across **15 unique non-medical `timm` backbones** (`EfficientNetV2`, `ConvNeXt V2`, `CAFormer`, `SwinV2`, `EVA-02`, `SigLIP`, `ConvNeXt-CLIP`) exclusively on Fold-0 training studies (`22,440` studies, `0` patient overlap with validation/test).
2. **View-Aware Multi-Scale & Cross-View Query2Label Architecture (`ViewAwareCXRNet`)**:
   - Deterministic per-image **3-channel Multi-Window** preprocessing (lung window + mediastinal window + CLAHE), **22-dim acquisition metadata** (view, laterality, posture, aspect, detector family), **Multi-Temp CSRA**, **Cross-View Study-MIL**, and **Cross-View Query2Label** spatial lesion cross-attention up to `768×768`.
3. **3-Stage Conditional Cascade Inference + Rank-Preserving Shared-Platt Calibration**:
   - Routes normal/clear studies through a fast 2-model Stage-1 exit (`~51.1%` dev), escalates ambiguous cases to Stage-2 (`+ConvNeXtV2-Base@512`), and invokes the heavy `EfficientNetV2-XL@768` specialist only on the top `~8.0%` high-risk studies.
   - Simultaneously **boosts accuracy (`+0.16 LB` / `+0.1810 CV`, winning `5/5` outer folds)** and **reduces core GPU latency by `-5.06 ms/study` (`51.92 ms` vs `56.98 ms`)**.
   - Monotonic **Shared-Platt** logit calibration aligns all 9 abnormal classes to the single global threshold (`Gate = 0.35`) with mathematically **`0.00e+00`** per-fold ranking loss.
4. **Zero-Calibration Symmetric INT8 Packing + Conv-BN Folding + Static CUDA Graphs**:
   - Compresses 4 high-resolution models (including `EfficientNetV2-XL`, `835.8 MB` FP32) into **`424.01 MB`** (`3.7×` smaller) with **`max |Δ| = 5.7e-5`** on Fold-0 validation (`5,632` studies), deterministic FP16 load-time dequantization, algebraic `Conv+BN` folding, `channels_last` NHWC execution, and per-stage static CUDA Graph capture (`2-run replay max diff = 0.00e+00`).

---

## System Architecture

<p align="center">
  <img src="assets/system_architecture.png" alt="CXR-Cascade-Distill Architecture" width="100%"/>
</p>

---

## Benchmark Results

### 1. 7-Day National Finals Progression & Pareto Frontier

<p align="center">
  <img src="assets/progression_and_pareto.png" alt="7-Day Progression and Latency-Accuracy Pareto" width="100%"/>
</p>

| Day | Date | Submit ID | Milestone | Official LB (`0.5·AUC9 + 0.5·AP9`) | Core Infer Latency |
| :-: | :-: | :-: | :--- | :-: | :-: |
| Day 1 | 2026-12-01 | `8894187` | Initial Fold-0 baseline | `60.80` | — |
| Day 2 | 2026-12-02 | `8894463` | Multi-model KD baseline | `61.93` | — |
| Day 3 | 2026-12-03 | `8894905` | 11-Teacher Study-MIL KD | `61.78` | — |
| Day 4 | 2026-12-04 | `8895236` | 640px High-Res Query2Label breakthrough | `62.31` | — |
| Day 5 | 2026-12-05 | `8895598` | Pure-FP16 4-Model Flat Ensemble (`v89d`) | `62.69` | `56.98 ms` |
| Day 6 | 2026-12-06 | `8895959` | Gen-4 Heavy 3-Model Flat Ensemble (`v90`) | `62.47` | `59.38 ms` |
| **Day 7** | **2026-12-07** | **`8896251`** | **3-Stage Shared-Platt Cascade (Final)** | **`62.85` (+2.05)** | **`51.92 ms` (-5.06 ms)** |

- **Nested 5-Fold Outer CV (`results/cascade_cv_and_speed_receipt.json`)**:
  - Weighted Outer CV: **`64.0604`** (`+0.1810` over `v89d`'s `63.8794`, winning **`5/5`** folds: `[64.88, 62.95, 63.72, 64.09, 66.31]`)
  - National Subset Unweighted CV: **`65.5083`**
  - Per-Fold Shared-Platt Rank Gap: **`0.00e+00`**
  - Double-Process Offline Replay across `14,140` rows: **`max_replay_diff = 0.00e+00`**

---

### 2. Deployed 4-Model Ensemble & Zero-Calibration INT8 Parity

<p align="center">
  <img src="assets/training_and_quant_parity.png" alt="Fold-0 Learning Curves and Zero-Calibration INT8 Parity" width="100%"/>
</p>

| Slot | Model Backbone (`timm`, Non-Medical) | Input & TTA | KD Generation | Cascade Stage | FP16 Val (`5,632` studies) | INT8-Dequant Val | `Δ` Parity | Deployed INT8 Size |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **M0** | `tf_efficientnetv2_m.in21k_ft_in1k` | `768px` (1×) | Gen-3 Zero-Jensen + Q2L + Soup | **Stage 1** (`100%`) | `0.631787` | `0.631735` | `-5.2e-5` | `64.1 MB` |
| **M1** | `convnextv2_base.fcmae_ft_in22k_in1k_384` | `512px` (1×) | Gen-4 9-Elite + 2-Sick Experts + Q2L | **Stage 2** (`48.9%` dev) | `0.632146` | `0.632154` | `+8.0e-6` | `97.9 MB` |
| **M2** | `caformer_s36.sail_in22k_ft_in1k_384` | `384px` (HFlip) | Gen-1 11-Teacher 3-View PU | **Stage 1** (`100%`) | `0.626144` | `0.626117` | `-2.7e-5` | `39.8 MB` |
| **M3** | `tf_efficientnetv2_xl.in21k_ft_in1k` | `768px` (HFlip+Zoom90) | Gen-3 Zero-Jensen + Q2L + Soup | **Stage 3** (`8.0%` dev) | `0.633209` | `0.633152` | `-5.7e-5` | `222.1 MB` |
| **Total** | **3 Heterogeneous Families (4 Models)** | **Multi-Window 3ch** | **15 Backbones / 25 Teachers** | **3-Stage Cascade** | **Outer CV: `64.0604`** | **LB: `62.85`** | **`max \|Δ\| ≤ 5.7e-5`** | **`424.01 MB` (≤ 500 MB)** |

---

## Repository Structure

```text
CXR-Cascade-Distill/
├── src/
│   ├── model.py                        # ViewAwareCXRNet, MultiTempCSRA, CrossViewStudyMIL, CrossViewQuery2Label, 22-d MetaEncoder
│   ├── predict_and_cost.py             # 3-Stage Conditional Cascade, GM-v9 Fusion, Shared-Platt, INT8 Unpack, Conv+BN Fold, Static CUDAGraph
│   ├── train/
│   │   ├── sx01_train_cxr.py           # Main Fold-0 KD + Multi-Window + AP-Focus + EMA + Greedy Soup trainer
│   │   ├── sx01_train_cxr_fast.py      # Fast training launcher
│   │   ├── codex_speed_helpers.py      # Vectorized AP & sorted threshold acceleration helpers
│   │   ├── ssl_cxr_crossview.py        # Cross-view self-supervised pretraining utility
│   │   ├── stage2_direct_ap_ft.py      # Stage-2 direct AP fine-tuning
│   │   └── train_gl_hires_teacher.py   # High-resolution global-local teacher trainer
│   └── utils/
│       ├── metrics.py                  # Official study-level metric (0.5*Macro-AUC9 + 0.5*Macro-PR-AUC9) & global gate search
│       ├── splits.py                   # Strict Subject_id-isolated Multi-Label Iterative Stratified K-Fold (Sechidis 2011)
│       ├── oof_optimizer.py            # GM-v9 meta-stacker, 3-stage threshold search & Shared-Platt optimizer
│       └── build_nvme_cache.py         # Optional local NVMe image cache builder
├── orchestration/
│   └── sx01_commander_championship.py  # Automated 4-generation KD & training pipeline orchestrator
├── packaging/
│   ├── build_3stage_championship_zip.py# 3-stage cascade OOF fitting + zero-calib INT8 packing (<500 MB)
│   ├── fit_day7_champion_opt.py        # Shared-Platt + GM-v9 cascade fitter
│   ├── build_and_audit_final_1900.py   # pack_int8_ultra & automated package compliance auditor
│   ├── build_day7_champion_pkg.py      # Champion package assembly helpers
│   ├── build_final_championship_zip.py # End-to-end submission verification builder
│   ├── finalize_3stage_upgrade.py      # Cascade manifest finalization helper
│   └── oof_optimizer_remote.py         # Clean re-export shim to src/utils/oof_optimizer.py
├── tools/
│   ├── build_768_pack.py               # Lossless 768px grayscale pack builder (zero offline augmentation duplicates)
│   ├── build_submission_pkg.py         # Submission packager & 2-run deterministic replay verifier
│   └── verify_zero_leakage.py          # Independent Fold-0 zero-patient-overlap, KD isolation & INT8 parity auditor
├── configs/
│   ├── submission_8896251.yaml         # Complete sanitized hyperparameters, cascade thresholds & Shared-Platt config
│   ├── distillation_generations.json   # 4-generation KD lineage across 25 teachers
│   └── kd_lineage/                     # Sanitized per-generation Fold-0 KD lineage metadata JSONs
├── results/
│   ├── deployed_models_metrics.json    # Fold-0 epoch-by-epoch validation metrics for M0–M3
│   ├── int8_quantization_parity.json   # Exact pre-INT8 vs post-INT8 OOF parity receipts
│   ├── cascade_cv_and_speed_receipt.json # 5-fold outer CV & back-to-back latency receipts
│   ├── folds_manifest_summary.json     # 5-fold patient-isolated split summary (46,013 imgs / 17,269 subjects)
│   └── teacher_registry_summary.csv    # 25 Fold-0 teacher registry with upstream HuggingFace URLs & SHA-256
├── docs/
│   ├── TECHNICAL_REPORT.md             # Deep-dive system & modeling report
│   ├── REPRODUCTION.md                 # End-to-end reproduction instructions
│   └── BACKBONES_AND_LICENSES.md       # Full 15-backbone non-medical compliance & license table
├── assets/                             # Publication-grade figures generated from verified results
└── tests/
    ├── test_metrics.py                 # Official metric & global gate unit tests
    ├── test_model_and_meta.py          # 22-d metadata, multi-window, phys16, Study-MIL & Q2L forward tests
    └── test_cascade_parity.py          # 3-Stage Shared-Platt online/offline parity (<1e-6), 0.0 rank gap & INT8 pack/unpack tests
```

---

## Quick Verification (Zero Data Required)

Clone the repository and run the full synthetic unit test suite — it verifies the official study-level metrics, 22-dim metadata encoder, deterministic 3-channel `multi_window` preprocessing, `CrossViewStudyMIL` & `CrossViewQuery2Label` forward passes, zero-calibration symmetric INT8 pack/unpack parity, and exact **3-Stage Shared-Platt Cascade** online/offline equivalence (`max_diff < 1e-6`, `rank_gap = 0.00e+00`) in seconds:

```bash
git clone https://github.com/Liweizhi1/CXR-Cascade-Distill.git
cd CXR-Cascade-Distill
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For full from-scratch training, 4-generation KD, cascade fitting, and offline inference reproduction on official competition data, see [**docs/REPRODUCTION.md**](docs/REPRODUCTION.md).

---

## Compliance, Data & License Notes

- **Zero Competition Data Distributed**: All competition images, label CSVs, patient/study IDs, and trained weights are strictly excluded from this repository in compliance with NCCCU 2026 rules.
- **Zero Leakage Guarantee**: `src/utils/splits.py` enforces `0` patient (`Subject_id`) overlap across all 5 folds (`seed=2026`), and every training run asserts `Subject(train) ∩ Subject(val) == ∅`. All 8 KD soft-label archives contain strictly the `22,440` Fold-0 training studies (`0` validation or test overlap).
- **License**: Original source code in this repository is released under the [**MIT License**](LICENSE). Upstream general-domain pretrained backbones retain their respective licenses (Apache-2.0 / MIT / CC-BY-NC-4.0 for ConvNeXt V2 — see [**docs/BACKBONES_AND_LICENSES.md**](docs/BACKBONES_AND_LICENSES.md)).

---

## Citation & Acknowledgment

If you find the 4-generation distillation workflow, Cross-View Query2Label head, zero-calibration per-channel INT8 packing, or 3-stage CUDAGraph cascade helpful for medical imaging or constrained-deployment ML systems, feel free to star or cite this repository:

```bibtex
@misc{liweizhi2026cxrcascadedistill,
  author       = {Liweizhi1},
  title        = {CXR-Cascade-Distill: Multi-Generation Knowledge Distillation, Cross-View Query2Label and 3-Stage CUDAGraph Cascade for Multi-Label Chest X-Ray Diagnosis},
  year         = {2026},
  howpublished = {\url{https://github.com/Liweizhi1/CXR-Cascade-Distill}},
  note         = {National First Prize, 2026 NCCCU AI Track}
}
```
