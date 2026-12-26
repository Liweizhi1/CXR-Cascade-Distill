# End-to-End Reproduction Guide

This guide documents how to reproduce the **2026 NCCCU National First Prize** chest X-ray multi-label diagnosis pipeline (`LB = 62.85`, 5-fold outer CV `64.0604`) strictly from raw competition development data and public non-medical `timm` pretrained weights.

> **Data Notice**: Competition chest X-ray images and label CSVs belong to the NCCCU 2026 organizers and are **not** included in this repository. To verify code integrity, metrics, neural modules, INT8 pack/unpack parity, and 3-Stage Shared-Platt Cascade equivalence without competition data, run the synthetic unit test suite (`python -m unittest discover -s tests -v`).

---

## 1. Environment Setup

Reference training hardware: single NVIDIA RTX 4090 (24 GB VRAM), ≥64 GB RAM, ≥120 GB NVMe SSD.
Inference target hardware: NVIDIA T4 (16 GB VRAM) / RTX 4060+ with FP16 & CUDA Graph support.

```bash
conda create -n cxr-cascade python=3.11 -y
conda activate cxr-cascade
pip install -r requirements.txt
```

Set `PYTHONPATH` so imports resolve cleanly from `src/`:

```bash
export PYTHONPATH="$(pwd)/src:$(pwd)/tools:$(pwd)/packaging"
```

---

## 2. Step 1 — Patient-Isolated 5-Fold Multi-Label Split (Zero Leakage)

Place the official competition CSVs and image directories under `./data/` (e.g., `./data/cxr_first` and `./data/cxr_national_add`), then generate a strict **`Subject_id`-grouped** 5-fold iterative stratified split (`seed=2026`):

```bash
python src/utils/splits.py \
  --prov_root ./data/cxr_first \
  --nat_root ./data/cxr_national_add \
  --n_splits 5 \
  --seed 2026 \
  --out_csv ./work/dev_folds_full.csv \
  --manifest_json ./work/folds_full_manifest.json
```

Verified split statistics (`results/folds_manifest_summary.json`):
- **Total pool**: `46,013` images / `28,072` studies / `17,269` unique subjects (`0` missing images)
- **Cross-fold patient overlap**: **`0`**
- **Fold 0 train (`fold != 0`)**: `22,440` studies (`36,801` images) — exclusively used for gradient updates & KD soft-label export
- **Fold 0 validation (`fold == 0`)**: `5,632` studies (`9,212` images, `3,437` subjects) — exclusively used for early stopping, Greedy Model Soup, OOF cascade fitting, and Shared-Platt calibration

*(Optional I/O acceleration for 768px training)* Build a lossless 768px grayscale packed file (zero offline augmentation duplicates):

```bash
python tools/build_768_pack.py \
  --folds_csv ./work/dev_folds_full.csv \
  --out_pack ./work/cxr_all_768.pack
```

---

## 3. Step 2 — 4-Generation Iterative Knowledge Distillation (Fold 0 Strictly Isolated)

All teachers and deployed students are trained strictly on `fold != 0` (`assert len(Subject(train) & Subject(val)) == 0`). You can inspect the full multi-generation orchestration pipeline in `orchestration/sx01_commander_championship.py` and the exact lineage in `configs/distillation_generations.json`.

### Deployed Student Training Commands (Fold 0)

#### M2 — `CAFormer-S36 @ 384px` (Gen-1 11-Teacher KD)
```bash
python -u src/train/sx01_train_cxr.py \
  --fold 0 --backbone caformer_s36.sail_in22k_ft_in1k_384 \
  --img_size 384 --epochs 6 --batch_size 20 --grad_accum 2 --lr 1.55e-4 \
  --input_mode multi_window --loss_type bce --use_ms_head --ms_head_v2 --grad_ckpt \
  --teacher_npz ./work/kd/11teachers_3view_pu_v3_f0_train.npz --kd_alpha 0.74 --kd_temp 1.5 \
  --out_dir ./work/runs/ms_kd_caformer_s36_mw_384_f0
```
*Expected Fold-0 Val*: `0.626144` (FP16) / `0.626117` (INT8-1x dequantized)

#### M0 — `EfficientNetV2-M @ 768px` (Gen-3 Zero-Jensen 768px KD + Q2L + AP-Focus)
```bash
python -u src/train/sx01_train_cxr.py \
  --fold 0 --backbone tf_efficientnetv2_m.in21k_ft_in1k \
  --img_size 768 --epochs 5 --batch_size 16 --grad_accum 2 --lr 1.90e-4 \
  --input_mode multi_window --loss_type bce --use_ms_head --ms_head_v2 \
  --use_q2l --q2l_max_grid 28 --enable_cnn_mid_hook --ap_focus --grad_ckpt \
  --drop_path 0.22 --mixup_prob 0.30 --ap_weight 0.08 \
  --teacher_npz ./work/kd/v5b_zerojensen_768_f0_train.npz --kd_alpha 0.55 --kd_temp 1.8 \
  --out_dir ./work/runs/v5_effnetv2_m768_q2l24_f0
```
*Expected Fold-0 Val*: `0.631787` (FP16, Greedy Soup `[5,4,3]`) / `0.631735` (INT8-1x)

#### M3 — `EfficientNetV2-XL @ 768px` (Gen-3 Zero-Jensen 768px KD + Q2L + High-Risk Specialist)
```bash
python -u src/train/sx01_train_cxr.py \
  --fold 0 --backbone tf_efficientnetv2_xl.in21k_ft_in1k \
  --img_size 768 --epochs 5 --batch_size 12 --grad_accum 3 --lr 1.45e-4 \
  --input_mode multi_window --loss_type bce --use_ms_head --ms_head_v2 \
  --use_q2l --q2l_max_grid 28 --enable_cnn_mid_hook --ap_focus --grad_ckpt \
  --drop_path 0.26 --mixup_prob 0.30 --ap_weight 0.08 \
  --teacher_npz ./work/kd/v5b_zerojensen_768_f0_train.npz --kd_alpha 0.55 --kd_temp 1.8 \
  --out_dir ./work/runs/v6_effnetv2_xl768_q2l24_f0
```
*Expected Fold-0 Val*: `0.633209` (FP16, Greedy Soup `[4,5,3]`) / `0.633152` (INT8-1x)

#### M1 — `ConvNeXtV2-Base @ 512px` (Gen-4 9-Elite + 2-Sick-Expert Surgical KD + Q2L)
```bash
python -u src/train/sx01_train_cxr.py \
  --fold 0 --backbone convnextv2_base.fcmae_ft_in22k_in1k_384 \
  --img_size 512 --epochs 5 --batch_size 16 --grad_accum 2 --lr 1.25e-4 \
  --input_mode multi_window --loss_type bce --use_ms_head --ms_head_v2 \
  --use_q2l --q2l_max_grid 16 --ap_focus --grad_ckpt \
  --drop_path 0.22 --mixup_prob 0.26 --ap_weight 0.08 \
  --teacher_npz ./work/kd/v6b_gen4_surgical_sick_f0_train.npz --kd_alpha 0.52 --kd_temp 1.7 \
  --out_dir ./work/runs/v6_g4_convnextv2_b512_q2l16_f0
```
*Expected Fold-0 Val*: `0.632146` (FP16) / `0.632154` (INT8-1x)

---

## 4. Step 3 — 3-Stage Cascade Fitting, Zero-Calibration INT8 Packing & Inference

Fit GM-v9 (`B3 + phys16 + AP/PA view-conditional weights`) and Shared-Platt monotonic calibration exclusively on Fold-0 OOF predictions (`5,632` studies, evaluated via nested 5-fold patient-grouped outer CV), then pack all 4 models via deterministic per-output-channel symmetric INT8 (`pack_int8_ultra`):

```bash
python packaging/build_3stage_championship_zip.py \
  --s2_thr 2.30 --s2_ramp 0.40 \
  --s3_thr 3.10 --s3_ramp 0.45
```

Run deterministic offline inference & latency benchmark (`HF_HUB_OFFLINE=1`, `model.eval()`, `torch.no_grad()`, static CUDA Graph acceleration):

```bash
HF_HUB_OFFLINE=1 python src/predict_and_cost.py \
  --csv ./data/test.csv \
  --data_root ./data/test \
  --out_dir ./work/out_pred
```

---

## 5. Step 4 — Automated Verification Without Competition Data

```bash
python -m unittest discover -s tests -v
```

This verifies:
1. Official study-level metric (`0.5 * Macro-AUC9 + 0.5 * Macro-PR-AUC9`) & support-weighted F1 global gate search.
2. 22-dim metadata encoder (`encode_meta_row_v2`), deterministic 3-channel `multi_window` preprocessing, and `calc_phys16_gray` single-image physical statistics.
3. Neural head forward passes (`MultiTempCSRAAttentionHead`, `CrossViewStudyMILHead`, `CrossViewQuery2LabelHead`).
4. Zero-calibration per-output-channel symmetric INT8 pack/unpack parity.
5. Exact online vs. offline **3-Stage Shared-Platt Cascade** numerical parity (`max |diff| < 1e-6`) and exact **`0.00e+00`** rank invariance.
