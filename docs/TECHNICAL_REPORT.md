# Technical Report: CXR-Cascade-Distill

> **2026 National Collegiate Computer Capability Challenge (NCCCU) — AI Track (Multi-Label Chest X-Ray Diagnosis) — National First Prize**  
> Final Leaderboard Score: **62.85** (`submit_id 8896251`, verified compliant) | Local Nested 5-Fold CV: **64.0604** (National Subset CV: **65.5083**) | Unpacked Model Footprint: **424.01 MB** (`<= 500 MB`) | Core Inference Latency: **51.92 ms/study**

---

## 1. Task & System Constraints

Multi-label radiographic diagnosis at the **study level** (1 to $K$ views per study, e.g., PA/AP/Lateral) over 10 classes (9 abnormal findings + 1 normal/no-finding class):

$$\text{Main Metric} = 0.5 \times \text{Macro-AUC}_{1..9} + 0.5 \times \text{Macro-PR-AUC}_{1..9}$$

With a tie-breaker of **support-weighted F1** over classes 1–9 at a **single global threshold gate** (`Gate = 0.35` after Shared-Platt calibration).

Hard deployment constraints enforced by the national evaluation platform:
1. **Zero external datasets & zero medical pretrained weights** — strictly official development images (`46,013` images / `28,072` studies / `17,269` patients) + public non-medical natural-image backbones.
2. **Strict single-study inference independence** — zero cross-study communication, zero patient-history aggregation, zero test-time training (TTT) or test-set batch statistics.
3. **Sub-500 MB package ceiling** & tight **NVIDIA T4 single-study latency budget** (`batch = 1 study`).

---

## 2. Modeling Architecture (`src/model.py`)

Every deployed backbone is wrapped inside **`ViewAwareCXRNet`**:

1. **Deterministic Per-Image 3-Channel `multi_window` Input**:
   - Channel 0: Lung-emphasized window
   - Channel 1: Mediastinal-emphasized window
   - Channel 2: Local CLAHE contrast enhancement
   - Computed strictly on each individual image (`zero` dataset/batch statistics).
2. **22-Dimensional Acquisition Metadata Encoder (`META_DIM_V2 = 22`)**:
   - 6 projection views + 3 laterality indicators + 2 aspect/resolution scalars + 3 patient posture indicators (Erect / Recumbent / Missing) + 8 radiographic detector hardware family encodings.
   - Synchronized horizontal metadata flipping during HFlip TTA (`_flip_meta_rows`).
3. **Multi-Scale + Query2Label Spatial Lesion Decoding**:
   - `MultiTempCSRAAttentionHead`: Multi-temperature class-specific residual attention over pooled & mid-level CNN/ViT feature maps (`enable_cnn_mid_hook`).
   - `CrossViewQuery2LabelHead`: Learnable per-pathology queries attending jointly across spatial feature tokens of **all views within the same study** (capped at adaptive spatial grid `q2l_max_grid ∈ {16, 28}`), capturing subtle small lesions (rare classes 1–4) at `768×768` resolution.
   - `CrossViewStudyMILHead`: Study-level multi-instance cross-view aggregation.
4. **Training Recipe (`src/train/sx01_train_cxr.py`)**:
   - AdamW + Layer-Wise Learning Rate Decay (`LLRD = 0.90`, `head_lr = 4× backbone_lr`, 40-step LP-FT head warmup) + Cosine schedule.
   - In-memory rare-pathology & AP-focus oversampling (`--ap_focus`, strictly inside `fold != 0` with `assert Subject(train) ∩ Subject(val) == ∅`).
   - EMA decay + **Top-3 Greedy Model Soup** on Fold-0 validation (`M0`: `[5,4,3]`, `M3`: `[4,5,3]`).

---

## 3. Four-Generation Iterative Knowledge Distillation

Training a single model directly on noisy clinical multi-label chest X-ray annotations suffers from label sparsity and view-dependent ambiguity. We built a strictly **Fold-0 isolated** (`22,440` train studies only; `0` validation/test overlap verified by `tools/verify_zero_leakage.py`) 4-generation multi-architecture distillation pyramid across **15 unique non-medical backbones** (25 teacher checkpoints):

| Generation | Teacher Pool (Fold 0 Train Only) | Soft-Label Artifact (`22,440` Studies) | Deployed Student Produced | Fold-0 Val Main Score |
| :---: | :--- | :--- | :--- | :---: |
| **Gen-0** | 5 heterogeneous hard-label models (`ConvNeXtV2-B`, `CAFormer-B36`, `SwinV2-B`, `EVA02-B`) | `6models_init_f0_train.npz` | — *(bootstrap)* | `0.6106 – 0.6154` |
| **Gen-1** | 11-teacher 3-view ensemble incl. giant teachers (`EVA02-L`, `ConvNeXt-L-CLIP`, `SwinV2-L`) | `11teachers_3view_pu_v3_f0_train.npz` | **M2**: `CAFormer-S36 @ 384px` | **`0.626144`** |
| **Gen-2/3** | High-res Q2L teachers (`SigLIP-512`, `EffNetV2-L@640/768`, `ConvNeXtV2-T@768/B@640`) | `v5b_zerojensen_768_f0_train.npz` | **M0**: `EffNetV2-M @ 768px`<br>**M3**: `EffNetV2-XL @ 768px` | **`0.631787`**<br>**`0.633209`** |
| **Gen-4** | 9 elite hi-res teachers + 2 sick-only discrimination experts (`EffNetV2-M@768`, `CAFormer-S36@448`) | `v6b_gen4_surgical_sick_f0_train.npz` | **M1**: `ConvNeXtV2-B @ 512px` | **`0.632146`** |

---

## 4. Three-Stage Conditional Cascade & Shared-Platt Calibration (`src/predict_and_cost.py`)

Running all 4 heavy high-resolution models (especially `EffNetV2-XL @ 768px` with 2× HFlip/Zoom90 TTA) on every normal study wastes GPU latency without improving ranking on easy negative cases.

We designed a **strictly single-study deterministic 3-stage conditional cascade**:

1. **Stage 1 (100% of studies)**:
   - Runs `M0 (EffNetV2-M@768, 1×)` + `M2 (CAFormer-S36@384, HFlip TTA)`.
   - Applies GM-v9 meta-fusion (`B3 + 16-d single-image radiographic grayscale stats + AP/PA view-conditional weights`) and Shared-Platt calibration → `p1_cal`.
2. **Stage 2 Conditional Gate (`48.9%` dev / `67.6%` test triggered)**:
   - Trigger condition: $\sum_{c=1}^{9} p^{(1)}_{\text{cal}, c} > 2.30$ (smooth logit ramp `0.40`).
   - Appends `M1 (ConvNeXtV2-Base@512, 1×)` and recomputes Stage-2 GM-v9 logits.
3. **Stage 3 High-Risk Specialist Gate (`8.0%` dev / `9.5%` test triggered)**:
   - Trigger condition: $\max_{c \in 1..9} \left(p^{(2)}_{\text{raw}, c} / \text{REL}_c\right) > 3.10$ (smooth logit ramp `0.45`).
   - Appends `M3 (EffNetV2-XL@768, HFlip+Zoom90 TTA)` exclusively for borderline/high-risk studies.
4. **Rank-Preserving Shared-Platt Calibration**:
   - Monotonic per-class affine logit calibration $z'_c = a_c z_c + b_c$ (`a_c = 0.85`, frozen per-class `b_c`) aligning all 9 pathology classes to the single global `Gate = 0.35`.
   - Mathematically guarantees **`0.00e+00`** AUC/PR-AUC rank degradation per fold while optimizing support-weighted F1!

### Accuracy vs. Latency Pareto Result

Same-minute back-to-back benchmark (`n = 100` studies, `seed = 2026`, identical unpacked submission packages):

| Package Version | Architecture | Core Infer Latency | Total Latency (with I/O) | Local 5-Fold Outer CV | Official LB Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `v90` (Day 6) | Heavy 3-Model Flat Ensemble | `59.38 ms` | `119.44 ms` | `—` | `62.47` |
| `v89d` (Day 5) | Pure-FP16 4-Model Flat Ensemble | `56.98 ms` | `120.78 ms` | `63.8794` | `62.69` |
| **`8896251` (Day 7 Final)** | **3-Stage Shared-Platt Cascade (4M)** | **`51.92 ms` (-5.06 ms)** | **`111.40 ms` (-9.38 ms)** | **`64.0604` (+0.1810, 5/5 folds win)** | **`62.85` (+0.16)** |

---

## 5. Systems Optimization: Zero-Calibration INT8 + Conv-BN Folding + Static CUDA Graphs

To fit **4 high-resolution models** (including `EfficientNetV2-XL`, whose FP32 weights exceed 835 MB alone!) inside the strict **`500 MB`** submission envelope without losing ranking precision:

1. **Zero-Calibration Per-Output-Channel Symmetric INT8 (`pack_int8_ultra`)**:
   - Each 2D/4D linear/conv weight tensor $W$ is compressed deterministically per output channel: $s_o = \max_j |W_{o,j}| / 127$, $Q_{o,j} = \text{round}(W_{o,j} / s_o) \in [-127, 127]$.
   - Total unpacked payload of all 4 models + `manifest.json`: **`424.01 MB`** (`64.1 + 97.9 + 39.8 + 222.1 + 0.09 MB`).
   - Exact FP16-vs-INT8 validation parity across all `5,632` Fold-0 studies:
     - `M0`: `0.631787 → 0.631735` (`Δ = -0.000052`)
     - `M1`: `0.632146 → 0.632154` (`Δ = +0.000008`)
     - `M2`: `0.626144 → 0.626117` (`Δ = -0.000027`)
     - `M3`: `0.633209 → 0.633152` (`Δ = -0.000057`)
2. **Load-Time FP16 Dequantization + Algebraic Conv-BN Folding + `channels_last`**:
   - `_unpack_ckpt_state_dict()` deterministically dequantizes INT8 weights to FP16 at `load_model()`, folds all `Conv2d + BatchNorm2d` pairs algebraically (`_fold_conv_bn_inplace`), and converts activations/weights to NHWC `channels_last`.
3. **Static CUDA Graph Capture (`capture_cascade_cuda_graphs`)**:
   - Captures zero-overhead static CUDA graphs for batch sizes `B ∈ {1, 2, 3, 4}` per cascade stage (with automatic eager fallback for `B > 4`), eliminating Python kernel-launch overhead on T4/RTX GPUs.
4. **Bitwise Determinism**:
   - Two-run independent offline replay over `14,140` prediction rows verified **`max_replay_diff = 0.00e+00`**.
