<div align="center">

# CXR-Cascade-Distill

**面向多标签胸片诊断的四代迭代知识蒸馏、跨视角 Query2Label 与三阶段 CUDAGraph 级联推理系统**

🏆 **2026 年全国大学生计算机能力挑战赛（NCCCU）人工智能赛道 — 国家一等奖开源方案** 🏆

[![获奖等级](https://img.shields.io/badge/2026_NCCCU-国家一等奖-D97706?style=for-the-badge)](https://www.ncccu.org.cn/)
[![官方榜单](https://img.shields.io/badge/官方榜单-62.85_(核查通过)-2563EB?style=for-the-badge)](#核心实验结果)
[![本地外层CV](https://img.shields.io/badge/嵌套5折CV-64.0604-0D9488?style=for-the-badge)](#核心实验结果)
[![压缩体积](https://img.shields.io/badge/INT8部署体积-424.0_MB_%E2%89%A4_500MB-16A34A?style=for-the-badge)](#零校准-int8-存储压缩与-cudagraph-推理引擎)
[![核心推理耗时](https://img.shields.io/badge/核心推理耗时-51.92_ms%2F例-DC2626?style=for-the-badge)](#核心实验结果)
[![开源协议](https://img.shields.io/badge/代码协议-MIT-475569?style=for-the-badge)](LICENSE)

[**English**](README.md) | [**简体中文**](README_CN.md) | [**深度技术报告**](docs/TECHNICAL_REPORT.md) | [**端到端复现指南**](docs/REPRODUCTION.md) | [**主干网络与许可证清单**](docs/BACKBONES_AND_LICENSES.md)

</div>

---

## 项目简介

本项目是 **2026 年全国大学生计算机能力挑战赛（NCCCU）人工智能赛道（多标签胸部 X 线片智能诊断挑战赛）国家一等奖** 的完整工程与算法开源代码（最终提交 `8896251`，官方榜单 **`62.85`**，完整通过赛后代码、权重、谱系与零泄露专项核查）。

在极其严格的医疗 AI 落地与赛事合规约束下——**零外部数据**、**零医学预训练权重**、**严格单 Study 独立推理（禁止跨样本通信与 TTT）**、**解压后模型总体积 `<= 500 MB`** 以及 **T4 实时推理延迟限制**——本方案在单卡 RTX 4090 上于 7 天决赛期内系统性构建了以下四大核心技术栈：

1. **严格 Fold-0 患者零重叠的四代迭代异构知识蒸馏金字塔**：
   - 跨越 **15 个纯非医学通用视觉预训练主干**（`EfficientNetV2` / `ConvNeXt V2` / `CAFormer` / `SwinV2` / `EVA-02` / `SigLIP` / `ConvNeXt-CLIP`），训练 **25 个 Fold-0 教师检查点**；
   - 严格通过 `StratifiedGroupKFold(by=Subject_id, seed=2026)` 隔离训练与验证患者（跨折患者重叠数 = **`0`**），全部 8 份蒸馏软标签 `.npz` 仅覆盖 `22,440` 例训练集 Study，经自动化审计脚本证实对验证集与测试集零泄露。
2. **多窗宽 × 22 维采集元数据 × 跨视角 Query2Label 架构（`ViewAwareCXRNet`）**：
   - 单图独立确定性 **3 通道 `multi_window`** 预处理（肺窗 + 纵隔窗 + CLAHE 对比增强，零跨样本统计量）；
   - 融合 **22 维放射采集元数据**（投照体位、左右侧标记、长宽比、站/卧姿与 8 类探测器硬件特征），推理水平翻转 TTA 时同步翻转左右侧元数据；
   - 结合 **多温度类别残差注意力（`MultiTempCSRA`）**、**跨视角多实例学习（`CrossViewStudyMIL`）** 与 **跨视角空间病灶解码器（`CrossViewQuery2Label`）**，在 `768×768` 高分辨率下精准捕捉罕见微小病灶（1–4 类），并辅以 EMA + Top-3 Greedy Model Soup。
3. **单 Study 三阶段条件级联推理 + 零排序损 Shared-Platt 校准**：
   - **Stage 1（100% 病例）**：快速运行 `EffNetV2-M@768` + `CAFormer-S36@384 (HFlip)`，约 `51.1%` 正常/低风险病例直接早退；
   - **Stage 2（`48.9%` 开发集触发）**：当异常置信度和 `sum(p1_cal) > 2.30` 时，平滑接入第 4 代蒸馏 `ConvNeXtV2-Base@512`；
   - **Stage 3（仅 `8.0%` 高危疑难病例触发）**：当相对高危指标 `max(raw_s2 / REL) > 3.10` 时，精准唤醒高危专家 `EffNetV2-XL@768 (HFlip+Zoom90)`；
   - 在 **精度反升 `+0.16 LB`（本地嵌套 5 折 CV `+0.1810`，`5/5` 折全胜旧包）** 的同时，核心推理耗时反比旧版全量 4 模方案 **提速 `5.06 ms/例`（`51.92 ms` vs `56.98 ms`）**；
   - 独创单调 **Shared-Platt 校准**（$z'_c = 0.85 z_c + b_c$），将 9 类异常概率统一对齐至单一全局阈值 `Gate = 0.35`，数学保证每折 AUC/PR-AUC 排序损失严格为 **`0.00e+00`**。
4. **零校准对称 INT8 压缩 + Conv-BN 融合 + 静态 CUDAGraph 引擎**：
   - `pack_int8_ultra` 采用**零校准图像、纯确定性逐输出通道对称 INT8 权重量化存储**，将 4 个高分辨率大模型（原 FP32 总计 `1,565.7 MB`）无损压缩至 **`424.01 MB`**（`3.7×` 压缩率，稳居 `500 MB` 红线以内），在 `5,632` 例验证集上量化前后主指标最大偏差仅 **`5.7e-5`**；
   - `load_model()` 阶段确定性解量化回 FP16，执行代数级 `Conv2d + BatchNorm2d` 融合与 `channels_last` 内存排布，并对各阶段 `batch ∈ {1,2,3,4}` 捕获静态 **CUDAGraph**，双进程独立离线重放 `14,140` 行预测结果最大误差 **`0.00e+00`**。

---

## 系统整体架构

<p align="center">
  <img src="assets/system_architecture.png" alt="CXR-Cascade-Distill 系统架构图" width="100%"/>
</p>

---

## 核心实验结果

### 1. 决赛 7 日榜单演进与精度-延迟帕累托前沿

<p align="center">
  <img src="assets/progression_and_pareto.png" alt="7日演进与帕累托前沿" width="100%"/>
</p>

| 阶段 | 日期 | 提交编号 | 核心演进内容 | 官方榜单主指标 | 核心 GPU 推理耗时 |
| :-: | :-: | :-: | :--- | :-: | :-: |
| Day 1 | 2026-12-01 | `8894187` | 严格单折隔离基线 | `60.80` | — |
| Day 2 | 2026-12-02 | `8894463` | 多架构初始知识蒸馏 | `61.93` | — |
| Day 3 | 2026-12-03 | `8894905` | 11 教师 3 视角 Study-MIL 蒸馏 | `61.78` | — |
| Day 4 | 2026-12-04 | `8895236` | 640px 高分辨率 Query2Label 突破 | `62.31` | — |
| Day 5 | 2026-12-05 | `8895598` | Pure-FP16 4 模 3 架构全量并行 (`v89d`) | `62.69` | `56.98 ms` |
| Day 6 | 2026-12-06 | `8895959` | Gen-4 重型 3 模全量尝试 (`v90`) | `62.47` | `59.38 ms` |
| **Day 7** | **2026-12-07** | **`8896251`** | **三阶段 Shared-Platt 级联推理终版** | **`62.85` (+2.05)** | **`51.92 ms` (-5.06 ms)** |

---

### 2. 4 个最终部署模型与零校准 INT8 精度一致实测

<p align="center">
  <img src="assets/training_and_quant_parity.png" alt="学习曲线与INT8量化一致" width="100%"/>
</p>

| 槽位 | 主干网络（纯非医学公开权重） | 分辨率与 TTA | 蒸馏代际 | 级联阶段 | FP16 验证分 (`5,632` 例) | INT8 解量化验证分 | 量化偏差 `Δ` | 部署体积 |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **M0** | `tf_efficientnetv2_m.in21k_ft_in1k` | `768px` (1×) | Gen-3 Zero-Jensen + Q2L + Soup | **Stage 1** (`100%`) | `0.631787` | `0.631735` | `-5.2e-5` | `64.1 MB` |
| **M1** | `convnextv2_base.fcmae_ft_in22k_in1k_384` | `512px` (1×) | Gen-4 9 精英 + 2 异常专家 + Q2L | **Stage 2** (`48.9%` 开发集) | `0.632146` | `0.632154` | `+8.0e-6` | `97.9 MB` |
| **M2** | `caformer_s36.sail_in22k_ft_in1k_384` | `384px` (HFlip) | Gen-1 11 教师 3 视角 PU | **Stage 1** (`100%`) | `0.626144` | `0.626117` | `-2.7e-5` | `39.8 MB` |
| **M3** | `tf_efficientnetv2_xl.in21k_ft_in1k` | `768px` (HFlip+Zoom90) | Gen-3 Zero-Jensen + Q2L + Soup | **Stage 3** (`8.0%` 开发集) | `0.633209` | `0.633152` | `-5.7e-5` | `222.1 MB` |
| **合计** | **3 大异构家族 · 4 个部署模型** | **3 通道 Multi-Window** | **15 主干 / 25 教师检查点** | **三阶段条件级联** | **嵌套 CV: `64.0604`** | **官方 LB: `62.85`** | **`最大 \|Δ\| ≤ 5.7e-5`** | **`424.01 MB`** |

---

## 零数据快速验证（单元测试）

无需竞赛数据集，克隆后 2 秒即可运行全套合成单元测试，自动校验官方主指标计算、22 维元数据编码、确定性多窗宽预处理、Study-MIL 与 Query2Label 前向传播、零校准对称 INT8 压缩/解量化精度，以及**三阶段 Shared-Platt 级联推理在线与离线数值一致性（误差 `< 1e-6`，排序差 `0.00e+00`）**：

```bash
git clone https://github.com/Liweizhi1/CXR-Cascade-Distill.git
cd CXR-Cascade-Distill
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

完整从零训练、四代知识蒸馏与离线推理复现命令请查阅 [**docs/REPRODUCTION.md**](docs/REPRODUCTION.md)，完整方法推导与工程细节请查阅 [**docs/TECHNICAL_REPORT.md**](docs/TECHNICAL_REPORT.md)。

---

## 合规与开源许可说明

- **严格零竞赛数据分发**：为遵守赛事数据安全规范，本仓库**仅开源原创算法代码、脱敏配置与可验证实验指标摘要**，不包含任何竞赛胸片图像、患者/检查 ID、官方 CSV 标签或训练后模型权重。
- **许可协议**：本仓库原创代码采用 [**MIT License**](LICENSE) 开源；若按复现指南从 HuggingFace/`timm` 下载上游通用自然图像预训练权重，请遵守各上游模型的原始许可协议（其中 ConvNeXt V2 上游权重为 `CC-BY-NC-4.0` 非商业许可，详见 [**docs/BACKBONES_AND_LICENSES.md**](docs/BACKBONES_AND_LICENSES.md)）。
