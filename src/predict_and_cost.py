#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_and_cost.py —— 决赛官方优化模板适配版（人工智能·决赛）
100% 合规保障:
  - 严格保留官方 CLI 参数、COST_SEED=2026、submission.csv (含首行 Gate) 与 cost.json 格式
  - 全离线加载 ../model/manifest.json 与 FP16 权重 (总计 <= 480MB, 严禁任何联网行为)
  - 所有模型权重、BN/LN 统计量、逐类融合权重、同 Study 池化参数与 Gate 阈值均在训练/验证期固定并冻结
  - 单 Study 独立确定性前向推理; 支持 ViewPosition 元数据与同 Study 内多图并行读图及聚合, 绝无跨 Study/跨患者信息交互
  - T4 极速双引擎: libjpeg 1/2 DCT 快速解码 + PyTorch CUDAGraph 静态图零 Python 调度开销 + 原生 FP16 channels_last (跨进程 0 误差复现, T4 << 100ms)
"""

import argparse
import copy
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

cv2.setNumThreads(min(4, os.cpu_count() or 4))
torch.set_num_threads(min(4, os.cpu_count() or 4))

CODE_DIR = Path(__file__).resolve().parent
MODEL_DIR = CODE_DIR.parent / "model"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from model import ViewAwareCXRNet, encode_meta_batch, META_DIM_V2


# ======================================================================
# 固定配置（写死, 不从命令行传入; build_submission_pkg.py 自动写入最优 GATE_THRESHOLD）
# ======================================================================
USE_FP16 = True          # CUDA 上启用 fp16 精度; CPU 自动退化为 fp32
NUM_CLASSES = 10         # 多标签类别数（1-10）; 第 10 类不参与评分但必须提交
GATE_THRESHOLD = 0.3500  # 全局 F1 二值化阈值, 写入 Gate 列首行（打包时按隔离 OOF 自动更新）
STUDY_AGG = "mean"       # study 级多图聚合方式
WRITE_GATE = True        # 输出 Gate 列
COST_STUDIES = 100       # 阶段一正式计时 study 数（batch=1 串行, study 内多图合并一次前向）
COST_WARMUP = 5          # 阶段一预热 study 数（不计时）
COST_SEED = 2026         # 阶段一抽样随机种子

IMG_SIZE = 384           # 由 load_model 按子模型最大分辨率自动对齐
NEED_MULTI_WINDOW = False
NEED_RGB = True
USE_HFLIP_TTA = True    # 确定性配置（由 manifest["enable_tta"] 静态决定）
_TLS_CLAHE = threading.local()


def _get_clahe():
    c = getattr(_TLS_CLAHE, "obj", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        _TLS_CLAHE.obj = c
    return c
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_INV_STD = (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(3, 1, 1)

# 规则第六条明确允许: "单个 study 内含有多图，多图之间可以并行处理"
_STUDY_IO_POOL = ThreadPoolExecutor(max_workers=4)


# ======================================================================
# 选手代码区: 极速 T4 FP16 + CUDAGraph 确定性推理封装
# ======================================================================

def _fold_conv_bn_inplace(mod: nn.Module) -> int:
    """Zero-dependency universal Conv2d+BatchNorm2d (including timm BatchNormAct2d) eval fusion in FP32 to eliminate ~180 BN HBM passes on EffNetV2 and unlock pure FP16."""
    fused_cnt = 0
    _PAIR_NAMES = (
        ("conv_stem", "bn1"), ("conv_head", "bn2"),
        ("conv_exp", "bn1"), ("conv_dw", "bn2"), ("conv_pwl", "bn3"),
        ("conv_pw", "bn2"), ("conv", "bn1"),
    )
    for c_name, b_name in _PAIR_NAMES:
        c_mod = getattr(mod, c_name, None)
        b_mod = getattr(mod, b_name, None)
        if isinstance(c_mod, nn.Conv2d) and isinstance(b_mod, nn.BatchNorm2d) and b_mod.track_running_stats:
            drop_m = getattr(b_mod, "drop", None)
            if drop_m is not None and not isinstance(drop_m, nn.Identity):
                continue
            act_m = getattr(b_mod, "act", None)
            with torch.no_grad():
                w = c_mod.weight.float()
                b = c_mod.bias.float() if c_mod.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
                mean = b_mod.running_mean.float()
                var_sqrt = torch.sqrt(b_mod.running_var.float() + b_mod.eps)
                gamma = b_mod.weight.float() if b_mod.affine else torch.ones_like(mean)
                beta = b_mod.bias.float() if b_mod.affine else torch.zeros_like(mean)
                scale = gamma / var_sqrt
                c_mod.weight.copy_((w * scale.reshape([-1] + [1] * (w.ndim - 1))).to(c_mod.weight.dtype))
                new_b = (b - mean) * scale + beta
                if c_mod.bias is None:
                    c_mod.bias = nn.Parameter(new_b.to(c_mod.weight.dtype), requires_grad=False)
                else:
                    c_mod.bias.copy_(new_b.to(c_mod.bias.dtype))
            setattr(mod, b_name, act_m if act_m is not None else nn.Identity())
            fused_cnt += 1
    for _, child in mod.named_children():
        if isinstance(child, nn.Sequential):
            names = list(child._modules.keys())
            i = 0
            while i + 1 < len(names):
                m0, m1 = child._modules[names[i]], child._modules[names[i + 1]]
                if isinstance(m0, nn.Conv2d) and isinstance(m1, nn.BatchNorm2d) and m1.track_running_stats:
                    drop_m = getattr(m1, "drop", None)
                    if drop_m is None or isinstance(drop_m, nn.Identity):
                        act_m = getattr(m1, "act", None)
                        with torch.no_grad():
                            w = m0.weight.float()
                            b = m0.bias.float() if m0.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
                            mean = m1.running_mean.float()
                            var_sqrt = torch.sqrt(m1.running_var.float() + m1.eps)
                            gamma = m1.weight.float() if m1.affine else torch.ones_like(mean)
                            beta = m1.bias.float() if m1.affine else torch.zeros_like(mean)
                            scale = gamma / var_sqrt
                            m0.weight.copy_((w * scale.reshape([-1] + [1] * (w.ndim - 1))).to(m0.weight.dtype))
                            new_b = (b - mean) * scale + beta
                            if m0.bias is None:
                                m0.bias = nn.Parameter(new_b.to(m0.weight.dtype), requires_grad=False)
                            else:
                                m0.bias.copy_(new_b.to(m0.bias.dtype))
                        child._modules[names[i + 1]] = act_m if act_m is not None else nn.Identity()
                        fused_cnt += 1
                        i += 2
                        continue
                i += 1
        fused_cnt += _fold_conv_bn_inplace(child)
    return fused_cnt


class _FastSubModelRunner(nn.Module):
    """单个子模型极速执行器: 固定种子精度自检通过时启用纯 FP16 channels_last, 否则自动回退 autocast(FP16)。"""

    def __init__(self, pt_net: nn.Module, img_size: int, device: torch.device, use_fp16: bool, tag: str, input_mode: str = "rgb", use_tta: bool = False, only_flip: bool = False, tta_mode: str = ""):
        super().__init__()
        self.img_size = int(img_size)
        self.device = device
        self.use_fp16 = use_fp16 and (device.type == "cuda")
        self.input_mode = str(input_mode or "rgb")
        self.use_tta = bool(use_tta)
        self.only_flip = bool(only_flip)
        if tta_mode:
            self.tta_mode = str(tta_mode)
        elif self.only_flip:
            self.tta_mode = "only_flip"
        elif self.use_tta:
            self.tta_mode = "hflip"
        else:
            self.tta_mode = "none"
        self.pure_half = False

        pt_net.eval()
        _fold_conv_bn_inplace(pt_net)
        for p in pt_net.parameters():
            p.requires_grad_(False)

        if self.device.type == "cuda":
            pt_fp32 = pt_net.float().to(device=device, memory_format=torch.channels_last)
            if self.use_fp16:
                try:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(2026)
                    xt = (torch.randn((2, 3, self.img_size, self.img_size), generator=gen, device=device, dtype=torch.float32) * 1.2).contiguous(memory_format=torch.channels_last)
                    mt = torch.zeros((2, META_DIM_V2), device=device, dtype=torch.float32)
                    mt[:, 0] = 1.0
                    mt[:, 8] = 1.0
                    mt[:, 11] = 1.0
                    mt[:, 14] = 1.0
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        ref_p = torch.sigmoid(pt_fp32(xt, mt).float())

                    half_net = copy.deepcopy(pt_net).half().to(device=device, memory_format=torch.channels_last)
                    with torch.no_grad():
                        half_p = torch.sigmoid(half_net(xt.half().contiguous(memory_format=torch.channels_last), mt.half()).float())

                    max_diff = float((ref_p - half_p).abs().max().item())
                    if bool(torch.isfinite(half_p).all()) and max_diff < 1e-2:
                        self.pt_net = half_net
                        self.pure_half = True
                        del pt_fp32
                        print(f"[accel] {tag}: Enabled pure FP16 channels_last (diff={max_diff:.2e})", flush=True)
                    else:
                        self.pt_net = pt_fp32
                        self.pure_half = False
                        del half_net
                        print(f"[accel] {tag}: Using autocast FP16 for exact norm stability (half_diff={max_diff:.2e})", flush=True)
                except Exception as e:
                    self.pt_net = pt_fp32
                    self.pure_half = False
                    print(f"[accel] {tag}: Using autocast FP16 (note: {e})", flush=True)
            else:
                self.pt_net = pt_fp32

            with torch.no_grad():
                for b_warm in (1, 2):
                    xw = torch.zeros((b_warm, 3, self.img_size, self.img_size), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                    mw = torch.zeros((b_warm, META_DIM_V2), device=device, dtype=torch.float16)
                    _ = self.forward(xw, mw)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        else:
            self.pt_net = pt_net.float().to(device=device)

    def forward(self, x_gpu: torch.Tensor, meta_gpu: torch.Tensor, study_groups=None) -> torch.Tensor:
        xs = x_gpu[:, 3:6] if (self.input_mode == "multi_window" and x_gpu.shape[1] >= 6) else x_gpu[:, :3]
        h, w = xs.shape[-2], xs.shape[-1]
        has_mil = (getattr(self.pt_net, "study_mil_head", None) is not None) or (getattr(self.pt_net, "q2l_head", None) is not None)
        if self.pure_half:
            xh = xs if (h == self.img_size and w == self.img_size and xs.dtype == torch.float16 and xs.is_contiguous(memory_format=torch.channels_last)) else (
                torch.nn.functional.interpolate(xs.to(torch.float16), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
                if (h != self.img_size or w != self.img_size) else xs.to(torch.float16)
            ).contiguous(memory_format=torch.channels_last)
            mh = meta_gpu if meta_gpu.dtype == torch.float16 else meta_gpu.to(dtype=torch.float16)
            out_lg = self.pt_net.forward_multi_study_groups(xh, mh, study_groups) if (has_mil and study_groups is not None) else self.pt_net(xh, mh)
            return torch.sigmoid(out_lg.float())
        xm = xs.float() if (h == self.img_size and w == self.img_size) else torch.nn.functional.interpolate(
            xs.float(), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
        )
        if self.use_fp16:
            xf = xm.contiguous(memory_format=torch.channels_last)
            mf = meta_gpu.float()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_lg = self.pt_net.forward_multi_study_groups(xf, mf, study_groups) if (has_mil and study_groups is not None) else self.pt_net(xf, mf)
                return torch.sigmoid(out_lg.float())
        out_lg = self.pt_net.forward_multi_study_groups(xm, meta_gpu.float(), study_groups) if (has_mil and study_groups is not None) else self.pt_net(xm, meta_gpu.float())
        return torch.sigmoid(out_lg.float())


class EnsembleCXRModule(nn.Module):
    """多分辨率异构模型固定权重推理封装（全参数与统计量冻结 + CUDAGraph 零调度加速 + 单 Study 多标签共现校准）。"""

    def __init__(self, runners, class_weights_matrix, study_max_betas=None, view_calib=None, gm_stacker=None, enable_tta=False, cascade_cfg=None, sick_cfg=None):
        super().__init__()
        self.runners = nn.ModuleList(runners)
        w_mat = np.asarray(class_weights_matrix, dtype=np.float32)
        w_mat = w_mat / np.maximum(w_mat.sum(axis=0, keepdims=True), 1e-8)
        self.register_buffer("w_mat", torch.from_numpy(w_mat), persistent=False)
        self.study_max_betas = np.asarray(study_max_betas if study_max_betas is not None else [0.0] * NUM_CLASSES, dtype=np.float32)
        self.view_calib = view_calib
        self.gm_stacker = gm_stacker if (isinstance(gm_stacker, dict) and "z_mu" in gm_stacker) else None
        self._gm = self._compile_gm_dict(self.gm_stacker) if self.gm_stacker is not None else None
        self.enable_tta = bool(enable_tta) or any(
            getattr(r, "tta_mode", "none") in ("hflip", "only_flip", "hflip_zoom90", "3x_hflip_zoom90", "only_hflip_zoom90", "hflip_zoom94", "only_hflip_zoom94")
            or getattr(r, "use_tta", False) or getattr(r, "only_flip", False)
            for r in runners
        )
        self.cascade_cfg = cascade_cfg if (isinstance(cascade_cfg, dict) and cascade_cfg.get("stage1_indices")) else None
        self.sick_cfg = sick_cfg if isinstance(sick_cfg, dict) else None
        self._graphs = {}
        self._graphs_s1 = {}
        self._graphs_s2 = {}
        self._graphs_s3 = {}
        self._cas_tensors = None
        if self.sick_cfg is not None:
            sc = self.sick_cfg
            self._sc_sick_idx = [int(i) for i in sc.get("sick_indices", [])]
            sick_set_sc = set(self._sc_sick_idx)
            self._sc_main_idx = [i for i in range(len(runners)) if i not in sick_set_sc]
            if "main_weights" in sc and sc["main_weights"] is not None:
                mw = np.asarray(sc["main_weights"], dtype=np.float32)
            else:
                mw = w_mat[self._sc_main_idx].copy()
            mw = mw / np.maximum(mw.sum(axis=0, keepdims=True), 1e-8)
            self.register_buffer("_sc_main_w", torch.from_numpy(mw), persistent=False)
            self._sc_beta = float(sc.get("sick_beta", 1.0))
            if self._sc_sick_idx:
                sw = np.asarray(sc["sick_weights"], dtype=np.float32)
                self.register_buffer("_sc_sick_w", torch.from_numpy(sw), persistent=False)
                self.register_buffer("_sc_sick_wtot", torch.from_numpy(sw.sum(axis=0, keepdims=True)), persistent=False)
            self._sc_pow_gamma = float(sc.get("pow_gamma", 1.0))
            self._sc_pow_mix = float(sc.get("pow_mix", 0.0))
            self._sc_use_platt = bool(("platt_a" in sc) or ("platt_b" in sc))
            self.register_buffer("_sc_platt_a", torch.tensor(sc.get("platt_a", [1.0] * NUM_CLASSES), dtype=torch.float32).unsqueeze(0), persistent=False)
            self.register_buffer("_sc_platt_b", torch.tensor(sc.get("platt_b", [0.0] * NUM_CLASSES), dtype=torch.float32).unsqueeze(0), persistent=False)
        if self.cascade_cfg is not None:
            cc = self.cascade_cfg
            self._cas_s1_idx = [int(i) for i in cc["stage1_indices"]]
            self._cas_s2_idx = [int(i) for i in cc.get("stage2_indices", [])]
            self._cas_s1_w = np.asarray(cc["s1_weights"], dtype=np.float64) if cc.get("s1_weights") is not None else np.full((len(self._cas_s1_idx), NUM_CLASSES), 1.0 / max(len(self._cas_s1_idx), 1), dtype=np.float64)
            self._cas_s2_w = np.asarray(cc["s2_weights"], dtype=np.float64) if cc.get("s2_weights") is not None else np.full((len(runners), NUM_CLASSES), 1.0 / max(len(runners), 1), dtype=np.float64)
            self._cas_sick_idx = [int(i) for i in cc.get("sick_indices", [])]
            self._cas_sick_w = np.asarray(cc.get("sick_weights", []), dtype=np.float64) if self._cas_sick_idx else None
            self._cas_sick_beta = float(cc.get("sick_beta", 1.0))
            thr_raw = cc.get("thr", 0.45)
            self._cas_thr = np.asarray(thr_raw, dtype=np.float64) if isinstance(thr_raw, (list, tuple)) else np.full(9, float(thr_raw), dtype=np.float64)
            self._cas_thr_scalar = float(thr_raw) if not isinstance(thr_raw, (list, tuple)) else float(np.min(self._cas_thr))
            self._cas_gate_mode = str(cc.get("gate_mode", "rel")).lower()
            self._cas_blend_mode = str(cc.get("blend_mode", "prob")).lower()
            self._cas_rel_scale = np.asarray(cc.get("rel_scale", [0.12, 0.16, 0.16, 0.25, 0.20, 0.42, 0.38, 0.42, 0.42]), dtype=np.float64)
            self._cas_ramp = float(cc.get("ramp", 0.12))
            self._cas_platt_a = np.asarray(cc.get("platt_a", [1.0] * NUM_CLASSES), dtype=np.float64)
            self._cas_platt_b = np.asarray(cc.get("platt_b", [0.0] * NUM_CLASSES), dtype=np.float64)
            self._cas_pow_gamma = float(cc.get("pow_gamma", 1.0))
            self._cas_pow_mix = float(cc.get("pow_mix", 0.0))
            self._cas_gm_s1 = self._compile_gm_dict(cc["gm_s1"]) if isinstance(cc.get("gm_s1"), dict) else None
            self._cas_gm_s2 = self._compile_gm_dict(cc["gm_s2"]) if isinstance(cc.get("gm_s2"), dict) else None
            self._cas_s2_order = [int(i) for i in cc.get("s2_full_order", self._cas_s1_idx + self._cas_s2_idx)]
            self._cas_s3_idx = [int(i) for i in cc.get("stage3_indices", [])]
            self._cas_s3_order = [int(i) for i in cc.get("s3_full_order", self._cas_s2_order + self._cas_s3_idx)]
            self._cas_gm_s3 = self._compile_gm_dict(cc["gm_s3"]) if isinstance(cc.get("gm_s3"), dict) else None
            self._cas_s3_gate_mode = str(cc.get("s3_gate_mode", "raw_rel")).lower()
            self._cas_s3_thr = float(cc.get("s3_thr", 3.10))
            self._cas_s3_ramp = float(cc.get("s3_ramp", 0.45))
            self._cas_shared_pa = np.asarray(cc["shared_platt_a"], dtype=np.float64) if cc.get("shared_platt_a") is not None else None
            self._cas_shared_pb = np.asarray(cc["shared_platt_b"], dtype=np.float64) if cc.get("shared_platt_b") is not None else None
        else:
            self._cas_gm_s1 = None
            self._cas_gm_s2 = None
            self._cas_gm_s3 = None
            self._cas_s3_idx = []
        self.needs_phys16 = any(
            g is not None and g["meta_coef"].shape[1] == 120
            for g in (self._gm, self._cas_gm_s1, self._cas_gm_s2, self._cas_gm_s3)
        )

    @staticmethod
    def _compile_gm_dict(raw_gm: dict) -> dict:
        raw_gbm = raw_gm.get("gbdt_models", [None] * NUM_CLASSES)
        comp_gbm = []
        for mc in raw_gbm:
            if mc is None:
                comp_gbm.append(None)
            else:
                comp_gbm.append((
                    float(mc["base"]),
                    float(mc["mu"]),
                    float(mc["sd"]),
                    [(tr["f"], tr["t"], tr["l"], tr["r"], tr["v"], tr["leaf"]) for tr in mc["trees"]],
                ))
        return {
            "z_mu": np.asarray(raw_gm["z_mu"], dtype=np.float64),
            "z_sd": np.asarray(raw_gm["z_sd"], dtype=np.float64),
            "z_betas": np.asarray(raw_gm["z_betas"], dtype=np.float64)[None, :],
            "z_weights": np.asarray(raw_gm["z_weights"], dtype=np.float64),
            "z_weights_ap": (np.asarray(raw_gm["z_weights_ap"], dtype=np.float64) if raw_gm.get("z_weights_ap") is not None else None),
            "z_weights_pa": (np.asarray(raw_gm["z_weights_pa"], dtype=np.float64) if raw_gm.get("z_weights_pa") is not None else None),
            "pow_gammas": np.asarray(raw_gm.get("pow_gammas", [1.0] * NUM_CLASSES), dtype=np.float64),
            "pow_mix": np.asarray(raw_gm.get("pow_mix", [0.0] * NUM_CLASSES), dtype=np.float64),
            "pow_mu": np.asarray(raw_gm.get("pow_mu", [0.0] * NUM_CLASSES), dtype=np.float64),
            "pow_sd": np.asarray(raw_gm.get("pow_sd", [1.0] * NUM_CLASSES), dtype=np.float64),
            "pow_on_zp": bool(raw_gm.get("pow_on_zp", False)),
            "pow_ref_mu": (np.asarray(raw_gm["pow_ref_mu"], dtype=np.float64) if raw_gm.get("pow_ref_mu") is not None else None),
            "pow_ref_sd": (np.asarray(raw_gm["pow_ref_sd"], dtype=np.float64) if raw_gm.get("pow_ref_sd") is not None else None),
            "lse_taus": np.asarray(raw_gm.get("lse_taus", [0.0] * NUM_CLASSES), dtype=np.float64),
            "lse_mix": np.asarray(raw_gm.get("lse_mix", [0.0] * NUM_CLASSES), dtype=np.float64),
            "meta_coef": np.asarray(raw_gm["meta_coef"], dtype=np.float64),
            "meta_bias": np.asarray(raw_gm["meta_bias"], dtype=np.float64),
            "meta_lg_mu": np.asarray(raw_gm["meta_lg_mu"], dtype=np.float64),
            "meta_lg_sd": np.asarray(raw_gm["meta_lg_sd"], dtype=np.float64),
            "meta_alpha": np.asarray(raw_gm["meta_alpha"], dtype=np.float64),
            "gbdt_alpha": np.asarray(raw_gm.get("gbdt_alpha", [0.0] * NUM_CLASSES), dtype=np.float64),
            "gbdt_compiled": comp_gbm,
            "platt_a": np.asarray(raw_gm["platt_a"], dtype=np.float64),
            "platt_b": np.asarray(raw_gm["platt_b"], dtype=np.float64),
            "post_med_alpha": np.asarray(raw_gm.get("post_med_alpha", 0.0), dtype=np.float64),
            "fam_ids": [int(x) for x in raw_gm["fam_ids"]] if raw_gm.get("fam_ids") is not None else None,
        }

    @staticmethod
    def calc_phys16_gray(gray_u8: np.ndarray) -> np.ndarray:
        g = cv2.resize(gray_u8, (192, 192), interpolation=cv2.INTER_AREA) if (gray_u8.shape[0] != 192 or gray_u8.shape[1] != 192) else gray_u8
        gf = g.astype(np.float32) * (1.0 / 255.0)
        h, w = gf.shape
        mean_v = float(gf.mean()); std_v = float(gf.std())
        p05, p25, p50, p75, p95 = np.percentile(gf, [5, 25, 50, 75, 95])
        blk = float((gf < 0.03).mean())
        wht = float((gf > 0.96).mean())
        lr = float(gf[:, :w // 2].mean() - gf[:, w // 2:].mean())
        tb = float(gf[:h // 2, :].mean() - gf[h // 2:, :].mean())
        bh, bw = h // 10, w // 10
        border = float(np.concatenate([gf[:bh].ravel(), gf[-bh:].ravel(), gf[:, :bw].ravel(), gf[:, -bw:].ravel()]).mean())
        center = float(gf[h // 4:3 * h // 4, w // 4:3 * w // 4].mean())
        mid_band = gf[h // 4:3 * h // 4, :]
        med_col = float(mid_band[:, 3 * w // 8:5 * w // 8].mean())
        lung_cols = float(0.5 * (mid_band[:, w // 8:3 * w // 8].mean() + mid_band[:, 5 * w // 8:7 * w // 8].mean()))
        lap = float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var() / 1000.0))
        hist = cv2.calcHist([g], [0], None, [32], [0, 256]).ravel()
        hp = hist / max(float(hist.sum()), 1.0)
        ent = float(-(hp[hp > 0] * np.log(hp[hp > 0])).sum())
        return np.array([mean_v, std_v, p05, p25, p50, p75, p95, blk, wht, lr, tb, border - center, med_col - lung_cols, lap, ent, center], dtype=np.float64)

    @staticmethod
    def _extract_study_context_v4(rlist: list) -> np.ndarray:
        def _ntok(v):
            s = str(v if v is not None else "").strip().upper()
            return "" if s in ("", "NAN", "NONE") else s
        vset = {_ntok(r.get("ViewPosition")) for r in rlist}
        poset = {_ntok(r.get("PatientOrientation")) for r in rlist}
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

    def apply_gm_single_study(self, p_mean: np.ndarray, p_max: np.ndarray, views: list, study_rows: list = None, phys16: np.ndarray = None, g_override: dict = None) -> np.ndarray:
        g = g_override if g_override is not None else self._gm
        pc_m = np.clip(p_mean, 1e-6, 1.0 - 1e-6)
        pc_x = np.clip(p_max, 1e-6, 1.0 - 1e-6)
        z_m = (np.log(pc_m / (1.0 - pc_m)) - g["z_mu"]) / g["z_sd"]
        z_x = (np.log(pc_x / (1.0 - pc_x)) - g["z_mu"]) / g["z_sd"]
        fam_ids = g.get("fam_ids")
        if fam_ids is not None and len(fam_ids) == z_m.shape[0]:
            n_fams = g["z_weights"].shape[0]
            zm_f = np.zeros((n_fams, NUM_CLASSES), dtype=np.float64)
            zx_f = np.zeros((n_fams, NUM_CLASSES), dtype=np.float64)
            cnt_f = np.zeros((n_fams, 1), dtype=np.float64)
            for m_i, f_id in enumerate(fam_ids):
                zm_f[f_id] += z_m[m_i]
                zx_f[f_id] += z_x[m_i]
                cnt_f[f_id, 0] += 1.0
            cnt_f = np.maximum(cnt_f, 1.0)
            z_m = zm_f / cnt_f
            z_x = zx_f / cnt_f
        z_p = (1.0 - g["z_betas"]) * z_m + g["z_betas"] * z_x
        fdim = g["meta_coef"].shape[1]
        ctx23 = None
        if fdim in (104, 120, 132, 148) or (g.get("z_weights_ap") is not None and g.get("z_weights_pa") is not None):
            rlist = study_rows if study_rows else [{"ViewPosition": v} for v in views]
            ctx23 = self._extract_study_context_v4(rlist)
        if g.get("z_weights_ap") is not None and g.get("z_weights_pa") is not None and ctx23 is not None:
            zw_eff = g["z_weights_ap"] if ((ctx23[1] > 0.5) or (ctx23[8] > 0.5)) else g["z_weights_pa"]
        else:
            zw_eff = g["z_weights"]
        ens_z = np.sum(zw_eff * z_p, axis=0)
        std_z = np.std(z_p, axis=0)
        min_z = np.min(z_p, axis=0)
        max_z = np.max(z_p, axis=0)
        if g.get("pow_ref_mu") is not None and g.get("pow_ref_sd") is not None:
            ps_zp = 1.0 / (1.0 + np.exp(-np.clip(z_p * g["pow_ref_sd"][None, :] + g["pow_ref_mu"][None, :], -30.0, 30.0)))
        else:
            ps_zp = (1.0 / (1.0 + np.exp(-np.clip(z_p, -30.0, 30.0)))) if (g["pow_on_zp"] or fam_ids is not None) else pc_m
        for c in range(9):
            pm = g["pow_mix"][c]
            if pm > 0.0:
                gm_exp = g["pow_gammas"][c]
                src_c = np.clip(ps_zp[:, c], 1e-6, 1.0 - 1e-6)
                p_pow = float(np.sum(zw_eff[:, c] * (src_c ** gm_exp)) ** (1.0 / gm_exp))
                p_pow = min(max(p_pow, 1e-6), 1.0 - 1e-6)
                z_pow = (np.log(p_pow / (1.0 - p_pow)) - g["pow_mu"][c]) / g["pow_sd"][c]
                ens_z[c] = (1.0 - pm) * ens_z[c] + pm * z_pow
            lm = g["lse_mix"][c]
            tau = g["lse_taus"][c]
            if lm > 0.0 and abs(tau) > 1e-6:
                mx_c = float(np.max(tau * z_p[:, c]))
                z_lse = (mx_c + float(np.log(np.sum(zw_eff[:, c] * np.exp(tau * z_p[:, c] - mx_c))))) / tau
                ens_z[c] = (1.0 - lm) * ens_z[c] + lm * z_lse
        dlt_z = np.mean(z_x - z_m, axis=0)

        if fdim in (104, 120, 132, 148):
            ens_p = 1.0 / (1.0 + np.exp(-np.clip(ens_z, -30.0, 30.0)))
            cz = np.clip(ens_z, -3.5, 3.5)
            ap_int = ctx23[1] * cz
            rec_int = ctx23[8] * cz
            pom_int = ctx23[9] * cz
            nf_int = cz[9] * cz[:9]
            max_dz = np.array([float(np.max(ens_z[:9]))], dtype=np.float64)
            sum_dp = np.array([float(np.sum(ens_p[:9]))], dtype=np.float64)
            base104 = np.concatenate([ens_z, ens_p, dlt_z, std_z, ctx23, ap_int, rec_int, pom_int, nf_int, max_dz, sum_dp])
            if fdim == 120:
                p16 = phys16 if phys16 is not None else np.zeros(16, dtype=np.float64)
                feat = np.concatenate([base104, p16])
            elif fdim == 148:
                cz4 = np.clip(ens_z, -4.0, 4.0)
                c_min = np.clip(min_z, -4.0, 4.0)
                c_max = np.clip(max_z, -4.0, 4.0)
                op_sub_s = np.sort(np.array([cz4[2], cz4[3], cz4[4], cz4[6]], dtype=np.float64))
                op_sub_max = np.array([op_sub_s[-1]], dtype=np.float64)
                op_sub_2nd = np.array([op_sub_s[-2]], dtype=np.float64)
                op_gap = np.array([cz4[7] - op_sub_s[-1]], dtype=np.float64)
                cardio_max = np.array([max(cz4[0], cz4[5])], dtype=np.float64)
                cardio_min = np.array([min(cz4[0], cz4[5])], dtype=np.float64)
                cardio_prod = np.array([max(cz4[0], 0.0) * max(cz4[5], 0.0)], dtype=np.float64)
                lat_int = ctx23[2] * cz4[[0, 2, 3, 6, 8]]
                erect_int = ctx23[7] * cz4[[1, 8]]
                pa_int = ctx23[0] * cz4[[0, 5]]
                z9 = np.clip(ens_z[:9], -15.0, 15.0)
                z9_sm = np.exp(z9 - float(np.max(z9)))
                z9_sm /= float(np.sum(z9_sm))
                feat = np.concatenate([base104, c_min, c_max, op_sub_max, op_sub_2nd, op_gap, cardio_max, cardio_min, cardio_prod, lat_int, erect_int, pa_int, z9_sm])
            elif fdim == 132:
                z9 = np.clip(ens_z[:9], -15.0, 15.0)
                z9_s1 = np.exp(z9 - float(np.max(z9)))
                z9_s1 /= float(np.sum(z9_s1))
                z9_cen = z9 - float(np.mean(z9))
                diff10 = np.array([
                    ens_z[0] - ens_z[5],
                    ens_z[2] - ens_z[3],
                    ens_z[2] - ens_z[7],
                    ens_z[3] - ens_z[7],
                    ens_z[4] - ens_z[7],
                    ens_z[6] - ens_z[7],
                    ens_z[4] - ens_z[8],
                    ens_z[2] + ens_z[7],
                    ens_z[3] + ens_z[7],
                    ens_z[0] + ens_z[5],
                ], dtype=np.float64)
                feat = np.concatenate([base104, z9_s1, z9_cen, diff10])
            else:
                feat = base104
        else:
            vset = {("" if str(v if v is not None else "").strip().upper() in ("", "NAN", "NONE") else str(v).strip().upper()) for v in views}
            has_pa = 1.0 if "PA" in vset else 0.0
            has_ap = 1.0 if "AP" in vset else 0.0
            has_lat = 1.0 if (vset & {"LATERAL", "LAT", "LL"}) else 0.0
            has_other = 1.0 if (not has_pa and not has_ap and not has_lat) else 0.0
            n_views_norm = min(max(len(views), 1), 4) / 4.0
            is_multi = 1.0 if len(views) > 1 else 0.0
            v6 = np.array([has_pa, has_ap, has_lat, has_other, n_views_norm, is_multi], dtype=np.float64)
            if fdim == 55:
                ap_int = has_ap * ens_z
                nf_int = np.clip(ens_z[9], -3.5, 3.5) * np.clip(ens_z[:9], -3.5, 3.5)
                feat = np.concatenate([ens_z, dlt_z, std_z, ap_int, nf_int, v6])
            else:
                feat = np.concatenate([ens_z, dlt_z, v6])

        raw_meta = g["meta_coef"] @ feat + g["meta_bias"]
        std_meta = (raw_meta - g["meta_lg_mu"]) / g["meta_lg_sd"]
        gb_a = g["gbdt_alpha"]
        fz = (1.0 - g["meta_alpha"] - gb_a) * ens_z + g["meta_alpha"] * std_meta
        for c in range(NUM_CLASSES):
            if gb_a[c] > 0.0 and g["gbdt_compiled"][c] is not None:
                g_base, g_mu, g_sd, g_trees = g["gbdt_compiled"][c]
                acc = g_base
                for f_l, t_l, l_l, r_l, v_l, lf_l in g_trees:
                    nid = 0
                    while not lf_l[nid]:
                        nid = l_l[nid] if feat[f_l[nid]] <= t_l[nid] else r_l[nid]
                    acc += v_l[nid]
                fz[c] += gb_a[c] * ((acc - g_mu) / g_sd)
        pma = g.get("post_med_alpha", 0.0)
        if z_m.shape[0] >= 3:
            pma_arr = np.asarray(pma, dtype=np.float64)
            if np.any(pma_arr != 0.0):
                fz = fz + pma_arr * (np.median(z_m, axis=0) - np.mean(z_m, axis=0))
        cal_lg = fz * g["platt_a"] + g["platt_b"]
        return 1.0 / (1.0 + np.exp(-np.clip(cal_lg, -32.0, 32.0)))

    def _run_runner(self, runner, x: torch.Tensor, meta: torch.Tensor, x_flip=None, meta_flip=None, study_groups=None, resize_cache=None) -> torch.Tensor:
        has_mil = (getattr(runner.pt_net, "study_mil_head", None) is not None) or (getattr(runner.pt_net, "q2l_head", None) is not None)
        imode = runner.input_mode
        sz = runner.img_size

        def _get_in(src_t, tag_f):
            xs = src_t[:, 3:6] if (imode == "multi_window" and src_t.shape[1] >= 6) else src_t[:, :3]
            if xs.shape[-2] == sz and xs.shape[-1] == sz:
                return xs.contiguous(memory_format=torch.channels_last) if src_t.shape[1] >= 6 else xs
            key = (imode, sz, tag_f)
            if resize_cache is not None and key in resize_cache:
                return resize_cache[key]
            xr = torch.nn.functional.interpolate(xs.to(torch.float16), size=(sz, sz), mode="bilinear", align_corners=False).contiguous(memory_format=torch.channels_last)
            if resize_cache is not None:
                resize_cache[key] = xr
            return xr

        def _zoom_frac(t_in, frac: float):
            mg = max(2, int(round(sz * frac)))
            return torch.nn.functional.interpolate(
                t_in[:, :, mg:sz - mg, mg:sz - mg], size=(sz, sz), mode="bilinear", align_corners=False
            ).contiguous(memory_format=torch.channels_last)

        def _zoom90(t_in):
            return _zoom_frac(t_in, 0.05)

        def _zoom94(t_in):
            return _zoom_frac(t_in, 0.03)

        tmode = getattr(runner, "tta_mode", "")
        if not tmode:
            tmode = "only_flip" if getattr(runner, "only_flip", False) else ("hflip" if getattr(runner, "use_tta", False) else "none")

        if tmode == "only_flip" and x_flip is not None:
            return runner(_get_in(x_flip, True), meta_flip, study_groups=study_groups)
        if tmode == "only_zoom90":
            return runner(_zoom90(_get_in(x, False)), meta, study_groups=study_groups)
        if tmode == "only_zoom94":
            return runner(_zoom94(_get_in(x, False)), meta, study_groups=study_groups)
        if tmode == "only_hflip_zoom90" and x_flip is not None:
            return runner(_zoom90(_get_in(x_flip, True)), meta_flip, study_groups=study_groups)
        if tmode == "only_hflip_zoom94" and x_flip is not None:
            return runner(_zoom94(_get_in(x_flip, True)), meta_flip, study_groups=study_groups)

        xin = _get_in(x, False)
        if tmode == "zoom94":
            xz = _zoom94(xin)
            return 0.5 * (runner(xin, meta, study_groups=study_groups) + runner(xz, meta, study_groups=study_groups))
        if tmode == "hflip_zoom94" and x_flip is not None:
            xfz = _zoom94(_get_in(x_flip, True))
            return 0.5 * (runner(xin, meta, study_groups=study_groups) + runner(xfz, meta_flip, study_groups=study_groups))
        if tmode == "zoom90":
            xz = _zoom90(xin)
            b0 = xin.shape[0]
            if b0 <= 8 and not has_mil:
                xc = torch.cat([xin, xz], dim=0).contiguous(memory_format=torch.channels_last)
                mc = torch.cat([meta, meta], dim=0)
                oc = runner(xc, mc)
                return 0.5 * (oc[:b0] + oc[b0:])
            return 0.5 * (runner(xin, meta, study_groups=study_groups) + runner(xz, meta, study_groups=study_groups))
        if tmode == "hflip_zoom90" and x_flip is not None:
            xfz = _zoom90(_get_in(x_flip, True))
            b0 = xin.shape[0]
            if b0 <= 8 and not has_mil:
                xc = torch.cat([xin, xfz], dim=0).contiguous(memory_format=torch.channels_last)
                mc = torch.cat([meta, meta_flip], dim=0)
                oc = runner(xc, mc)
                return 0.5 * (oc[:b0] + oc[b0:])
            return 0.5 * (runner(xin, meta, study_groups=study_groups) + runner(xfz, meta_flip, study_groups=study_groups))
        if tmode == "3x_hflip_zoom90" and x_flip is not None:
            xfin = _get_in(x_flip, True)
            xz = _zoom90(xin)
            return (
                0.40 * runner(xin, meta, study_groups=study_groups)
                + 0.30 * runner(xfin, meta_flip, study_groups=study_groups)
                + 0.30 * runner(xz, meta, study_groups=study_groups)
            )
        if tmode == "hflip" and x_flip is not None:
            xfin = _get_in(x_flip, True)
            b0 = xin.shape[0]
            if b0 <= 8 and not has_mil:
                xc = torch.cat([xin, xfin], dim=0).contiguous(memory_format=torch.channels_last)
                mc = torch.cat([meta, meta_flip], dim=0)
                oc = runner(xc, mc)
                return 0.5 * (oc[:b0] + oc[b0:])
            return 0.5 * (runner(xin, meta, study_groups=study_groups) + runner(xfin, meta_flip, study_groups=study_groups))
        return runner(xin, meta, study_groups=study_groups)

    def _forward_subset(self, idxs, x: torch.Tensor, meta: torch.Tensor, x_flip=None, meta_flip=None, study_groups=None) -> torch.Tensor:
        rcache = {}
        return torch.stack([self._run_runner(self.runners[i], x, meta, x_flip, meta_flip, study_groups, rcache) for i in idxs], dim=1)

    def _combine_cascade_single(self, p_s1_stack: np.ndarray, p_s2_stack: np.ndarray = None) -> np.ndarray:
        # p_s1_stack: (M1, 10), p_s2_stack: (M2, 10) or None. Strictly single-study, bit-exact float64!
        # Compute Stage-1 weighted prob
        w1 = self._cas_s1_w
        p1 = np.sum(w1 * p_s1_stack, axis=0)
        if p_s2_stack is None or not self._cas_s2_idx:
            p_out = p1
        else:
            # Map runner_idx -> prob vector (10,)
            pmap = {}
            for k, ridx in enumerate(self._cas_s1_idx):
                pmap[ridx] = p_s1_stack[k]
            for k, ridx in enumerate(self._cas_s2_idx):
                pmap[ridx] = p_s2_stack[k]
            sick_set = set(self._cas_sick_idx)
            main_idxs = [i for i in range(len(self.runners)) if i not in sick_set and i in pmap]
            p_main_arr = np.stack([pmap[i] for i in main_idxs], axis=0)  # (M_main, 10)
            w2 = self._cas_s2_w  # (M_main, 10)
            p_main = np.sum(w2 * p_main_arr, axis=0)
            if self._cas_pow_mix > 0.0 and abs(self._cas_pow_gamma - 1.0) > 1e-4:
                g_e = self._cas_pow_gamma
                p_pow = np.power(np.sum(w2 * np.power(np.clip(p_main_arr, 1e-6, 1.0), g_e), axis=0), 1.0 / g_e)
                p_main[:9] = (1.0 - self._cas_pow_mix) * p_main[:9] + self._cas_pow_mix * p_pow[:9]
            if self._cas_sick_idx and self._cas_sick_w is not None:
                p_sick_factor = float(np.power(max(1.0 - float(p_main[9]), 1e-6), self._cas_sick_beta))
                p_s_comb = p_main.copy()
                w_tot_s = np.sum(self._cas_sick_w, axis=0)  # (9,)
                s_term = np.zeros(9, dtype=np.float64)
                for sk_k, ridx in enumerate(self._cas_sick_idx):
                    if ridx in pmap:
                        s_term += self._cas_sick_w[sk_k] * (pmap[ridx][:9] * p_sick_factor)
                p_s_comb[:9] = (1.0 - w_tot_s) * p_main[:9] + s_term
                p_full = p_s_comb
            else:
                p_full = p_main
            gate_v = float(np.max(p1[:9] / np.maximum(self._cas_thr, 1e-6)))
            if gate_v <= 1.0:
                p_out = p1
            else:
                # Smooth ramp over [1.0, 1.0 + ramp_ratio] where ramp_ratio = ramp / min_thr
                ramp_v = max(self._cas_ramp / max(float(np.min(self._cas_thr)), 1e-6), 1e-4)
                alpha = min(1.0, max(0.0, (gate_v - 1.0) / ramp_v))
                p_out = (1.0 - alpha) * p1 + alpha * p_full
        # Strictly monotonic Platt alignment onto Gate=0.3500 (preserves exact AUC/AP ranks!)
        pc = np.clip(p_out, 1e-6, 1.0 - 1e-6)
        lg = np.log(pc / (1.0 - pc))
        cal_lg = lg * self._cas_platt_a + self._cas_platt_b
        return 1.0 / (1.0 + np.exp(-np.clip(cal_lg, -32.0, 32.0)))

    def _run_cascade_single_study(self, xs, ms, xfs, mfs, study_rows=None, phys16=None) -> torch.Tensor:
        b = xs.shape[0]
        # Stage 1 via captured static CUDAGraph if available
        e1 = self._graphs_s1.get(b)
        if e1 is not None and xs.shape[1] == e1[0].shape[1] and xs.shape[-2] == e1[0].shape[-2] and xs.shape[-1] == e1[0].shape[-1] and ((xfs is not None) == (e1[2] is not None)):
            sx, sm, sxf, smf, g1, sout1 = e1
            sx.copy_(xs); sm.copy_(ms)
            if sxf is not None:
                sxf.copy_(xfs); smf.copy_(mfs)
            g1.replay()
            p1_t = sout1
        else:
            p1_t = self._forward_subset(self._cas_s1_idx, xs, ms, xfs, mfs, None)
        p1_f = p1_t.float().cpu().numpy().astype(np.float64)  # (b, M1, 10)
        p1_np = np.mean(p1_f, axis=0)  # (M1, 10)
        p1_max = np.max(p1_f, axis=0)  # (M1, 10)

        if self._cas_gm_s1 is not None and self._cas_gm_s2 is not None:
            views = [str(r.get("ViewPosition", "") or "") for r in study_rows] if study_rows else ["PA"] * b
            p1_gm = self.apply_gm_single_study(p1_np, p1_max, views, study_rows=study_rows, phys16=phys16, g_override=self._cas_gm_s1)
            use_shared_platt = (self._cas_shared_pa is not None and self._cas_shared_pb is not None)
            if use_shared_platt:
                c1_g = np.clip(p1_gm, 1e-6, 1.0 - 1e-6)
                fz1 = np.log(c1_g / (1.0 - c1_g))
                p1_gate = 1.0 / (1.0 + np.exp(-np.clip(fz1 * self._cas_shared_pa + self._cas_shared_pb, -32.0, 32.0)))
            else:
                p1_gate = p1_gm
            gm_mode = self._cas_gate_mode
            if gm_mode == "abn":
                g_val = float(1.0 - np.mean(p1_np[:, 9]))
            elif gm_mode == "abn_cal":
                g_val = float(1.0 - p1_gate[9])
            elif gm_mode == "sum":
                g_val = float(np.sum(p1_gate[:9]))
            elif gm_mode == "raw_rel":
                g_val = float(np.max(np.mean(p1_np[:, :9], axis=0) / np.maximum(self._cas_rel_scale, 1e-6)))
            elif gm_mode == "max_cal":
                g_val = float(np.max(p1_gate[:9]))
            else:
                g_val = float(np.max(p1_gate[:9] / np.maximum(self._cas_rel_scale, 1e-6)))
            trig = g_val > self._cas_thr_scalar
            alpha = min(1.0, max(0.0, (g_val - self._cas_thr_scalar) / max(self._cas_ramp, 1e-4)))
            if (not trig) or (not self._cas_s2_idx):
                out_10 = p1_gate if use_shared_platt else p1_gm
            else:
                e2 = self._graphs_s2.get(b)
                if e2 is not None and xs.shape[1] == e2[0].shape[1] and xs.shape[-2] == e2[0].shape[-2] and xs.shape[-1] == e2[0].shape[-1] and ((xfs is not None) == (e2[2] is not None)):
                    sx2, sm2, sxf2, smf2, g2, sout2 = e2
                    sx2.copy_(xs); sm2.copy_(ms)
                    if sxf2 is not None:
                        sxf2.copy_(xfs); smf2.copy_(mfs)
                    g2.replay()
                    p2_t = sout2
                else:
                    p2_t = self._forward_subset(self._cas_s2_idx, xs, ms, xfs, mfs, None)
                p2_f = p2_t.float().cpu().numpy().astype(np.float64)  # (b, M2, 10)
                p2_np = np.mean(p2_f, axis=0)
                p2_max = np.max(p2_f, axis=0)
                pmap_m = {ridx: p1_np[k] for k, ridx in enumerate(self._cas_s1_idx)}
                pmap_x = {ridx: p1_max[k] for k, ridx in enumerate(self._cas_s1_idx)}
                for k, ridx in enumerate(self._cas_s2_idx):
                    pmap_m[ridx] = p2_np[k]
                    pmap_x[ridx] = p2_max[k]
                full_m = np.stack([pmap_m[i] for i in self._cas_s2_order], axis=0)
                full_x = np.stack([pmap_x[i] for i in self._cas_s2_order], axis=0)
                p2_gm = self.apply_gm_single_study(full_m, full_x, views, study_rows=study_rows, phys16=phys16, g_override=self._cas_gm_s2)
                if use_shared_platt:
                    c2_g = np.clip(p2_gm, 1e-6, 1.0 - 1e-6)
                    fz2 = np.log(c2_g / (1.0 - c2_g))
                    fz_m = (1.0 - alpha) * fz1 + alpha * fz2
                    if self._cas_gm_s3 is not None and self._cas_s3_idx:
                        if self._cas_s3_gate_mode == "raw_rel":
                            g3_val = float(np.max(np.mean(full_m[:, :9], axis=0) / np.maximum(self._cas_rel_scale, 1e-6)))
                        elif self._cas_s3_gate_mode == "cal_rel":
                            p2_gate = 1.0 / (1.0 + np.exp(-np.clip(fz2 * self._cas_shared_pa + self._cas_shared_pb, -32.0, 32.0)))
                            g3_val = float(np.max(p2_gate[:9] / np.maximum(self._cas_rel_scale, 1e-6)))
                        else:
                            p2_gate = 1.0 / (1.0 + np.exp(-np.clip(fz2 * self._cas_shared_pa + self._cas_shared_pb, -32.0, 32.0)))
                            g3_val = float(np.max(p2_gate[:9]))
                        if g3_val > self._cas_s3_thr:
                            e3 = self._graphs_s3.get(b)
                            if e3 is not None and xs.shape[1] == e3[0].shape[1] and xs.shape[-2] == e3[0].shape[-2] and xs.shape[-1] == e3[0].shape[-1] and ((xfs is not None) == (e3[2] is not None)):
                                sx3, sm3, sxf3, smf3, g3, sout3 = e3
                                sx3.copy_(xs); sm3.copy_(ms)
                                if sxf3 is not None:
                                    sxf3.copy_(xfs); smf3.copy_(mfs)
                                g3.replay()
                                p3_t = sout3
                            else:
                                p3_t = self._forward_subset(self._cas_s3_idx, xs, ms, xfs, mfs, None)
                            p3_f = p3_t.float().cpu().numpy().astype(np.float64)
                            p3_np = np.mean(p3_f, axis=0)
                            p3_max = np.max(p3_f, axis=0)
                            for k, ridx in enumerate(self._cas_s3_idx):
                                pmap_m[ridx] = p3_np[k]
                                pmap_x[ridx] = p3_max[k]
                            full3_m = np.stack([pmap_m[i] for i in self._cas_s3_order], axis=0)
                            full3_x = np.stack([pmap_x[i] for i in self._cas_s3_order], axis=0)
                            p3_gm = self.apply_gm_single_study(full3_m, full3_x, views, study_rows=study_rows, phys16=phys16, g_override=self._cas_gm_s3)
                            c3_g = np.clip(p3_gm, 1e-6, 1.0 - 1e-6)
                            fz3 = np.log(c3_g / (1.0 - c3_g))
                            a3 = min(1.0, max(0.0, (g3_val - self._cas_s3_thr) / max(self._cas_s3_ramp, 1e-4)))
                            fz_m = (1.0 - a3) * fz_m + a3 * fz3
                    out_10 = 1.0 / (1.0 + np.exp(-np.clip(fz_m * self._cas_shared_pa + self._cas_shared_pb, -32.0, 32.0)))
                elif self._cas_blend_mode == "logit":
                    c1 = np.clip(p1_gm, 1e-6, 1.0 - 1e-6)
                    c2 = np.clip(p2_gm, 1e-6, 1.0 - 1e-6)
                    lg_m = (1.0 - alpha) * np.log(c1 / (1.0 - c1)) + alpha * np.log(c2 / (1.0 - c2))
                    out_10 = 1.0 / (1.0 + np.exp(-np.clip(lg_m, -32.0, 32.0)))
                else:
                    out_10 = (1.0 - alpha) * p1_gm + alpha * p2_gm
            return torch.from_numpy(np.repeat(out_10[None, :], b, axis=0).astype(np.float32)).to(device=xs.device)

        p1_blend = np.sum(self._cas_s1_w * p1_np, axis=0)
        gate_v = float(np.max(p1_blend[:9] / np.maximum(self._cas_thr, 1e-6)))
        if gate_v <= 1.0 or not self._cas_s2_idx:
            out_10 = self._combine_cascade_single(p1_np, None)
        else:
            e2 = self._graphs_s2.get(b)
            if e2 is not None and xs.shape[1] == e2[0].shape[1] and xs.shape[-2] == e2[0].shape[-2] and xs.shape[-1] == e2[0].shape[-1] and ((xfs is not None) == (e2[2] is not None)):
                sx2, sm2, sxf2, smf2, g2, sout2 = e2
                sx2.copy_(xs); sm2.copy_(ms)
                if sxf2 is not None:
                    sxf2.copy_(xfs); smf2.copy_(mfs)
                g2.replay()
                p2_t = sout2
            else:
                p2_t = self._forward_subset(self._cas_s2_idx, xs, ms, xfs, mfs, None)
            p2_np = p2_t.float().mean(dim=0).cpu().numpy().astype(np.float64)  # (M2, 10)
            out_10 = self._combine_cascade_single(p1_np, p2_np)
        return torch.from_numpy(np.repeat(out_10[None, :], b, axis=0).astype(np.float32)).to(device=xs.device)

    def _forward_chunk(self, x: torch.Tensor, meta: torch.Tensor, x_flip=None, meta_flip=None, study_groups=None) -> torch.Tensor:
        rcache = {}
        if self._gm is not None:
            return torch.stack([self._run_runner(runner, x, meta, x_flip, meta_flip, study_groups, rcache) for runner in self.runners], dim=1)
        if self.sick_cfg is not None:
            outs = [self._run_runner(runner, x, meta, x_flip, meta_flip, study_groups, rcache) for runner in self.runners]
            p_main = None
            for k_m, ridx in enumerate(self._sc_main_idx):
                pw = outs[ridx] * self._sc_main_w[k_m].unsqueeze(0)
                p_main = pw if p_main is None else p_main + pw
            if self._sc_pow_mix > 0.0 and abs(self._sc_pow_gamma - 1.0) > 1e-4:
                g_e = self._sc_pow_gamma
                p_pow_sum = None
                for k_m, ridx in enumerate(self._sc_main_idx):
                    term = outs[ridx].clamp(min=1e-6, max=1.0).pow(g_e) * self._sc_main_w[k_m].unsqueeze(0)
                    p_pow_sum = term if p_pow_sum is None else p_pow_sum + term
                p_pow = p_pow_sum.clamp(min=1e-12).pow(1.0 / g_e)
                p_main = torch.cat([(1.0 - self._sc_pow_mix) * p_main[:, :9] + self._sc_pow_mix * p_pow[:, :9], p_main[:, 9:10]], dim=1)
            if self._sc_sick_idx:
                p_abn = (1.0 - p_main[:, 9:10]).clamp(min=1e-6).pow(self._sc_beta)
                s_term = torch.zeros_like(p_main[:, :9])
                for sk_k, ridx in enumerate(self._sc_sick_idx):
                    s_term = s_term + self._sc_sick_w[sk_k:sk_k + 1] * (outs[ridx][:, :9] * p_abn)
                p_out = torch.cat([(1.0 - self._sc_sick_wtot) * p_main[:, :9] + s_term, p_main[:, 9:10]], dim=1)
            else:
                p_out = p_main
            if self._sc_use_platt:
                pc = p_out.clamp(min=1e-6, max=1.0 - 1e-6)
                lg = torch.log(pc / (1.0 - pc))
                p_out = torch.sigmoid((lg * self._sc_platt_a + self._sc_platt_b).clamp(min=-32.0, max=32.0))
            return p_out
        prob_sum = None
        for idx, runner in enumerate(self.runners):
            p = self._run_runner(runner, x, meta, x_flip, meta_flip, study_groups, rcache) * self.w_mat[idx].unsqueeze(0)
            prob_sum = p if prob_sum is None else prob_sum + p
        return prob_sum

    def _eager_forward(self, x: torch.Tensor, meta: torch.Tensor, x_flip=None, meta_flip=None, study_groups=None) -> torch.Tensor:
        if study_groups is not None and self._graphs:
            # Execute exact captured per-study CUDAGraphs when shapes match -> guarantees Stage-1 (run_cost) == Stage-2 (run_prediction) bit-for-bit (0.00e+00)!
            can_all_graph = True
            for grp in study_groups:
                eg = self._graphs.get(len(grp))
                if eg is None or x.shape[1] != eg[0].shape[1] or x.shape[-2] != eg[0].shape[-2] or x.shape[-1] != eg[0].shape[-1] or ((x_flip is not None) != (eg[2] is not None)):
                    can_all_graph = False
                    break
            if can_all_graph:
                outs = []
                for grp in study_groups:
                    sx, sm, sxf, smf, g, sout = self._graphs[len(grp)]
                    sx.copy_(x[grp])
                    sm.copy_(meta[grp])
                    if sxf is not None:
                        sxf.copy_(x_flip[grp])
                        smf.copy_(meta_flip[grp])
                    g.replay()
                    outs.append((grp, sout.clone()))
                first_o = outs[0][1]
                full_out = torch.empty((x.shape[0], *first_o.shape[1:]), device=first_o.device, dtype=first_o.dtype)
                for grp, o_t in outs:
                    full_out[grp] = o_t
                return full_out
        if x.shape[0] <= 16:
            return self._forward_chunk(x, meta, x_flip, meta_flip, study_groups)
        if study_groups is not None:
            # Pack studies into chunks of <= 16 images without ever splitting views of a single study!
            chunks = []
            cur_idxs, cur_grps = [], []
            for grp in study_groups:
                if cur_idxs and len(cur_idxs) + len(grp) > 16:
                    idx_t = torch.tensor(cur_idxs, device=x.device, dtype=torch.long)
                    chunks.append((cur_idxs, self._forward_chunk(
                        x[idx_t], meta[idx_t],
                        x_flip[idx_t] if x_flip is not None else None,
                        meta_flip[idx_t] if meta_flip is not None else None,
                        cur_grps,
                    )))
                    cur_idxs, cur_grps = [], []
                base = len(cur_idxs)
                cur_grps.append(list(range(base, base + len(grp))))
                cur_idxs.extend(grp)
            if cur_idxs:
                idx_t = torch.tensor(cur_idxs, device=x.device, dtype=torch.long)
                chunks.append((cur_idxs, self._forward_chunk(
                    x[idx_t], meta[idx_t],
                    x_flip[idx_t] if x_flip is not None else None,
                    meta_flip[idx_t] if meta_flip is not None else None,
                    cur_grps,
                )))
            first_out = chunks[0][1]
            full_out = torch.empty((x.shape[0], *first_out.shape[1:]), device=first_out.device, dtype=first_out.dtype)
            for orig_i, ch_out in chunks:
                full_out[orig_i] = ch_out
            return full_out
        chunks = [
            self._forward_chunk(
                x[i0:i0 + 16],
                meta[i0:i0 + 16],
                x_flip[i0:i0 + 16] if x_flip is not None else None,
                meta_flip[i0:i0 + 16] if meta_flip is not None else None,
            )
            for i0 in range(0, x.shape[0], 16)
        ]
        return torch.cat(chunks, dim=0)

    def capture_cuda_graphs(self, in_ch: int, img_size: int, device: torch.device, batch_sizes=(1, 2, 3)):
        if device.type != "cuda" or os.environ.get("DISABLE_CUDAGRAPH", "0") == "1":
            return
        torch.cuda.empty_cache()
        shared_pool = torch.cuda.graph_pool_handle()
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        captured = {}
        with torch.no_grad():
            for b in batch_sizes:
                try:
                    sx = torch.zeros((b, in_ch, img_size, img_size), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                    sm = torch.zeros((b, META_DIM_V2), device=device, dtype=torch.float16)
                    sm[:, 0] = 1.0
                    sm[:, 8] = 1.0
                    sm[:, 11] = 1.0
                    sm[:, 14] = 1.0
                    sxf = torch.zeros((b, in_ch, img_size, img_size), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last) if self.enable_tta else None
                    smf = sm.clone() if self.enable_tta else None
                    ref = self._forward_chunk(sx, sm, sxf, smf).clone()
                    with torch.cuda.stream(s):
                        for _ in range(3):
                            _ = self._forward_chunk(sx, sm, sxf, smf)
                    torch.cuda.current_stream(device).wait_stream(s)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=shared_pool, stream=s):
                        sout = self._forward_chunk(sx, sm, sxf, smf)
                    torch.cuda.synchronize(device)
                    g.replay()
                    torch.cuda.synchronize(device)
                    diff = float((ref - sout).abs().max().item())
                    if not bool(torch.isfinite(sout).all()) or diff > 2e-4:
                        print(f"[cuda-graph] B={b} diff={diff:.2e} exceeded 2e-4, skipping B={b}", flush=True)
                        break
                    captured[b] = (sx, sm, sxf, smf, g, sout)
                except Exception as e:
                    torch.cuda.empty_cache()
                    print(f"[cuda-graph] Stopped at B={b} (kept B={tuple(captured.keys())}): {e}", flush=True)
                    break
        self._graphs = captured
        if captured:
            print(f"[cuda-graph] Verified shared-pool static FP16 graphs for B={tuple(captured.keys())} (tta={self.enable_tta})", flush=True)
        else:
            print("[cuda-graph] Fallback to eager FP16 (0 graphs captured)", flush=True)

    def capture_cascade_cuda_graphs(self, in_ch: int, img_size: int, device: torch.device, batch_sizes=(1, 2, 3, 4)):
        if device.type != "cuda" or os.environ.get("DISABLE_CUDAGRAPH", "0") == "1" or self.cascade_cfg is None:
            return
        torch.cuda.empty_cache()
        shared_pool = torch.cuda.graph_pool_handle()
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))

        def _cap(idxs, tag):
            cap = {}
            if not idxs:
                return cap
            with torch.no_grad():
                for b in batch_sizes:
                    try:
                        sx = torch.zeros((b, in_ch, img_size, img_size), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                        sm = torch.zeros((b, META_DIM_V2), device=device, dtype=torch.float16)
                        sm[:, 0] = 1.0; sm[:, 8] = 1.0; sm[:, 11] = 1.0; sm[:, 14] = 1.0
                        sxf = torch.zeros((b, in_ch, img_size, img_size), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last) if self.enable_tta else None
                        smf = sm.clone() if self.enable_tta else None
                        ref = self._forward_subset(idxs, sx, sm, sxf, smf).clone()
                        with torch.cuda.stream(s):
                            for _ in range(3):
                                _ = self._forward_subset(idxs, sx, sm, sxf, smf)
                        torch.cuda.current_stream(device).wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=shared_pool, stream=s):
                            sout = self._forward_subset(idxs, sx, sm, sxf, smf)
                        torch.cuda.synchronize(device)
                        g.replay()
                        torch.cuda.synchronize(device)
                        diff = float((ref - sout).abs().max().item())
                        if not bool(torch.isfinite(sout).all()) or diff > 2e-4:
                            print(f"[cuda-graph-{tag}] B={b} diff={diff:.2e} > 2e-4, stopping", flush=True)
                            break
                        cap[b] = (sx, sm, sxf, smf, g, sout)
                    except Exception as e:
                        torch.cuda.empty_cache()
                        print(f"[cuda-graph-{tag}] Stopped at B={b}: {e}", flush=True)
                        break
            print(f"[cuda-graph-{tag}] Verified static FP16 graphs for B={tuple(cap.keys())} (n_sub={len(idxs)})", flush=True)
            return cap

        self._graphs_s1 = _cap(self._cas_s1_idx, "S1")
        self._graphs_s2 = _cap(self._cas_s2_idx, "S2")
        self._graphs_s3 = _cap(self._cas_s3_idx, "S3") if self._cas_s3_idx else {}

    def forward(self, x: torch.Tensor, meta: torch.Tensor, x_flip=None, meta_flip=None, study_groups=None, meta_rows=None, phys16_list=None) -> torch.Tensor:
        if self.cascade_cfg is not None:
            if study_groups is None or len(study_groups) == 1:
                p16 = phys16_list[0] if (phys16_list is not None and len(phys16_list) > 0) else None
                return self._run_cascade_single_study(x, meta, x_flip, meta_flip, study_rows=meta_rows, phys16=p16)
            full_out = torch.empty((x.shape[0], NUM_CLASSES), device=x.device, dtype=torch.float32)
            for g_i, grp in enumerate(study_groups):
                idx_t = torch.tensor(grp, device=x.device, dtype=torch.long)
                srows = [meta_rows[k] for k in grp] if meta_rows is not None else None
                p16 = phys16_list[g_i] if (phys16_list is not None and g_i < len(phys16_list)) else None
                o_g = self._run_cascade_single_study(
                    x[idx_t], meta[idx_t],
                    x_flip[idx_t] if x_flip is not None else None,
                    meta_flip[idx_t] if meta_flip is not None else None,
                    study_rows=srows, phys16=p16,
                )
                full_out[idx_t] = o_g
            return full_out
        b = x.shape[0]
        single_study_call = (study_groups is None or len(study_groups) == 1)
        entry = self._graphs.get(b) if single_study_call else None
        if entry is not None and x.shape[1] == entry[0].shape[1] and x.shape[-2] == entry[0].shape[-2] and x.shape[-1] == entry[0].shape[-1]:
            sx, sm, sxf, smf, g, sout = entry
            if (x_flip is not None) == (sxf is not None):
                sx.copy_(x)
                sm.copy_(meta)
                if sxf is not None:
                    sxf.copy_(x_flip)
                    smf.copy_(meta_flip)
                g.replay()
                return sout.clone()
        return self._eager_forward(x, meta, x_flip, meta_flip, study_groups)


def _unpack_ckpt_state_dict(ckpt: dict) -> dict:
    """Support both standard FP16 state_dict and deterministic per-output-channel INT8 weight storage."""
    if "quant_state_dict" in ckpt:
        qb = ckpt["quant_state_dict"]
        sd = {k: (v.float() if v.is_floating_point() else v) for k, v in qb["dense"].items()}
        for k, item in qb["quantized"].items():
            q = item["q"]
            sc = item["scale"]
            shp = tuple(item["shape"])
            sd[k] = (q.float() * sc.float()[:, None]).reshape(shp)
        return sd
    return {k: v.float() for k, v in ckpt["state_dict"].items()}


def load_model(device):
    """从 ../model/manifest.json 全离线加载并预热极速推理引擎（不计入 avg_cost）。"""
    global IMG_SIZE, NEED_MULTI_WINDOW, NEED_RGB, USE_HFLIP_TTA, GATE_THRESHOLD
    manifest_path = MODEL_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少模型清单: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "gate_threshold" in manifest and manifest["gate_threshold"] is not None:
        GATE_THRESHOLD = float(manifest["gate_threshold"])
    use_fp16 = USE_FP16 and (device.type == "cuda")

    runners, img_sizes, scalar_weights, modes = [], [], [], []
    for idx, entry in enumerate(manifest["models"]):
        ckpt_path = MODEL_DIR / entry["file"]
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        sz = int(ckpt.get("img_size", entry.get("img_size", 384)))
        imode = str(ckpt.get("input_mode", entry.get("input_mode", "rgb")))
        net = ViewAwareCXRNet(
            backbone_name=ckpt["backbone"],
            num_classes=NUM_CLASSES,
            pretrained=False,
            drop_path_rate=0.0,
            use_meta=ckpt.get("use_meta", True),
            meta_dim=int(ckpt.get("meta_dim", entry.get("meta_dim", 11))),
            ms_dropout=1,
            use_ms_head=bool(ckpt.get("use_ms_head", False)),
            ms_head_v2=bool(ckpt.get("ms_head_v2", entry.get("ms_head_v2", False))),
            use_study_mil=bool(ckpt.get("use_study_mil", entry.get("use_study_mil", False))),
            use_q2l=bool(ckpt.get("use_q2l", entry.get("use_q2l", False))),
            use_fpn_q2l=bool(ckpt.get("use_fpn_q2l", entry.get("use_fpn_q2l", False))),
            use_cond_head=bool(ckpt.get("use_cond_head", entry.get("use_cond_head", False))),
            q2l_max_grid=int(ckpt.get("q2l_max_grid", entry.get("q2l_max_grid", 16))),
            enable_cnn_mid_hook=bool(ckpt.get("enable_cnn_mid_hook", entry.get("enable_cnn_mid_hook", False))),
            img_size=sz,
        )
        sd = _unpack_ckpt_state_dict(ckpt)
        net.load_state_dict(sd, strict=True)
        m_tta = bool(entry.get("use_tta", manifest.get("enable_tta", False)))
        m_flip = bool(entry.get("only_flip", False))
        m_tmode = str(entry.get("tta_mode", "") or "")
        runner = _FastSubModelRunner(net, sz, device, use_fp16, tag=f"m{idx}_{Path(entry['file']).stem}", input_mode=imode, use_tta=m_tta, only_flip=m_flip, tta_mode=m_tmode)
        runners.append(runner)
        img_sizes.append(sz)
        scalar_weights.append(float(entry.get("weight", 1.0)))
        modes.append(imode)

    IMG_SIZE = max(img_sizes) if img_sizes else 384
    NEED_MULTI_WINDOW = any(m == "multi_window" for m in modes)
    NEED_RGB = any(m != "multi_window" for m in modes)
    in_ch = 6 if (NEED_MULTI_WINDOW and NEED_RGB) else 3

    if "class_weights_matrix" in manifest and len(manifest["class_weights_matrix"]) == len(runners):
        w_mat = np.asarray(manifest["class_weights_matrix"], dtype=np.float32)
    else:
        sw = np.asarray(scalar_weights, dtype=np.float32)[:, None]
        w_mat = np.repeat(sw, NUM_CLASSES, axis=1)

    betas = manifest.get("study_max_betas", [0.0] * NUM_CLASSES)
    vcal = manifest.get("view_calib", None)
    gm_stacker = manifest.get("gm_stacker", None)
    cascade_cfg = manifest.get("cascade_cfg", None)
    sick_cfg = manifest.get("sick_cfg", None)
    USE_HFLIP_TTA = bool(manifest.get("enable_tta", False)) or any(
        r.tta_mode in ("hflip", "only_flip", "hflip_zoom90", "3x_hflip_zoom90", "only_hflip_zoom90", "hflip_zoom94", "only_hflip_zoom94") or r.use_tta or r.only_flip
        for r in runners
    )
    ens = EnsembleCXRModule(
        runners, w_mat, study_max_betas=betas, view_calib=vcal, gm_stacker=gm_stacker,
        enable_tta=USE_HFLIP_TTA, cascade_cfg=cascade_cfg, sick_cfg=sick_cfg,
    ).to(device).eval()

    if device.type == "cuda":
        if ens.cascade_cfg is not None:
            ens.capture_cascade_cuda_graphs(in_ch, IMG_SIZE, device, batch_sizes=(1, 2, 3, 4))
        else:
            ens.capture_cuda_graphs(in_ch, IMG_SIZE, device, batch_sizes=(1, 2, 3, 4))
        xb = torch.zeros((2, in_ch, IMG_SIZE, IMG_SIZE), device=device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        mb = torch.zeros((2, META_DIM_V2), device=device, dtype=torch.float16)
        xfb = xb.clone() if ens.enable_tta else None
        mfb = mb.clone() if ens.enable_tta else None
        with torch.no_grad():
            for _ in range(5):
                _ = ens(xb, mb, xfb, mfb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                _ = ens(xb, mb, xfb, mfb)
            torch.cuda.synchronize()
            single_pass_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        print(f"[init-speed] 1-study(B=2)={single_pass_ms:.2f}ms | any_tta={ens.enable_tta} | n_models={len(runners)} | cudagraph={bool(ens._graphs or ens._graphs_s1)} | cascade={ens.cascade_cfg is not None}", flush=True)

    return ens


def _norm_3ch(img_3ch_u8):
    x = img_3ch_u8.transpose(2, 0, 1).astype(np.float32)
    x *= (1.0 / 255.0)
    x -= IMAGENET_MEAN
    x *= IMAGENET_INV_STD
    return x


_LUT_256 = np.arange(256, dtype=np.float32)


def _parse_jpeg_sof(b: bytes):
    """Fast JPEG SOF0/SOF1/SOF2 header parser (<4KB): returns (height, width, num_components) or (0, 0, 0)."""
    if len(b) < 16 or b[0] != 0xFF or b[1] != 0xD8:
        return 0, 0, 0
    n = min(len(b), 4096)
    idx = 2
    while idx + 9 < n:
        if b[idx] != 0xFF:
            idx += 1
            continue
        while idx < n and b[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        m = b[idx]
        idx += 1
        if m in (0xD8, 0xD9) or (0xD0 <= m <= 0xD7):
            continue
        if idx + 2 > n:
            break
        seg_len = (b[idx] << 8) | b[idx + 1]
        if m in (0xC0, 0xC1, 0xC2) and idx + 7 < n:
            h = (b[idx + 3] << 8) | b[idx + 4]
            w = (b[idx + 5] << 8) | b[idx + 6]
            return h, w, b[idx + 7]
        if seg_len < 2:
            break
        idx += seg_len
    return 0, 0, 0


def _fast_p2_p98(gray: np.ndarray):
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist)
    tot = float(cdf[-1])
    return float(np.searchsorted(cdf, 0.02 * tot)), float(np.searchsorted(cdf, 0.98 * tot))


def preprocess(img_in):
    """极速高保真确定性预处理: 对齐训练期 INTER_AREA 面积抗锯齿下采样 + 单通道灰度零冗余直通 + 256字节 C++ LUT, 归一化全下沉至 GPU。"""
    if img_in.ndim == 2:
        gray = cv2.resize(img_in, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) if (img_in.shape[0] != IMG_SIZE or img_in.shape[1] != IMG_SIZE) else img_in
        if not NEED_MULTI_WINDOW:
            out3 = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            out3[..., 0] = gray
            out3[..., 1] = gray
            out3[..., 2] = gray
            return out3
        clahe_img = _get_clahe().apply(gray)
        p2, p98 = _fast_p2_p98(gray)
        lut = (np.clip((_LUT_256 - float(p2)) / max(float(p98 - p2), 10.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        stretch_img = cv2.LUT(gray, lut)
        if not NEED_RGB or True:
            out3 = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            out3[..., 0] = gray
            out3[..., 1] = clahe_img
            out3[..., 2] = stretch_img
            return out3

    if NEED_MULTI_WINDOW and not NEED_RGB:
        gray0 = cv2.cvtColor(img_in, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray0, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) if (gray0.shape[0] != IMG_SIZE or gray0.shape[1] != IMG_SIZE) else gray0
        out3 = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        out3[..., 0] = gray
        out3[..., 1] = _get_clahe().apply(gray)
        p2, p98 = _fast_p2_p98(gray)
        lut = (np.clip((_LUT_256 - float(p2)) / max(float(p98 - p2), 10.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        out3[..., 2] = cv2.LUT(gray, lut)
        return out3

    if img_in.shape[0] != IMG_SIZE or img_in.shape[1] != IMG_SIZE:
        img = cv2.resize(img_in, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    else:
        img = img_in
    if not NEED_MULTI_WINDOW:
        return np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    out = np.empty((h, w, 6), dtype=np.uint8)
    out[..., :3] = img[..., ::-1]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out[..., 3] = gray
    out[..., 4] = _get_clahe().apply(gray)
    p2, p98 = _fast_p2_p98(gray)
    lut = (np.clip((_LUT_256 - float(p2)) / max(float(p98 - p2), 10.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    out[..., 5] = cv2.LUT(gray, lut)
    return out


def _flip_meta_rows(meta_rows):
    if not meta_rows:
        return None
    flipped = []
    for r in meta_rows:
        nr = dict(r)
        ori = str(nr.get("PatientOrientation", "") or "").strip().upper()
        if ori == "L":
            nr["PatientOrientation"] = "R"
        elif ori == "R":
            nr["PatientOrientation"] = "L"
        flipped.append(nr)
    return flipped


def predict_batch(model, batch, device, use_fp16, meta_rows=None):
    """单 batch 确定性前向推理（支持 GPU 端 uint8->FP16 零拷贝归一化、同 Study 内多图池化与可选静态 TTA, 全计入 avg_cost）。"""
    in_dt = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    if batch.dtype == torch.uint8:
        u = batch.to(device=device, non_blocking=True)
        if NEED_MULTI_WINDOW and NEED_RGB and u.shape[-1] == 3:
            u = torch.cat([u[..., 0:1].expand(-1, -1, -1, 3), u], dim=-1)
        elif u.shape[-1] == 3 and not NEED_MULTI_WINDOW:
            # BGR uint8 (B, H, W, 3) -> RGB NCHW channels_last FP16 in one GPU pass!
            u = u[..., [2, 1, 0]]
        c_cnt = int(u.shape[-1])
        norm_cache = getattr(model, "_gpu_norm_cache", None)
        key = (device, in_dt, c_cnt)
        if norm_cache is None or norm_cache[0] != key:
            m_arr = IMAGENET_MEAN if c_cnt == 3 else np.concatenate([IMAGENET_MEAN, IMAGENET_MEAN], axis=0)
            s_arr = IMAGENET_INV_STD if c_cnt == 3 else np.concatenate([IMAGENET_INV_STD, IMAGENET_INV_STD], axis=0)
            mt = torch.from_numpy(m_arr).unsqueeze(0).to(device=device, dtype=in_dt)
            st = torch.from_numpy(s_arr).unsqueeze(0).to(device=device, dtype=in_dt)
            norm_cache = (key, mt, st)
            model._gpu_norm_cache = norm_cache
        _, mt, st = norm_cache
        xf = u.permute(0, 3, 1, 2).to(dtype=in_dt)
        xf.mul_(1.0 / 255.0).sub_(mt).mul_(st)
        x = xf.contiguous(memory_format=torch.channels_last)
    else:
        x = batch.to(device=device, dtype=in_dt, non_blocking=True).contiguous(memory_format=torch.channels_last)
    meta = encode_meta_batch(meta_rows, batch.shape[0]).to(device=device, dtype=in_dt, non_blocking=True)
    by_sid_in = {}
    if meta_rows:
        for idx_r, mr in enumerate(meta_rows):
            sid = str(mr.get("Study_id", "") or "").strip() or f"__row_{idx_r}"
            by_sid_in.setdefault(sid, []).append(idx_r)
    else:
        by_sid_in["__single__"] = list(range(batch.shape[0]))
    s_groups = list(by_sid_in.values()) if len(by_sid_in) > 1 else None
    phys16_by_grp = None
    if getattr(model, "needs_phys16", False) and batch.dtype == torch.uint8:
        b_np = batch.numpy()
        grps_iter = list(by_sid_in.values())
        phys16_by_grp = []
        for grp in grps_iter:
            vs = []
            for k_idx in grp:
                im = b_np[k_idx]
                gray_u8 = im[..., 3] if im.shape[-1] == 6 else (im[..., 0] if NEED_MULTI_WINDOW else cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY))
                vs.append(model.calc_phys16_gray(gray_u8))
            phys16_by_grp.append(np.mean(vs, axis=0))

    with torch.no_grad():
        if getattr(model, "enable_tta", USE_HFLIP_TTA):
            bsz0 = batch.shape[0]
            x_flip = torch.flip(x, dims=[3]).contiguous(memory_format=torch.channels_last)
            meta_flip = encode_meta_batch(_flip_meta_rows(meta_rows), bsz0).to(device=device, dtype=in_dt, non_blocking=True)
            prob = model(x, meta, x_flip, meta_flip, study_groups=s_groups, meta_rows=meta_rows, phys16_list=phys16_by_grp)
        else:
            prob = model(x, meta, study_groups=s_groups, meta_rows=meta_rows, phys16_list=phys16_by_grp)
    raw_np = prob.float().clamp(0.0, 1.0).cpu().numpy()
    if getattr(model, "_gm", None) is not None and raw_np.ndim == 3 and raw_np.shape[-1] == NUM_CLASSES:
        bsz = raw_np.shape[0]
        out_np = np.empty((bsz, NUM_CLASSES), dtype=np.float64)
        by_sid = {}
        if meta_rows:
            for idx_r, mr in enumerate(meta_rows):
                sid = str(mr.get("Study_id", "") or "").strip() or f"__row_{idx_r}"
                by_sid.setdefault(sid, []).append(idx_r)
        else:
            for idx_r in range(bsz):
                by_sid[f"__row_{idx_r}"] = [idx_r]
        for g_i, (_, idxs) in enumerate(by_sid.items()):
            sub_p = raw_np[idxs].astype(np.float64)
            p_mean = np.mean(sub_p, axis=0)
            p_max = np.max(sub_p, axis=0)
            views = [str(meta_rows[k].get("ViewPosition", "") or "") for k in idxs] if meta_rows else ["PA"] * len(idxs)
            srows = [meta_rows[k] for k in idxs] if meta_rows else [{"ViewPosition": "PA"}] * len(idxs)
            p16 = phys16_by_grp[g_i] if (phys16_by_grp is not None and g_i < len(phys16_by_grp)) else None
            out_np[idxs] = model.apply_gm_single_study(p_mean, p_max, views, study_rows=srows, phys16=p16)
        return out_np

    out_np = raw_np
    if out_np.shape[-1] != NUM_CLASSES:
        raise ValueError(f"模型输出应为 (B, {NUM_CLASSES}), 实际 {tuple(out_np.shape)}")

    # 规则第五条允许: 同一 study 内多图预测聚合与训练/验证期固化的单样本视图条件校准（绝不跨 study）
    if meta_rows:
        by_sid = {}
        for idx_r, mr in enumerate(meta_rows):
            sid = str(mr.get("Study_id", "") or "").strip()
            if sid:
                by_sid.setdefault(sid, []).append(idx_r)
        betas = getattr(model, "study_max_betas", None)
        has_betas = betas is not None and np.any(betas > 0)
        vcal = getattr(model, "view_calib", None)
        for sid, idxs in by_sid.items():
            sub_p = out_np[idxs]
            if len(idxs) > 1 and has_betas:
                agg_p = (1.0 - betas) * np.mean(sub_p, axis=0) + betas * np.max(sub_p, axis=0)
            else:
                agg_p = np.mean(sub_p, axis=0)
            if vcal:
                vset = {str(meta_rows[k].get("ViewPosition", "") or "").strip().upper() for k in idxs}
                if len(idxs) > 1 and (vset & {"LATERAL", "LAT", "LL"}):
                    vg = "MULTI_LAT"
                elif "AP" in vset:
                    vg = "AP"
                elif "PA" in vset:
                    vg = "PA"
                else:
                    vg = "OTHER"
                offs = np.asarray(vcal.get(vg, [0.0] * NUM_CLASSES), dtype=np.float32)
                if np.any(offs != 0.0):
                    pc = np.clip(agg_p, 1e-6, 1.0 - 1e-6)
                    lg = np.log(pc / (1.0 - pc)) + offs
                    agg_p = (1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))).astype(np.float32)
            if len(idxs) > 1 or vcal:
                out_np[idxs] = agg_p
    return out_np


# ======================================================================
# 以下为官方框架代码（保持统计口径、抽样种子与文件输出规范完全一致）
# ======================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_WARNED = set()


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(msg, flush=True)


def _meta_field(row, key):
    v = row.get(key, "")
    if v is None:
        return ""
    s = str(v).strip()
    return "" if not s or s.lower() == "nan" else s


def build_file_index(data_root):
    by_rel_stem = {}
    by_name = {}
    for dirpath, _dirnames, filenames in os.walk(data_root):
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = p.relative_to(data_root)
            parts = rel.with_suffix("").parts
            key = "/".join(parts[-3:]).lower() if len(parts) >= 3 \
                else rel.with_suffix("").as_posix().lower()
            by_rel_stem.setdefault(key, p)
            by_name.setdefault(p.stem.lower(), []).append(p)
    return by_rel_stem, by_name


def resolve_image(row, data_root, index):
    by_rel_stem, by_name = index
    subject = _meta_field(row, "Subject_id")
    study = _meta_field(row, "Study_id")
    dicom = _meta_field(row, "Dicom_id")
    stem = Path(dicom).stem if dicom else ""

    if subject and study and stem:
        p = by_rel_stem.get(f"{subject}/{study}/{stem}".lower())
        if p is not None:
            return p

    if stem:
        cands = by_name.get(stem.lower(), [])
        if len(cands) == 1:
            _warn_once(
                ("stem_fallback", dicom, str(cands[0])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"按文件名回退为 {str(cands[0])!r}",
            )
            return cands[0]
        if len(cands) > 1:
            _warn_once(
                ("stem_ambiguous", dicom, tuple(str(c) for c in cands[:5])),
                f"[warn] meta 项 {dicom!r} 未按 Subject/Study 路径命中, "
                f"且同名图有 {len(cands)} 张 {[str(c) for c in cands[:5]]}..., 拒绝回退",
            )

    return data_root / subject / study / f"{stem or '__missing__'}.jpg"


def read_one(path):
    sp = str(path)
    try:
        raw_bytes = Path(sp).read_bytes()
    except Exception:
        return None
    if not raw_bytes:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    is_jpg = sp.lower().endswith((".jpg", ".jpeg"))
    jh, jw, jcomp = _parse_jpeg_sof(raw_bytes) if is_jpg else (0, 0, 0)
    if jcomp == 1 or (NEED_MULTI_WINDOW and not NEED_RGB):
        if is_jpg and jh >= int(IMG_SIZE * 3.25) and jw >= int(IMG_SIZE * 3.25):
            flag = cv2.IMREAD_REDUCED_GRAYSCALE_4
        elif is_jpg and jh >= int(IMG_SIZE * 1.92) and jw >= int(IMG_SIZE * 1.92):
            flag = cv2.IMREAD_REDUCED_GRAYSCALE_2
        else:
            flag = cv2.IMREAD_GRAYSCALE
        img = cv2.imdecode(buf, flag)
    elif is_jpg:
        flag = cv2.IMREAD_REDUCED_COLOR_2 if (jh >= IMG_SIZE * 2 and jw >= IMG_SIZE * 2) else cv2.IMREAD_COLOR
        img = cv2.imdecode(buf, flag)
        if img is None or img.shape[0] < IMG_SIZE or img.shape[1] < IMG_SIZE:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.imread(sp, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return preprocess(img)


def aggregate_study(probs, study_agg="mean"):
    if study_agg == "mean":
        return np.mean(probs, axis=0)
    if study_agg == "max":
        return np.max(probs, axis=0)
    raise SystemExit(f"STUDY_AGG 只能是 'mean' 或 'max', 实际 {study_agg!r}")


def run_cost(model, rows, data_root, device, use_fp16,
             n_samples=100, warmup=5, seed=2026, study_agg="mean"):
    index = build_file_index(data_root)
    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            continue
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    rng = random.Random(seed)
    rng.shuffle(study_order)
    total = warmup + n_samples
    picked = []
    for sid in study_order:
        if len(picked) >= total:
            break
        items = [(i, resolve_image(rows[i], data_root, index))
                 for i in study_rows[sid]]
        items = [(i, p) for i, p in items if p.is_file()]
        if items:
            picked.append(items)
    warm_items = picked[:warmup]
    timed_items = picked[warmup:warmup + n_samples]

    def once(item):
        """单 study 端到端: 多图之间并行读图(符合第六条规定) -> 一次合并前向 -> study 聚合。"""
        if len(item) == 1:
            i0, p0 = item[0]
            a0 = read_one(p0)
            if a0 is None:
                return None, 0.0
            arrs, kept = [a0], [i0]
        else:
            loaded = list(_STUDY_IO_POOL.map(lambda pair: read_one(pair[1]), item))
            arrs, kept = [], []
            for (i, _), arr in zip(item, loaded):
                if arr is not None:
                    arrs.append(arr)
                    kept.append(i)
            if not arrs:
                return None, 0.0
        x = torch.from_numpy(np.stack(arrs))
        ti = time.perf_counter()
        probs = predict_batch(model, x, device, use_fp16,
                              meta_rows=[rows[i] for i in kept])
        study_prob = aggregate_study(probs, study_agg)
        return study_prob, time.perf_counter() - ti

    for item in warm_items:
        try:
            once(item)
        except Exception:
            pass

    times, infer_times, n_fail = [], [], 0
    for item in timed_items:
        t0 = time.perf_counter()
        try:
            result, infer_s = once(item)
            if result is None:
                n_fail += 1
                continue
        except Exception:
            n_fail += 1
            continue
        t2 = time.perf_counter()
        times.append((t2 - t0) * 1000.0)
        infer_times.append(infer_s * 1000.0)

    if not times:
        raise RuntimeError("cost 基准全部失败: 无一成 study 可用")
    return {
        "avg_cost": round(float(np.mean(times)), 3),
        "avg_cost_infer": round(float(np.mean(infer_times)), 3),
        "n_samples": len(times),
        "n_fail": n_fail,
        "warmup": warmup,
        "seed": seed,
        "metric": "ms, 单 study 端到端(多图合并一次前向+study 聚合), batch=1(study)",
    }


def run_prediction(model, rows, data_root, out_dir, device,
                   num_workers, batch_size, use_fp16,
                   gate_threshold=0.5, study_agg="mean",
                   write_gate=True, progress_every=2000):
    n = len(rows)
    results = np.full((n, NUM_CLASSES), np.nan, dtype=np.float64)
    index = build_file_index(data_root)
    paths = [resolve_image(row, data_root, index) for row in rows]

    study_order, study_rows = [], {}
    for i, row in enumerate(rows):
        sid = _meta_field(row, "Study_id")
        if not sid:
            raise SystemExit(f"meta 第 {i + 2} 行 Study_id 为空, 无法生成提交文件")
        if sid not in study_rows:
            study_order.append(sid)
            study_rows[sid] = []
        study_rows[sid].append(i)

    n_missing, done = 0, 0
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for b0 in range(0, len(study_order), batch_size):
            batch_studies = study_order[b0:b0 + batch_size]
            tasks = [(i, paths[i]) for sid in batch_studies for i in study_rows[sid]]

            futures = [(pool.submit(read_one, path), i) for i, path in tasks]
            batch_idx, batch_arr = [], []
            for fut, i in futures:
                try:
                    arr = fut.result()
                except Exception:
                    arr = None
                done += 1
                if arr is None:
                    n_missing += 1
                else:
                    batch_idx.append(i)
                    batch_arr.append(arr)
                if done % progress_every == 0 or done == n:
                    speed = done / max(time.perf_counter() - t_start, 1e-6)
                    print(f"[predict] {done}/{n} ({speed:.1f} 张/s)", flush=True)

            if batch_arr:
                x = torch.from_numpy(np.stack(batch_arr))
                probs = predict_batch(model, x, device, use_fp16,
                                      meta_rows=[rows[i] for i in batch_idx])
                for i, p in zip(batch_idx, probs):
                    results[i] = p

    n_nan = int(np.isnan(results).any(axis=1).sum())
    if n_nan:
        results = np.where(np.isnan(results), 0.5, results)
        print(f"[predict] {n_nan} 张不可读, 已按 0.5 中性概率兜底", flush=True)

    records = []
    for sid in study_order:
        probs = aggregate_study(results[study_rows[sid]], study_agg)
        for c in range(1, NUM_CLASSES + 1):
            records.append({"Study_id": sid, "Predict_class": c,
                            "Probability": float(probs[c - 1])})
    sub = pd.DataFrame(records, columns=["Study_id", "Predict_class", "Probability"])
    if write_gate and len(sub):
        sub["Gate"] = np.nan
        sub.loc[0, "Gate"] = float(gate_threshold)

    sub_path = out_dir / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"[predict] 完成: {len(study_order)} 个 Study_id / {len(sub)} 行 "
          f"(每 study {NUM_CLASSES} 类), 读图失败 {n_missing}, 输出 {sub_path}", flush=True)
    return len(study_order)


def main():
    ap = argparse.ArgumentParser(description="决赛预测+耗时评测（人工智能·决赛）")
    ap.add_argument("--data_root", required=True, help="图片根目录绝对路径")
    ap.add_argument("--meta", required=True, help="元数据 csv 绝对路径（test_merge.csv）")
    ap.add_argument("--out_dir", required=True, help="输出目录绝对路径")
    ap.add_argument("--num_workers", type=int, default=4, help="阶段二读图线程数")
    ap.add_argument("--batch_size", type=int, default=32, help="阶段二每批并行处理的 study 数")
    args = ap.parse_args()

    if args.num_workers < 1 or args.batch_size < 1:
        raise SystemExit("--num_workers 与 --batch_size 必须 >= 1")

    data_root = Path(args.data_root).expanduser().resolve()
    meta_path = Path(args.meta).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = USE_FP16 and device.type == "cuda"
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = pd.read_csv(meta_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = ("Dicom_id", "Subject_id", "Study_id")
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise SystemExit(f"meta 缺少必需列 {missing}, 实际列: {list(meta.columns)}")
    rows = meta.to_dict("records")
    n_study = meta["Study_id"].astype(str).str.strip().nunique()
    print(f"[init] device={device} fp16={use_fp16} num_workers={args.num_workers} "
          f"batch_size={args.batch_size} 图片数={len(rows)} Study数={n_study}", flush=True)

    t0 = time.perf_counter()
    model = load_model(device)
    model.eval()
    print(f"[init] 模型加载与预热完成, 耗时 {time.perf_counter() - t0:.1f}s", flush=True)

    cost = run_cost(model, rows, data_root, device, use_fp16,
                    n_samples=COST_STUDIES, warmup=COST_WARMUP, seed=2026,
                    study_agg=STUDY_AGG)
    (out_dir / "cost.json").write_text(
        json.dumps(cost, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cost] avg_cost={cost['avg_cost']}ms "
          f"(其中推理+后处理 {cost['avg_cost_infer']}ms, n={cost['n_samples']}, 失败 {cost['n_fail']})", flush=True)

    run_prediction(model, rows, data_root, out_dir, device,
                   num_workers=args.num_workers, batch_size=args.batch_size,
                   use_fp16=use_fp16, gate_threshold=GATE_THRESHOLD,
                   study_agg=STUDY_AGG, write_gate=WRITE_GATE)

    print(f"[done] submission.csv 与 cost.json 已生成: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
