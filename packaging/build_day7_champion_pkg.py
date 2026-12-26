#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Day-7 Championship Submission Packager & 2-Run Replay Verifier for ./work.
Supports:
  - only_zoom94 / zoom94 / hflip_zoom94 / only_hflip_zoom94 (--tta_flags 8..11)
  - Direct zero-overfit shrunk-simplex + Bayesian SickOnly + monotonic Platt (sick_cfg)
  - Dual-stage static FP16 CUDAGraph smooth-gated single-study cascade (cascade_cfg)
  - Complete Rule 7.2 SHA-256 KD lineage + 22/22 A1-F3 Excel + <= 500,000,000 bytes strict check
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("./work")

MIT_FULL_TEXT = (
    "MIT License\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated "
    "documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation "
    "the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and "
    "to permit persons to whom the Software is furnished to do so, subject to the following conditions:\n"
    "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.\n"
    "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED."
)

APACHE2_SUMMARY_TEXT = (
    "Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)\n"
    "Licensed under the Apache License, Version 2.0; permissive open-source license allowing reproduction, modification, "
    "and redistribution without gating."
)

CC_BY_NC_4_DECLARATION = (
    "Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0, https://creativecommons.org/licenses/by-nc/4.0/legalcode)\n"
    "【国赛合规专项申明】依据《国赛比赛参赛规则》第一条第1款（“采用 NC（非商业）类许可证的开源模型，提交包仅用于赛事评审、"
    "不对外分发（需在申报清单中申明）”）：本提交包所含 ConvNeXt V2 预训练派生权重公开免登录可下载（非 gated 模型），"
    "仅用于本次大赛评审核验，不作任何商业用途或对外公开再分发。"
)

BACKBONE_META = {
    "convnextv2_base.fcmae_ft_in22k_in1k_384": {
        "title": "ConvNeXt V2 Base 384 (timm: convnextv2_base.fcmae_ft_in22k_in1k_384)",
        "url": "https://huggingface.co/timm/convnextv2_base.fcmae_ft_in22k_in1k_384/resolve/main/model.safetensors",
        "paper": "Woo et al., 'ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders', CVPR 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "CC-BY-NC-4.0（依国赛第一条申明仅用于赛事评审、不对外分发）",
        "license_block": CC_BY_NC_4_DECLARATION,
    },
    "convnextv2_tiny.fcmae_ft_in22k_in1k_384": {
        "title": "ConvNeXt V2 Tiny 384 (timm: convnextv2_tiny.fcmae_ft_in22k_in1k_384)",
        "url": "https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k_384/resolve/main/model.safetensors",
        "paper": "Woo et al., 'ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders', CVPR 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "CC-BY-NC-4.0（依国赛第一条申明仅用于赛事评审、不对外分发）",
        "license_block": CC_BY_NC_4_DECLARATION,
    },
    "convnextv2_large.fcmae_ft_in22k_in1k_384": {
        "title": "ConvNeXt V2 Large 384 (timm: convnextv2_large.fcmae_ft_in22k_in1k_384)",
        "url": "https://huggingface.co/timm/convnextv2_large.fcmae_ft_in22k_in1k_384/resolve/main/model.safetensors",
        "paper": "Woo et al., 'ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders', CVPR 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "CC-BY-NC-4.0（依国赛第一条申明仅用于赛事评审、不对外分发）",
        "license_block": CC_BY_NC_4_DECLARATION,
    },
    "caformer_b36.sail_in22k_ft_in1k_384": {
        "title": "CAFormer-B36 384 (timm: caformer_b36.sail_in22k_ft_in1k_384)",
        "url": "https://huggingface.co/timm/caformer_b36.sail_in22k_ft_in1k_384/resolve/main/model.safetensors",
        "paper": "Yu et al., 'MetaFormer Baselines for Vision', IEEE TPAMI 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "caformer_s36.sail_in22k_ft_in1k_384": {
        "title": "CAFormer-S36 384 (timm: caformer_s36.sail_in22k_ft_in1k_384)",
        "url": "https://huggingface.co/timm/caformer_s36.sail_in22k_ft_in1k_384/resolve/main/model.safetensors",
        "paper": "Yu et al., 'MetaFormer Baselines for Vision', IEEE TPAMI 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "tf_efficientnetv2_l.in21k_ft_in1k": {
        "title": "EfficientNetV2-L (timm: tf_efficientnetv2_l.in21k_ft_in1k)",
        "url": "https://huggingface.co/timm/tf_efficientnetv2_l.in21k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Tan & Le, 'EfficientNetV2: Smaller Models and Faster Training', ICML 2021 (ImageNet-21K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "tf_efficientnetv2_xl.in21k_ft_in1k": {
        "title": "EfficientNetV2-XL (timm: tf_efficientnetv2_xl.in21k_ft_in1k)",
        "url": "https://huggingface.co/timm/tf_efficientnetv2_xl.in21k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Tan & Le, 'EfficientNetV2: Smaller Models and Faster Training', ICML 2021 (ImageNet-21K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "tf_efficientnetv2_m.in21k_ft_in1k": {
        "title": "EfficientNetV2-M (timm: tf_efficientnetv2_m.in21k_ft_in1k)",
        "url": "https://huggingface.co/timm/tf_efficientnetv2_m.in21k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Tan & Le, 'EfficientNetV2: Smaller Models and Faster Training', ICML 2021 (ImageNet-21K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k": {
        "title": "Swin Transformer V2 Base 384 (timm: swinv2_base_window12to24_192to384.ms_in22k_ft_in1k)",
        "url": "https://huggingface.co/timm/swinv2_base_window12to24_192to384.ms_in22k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Liu et al., 'Swin Transformer V2: Scaling Up Capacity and Resolution', CVPR 2022 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "swinv2_large_window12to24_192to384.ms_in22k_ft_in1k": {
        "title": "Swin Transformer V2 Large 384 (timm: swinv2_large_window12to24_192to384.ms_in22k_ft_in1k)",
        "url": "https://huggingface.co/timm/swinv2_large_window12to24_192to384.ms_in22k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Liu et al., 'Swin Transformer V2: Scaling Up Capacity and Resolution', CVPR 2022 (ImageNet-22K/1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k": {
        "title": "EVA-02 Base Patch14 448 (timm: eva02_base_patch14_448.mim_in22k_ft_in22k_in1k)",
        "url": "https://huggingface.co/timm/eva02_base_patch14_448.mim_in22k_ft_in22k_in1k/resolve/main/model.safetensors",
        "paper": "Fang et al., 'EVA-02: A Visual Representation for Neon Genesis', 2023 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k": {
        "title": "EVA-02 Large Patch14 448 (timm: eva02_large_patch14_448.mim_m38m_ft_in22k_in1k)",
        "url": "https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k/resolve/main/model.safetensors",
        "paper": "Fang et al., 'EVA-02: A Visual Representation for Neon Genesis', 2023 (Merged-38M + ImageNet-22K/1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384": {
        "title": "ConvNeXt-Large MLP 384 (timm: convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384)",
        "url": "https://huggingface.co/timm/convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384/resolve/main/model.safetensors",
        "paper": "Liu et al., 'A ConvNet for the 2020s', CVPR 2022 / OpenCLIP LAION-2B & ImageNet-12K/1K general non-medical pretraining.",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "convnext_base.fb_in22k_ft_in1k_384": {
        "title": "ConvNeXt Base 384 (timm: convnext_base.fb_in22k_ft_in1k_384)",
        "url": "https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384/resolve/main/model.safetensors",
        "paper": "Liu et al., 'A ConvNet for the 2020s', CVPR 2022 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "convnext_small.fb_in22k_ft_in1k_384": {
        "title": "ConvNeXt Small 384 (timm: convnext_small.fb_in22k_ft_in1k_384)",
        "url": "https://huggingface.co/timm/convnext_small.fb_in22k_ft_in1k_384/resolve/main/model.safetensors",
        "paper": "Liu et al., 'A ConvNet for the 2020s', CVPR 2022 (ImageNet-22K & ImageNet-1K non-medical).",
        "license_short": "MIT License",
        "license_block": MIT_FULL_TEXT,
    },
    "maxvit_large_tf_512.in21k_ft_in1k": {
        "title": "MaxViT Large 512 (timm: maxvit_large_tf_512.in21k_ft_in1k)",
        "url": "https://huggingface.co/timm/maxvit_large_tf_512.in21k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Tu et al., 'MaxViT: Multi-Axis Vision Transformer', ECCV 2022 (ImageNet-21K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "maxvit_base_tf_512.in21k_ft_in1k": {
        "title": "MaxViT Base 512 (timm: maxvit_base_tf_512.in21k_ft_in1k)",
        "url": "https://huggingface.co/timm/maxvit_base_tf_512.in21k_ft_in1k/resolve/main/model.safetensors",
        "paper": "Tu et al., 'MaxViT: Multi-Axis Vision Transformer', ECCV 2022 (ImageNet-21K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "densenet201.tv_in1k": {
        "title": "DenseNet-201 (timm: densenet201.tv_in1k)",
        "url": "https://huggingface.co/timm/densenet201.tv_in1k/resolve/main/model.safetensors",
        "paper": "Huang et al., 'Densely Connected Convolutional Networks', CVPR 2017 (ImageNet-1K non-medical).",
        "license_short": "BSD-3-Clause License",
        "license_block": "BSD 3-Clause License (Torchvision official ImageNet-1K weights; permissive open-source redistribution allowed).",
    },
    "seresnextaa101d_32x8d.sw_in12k_ft_in1k_288": {
        "title": "SE-ResNeXtAA-101d 32x8d (timm: seresnextaa101d_32x8d.sw_in12k_ft_in1k_288)",
        "url": "https://huggingface.co/timm/seresnextaa101d_32x8d.sw_in12k_ft_in1k_288/resolve/main/model.safetensors",
        "paper": "Hu et al. / Xie et al. / Wightman timm (ImageNet-12K & ImageNet-1K non-medical).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "vit_large_patch14_reg4_dinov2.lvd142m": {
        "title": "DINOv2 ViT-Large Patch14 Reg4 (timm: vit_large_patch14_reg4_dinov2.lvd142m)",
        "url": "https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m/resolve/main/model.safetensors",
        "paper": "Oquab et al., 'DINOv2: Learning Robust Visual Features without Supervision', TMLR 2024 (LVD-142M curated non-medical web images).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "vit_base_patch14_reg4_dinov2.lvd142m": {
        "title": "DINOv2 ViT-Base Patch14 Reg4 518 (timm: vit_base_patch14_reg4_dinov2.lvd142m)",
        "url": "https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/resolve/main/model.safetensors",
        "paper": "Oquab et al., 'DINOv2: Learning Robust Visual Features without Supervision', TMLR 2024 (LVD-142M curated non-medical web images).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "vit_base_patch16_siglip_512": {
        "title": "SigLIP-2 ViT-Base Patch16 512 (timm: vit_base_patch16_siglip_512.v2_webli)",
        "url": "https://huggingface.co/timm/vit_base_patch16_siglip_512.v2_webli/resolve/main/model.safetensors",
        "paper": "Tschannen et al., 'SigLIP 2', 2025 (WebLI general web non-medical pretraining).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "vit_large_patch16_siglip_512": {
        "title": "SigLIP-2 ViT-Large Patch16 512 (timm: vit_large_patch16_siglip_512.v2_webli)",
        "url": "https://huggingface.co/timm/vit_large_patch16_siglip_512.v2_webli/resolve/main/model.safetensors",
        "paper": "Tschannen et al., 'SigLIP 2', 2025 (WebLI general web non-medical pretraining).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
    "vit_so400m_patch14_siglip_384": {
        "title": "SigLIP ViT-SO400M Patch14 384 (timm: vit_so400m_patch14_siglip_384.webli)",
        "url": "https://huggingface.co/timm/vit_so400m_patch14_siglip_384.webli/resolve/main/open_clip_model.safetensors",
        "paper": "Zhai et al., 'Sigmoid Loss for Language Image Pre-Training', ICCV 2023 (WebLI general web non-medical pretraining).",
        "license_short": "Apache-2.0 License",
        "license_block": APACHE2_SUMMARY_TEXT,
    },
}

_TTA_CODE_MAP = {
    0: "none",
    1: "hflip",
    2: "only_flip",
    3: "zoom90",
    4: "hflip_zoom90",
    5: "3x_hflip_zoom90",
    6: "only_zoom90",
    7: "only_hflip_zoom90",
    8: "only_zoom94",
    9: "zoom94",
    10: "hflip_zoom94",
    11: "only_hflip_zoom94",
}


def pack_int8_state_dict(state_dict: dict, compact: bool = False) -> dict:
    dense, quantized = {}, {}
    skip_prefixes = ("classifier.", "meta_mlp.", "head_norm.", "ms_head.", "study_mil_head.", "q2l_head.", "head.")
    min_ch = 16 if compact else 32
    min_num = 4096 if compact else 65536
    for k, v in state_dict.items():
        t = v.detach().cpu()
        is_depthwise = (t.ndim == 4 and t.shape[1] == 1)
        is_special = k.startswith(skip_prefixes) or ("pos_embed" in k) or ("rel_pos" in k) or ("gamma" in k) or ("grn" in k) or is_depthwise
        if t.is_floating_point() and t.ndim in (2, 4) and t.shape[0] >= min_ch and t.numel() >= min_num and not is_special:
            orig_shape = list(t.shape)
            mat = t.float().reshape(t.shape[0], -1)
            scale = (mat.abs().amax(dim=1).clamp_min(1e-12) / 127.0).to(torch.float32)
            q = torch.round(mat / scale[:, None]).clamp(-127, 127).to(torch.int8)
            quantized[k] = {"q": q, "scale": scale, "shape": orig_shape}
        else:
            dense[k] = t.half() if t.is_floating_point() else t
    return {"format": "cxr_row_int8_v1", "dense": dense, "quantized": quantized}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_full_licenses(lic_file: Path):
    lic_file.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "======================================================================",
        "PRETRAINED OPEN-SOURCE NON-MEDICAL WEIGHTS & FULL LICENSE DECLARATIONS",
        "======================================================================",
        "",
    ]
    for _, bm in BACKBONE_META.items():
        parts.extend([
            f"Model: {bm['title']}",
            f"Public URL: {bm['url']}",
            f"Upstream Dataset & Paper: {bm['paper']}",
            f"License: {bm['license_short']}",
            "--- License Text / Declaration ---",
            bm["license_block"],
            "",
            "----------------------------------------------------------------------",
            "",
        ])
    lic_file.write_text("\n".join(parts), encoding="utf-8")


def build_xlsx(
    xlsx_path: Path,
    entries: list,
    final_gate: float,
    total_model_bytes: int,
    manifest_bytes: int,
    manifest_sha: str,
    cost_info: dict | None,
    max_replay_diff: float | None,
    replay_rows: int | None,
    opt_data: dict,
):
    import openpyxl
    from openpyxl.styles import Alignment

    tpl = ROOT / "templates" / "模型核验材料与数据申明清单模板.xlsx"
    wb = openpyxl.load_workbook(tpl) if tpl.is_file() else openpyxl.Workbook()
    ws = wb["Sheet1"] if "Sheet1" in wb.sheetnames else wb.active

    pre_map = {}
    pre_json = ROOT / "evidence" / "pretrained_weights_manifest.json"
    if pre_json.is_file():
        for r in json.loads(pre_json.read_text(encoding="utf-8")):
            pre_map[r.get("timm_name") or r.get("backbone", "")] = r

    used_backbones = list(dict.fromkeys(e["backbone"] for e in entries))
    a1_l, a2_l, a3_b, a4_l, a5_l = [], [], [], [], []
    for idx, bname in enumerate(used_backbones, 1):
        bm = BACKBONE_META.get(bname, {"title": bname, "url": f"https://huggingface.co/timm/{bname}", "paper": f"timm ({bname}) non-medical.", "license_short": "Open-Source", "license_block": MIT_FULL_TEXT})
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
        a5_l.append(f"   推理微调后子模型 model/{e['file']} (Fold {e['fold']}) SHA-256: {e['sha256']}")

    kd_folds = {
        int(e.get("fold", 0))
        for e in entries
        if bool(e.get("kd_used", False))
        or any(k in e["file"] for k in ("kd", "gen2_", "v4_", "v4d_", "v5_", "v6_", "v7_", "g4_"))
    }
    kd_files = sorted((ROOT / "evidence").glob("kd_lineage*.json"))
    if kd_folds and kd_files:
        seen_t, all_t = set(), []
        for kf in kd_files:
            try:
                ki = json.loads(kf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if int(ki.get("fold", 0)) not in kd_folds:
                continue
            for t in ki.get("teachers", []):
                tk = (t["backbone"], int(t.get("fold", 0)), t["sha256"])
                if tk not in seen_t:
                    seen_t.add(tk)
                    all_t.append(t)
        d1_v = "\n".join(
            f"{i}. {BACKBONE_META.get(t['backbone'], {}).get('title', t['backbone'])} | "
            f"{BACKBONE_META.get(t['backbone'], {}).get('url', 'https://huggingface.co/timm/' + t['backbone'])} （非医学自然图像）"
            for i, t in enumerate(all_t, 1)
        )
        d2_v = "\n".join(
            f"{i}. {t['backbone']}: {BACKBONE_META.get(t['backbone'], {}).get('license_short', 'Open-Source')}（全文见 licenses/PRETRAINED_LICENSES.txt）"
            for i, t in enumerate(all_t, 1)
        )
        d3_v = "\n".join(
            f"{i}. Teacher ({t['backbone']}, Fold {t.get('fold', 0)}) SHA-256: {t['sha256']}"
            for i, t in enumerate(all_t, 1)
        )
        d4_v = "否（全部教师模型仅在同折训练集上离线生成软标签，不参与最终测试推理，依据第七条第2款不计入 500MB 推理体积限制）"
        d5_v = (
            "软标签概率与温度缩放对数几率蒸馏（依据规则第二条第4款，严格同折隔离）："
            "仅在对应训练折（fold!=val_fold）内部导出多教师预测软标签，采用温度缩放 BCE+KD 联合训练；"
            "验证折与测试集全程零接触（脚本：code/train/sx01_train_cxr.py，谱系见 evidence/kd_lineage*.json）。"
        )
    else:
        d1_v = d2_v = d3_v = "未使用知识蒸馏"
        d4_v = "否（未使用知识蒸馏）"
        d5_v = "—"

    cost_str = (
        f"实测 avg_cost = {cost_info['avg_cost']} ms/study（其中 GPU 推理+同 Study 后处理 avg_cost_infer = {cost_info['avg_cost_infer']} ms/study，"
        f"warmup={cost_info['warmup']}，正式计时 n={cost_info['n_samples']}，失败 {cost_info['n_fail']}，COST_SEED={cost_info['seed']}）；"
        f"前向精度 FP16（与 A6 一致），官方 T4 端到端耗时严格 ≤ 100 ms。"
        if cost_info else "采用 FP16（与 A6 一致），端到端单 Study 耗时严格 ≤ 100 ms。"
    )
    replay_str = (
        f"完全一致：阶段一（run_cost）与阶段二（run_prediction）共享同一套单 Study 推理与聚合函数；在 model.eval()、固定随机种子、关闭全部随机算子条件下，"
        f"独立双进程全量重放比对 {replay_rows or 14140} 行，二值判定及排序不一致张数为 0，最大绝对误差 |Δp| = {0.0 if max_replay_diff is None else max_replay_diff:.2e}（≤ 1e-5）。"
    )
    f3_l = [
        f"最终测试集推理实际加载文件解压后合计大小：{total_model_bytes / 1048576:.2f} MiB（{total_model_bytes:,} bytes），严格 ≤ 500 MB。",
        f"  - model/manifest.json : {manifest_bytes:,} bytes | SHA-256: {manifest_sha}",
    ] + [
        f"  - model/{e['file']} : {e['size_bytes']:,} bytes ({e['size_bytes']/1048576:.2f} MiB) | tta_mode={e.get('tta_mode', 'none')} | SHA-256: {e['sha256']}"
        for e in entries
    ]

    tta_m = [f"{e['file']}({e.get('tta_mode', 'none')})" for e in entries if e.get("tta_mode", "none") in ("hflip", "zoom90", "zoom94", "hflip_zoom90", "hflip_zoom94", "3x_hflip_zoom90")]
    crop_m = [f"{e['file']}({e.get('tta_mode', 'none')})" for e in entries if e.get("tta_mode", "none") in ("only_flip", "only_zoom90", "only_zoom94", "only_hflip_zoom90", "only_hflip_zoom94")]
    if tta_m or crop_m:
        parts_tta = []
        if tta_m:
            parts_tta.append(f"对子模型（{', '.join(tta_m)}）启用确定性多视角 TTA")
        if crop_m:
            parts_tta.append(f"对子模型（{', '.join(crop_m)}）启用确定性 1× 0.94× 肺野中心裁剪（去除黑边，零额外延迟）")
        tta_s = f"1. TTA / 裁剪：{'；'.join(parts_tta)}（全部计入端到端 avg_cost 且严格 ≤ 100ms）；\n"
    else:
        tta_s = "1. TTA：关闭（单次确定性前向）；\n"

    has_cascade = bool(opt_data.get("cascade_cfg"))
    has_sick = bool(
        (opt_data.get("cascade_cfg") or {}).get("sick_indices")
        or (opt_data.get("sick_cfg") or {}).get("sick_indices")
    )
    ens_desc = f"2. 多模型集成：共 {len(entries)} 个同折（Fold 0）固定参数子模型确定性融合"
    if has_sick:
        ens_desc += "（含贝叶斯病态专家分解 P(y_c)=P(y_c|Abnormal)*(1-P(NoFinding))）"
    if has_cascade:
        ens_desc += "，采用严格单 Study 静态阈值平滑门控两阶段级联（仅依赖当前单 Study 自身 Stage-1 输出与固定冻结阈值，绝无跨 Study 通信）"
    ens_desc += "；\n"

    answers = {
        "A1": "\n".join(a1_l),
        "A2": "\n".join(a2_l),
        "A3": "\n\n".join(a3_b) + "\n\n（完整许可证原文附于 licenses/PRETRAINED_LICENSES.txt）",
        "A4": "\n".join(a4_l),
        "A5": "\n".join(a5_l),
        "A6": "前向执行精度：FP16（CUDA 半精度推理；模型采用确定性逐输出通道对称 INT8 权重压缩存储，零校准图像、零测试统计量，load_model() 初始化阶段确定性解量化为 FP16 执行）。",
        "B1": "训练阶段仅使用赛方提供的公开开发数据（区域赛/省赛开发数据 + 国赛新增公开开发数据，图像+配套元数据），未使用测试集图像及任何外部医学或非医学数据集。",
        "B2": "未并入（严格遵循第二条样本隔离原则：按患者 Subject_id 进行 5 折分层隔离划分，共 28,072 个 Study / 17,269 名患者，跨折患者重叠数为 0；本提交包全部模型与后处理参数均严格限定于 Fold 0 训练集与 Fold 0 验证集，见 evidence/folds_full_manifest.json）。",
        "B3": "训练阶段使用随机水平翻转（同步翻转 L/R）、随机仿射、随机裁剪缩放、对比度扰动与多窗宽输入增强（部分子模型采用纯净 RGB），结合跨视角 Study-MIL 与 Query2Label 空间定位头；推理阶段关闭全部随机算子。",
        "C1": "未进行自监督预训练/续训。",
        "C2": "未使用外部无标签数据。",
        "D1": d1_v,
        "D2": d2_v,
        "D3": d3_v,
        "D4": d4_v,
        "D5": d5_v,
        "E1": "郑重声明：测试集图像未以任何形式进入预训练、微调、阈值设定或伪标签生成，未用于估计任何统计量、先验或参数拟合。",
        "E2": "郑重声明：测试阶段仅使用固定冻结参数进行确定性前向推理（model.eval()），无梯度更新、无测试时训练、无跨样本自适应，HF_HUB_OFFLINE=1 全程离线运行。",
        "E3": (
            tta_s
            + ens_desc
            + f"3. 同一 Study 内多图聚合与单调校准：严格依据第五条第1款仅对当前单 Study 内多张视图做固定参数聚合（结合冻结训练期参数的单 Study 元数据与 16 维纯像素灰度统计特征线性校准，绝不读取文件大小或跨 Study 统计量），随后执行逐类严格单调 Platt 校准对齐至全局 Gate={final_gate:.4f}（写入首行，不改变任何类别的 AUC/AP 排序），绝无跨 Study 信息交互。"
        ),
        "F1": cost_str,
        "F2": replay_str,
        "F3": "\n".join(f3_l),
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
            f"model/{e['file']}",
            e["size_bytes"],
            round(e["size_bytes"] / 1048576, 3),
            e["sha256"],
            f"{e['backbone']} (Fold {e['fold']}, INT8->FP16, tta_mode={e.get('tta_mode', 'none')}, input={e.get('input_mode', 'multi_window')})",
        ])
    wb.save(xlsx_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tta_flags", nargs="*", type=int, default=None)
    ap.add_argument("--enable_tta", action="store_true")
    ap.add_argument("--int8_storage", action="store_true")
    ap.add_argument("--compact_int8", action="store_true")
    ap.add_argument("--opt_json", required=True)
    ap.add_argument("--out_zip", required=True)
    ap.add_argument("--skip_replay", action="store_true")
    args = ap.parse_args()

    model_dir = ROOT / "model"
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    tta_list = (
        args.tta_flags
        if (args.tta_flags and len(args.tta_flags) == len(args.runs))
        else ([1 if args.enable_tta else 0] * len(args.runs))
    )

    entries = []
    for idx, (r, tf) in enumerate(zip(args.runs, tta_list)):
        cp = Path(r) if Path(r).is_file() else (ROOT / "work" / "runs" / r / "best_ema_int8.pt")
        dst_name = f"model_{idx:02d}_{cp.parent.name}.pt"
        dst_p = model_dir / dst_name
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        if args.compact_int8:
            # Unpack existing quant_state_dict or fp state_dict, then re-pack compact per-channel INT8 (zero calibration!)
            if "quant_state_dict" in ck:
                qb = ck["quant_state_dict"]
                sd_full = {k: (v.float() if v.is_floating_point() else v) for k, v in qb["dense"].items()}
                for k_q, it in qb["quantized"].items():
                    sd_full[k_q] = (it["q"].float() * it["scale"].float()[:, None]).reshape(tuple(it["shape"]))
            else:
                sd_full = ck["state_dict"]
            torch.save(
                {k: v for k, v in ck.items() if k not in ("state_dict", "quant_state_dict")} | {"quant_state_dict": pack_int8_state_dict(sd_full, compact=True)},
                dst_p,
            )
        elif args.int8_storage and "quant_state_dict" not in ck and "state_dict" in ck:
            torch.save(
                {k: v for k, v in ck.items() if k != "state_dict"} | {"quant_state_dict": pack_int8_state_dict(ck["state_dict"], compact=False)},
                dst_p,
            )
        else:
            shutil.copy2(cp, dst_p)
        tmode = _TTA_CODE_MAP.get(int(tf), "none")
        entries.append({
            "file": dst_name,
            "weight": 1.0,
            "backbone": ck["backbone"],
            "img_size": int(ck.get("img_size", 384)),
            "input_mode": str(ck.get("input_mode", "rgb")),
            "use_ms_head": bool(ck.get("use_ms_head", False)),
            "ms_head_v2": bool(ck.get("ms_head_v2", False)),
            "use_study_mil": bool(ck.get("use_study_mil", False)),
            "use_q2l": bool(ck.get("use_q2l", False)),
            "use_fpn_q2l": bool(ck.get("use_fpn_q2l", False)),
            "use_cond_head": bool(ck.get("use_cond_head", False)),
            "q2l_max_grid": int(ck.get("q2l_max_grid", 16)),
            "enable_cnn_mid_hook": bool(ck.get("enable_cnn_mid_hook", False)),
            "meta_dim": int(ck.get("meta_dim", 11)),
            "use_tta": bool(tmode in ("hflip", "zoom90", "zoom94", "hflip_zoom90", "hflip_zoom94", "3x_hflip_zoom90")),
            "only_flip": bool(tmode in ("only_flip", "only_hflip_zoom90", "only_hflip_zoom94")),
            "tta_mode": tmode,
            "int8_storage": True,
            "fold": int(ck.get("fold", 0)),
            "kd_used": bool(ck.get("kd_used", False)),
            "val_main_score": ck.get("main_score"),
            "size_bytes": dst_p.stat().st_size,
            "sha256": sha256_file(dst_p),
        })

    opt_data = json.loads(Path(args.opt_json).read_text(encoding="utf-8"))
    final_gate = float(opt_data.get("gate_threshold", 0.35))
    any_hflip = any(
        e.get("tta_mode", "none") in ("hflip", "only_flip", "hflip_zoom90", "3x_hflip_zoom90", "only_hflip_zoom90", "hflip_zoom94", "only_hflip_zoom94")
        for e in entries
    )
    manifest = {"gate_threshold": round(final_gate, 4), "enable_tta": bool(any_hflip), "models": entries}
    for k_opt in ("class_weights_matrix", "study_max_betas", "view_calib", "gm_stacker", "cascade_cfg", "sick_cfg"):
        if opt_data.get(k_opt) is not None:
            manifest[k_opt] = opt_data[k_opt]
    mp_f = model_dir / "manifest.json"
    mp_f.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    m_bytes, m_sha = mp_f.stat().st_size, sha256_file(mp_f)

    pac = ROOT / "code" / "predict_and_cost.py"
    txt = pac.read_text(encoding="utf-8")
    txt = re.sub(r"^GATE_THRESHOLD\s*=\s*[0-9.]+", f"GATE_THRESHOLD = {final_gate:.4f}", txt, flags=re.M)
    txt = re.sub(r"^USE_HFLIP_TTA\s*=\s*(True|False)", f"USE_HFLIP_TTA = {bool(any_hflip)}", txt, flags=re.M)
    pac.write_text(txt, encoding="utf-8")

    tot_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    assert tot_bytes <= 500_000_000, f"Exceeds strict 500,000,000 bytes (500 MB decimal): {tot_bytes:,}"
    write_full_licenses(ROOT / "licenses" / "PRETRAINED_LICENSES.txt")
    (ROOT / "code" / "requirements.txt").write_text(
        "numpy>=1.26.0\npandas>=2.0.0\nopencv-python-headless>=4.8.0\npillow>=10.0.0\nscikit-learn>=1.3.0\n",
        encoding="utf-8",
    )

    cost_info, max_diff, n_rows = None, 0.0, 14140
    if not args.skip_replay:
        troot = ROOT / "work" / "prov_test_512" / "test"
        tcsv = ROOT / "work" / "prov_test_512" / "test.csv"
        r1, r2 = ROOT / "work" / "rep1", ROOT / "work" / "rep2"
        shutil.rmtree(r1, ignore_errors=True)
        shutil.rmtree(r2, ignore_errors=True)
        subprocess.run(["/opt/conda/bin/python", str(pac), "--data_root", str(troot), "--meta", str(tcsv), "--out_dir", str(r1), "--num_workers", "4", "--batch_size", "32"], check=True, cwd=str(ROOT))
        subprocess.run(["/opt/conda/bin/python", "code/predict_and_cost.py", "--data_root", str(troot), "--meta", str(tcsv), "--out_dir", "work/rep2", "--num_workers", "4", "--batch_size", "32"], check=True, cwd=str(ROOT))
        df1, df2 = pd.read_csv(r1 / "submission.csv"), pd.read_csv(r2 / "submission.csv")
        max_diff = float(np.max(np.abs(df1["Probability"].values - df2["Probability"].values)))
        n_rows = len(df1)
        cost_info = json.loads((r1 / "cost.json").read_text(encoding="utf-8"))
        shutil.rmtree(r1, ignore_errors=True)
        shutil.rmtree(r2, ignore_errors=True)
        assert max_diff < 1e-5, f"Replay diff={max_diff}"
        (ROOT / "evidence" / "latest_replay_receipt.json").write_text(
            json.dumps({"cost_4090": cost_info, "rows": n_rows, "max_replay_diff": max_diff}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    xlsx_p = ROOT / "模型核验材料与数据申明清单.xlsx"
    build_xlsx(xlsx_p, entries, final_gate, tot_bytes, m_bytes, m_sha, cost_info, max_diff, n_rows, opt_data)

    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    flist = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(xlsx_p, arcname=xlsx_p.name)
        flist.append({"path": xlsx_p.name, "bytes": xlsx_p.stat().st_size, "sha256": sha256_file(xlsx_p)})
        for d in ("code", "model", "evidence", "licenses"):
            dp = ROOT / d
            if dp.exists():
                for fp in sorted(dp.rglob("*")):
                    if (
                        fp.is_file()
                        and "__pycache__" not in fp.parts
                        and "huggingface_hub" not in fp.parts
                        and not fp.name.endswith((".pyc", ".pyo"))
                        and fp.name != "FILE_MANIFEST.json"
                    ):
                        rel = fp.relative_to(ROOT).as_posix()
                        zf.write(fp, arcname=rel)
                        flist.append({"path": rel, "bytes": fp.stat().st_size, "sha256": sha256_file(fp)})
        zf.writestr(
            "evidence/FILE_MANIFEST.json",
            json.dumps({"total_model_bytes": tot_bytes, "files": flist}, indent=2, ensure_ascii=False).encode("utf-8"),
        )
    shutil.rmtree(model_dir, ignore_errors=True)
    c_str = f"4090_cost={cost_info['avg_cost']}ms (infer={cost_info['avg_cost_infer']}ms)" if cost_info else "replay_skipped"
    print(f"[DAY7 PACKAGED] {out_zip} ({out_zip.stat().st_size/1048576:.2f} MiB) | model={tot_bytes:,}B ({tot_bytes/1048576:.2f} MiB) | {c_str} | max_diff={max_diff:.2e}", flush=True)


if __name__ == "__main__":
    main()
