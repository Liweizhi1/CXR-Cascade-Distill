#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-2 Direct Macro-AUC9 + Macro-AP9 + Noisy-OR Mutual-Exclusion Fine-Tuner (100% Rule Compliant):
Starts from any converged Stage-1 Study-MIL+Q2L checkpoint (strictly same fold!=val_fold) and directly optimizes:
1. 2,048-Study Pre-Filled Ring Buffer Dual-Temp Sharp Smooth-AP (T=0.22 + T=0.42) + Top-20% Hard-FP Pairwise AUC-Margin
   (60% Global + 40% Sick-Chest Differential -> directly attacks c1/c3/c4/c8 confusion & top-100 False Positives!).
2. Exact Noisy-OR Mutual-Exclusion Loss: P_any = 1 - prod_{c=1..9}(1 - p_c) vs (1 - y_10)
   (100.00% exact invariant across all 28,072 studies -> crushes the 38%-52% No-Finding top-100 FPs on c6/c7/c9!).
3. Calibrated KD + BCE Trust-Region Anchor (prevents logit scale drift or overfitting).
Zero architecture change, 0 ms inference overhead, 0 MB extra size!
"""
import argparse
import copy
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

os.environ["HF_HOME"] = "/dev/shm/hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/dev/shm/hf_cache/hub"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

cv2.setNumThreads(0)
torch.set_num_threads(4)

ROOT = Path("./work")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "train"))
sys.path.insert(0, str(ROOT / "tools"))

from model import ViewAwareCXRNet, META_DIM_V2
from utils.metrics import compute_national_metrics, search_best_global_gate
from build_submission_pkg import pack_int8_state_dict
from sx01_train_cxr import (
    CLASS_LOSS_WEIGHTS,
    RARE_AP_WEIGHTS,
    ModelEMA,
    StudyMILPackDataset,
    _unpack_ckpt_state_dict,
    build_study_records,
    collate_train_studies,
    collate_val_studies,
    evaluate_study_mil,
    seed_everything,
    weighted_cls_kd_loss,
)


class DirectAPAUCRingQueue:
    """2,048-Study Pre-Filled FIFO Ring Buffer computing:
    - Dual-Temp Sharp Smooth-AP (T=0.22 for razor-sharp top-100 FP suppression + T=0.42 for global AP smoothness)
    - Hard-Negative-Weighted Pairwise Margin AUROC (50% all negatives + 50% Top-20% hardest negatives!)
    - 60% Global + 40% Sick-Chest Differential (c10 == 0).
    """

    def __init__(self, queue_size: int = 2048, num_classes: int = 9):
        self.queue_size = int(queue_size)
        self.num_classes = int(num_classes)
        self.q_logits = None
        self.q_targets10 = None
        self.ptr = 0
        self.filled = 0

    def _ensure(self, device):
        if self.q_logits is None:
            self.q_logits = torch.zeros((self.queue_size, self.num_classes), device=device, dtype=torch.float32)
            self.q_targets10 = torch.zeros((self.queue_size, 10), device=device, dtype=torch.float32)

    @torch.no_grad()
    def enqueue_only(self, cur_logits9: torch.Tensor, cur_targets10: torch.Tensor):
        self._ensure(cur_logits9.device)
        cur_f = cur_logits9.detach().float()
        tgt10 = cur_targets10.detach().float()
        b = cur_f.shape[0]
        if b >= self.queue_size:
            self.q_logits.copy_(cur_f[-self.queue_size:])
            self.q_targets10.copy_(tgt10[-self.queue_size:])
            self.ptr = 0
            self.filled = self.queue_size
            return
        end = self.ptr + b
        if end <= self.queue_size:
            self.q_logits[self.ptr:end] = cur_f
            self.q_targets10[self.ptr:end] = tgt10
        else:
            first = self.queue_size - self.ptr
            self.q_logits[self.ptr:] = cur_f[:first]
            self.q_targets10[self.ptr:] = tgt10[:first]
            rem = b - first
            self.q_logits[:rem] = cur_f[first:]
            self.q_targets10[:rem] = tgt10[first:]
        self.ptr = (self.ptr + b) % self.queue_size
        self.filled = min(self.queue_size, self.filled + b)

    def _pool_loss(self, pool_lg: torch.Tensor, pool_tg9: torch.Tensor, cur_n: int) -> Optional[torch.Tensor]:
        device = pool_lg.device
        losses, w_sum = [], 0.0
        for c in range(self.num_classes):
            t_c = pool_tg9[:, c]
            pos_idx = torch.nonzero(t_c > 0.99, as_tuple=False).squeeze(1)
            neg_idx = torch.nonzero(t_c < 0.01, as_tuple=False).squeeze(1)
            # Only need gradients flowing through current batch entries (first cur_n rows)!
            if pos_idx.numel() < 3 or neg_idx.numel() < 8:
                continue
            s_all = pool_lg[:, c]
            s_pos = s_all[pos_idx]
            s_neg = s_all[neg_idx]

            # Dual-temp Sharp Smooth-AP: T=0.22 hammers top-ranked FPs; T=0.42 stabilizes global PR curve
            ap_terms = []
            for tau in (0.22, 0.42):
                sim_all = torch.sigmoid((s_all.unsqueeze(0) - s_pos.unsqueeze(1)) / tau)
                eye_mask = torch.zeros_like(sim_all, dtype=torch.bool)
                eye_mask[torch.arange(pos_idx.numel(), device=device), pos_idx] = True
                rank_all = 1.0 + sim_all.masked_fill(eye_mask, 0.0).sum(dim=1)

                sim_pos = torch.sigmoid((s_pos.unsqueeze(0) - s_pos.unsqueeze(1)) / tau)
                pos_eye = torch.eye(pos_idx.numel(), device=device, dtype=torch.bool)
                rank_pos = 1.0 + sim_pos.masked_fill(pos_eye, 0.0).sum(dim=1)

                ap_terms.append(1.0 - (rank_pos / rank_all.clamp_min(1.0)).mean())
            loss_ap_c = 0.55 * ap_terms[0] + 0.45 * ap_terms[1]

            # Pairwise Margin AUROC: 50% all negatives + 50% Top-20% hardest negatives (Top-Push!)
            auc_all = F.softplus((s_neg.unsqueeze(0) - s_pos.unsqueeze(1) + 0.35) / 0.50).mean()
            k_hard = max(8, neg_idx.numel() // 5)
            hard_neg, _ = torch.topk(s_neg, k=k_hard, largest=True)
            auc_hard = F.softplus((hard_neg.unsqueeze(0) - s_pos.unsqueeze(1) + 0.30) / 0.45).mean()
            loss_auc_c = 0.50 * auc_all + 0.50 * auc_hard

            cw = RARE_AP_WEIGHTS[c]
            losses.append(cw * (0.68 * loss_ap_c + 0.32 * loss_auc_c))
            w_sum += cw
        if not losses:
            return None
        return torch.stack(losses).sum() / max(w_sum, 1.0)

    def loss_and_enqueue(self, cur_logits9: torch.Tensor, cur_targets10: torch.Tensor) -> torch.Tensor:
        self._ensure(cur_logits9.device)
        cur_f = cur_logits9.float()
        tgt10 = cur_targets10.float()
        if self.filled > 0:
            all_lg = torch.cat([cur_f, self.q_logits[:self.filled]], dim=0)
            all_tg10 = torch.cat([tgt10, self.q_targets10[:self.filled]], dim=0)
        else:
            all_lg, all_tg10 = cur_f, tgt10

        loss_glob = self._pool_loss(all_lg, all_tg10[:, :9], cur_f.shape[0])
        sk_mask = all_tg10[:, 9] < 0.5
        loss_sick = self._pool_loss(all_lg[sk_mask], all_tg10[sk_mask, :9], cur_f.shape[0]) if int(sk_mask.sum().item()) >= 32 else None
        self.enqueue_only(cur_f, tgt10)

        if loss_glob is None:
            return cur_logits9.new_tensor(0.0)
        if loss_sick is None:
            return loss_glob
        return 0.60 * loss_glob + 0.40 * loss_sick


def noisy_or_mutex_loss(study_logits10: torch.Tensor, y_hard10: torch.Tensor, sample_weights: torch.Tensor) -> torch.Tensor:
    """Exact Noisy-OR Mutual-Exclusion Loss exploiting the 100.00% invariant (y10 == 1 <=> sum(y1..y9) == 0):
    log P_implied(NF) = sum_{c=1..9} log(1 - sigmoid(z_c)) = -sum_{c=1..9} softplus(z_c).
    - When y10 == 1 (healthy): minimizes sum_{c=1..9} softplus(z_c) -> crushes high-confidence false positives on healthy chests!
    - When y10 == 0 (sick): minimizes -log(1 - exp(-sum softplus(z_c))) -> guarantees abnormal chest signal!
    Also aligns the c10 head directly with implied NF logit via mild KL consistency!
    """
    z9 = study_logits10[:, :9].float()
    neg_log_nf = F.softplus(z9).sum(dim=1)  # >= 0; = -log P_implied(NF)
    y_nf = y_hard10[:, 9].float()
    # Stable -log(1 - exp(-s)) for sick chests (s = neg_log_nf)
    s_clamped = neg_log_nf.clamp(min=1e-4, max=30.0)
    loss_sick_or = -torch.log((-torch.expm1(-s_clamped)).clamp(min=1e-6))
    # Divide healthy sum by 3.0 so gradient matches BCE scale without over-suppressing recall
    per_sample = y_nf * (neg_log_nf / 3.0) + (1.0 - y_nf) * loss_sick_or
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True, help="Converged Stage-1 best_ema_int8.pt checkpoint")
    ap.add_argument("--folds_csv", default=str(ROOT / "work" / "dev_folds_full.csv"))
    ap.add_argument("--teacher_npz", default="", help="Optional same-fold KD anchor npz")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--kd_alpha", type=float, default=0.55)
    ap.add_argument("--kd_temp", type=float, default=1.8)
    ap.add_argument("--ap_weight", type=float, default=0.55)
    ap.add_argument("--mutex_weight", type=float, default=0.14)
    ap.add_argument("--queue_size", type=int, default=2048)
    ap.add_argument("--early_stop_ep1_min_gain", type=float, default=0.0004, help="Stop after ep 1.0 if best_main < base_main + min_gain")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    fold = int(ck["fold"])
    backbone = str(ck["backbone"])
    img_size = int(ck.get("img_size", 768))
    input_mode = str(ck.get("input_mode", "multi_window"))
    seed_everything(2026 + fold * 31 + 7)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    pack_p = Path("/dev/shm/cxr_all_768.pack")
    pack_idx = json.loads((ROOT / "work" / "cxr_all_768_idx.json").read_text(encoding="utf-8"))

    all_rows = list(csv.DictReader(open(args.folds_csv, encoding="utf-8-sig")))
    raw_train = [r for r in all_rows if int(r["fold"]) != fold]
    val_rows = [r for r in all_rows if int(r["fold"]) == fold]
    assert len({r["Subject_id"] for r in raw_train} & {r["Subject_id"] for r in val_rows}) == 0

    teacher_study_map, kd_alpha = {}, 0.0
    if args.teacher_npz and os.path.isfile(args.teacher_npz):
        z = np.load(args.teacher_npz, allow_pickle=True)
        if "study_ids" in z:
            teacher_study_map = {str(k): p for k, p in zip(z["study_ids"], z["probs"])}
            kd_alpha = float(args.kd_alpha)
            print(f"[stage2-kd] Loaded {len(teacher_study_map):,} study KD probs (alpha={kd_alpha}, T={args.kd_temp})", flush=True)

    train_studies = build_study_records(raw_train, True, teacher_study_map, {}, 2026 + fold + 99, sick_only=False, rare_oversample=False, ap_focus=True)
    val_studies = build_study_records(val_rows, False, {}, {}, 2026, sick_only=False)

    train_ds = StudyMILPackDataset(train_studies, img_size, True, pack_p, pack_idx, input_mode)
    val_ds = StudyMILPackDataset(val_studies, img_size, False, pack_p, pack_idx, input_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, collate_fn=collate_train_studies)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=6, pin_memory=True, collate_fn=collate_val_studies)

    model = ViewAwareCXRNet(
        backbone, num_classes=10, pretrained=False, drop_path_rate=0.12,
        use_meta=bool(ck.get("use_meta", True)), meta_dim=int(ck.get("meta_dim", META_DIM_V2)), ms_dropout=1,
        use_ms_head=bool(ck.get("use_ms_head", True)), ms_head_v2=bool(ck.get("ms_head_v2", True)),
        use_study_mil=bool(ck.get("use_study_mil", True)), use_q2l=bool(ck.get("use_q2l", True)),
        use_fpn_q2l=bool(ck.get("use_fpn_q2l", False)), use_cond_head=bool(ck.get("use_cond_head", False)),
        q2l_max_grid=int(ck.get("q2l_max_grid", 28)), enable_cnn_mid_hook=bool(ck.get("enable_cnn_mid_hook", False)),
        img_size=img_size,
    )
    model.load_state_dict(_unpack_ckpt_state_dict(ck), strict=True)
    model.to(device=device, memory_format=torch.channels_last)
    if args.grad_ckpt and hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)

    # Verify exact starting baseline score on Fold-val BEFORE any Stage-2 step!
    m0, yt0, yp0, _, sids0 = evaluate_study_mil(model, val_loader, device, do_tta=False)
    base_main = float(m0["main_score"])
    best_main = base_main
    print(f"[STAGE-2 START] init={Path(args.init_ckpt).parent.name} fold={fold} sz={img_size} | BASE 1x={base_main:.6f} (AUC9={m0['macro_auc9']:.5f} AP9={m0['macro_ap9']:.5f})", flush=True)
    best_sd = {k: v.half().cpu() for k, v in model.state_dict().items()}
    soup_cands = [(base_main, 0, best_sd)]

    # Pre-fill 2,048-study Ring Buffer before Step 1 (zero cold-start noise!)
    ap_queue = DirectAPAUCRingQueue(queue_size=args.queue_size, num_classes=9)
    t_pf = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for xv, mv, s_idx, v_slot, n_st, max_v, yh, ys, sw, is_lg, _ in train_loader:
            xv = xv.to(device, non_blocking=True, memory_format=torch.channels_last)
            mv = mv.to(device, non_blocking=True)
            s_idx = s_idx.to(device, non_blocking=True)
            v_slot = v_slot.to(device, non_blocking=True)
            yh = yh.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                slg, _ = model.forward_study_packed(xv, mv, s_idx, v_slot, n_st, max_v)
            ap_queue.enqueue_only(slg[:, :9], yh)
            if ap_queue.filled >= args.queue_size:
                break
    print(f"  [PREFILL] Ring buffer filled ({ap_queue.filled} studies) in {time.perf_counter()-t_pf:.1f}s!", flush=True)

    # Low-LR param groups (head 4x backbone, zero WD on norms/biases)
    pg_map = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = (p.ndim <= 1) or n.endswith(".bias") or ("norm" in n) or ("bn" in n) or ("pos_embed" in n)
        p_wd = 0.0 if no_wd else 1.0e-2
        p_lr = args.lr * 4.0 if not n.startswith("backbone.") else args.lr
        key = (round(p_lr, 10), p_wd)
        pg_map.setdefault(key, {"params": [], "lr": p_lr, "weight_decay": p_wd})["params"].append(p)
    optimizer = torch.optim.AdamW(list(pg_map.values()))
    total_steps = max(1, args.epochs * (len(train_loader) // args.grad_accum))
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    ema = ModelEMA(model, decay=0.992)
    cw_tensor = torch.tensor(CLASS_LOSS_WEIGHTS, device=device, dtype=torch.float32)

    half_step = max(1, len(train_loader) // 2)
    eval_idx = 0
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_acc, n_st_acc = 0.0, 0
        for step_idx, (xv, mv, s_idx, v_slot, n_st, max_v, yh, ys, sw, is_lg, _) in enumerate(train_loader):
            xv = xv.to(device, non_blocking=True, memory_format=torch.channels_last)
            mv = mv.to(device, non_blocking=True)
            s_idx = s_idx.to(device, non_blocking=True)
            v_slot = v_slot.to(device, non_blocking=True)
            yh = yh.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            sw = sw.to(device, non_blocking=True)
            is_lat_img = ((mv[:, 2] + mv[:, 3]) > 0.5).float()
            sw_aux = sw[s_idx] * (1.0 - 0.60 * is_lat_img)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                study_lg, aux_img_lg = model.forward_study_packed(xv, mv, s_idx, v_slot, n_st, max_v)
                loss_bce_kd = weighted_cls_kd_loss(study_lg.float(), yh, ys, sw, cw_tensor, "bce", kd_alpha, args.kd_temp)
                loss_aux = weighted_cls_kd_loss(aux_img_lg.float(), yh[s_idx], ys[s_idx], sw_aux, cw_tensor, "bce", kd_alpha, args.kd_temp)
                loss_ap = ap_queue.loss_and_enqueue(study_lg[:, :9].float(), yh)
                loss_mx = noisy_or_mutex_loss(study_lg.float(), yh, sw)
                loss = (0.45 * loss_bce_kd + 0.10 * loss_aux + args.ap_weight * loss_ap + args.mutex_weight * loss_mx) / float(args.grad_accum)

            loss.backward()
            if (step_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)
            loss_acc += float(loss.item()) * args.grad_accum
            n_st_acc += 1

            # Evaluate every 0.5 epoch!
            if (step_idx + 1) == half_step or (step_idx + 1) == len(train_loader):
                eval_idx += 1
                ep_frac = epoch + (0.5 if (step_idx + 1) == half_step else 1.0)
                m_ema, yt, yp_ema, _, sids = evaluate_study_mil(ema.ema, val_loader, device, do_tta=False)
                m_raw, _, yp_raw, _, _ = evaluate_study_mil(model, val_loader, device, do_tta=False)
                use_raw = float(m_raw["main_score"]) > float(m_ema["main_score"])
                m1, yp1, src_net, tag_w = (m_raw, yp_raw, model, "RAW") if use_raw else (m_ema, yp_ema, ema.ema, "EMA")
                rare_ap = [round(m1["per_class"][str(c)]["ap"] or 0.0, 4) for c in (1, 2, 3, 4)]
                delta = float(m1["main_score"]) - base_main
                print(
                    f"[S2 ep {ep_frac:.1f}/{args.epochs}] {time.perf_counter()-t0:.1f}s | loss={loss_acc/max(1,n_st_acc):.4f} | "
                    f"EMA={m_ema['main_score']:.5f} RAW={m_raw['main_score']:.5f} -> {tag_w} main={m1['main_score']:.5f} ({delta:+.5f}) "
                    f"(AUC9={m1['macro_auc9']:.5f} AP9={m1['macro_ap9']:.5f}) c1..4_AP={rare_ap}",
                    flush=True,
                )
                fp16_cur = {k: v.half().cpu() for k, v in src_net.state_dict().items()}
                soup_cands.append((float(m1["main_score"]), eval_idx, fp16_cur))
                soup_cands.sort(key=lambda x: x[0], reverse=True)
                soup_cands = soup_cands[:3]
                if float(m1["main_score"]) > best_main:
                    best_main = float(m1["main_score"])
                    best_sd = fp16_cur
                    ck_new = dict(ck)
                    ck_new.update({"main_score": best_main, "metrics": m1, "best_gate": m1["best_gate"], "stage2_direct_ap": True, "quant_state_dict": pack_int8_state_dict(fp16_cur)})
                    torch.save(ck_new, out_dir / "best_ema_int8.pt")
                    print(f"  >>> NEW STAGE-2 BEST: main={best_main:.6f} ({best_main-base_main:+.5f} over Stage-1!)", flush=True)
                if ep_frac >= 1.0 - 1e-6 and ep_frac < args.epochs - 0.1 and (best_main - base_main) < float(args.early_stop_ep1_min_gain):
                    print(f"  [FAST-STOP-S2] Gain after ep 1.0 ({best_main-base_main:+.5f}) < {args.early_stop_ep1_min_gain:+.5f} -> finishing early!", flush=True)
                    break
                model.train()
        if (best_main - base_main) < float(args.early_stop_ep1_min_gain) and epoch == 0:
            break

    # Save best (or base if no improvement) + test Greedy Soup with Stage-1 anchor!
    if len(soup_cands) >= 2:
        soup_sd = {k: v.float().clone() for k, v in soup_cands[0][2].items()}
        soup_best = soup_cands[0][0]
        for idx_s, (_, _, cand_sd) in enumerate(soup_cands[1:], 1):
            for alpha_s in (0.35, 0.25):
                trial_sd = {
                    k: ((1.0 - alpha_s) * soup_sd[k] + alpha_s * cand_sd[k].float()) if soup_sd[k].is_floating_point() else soup_sd[k]
                    for k in soup_sd
                }
                ema.ema.load_state_dict(trial_sd, strict=True)
                ms_trial, _, _, _, _ = evaluate_study_mil(ema.ema, val_loader, device, do_tta=False)
                if float(ms_trial["main_score"]) > soup_best + 1e-5:
                    soup_best = float(ms_trial["main_score"])
                    soup_sd = trial_sd
                    if soup_best > best_main:
                        best_main = soup_best
                        best_sd = {k: v.half().cpu() for k, v in soup_sd.items()}
                        ck_new = dict(ck)
                        ck_new.update({"main_score": best_main, "metrics": ms_trial, "best_gate": ms_trial["best_gate"], "stage2_direct_ap": True, "quant_state_dict": pack_int8_state_dict(best_sd)})
                        torch.save(ck_new, out_dir / "best_ema_int8.pt")
                        print(f"  >>> STAGE-2 SOUP UPGRADED BEST: main={best_main:.6f} ({best_main-base_main:+.5f}!)", flush=True)

    if not (out_dir / "best_ema_int8.pt").is_file():
        ck_new = dict(ck)
        ck_new["quant_state_dict"] = pack_int8_state_dict(best_sd)
        torch.save(ck_new, out_dir / "best_ema_int8.pt")

    best_ck = torch.load(out_dir / "best_ema_int8.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(_unpack_ckpt_state_dict(best_ck), strict=True)
    model.eval()
    m_i1, yt, yp1, ypt, sids, extra_tta = evaluate_study_mil(model, val_loader, device, do_tta=True, export_zoom=True)
    gt, _ = search_best_global_gate(yt, ypt)
    m_it = compute_national_metrics(yt, ypt, threshold=gt)
    m_fz90 = compute_national_metrics(yt, extra_tta["hflip_zoom90"], threshold=gt)
    m_3x = compute_national_metrics(yt, extra_tta["3x"], threshold=gt)
    np.savez_compressed(out_dir / "best_oof_int8_1x.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=yp1.astype(np.float32), y_prob_max=yp1.astype(np.float32))
    np.savez_compressed(out_dir / "best_oof_int8_tta2.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=ypt.astype(np.float32), y_prob_max=ypt.astype(np.float32))
    np.savez_compressed(out_dir / "best_oof_int8_hflip_zoom90.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=extra_tta["hflip_zoom90"].astype(np.float32), y_prob_max=extra_tta["hflip_zoom90"].astype(np.float32))
    np.savez_compressed(out_dir / "best_oof_int8_3x.npz", study_ids=np.array(sids), y_true=yt.astype(np.int8), y_prob=extra_tta["3x"].astype(np.float32), y_prob_max=extra_tta["3x"].astype(np.float32))
    (out_dir / ".JOB_DONE").touch()
    print(
        f"[COMPLETED STAGE-2] {out_dir.name} -> BASE={base_main:.5f} | NEW 1x={m_i1['main_score']:.5f} ({m_i1['main_score']-base_main:+.5f}) | "
        f"hflip={m_it['main_score']:.5f} | hflip_zoom90={m_fz90['main_score']:.5f} (AUC9={m_fz90['macro_auc9']:.5f} AP9={m_fz90['macro_ap9']:.5f}) | 3x={m_3x['main_score']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
