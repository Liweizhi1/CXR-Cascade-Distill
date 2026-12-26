"""Unit tests for 3-Stage Shared-Platt Cascade parity (<1e-6), 0.00e+00 rank invariance, and zero-calibration INT8 packing."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "packaging"))

import predict_and_cost as pac
import oof_optimizer_remote as opt
import fit_day7_champion_opt as fopt
from build_and_audit_final_1900 import pack_int8_ultra


class _MockSubModelRunner(nn.Module):
    def __init__(self, arr: np.ndarray):
        super().__init__()
        self.arr = arr
        self.img_size = 32
        self.input_mode = "multi_window"
        self.use_tta = False
        self.only_flip = False
        self.tta_mode = "none"
        self.pt_net = nn.Module()

    def forward(self, x, meta, study_groups=None):
        idx = int(round(float(x[0, 0, 0, 0].item())))
        return torch.tensor(self.arr[idx : idx + 1], dtype=torch.float32)


class TestCascadeAndINT8Parity(unittest.TestCase):
    def test_3stage_shared_platt_online_offline_parity_and_rank_invariance(self):
        rng = np.random.default_rng(7)
        n_studies = 40
        probs = rng.uniform(0.05, 0.90, size=(4, n_studies, 10))
        rows_list = [
            [{"ViewPosition": "PA" if i % 2 == 0 else "AP", "PatientOrientation": "ERECT", "Rows": "3056", "Columns": "2544"}]
            for i in range(n_studies)
        ]
        ctx = np.stack([opt.extract_study_context_v4(r) for r in rows_list])
        phys = rng.normal(0.0, 1.0, size=(n_studies, 16))

        def _make_gm(m: int):
            return {
                "z_mu": np.zeros((m, 10)).tolist(),
                "z_sd": np.ones((m, 10)).tolist(),
                "z_betas": [0.0] * 10,
                "z_weights": np.full((m, 10), 1.0 / m).tolist(),
                "z_weights_ap": np.full((m, 10), 1.0 / m).tolist(),
                "z_weights_pa": np.full((m, 10), 1.0 / m).tolist(),
                "pow_gammas": [1.0] * 10,
                "pow_mix": [1.0] * 9 + [0.0],
                "pow_mu": [0.0] * 10,
                "pow_sd": [1.0] * 10,
                "pow_on_zp": True,
                "pow_ref_mu": [0.0] * 10,
                "pow_ref_sd": [1.0] * 10,
                "lse_taus": [0.0] * 10,
                "lse_mix": [0.0] * 10,
                "meta_coef": rng.normal(0.0, 0.01, size=(10, 120)).tolist(),
                "meta_bias": [0.0] * 10,
                "meta_lg_mu": [0.0] * 10,
                "meta_lg_sd": [1.0] * 10,
                "meta_alpha": [0.1] * 9 + [0.0],
                "gbdt_alpha": [0.0] * 10,
                "gbdt_models": [None] * 10,
                "platt_a": [1.0] * 10,
                "platt_b": [0.0] * 10,
                "post_med_alpha": 0.20 if m >= 3 else 0.0,
                "use_phys16": True,
            }

        gm1, gm2, gm3 = _make_gm(2), _make_gm(3), _make_gm(4)
        spa = rng.uniform(0.6, 1.1, size=10)
        spb = rng.uniform(-0.8, 0.4, size=10)
        rel = np.array([0.12, 0.16, 0.16, 0.25, 0.20, 0.42, 0.38, 0.42, 0.42])

        fz1 = opt._safe_logit(fopt.apply_gm9_phys16_batch(probs[[0, 2]], ctx, phys, gm1))
        fz2 = opt._safe_logit(fopt.apply_gm9_phys16_batch(probs[[0, 1, 2]], ctx, phys, gm2))
        fz3 = opt._safe_logit(fopt.apply_gm9_phys16_batch(probs, ctx, phys, gm3))
        p1g = opt._sigmoid(fz1 * spa[None, :] + spb[None, :])
        g12 = np.sum(p1g[:, :9], axis=1)
        a12 = np.clip((g12 - 2.30) / 0.40, 0.0, 1.0)
        fz_12 = (1.0 - a12[:, None]) * fz1 + a12[:, None] * fz2
        g23 = np.max(probs[[0, 1, 2]].mean(axis=0)[:, :9] / rel[None, :], axis=1)
        a23 = np.where(g12 > 2.30, np.clip((g23 - 3.10) / 0.45, 0.0, 1.0), 0.0)
        fz_m = (1.0 - a23[:, None]) * fz_12 + a23[:, None] * fz3
        out_off = opt._sigmoid(np.clip(fz_m * spa[None, :] + spb[None, :], -32.0, 32.0))

        cas_cfg = {
            "stage1_indices": [0, 2],
            "stage2_indices": [1],
            "s2_full_order": [0, 1, 2],
            "stage3_indices": [3],
            "s3_full_order": [0, 1, 2, 3],
            "gate_mode": "sum",
            "blend_mode": "logit",
            "thr": 2.30,
            "ramp": 0.40,
            "s3_gate_mode": "raw_rel",
            "s3_thr": 3.10,
            "s3_ramp": 0.45,
            "gm_s1": gm1,
            "gm_s2": gm2,
            "gm_s3": gm3,
            "shared_platt_a": spa.tolist(),
            "shared_platt_b": spb.tolist(),
        }
        ens = pac.EnsembleCXRModule(
            [_MockSubModelRunner(probs[m]) for m in range(4)],
            np.full((4, 10), 0.25, dtype=np.float32),
            cascade_cfg=cas_cfg,
        ).eval()

        out_live = np.stack(
            [
                ens(
                    torch.full((1, 3, 32, 32), float(i)),
                    torch.zeros((1, 22)),
                    meta_rows=rows_list[i],
                    phys16_list=[phys[i]],
                )[0]
                .numpy()
                .astype(np.float64)
                for i in range(n_studies)
            ],
            axis=0,
        )

        max_diff = float(np.max(np.abs(out_live - out_off)))
        self.assertLess(max_diff, 1e-6, f"Online/offline cascade mismatch: {max_diff}")

        y_fake = (rng.uniform(0, 1, size=(n_studies, 10)) > 0.7).astype(int)
        for c in range(10):
            y_fake[0, c] = 1
            y_fake[1, c] = 0
        rank_gap = abs(
            opt.compute_metrics_local(y_fake, out_off)["main_score"]
            - opt.compute_metrics_local(y_fake, opt._sigmoid(fz_m))["main_score"]
        )
        self.assertLess(rank_gap, 1e-12, f"Non-zero Shared-Platt rank gap: {rank_gap}")

    def test_zero_calib_int8_pack_and_dequant_parity(self):
        torch.manual_seed(123)
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 32*64*9 = 18,432 >= 4096 -> quantized to INT8
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10),
        ).eval()

        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            y_fp32 = model(x)

        packed = pack_int8_ultra(model.state_dict())
        self.assertEqual(packed.get("format"), "cxr_row_int8_v1")
        self.assertGreater(len(packed["quantized"]), 0)
        unpacked = pac._unpack_ckpt_state_dict({"quant_state_dict": packed})

        model_deq = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10),
        ).eval()
        model_deq.load_state_dict({k: v.float() for k, v in unpacked.items()})

        with torch.no_grad():
            y_deq = model_deq(x)

        max_err = float((y_fp32 - y_deq).abs().max().item())
        self.assertLess(max_err, 2e-2, f"Unexpected INT8 dequant error: {max_err}")


if __name__ == "__main__":
    unittest.main()
