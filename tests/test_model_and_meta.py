"""Unit tests for 22-dim metadata encoding, multi-window preprocessing, and neural heads."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from model import (
    META_DIM_V2,
    CrossViewQuery2LabelHead,
    CrossViewStudyMILHead,
    MultiTempCSRAAttentionHead,
    encode_meta_batch,
    encode_meta_row_v2,
)
import predict_and_cost as pac


class TestModelAndPreprocessing(unittest.TestCase):
    def test_meta_v2_encoder_and_hflip_symmetry(self):
        row = {
            "ViewPosition": "PA",
            "PatientOrientation": "L",
            "PatientPosition": "ERECT",
            "DetectorType": "SCINTILLATOR",
            "Rows": 2048,
            "Columns": 2048,
        }
        vec = encode_meta_row_v2(row)
        self.assertEqual(vec.shape, (META_DIM_V2,))
        self.assertTrue(np.isfinite(vec).all())

        batch = encode_meta_batch([row, None], batch_size=2)
        self.assertEqual(tuple(batch.shape), (2, META_DIM_V2))

        flipped = pac._flip_meta_rows([row])
        self.assertEqual(len(flipped), 1)
        self.assertEqual(flipped[0]["PatientOrientation"], "R")

    def test_deterministic_multi_window_and_phys16(self):
        rng = np.random.default_rng(7)
        gray = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        rgb_in = np.stack([gray, gray, gray], axis=-1)

        out1 = pac.preprocess(rgb_in)
        out2 = pac.preprocess(rgb_in)
        self.assertEqual(out1.ndim, 3)
        self.assertEqual(out1.shape[2], 3)
        self.assertEqual(out1.dtype, np.uint8)
        np.testing.assert_array_equal(out1, out2)

        phys1 = pac.EnsembleCXRModule.calc_phys16_gray(gray)
        phys2 = pac.EnsembleCXRModule.calc_phys16_gray(gray)
        self.assertEqual(phys1.shape, (16,))
        self.assertTrue(np.isfinite(phys1).all())
        np.testing.assert_allclose(phys1, phys2, rtol=0.0, atol=0.0)

    def test_neural_heads_forward(self):
        torch.manual_seed(0)
        feat = torch.randn(2, 64, 8, 8)
        meta = torch.randn(2, META_DIM_V2)

        csra = MultiTempCSRAAttentionHead(in_channels=64, num_classes=10, mid_dim=32)
        logits_csra = csra(feat)
        self.assertEqual(tuple(logits_csra.shape), (2, 10))
        self.assertTrue(torch.isfinite(logits_csra).all())

        mil = CrossViewStudyMILHead(in_dim=64, num_classes=10, attn_dim=64, num_heads=4)
        emb_bvd = feat.mean(dim=(2, 3)).unsqueeze(0)  # 1 study with 2 views -> (1, 2, 64)
        logits_mil = mil(emb_bvd)
        self.assertEqual(tuple(logits_mil.shape), (1, 10))
        self.assertTrue(torch.isfinite(logits_mil).all())

        q2l = CrossViewQuery2LabelHead(
            in_channels=64,
            meta_dim=META_DIM_V2,
            num_classes=10,
            d_model=64,
            num_heads=4,
            num_layers=1,
            max_grid=8,
        )
        toks = q2l.encode_spatial_tokens(feat, meta=meta)  # (2 views, 64 tokens, 64 dim)
        study_kv = toks.reshape(1, -1, 64)  # Pack 2 views into 1 study -> (1, 128, 64)
        logits_q2l = q2l.decode_study_tokens(study_kv)
        self.assertEqual(tuple(logits_q2l.shape), (1, 10))
        self.assertTrue(torch.isfinite(logits_q2l).all())


if __name__ == "__main__":
    unittest.main()
