"""Unit tests for official NCCCU study-level metrics and global F1 gate search."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from utils.metrics import compute_national_metrics, search_best_global_gate


class TestOfficialMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        rng = np.random.default_rng(2026)
        y_true = (rng.uniform(0, 1, size=(120, 10)) > 0.72).astype(np.int32)
        for c in range(10):
            y_true[0, c] = 1
            y_true[1, c] = 0
        y_prob = np.where(y_true == 1, 0.92, 0.08)

        res = compute_national_metrics(y_true, y_prob, threshold=0.5)
        self.assertAlmostEqual(res["macro_auc9"], 1.0, places=6)
        self.assertAlmostEqual(res["macro_ap9"], 1.0, places=6)
        self.assertAlmostEqual(res["main_score"], 1.0, places=6)
        self.assertAlmostEqual(res["weighted_f1"], 1.0, places=6)
        self.assertEqual(res["n_studies"], 120)

    def test_global_gate_search_improves_skewed_probs(self):
        rng = np.random.default_rng(42)
        y_true = (rng.uniform(0, 1, size=(200, 10)) > 0.75).astype(np.int32)
        for c in range(10):
            y_true[0, c] = 1
            y_true[1, c] = 0
        # Shifted probabilities centered around 0.25 -> gate near 0.25 should beat 0.50
        y_prob = np.where(y_true == 1, 0.34, 0.12) + rng.normal(0, 0.02, size=(200, 10))
        y_prob = np.clip(y_prob, 0.01, 0.99)

        best_th, best_f1 = search_best_global_gate(y_true, y_prob)
        default_f1 = compute_national_metrics(y_true, y_prob, threshold=0.5)["weighted_f1"]
        self.assertGreater(best_f1, default_f1)
        self.assertGreater(best_f1, 0.95)
        self.assertLess(best_th, 0.40)


if __name__ == "__main__":
    unittest.main()
