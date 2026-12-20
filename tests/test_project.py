"""Basic tests: the physics-facing promises of simulate.py, and the
model-comparison plumbing. Standard-library unittest only, no pytest needed.

Run from the repository root::

    python -m unittest discover -s tests -v
"""

import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulate import FAULT_TYPES, FEATURES, generate_dataset, simulate_one  # noqa: E402


class TestSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate_dataset(samples_per_class=40, seed=42)

    def test_dataset_is_balanced(self):
        counts = Counter(row["fault_type"] for row in self.rows)
        self.assertEqual(counts, {name: 40 for name in FAULT_TYPES})

    def test_same_seed_same_data(self):
        again = generate_dataset(samples_per_class=40, seed=42)
        self.assertEqual(self.rows, again)

    def test_different_seed_different_data(self):
        other = generate_dataset(samples_per_class=40, seed=7)
        self.assertNotEqual(self.rows, other)

    def test_features_are_finite_and_non_negative(self):
        for row in self.rows:
            for name in FEATURES:
                self.assertTrue(math.isfinite(row[name]), name)
                self.assertGreaterEqual(row[name], 0.0, name)

    def test_fault_distance_and_resistance_ranges(self):
        for row in self.rows:
            if row["fault_type"] == "NO_FAULT":
                self.assertEqual(row["distance_km"], 0.0)
                self.assertEqual(row["fault_resistance_ohm"], 0.0)
            else:
                self.assertGreaterEqual(row["distance_km"], 5.0)
                self.assertLessEqual(row["distance_km"], 95.0)
                rf_max = 200.0 if row["fault_type"] in ("LG", "LLG") else 30.0
                self.assertGreaterEqual(row["fault_resistance_ohm"], 0.1)
                self.assertLessEqual(row["fault_resistance_ohm"], rf_max)

    def test_unknown_fault_type_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate_one("OPEN_CONDUCTOR", random.Random(1))

    def test_no_fault_voltages_near_one_per_unit(self):
        healthy = [r for r in self.rows if r["fault_type"] == "NO_FAULT"]
        for row in healthy:
            for name in ("Va_pu", "Vb_pu", "Vc_pu"):
                self.assertGreater(row[name], 0.85)
                self.assertLess(row[name], 1.15)


class TestModelComparison(unittest.TestCase):
    def test_three_documented_models(self):
        from compare_models import build_models

        self.assertEqual(
            list(build_models()), ["Random Forest", "SVM (RBF)", "ANN (MLP)"]
        )

    def test_split_is_stratified_and_shared(self):
        from compare_models import load_split

        x_tr, x_te, y_tr, y_te = load_split(samples_per_class=40, seed=42)
        self.assertEqual((len(y_tr), len(y_te)), (150, 50))
        self.assertEqual(Counter(y_te), {name: 10 for name in FAULT_TYPES})
        self.assertEqual(x_tr.shape[1], len(FEATURES))


if __name__ == "__main__":
    unittest.main()
