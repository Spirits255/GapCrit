"""Small, independent checks for the estimators, routing labels and run matrix."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce import matrix, metrics, offline, ordered_fits
from experiment import FITS, fit_for
from magents_paircoder.native_edp_weights import normalized_weights
from sources import TIERS


class AnalysisTests(unittest.TestCase):
    def test_passk_matches_enumeration(self):
        rows = np.array([[1] * n + [0] * (5 - n) for n in range(6)])
        for k in range(1, 6):
            expected = [np.mean([any(sample) for sample in combinations(row, k)]) for row in rows]
            np.testing.assert_allclose(metrics.passk(rows, k), expected)

    def test_teacher_grading_and_conditional_stops(self):
        for wins, label, depth, tier in [
            (set(), "neutral_failure", 1, "T3"),
            ({"edp", "control"}, "neutral_failure", 2, "T3"),
            ({"edp", "ed"}, "helpful", 3, "T2a"),
            ({"edp", "e"}, "helpful", 4, "T2a"),
            ({"edp"}, "strong_causal_v7", 4, "T1"),
        ]:
            branches = {
                branch: [dict(seed=i, ok=branch in wins and i == 3) for i in range(4)]
                for branch in ("edp", "control", "ed", "e")
            }
            counts, stop, grade = offline.grade(dict(label=label, branches=branches))
            self.assertEqual((stop, grade), (depth, tier))
            self.assertEqual({k for k, n in counts.items() if n}, wins)

    def test_weight_mass(self):
        counts = dict(zip(TIERS, [38, 70, 20, 168]))
        relative = dict(zip(TIERS, [1.5, 1, 1, 0.5]))
        weights = normalized_weights(counts, relative)
        self.assertAlmostEqual(sum(counts[t] * weights[t] for t in TIERS), 170)
        self.assertAlmostEqual(weights[TIERS[0]] / weights[TIERS[-1]], 3)

    def test_training_order_and_identifiers(self):
        seen = set()
        for name in ordered_fits():
            parent = FITS[name].get("parent")
            if parent:
                self.assertIn(parent, seen)
            self.assertNotIn(name, seen)
            seen.add(name)
        self.assertEqual(seen, set(FITS))
        self.assertEqual(fit_for("dev-W6-seed0"), fit_for("W0"))
        self.assertEqual(fit_for("dev-W0-seed0"), "W1-seed0")
        self.assertEqual(FITS["ctrl-grpo"]["parent"], "ctrl-grpo-parent")

    def test_decisions_cover_exactly_the_run_matrix(self):
        rows = list(matrix())
        available = {p.relative_to(ROOT).as_posix() for p in (ROOT / "data/decisions").rglob("*.csv.gz")}
        self.assertEqual(len(rows), len(available))
        self.assertEqual({r["decisions"] for r in rows}, available)


if __name__ == "__main__":
    unittest.main()
