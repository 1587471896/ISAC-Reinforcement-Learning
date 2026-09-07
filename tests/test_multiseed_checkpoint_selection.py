"""三种子中间评估与稳定性选模测试。"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
SCRIPT = ROOT / "scripts" / "train_document_search_mappo.py"
SPEC = importlib.util.spec_from_file_location("multiseed_training_entry", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def result(seed, avoidance, sequential_avoidance, auc, final_delta):
    sequential_final = 0.94
    return {
        "seed": seed,
        "mappo_conditional_discovery_auc": auc,
        "mappo_conditional_final_detection_rate": (
            sequential_final + final_delta
        ),
        "sequential_conditional_final_detection_rate": sequential_final,
        "mappo_interference_avoidance_score": avoidance,
        "sequential_interference_avoidance_score": sequential_avoidance,
    }


class MultiseedCheckpointSelectionTests(unittest.TestCase):
    def test_existing_best_score_reads_new_multiseed_record(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "metrics.jsonl"
            log.write_text(
                json.dumps(
                    {"event": "validation", "selection_score": 73.25}
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertAlmostEqual(MODULE.existing_best_score(log), 73.25)

    def test_seed_parser_rejects_duplicates(self):
        self.assertEqual(
            MODULE.parse_validation_seeds("20360818,20360819,20360820"),
            [20360818, 20360819, 20360820],
        )
        with self.assertRaises(ValueError):
            MODULE.parse_validation_seeds("1,1,2")

    def test_stable_eligible_model_uses_paired_gain_minus_half_std(self):
        rows = [
            result(1, 74.0, 70.0, 0.89, -0.005),
            result(2, 76.0, 70.0, 0.90, 0.0),
            result(3, 75.0, 70.0, 0.895, 0.002),
        ]
        summary = MODULE.aggregate_multiseed_validation(
            rows,
            stability_coefficient=0.5,
            min_eligible_seeds=2,
            min_conditional_auc=0.8823,
        )
        deltas = np.asarray([74.0, 76.0, 75.0]) - 70.0
        expected = float(np.mean(deltas) - 0.5 * np.std(deltas))
        self.assertTrue(summary["selection_eligible"])
        self.assertEqual(summary["eligible_seed_count"], 3)
        self.assertEqual(summary["avoidance_win_count"], 3)
        self.assertAlmostEqual(summary["selection_score"], expected)

    def test_unstable_model_loses_when_mean_is_equal(self):
        stable = [
            result(1, 74.0, 70.0, 0.89, 0.0),
            result(2, 76.0, 70.0, 0.89, 0.0),
            result(3, 75.0, 70.0, 0.89, 0.0),
        ]
        unstable = [
            result(1, 70.0, 70.0, 0.89, 0.0),
            result(2, 75.0, 70.0, 0.89, 0.0),
            result(3, 80.0, 70.0, 0.89, 0.0),
        ]
        stable_score = MODULE.aggregate_multiseed_validation(
            stable, 0.5, 2, 0.8823
        )["selection_score"]
        unstable_score = MODULE.aggregate_multiseed_validation(
            unstable, 0.5, 2, 0.8823
        )["selection_score"]
        self.assertGreater(stable_score, unstable_score)

    def test_auc_or_detection_constraint_makes_model_ineligible(self):
        rows = [
            result(1, 80.0, 70.0, 0.88, -0.02),
            result(2, 80.0, 70.0, 0.88, -0.02),
            result(3, 80.0, 70.0, 0.88, 0.0),
        ]
        summary = MODULE.aggregate_multiseed_validation(
            rows, 0.5, 2, 0.8823
        )
        self.assertFalse(summary["selection_eligible"])
        self.assertLess(summary["selection_score"], -99.0)

    def test_model_below_paired_avoidance_baseline_is_ineligible(self):
        rows = [
            result(1, 69.0, 70.0, 0.90, 0.0),
            result(2, 69.5, 70.0, 0.90, 0.0),
            result(3, 68.5, 70.0, 0.90, 0.0),
        ]
        summary = MODULE.aggregate_multiseed_validation(
            rows, 0.5, 2, 0.8823
        )
        self.assertFalse(summary["selection_eligible"])
        self.assertLess(summary["inter_bs_avoidance_score_delta_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
