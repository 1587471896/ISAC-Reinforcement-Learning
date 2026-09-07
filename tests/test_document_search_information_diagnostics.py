"""v4候选波束信息量诊断测试。"""

from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from document_search_information_diagnostics import (  # noqa: E402
    summarize_candidate_information,
)
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)


class DocumentSearchInformationDiagnosticsTests(unittest.TestCase):
    def test_information_diagnostic_cli_is_read_only_and_exposes_seed_controls(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "diagnose_document_search_candidate_information.py"),
                "--help",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--seeds", result.stdout)
        self.assertIn("--top-k", result.stdout)
        self.assertNotIn("--resume", result.stdout)

    def test_privileged_labels_are_offline_only_and_do_not_mutate_actor_state(self):
        config = DocumentSearchConfig(initial_target_count=1)
        environment = DocumentSearchEnvironment(config)
        observations, _ = environment.reset(
            seed=20260807,
            options={
                "target_positions_m": np.array([[500.0, 0.0, 125.0]]),
                "target_velocities_mps": np.zeros((1, 3)),
            },
        )
        masks = environment.action_masks()

        labels = environment.privileged_undiscovered_primary_beam_labels()

        self.assertEqual(labels.shape, (19, 149))
        self.assertEqual(labels.dtype, np.dtype(bool))
        self.assertTrue(np.any(labels))
        np.testing.assert_array_equal(environment.actor_observations(), observations)
        np.testing.assert_array_equal(environment.action_masks(), masks)

    def test_reports_auc_precision_at_k_and_random_lift(self):
        summary = summarize_candidate_information(
            scores=np.array([0.9, 0.8, 0.2, 0.1]),
            positive_labels=np.array([True, False, True, False]),
            top_k=2,
        )

        self.assertAlmostEqual(summary["roc_auc"], 0.75)
        self.assertAlmostEqual(summary["precision_at_k"], 0.5)
        self.assertAlmostEqual(summary["random_precision"], 0.5)
        self.assertAlmostEqual(summary["precision_lift_vs_random"], 1.0)
        self.assertEqual(summary["candidate_count"], 4)
        self.assertEqual(summary["positive_count"], 2)
        self.assertEqual(summary["nonzero_score_count"], 4)
        self.assertAlmostEqual(summary["positive_score_mean"], 0.55)
        self.assertAlmostEqual(summary["negative_score_mean"], 0.45)

    def test_auc_scales_to_many_candidates_without_pairwise_matrix(self):
        scores = np.tile(np.array([0.0, 1.0]), 50_000)
        labels = np.tile(np.array([False, True]), 50_000)

        summary = summarize_candidate_information(scores, labels, top_k=8)

        self.assertAlmostEqual(summary["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
