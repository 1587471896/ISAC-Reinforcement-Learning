"""固定1095断点多seed评价汇总测试。"""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_document_search_multiseed import (  # noqa: E402
    parse_policies,
    parse_seeds,
    summarize_range_binned_discovery,
    validate_true_subslot_v9_config,
)
from blind_search_mappo import MAPPOConfig  # noqa: E402
from document_search_multiseed_evaluation import (  # noqa: E402
    summarize_multiseed_results,
)


class DocumentSearchMultiseedEvaluationTests(unittest.TestCase):
    def test_v9_identity_check_rejects_legacy_training_config(self):
        with self.assertRaisesRegex(ValueError, "不符合V9"):
            validate_true_subslot_v9_config(MAPPOConfig())
        validate_true_subslot_v9_config(
            MAPPOConfig(
                subslot_context_enabled=True,
                subslot_critic_enabled=True,
                subslot_credit_weight=0.0,
                intent_sharing_enabled=True,
                intent_sharing_version=2,
            )
        )

    def test_range_binned_discovery_uses_300_to_1000_metre_bands(self):
        metrics = summarize_range_binned_discovery(
            target_ids=[10, 11, 12, 13],
            target_ranges_m=[400.0, 650.0, 900.0, float("nan")],
            cumulative_discovered_ids=[
                {10},
                {10, 11},
                {10, 11, 12},
            ],
        )

        self.assertEqual(metrics["range_300_600_target_count"], 1)
        self.assertEqual(metrics["range_600_800_target_count"], 1)
        self.assertEqual(metrics["range_800_1000_target_count"], 1)
        self.assertAlmostEqual(
            metrics["range_300_600_discovery_auc"], 1.0
        )
        self.assertAlmostEqual(
            metrics["range_600_800_discovery_auc"], 2.0 / 3.0
        )
        self.assertAlmostEqual(
            metrics["range_800_1000_discovery_auc"], 1.0 / 3.0
        )
        self.assertEqual(
            metrics["range_800_1000_final_detection_rate"], 1.0
        )

    def test_seed_list_is_parsed_and_validated(self):
        self.assertEqual(parse_seeds("11, 12,13"), [11, 12, 13])
        with self.assertRaisesRegex(ValueError, "至少"):
            parse_seeds(" , ")
        with self.assertRaisesRegex(ValueError, "重复"):
            parse_seeds("11,12,11")

    def test_policy_list_is_parsed_and_validated(self):
        self.assertEqual(
            parse_policies("mappo, random_without_replacement"),
            ["mappo", "random_without_replacement"],
        )
        with self.assertRaisesRegex(ValueError, "未知"):
            parse_policies("mappo,oracle")
        with self.assertRaisesRegex(ValueError, "重复"):
            parse_policies("mappo,mappo")
        self.assertEqual(
            parse_policies(
                "mappo_suspicious_measured,mappo_suspicious_zero"
            ),
            ["mappo_suspicious_measured", "mappo_suspicious_zero"],
        )

    def test_summary_reports_mean_std_delta_and_paired_win_rate(self):
        records = [
            {
                "seed": 1,
                "policies": {
                    "mappo": {
                        "conditional_discovery_auc": 0.8,
                        "inter_bs_pd_loss_tail_mean": 0.03,
                    },
                    "random_without_replacement": {
                        "conditional_discovery_auc": 0.7,
                        "inter_bs_pd_loss_tail_mean": 0.05,
                    },
                },
            },
            {
                "seed": 2,
                "policies": {
                    "mappo": {
                        "conditional_discovery_auc": 0.6,
                        "inter_bs_pd_loss_tail_mean": 0.06,
                    },
                    "random_without_replacement": {
                        "conditional_discovery_auc": 0.65,
                        "inter_bs_pd_loss_tail_mean": 0.04,
                    },
                },
            },
        ]

        summary = summarize_multiseed_results(records)

        self.assertAlmostEqual(
            summary["policies"]["mappo"]["conditional_discovery_auc_mean"],
            0.7,
        )
        self.assertAlmostEqual(
            summary["policies"]["mappo"][
                "conditional_discovery_auc_std"
            ],
            0.1,
        )
        self.assertAlmostEqual(
            summary["mappo_vs_random"]["conditional_auc_mean_delta"],
            0.025,
        )
        self.assertEqual(
            summary["mappo_vs_random"]["conditional_auc_win_rate"],
            0.5,
        )
        self.assertAlmostEqual(
            summary["mappo_vs_random"][
                "inter_bs_pd_loss_tail_mean_delta"
            ],
            0.0,
        )
        self.assertEqual(
            summary["mappo_vs_random"][
                "inter_bs_pd_loss_tail_avoidance_win_rate"
            ],
            0.5,
        )

    def test_summary_reports_measured_minus_zero_suspicious_ablation(self):
        records = [
            {
                "seed": 1,
                "policies": {
                    "mappo_suspicious_measured": {
                        "conditional_discovery_auc": 0.82,
                        "conditional_final_detection_rate": 0.99,
                        "raw_detection_count": 100.0,
                        "duplicate_detection_count": 20.0,
                    },
                    "mappo_suspicious_zero": {
                        "conditional_discovery_auc": 0.80,
                        "conditional_final_detection_rate": 0.98,
                        "raw_detection_count": 98.0,
                        "duplicate_detection_count": 18.0,
                    },
                },
            },
            {
                "seed": 2,
                "policies": {
                    "mappo_suspicious_measured": {
                        "conditional_discovery_auc": 0.75,
                        "conditional_final_detection_rate": 0.97,
                        "raw_detection_count": 90.0,
                        "duplicate_detection_count": 15.0,
                    },
                    "mappo_suspicious_zero": {
                        "conditional_discovery_auc": 0.76,
                        "conditional_final_detection_rate": 0.97,
                        "raw_detection_count": 91.0,
                        "duplicate_detection_count": 16.0,
                    },
                },
            },
        ]

        summary = summarize_multiseed_results(records)
        ablation = summary["suspicious_observation_ablation"]

        self.assertAlmostEqual(ablation["conditional_auc_mean_delta"], 0.005)
        self.assertEqual(ablation["conditional_auc_win_rate"], 0.5)
        self.assertAlmostEqual(
            ablation["conditional_auc_per_seed_delta"][0], 0.02
        )
        self.assertAlmostEqual(
            ablation["conditional_auc_per_seed_delta"][1], -0.01
        )
        self.assertAlmostEqual(
            ablation["conditional_final_detection_rate_mean_delta"],
            0.005,
        )
        self.assertAlmostEqual(ablation["raw_detection_count_mean_delta"], 0.5)
        self.assertAlmostEqual(
            ablation["duplicate_detection_count_mean_delta"],
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
