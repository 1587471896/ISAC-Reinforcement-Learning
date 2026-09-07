"""评价器必须完整恢复V3干扰奖励配置。"""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))
sys.path.insert(0, str(ROOT / "scripts"))

from document_search_environment import DocumentSearchConfig  # noqa: E402
from evaluate_document_search_multiseed import (  # noqa: E402
    restore_checkpoint_interference_config,
)
from document_search_evaluation import (  # noqa: E402
    restore_checkpoint_environment_config,
)


class SharedInterferenceEvaluatorConfigTests(unittest.TestCase):
    def test_v9_moving_environment_fields_are_restored_together(self):
        restored = restore_checkpoint_environment_config(
            {
                "bandwidth_hz": 400e6,
                "static_target_positions": False,
                "preserve_moving_targets_outside_surveillance": True,
                "inter_cycle_tracking_interval_s": 0.020,
                "clear_oracle_tracks_each_cycle": False,
                "smooth_interference_penalty_enabled": True,
                "shared_subslot_interference_penalty_enabled": True,
                "shared_subslot_team_weight": 0.5,
            }
        )
        self.assertEqual(restored.bandwidth_hz, 400e6)
        self.assertFalse(restored.static_target_positions)
        self.assertTrue(restored.preserve_moving_targets_outside_surveillance)
        self.assertEqual(restored.inter_cycle_tracking_interval_s, 0.020)
        self.assertFalse(restored.clear_oracle_tracks_each_cycle)
        self.assertTrue(restored.shared_subslot_interference_penalty_enabled)

    def test_v3_reward_flags_are_restored_from_checkpoint(self):
        restored = restore_checkpoint_interference_config(
            DocumentSearchConfig.fixed_1095_debug(),
            {
                "smooth_interference_penalty_enabled": True,
                "shared_subslot_interference_penalty_enabled": True,
                "inter_bs_smooth_penalty_scale_db": 0.42,
                "static_target_positions": False,
                "preserve_moving_targets_outside_surveillance": True,
                "clear_oracle_tracks_each_cycle": False,
            },
        )
        self.assertTrue(restored.smooth_interference_penalty_enabled)
        self.assertTrue(restored.shared_subslot_interference_penalty_enabled)
        self.assertAlmostEqual(restored.inter_bs_smooth_penalty_scale_db, 0.42)
        self.assertFalse(restored.static_target_positions)
        self.assertTrue(
            restored.preserve_moving_targets_outside_surveillance
        )
        self.assertFalse(restored.clear_oracle_tracks_each_cycle)

    def test_legacy_checkpoint_keeps_legacy_defaults(self):
        restored = restore_checkpoint_interference_config(
            DocumentSearchConfig.fixed_1095_debug(),
            {},
        )
        self.assertFalse(restored.smooth_interference_penalty_enabled)
        self.assertFalse(restored.shared_subslot_interference_penalty_enabled)
        self.assertAlmostEqual(restored.inter_bs_smooth_penalty_scale_db, 0.35)
        self.assertTrue(restored.static_target_positions)
        self.assertFalse(
            restored.preserve_moving_targets_outside_surveillance
        )
        self.assertTrue(restored.clear_oracle_tracks_each_cycle)


if __name__ == "__main__":
    unittest.main()
