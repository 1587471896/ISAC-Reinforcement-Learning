"""无先验盲搜索正式训练配置的回归测试。"""

import sys
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_training_profiles import (  # noqa: E402
    TrainingRunLog,
    load_training_profile,
)


class BlindSearchTrainingProfileTests(unittest.TestCase):
    def test_debug_and_formal_profiles_define_distinct_training_scales(self):
        debug = load_training_profile(
            ROOT / "configs" / "blind_search" / "training_debug_32_v1.json"
        )
        formal = load_training_profile(
            ROOT / "configs" / "blind_search" / "training_formal_608_v1.json"
        )

        self.assertEqual(debug.initial_target_count, 32)
        self.assertEqual(formal.initial_target_count, 608)
        self.assertEqual(debug.feedback_mode, "physical")
        self.assertEqual(formal.feedback_mode, "physical")
        self.assertLess(debug.scenes, formal.scenes)
        self.assertEqual(debug.slots_per_validation, 16)
        self.assertEqual(formal.slots_per_validation, 64)
        self.assertGreaterEqual(len(debug.validation_seeds), 5)
        self.assertTrue(debug.assumptions)
        self.assertTrue(formal.assumptions)

    def test_training_log_appends_recoverable_json_records(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "metrics.jsonl"
            log = TrainingRunLog(path)

            log.append({"record_type": "window", "scene": 1, "reward": 0.25})
            log.append(
                {"record_type": "validation", "scene": 1, "score": 0.5}
            )
            log.append(
                {"record_type": "validation", "scene": 2, "score": 0.4}
            )

            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            best_score = log.best_validation_score()
        self.assertEqual(
            [record["record_type"] for record in records],
            ["window", "validation", "validation"],
        )
        self.assertEqual(records[1]["score"], 0.5)
        self.assertEqual(best_score, 0.5)


if __name__ == "__main__":
    unittest.main()
