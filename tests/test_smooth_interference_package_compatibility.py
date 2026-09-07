"""更新包与当前训练、评价入口的兼容性回归测试。"""

import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))


class SmoothInterferencePackageCompatibilityTests(unittest.TestCase):
    def test_evaluation_imports_current_subslot_actor_helper(self):
        import document_search_evaluation  # noqa: F401
        from document_search_mappo import build_subslot_actor_observations

        self.assertTrue(callable(build_subslot_actor_observations))

    def test_training_entry_imports_without_starting_training(self):
        script = ROOT / "scripts" / "train_document_search_mappo.py"
        spec = importlib.util.spec_from_file_location("training_entry_smoke", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
