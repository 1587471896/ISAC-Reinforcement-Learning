"""文档式分组搜索公平基线的行为测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from document_search_baselines import (  # noqa: E402
    RandomWithoutReplacementDocumentSearchPolicy,
    StaggeredRoundRobinDocumentSearchPolicy,
)
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)


class DocumentSearchBaselineTests(unittest.TestCase):
    def test_staggered_round_robin_offsets_stations_and_covers_all_beams(self):
        config = DocumentSearchConfig(initial_target_count=1)
        environment = DocumentSearchEnvironment(config)
        environment.reset(seed=20260807)
        policy = StaggeredRoundRobinDocumentSearchPolicy(
            action_count=config.action_count,
            station_count=config.num_base_stations,
        )
        groups = []
        for _ in range(config.slots_per_window):
            actions = policy.act_group(environment.action_masks())
            groups.append(actions.copy())
            environment.step(actions)
        groups = np.asarray(groups)

        self.assertEqual(
            len(np.unique(groups[0, :, 0])),
            config.num_base_stations,
        )
        for station in range(config.num_base_stations):
            selected = groups[:, station, :].reshape(-1)
            selected = selected[selected >= 0]
            self.assertEqual(len(np.unique(selected)), config.action_count)

    def test_random_without_replacement_is_seeded_and_covers_all_beams(self):
        config = DocumentSearchConfig(initial_target_count=1)

        def sample(seed: int) -> np.ndarray:
            environment = DocumentSearchEnvironment(config)
            environment.reset(seed=20260807)
            policy = RandomWithoutReplacementDocumentSearchPolicy(seed=seed)
            groups = []
            for _ in range(config.slots_per_window):
                actions = policy.act_group(environment.action_masks())
                groups.append(actions.copy())
                environment.step(actions)
            return np.asarray(groups)

        first = sample(17)
        second = sample(17)
        third = sample(18)

        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))
        for station in range(config.num_base_stations):
            selected = first[:, station, :].reshape(-1)
            selected = selected[selected >= 0]
            self.assertEqual(len(selected), config.action_count)
            self.assertEqual(len(np.unique(selected)), config.action_count)


if __name__ == "__main__":
    unittest.main()
