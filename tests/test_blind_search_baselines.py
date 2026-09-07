"""无位置先验公平扫描基线的行为测试。"""

from pathlib import Path
import sys
import unittest

import numpy as np


RL_DIR = Path(__file__).resolve().parents[1] / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_baselines import (  # noqa: E402
    RandomWithoutReplacementPolicy,
    StaggeredRoundRobinPolicy,
    SequentialRoundRobinPolicy,
)


class BlindSearchBaselineTests(unittest.TestCase):
    """基线只能读取 Actor 可用观测和无真值动作 mask。"""

    def test_sequential_round_robin_visits_beams_in_order(self):
        policy = SequentialRoundRobinPolicy(
            num_agents=19,
            action_count=149,
        )
        policy.reset(seed=31)
        observations = np.zeros((19, 901), dtype=np.float32)
        masks = np.ones((19, 149), dtype=bool)

        sequence = [
            policy.act(observations, masks)
            for _ in range(4)
        ]

        for slot, actions in enumerate(sequence):
            np.testing.assert_array_equal(
                actions,
                np.full(19, slot, dtype=np.int64),
            )

    def test_staggered_round_robin_offsets_base_stations(self):
        policy = StaggeredRoundRobinPolicy(
            num_agents=19,
            action_count=149,
            offset_stride=8,
        )
        policy.reset(seed=32)
        observations = np.zeros((19, 901), dtype=np.float32)
        masks = np.ones((19, 149), dtype=bool)

        first = policy.act(observations, masks)
        second = policy.act(observations, masks)

        expected_first = (np.arange(19) * 8) % 149
        np.testing.assert_array_equal(first, expected_first)
        np.testing.assert_array_equal(second, (expected_first + 1) % 149)

    def test_random_without_replacement_covers_all_beams_reproducibly(self):
        observations = np.zeros((19, 901), dtype=np.float32)
        masks = np.ones((19, 149), dtype=bool)

        def collect(seed):
            policy = RandomWithoutReplacementPolicy(
                num_agents=19,
                action_count=149,
            )
            policy.reset(seed=seed)
            return np.stack(
                [
                    policy.act(observations, masks)
                    for _ in range(149)
                ]
            )

        first = collect(seed=33)
        repeated = collect(seed=33)

        np.testing.assert_array_equal(first, repeated)
        for agent in range(19):
            np.testing.assert_array_equal(
                np.sort(first[:, agent]),
                np.arange(149),
            )


if __name__ == "__main__":
    unittest.main()
