import sys
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_environment import BlindSearchConfig  # noqa: E402
from blind_search_physical_profiles import (  # noqa: E402
    build_physical_environment,
    load_physical_profile,
)


PROFILE_PATH = (
    ROOT
    / "configs"
    / "blind_search"
    / "reference_20mhz_v1.json"
)
PATTERN_PATH = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)


class BlindSearchPhysicalProfileTests(unittest.TestCase):
    def test_reference_profile_exposes_effective_power_and_noise_budget(self):
        config = BlindSearchConfig()

        profile = load_physical_profile(PROFILE_PATH, config)

        self.assertEqual(profile.profile_id, "reference-20MHz-v1")
        self.assertEqual(profile.status, "experimental-reference")
        self.assertAlmostEqual(profile.effective_transmit_power_w, 1e4)
        self.assertAlmostEqual(
            profile.link_parameters.transmit_power_w,
            profile.effective_transmit_power_w,
        )
        expected_receiver_noise_w = 10 ** (
            (
                -105.0
                + 10.0 * __import__("math").log10(20.0)
                - 30.0
            )
            / 10.0
        )
        expected_after_filter_w = expected_receiver_noise_w / (
            config.bandwidth_hz
            * 2e-6
            * config.coherent_pulses
        )
        self.assertAlmostEqual(
            profile.link_parameters.noise_power_w,
            expected_after_filter_w,
        )
        self.assertIn("transmit_power_interpretation", profile.assumptions)
        self.assertIn("rectangular_window", profile.assumptions)

    def test_profile_rejects_system_parameters_that_differ_from_environment(self):
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        data["system"]["bandwidth_hz"] = 400e6
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid.json"
            invalid_path.write_text(
                json.dumps(data, ensure_ascii=False),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "bandwidth_hz"):
                load_physical_profile(invalid_path, BlindSearchConfig())

    def test_profile_builds_environment_that_produces_physical_feedback(self):
        config = BlindSearchConfig(initial_target_count=1)
        environment, profile = build_physical_environment(
            config=config,
            profile_path=PROFILE_PATH,
            pattern_path=PATTERN_PATH,
            device="cpu",
        )
        environment.reset(
            seed=71,
            options={
                "target_positions_m": np.array([[100.0, 0.0, 25.0]]),
                "target_velocities_mps": np.zeros((1, 3)),
            },
        )

        observation, _, _, _, _ = environment.step(
            np.zeros(config.num_base_stations, dtype=np.int64)
        )

        self.assertEqual(profile.profile_id, "reference-20MHz-v1")
        self.assertTrue(np.all(np.isfinite(observation)))
        self.assertTrue(
            np.any(
                observation[
                    :,
                    environment.observation_layout["iot_db"],
                ]
                != 0.0
            )
        )


if __name__ == "__main__":
    unittest.main()
