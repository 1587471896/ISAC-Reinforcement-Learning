"""文档搜索物理诊断入口的参数消融测试。"""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "rl"))

from blind_search_physics import (  # noqa: E402
    RangeDopplerLinkParameters,
    RangeDopplerParameters,
)
from diagnose_document_search_physics import build_parameter_cases  # noqa: E402


class DiagnoseDocumentSearchPhysicsCliTests(unittest.TestCase):
    def test_parameter_cases_change_one_link_budget_term_at_a_time(self):
        reference = RangeDopplerLinkParameters(
            transmit_power_w=1.0e4,
            radar_cross_section_m2=0.01,
            noise_power_w=2.0e-15,
            range_doppler=RangeDopplerParameters(
                chirp_duration_s=2.0e-6,
                fast_time_samples=256,
            ),
            self_path_extra_loss=1.0,
            direct_path_extra_loss=1.0,
            bistatic_path_extra_loss=1.0,
            iot_floor_db=-200.0,
        )

        cases = build_parameter_cases(reference)

        self.assertEqual(cases["reference"], reference)
        self.assertEqual(cases["power_100w"].transmit_power_w, 100.0)
        self.assertEqual(cases["power_100w"].radar_cross_section_m2, 0.01)
        self.assertEqual(cases["rcs_1e-3"].radar_cross_section_m2, 1.0e-3)
        self.assertEqual(cases["rcs_1e-3"].transmit_power_w, 1.0e4)
        self.assertEqual(cases["noise_x32"].noise_power_w, 6.4e-14)


if __name__ == "__main__":
    unittest.main()
