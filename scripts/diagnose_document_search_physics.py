"""诊断文档式分组搜索中过高的首组目标发现率。"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rl"))

from blind_search_physical_profiles import load_physical_profile  # noqa: E402
from blind_search_physics import RangeDopplerLinkParameters  # noqa: E402
from document_search_environment import (  # noqa: E402
    DocumentSearchConfig,
    DocumentSearchEnvironment,
)
from document_search_physics import (  # noqa: E402
    DocumentSearchPhysicalFeedback,
    summarize_group_diagnostics,
)


DEFAULT_PROFILE = (
    ROOT / "configs" / "document_search" / "reference_400mhz_v1.json"
)
DEFAULT_PATTERN = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)
DEFAULT_OUTPUT = (
    ROOT
    / "outputs"
    / "document_search"
    / "physical_diagnosis_20260811.json"
)
CASE_NAMES = (
    "reference",
    "power_100w",
    "power_1w",
    "rcs_1e-3",
    "rcs_1e-4",
    "noise_x32",
    "noise_x800",
    "noise_x25600",
)


def build_parameter_cases(
    reference: RangeDopplerLinkParameters,
) -> dict[str, RangeDopplerLinkParameters]:
    """构造一次只改变一个链路预算量的显式诊断配置。"""
    return {
        "reference": reference,
        "power_100w": replace(reference, transmit_power_w=100.0),
        "power_1w": replace(reference, transmit_power_w=1.0),
        "rcs_1e-3": replace(reference, radar_cross_section_m2=1.0e-3),
        "rcs_1e-4": replace(reference, radar_cross_section_m2=1.0e-4),
        "noise_x32": replace(
            reference,
            noise_power_w=reference.noise_power_w * 32.0,
        ),
        "noise_x800": replace(
            reference,
            noise_power_w=reference.noise_power_w * 800.0,
        ),
        "noise_x25600": replace(
            reference,
            noise_power_w=reference.noise_power_w * 25_600.0,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="输出首组8波束的方向图、SINR、Pd和链路预算单变量诊断"
    )
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--initial-targets", type=int, default=608)
    parser.add_argument(
        "--detection-mode",
        choices=("unique-responsibility", "multi-station-fusion"),
        default="unique-responsibility",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--beams", default="0,1,2,3,4,5,6,7")
    parser.add_argument(
        "--cases",
        default=",".join(CASE_NAMES),
    )
    parser.add_argument("--physical-profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--element-pattern", type=Path, default=DEFAULT_PATTERN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    args = parse_args()
    config = DocumentSearchConfig(
        initial_target_count=args.initial_targets,
        detection_mode=args.detection_mode,
    )
    beams = np.asarray(
        [int(value.strip()) for value in args.beams.split(",")],
        dtype=np.int64,
    )
    if beams.shape != (config.beams_per_group,):
        raise ValueError(f"--beams 必须恰好提供 {config.beams_per_group} 个波束")
    if len(np.unique(beams)) != len(beams):
        raise ValueError("--beams 在同一组内不能重复")
    if np.any((beams < 0) | (beams >= config.action_count)):
        raise ValueError("--beams 包含无效波束编号")

    profile = load_physical_profile(args.physical_profile, config)
    all_cases = build_parameter_cases(profile.link_parameters)
    requested_cases = [value.strip() for value in args.cases.split(",")]
    unknown = sorted(set(requested_cases) - set(all_cases))
    if unknown:
        raise ValueError(f"未知诊断配置: {unknown}")
    device = _resolve_device(args.device)
    actions = np.tile(beams, (config.num_base_stations, 1))
    case_results = {}

    # 每个消融都重建相同 seed 的场景、硬件、相位噪声和检测随机流。
    for name in requested_cases:
        parameters = all_cases[name]
        feedback = DocumentSearchPhysicalFeedback(
            config=config,
            pattern_path=args.element_pattern,
            parameters=parameters,
            device=device,
            collect_diagnostics=True,
        )
        environment = DocumentSearchEnvironment(
            config,
            feedback_provider=feedback,
        )
        environment.reset(seed=args.seed)
        started = time.perf_counter()
        _, _, _, _, info = environment.step(actions)
        elapsed_s = time.perf_counter() - started
        case_results[name] = {
            "parameters": asdict(parameters),
            "elapsed_s": elapsed_s,
            "sampled_unique_detected_target_count": int(
                info["group_unique_detected_target_count"]
            ),
            "sampled_raw_detection_count": float(
                info["group_raw_detection_count"]
            ),
            "sampled_duplicate_detection_count": float(
                info["group_duplicate_detection_count"]
            ),
            "diagnostics": summarize_group_diagnostics(
                feedback.last_group_diagnostics()
            ),
        }
        print(
            f"{name}: unique={case_results[name]['sampled_unique_detected_target_count']} "
            f"raw={case_results[name]['sampled_raw_detection_count']:.0f} "
            f"elapsed={elapsed_s:.3f}s"
        )

    processing_gain = (
        config.bandwidth_hz
        * config.pulse_width_s
        * config.coherent_pulses
    )
    report = {
        "purpose": "文档式19站分组搜索首组发现率物理诊断，不是训练结果",
        "seed": args.seed,
        "device": device,
        "detection_mode": args.detection_mode,
        "initial_target_count": args.initial_targets,
        "selected_beams": beams.tolist(),
        "profile_id": profile.profile_id,
        "profile_status": profile.status,
        "profile_assumptions": profile.assumptions,
        "derived_reference_budget": {
            "array_port_power_w": profile.effective_transmit_power_w,
            "transmit_array_peak_gain_db": (
                profile.transmit_array_peak_gain_db
            ),
            "max_eirp_dbm": profile.max_eirp_dbm,
            "receiver_noise_power_in_band_w": (
                profile.receiver_noise_power_in_band_w
            ),
            "processing_gain": processing_gain,
            "noise_power_after_processing_w": (
                profile.link_parameters.noise_power_w
            ),
        },
        "cases": case_results,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"诊断报告: {output}")


if __name__ == "__main__":
    main()
