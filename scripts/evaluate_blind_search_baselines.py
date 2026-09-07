"""在相同场景种子上配对评价三种无位置先验扫描基线。"""

import argparse
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_baselines import (  # noqa: E402
    RandomWithoutReplacementPolicy,
    SequentialRoundRobinPolicy,
    StaggeredRoundRobinPolicy,
)
from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
)
from blind_search_evaluation import evaluate_policy  # noqa: E402
from blind_search_physical_profiles import (  # noqa: E402
    build_physical_environment,
)


DEFAULT_PHYSICAL_PROFILE = (
    ROOT / "configs" / "blind_search" / "reference_20mhz_v1.json"
)
DEFAULT_ELEMENT_PATTERN = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用相同场景种子配对评价三种无先验扫描基线"
    )
    parser.add_argument(
        "--feedback-mode",
        choices=("smoke", "physical"),
        default="physical",
        help="physical 启用完整距离—多普勒反馈",
    )
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--slots", type=int, default=64)
    parser.add_argument("--initial-targets", type=int, default=8)
    parser.add_argument(
        "--physics-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--physical-profile",
        type=Path,
        default=DEFAULT_PHYSICAL_PROFILE,
    )
    parser.add_argument(
        "--element-pattern",
        type=Path,
        default=DEFAULT_ELEMENT_PATTERN,
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    """解析物理计算设备，并在请求不可用 CUDA 时明确失败。"""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 未启用 CUDA")
    return requested


def main() -> None:
    args = parse_args()
    config = BlindSearchConfig(initial_target_count=args.initial_targets)
    physics_device = resolve_device(args.physics_device)
    policies = {
        "random-without-replacement": RandomWithoutReplacementPolicy(
            config.num_base_stations,
            config.action_count,
        ),
        "sequential-round-robin": SequentialRoundRobinPolicy(
            config.num_base_stations,
            config.action_count,
        ),
        "staggered-round-robin": StaggeredRoundRobinPolicy(
            config.num_base_stations,
            config.action_count,
        ),
    }

    print("=" * 88)
    print("19 站无位置先验扫描基线配对评价")
    print(f"配对场景种子：{args.seed}")
    print(f"反馈模式：{args.feedback_mode}")
    print(f"目标数：{args.initial_targets}，评价时隙：{args.slots}")
    if args.feedback_mode == "physical":
        print(f"物理计算设备：{physics_device}")
    print("=" * 88)

    for name, policy in policies.items():
        if args.feedback_mode == "physical":
            environment, _ = build_physical_environment(
                config=config,
                profile_path=args.physical_profile,
                pattern_path=args.element_pattern,
                device=physics_device,
            )
        else:
            environment = BlindSearchEnvironment(config)
        report = evaluate_policy(
            environment=environment,
            policy=policy,
            seed=args.seed,
            slots=args.slots,
        )
        action = report.action
        observable = report.observable
        print(
            f"{name}: "
            f"coverage={action.beam_coverage_rate:.4f}, "
            f"repeat={action.immediate_repeat_rate:.4f}, "
            f"max_share={action.max_beam_share:.4f}, "
            f"entropy={action.action_entropy:.4f}, "
            f"detections={observable.total_detection_count}, "
            f"new={observable.total_new_detection_count}, "
            f"measured_sinr_p05={observable.measured_sinr_p05_db:.3f}, "
            f"iot_p95={observable.iot_p95_db:.3f}"
        )
        if report.privileged is not None:
            privileged = report.privileged
            print(
                "  特权审计："
                f"target_sinr_min={privileged.target_sinr_min_db:.3f}, "
                f"target_sinr_p05={privileged.target_sinr_p05_db:.3f}, "
                f"cycle_detection="
                f"{privileged.mean_cycle_detection_rate:.4f}, "
                f"handover={privileged.responsibility_switch_count}"
            )


if __name__ == "__main__":
    main()
