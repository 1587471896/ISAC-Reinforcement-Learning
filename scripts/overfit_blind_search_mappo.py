"""在固定少目标场景的首个 64 时隙窗口上验证 MAPPO 可学习性。"""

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
from blind_search_mappo import (  # noqa: E402
    BlindSearchMAPPOTrainer,
    MAPPOConfig,
)
from blind_search_physical_profiles import (  # noqa: E402
    build_physical_environment,
)
from blind_search_rewards import (  # noqa: E402
    load_observable_reward_profile,
)


DEFAULT_PHYSICAL_PROFILE = (
    ROOT / "configs" / "blind_search" / "reference_20mhz_v1.json"
)
DEFAULT_REWARD_PROFILE = (
    ROOT / "configs" / "blind_search" / "reward_observable_v2.json"
)
DEFAULT_ELEMENT_PATTERN = (
    ROOT
    / "Main_20260727_range_only_20MHz_reference_package"
    / "codebook_generation"
    / "单天线方向图原始数据.xlsx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="在固定少目标首窗口上过拟合并与无先验基线配对评价"
    )
    parser.add_argument(
        "--feedback-mode",
        choices=("smoke", "physical"),
        default="physical",
    )
    parser.add_argument("--scene-seed", type=int, default=20260731)
    parser.add_argument(
        "--test-seed",
        type=int,
        default=None,
        help="独立测试场景种子；默认使用训练场景种子加一",
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--evaluation-slots", type=int, default=64)
    parser.add_argument("--initial-targets", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument(
        "--entropy-coefficient",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--local-advantage-weight",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--team-advantage-weight",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--physics-device",
        choices=("auto", "cpu", "cuda"),
        default="cuda",
    )
    parser.add_argument(
        "--physical-profile",
        type=Path,
        default=DEFAULT_PHYSICAL_PROFILE,
    )
    parser.add_argument(
        "--reward-profile",
        type=Path,
        default=DEFAULT_REWARD_PROFILE,
    )
    parser.add_argument(
        "--element-pattern",
        type=Path,
        default=DEFAULT_ELEMENT_PATTERN,
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    """解析 CUDA 设备，并在用户明确请求但不可用时快速失败。"""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 未启用 CUDA")
    return requested


def print_report(name: str, report) -> None:
    """用同一组独立指标打印一个策略的配对评价结果。"""
    privileged = report.privileged
    cycle_detection = (
        privileged.mean_cycle_detection_rate
        if privileged is not None
        else float("nan")
    )
    distribution = report.policy_distribution
    policy_entropy = (
        distribution.mean_entropy
        if distribution is not None
        else float("nan")
    )
    top_probability = (
        distribution.mean_top_action_probability
        if distribution is not None
        else float("nan")
    )
    top_margin = (
        distribution.mean_top_two_margin
        if distribution is not None
        else float("nan")
    )
    print(
        f"{name}: "
        f"coverage={report.action.beam_coverage_rate:.4f}, "
        f"repeat={report.action.immediate_repeat_rate:.4f}, "
        f"逐站波束={report.action.mean_unique_beams_per_agent:.2f}, "
        f"策略熵={policy_entropy:.4f}, "
        f"top1={top_probability:.5f}, "
        f"top_gap={top_margin:.6f}, "
        f"new={report.observable.total_new_detection_count}, "
        f"measured_sinr_p05="
        f"{report.observable.measured_sinr_p05_db:.3f}, "
        f"iot_p95={report.observable.iot_p95_db:.3f}, "
        f"cycle_detection={cycle_detection:.4f}"
    )


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations 必须大于零")
    test_seed = (
        args.scene_seed + 1
        if args.test_seed is None
        else args.test_seed
    )
    if test_seed == args.scene_seed:
        raise ValueError("--test-seed 必须与 --scene-seed 不同")
    config = BlindSearchConfig(initial_target_count=args.initial_targets)
    policy_device = resolve_device(args.device)
    physics_device = (
        resolve_device(args.physics_device)
        if args.feedback_mode == "physical"
        else "未启用"
    )
    reward_profile = (
        load_observable_reward_profile(args.reward_profile)
        if args.feedback_mode == "physical"
        else None
    )

    def build_environment():
        if args.feedback_mode == "physical":
            environment, _ = build_physical_environment(
                config=config,
                profile_path=args.physical_profile,
                pattern_path=args.element_pattern,
                device=physics_device,
            )
            return environment
        return BlindSearchEnvironment(config)

    trainer = BlindSearchMAPPOTrainer(
        environment_config=config,
        training_config=MAPPOConfig(
            actor_hidden_dim=args.hidden_dim,
            critic_hidden_dim=args.hidden_dim,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
            entropy_coefficient=args.entropy_coefficient,
            local_advantage_weight=args.local_advantage_weight,
            team_advantage_weight=args.team_advantage_weight,
            device=policy_device,
        ),
        seed=args.scene_seed,
        environment=build_environment(),
        feedback_mode=(
            "physical-reference"
            if args.feedback_mode == "physical"
            else "smoke"
        ),
        observable_reward_config=(
            reward_profile.config
            if reward_profile is not None
            else None
        ),
    )
    greedy_actor_policy = trainer.evaluation_policy(deterministic=True)
    sampled_actor_policy = trainer.execution_policy()

    print("=" * 88)
    print("无位置先验 MAPPO 固定首窗口过拟合")
    print(
        f"训练场景种子：{args.scene_seed}，"
        f"独立测试种子：{test_seed}，"
        f"目标数：{args.initial_targets}，迭代：{args.iterations}"
    )
    print(
        f"反馈：{args.feedback_mode}，策略设备：{policy_device}，"
        f"物理设备：{physics_device}"
    )
    print(
        f"熵系数：{args.entropy_coefficient:.4f}，"
        f"信用权重：局部={args.local_advantage_weight:.2f}，"
        f"团队={args.team_advantage_weight:.2f}"
    )
    print("重放窗口：slot 0→64（truncated=True，不视为场景终止）")
    print("MAPPO 执行策略：固定种子可复现概率采样；argmax 仅作塌缩诊断")
    print("=" * 88)

    before = evaluate_policy(
        environment=build_environment(),
        policy=greedy_actor_policy,
        seed=args.scene_seed,
        slots=args.evaluation_slots,
    )
    print_report("训练前 MAPPO（argmax 诊断）", before)
    sampled_before = evaluate_policy(
        environment=build_environment(),
        policy=sampled_actor_policy,
        seed=args.scene_seed,
        slots=args.evaluation_slots,
    )
    print_report("训练前 MAPPO 执行策略（固定种子采样）", sampled_before)
    test_before = evaluate_policy(
        environment=build_environment(),
        policy=sampled_actor_policy,
        seed=test_seed,
        slots=args.evaluation_slots,
    )
    print_report("独立测试 MAPPO 执行策略（训练前）", test_before)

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
    for name, policy in policies.items():
        report = evaluate_policy(
            environment=build_environment(),
            policy=policy,
            seed=args.scene_seed,
            slots=args.evaluation_slots,
        )
        print_report(name, report)
    test_random_report = evaluate_policy(
        environment=build_environment(),
        policy=RandomWithoutReplacementPolicy(
            config.num_base_stations,
            config.action_count,
        ),
        seed=test_seed,
        slots=args.evaluation_slots,
    )
    print_report(
        "独立测试 random-without-replacement",
        test_random_report,
    )

    metrics = trainer.overfit_fixed_window(
        scene_seed=args.scene_seed,
        iterations=args.iterations,
    )
    first = metrics[0]
    last = metrics[-1]
    print(
        "训练："
        f"reward {first['mean_team_reward']:.6f}"
        f"→{last['mean_team_reward']:.6f}，"
        f"critic {first['critic_loss']:.6f}"
        f"→{last['critic_loss']:.6f}"
    )

    after = evaluate_policy(
        environment=build_environment(),
        policy=greedy_actor_policy,
        seed=args.scene_seed,
        slots=args.evaluation_slots,
    )
    print_report("训练后 MAPPO（argmax 诊断）", after)
    sampled_after = evaluate_policy(
        environment=build_environment(),
        policy=sampled_actor_policy,
        seed=args.scene_seed,
        slots=args.evaluation_slots,
    )
    print_report("训练后 MAPPO 执行策略（固定种子采样）", sampled_after)
    test_after = evaluate_policy(
        environment=build_environment(),
        policy=sampled_actor_policy,
        seed=test_seed,
        slots=args.evaluation_slots,
    )
    print_report("独立测试 MAPPO 执行策略（训练后）", test_after)


if __name__ == "__main__":
    main()
