"""批量运行无先验 MAPPO 多 seed 信用权重消融。"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_ablation import (  # noqa: E402
    run_ablation_trial,
    summarize_ablation_trials,
)
from blind_search_environment import (  # noqa: E402
    BlindSearchConfig,
    BlindSearchEnvironment,
)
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
DEFAULT_OUTPUT_JSON = (
    ROOT
    / "outputs"
    / "blind_search"
    / "credit_ablation"
    / "latest.json"
)


def parse_integer_list(text: str) -> list[int]:
    """解析逗号分隔整数，并拒绝重复 seed。"""
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values or len(set(values)) != len(values):
        raise ValueError("scene seeds 必须是非空且不重复的整数列表")
    return values


def parse_credit_weights(text: str) -> list[tuple[float, float]]:
    """解析 ``局部:团队`` 权重列表。"""
    weights = []
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise ValueError("信用权重格式必须是 局部:团队")
        local_weight, team_weight = map(float, parts)
        if (
            local_weight < 0.0
            or team_weight < 0.0
            or local_weight + team_weight <= 0.0
        ):
            raise ValueError("信用权重必须非负且总和大于零")
        weights.append((local_weight, team_weight))
    if not weights:
        raise ValueError("至少需要一组信用权重")
    return weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行无位置先验 MAPPO 多 seed 信用权重消融"
    )
    parser.add_argument(
        "--feedback-mode",
        choices=("smoke", "physical"),
        default="physical",
    )
    parser.add_argument(
        "--scene-seeds",
        default="20260731,20260733,20260735",
    )
    parser.add_argument(
        "--credit-weights",
        default="0:1,0.5:0.5,1:0",
    )
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--evaluation-slots", type=int, default=16)
    parser.add_argument("--initial-targets", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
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
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    """解析计算设备，并拒绝不可用的显式 CUDA 请求。"""
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 未启用 CUDA")
    return requested


def save_json(path: Path, payload: dict) -> None:
    """原子保存消融原始试验和汇总。"""
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, resolved)


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations 必须大于零")
    scene_seeds = parse_integer_list(args.scene_seeds)
    credit_weights = parse_credit_weights(args.credit_weights)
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

    print("=" * 88)
    print("无位置先验 MAPPO 多 seed 信用权重消融")
    print(
        f"训练 seeds：{scene_seeds}，测试 seed=训练 seed+1，"
        f"权重：{credit_weights}"
    )
    print(
        f"目标数：{args.initial_targets}，"
        f"早期评价时隙：{args.evaluation_slots}，"
        f"每组更新：{args.iterations}"
    )
    print("=" * 88)

    trials = []
    for local_weight, team_weight in credit_weights:
        configuration = (
            f"local={local_weight:.2f},team={team_weight:.2f}"
        )
        for train_seed in scene_seeds:
            test_seed = train_seed + 1
            trainer = BlindSearchMAPPOTrainer(
                environment_config=config,
                training_config=MAPPOConfig(
                    actor_hidden_dim=args.hidden_dim,
                    critic_hidden_dim=args.hidden_dim,
                    ppo_epochs=args.ppo_epochs,
                    minibatch_size=args.minibatch_size,
                    entropy_coefficient=args.entropy_coefficient,
                    local_advantage_weight=local_weight,
                    team_advantage_weight=team_weight,
                    device=policy_device,
                ),
                seed=train_seed,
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
            trial = run_ablation_trial(
                configuration=configuration,
                trainer=trainer,
                environment_factory=build_environment,
                train_seed=train_seed,
                test_seed=test_seed,
                evaluation_slots=args.evaluation_slots,
                iterations=args.iterations,
            )
            trials.append(trial)
            print(
                f"{configuration} seed={train_seed}/{test_seed}: "
                f"train={trial.train_before}→{trial.train_after}，"
                f"test={trial.test_before}→{trial.test_after}，"
                f"random_test={trial.test_random_baseline}"
            )

    summaries = summarize_ablation_trials(trials)
    print("-" * 88)
    print("配对汇总")
    for summary in summaries:
        print(
            f"{summary.configuration}: n={summary.trial_count}，"
            f"train_delta={summary.mean_train_delta:.3f}，"
            f"test_delta={summary.mean_test_delta:.3f}，"
            f"test-random={summary.mean_test_minus_random:.3f}，"
            f"test_improve_win={summary.test_improvement_win_rate:.3f}，"
            f"random_win={summary.random_baseline_win_rate:.3f}"
        )

    payload = {
        "feedback_mode": args.feedback_mode,
        "scene_seeds": scene_seeds,
        "test_seeds": [seed + 1 for seed in scene_seeds],
        "credit_weights": credit_weights,
        "iterations": args.iterations,
        "evaluation_slots": args.evaluation_slots,
        "initial_targets": args.initial_targets,
        "entropy_coefficient": args.entropy_coefficient,
        "trials": [asdict(trial) for trial in trials],
        "summaries": [asdict(summary) for summary in summaries],
    }
    save_json(args.output_json, payload)
    print(f"JSON：{args.output_json.resolve()}")


if __name__ == "__main__":
    main()
