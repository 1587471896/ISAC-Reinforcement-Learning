"""运行无位置先验盲搜索 MAPPO 快速或物理反馈训练。"""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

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
from blind_search_training_profiles import (  # noqa: E402
    TrainingRunLog,
    load_training_profile,
)
from blind_search_training_validation import (  # noqa: E402
    evaluate_paired_validation,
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
DEFAULT_REWARD_PROFILE = (
    ROOT / "configs" / "blind_search" / "reward_observable_v2.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "训练无位置先验盲搜索 MAPPO。当前奖励仅用于验证训练流程，"
            "不能作为正式物理实验结果。"
        )
    )
    parser.add_argument(
        "--training-profile",
        type=Path,
        default=None,
        help="显式训练任务 JSON；命令行参数可覆盖其中的值",
    )
    parser.add_argument("--scenes", type=int, default=None, help="训练场景总数")
    parser.add_argument("--seed", type=int, default=None, help="基础随机种子")
    parser.add_argument(
        "--feedback-mode",
        choices=("smoke", "physical"),
        default=None,
        help="smoke 使用快速流程反馈；physical 使用距离-多普勒物理反馈",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="训练设备；当前小型冒烟网络默认使用实测更快的 CPU",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Actor 和 Critic 隐藏层宽度",
    )
    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=None,
        help="每个 64 时隙窗口的 PPO 迭代轮数",
    )
    parser.add_argument(
        "--minibatch-size",
        type=int,
        default=None,
        help="PPO 小批量大小",
    )
    parser.add_argument(
        "--local-advantage-weight",
        type=float,
        default=None,
        help="逐基站局部 advantage 的混合权重",
    )
    parser.add_argument(
        "--team-advantage-weight",
        type=float,
        default=None,
        help="全队 advantage 的混合权重",
    )
    parser.add_argument(
        "--counterfactual-advantage-weight",
        type=float,
        default=None,
        help="COMA 风格反事实 advantage 的混合比例 β；0 表示关闭",
    )
    parser.add_argument(
        "--counterfactual-warmup-updates",
        type=int,
        default=None,
        help="反事实 Critic 只学习但不影响 Actor 的预热更新数",
    )
    parser.add_argument(
        "--counterfactual-ramp-updates",
        type=int,
        default=None,
        help="反事实有效 β 从 0 线性升至目标值的更新数",
    )
    parser.add_argument(
        "--initial-targets",
        type=int,
        default=None,
        help="A1 环境中的初始目标数量",
    )
    parser.add_argument(
        "--physical-profile",
        type=Path,
        default=DEFAULT_PHYSICAL_PROFILE,
        help="physical 模式的显式物理实验参数 JSON",
    )
    parser.add_argument(
        "--element-pattern",
        type=Path,
        default=DEFAULT_ELEMENT_PATTERN,
        help="实测单阵元方向图文件",
    )
    parser.add_argument(
        "--physics-device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help="距离-多普勒物理计算设备；auto 优先使用 CUDA",
    )
    parser.add_argument(
        "--reward-profile",
        type=Path,
        default=DEFAULT_REWARD_PROFILE,
        help="physical 模式的显式可观测奖励参数 JSON",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="场景边界训练断点",
    )
    parser.add_argument(
        "--best-checkpoint",
        type=Path,
        default=None,
        help="独立验证分数最高时保存的场景边界断点",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=None,
        help="逐窗口、逐验证的 JSONL 日志",
    )
    parser.add_argument(
        "--validation-interval-scenes",
        type=int,
        default=None,
        help="每隔多少个场景执行一次独立验证；0 表示关闭",
    )
    parser.add_argument(
        "--validation-seeds",
        type=int,
        nargs="+",
        default=None,
        help="不参与训练的独立验证随机种子",
    )
    parser.add_argument(
        "--validation-slots",
        type=int,
        default=None,
        help="每个独立验证场景运行的时隙数",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="存在断点时从下一个新场景继续",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training_profile = (
        load_training_profile(args.training_profile)
        if args.training_profile is not None
        else None
    )

    def configured(name: str, legacy_default):
        """命令行优先，其次训练配置，最后兼容旧入口默认值。"""
        value = getattr(args, name)
        if value is not None:
            return value
        if training_profile is not None:
            return getattr(training_profile, name)
        return legacy_default

    args.scenes = configured("scenes", 1)
    args.seed = configured("seed", 20260730)
    args.feedback_mode = configured("feedback_mode", "smoke")
    args.device = configured("device", "cpu")
    args.hidden_dim = configured("hidden_dim", 128)
    args.ppo_epochs = configured("ppo_epochs", 2)
    args.minibatch_size = configured("minibatch_size", 512)
    args.local_advantage_weight = configured(
        "local_advantage_weight",
        0.5,
    )
    args.team_advantage_weight = configured(
        "team_advantage_weight",
        0.5,
    )
    args.counterfactual_advantage_weight = configured(
        "counterfactual_advantage_weight",
        0.0,
    )
    args.counterfactual_warmup_updates = configured(
        "counterfactual_warmup_updates",
        8,
    )
    args.counterfactual_ramp_updates = configured(
        "counterfactual_ramp_updates",
        16,
    )
    args.initial_targets = (
        args.initial_targets
        if args.initial_targets is not None
        else (
            training_profile.initial_target_count
            if training_profile is not None
            else 608
        )
    )
    args.physics_device = configured("physics_device", "auto")
    validation_interval = (
        args.validation_interval_scenes
        if args.validation_interval_scenes is not None
        else (
            training_profile.validation_interval_scenes
            if training_profile is not None
            else 0
        )
    )
    validation_seeds = tuple(
        args.validation_seeds
        if args.validation_seeds is not None
        else (
            training_profile.validation_seeds
            if training_profile is not None
            else ()
        )
    )
    validation_slots = (
        args.validation_slots
        if args.validation_slots is not None
        else (
            training_profile.slots_per_validation
            if training_profile is not None
            else 16
        )
    )
    if validation_interval < 0:
        raise ValueError("独立验证间隔不能为负数")
    if validation_interval > 0 and not validation_seeds:
        raise ValueError("启用独立验证时至少需要一个验证 seed")

    environment_config = BlindSearchConfig(
        initial_target_count=args.initial_targets
    )
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        if args.counterfactual_advantage_weight > 0.0:
            default_run_name = (
                "mappo_physical_counterfactual_credit"
                if args.feedback_mode == "physical"
                else "mappo_smoke_counterfactual_credit"
            )
        else:
            default_run_name = (
                "mappo_physical_observable_v2_hybrid_credit"
                if args.feedback_mode == "physical"
                else "mappo_smoke_hybrid_credit"
            )
        run_name = (
            training_profile.profile_id
            if training_profile is not None
            else default_run_name
        )
        checkpoint_path = (
            ROOT
            / "outputs"
            / "blind_search"
            / run_name
            / "checkpoints"
            / "latest.pt"
        )
    best_checkpoint_path = (
        args.best_checkpoint
        if args.best_checkpoint is not None
        else checkpoint_path.with_name("best.pt")
    )
    log_path = (
        args.log_path
        if args.log_path is not None
        else checkpoint_path.parent.parent / "metrics.jsonl"
    )
    if args.scenes > 0 and args.resume and not checkpoint_path.is_file():
        raise RuntimeError(
            f"恢复断点不存在：{checkpoint_path.resolve()}\n"
            "请检查实验名称，或改为启动新的实验。"
        )
    if args.scenes > 0 and not args.resume:
        existing_artifacts = [
            path
            for path in (checkpoint_path, best_checkpoint_path, log_path)
            if path.exists()
        ]
        if existing_artifacts:
            details = "\n".join(str(path.resolve()) for path in existing_artifacts)
            raise RuntimeError(
                "实验文件已存在，不能用“新实验”覆盖或混写：\n"
                f"{details}\n"
                "请选择新的实验名称，或使用 --resume 继续训练。"
            )
    run_log = TrainingRunLog(log_path)

    environment = None
    physical_profile = None
    reward_profile = None
    physics_device = None
    if args.feedback_mode == "physical":
        physics_device = BlindSearchMAPPOTrainer._resolve_device(
            args.physics_device
        )
        environment, physical_profile = build_physical_environment(
            config=environment_config,
            profile_path=args.physical_profile,
            pattern_path=args.element_pattern,
            device=str(physics_device),
        )
        reward_profile = load_observable_reward_profile(
            args.reward_profile
        )

    training_config = MAPPOConfig(
        actor_hidden_dim=args.hidden_dim,
        critic_hidden_dim=args.hidden_dim,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        local_advantage_weight=args.local_advantage_weight,
        team_advantage_weight=args.team_advantage_weight,
        counterfactual_advantage_weight=(
            args.counterfactual_advantage_weight
        ),
        counterfactual_warmup_updates=(
            args.counterfactual_warmup_updates
        ),
        counterfactual_ramp_updates=args.counterfactual_ramp_updates,
        device=args.device,
    )
    trainer = BlindSearchMAPPOTrainer(
        environment_config=environment_config,
        training_config=training_config,
        seed=args.seed,
        environment=environment,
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

    completed_scenes = 0
    if args.resume and checkpoint_path.is_file():
        metadata = trainer.load_checkpoint(checkpoint_path)
        completed_scenes = metadata["completed_scenes"]
        print(
            f"已恢复断点：完成 {completed_scenes} 个场景，"
            f"累计更新 {metadata['update_count']} 次"
        )

    run_log.append(
        {
            "record_type": "run_start",
            "resume": bool(args.resume),
            "completed_scenes": completed_scenes,
            "training_profile": (
                asdict(training_profile)
                if training_profile is not None
                else None
            ),
            "resolved": {
                "scenes": args.scenes,
                "seed": args.seed,
                "feedback_mode": args.feedback_mode,
                "device": str(trainer.device),
                "physics_device": (
                    str(physics_device)
                    if physics_device is not None
                    else None
                ),
                "initial_target_count": args.initial_targets,
                "hidden_dim": args.hidden_dim,
                "ppo_epochs": args.ppo_epochs,
                "minibatch_size": args.minibatch_size,
                "local_advantage_weight": args.local_advantage_weight,
                "team_advantage_weight": args.team_advantage_weight,
                "counterfactual_advantage_weight": (
                    args.counterfactual_advantage_weight
                ),
                "counterfactual_warmup_updates": (
                    args.counterfactual_warmup_updates
                ),
                "counterfactual_ramp_updates": (
                    args.counterfactual_ramp_updates
                ),
                "validation_interval_scenes": validation_interval,
                "validation_seeds": validation_seeds,
                "validation_slots": validation_slots,
            },
        }
    )

    print("=" * 64)
    if training_profile is not None:
        print(
            f"训练配置：{training_profile.profile_id} "
            f"({training_profile.status})"
        )
    if physical_profile is None:
        print("无位置先验盲搜索 MAPPO 快速冒烟训练")
        print("反馈模式：快速流程反馈")
    else:
        print("无位置先验盲搜索 MAPPO 物理测量反馈训练")
        print(
            f"物理配置：{physical_profile.profile_id} "
            f"({physical_profile.status})"
        )
        print(f"物理计算设备：{physics_device}")
        print(
            "有效发射功率假设："
            f"{physical_profile.effective_transmit_power_w:.3e} W"
        )
        print(
            "带内接收噪声："
            f"{physical_profile.receiver_noise_power_in_band_w:.3e} W"
        )
        print(
            f"奖励配置：{reward_profile.profile_id} "
            f"({reward_profile.status})"
        )
        print("奖励模式：可观测物理奖励")
        print("警告：奖励公式已接入，但权重仍是实验假设。")
    if physical_profile is None:
        print("警告：当前使用覆盖新鲜度代理奖励，仅用于流程回归。")
    print(f"设备：{trainer.device}")
    print(
        "信用分配：逐站/团队混合信用分配"
        f"（局部={args.local_advantage_weight:.2f}，"
        f"团队={args.team_advantage_weight:.2f}）"
    )
    if args.counterfactual_advantage_weight > 0.0:
        print(
            "反事实信用分配：已启用"
            f"（β={args.counterfactual_advantage_weight:.2f}）"
        )
        print(
            "反事实信用调度："
            f"预热={args.counterfactual_warmup_updates}次更新，"
            f"升权={args.counterfactual_ramp_updates}次更新"
        )
    else:
        print("反事实信用分配：关闭（保持现有基线）")
    print(f"目标数：{environment_config.initial_target_count}")
    print(f"断点：{checkpoint_path}")
    print(f"最佳模型：{best_checkpoint_path}")
    print(f"结构化日志：{log_path}")
    print(f"每场景：8 个窗口 × 64 时隙，共 512 时隙")
    print("=" * 64)

    best_validation_score = (
        run_log.best_validation_score()
        if args.resume
        else None
    )
    evaluation_environment = None

    def run_validation(scene: int) -> None:
        """运行配对验证，并按 Actor 独立验证分数维护最佳断点。"""
        nonlocal evaluation_environment, best_validation_score
        if evaluation_environment is None:
            if args.feedback_mode == "physical":
                evaluation_environment, _ = build_physical_environment(
                    config=environment_config,
                    profile_path=args.physical_profile,
                    pattern_path=args.element_pattern,
                    device=str(physics_device),
                )
            else:
                evaluation_environment = BlindSearchEnvironment(
                    environment_config
                )
        result = evaluate_paired_validation(
            environment=evaluation_environment,
            actor_policy=trainer.execution_policy(),
            seeds=validation_seeds,
            slots=validation_slots,
            initial_target_count=environment_config.initial_target_count,
        )
        is_best = (
            best_validation_score is None
            or result.score > best_validation_score
        )
        run_log.append(
            {
                "record_type": "validation",
                "scene": scene,
                "seeds": validation_seeds,
                "slots": validation_slots,
                "is_best": is_best,
                **result.as_log_record(),
            }
        )
        print(
            f"独立验证：score={result.score:.4f}，"
            f"随机基线={result.baseline_score:.4f}，"
            f"差值={result.score_delta:+.4f}，"
            f"seeds={list(validation_seeds)}，slots={validation_slots}"
        )
        if is_best:
            best_validation_score = result.score
            trainer.save_checkpoint(
                best_checkpoint_path,
                completed_scenes=scene,
            )
            print(f"最佳模型已更新：{best_checkpoint_path}")

    if validation_interval > 0 and completed_scenes == 0:
        print("开始训练前独立验证（scene=0）")
        run_validation(scene=0)

    for scene_index in range(completed_scenes, args.scenes):
        scene_seed = args.seed + scene_index
        metrics = trainer.train_scene(scene_seed=scene_seed)
        for window_index, item in enumerate(metrics, start=1):
            reward_details = ""
            if reward_profile is not None:
                reward_details = (
                    f"，new={item['reward_local_new_detection_mean']:.4f}"
                    f"，weak={item['reward_local_weak_measurement_mean']:.4f}"
                    f"，iot={item['reward_local_iot_penalty_mean']:.4f}"
                    f"，short_repeat="
                    f"{item['reward_local_short_repeat_penalty_mean']:.4f}"
                    f"，immediate_repeat="
                    f"{item['reward_local_immediate_repeat_penalty_mean']:.4f}"
                    f"，team_new="
                    f"{item['reward_team_new_detection_mean']:.4f}"
                )
            print(
                f"场景 {scene_index + 1}/{args.scenes}，"
                f"窗口 {window_index}/8，"
                f"slot={item['end_scene_slot']:3d}，"
                f"reward={item['mean_team_reward']:.4f}，"
                f"actor_loss={item['actor_loss']:.4f}，"
                f"critic_loss={item['critic_loss']:.4f}，"
                f"local_critic={item['local_critic_loss']:.4f}，"
                f"team_critic={item['team_critic_loss']:.4f}"
                + (
                    f"，cf_critic="
                    f"{item['counterfactual_critic_loss']:.4f}"
                    f"，cf_beta="
                    f"{item['effective_counterfactual_weight']:.4f}"
                    if args.counterfactual_advantage_weight > 0.0
                    else ""
                )
                + reward_details
            )
            run_log.append(
                {
                    "record_type": "window",
                    "scene": scene_index + 1,
                    "window": window_index,
                    **item,
                }
            )
        completed_scenes = scene_index + 1
        saved_path = trainer.save_checkpoint(
            checkpoint_path,
            completed_scenes=completed_scenes,
        )
        print(f"场景边界断点已保存：{saved_path}")
        run_log.append(
            {
                "record_type": "checkpoint",
                "scene": completed_scenes,
                "path": str(saved_path),
                "update_count": trainer.update_count,
            }
        )

        if (
            validation_interval > 0
            and completed_scenes % validation_interval == 0
        ):
            run_validation(scene=completed_scenes)

    print(
        f"训练完成：{completed_scenes} 个场景，"
        f"{trainer.update_count} 次 MAPPO 更新"
    )


if __name__ == "__main__":
    main()
