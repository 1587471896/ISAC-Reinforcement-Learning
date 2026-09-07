"""一键运行三种 MAPPO 信用模式并生成严格配对对比图。"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_mode_comparison import (  # noqa: E402
    COMPARISON_MODES,
    ComparisonRunConfig,
    build_three_mode_training_commands,
    generate_three_mode_comparison_report,
)


DEFAULT_TRAINING_PROFILE = (
    ROOT / "configs" / "blind_search" / "training_debug_32_v1.json"
)
TRAINING_SCRIPT = ROOT / "scripts" / "train_blind_search_mappo.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="三种无先验 MAPPO 信用模式各训练 8 场景并生成对比图"
    )
    parser.add_argument(
        "--comparison-name",
        default="three_mode_8scene_01",
        help="实验名称；用于创建独立输出目录",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="显式输出目录；省略时按实验名称放入 outputs/blind_search",
    )
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument(
        "--feedback-mode",
        choices=("smoke", "physical"),
        default="physical",
    )
    parser.add_argument("--initial-targets", type=int, default=608)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=512)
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
        "--validation-seeds",
        type=int,
        nargs="+",
        default=[20261731, 20261732, 20261733, 20261734, 20261735],
    )
    parser.add_argument("--validation-slots", type=int, default=64)
    parser.add_argument(
        "--training-profile",
        type=Path,
        default=DEFAULT_TRAINING_PROFILE,
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="不训练，只从现有三组 metrics.jsonl 重新生成图",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将运行的三组配置，不创建目录或启动训练",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="完成后使用系统默认图片查看器打开对比图",
    )
    return parser.parse_args()


def _save_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if args.scenes <= 0:
        raise ValueError("--scenes 必须大于零")
    if args.initial_targets <= 0 or args.validation_slots <= 0:
        raise ValueError("目标数和验证时隙数必须大于零")
    if not args.validation_seeds or len(set(args.validation_seeds)) != len(
        args.validation_seeds
    ):
        raise ValueError("验证 seeds 必须非空且不能重复")
    if args.output_root is None:
        if re.fullmatch(r"[A-Za-z0-9_.-]+", args.comparison_name) is None:
            raise ValueError("实验名称只能包含字母、数字、点、横线和下划线")
        output_root = (
            ROOT
            / "outputs"
            / "blind_search"
            / "three_mode_comparison"
            / args.comparison_name
        ).resolve()
    else:
        output_root = args.output_root.resolve()

    config = ComparisonRunConfig(
        scenes=args.scenes,
        seed=args.seed,
        feedback_mode=args.feedback_mode,
        initial_targets=args.initial_targets,
        hidden_dim=args.hidden_dim,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        device=args.device,
        physics_device=args.physics_device,
        validation_seeds=tuple(args.validation_seeds),
        validation_slots=args.validation_slots,
    )
    commands = build_three_mode_training_commands(
        python_executable=sys.executable,
        training_script=TRAINING_SCRIPT,
        training_profile=args.training_profile,
        output_root=output_root,
        config=config,
    )
    labels = {mode.key: mode.label for mode in COMPARISON_MODES}

    print("=" * 76)
    print("无位置先验盲扫三模式严格配对比较")
    if args.analyze_only:
        print("模式：仅分析现有三组训练日志，不重新训练")
    else:
        print(f"每种模式：{config.scenes} 个场景，共 3 组顺序运行")
        print(
            f"训练 seed：{config.seed}；验证 seeds："
            f"{list(config.validation_seeds)}"
        )
        print(
            f"反馈：{config.feedback_mode}；设备：{config.device}；"
            f"物理设备：{config.physics_device}"
        )
        print(
            f"目标数：{config.initial_targets}（初始按19个责任区均衡分配）；"
            f"验证窗口：{config.validation_slots} 时隙"
        )
    for index, mode in enumerate(COMPARISON_MODES, start=1):
        print(
            f"{index}. {mode.label}：local={mode.local_weight:g}，"
            f"team={mode.team_weight:g}，"
            f"counterfactual={mode.counterfactual_weight:g}"
        )
    print(f"输出目录：{output_root}")
    print("=" * 76)
    if args.dry_run:
        print("试运行完成：没有启动训练，也没有创建输出目录。")
        return

    log_paths = {
        mode.key: output_root / mode.key / "metrics.jsonl"
        for mode in COMPARISON_MODES
    }
    if not args.analyze_only:
        if output_root.exists():
            raise RuntimeError(
                f"对比实验目录已存在，不能覆盖：{output_root}\n"
                "请选择新的 comparison-name；若训练已完成，请使用 --analyze-only。"
            )
        _save_manifest(
            output_root / "comparison_manifest.json",
            {
                "comparison_name": args.comparison_name,
                "config": asdict(config),
                "modes": [asdict(mode) for mode in COMPARISON_MODES],
                "commands": commands,
                "execution": "single-gpu-sequential",
            },
        )
        for index, mode in enumerate(COMPARISON_MODES, start=1):
            print(f"\n[{index}/3] 开始训练：{mode.label}", flush=True)
            subprocess.run(
                commands[mode.key],
                cwd=ROOT,
                check=True,
            )
            print(f"[{index}/3] 已完成：{mode.label}", flush=True)

    artifacts = generate_three_mode_comparison_report(
        log_paths=log_paths,
        output_directory=output_root,
    )
    summary = json.loads(
        artifacts.summary_path.read_text(encoding="utf-8")
    )
    print("\n比较完成（单训练 seed 初筛）")
    for rank, item in enumerate(summary["ranking"], start=1):
        print(
            f"{rank}. {labels[item['mode']]}："
            f"最后3次验证平均AUC随机增量="
            f"{item['last_three_mean_discovery_auc_delta']:+.4f}，"
            f"平均AUC={item['last_three_mean_discovery_auc']:.4f}，"
            f"平均窗口末发现率={item['last_three_mean_score']:.4f}，"
            f"平均IoT95={item['last_three_mean_iot_p95_db']:.4f} dB"
        )
    print(f"对比图：{artifacts.dashboard_path}")
    print(f"摘要：{artifacts.summary_path}")
    if args.open:
        os.startfile(artifacts.dashboard_path)


if __name__ == "__main__":
    main()
