"""训练允许站间通信的循环深度协调图；与现有 MAPPO 入口并行。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

from document_search_dcg import DCGConfig, DocumentSearchDCGTrainer  # noqa: E402
from train_document_search_mappo import (  # noqa: E402
    DEFAULT_PATTERN,
    append_jsonl,
    build_environment,
    build_search_config,
)


DEFAULT_PHYSICAL_PROFILE = (
    ROOT
    / "configs"
    / "document_search"
    / "reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json"
)


def jsonable(value):
    """Recursively convert NumPy, Path and tuple values for JSONL logging."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def format_duration(seconds: float) -> str:
    seconds = max(int(round(float(seconds))), 0)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "训练19站文档式搜索的 Recurrent DCG：站间交换 Max-Sum 消息，"
            "以动态干扰图协调8个子时隙的联合选束"
        )
    )
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument(
        "--scenario-profile",
        choices=("legacy-608", "fixed-1095-debug", "random-1095-train"),
        default="random-1095-train",
    )
    parser.add_argument("--initial-targets", type=int, default=None)
    parser.add_argument(
        "--moving-targets", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--bandwidth-hz", type=float, default=400e6)
    parser.add_argument("--inter-cycle-tracking-interval-s", type=float, default=0.02)
    parser.add_argument("--feedback-mode", choices=("smoke", "physical"), default="smoke")
    parser.add_argument(
        "--detection-mode",
        choices=("unique-responsibility", "multi-station-fusion"),
        default="multi-station-fusion",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--physics-device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--physical-profile", type=Path, default=DEFAULT_PHYSICAL_PROFILE)
    parser.add_argument("--element-pattern", type=Path, default=DEFAULT_PATTERN)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "document_search_dcg" / "run_01",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="仅构造环境并完成一次19站联合选束，不训练、不推进物理场景",
    )

    # 保持 V9 物理环境和奖励字段的现有默认值；DCG 约束另由拉格朗日乘子处理。
    parser.add_argument("--interference-penalty-weight", type=float, default=0.05)
    parser.add_argument("--smooth-interference-penalty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-subslot-interference-penalty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-subslot-team-weight", type=float, default=0.5)
    parser.add_argument("--inter-bs-smooth-penalty-scale-db", type=float, default=0.35)
    parser.add_argument("--other-target-interference-penalty-weight", type=float, default=0.0)
    parser.add_argument("--interference-tail-fraction", type=float, default=0.05)
    parser.add_argument("--inter-bs-interference-loss-scale-db", type=float, default=1.0)
    parser.add_argument("--other-target-interference-loss-scale-db", type=float, default=0.02)
    parser.add_argument("--inter-bs-interference-gain-db", type=float, default=0.0)
    parser.add_argument("--suspicious-observation", action="store_true")
    parser.add_argument("--suspicious-false-alarm-probability", type=float, default=1e-3)
    parser.add_argument("--suspicious-background-cell-count", type=int, default=64)
    parser.add_argument("--suspicious-neighbor-observation", action="store_true")
    parser.add_argument("--suspicious-neighbor-radius", type=int, default=1)
    parser.add_argument("--suspicious-neighbor-decay", type=float, default=0.5)
    parser.add_argument("--suspicious-coverage-observation", action="store_true")
    parser.add_argument("--suspicious-coverage-samples-per-axis", type=int, default=5)
    parser.add_argument("--suspicious-measurement-observation", action="store_true")
    parser.add_argument("--suspicious-measurement-top-k", type=int, default=8)
    parser.add_argument("--suspicious-measurement-range-noise-std-bins", type=float, default=0.5)
    parser.add_argument("--suspicious-measurement-doppler-noise-std-bins", type=float, default=0.5)
    parser.add_argument("--suspicious-measurement-range-association-bins", type=int, default=1)
    parser.add_argument("--suspicious-measurement-doppler-association-bins", type=int, default=1)
    parser.add_argument("--suspicious-measurement-likelihood-temperature", type=float, default=0.1)

    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--pair-rank", type=int, default=8)
    parser.add_argument("--top-k-actions", type=int, default=12)
    parser.add_argument("--max-neighbors", type=int, default=4)
    parser.add_argument("--message-passing-iterations", type=int, default=4)
    parser.add_argument("--pair-payoff-coefficient", type=float, default=1.0)
    parser.add_argument("--physics-risk-coefficient", type=float, default=1.0)
    parser.add_argument("--direct-risk-weight", type=float, default=1.0)
    parser.add_argument("--target-reflection-risk-weight", type=float, default=1.0)
    parser.add_argument("--diffuse-residual-risk-weight", type=float, default=0.5)
    parser.add_argument("--diffuse-residual-ema", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--replay-capacity", type=int, default=512)
    parser.add_argument("--replay-warmup", type=int, default=32)
    parser.add_argument("--gradient-steps-per-group", type=int, default=1)
    parser.add_argument("--target-update-tau", type=float, default=0.01)
    parser.add_argument("--max-gradient-norm", type=float, default=10.0)
    parser.add_argument("--interference-limit-db", type=float, default=0.72)
    parser.add_argument("--lagrange-learning-rate", type=float, default=0.02)
    parser.add_argument("--lagrange-initial-value", type=float, default=0.25)
    parser.add_argument("--lagrange-max-value", type=float, default=20.0)
    parser.add_argument("--epsilon-start", type=float, default=0.20)
    parser.add_argument("--epsilon-end", type=float, default=0.02)
    parser.add_argument("--epsilon-decay-updates", type=int, default=1200)
    return parser.parse_args(argv)


def build_dcg_config(args: argparse.Namespace) -> DCGConfig:
    names = set(DCGConfig.__dataclass_fields__)
    values = {name: getattr(args, name) for name in names}
    return DCGConfig(**values)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.scenes <= 0:
        raise ValueError("scenes 必须为正")
    config = build_search_config(args)
    environment, physical_metadata = build_environment(config, args)
    dcg_config = build_dcg_config(args)
    trainer = DocumentSearchDCGTrainer(
        config, dcg_config, environment=environment, seed=args.seed
    )

    if args.smoke_test:
        actions = trainer.select_group_actions(
            trainer.current_observations, deterministic=True
        )
        assert actions.shape == (config.num_base_stations, config.beams_per_group)
        assert all(len(set(row.tolist())) == config.beams_per_group for row in actions)
        print(
            "DCG冒烟测试通过："
            f"{config.num_base_stations}站，{len(trainer.graph.base_edges)}条动态协调边，"
            f"每站{config.beams_per_group}个无重复波束；未推进环境、未训练。"
        )
        return 0

    output_dir = args.output_dir.resolve()
    latest_path = output_dir / "latest.pt"
    log_path = output_dir / "metrics.jsonl"
    nonempty_log_exists = log_path.exists() and log_path.stat().st_size > 0
    if not args.resume and (latest_path.exists() or nonempty_log_exists):
        raise FileExistsError(f"输出目录已有训练记录，请使用 --resume 或更换目录：{output_dir}")
    completed_scenes = 0
    profile_id = physical_metadata.get("profile_id") if physical_metadata else None
    if args.resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"找不到断点：{latest_path}")
        payload = trainer.load_checkpoint(latest_path, profile_id)
        completed_scenes = int(payload.get("completed_scenes", 0))

    append_jsonl(
        log_path,
        jsonable({
            "event": "run_resume" if args.resume else "run_start",
            "timestamp": time.time(),
            "algorithm": "recurrent-dcg-reflection-residual-v2",
            "completed_scenes": completed_scenes,
            "target_scenes": args.scenes,
            "environment_config": asdict(config),
            "training_config": asdict(dcg_config),
            "physical_metadata": physical_metadata,
        }),
    )
    run_started = time.perf_counter()
    processed_groups = 0
    total_groups = (
        (args.scenes - completed_scenes) * config.slots_per_scene
    )
    for scene_index in range(completed_scenes, args.scenes):
        trainer.begin_scene(seed=args.seed + scene_index)
        records = []
        terminated = False
        while not terminated:
            group_started = time.perf_counter()
            record = trainer.collect_group(deterministic=False)
            group_elapsed_s = time.perf_counter() - group_started
            records.append(record)
            processed_groups += 1
            group_index = len(records) - 1
            cycle_index = group_index // config.slots_per_window + 1
            group_in_cycle = group_index % config.slots_per_window + 1
            elapsed_s = time.perf_counter() - run_started
            eta_s = (
                elapsed_s / processed_groups * (total_groups - processed_groups)
                if processed_groups > 0
                else 0.0
            )
            group_log = {
                "event": "group_update",
                "timestamp": time.time(),
                "scene": scene_index + 1,
                "cycle": cycle_index,
                "group": group_in_cycle,
                "global_group": trainer.group_count,
                "new_detection_count": float(
                    record["discovery_reward"] * config.initial_target_count
                ),
                "inter_bs_sinr_loss_tail_db": record["interference_cost_db"],
                "lagrange_multiplier": record["lagrange_multiplier"],
                "direct_risk": record["direct_risk_mean"],
                "target_reflection_risk": record[
                    "target_reflection_risk_mean"
                ],
                "diffuse_residual_risk": record[
                    "diffuse_residual_risk_mean"
                ],
                "shared_track_count": record["shared_track_count"],
                "dcg_loss": record["dcg_loss"],
                "epsilon": record["epsilon"],
                "group_elapsed_s": group_elapsed_s,
                "selection_elapsed_s": record["selection_elapsed_s"],
                "environment_elapsed_s": record["environment_elapsed_s"],
                "optimization_elapsed_s": record["optimization_elapsed_s"],
                "run_elapsed_s": elapsed_s,
                "estimated_remaining_s": eta_s,
            }
            append_jsonl(log_path, group_log)
            print(
                f"场景 {scene_index + 1}/{args.scenes} | "
                f"周期 {cycle_index}/{config.windows_per_scene} | "
                f"组 {group_in_cycle}/{config.slots_per_window} | "
                f"新发现={group_log['new_detection_count']:.0f} | "
                f"站间损失={record['interference_cost_db']:.4f} dB | "
                f"lambda={record['lagrange_multiplier']:.4f} | "
                f"风险(直达/反射/残差)="
                f"{record['direct_risk_mean']:.6f}/"
                f"{record['target_reflection_risk_mean']:.6f}/"
                f"{record['diffuse_residual_risk_mean']:.6f} | "
                f"航迹={record['shared_track_count']} | "
                f"loss={record['dcg_loss']:.6f} | "
                f"耗时(选束/物理/更新)="
                f"{record['selection_elapsed_s']:.1f}/"
                f"{record['environment_elapsed_s']:.1f}/"
                f"{record['optimization_elapsed_s']:.1f}s | "
                f"本组={format_duration(group_elapsed_s)} | "
                f"ETA={format_duration(eta_s)}",
                flush=True,
            )
            if bool(record["truncated"]) or bool(record["terminated"]):
                cycle_records = records[-config.slots_per_window :]
                cycle_log = {
                    "event": "cycle_complete",
                    "timestamp": time.time(),
                    "scene": scene_index + 1,
                    "cycle": cycle_index,
                    "new_detection_count": float(
                        sum(
                            item["discovery_reward"]
                            * config.initial_target_count
                            for item in cycle_records
                        )
                    ),
                    "mean_inter_bs_sinr_loss_tail_db": float(
                        np.mean(
                            [
                                item["interference_cost_db"]
                                for item in cycle_records
                            ]
                        )
                    ),
                    "lagrange_multiplier": trainer.lagrange_multiplier,
                    "mean_dcg_loss": float(
                        np.mean([item["dcg_loss"] for item in cycle_records])
                    ),
                    "shared_track_count": int(record["shared_track_count"]),
                    "run_elapsed_s": elapsed_s,
                    "estimated_remaining_s": eta_s,
                }
                append_jsonl(log_path, cycle_log)
                print(
                    f"--- 周期 {cycle_index} 完成 | "
                    f"发现={cycle_log['new_detection_count']:.0f} | "
                    f"平均站间损失="
                    f"{cycle_log['mean_inter_bs_sinr_loss_tail_db']:.4f} dB | "
                    f"lambda={trainer.lagrange_multiplier:.4f} ---",
                    flush=True,
                )
            terminated = bool(record["terminated"])
        completed = scene_index + 1
        summary = {
            "event": "scene_complete",
            "timestamp": time.time(),
            "scene": completed,
            "mean_discovery_reward": float(np.mean([x["discovery_reward"] for x in records])),
            "mean_interference_cost_db": float(np.mean([x["interference_cost_db"] for x in records])),
            "mean_dcg_loss": float(np.mean([x["dcg_loss"] for x in records])),
            "mean_direct_risk": float(np.mean([x["direct_risk_mean"] for x in records])),
            "mean_target_reflection_risk": float(
                np.mean([x["target_reflection_risk_mean"] for x in records])
            ),
            "mean_diffuse_residual_risk": float(
                np.mean([x["diffuse_residual_risk_mean"] for x in records])
            ),
            "final_shared_track_count": int(records[-1]["shared_track_count"]),
            "lagrange_multiplier": trainer.lagrange_multiplier,
            "updates": trainer.update_count,
            "groups": trainer.group_count,
        }
        append_jsonl(log_path, summary)
        trainer.save_checkpoint(latest_path, completed, profile_id)
        print(json.dumps(summary, ensure_ascii=False))
    print(f"训练完成：{args.scenes}个场景，{trainer.update_count}次DCG更新")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
