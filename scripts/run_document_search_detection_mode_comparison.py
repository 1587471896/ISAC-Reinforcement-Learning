"""用相同seed依次训练并比较两种检测责任机制。"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train_document_search_mappo.py"
MODES = ("unique-responsibility", "multi-station-fusion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="同seed比较唯一责任站检测与多站检测融合"
    )
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260807)
    parser.add_argument("--initial-targets", type=int, default=19)
    parser.add_argument(
        "--feedback-mode", choices=("smoke", "physical"), default="smoke"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--physics-device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "document_search" / "detection_mode_comparison",
    )
    return parser.parse_args()


def read_validations(log_path: Path) -> list[dict]:
    records = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("event") != "validation":
            continue
        seed_results = record.get("seed_results")
        if seed_results:
            if len(seed_results) != 1:
                raise RuntimeError("检测模式对比要求每次验证只使用一个共享seed")
            seed_result = seed_results[0]
            record = {
                **record,
                "seed": seed_result["seed"],
                "mappo_discovery_auc": seed_result[
                    "mappo_conditional_discovery_auc"
                ],
                "mappo_detection_rate": seed_result[
                    "mappo_conditional_final_detection_rate"
                ],
                "mappo_raw_detection_count": sum(
                    seed_result["mappo_cycle_new_detection_counts"]
                )
                + seed_result["mappo_duplicate_detection_count"],
                "mappo_duplicate_detection_count": seed_result[
                    "mappo_duplicate_detection_count"
                ],
            }
        records.append(record)
    return records


def run_training(args: argparse.Namespace, mode: str, output_dir: Path) -> None:
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--scenes",
        str(args.scenes),
        "--seed",
        str(args.seed),
        "--initial-targets",
        str(args.initial_targets),
        "--feedback-mode",
        args.feedback_mode,
        "--detection-mode",
        mode,
        "--device",
        args.device,
        "--physics-device",
        args.physics_device,
        "--hidden-dim",
        str(args.hidden_dim),
        "--ppo-epochs",
        str(args.ppo_epochs),
        "--validation-seeds",
        str(args.seed + 100_000),
        "--validation-min-eligible-seeds",
        "1",
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def create_plot(mode_records: dict[str, list[dict]], output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    panels = (
        ("mappo_discovery_auc", "Discovery AUC"),
        ("mappo_detection_rate", "Final detection rate"),
        ("mappo_raw_detection_count", "Raw station detections"),
        ("mappo_duplicate_detection_count", "Duplicate detections"),
    )
    colors = {
        "unique-responsibility": "tab:blue",
        "multi-station-fusion": "tab:orange",
    }
    markers = {
        "unique-responsibility": "o",
        "multi-station-fusion": "x",
    }
    for axis, (field, title) in zip(axes.flat, panels):
        for mode in MODES:
            records = mode_records[mode]
            scenes = [int(record["scene"]) for record in records]
            values = [float(record[field]) for record in records]
            axis.plot(
                scenes,
                values,
                marker=markers[mode],
                markersize=7,
                label=mode,
                color=colors[mode],
            )
        axis.set_title(title)
        axis.set_xlabel("Training scene")
        if len(mode_records[MODES[0]]) == 1:
            axis.set_xlim(0.5, 1.5)
        axis.grid(alpha=0.3)
    axes[0, 0].legend()
    figure.suptitle("Document-search detection responsibility comparison")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError("对比目录已有结果，请更换 --output-root")
    output_root.mkdir(parents=True, exist_ok=True)

    mode_records: dict[str, list[dict]] = {}
    for mode in MODES:
        output_dir = output_root / mode.replace("-", "_")
        print(f"开始训练检测模式：{mode}")
        run_training(args, mode, output_dir)
        records = read_validations(output_dir / "metrics.jsonl")
        if len(records) != args.scenes:
            raise RuntimeError(f"{mode} 的验证记录数量不完整")
        if any(record["seed"] != args.seed + 100_000 for record in records):
            raise RuntimeError(f"{mode} 未使用预期的共享验证seed")
        mode_records[mode] = records

    plot_path = output_root / "detection_mode_comparison.png"
    create_plot(mode_records, plot_path)
    summary = {
        "shared_seed": args.seed,
        "validation_seed": args.seed + 100_000,
        "scenes": args.scenes,
        "initial_target_count": args.initial_targets,
        "feedback_mode": args.feedback_mode,
        "modes": {
            mode: {
                "final": mode_records[mode][-1],
                "validation_history": mode_records[mode],
            }
            for mode in MODES
        },
        "plot": str(plot_path),
    }
    summary_path = output_root / "detection_mode_comparison.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"对比图：{plot_path}")
    print(f"摘要：{summary_path}")


if __name__ == "__main__":
    main()
