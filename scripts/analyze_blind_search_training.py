"""一键汇总无先验盲扫训练日志并生成图表。"""

import argparse
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from blind_search_training_analysis import (  # noqa: E402
    analyze_training_log,
    generate_training_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成盲扫训练结果图和摘要")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="包含 metrics.jsonl 的实验目录",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="生成后使用系统默认图片查看器打开训练图",
    )
    return parser.parse_args()


def _format_optional(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "暂无"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def main() -> None:
    args = parse_args()
    run_directory = args.run_dir.resolve()
    log_path = run_directory / "metrics.jsonl"
    summary = analyze_training_log(log_path)
    artifacts = generate_training_report(log_path, run_directory)

    print("=" * 68)
    print("无位置先验盲扫训练结果摘要")
    print(f"实验目录：{run_directory}")
    print(f"完成场景：{summary.completed_scene_count}")
    print(f"训练窗口：{summary.window_count}")
    print(f"验证次数：{summary.validation_count}")
    print(f"最佳分数：{_format_optional(summary.best_score)}")
    print(f"最新分数：{_format_optional(summary.latest_score)}")
    print(
        "最新随机基线："
        f"{_format_optional(summary.latest_baseline_score)}"
    )
    print(
        "最新差值："
        f"{_format_optional(summary.latest_score_delta, signed=True)}"
    )
    if summary.has_mixed_new_runs:
        print("警告：日志包含多个非恢复的新实验，不能当作连续曲线解释。")
    else:
        print("运行边界：正常，未发现多个新实验混写。")
    print(f"训练图：{artifacts.dashboard_path}")
    print(f"摘要文件：{artifacts.summary_path}")
    print("=" * 68)
    if args.open:
        os.startfile(artifacts.dashboard_path)


if __name__ == "__main__":
    main()
