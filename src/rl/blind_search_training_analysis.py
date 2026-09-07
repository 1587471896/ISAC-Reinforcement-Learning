"""把逐行 JSON 训练日志汇总为可读结论和曲线。"""

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class TrainingAnalysisSummary:
    """训练日志中最重要的运行完整性和验证指标。"""

    log_path: str
    new_run_count: int
    resume_count: int
    window_count: int
    validation_count: int
    completed_scene_count: int
    has_mixed_new_runs: bool
    best_score: float | None
    latest_score: float | None
    latest_baseline_score: float | None
    latest_score_delta: float | None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TrainingReportArtifacts:
    """一键分析生成的图表和摘要文件。"""

    dashboard_path: Path
    summary_path: Path


def _read_records(log_path: str | Path) -> list[dict]:
    path = Path(log_path).resolve()
    if not path.is_file():
        raise ValueError(f"训练日志不存在：{path}")
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"训练日志第 {line_number} 行不是有效 JSON"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"训练日志第 {line_number} 行必须是 JSON 对象")
        records.append(record)
    return records


def _finite_optional(record: dict, name: str) -> float | None:
    value = record.get(name)
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def analyze_training_log(
    log_path: str | Path,
) -> TrainingAnalysisSummary:
    """检查运行是否混写，并汇总窗口和独立验证进展。"""
    path = Path(log_path).resolve()
    records = _read_records(path)
    starts = [
        record for record in records if record.get("record_type") == "run_start"
    ]
    windows = [
        record for record in records if record.get("record_type") == "window"
    ]
    validations = [
        record
        for record in records
        if record.get("record_type") == "validation"
    ]
    new_run_count = sum(not bool(record.get("resume")) for record in starts)
    resume_count = sum(bool(record.get("resume")) for record in starts)
    completed_scenes = {
        int(record["scene"])
        for record in windows
        if int(record.get("window", 0)) == 8
    }
    scores = [
        score
        for record in validations
        if (score := _finite_optional(record, "score")) is not None
    ]
    latest = validations[-1] if validations else {}
    return TrainingAnalysisSummary(
        log_path=str(path),
        new_run_count=new_run_count,
        resume_count=resume_count,
        window_count=len(windows),
        validation_count=len(validations),
        completed_scene_count=len(completed_scenes),
        has_mixed_new_runs=new_run_count > 1,
        best_score=max(scores) if scores else None,
        latest_score=_finite_optional(latest, "score"),
        latest_baseline_score=_finite_optional(latest, "baseline_score"),
        latest_score_delta=_finite_optional(latest, "score_delta"),
    )


def generate_training_report(
    log_path: str | Path,
    output_directory: str | Path | None = None,
) -> TrainingReportArtifacts:
    """从 JSONL 生成四联训练图和机器可读摘要。"""
    path = Path(log_path).resolve()
    records = _read_records(path)
    summary = analyze_training_log(path)
    output = (
        Path(output_directory).resolve()
        if output_directory is not None
        else path.parent
    )
    output.mkdir(parents=True, exist_ok=True)
    dashboard_path = output / "training_dashboard.png"
    summary_path = output / "training_summary.json"

    workspace_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(workspace_root / ".matplotlib"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    windows = [
        record for record in records if record.get("record_type") == "window"
    ]
    validations = [
        record
        for record in records
        if record.get("record_type") == "validation"
    ]
    updates = [
        int(record.get("update_count", index + 1))
        for index, record in enumerate(windows)
    ]

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    reward_axis, loss_axis, validation_axis, behavior_axis = axes.reshape(-1)

    reward_series = {
        "总奖励": "mean_team_reward",
        "新检测": "reward_local_new_detection_mean",
        "IoT惩罚": "reward_local_iot_penalty_mean",
        "短期重复": "reward_local_short_repeat_penalty_mean",
        "连续重复": "reward_local_immediate_repeat_penalty_mean",
    }
    for label, field in reward_series.items():
        values = [_finite_optional(record, field) for record in windows]
        if any(value is not None for value in values):
            reward_axis.plot(updates, values, marker=".", label=label)
    reward_axis.set_title("窗口奖励分量")
    reward_axis.set_xlabel("MAPPO更新次数")
    reward_axis.grid(alpha=0.25)
    if reward_axis.lines:
        reward_axis.legend(fontsize=9)

    for label, field in (
        ("Actor loss", "actor_loss"),
        ("Critic loss", "critic_loss"),
    ):
        values = [_finite_optional(record, field) for record in windows]
        if any(value is not None for value in values):
            loss_axis.plot(updates, values, marker=".", label=label)
    loss_axis.set_title("网络损失")
    loss_axis.set_xlabel("MAPPO更新次数")
    loss_axis.grid(alpha=0.25)
    if loss_axis.lines:
        loss_axis.legend(fontsize=9)

    scenes = [int(record.get("scene", 0)) for record in validations]
    for label, field in (
        ("MAPPO", "score"),
        ("随机无放回", "baseline_score"),
        ("差值", "score_delta"),
    ):
        values = [_finite_optional(record, field) for record in validations]
        if any(value is not None for value in values):
            validation_axis.plot(scenes, values, marker="o", label=label)
    validation_axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    validation_axis.set_title("独立验证与配对基线")
    validation_axis.set_xlabel("已完成场景数")
    validation_axis.grid(alpha=0.25)
    if validation_axis.lines:
        validation_axis.legend(fontsize=9)

    entropy = []
    coverage = []
    for record in validations:
        reports = record.get("reports") or []
        entropy_values = [
            _finite_optional(report.get("policy_distribution") or {}, "mean_entropy")
            for report in reports
        ]
        coverage_values = [
            _finite_optional(report.get("action") or {}, "beam_coverage_rate")
            for report in reports
        ]
        entropy_valid = [value for value in entropy_values if value is not None]
        coverage_valid = [value for value in coverage_values if value is not None]
        entropy.append(
            sum(entropy_valid) / len(entropy_valid)
            if entropy_valid
            else None
        )
        coverage.append(
            sum(coverage_valid) / len(coverage_valid)
            if coverage_valid
            else None
        )
    behavior_lines = []
    if any(value is not None for value in entropy):
        behavior_lines.extend(
            behavior_axis.plot(
                scenes,
                entropy,
                color="tab:blue",
                marker="o",
                label="策略熵",
            )
        )
    coverage_axis = behavior_axis.twinx()
    if any(value is not None for value in coverage):
        behavior_lines.extend(
            coverage_axis.plot(
                scenes,
                coverage,
                color="tab:orange",
                marker="o",
                label="波束覆盖率",
            )
        )
        coverage_axis.set_ylim(0.0, 1.05)
        coverage_axis.set_ylabel("波束覆盖率")
    behavior_axis.set_title("策略探索行为")
    behavior_axis.set_xlabel("已完成场景数")
    behavior_axis.set_ylabel("策略熵")
    behavior_axis.grid(alpha=0.25)
    if behavior_lines:
        behavior_axis.legend(
            behavior_lines,
            [line.get_label() for line in behavior_lines],
            fontsize=9,
        )

    warning = (
        "警告：日志包含多个非恢复的新实验，曲线可能混写。"
        if summary.has_mixed_new_runs
        else "日志运行边界正常。"
    )
    figure.suptitle(f"无先验盲扫训练报告\n{warning}", fontsize=14)
    figure.savefig(dashboard_path, dpi=180)
    plt.close(figure)
    summary_path.write_text(
        json.dumps(summary.as_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return TrainingReportArtifacts(
        dashboard_path=dashboard_path,
        summary_path=summary_path,
    )
