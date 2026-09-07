"""纯 MAPPO、混合信用和反事实信用的配对训练与结果比较。"""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class ComparisonMode:
    """一种待比较的信用分配模式。"""

    key: str
    label: str
    local_weight: float
    team_weight: float
    counterfactual_weight: float


COMPARISON_MODES = (
    ComparisonMode("pure_mappo", "纯 MAPPO", 0.0, 1.0, 0.0),
    ComparisonMode("hybrid_credit", "原混合方案", 0.5, 0.5, 0.0),
    ComparisonMode(
        "counterfactual_credit",
        "渐进反事实方案",
        0.5,
        0.5,
        0.5,
    ),
)


@dataclass(frozen=True)
class ComparisonRunConfig:
    """三模式配对训练共同使用的实验参数。"""

    scenes: int = 8
    seed: int = 20260731
    feedback_mode: str = "physical"
    initial_targets: int = 608
    hidden_dim: int = 128
    ppo_epochs: int = 2
    minibatch_size: int = 512
    device: str = "cuda"
    physics_device: str = "cuda"
    validation_interval_scenes: int = 1
    validation_seeds: tuple[int, ...] = (
        20261731,
        20261732,
        20261733,
        20261734,
        20261735,
    )
    validation_slots: int = 64
    counterfactual_warmup_updates: int = 8
    counterfactual_ramp_updates: int = 16


@dataclass(frozen=True)
class ComparisonReportArtifacts:
    """三模式对比生成的图表和机器可读摘要。"""

    dashboard_path: Path
    summary_path: Path


def _number(value: float) -> str:
    return f"{value:g}"


def build_three_mode_training_commands(
    python_executable: str,
    training_script: str | Path,
    training_profile: str | Path,
    output_root: str | Path,
    config: ComparisonRunConfig,
) -> dict[str, list[str]]:
    """构造三组只改变信用分配、其余参数完全相同的训练命令。"""
    root = Path(output_root).resolve()
    commands = {}
    for mode in COMPARISON_MODES:
        mode_directory = root / mode.key
        commands[mode.key] = [
            str(python_executable),
            str(Path(training_script).resolve()),
            "--training-profile",
            str(Path(training_profile).resolve()),
            "--scenes",
            str(config.scenes),
            "--seed",
            str(config.seed),
            "--feedback-mode",
            config.feedback_mode,
            "--initial-targets",
            str(config.initial_targets),
            "--hidden-dim",
            str(config.hidden_dim),
            "--ppo-epochs",
            str(config.ppo_epochs),
            "--minibatch-size",
            str(config.minibatch_size),
            "--device",
            config.device,
            "--physics-device",
            config.physics_device,
            "--local-advantage-weight",
            _number(mode.local_weight),
            "--team-advantage-weight",
            _number(mode.team_weight),
            "--counterfactual-advantage-weight",
            _number(mode.counterfactual_weight),
            "--counterfactual-warmup-updates",
            str(config.counterfactual_warmup_updates),
            "--counterfactual-ramp-updates",
            str(config.counterfactual_ramp_updates),
            "--validation-interval-scenes",
            str(config.validation_interval_scenes),
            "--validation-seeds",
            *(str(seed) for seed in config.validation_seeds),
            "--validation-slots",
            str(config.validation_slots),
            "--checkpoint",
            str(mode_directory / "checkpoints" / "latest.pt"),
            "--best-checkpoint",
            str(mode_directory / "checkpoints" / "best.pt"),
            "--log-path",
            str(mode_directory / "metrics.jsonl"),
        ]
    return commands


def _read_jsonl(path: str | Path) -> list[dict]:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"训练日志不存在：{resolved}")
    records = []
    for line_number, line in enumerate(
        resolved.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{resolved} 第 {line_number} 行不是有效 JSON"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"{resolved} 第 {line_number} 行必须是对象")
        records.append(record)
    return records


def _finite_mean(values: list[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return sum(finite) / len(finite) if finite else None


def _validation_report_mean(record: dict, *keys: str) -> float | None:
    values = []
    for report in record.get("reports") or []:
        value = report
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        values.append(value)
    return _finite_mean(values)


def _validation_curve_mean(
    record: dict,
    report_field: str = "reports",
) -> list[float]:
    curves = []
    for report in record.get(report_field) or []:
        privileged = report.get("privileged") or {}
        curve = privileged.get("cumulative_detection_rate")
        if curve:
            curves.append([float(value) for value in curve])
    if not curves:
        return []
    length = min(len(curve) for curve in curves)
    return [
        sum(curve[index] for curve in curves) / len(curves)
        for index in range(length)
    ]


def _metric_or_default(
    record: dict,
    report_field: str,
    keys: tuple[str, ...],
    default: float,
) -> float:
    values = []
    for report in record.get(report_field) or []:
        value = report
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        values.append(value)
    result = _finite_mean(values)
    return float(default if result is None else result)


def _extract_mode_series(path: str | Path) -> dict:
    records = _read_jsonl(path)
    starts = [
        record for record in records if record.get("record_type") == "run_start"
    ]
    validations = [
        record
        for record in records
        if record.get("record_type") == "validation"
    ]
    if not starts or not validations:
        raise ValueError(f"日志缺少 run_start 或 validation：{Path(path)}")
    resolved = starts[0].get("resolved") or {}
    discovery_auc = [
        _validation_report_mean(record, "privileged", "discovery_auc")
        for record in validations
    ]
    baseline_discovery_auc = [
        _finite_mean(
            [
                (report.get("privileged") or {}).get("discovery_auc")
                for report in record.get("baseline_reports") or []
            ]
        )
        for record in validations
    ]
    for index, record in enumerate(validations):
        if discovery_auc[index] is None:
            discovery_auc[index] = float(record["score"])
        if baseline_discovery_auc[index] is None:
            baseline_discovery_auc[index] = float(record["baseline_score"])
    return {
        "training_seed": resolved.get("seed"),
        "configured_scenes": resolved.get("scenes"),
        "validation_seeds": tuple(resolved.get("validation_seeds") or ()),
        "scenes": [int(record["scene"]) for record in validations],
        "score": [float(record["score"]) for record in validations],
        "baseline_score": [
            float(record["baseline_score"]) for record in validations
        ],
        "score_delta": [
            float(record["score_delta"]) for record in validations
        ],
        "early_detection_rate_16": [
            _metric_or_default(
                record,
                "reports",
                ("privileged", "early_detection_rate_16"),
                float(record["score"]),
            )
            for record in validations
        ],
        "baseline_early_detection_rate_16": [
            _metric_or_default(
                record,
                "baseline_reports",
                ("privileged", "early_detection_rate_16"),
                float(record["baseline_score"]),
            )
            for record in validations
        ],
        "final_detection_rate": [
            _metric_or_default(
                record,
                "reports",
                ("privileged", "final_detection_rate"),
                float(record["score"]),
            )
            for record in validations
        ],
        "baseline_final_detection_rate": [
            _metric_or_default(
                record,
                "baseline_reports",
                ("privileged", "final_detection_rate"),
                float(record["baseline_score"]),
            )
            for record in validations
        ],
        "discovery_auc": discovery_auc,
        "baseline_discovery_auc": baseline_discovery_auc,
        "discovery_auc_delta": [
            float(actor) - float(baseline)
            for actor, baseline in zip(
                discovery_auc,
                baseline_discovery_auc,
            )
        ],
        "final_cumulative_detection_curve": _validation_curve_mean(
            validations[-1]
        ),
        "final_baseline_cumulative_detection_curve": (
            _validation_curve_mean(validations[-1], "baseline_reports")
        ),
        "target_iot_p95_db": [
            _validation_report_mean(
                record,
                "privileged",
                "target_iot_p95_db",
            )
            if _validation_report_mean(
                record,
                "privileged",
                "target_iot_p95_db",
            ) is not None
            else _validation_report_mean(
                record,
                "observable",
                "iot_p95_db",
            )
            for record in validations
        ],
        "target_sinr_p05_db": [
            _validation_report_mean(
                record,
                "privileged",
                "target_sinr_p05_db",
            )
            for record in validations
        ],
        "immediate_repeat_rate": [
            _validation_report_mean(
                record,
                "action",
                "immediate_repeat_rate",
            )
            for record in validations
        ],
        "beam_coverage_rate": [
            _validation_report_mean(
                record,
                "action",
                "beam_coverage_rate",
            )
            for record in validations
        ],
        "policy_entropy": [
            _validation_report_mean(
                record,
                "policy_distribution",
                "mean_entropy",
            )
            for record in validations
        ],
    }


def generate_three_mode_comparison_report(
    log_paths: dict[str, str | Path],
    output_directory: str | Path,
) -> ComparisonReportArtifacts:
    """从三组独立验证日志生成六联对比图和透明排名摘要。"""
    expected_modes = {mode.key for mode in COMPARISON_MODES}
    if set(log_paths) != expected_modes:
        raise ValueError("必须同时提供纯 MAPPO、原混合和反事实三组日志")
    series = {
        mode.key: _extract_mode_series(log_paths[mode.key])
        for mode in COMPARISON_MODES
    }
    training_seeds = {
        item["training_seed"] for item in series.values()
    }
    configured_scenes = {
        item["configured_scenes"] for item in series.values()
    }
    validation_seeds = {
        item["validation_seeds"] for item in series.values()
    }
    scene_axes = {
        tuple(item["scenes"]) for item in series.values()
    }
    baseline_axes = {
        tuple(round(value, 12) for value in item["baseline_score"])
        for item in series.values()
    }
    fairness = {
        "same_training_seed": len(training_seeds) == 1,
        "same_configured_scenes": len(configured_scenes) == 1,
        "same_validation_seeds": len(validation_seeds) == 1,
        "same_validation_scenes": len(scene_axes) == 1,
        "same_random_baseline": len(baseline_axes) == 1,
    }
    if not all(fairness.values()):
        raise ValueError(f"三模式日志不是严格配对实验：{fairness}")

    mode_labels = {mode.key: mode.label for mode in COMPARISON_MODES}
    ranking = []
    for mode in COMPARISON_MODES:
        item = series[mode.key]
        tail = slice(max(len(item["score"]) - 3, 0), None)
        ranking.append(
            {
                "mode": mode.key,
                "label": mode.label,
                "last_three_mean_score_delta": _finite_mean(
                    item["score_delta"][tail]
                ),
                "last_three_mean_score": _finite_mean(item["score"][tail]),
                "last_three_mean_discovery_auc_delta": _finite_mean(
                    item["discovery_auc_delta"][tail]
                ),
                "last_three_mean_discovery_auc": _finite_mean(
                    item["discovery_auc"][tail]
                ),
                "last_three_mean_iot_p95_db": _finite_mean(
                    item["target_iot_p95_db"][tail]
                ),
            }
        )
    ranking.sort(
        key=lambda item: (
            -float(item["last_three_mean_discovery_auc_delta"]),
            -float(item["last_three_mean_discovery_auc"]),
            -float(item["last_three_mean_score"]),
            float(item["last_three_mean_iot_p95_db"]),
        )
    )

    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dashboard_path = output / "three_mode_comparison.png"
    summary_path = output / "three_mode_comparison_summary.json"
    workspace_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault("MPLCONFIGDIR", str(workspace_root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {
        "pure_mappo": "tab:blue",
        "hybrid_credit": "tab:orange",
        "counterfactual_credit": "tab:green",
    }
    figure, axes = plt.subplots(3, 3, figsize=(18, 14), constrained_layout=True)
    panels = (
        ("early_detection_rate_16", "前16时隙发现率", "发现率", (0.0, 1.0)),
        ("final_detection_rate", "完整评价窗口发现率", "发现率", (0.0, 1.0)),
        ("discovery_auc", "累计发现曲线面积 AUC", "AUC", (0.0, 1.0)),
        ("discovery_auc_delta", "AUC 相对随机基线增量", "AUC差值", None),
        ("target_iot_p95_db", "有效目标 IoT 95%分位", "dB", None),
        (
            "immediate_repeat_rate",
            "连续重复扫描率（越低越好）",
            "重复率",
            (0.0, 1.0),
        ),
        (
            "beam_coverage_rate",
            "联合波束覆盖率（越高越好）",
            "覆盖率",
            (0.0, 1.0),
        ),
        ("policy_entropy", "策略熵（探索诊断）", "nats", None),
    )
    flat_axes = axes.reshape(-1)
    for axis, (field, title, ylabel, limits) in zip(flat_axes, panels):
        for mode in COMPARISON_MODES:
            item = series[mode.key]
            axis.plot(
                item["scenes"],
                item[field],
                marker="o",
                linewidth=1.8,
                color=colors[mode.key],
                label=mode.label,
            )
        if field in {
            "early_detection_rate_16",
            "final_detection_rate",
            "discovery_auc",
        }:
            first = series[COMPARISON_MODES[0].key]
            baseline_field = (
                "baseline_discovery_auc"
                if field == "discovery_auc"
                else f"baseline_{field}"
            )
            axis.plot(
                first["scenes"],
                first[baseline_field],
                linestyle="--",
                linewidth=1.2,
                color="0.35",
                label="随机无放回",
            )
        if field == "discovery_auc_delta":
            axis.axhline(0.0, color="0.35", linewidth=1.0, linestyle="--")
        axis.set_title(title)
        axis.set_xlabel("已完成场景数")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.ticklabel_format(style="plain", axis="y", useOffset=False)
        if limits is not None:
            axis.set_ylim(*limits)
    curve_axis = flat_axes[-1]
    for mode in COMPARISON_MODES:
        curve = series[mode.key]["final_cumulative_detection_curve"]
        if curve:
            curve_axis.plot(
                range(1, len(curve) + 1),
                curve,
                linewidth=1.8,
                color=colors[mode.key],
                label=mode.label,
            )
    baseline_curve = series[COMPARISON_MODES[0].key][
        "final_baseline_cumulative_detection_curve"
    ]
    if baseline_curve:
        curve_axis.plot(
            range(1, len(baseline_curve) + 1),
            baseline_curve,
            linestyle="--",
            linewidth=1.2,
            color="0.35",
            label="随机无放回",
        )
    curve_axis.set_title("最终模型累计发现曲线")
    curve_axis.set_xlabel("评价时隙")
    curve_axis.set_ylabel("累计发现率")
    curve_axis.set_ylim(0.0, 1.0)
    curve_axis.grid(alpha=0.25)
    curve_axis.legend(fontsize=8)
    axes[0, 0].legend(fontsize=9)
    figure.suptitle(
        "无先验盲扫三模式配对比较\n"
        "排名依据：最后3次验证累计发现AUC相对随机基线的平均增量；单训练seed不代表统计显著",
        fontsize=14,
    )
    figure.savefig(dashboard_path, dpi=180)
    plt.close(figure)

    payload = {
        "fairness": fairness,
        "ranking_rule": (
            "最后3次独立验证的平均 discovery_auc_delta 降序；"
            "再按平均 discovery_auc、最终发现率降序和目标IoT95升序打破平局"
        ),
        "warning": "单训练seed的8场景比较只用于初筛，不代表统计显著。",
        "ranking": ranking,
        "series": series,
        "labels": mode_labels,
    }
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ComparisonReportArtifacts(
        dashboard_path=dashboard_path,
        summary_path=summary_path,
    )
