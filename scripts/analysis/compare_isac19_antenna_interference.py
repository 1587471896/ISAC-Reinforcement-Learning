r"""对比理想DFT阵列与“DFT阵列+单元方向图”模型的干扰大小。

该脚本固定目标场景、基站动作和随机种子，只切换天线模型，因此图中的差异
来自单元方向图对侧向/背向辐射的抑制，而不是不同目标或不同波束动作。

运行：
    py -3 scripts\analysis\compare_isac19_antenna_interference.py

可选参数：
    --seed 20260720       固定场景种子
    --action 7            用于干扰矩阵图的共同波束编号
    --load medium         light / medium / heavy
    --output-dir PATH     输出目录
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
RL_DIR = ROOT_DIR / "src" / "rl"
sys.path.insert(0, str(RL_DIR))

from ISAC19_mmWave_COMA_cooperative_scanning import (  # noqa: E402
    ISAC19Constants,
    ISAC19Environment,
    SeedManager,
)


EPS = 1e-30


def watt_to_dbm(power_watt: np.ndarray | float) -> np.ndarray:
    """把瓦特转换为dBm，并对数值零点做保护。"""
    return 10.0 * np.log10(np.maximum(np.asarray(power_watt), EPS) * 1e3)


def ratio_to_db(numerator: np.ndarray | float, denominator: np.ndarray | float) -> np.ndarray:
    """计算两个功率量之间的抑制度，正值表示单元方向图干扰更低。"""
    return 10.0 * np.log10(
        np.maximum(np.asarray(numerator), EPS)
        / np.maximum(np.asarray(denominator), EPS)
    )


def build_environment(model: str, seed: int, load_mode: str) -> ISAC19Environment:
    constants = ISAC19Constants()
    constants.antenna_model = model
    constants.load_mode = load_mode
    environment = ISAC19Environment(constants, SeedManager(seed))
    environment.reset(load_mode=load_mode)
    return environment


def common_action_metrics(environment: ISAC19Environment, action: int) -> Dict:
    actions = {j: action for j in range(environment.constants.J)}
    return environment.evaluate_joint_actions(actions)


def pairwise_direct_interference(environment: ISAC19Environment, action: int) -> np.ndarray:
    """计算发射基站m到接收基站j的DPI功率矩阵，矩阵行为发射端、列为接收端。"""
    constants = environment.constants
    beam_azimuth, beam_elevation = constants.codebook[action]
    matrix = np.zeros((constants.J, constants.J), dtype=np.float64)
    for transmitter in range(constants.J):
        for receiver in range(constants.J):
            if transmitter == receiver:
                continue
            tx_gain = environment._array_gain(
                beam_azimuth,
                beam_elevation,
                environment.bs_azimuth[transmitter, receiver],
                environment.bs_elevation[transmitter, receiver],
            )
            rx_gain = environment._array_gain(
                beam_azimuth,
                beam_elevation,
                environment.bs_azimuth[receiver, transmitter],
                environment.bs_elevation[receiver, transmitter],
            )
            distance = max(environment.bs_distance[transmitter, receiver], 1.0)
            matrix[transmitter, receiver] = (
                constants.tx_power_w
                * tx_gain
                * rx_gain
                * (constants.wavelength / (4.0 * np.pi * distance)) ** 2
            )
    return matrix


def sweep_common_beams(
    ideal_environment: ISAC19Environment,
    element_environment: ISAC19Environment,
) -> Dict[str, np.ndarray]:
    """让所有基站依次使用相同编号波束，记录128个波位下的系统干扰。"""
    fields = (
        "ideal_iot_db",
        "element_iot_db",
        "ideal_direct_w",
        "element_direct_w",
        "ideal_echo_w",
        "element_echo_w",
    )
    sweep = {field: np.zeros(ideal_environment.constants.W, dtype=np.float64) for field in fields}
    for action in range(ideal_environment.constants.W):
        ideal = common_action_metrics(ideal_environment, action)
        element = common_action_metrics(element_environment, action)
        sweep["ideal_iot_db"][action] = 10.0 * np.log10(ideal["system_iot"] + EPS)
        sweep["element_iot_db"][action] = 10.0 * np.log10(element["system_iot"] + EPS)
        sweep["ideal_direct_w"][action] = np.mean(ideal["receiver_direct_interference"])
        sweep["element_direct_w"][action] = np.mean(element["receiver_direct_interference"])
        sweep["ideal_echo_w"][action] = np.mean(ideal["receiver_echo_interference"])
        sweep["element_echo_w"][action] = np.mean(element["receiver_echo_interference"])
    return sweep


def _matrix_limits(ideal_dbm: np.ndarray, element_dbm: np.ndarray) -> Tuple[float, float]:
    off_diagonal = ~np.eye(ideal_dbm.shape[0], dtype=bool)
    values = np.concatenate([ideal_dbm[off_diagonal], element_dbm[off_diagonal]])
    return float(np.percentile(values, 2)), float(np.percentile(values, 98))


def plot_selected_beam_comparison(
    ideal_environment: ISAC19Environment,
    element_environment: ISAC19Environment,
    action: int,
    output_path: Path,
) -> Dict[str, float]:
    ideal_metrics = common_action_metrics(ideal_environment, action)
    element_metrics = common_action_metrics(element_environment, action)
    ideal_matrix = pairwise_direct_interference(ideal_environment, action)
    element_matrix = pairwise_direct_interference(element_environment, action)

    ideal_matrix_dbm = watt_to_dbm(ideal_matrix)
    element_matrix_dbm = watt_to_dbm(element_matrix)
    np.fill_diagonal(ideal_matrix_dbm, np.nan)
    np.fill_diagonal(element_matrix_dbm, np.nan)
    reduction_db = ratio_to_db(ideal_matrix, element_matrix)
    np.fill_diagonal(reduction_db, np.nan)
    vmin, vmax = _matrix_limits(ideal_matrix_dbm, element_matrix_dbm)

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)

    image_ideal = axes[0, 0].imshow(ideal_matrix_dbm, cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("理想DFT阵列：基站间DPI矩阵")
    axes[0, 0].set_xlabel("接收基站 j")
    axes[0, 0].set_ylabel("发射基站 m")
    figure.colorbar(image_ideal, ax=axes[0, 0], label="DPI功率 (dBm)")

    image_element = axes[0, 1].imshow(element_matrix_dbm, cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("DFT阵列 + 单元方向图：基站间DPI矩阵")
    axes[0, 1].set_xlabel("接收基站 j")
    axes[0, 1].set_ylabel("发射基站 m")
    figure.colorbar(image_element, ax=axes[0, 1], label="DPI功率 (dBm)")

    reduction_limit = max(1.0, float(np.nanpercentile(reduction_db, 98)))
    image_reduction = axes[1, 0].imshow(
        reduction_db,
        cmap="viridis",
        vmin=0.0,
        vmax=reduction_limit,
    )
    axes[1, 0].set_title("单元方向图带来的DPI抑制度")
    axes[1, 0].set_xlabel("接收基站 j")
    axes[1, 0].set_ylabel("发射基站 m")
    figure.colorbar(image_reduction, ax=axes[1, 0], label="干扰降低 (dB)")

    station_ids = np.arange(1, ideal_environment.constants.J + 1)
    axes[1, 1].plot(
        station_ids,
        watt_to_dbm(ideal_metrics["receiver_direct_interference"]),
        marker="o",
        label="理想阵列 DPI",
    )
    axes[1, 1].plot(
        station_ids,
        watt_to_dbm(element_metrics["receiver_direct_interference"]),
        marker="s",
        label="单元方向图 DPI",
    )
    axes[1, 1].plot(
        station_ids,
        watt_to_dbm(ideal_metrics["receiver_echo_interference"]),
        marker="^",
        label="理想阵列反射干扰",
        alpha=0.8,
    )
    axes[1, 1].plot(
        station_ids,
        watt_to_dbm(element_metrics["receiver_echo_interference"]),
        marker="v",
        label="单元方向图反射干扰",
        alpha=0.8,
    )
    axes[1, 1].set_title("各接收基站的干扰分量")
    axes[1, 1].set_xlabel("基站编号")
    axes[1, 1].set_ylabel("平均接收干扰 (dBm)")
    axes[1, 1].set_xticks(station_ids)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(ncol=2)

    beam_azimuth, beam_elevation = ideal_environment.constants.codebook[action]
    figure.suptitle(
        f"同场景同动作干扰对比：波束 {action} "
        f"(方位 {np.degrees(beam_azimuth):.1f}°, 俯仰 {np.degrees(beam_elevation):.1f}°)"
    )
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    off_diagonal = ~np.eye(ideal_matrix.shape[0], dtype=bool)
    return {
        "action": int(action),
        "azimuth_deg": float(np.degrees(beam_azimuth)),
        "elevation_deg": float(np.degrees(beam_elevation)),
        "ideal_system_iot_db": float(10.0 * np.log10(ideal_metrics["system_iot"] + EPS)),
        "element_system_iot_db": float(10.0 * np.log10(element_metrics["system_iot"] + EPS)),
        "mean_pairwise_dpi_reduction_db": float(np.nanmean(reduction_db[off_diagonal])),
        "median_pairwise_dpi_reduction_db": float(np.nanmedian(reduction_db[off_diagonal])),
        "total_direct_reduction_db": float(ratio_to_db(
            np.sum(ideal_metrics["receiver_direct_interference"]),
            np.sum(element_metrics["receiver_direct_interference"]),
        )),
        "total_echo_reduction_db": float(ratio_to_db(
            np.sum(ideal_metrics["receiver_echo_interference"]),
            np.sum(element_metrics["receiver_echo_interference"]),
        )),
    }


def plot_beam_sweep(
    constants: ISAC19Constants,
    sweep: Dict[str, np.ndarray],
    output_path: Path,
) -> Dict[str, float]:
    actions = np.arange(constants.W)
    direct_reduction = ratio_to_db(sweep["ideal_direct_w"], sweep["element_direct_w"])
    echo_reduction = ratio_to_db(sweep["ideal_echo_w"], sweep["element_echo_w"])
    iot_reduction = sweep["ideal_iot_db"] - sweep["element_iot_db"]

    figure, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    axes[0, 0].plot(actions, sweep["ideal_iot_db"], label="理想阵列")
    axes[0, 0].plot(actions, sweep["element_iot_db"], label="单元方向图")
    axes[0, 0].set_title("128个共同波束下的系统IoT")
    axes[0, 0].set_ylabel("IoT (dB)")
    axes[0, 0].legend()

    axes[0, 1].plot(actions, watt_to_dbm(sweep["ideal_direct_w"]), label="理想阵列")
    axes[0, 1].plot(actions, watt_to_dbm(sweep["element_direct_w"]), label="单元方向图")
    axes[0, 1].set_title("平均DPI功率")
    axes[0, 1].set_ylabel("DPI (dBm)")
    axes[0, 1].legend()

    axes[1, 0].plot(actions, watt_to_dbm(sweep["ideal_echo_w"]), label="理想阵列")
    axes[1, 0].plot(actions, watt_to_dbm(sweep["element_echo_w"]), label="单元方向图")
    axes[1, 0].set_title("平均邻站目标反射干扰")
    axes[1, 0].set_xlabel("共同波束编号")
    axes[1, 0].set_ylabel("反射干扰 (dBm)")
    axes[1, 0].legend()

    axes[1, 1].plot(actions, direct_reduction, label="DPI抑制度")
    axes[1, 1].plot(actions, echo_reduction, label="反射干扰抑制度")
    axes[1, 1].plot(actions, iot_reduction, label="IoT降低")
    axes[1, 1].axhline(0.0, color="gray", linewidth=1.0)
    axes[1, 1].set_title("单元方向图相对理想阵列的干扰降低")
    axes[1, 1].set_xlabel("共同波束编号")
    axes[1, 1].set_ylabel("降低量 (dB)")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
        axis.set_xlim(0, constants.W - 1)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)

    return {
        "mean_direct_reduction_db": float(np.mean(direct_reduction)),
        "median_direct_reduction_db": float(np.median(direct_reduction)),
        "mean_echo_reduction_db": float(np.mean(echo_reduction)),
        "median_echo_reduction_db": float(np.median(echo_reduction)),
        "mean_iot_reduction_db": float(np.mean(iot_reduction)),
        "max_iot_reduction_db": float(np.max(iot_reduction)),
    }


def save_sweep_csv(constants: ISAC19Constants, sweep: Dict[str, np.ndarray], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "action",
            "azimuth_deg",
            "elevation_deg",
            "ideal_iot_db",
            "element_iot_db",
            "iot_reduction_db",
            "ideal_direct_dbm",
            "element_direct_dbm",
            "direct_reduction_db",
            "ideal_echo_dbm",
            "element_echo_dbm",
            "echo_reduction_db",
        ])
        for action, (azimuth, elevation) in enumerate(constants.codebook):
            writer.writerow([
                action,
                float(np.degrees(azimuth)),
                float(np.degrees(elevation)),
                sweep["ideal_iot_db"][action],
                sweep["element_iot_db"][action],
                sweep["ideal_iot_db"][action] - sweep["element_iot_db"][action],
                watt_to_dbm(sweep["ideal_direct_w"][action]),
                watt_to_dbm(sweep["element_direct_w"][action]),
                ratio_to_db(sweep["ideal_direct_w"][action], sweep["element_direct_w"][action]),
                watt_to_dbm(sweep["ideal_echo_w"][action]),
                watt_to_dbm(sweep["element_echo_w"][action]),
                ratio_to_db(sweep["ideal_echo_w"][action], sweep["element_echo_w"][action]),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--action", type=int, default=7)
    parser.add_argument("--load", choices=("light", "medium", "heavy"), default="medium")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "outputs" / "ISAC19_interference_comparison",
    )
    args = parser.parse_args()

    ideal_environment = build_environment("ideal_array", args.seed, args.load)
    element_environment = build_environment("element_pattern", args.seed, args.load)
    if not np.allclose(ideal_environment.targets, element_environment.targets):
        raise RuntimeError("两个模型未生成完全相同的目标场景，无法公平比较。")
    if not 0 <= args.action < ideal_environment.constants.W:
        raise ValueError(f"action必须位于0~{ideal_environment.constants.W - 1}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_summary = plot_selected_beam_comparison(
        ideal_environment,
        element_environment,
        args.action,
        args.output_dir / "selected_beam_interference_comparison.png",
    )
    sweep = sweep_common_beams(ideal_environment, element_environment)
    sweep_summary = plot_beam_sweep(
        ideal_environment.constants,
        sweep,
        args.output_dir / "all_beams_interference_comparison.png",
    )
    save_sweep_csv(
        ideal_environment.constants,
        sweep,
        args.output_dir / "all_beams_interference_data.csv",
    )

    summary = {
        "seed": args.seed,
        "load_mode": args.load,
        "targets": int(len(ideal_environment.targets)),
        "selected_beam": selected_summary,
        "all_beams": sweep_summary,
    }
    with (args.output_dir / "interference_comparison_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("干扰对比完成：")
    print(f"  选定波束DPI总功率降低: {selected_summary['total_direct_reduction_db']:.2f} dB")
    print(f"  选定波束反射干扰降低: {selected_summary['total_echo_reduction_db']:.2f} dB")
    print(f"  128波束平均DPI降低: {sweep_summary['mean_direct_reduction_db']:.2f} dB")
    print(f"  128波束平均IoT降低: {sweep_summary['mean_iot_reduction_db']:.2f} dB")
    print(f"  输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()
