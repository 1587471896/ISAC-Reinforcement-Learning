"""与训练奖励解耦的无先验盲扫评价指标。"""

from dataclasses import dataclass

import numpy as np

from blind_search_environment import (
    BlindSearchEnvironment,
    PrivilegedScanEvaluation,
)


@dataclass(frozen=True)
class ActionSequenceMetrics:
    """一个动作序列的覆盖、多样性和重复扫描指标。"""

    used_beam_count: int
    beam_coverage_rate: float
    immediate_repeat_rate: float
    max_beam_share: float
    action_entropy: float
    mean_unique_beams_per_agent: float
    min_unique_beams_per_agent: int


@dataclass(frozen=True)
class ObservableSequenceMetrics:
    """执行阶段测量摘要形成的检测、SINR 和 IoT 指标。"""

    total_detection_count: int
    total_new_detection_count: int
    detected_scan_rate: float
    measured_sinr_p05_db: float
    measured_sinr_mean_db: float
    iot_p50_db: float
    iot_p95_db: float


@dataclass(frozen=True)
class PrivilegedSequenceMetrics:
    """只供离线审计的目标级 SINR、检测和责任切换指标。"""

    target_sinr_min_db: float
    target_sinr_p05_db: float
    target_sinr_mean_db: float
    detection_event_rate: float
    mean_cycle_detection_rate: float
    early_detection_rate_16: float
    final_detection_rate: float
    discovery_auc: float
    cumulative_detection_rate: tuple[float, ...]
    target_iot_p50_db: float
    target_iot_p95_db: float
    responsibility_switch_count: int


@dataclass(frozen=True)
class PolicyDistributionMetrics:
    """策略概率分布的熵和 top-1 集中度诊断。"""

    mean_entropy: float
    mean_top_action_probability: float
    mean_top_two_margin: float


@dataclass(frozen=True)
class PolicyEvaluationReport:
    """一个策略在一个连续场景片段上的独立评价结果。"""

    slots: int
    terminated: bool
    action: ActionSequenceMetrics
    observable: ObservableSequenceMetrics
    privileged: PrivilegedSequenceMetrics | None
    policy_distribution: PolicyDistributionMetrics | None


def evaluate_action_sequence(
    actions: np.ndarray,
    action_count: int,
) -> ActionSequenceMetrics:
    """统计时隙×基站动作矩阵，不读取环境真值或训练奖励。"""
    action_array = np.asarray(actions, dtype=np.int64)
    if action_array.ndim != 2 or action_array.size == 0:
        raise ValueError("actions 必须是非空的时隙×基站二维矩阵")
    if np.any((action_array < 0) | (action_array >= action_count)):
        raise ValueError("actions 包含无效波束编号")

    counts = np.bincount(
        action_array.reshape(-1),
        minlength=action_count,
    )
    used_counts = counts[counts > 0]
    probabilities = used_counts / action_array.size
    unique_beams_per_agent = np.asarray(
        [
            np.unique(action_array[:, agent]).size
            for agent in range(action_array.shape[1])
        ],
        dtype=np.int64,
    )
    immediate_repeat_rate = (
        float(np.mean(action_array[1:] == action_array[:-1]))
        if action_array.shape[0] > 1
        else 0.0
    )
    return ActionSequenceMetrics(
        used_beam_count=int(used_counts.size),
        beam_coverage_rate=float(used_counts.size / action_count),
        immediate_repeat_rate=immediate_repeat_rate,
        max_beam_share=float(np.max(used_counts) / action_array.size),
        action_entropy=float(
            -np.sum(probabilities * np.log(probabilities))
        ),
        mean_unique_beams_per_agent=float(
            np.mean(unique_beams_per_agent)
        ),
        min_unique_beams_per_agent=int(np.min(unique_beams_per_agent)),
    )


def evaluate_observable_sequence(
    observations_after: np.ndarray,
    actions: np.ndarray,
    observation_layout: dict[str, slice],
) -> ObservableSequenceMetrics:
    """汇总动作执行后 Actor 实际获得的有限测量。"""
    observations = np.asarray(observations_after)
    action_array = np.asarray(actions, dtype=np.int64)
    if observations.ndim != 3 or action_array.shape != observations.shape[:2]:
        raise ValueError("观测必须为时隙×基站×特征，动作尺寸必须匹配")

    def selected_beam_values(name: str) -> np.ndarray:
        beam_values = observations[:, :, observation_layout[name]]
        return np.take_along_axis(
            beam_values,
            action_array[:, :, None],
            axis=2,
        )[:, :, 0]

    detection_count = selected_beam_values("beam_detection_count")
    new_detection_count = selected_beam_values(
        "beam_new_detection_count"
    )
    mean_sinr_db = selected_beam_values(
        "beam_mean_measured_sinr_db"
    )
    detected_sinr_db = mean_sinr_db[detection_count > 0.0]
    if detected_sinr_db.size == 0:
        sinr_p05 = sinr_mean = float("nan")
    else:
        sinr_p05 = float(np.percentile(detected_sinr_db, 5.0))
        sinr_mean = float(np.mean(detected_sinr_db))
    iot_db = observations[:, :, observation_layout["iot_db"]][:, :, 0]
    return ObservableSequenceMetrics(
        total_detection_count=int(np.rint(np.sum(detection_count))),
        total_new_detection_count=int(
            np.rint(np.sum(new_detection_count))
        ),
        detected_scan_rate=float(np.mean(detection_count > 0.0)),
        measured_sinr_p05_db=sinr_p05,
        measured_sinr_mean_db=sinr_mean,
        iot_p50_db=float(np.percentile(iot_db, 50.0)),
        iot_p95_db=float(np.percentile(iot_db, 95.0)),
    )


def evaluate_privileged_sequence(
    records: list[PrivilegedScanEvaluation],
    slots_per_window: int,
) -> PrivilegedSequenceMetrics:
    """汇总目标级真值记录；返回值不得进入 Actor 或动作掩码。"""
    if not records or slots_per_window <= 0:
        raise ValueError("目标级记录不能为空，窗口长度必须为正数")
    sinr_db = np.concatenate([record.sinr_db for record in records])
    detected = np.concatenate([record.detected for record in records])
    target_iot_db = np.concatenate([record.iot_db for record in records])
    if sinr_db.size == 0:
        sinr_min = sinr_p05 = sinr_mean = float("nan")
        detection_event_rate = float("nan")
    else:
        sinr_min = float(np.min(sinr_db))
        sinr_p05 = float(np.percentile(sinr_db, 5.0))
        sinr_mean = float(np.mean(sinr_db))
        detection_event_rate = float(np.mean(detected))

    if target_iot_db.size == 0:
        target_iot_p50 = target_iot_p95 = float("nan")
    else:
        target_iot_p50 = float(np.percentile(target_iot_db, 50.0))
        target_iot_p95 = float(np.percentile(target_iot_db, 95.0))

    present_ids: set[int] = set()
    detected_ids: set[int] = set()
    cumulative_rates = []
    for record in records:
        present_ids.update(int(target_id) for target_id in record.target_ids)
        detected_ids.update(
            int(target_id)
            for target_id in record.target_ids[record.detected]
        )
        cumulative_rates.append(
            len(detected_ids) / len(present_ids)
            if present_ids
            else float("nan")
        )
    early_index = min(16, len(cumulative_rates)) - 1

    cycle_rates = []
    for start in range(0, len(records), slots_per_window):
        cycle = records[start:start + slots_per_window]
        present_ids = {
            int(target_id)
            for record in cycle
            for target_id in record.target_ids
        }
        detected_ids = {
            int(target_id)
            for record in cycle
            for target_id in record.target_ids[record.detected]
        }
        cycle_rates.append(
            len(detected_ids) / len(present_ids)
            if present_ids
            else float("nan")
        )

    previous_responsibility: dict[int, int] = {}
    switch_count = 0
    for record in records:
        for target_id, responsible in zip(
            record.target_ids,
            record.responsible_base_stations,
        ):
            identifier = int(target_id)
            station = int(responsible)
            previous = previous_responsibility.get(identifier)
            if previous is not None and previous != station:
                switch_count += 1
            previous_responsibility[identifier] = station

    return PrivilegedSequenceMetrics(
        target_sinr_min_db=sinr_min,
        target_sinr_p05_db=sinr_p05,
        target_sinr_mean_db=sinr_mean,
        detection_event_rate=detection_event_rate,
        mean_cycle_detection_rate=float(np.nanmean(cycle_rates)),
        early_detection_rate_16=float(cumulative_rates[early_index]),
        final_detection_rate=float(cumulative_rates[-1]),
        discovery_auc=float(np.nanmean(cumulative_rates)),
        cumulative_detection_rate=tuple(
            float(value) for value in cumulative_rates
        ),
        target_iot_p50_db=target_iot_p50,
        target_iot_p95_db=target_iot_p95,
        responsibility_switch_count=switch_count,
    )


def evaluate_policy(
    environment: BlindSearchEnvironment,
    policy,
    seed: int,
    slots: int | None = None,
) -> PolicyEvaluationReport:
    """运行策略并同时收集动作、有限测量和目标级审计指标。"""
    requested_slots = (
        environment.config.slots_per_scene
        if slots is None
        else int(slots)
    )
    if requested_slots <= 0 or requested_slots > environment.config.slots_per_scene:
        raise ValueError("评价时隙数必须位于一个连续场景内")
    observations, _ = environment.reset(seed=seed)
    policy.reset(seed=seed)
    actions_history = []
    observations_after = []
    privileged_records = []
    action_probabilities = []
    terminated = False
    for _ in range(requested_slots):
        action_masks = environment.action_masks()
        probability_method = getattr(
            policy,
            "action_probabilities",
            None,
        )
        if callable(probability_method):
            probabilities = np.asarray(
                probability_method(observations, action_masks),
                dtype=np.float64,
            )
            if probabilities.shape != action_masks.shape:
                raise ValueError("策略动作概率尺寸必须与动作 mask 一致")
            if (
                not np.all(np.isfinite(probabilities))
                or np.any(probabilities < 0.0)
                or not np.allclose(
                    np.sum(probabilities, axis=1),
                    1.0,
                    atol=1e-6,
                )
            ):
                raise ValueError("策略动作概率必须有限、非负且逐站归一化")
            action_probabilities.append(probabilities)
        actions = policy.act(
            observations,
            action_masks,
        )
        observations, _, terminated, _, _ = environment.step(actions)
        actions_history.append(np.asarray(actions, dtype=np.int64).copy())
        observations_after.append(observations.copy())
        try:
            privileged_records.append(
                environment.privileged_evaluation_record()
            )
        except RuntimeError:
            pass
        if terminated:
            break

    action_array = np.asarray(actions_history, dtype=np.int64)
    observation_array = np.asarray(observations_after, dtype=np.float32)
    if action_probabilities:
        probability_array = np.asarray(
            action_probabilities,
            dtype=np.float64,
        )
        entropy = -np.sum(
            probability_array
            * np.log(np.maximum(probability_array, 1e-12)),
            axis=-1,
        )
        top_two = np.sort(probability_array, axis=-1)[..., -2:]
        policy_distribution = PolicyDistributionMetrics(
            mean_entropy=float(np.mean(entropy)),
            mean_top_action_probability=float(
                np.mean(top_two[..., 1])
            ),
            mean_top_two_margin=float(
                np.mean(top_two[..., 1] - top_two[..., 0])
            ),
        )
    else:
        policy_distribution = None
    return PolicyEvaluationReport(
        slots=int(action_array.shape[0]),
        terminated=bool(terminated),
        action=evaluate_action_sequence(
            action_array,
            environment.config.action_count,
        ),
        observable=evaluate_observable_sequence(
            observation_array,
            action_array,
            environment.observation_layout,
        ),
        privileged=(
            evaluate_privileged_sequence(
                privileged_records,
                environment.config.slots_per_window,
            )
            if privileged_records
            else None
        ),
        policy_distribution=policy_distribution,
    )
