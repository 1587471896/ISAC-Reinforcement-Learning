"""策略训练前的可疑候选波束信息量诊断。"""

import numpy as np


def _binary_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """用平均秩计算含并列分数的ROC-AUC，避免构造正负样本笛卡尔积。"""
    positive_count = int(np.count_nonzero(labels))
    negative_count = int(labels.size - positive_count)
    if positive_count == 0 or negative_count == 0:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    boundaries = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.flatnonzero(np.diff(sorted_scores) != 0.0) + 1,
            np.array([scores.size], dtype=np.int64),
        )
    )
    positive_rank_sum = 0.0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        average_rank = ((start + 1) + stop) / 2.0
        positive_rank_sum += average_rank * np.count_nonzero(
            sorted_labels[start:stop]
        )
    return float(
        (
            positive_rank_sum
            - positive_count * (positive_count + 1) / 2.0
        )
        / (positive_count * negative_count)
    )


def summarize_candidate_information(
    scores: np.ndarray,
    positive_labels: np.ndarray,
    top_k: int,
) -> dict[str, float | int | None]:
    """汇总候选分数对特权离线标签的可分性，不把标签交给Actor。"""
    score_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    label_array = np.asarray(positive_labels, dtype=bool).reshape(-1)
    if score_array.shape != label_array.shape:
        raise ValueError("候选分数与正样本标签必须具有相同形状")
    if score_array.size == 0:
        raise ValueError("信息量诊断至少需要一个候选波束")
    if not np.all(np.isfinite(score_array)):
        raise ValueError("候选分数必须全部为有限值")
    if top_k <= 0:
        raise ValueError("Precision@K中的K必须为正整数")

    keep = min(int(top_k), score_array.size)
    order = np.argsort(-score_array, kind="stable")[:keep]
    precision = float(np.mean(label_array[order]))
    random_precision = float(np.mean(label_array))
    lift = (
        precision / random_precision
        if random_precision > 0.0
        else None
    )
    return {
        "candidate_count": int(score_array.size),
        "positive_count": int(np.count_nonzero(label_array)),
        "nonzero_score_count": int(np.count_nonzero(score_array > 0.0)),
        "score_mean": float(np.mean(score_array)),
        "score_max": float(np.max(score_array)),
        "positive_score_mean": (
            float(np.mean(score_array[label_array]))
            if np.any(label_array)
            else None
        ),
        "negative_score_mean": (
            float(np.mean(score_array[~label_array]))
            if np.any(~label_array)
            else None
        ),
        "roc_auc": _binary_roc_auc(score_array, label_array),
        "top_k": keep,
        "precision_at_k": precision,
        "random_precision": random_precision,
        "precision_lift_vs_random": lift,
    }
