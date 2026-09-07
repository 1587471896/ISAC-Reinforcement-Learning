"""文档式分组搜索的公平对照策略。"""

import numpy as np


class SequentialDocumentSearchPolicy:
    """每站始终选择当前尚未扫描的最小波束索引。"""

    def __init__(self, beams_per_group: int = 8, silent_action: int = -1) -> None:
        self.beams_per_group = int(beams_per_group)
        self.silent_action = int(silent_action)

    def act_group(self, action_masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(action_masks, dtype=bool)
        actions = np.full(
            (masks.shape[0], self.beams_per_group),
            self.silent_action,
            dtype=np.int64,
        )
        for station, mask in enumerate(masks):
            available = np.flatnonzero(mask)[:self.beams_per_group]
            actions[station, :len(available)] = available
        return actions


class RandomWithoutReplacementDocumentSearchPolicy:
    """各站独立随机选择尚未扫描波束，固定seed时可复现。"""

    def __init__(
        self,
        seed: int,
        beams_per_group: int = 8,
        silent_action: int = -1,
    ) -> None:
        self.beams_per_group = int(beams_per_group)
        self.silent_action = int(silent_action)
        self._rng = np.random.default_rng(seed)

    def act_group(self, action_masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(action_masks, dtype=bool)
        actions = np.full(
            (masks.shape[0], self.beams_per_group),
            self.silent_action,
            dtype=np.int64,
        )
        for station, mask in enumerate(masks):
            available = np.flatnonzero(mask)
            selected_count = min(self.beams_per_group, len(available))
            if selected_count:
                selected = self._rng.choice(
                    available,
                    size=selected_count,
                    replace=False,
                )
                actions[station, :selected_count] = selected
        return actions


class StaggeredRoundRobinDocumentSearchPolicy:
    """各站以均匀错开的起点顺序轮询，减少同步扫描重合。"""

    def __init__(
        self,
        action_count: int,
        station_count: int,
        beams_per_group: int = 8,
        silent_action: int = -1,
    ) -> None:
        self.action_count = int(action_count)
        self.beams_per_group = int(beams_per_group)
        self.silent_action = int(silent_action)
        self._offsets = np.floor(
            np.arange(station_count, dtype=np.float64)
            * self.action_count
            / station_count
        ).astype(np.int64)

    def act_group(self, action_masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(action_masks, dtype=bool)
        if masks.shape[0] != len(self._offsets):
            raise ValueError("动作掩码的基站数与错位轮询配置不一致")
        actions = np.full(
            (masks.shape[0], self.beams_per_group),
            self.silent_action,
            dtype=np.int64,
        )
        for station, mask in enumerate(masks):
            available = np.flatnonzero(mask)
            phase = (available - self._offsets[station]) % self.action_count
            ordered = available[np.argsort(phase, kind="stable")]
            selected = ordered[: self.beams_per_group]
            actions[station, :len(selected)] = selected
        return actions
