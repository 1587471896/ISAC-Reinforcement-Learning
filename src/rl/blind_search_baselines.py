"""不使用目标真值的无先验扫描基线策略。"""

import numpy as np


def _resolve_allowed_actions(
    desired: np.ndarray,
    masks: np.ndarray,
    action_count: int,
) -> np.ndarray:
    """从期望波束开始循环顺延，返回每站首个协议允许动作。"""
    actions = np.empty(desired.size, dtype=np.int64)
    for agent, desired_action in enumerate(desired):
        candidates = (
            int(desired_action) + np.arange(action_count)
        ) % action_count
        allowed = candidates[masks[agent, candidates]]
        if allowed.size == 0:
            raise RuntimeError("至少需要一个可选波束")
        actions[agent] = allowed[0]
    return actions


class SequentialRoundRobinPolicy:
    """所有基站同步按工作波束编号顺序轮询。"""

    def __init__(self, num_agents: int, action_count: int):
        self.num_agents = int(num_agents)
        self.action_count = int(action_count)
        self._slot = 0

    def reset(self, seed: int | None = None) -> None:
        """从第零号工作波束重新开始；种子仅为统一策略接口保留。"""
        self._slot = 0

    def act(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> np.ndarray:
        """选择当前轮询波束，若被协议屏蔽则顺延到下一可选波束。"""
        masks = np.asarray(action_masks, dtype=bool)
        if masks.shape != (self.num_agents, self.action_count):
            raise ValueError("动作 mask 尺寸与基线配置不一致")
        desired = np.full(
            self.num_agents,
            self._slot % self.action_count,
            dtype=np.int64,
        )
        actions = _resolve_allowed_actions(
            desired,
            masks,
            self.action_count,
        )
        self._slot += 1
        return actions


class StaggeredRoundRobinPolicy:
    """按基站固定错位后共同顺序轮询，降低同波束同步扫描。"""

    def __init__(
        self,
        num_agents: int,
        action_count: int,
        offset_stride: int = 8,
    ):
        self.num_agents = int(num_agents)
        self.action_count = int(action_count)
        self.offset_stride = int(offset_stride)
        self._slot = 0

    def reset(self, seed: int | None = None) -> None:
        """从各站固定错位波束重新开始。"""
        self._slot = 0

    def act(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> np.ndarray:
        """选择当前错位轮询波束，并遵守无真值协议 mask。"""
        masks = np.asarray(action_masks, dtype=bool)
        if masks.shape != (self.num_agents, self.action_count):
            raise ValueError("动作 mask 尺寸与基线配置不一致")
        desired = (
            self._slot
            + np.arange(self.num_agents) * self.offset_stride
        ) % self.action_count
        actions = _resolve_allowed_actions(
            desired,
            masks,
            self.action_count,
        )
        self._slot += 1
        return actions


class RandomWithoutReplacementPolicy:
    """每个基站使用独立随机排列，在一轮内尽量避免重复。"""

    def __init__(self, num_agents: int, action_count: int):
        self.num_agents = int(num_agents)
        self.action_count = int(action_count)
        self._rng = np.random.default_rng()
        self._permutations = np.empty(
            (self.num_agents, self.action_count),
            dtype=np.int64,
        )
        self._cursors = np.zeros(self.num_agents, dtype=np.int64)

    def reset(self, seed: int | None = None) -> None:
        """按给定种子生成各站独立的第一轮波束排列。"""
        self._rng = np.random.default_rng(seed)
        self._cursors.fill(0)
        for agent in range(self.num_agents):
            self._permutations[agent] = self._rng.permutation(
                self.action_count
            )

    def act(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> np.ndarray:
        """从当前轮尚未使用且协议允许的波束中取下一项。"""
        masks = np.asarray(action_masks, dtype=bool)
        if masks.shape != (self.num_agents, self.action_count):
            raise ValueError("动作 mask 尺寸与基线配置不一致")
        actions = np.empty(self.num_agents, dtype=np.int64)
        for agent in range(self.num_agents):
            if self._cursors[agent] >= self.action_count:
                self._permutations[agent] = self._rng.permutation(
                    self.action_count
                )
                self._cursors[agent] = 0
            cursor = int(self._cursors[agent])
            remaining = self._permutations[agent, cursor:]
            allowed_positions = np.flatnonzero(masks[agent, remaining])
            if allowed_positions.size == 0:
                self._permutations[agent] = self._rng.permutation(
                    self.action_count
                )
                self._cursors[agent] = 0
                cursor = 0
                remaining = self._permutations[agent]
                allowed_positions = np.flatnonzero(
                    masks[agent, remaining]
                )
            if allowed_positions.size == 0:
                raise RuntimeError("至少需要一个可选波束")
            selected_position = cursor + int(allowed_positions[0])
            self._permutations[
                agent,
                cursor,
            ], self._permutations[agent, selected_position] = (
                self._permutations[agent, selected_position],
                self._permutations[agent, cursor],
            )
            actions[agent] = self._permutations[agent, cursor]
            self._cursors[agent] = cursor + 1
        return actions
