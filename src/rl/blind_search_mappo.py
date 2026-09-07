"""无位置先验盲搜索使用的连续窗口 MAPPO 训练组件。"""

from dataclasses import asdict, dataclass
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from blind_search_environment import BlindSearchConfig, BlindSearchEnvironment
from blind_search_rewards import (
    ObservableRewardConfig,
    ObservableRewardModel,
)


@dataclass(frozen=True)
class MAPPOConfig:
    """MAPPO 超参数；物理环境参数由 ``BlindSearchConfig`` 单独管理。"""

    actor_hidden_dim: int = 256
    critic_hidden_dim: int = 256
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 256
    coverage_novelty_bonus: float = 1.0
    immediate_repeat_penalty: float = 0.25
    local_advantage_weight: float = 0.5
    team_advantage_weight: float = 0.5
    subslot_credit_weight: float = 0.5
    subslot_context_enabled: bool = False
    subslot_critic_enabled: bool = False
    intent_sharing_enabled: bool = False
    intent_sharing_version: int = 1
    intent_consistency_coefficient: float = 0.05
    intent_risk_log_gain: float = 1000.0
    counterfactual_advantage_weight: float = 0.0
    counterfactual_action_embedding_dim: int = 32
    counterfactual_warmup_updates: int = 8
    counterfactual_ramp_updates: int = 16
    device: str = "cpu"

    def __post_init__(self) -> None:
        weights = (
            self.local_advantage_weight,
            self.team_advantage_weight,
        )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError(
                "local_advantage_weight 和 team_advantage_weight "
                "必须非负且总和大于零"
            )
        if self.subslot_credit_weight < 0.0:
            raise ValueError("subslot_credit_weight 必须非负")
        if self.intent_sharing_version not in {1, 2}:
            raise ValueError("intent_sharing_version 只能是1或2")
        if self.intent_consistency_coefficient < 0.0:
            raise ValueError("intent_consistency_coefficient 必须非负")
        if self.intent_risk_log_gain < 0.0:
            raise ValueError("intent_risk_log_gain 必须非负")
        if not 0.0 <= self.counterfactual_advantage_weight <= 1.0:
            raise ValueError(
                "counterfactual_advantage_weight 必须位于 [0, 1]"
            )
        if self.counterfactual_action_embedding_dim <= 0:
            raise ValueError(
                "counterfactual_action_embedding_dim 必须大于零"
            )
        if min(
            self.counterfactual_warmup_updates,
            self.counterfactual_ramp_updates,
        ) < 0:
            raise ValueError("反事实信用预热和升权更新数不能为负数")


@dataclass(frozen=True)
class RolloutWindow:
    """一次 64 时隙采样窗口产生的 on-policy 数据。"""

    observations: np.ndarray
    action_masks: np.ndarray
    actions: np.ndarray
    old_log_probabilities: np.ndarray
    rewards_by_agent: np.ndarray
    local_rewards_by_agent: np.ndarray
    reward_components: dict[str, np.ndarray]
    values: np.ndarray
    local_values: np.ndarray
    terminated: np.ndarray
    next_observations: np.ndarray
    bootstrap_value: float
    local_bootstrap_values: np.ndarray
    truncated: bool
    scene_id: int
    start_scene_slot: int
    end_scene_slot: int


class SharedActor(nn.Module):
    """19 个基站共享参数的分散执行 Actor。"""

    def __init__(self, observation_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(
        self,
        observations: torch.Tensor,
        action_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.network(observations)
        if action_masks is not None:
            logits = logits.masked_fill(~action_masks.bool(), -1e9)
        return logits


class CentralCritic(nn.Module):
    """读取所有基站联合观测的集中训练 Critic。"""

    def __init__(
        self,
        num_agents: int,
        observation_dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.num_agents = num_agents
        self.observation_dim = observation_dim
        self.network = nn.Sequential(
            nn.Linear(num_agents * observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_agents + 1),
        )

    def forward(self, joint_observations: torch.Tensor) -> torch.Tensor:
        single_state = joint_observations.ndim == 2
        flattened = joint_observations.reshape(
            -1,
            self.num_agents * self.observation_dim,
        )
        outputs = self.network(flattened)
        return outputs[0] if single_state else outputs


class CounterfactualCritic(nn.Module):
    """根据联合观测和其他基站动作估计每站全部动作的团队 Q 值。"""

    def __init__(
        self,
        num_agents: int,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_embedding_dim: int,
    ):
        super().__init__()
        self.num_agents = num_agents
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.state_encoder = nn.Sequential(
            nn.Linear(num_agents * observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_embeddings = nn.Parameter(
            torch.empty(num_agents, action_dim, action_embedding_dim)
        )
        nn.init.normal_(self.action_embeddings, std=0.02)
        self.agent_embeddings = nn.Embedding(
            num_agents,
            action_embedding_dim,
        )
        self.q_head = nn.Sequential(
            nn.Linear(
                hidden_dim + 2 * action_embedding_dim,
                hidden_dim,
            ),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        # 首次更新前不给 Actor 注入随机反事实信用。
        nn.init.zeros_(self.q_head[-1].weight)
        nn.init.zeros_(self.q_head[-1].bias)

    def forward(
        self,
        joint_observations: torch.Tensor,
        joint_actions: torch.Tensor,
    ) -> torch.Tensor:
        single_state = joint_observations.ndim == 2
        observations = joint_observations.reshape(
            -1,
            self.num_agents,
            self.observation_dim,
        )
        actions = joint_actions.reshape(-1, self.num_agents)
        batch_size = observations.shape[0]

        state_features = self.state_encoder(
            observations.reshape(batch_size, -1)
        )
        agent_indices = torch.arange(
            self.num_agents,
            device=actions.device,
        ).expand(batch_size, -1)
        selected_action_features = self.action_embeddings[
            agent_indices,
            actions,
        ]
        # 对第 i 站估值时移除其实际动作，保证所有候选动作共享同一基线。
        other_action_features = (
            selected_action_features.sum(dim=1, keepdim=True)
            - selected_action_features
        )
        station_features = self.agent_embeddings(agent_indices)
        critic_inputs = torch.cat(
            (
                state_features[:, None, :].expand(-1, self.num_agents, -1),
                other_action_features,
                station_features,
            ),
            dim=-1,
        )
        q_values = self.q_head(critic_inputs)
        return q_values[0] if single_state else q_values


class ActorEvaluationPolicy:
    """把共享 Actor 适配为可复现、只读的独立评价策略。"""

    def __init__(
        self,
        actor: SharedActor,
        device: torch.device,
        deterministic: bool = True,
    ):
        self.actor = actor
        self.device = device
        self.deterministic = bool(deterministic)
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(0)

    def reset(self, seed: int | None = None) -> None:
        """重置独立采样随机流；贪心模式忽略该随机流。"""
        self._generator.manual_seed(0 if seed is None else int(seed))

    def act(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> np.ndarray:
        """仅根据 Actor 观测和协议动作掩码选择动作。"""
        probabilities = self._probability_tensor(
            observations,
            action_masks,
        )
        with torch.no_grad():
            if self.deterministic:
                actions = torch.argmax(probabilities, dim=-1)
            else:
                actions = torch.multinomial(
                    probabilities,
                    num_samples=1,
                    generator=self._generator,
                )[:, 0]
        return actions.cpu().numpy().astype(np.int64)

    def action_probabilities(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> np.ndarray:
        """返回独立评价使用的逐站归一化动作概率。"""
        probabilities = self._probability_tensor(
            observations,
            action_masks,
        )
        return probabilities.cpu().numpy().astype(np.float64)

    def _probability_tensor(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
    ) -> torch.Tensor:
        """在 Actor 所在设备计算动作概率，不修改网络或随机状态。"""
        observation_tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )
        mask_tensor = torch.as_tensor(
            action_masks,
            dtype=torch.bool,
            device=self.device,
        )
        with torch.no_grad():
            logits = self.actor(observation_tensor, mask_tensor)
            return torch.softmax(logits, dim=-1)


class BlindSearchMAPPOTrainer:
    """保持连续场景语义的无先验 MAPPO 训练器。"""

    CREDIT_ASSIGNMENT_MODE = "hybrid-local-team-v1"

    def __init__(
        self,
        environment_config: BlindSearchConfig | None = None,
        training_config: MAPPOConfig | None = None,
        seed: int = 42,
        environment: BlindSearchEnvironment | None = None,
        feedback_mode: str = "smoke",
        observable_reward_config: ObservableRewardConfig | None = None,
    ):
        if feedback_mode not in {"smoke", "physical-reference"}:
            raise ValueError(
                "feedback_mode 必须是 smoke 或 physical-reference"
            )
        self.feedback_mode = feedback_mode
        requested_environment_config = (
            environment_config or BlindSearchConfig()
        )
        if environment is not None:
            mismatches = []
            comparisons = {
                "num_base_stations": (
                    requested_environment_config.num_base_stations,
                    environment.config.num_base_stations,
                ),
                "action_count": (
                    requested_environment_config.action_count,
                    environment.config.action_count,
                ),
                "slots_per_scene": (
                    requested_environment_config.slots_per_scene,
                    environment.config.slots_per_scene,
                ),
                "initial_target_count": (
                    requested_environment_config.initial_target_count,
                    environment.config.initial_target_count,
                ),
            }
            for name, (requested, actual) in comparisons.items():
                if requested != actual:
                    mismatches.append(
                        f"{name}: 训练配置={requested}, 环境={actual}"
                    )
            if mismatches:
                raise ValueError(
                    "注入环境与训练环境配置不一致：\n"
                    + "\n".join(mismatches)
                )
        self.environment_config = (
            environment.config
            if environment is not None
            else requested_environment_config
        )
        self.training_config = training_config or MAPPOConfig()
        self.environment = (
            environment
            if environment is not None
            else BlindSearchEnvironment(self.environment_config)
        )
        self.observable_reward_config = observable_reward_config
        self.observable_reward_model = (
            ObservableRewardModel(
                self.environment.observation_layout,
                self.environment_config.action_count,
                observable_reward_config,
            )
            if observable_reward_config is not None
            else None
        )
        self.reward_mode = (
            "observable-physical-v2"
            if self.observable_reward_model is not None
            else "observable-coverage-smoke-test"
        )
        self.device = self._resolve_device(self.training_config.device)
        self.seed = int(seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.num_agents = self.environment_config.num_base_stations
        self.action_dim = self.environment_config.action_count
        self.observation_dim = self.environment.observation_layout[
            "beam_max_measured_sinr_db"
        ].stop
        self.actor = SharedActor(
            self.observation_dim,
            self.action_dim,
            self.training_config.actor_hidden_dim,
        ).to(self.device)
        self.critic = CentralCritic(
            self.num_agents,
            self.observation_dim,
            self.training_config.critic_hidden_dim,
        ).to(self.device)
        self.counterfactual_critic: CounterfactualCritic | None = None
        self.counterfactual_critic_optimizer: torch.optim.Optimizer | None = None
        if self.training_config.counterfactual_advantage_weight > 0.0:
            # 新增训练专用网络不能改变 Actor 的初始采样随机流，保证
            # 相同 seed 的基线与反事实实验从相同动作序列起步。
            torch_random_state = torch.get_rng_state()
            torch_cuda_random_state_all = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )
            self.counterfactual_critic = CounterfactualCritic(
                num_agents=self.num_agents,
                observation_dim=self.observation_dim,
                action_dim=self.action_dim,
                hidden_dim=self.training_config.critic_hidden_dim,
                action_embedding_dim=(
                    self.training_config.counterfactual_action_embedding_dim
                ),
            ).to(self.device)
            self.counterfactual_critic_optimizer = torch.optim.Adam(
                self.counterfactual_critic.parameters(),
                lr=self.training_config.critic_learning_rate,
            )
            torch.set_rng_state(torch_random_state)
            if torch_cuda_random_state_all is not None:
                torch.cuda.set_rng_state_all(torch_cuda_random_state_all)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=self.training_config.actor_learning_rate,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.training_config.critic_learning_rate,
        )
        self._current_observations: np.ndarray | None = None
        self._current_info: dict | None = None
        self.update_count = 0

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 未启用 CUDA，不能使用 GPU")
        return device

    def begin_scene(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        """显式开始一个新场景；网络更新不会调用该方法。"""
        observations, info = self.environment.reset(seed=seed)
        self._current_observations = observations
        self._current_info = info
        return observations.copy(), info.copy()

    def evaluation_policy(
        self,
        deterministic: bool = True,
    ) -> ActorEvaluationPolicy:
        """返回引用当前 Actor 权重的可复现只读评价策略。"""
        return ActorEvaluationPolicy(
            self.actor,
            self.device,
            deterministic=deterministic,
        )

    def execution_policy(self) -> ActorEvaluationPolicy:
        """返回 MAPPO 正式执行语义：使用独立随机流按策略概率采样。"""
        return self.evaluation_policy(deterministic=False)

    def collect_window(self, deterministic: bool = False) -> RolloutWindow:
        """采集一个窗口，并在非终止边界计算 Critic 自举值。"""
        if self._current_observations is None or self._current_info is None:
            raise RuntimeError("必须先调用 begin_scene()")
        start_scene_slot = int(self._current_info["scene_slot"])
        if start_scene_slot >= self.environment_config.slots_per_scene:
            raise RuntimeError("当前场景已经结束，必须开始新场景")

        observations = []
        masks = []
        actions = []
        log_probabilities = []
        rewards = []
        local_rewards = []
        reward_components: dict[str, list[np.ndarray]] = {}
        values = []
        local_values = []
        terminated_flags = []
        final_truncated = False

        for _ in range(self.environment_config.slots_per_window):
            current = self._current_observations
            current_masks = self.environment.action_masks()
            selected_actions, log_probs = self._select_actions(
                current,
                current_masks,
                deterministic,
            )
            value, agent_values = self.estimate_values(current)
            next_observations, _, terminated, truncated, info = (
                self.environment.step(selected_actions)
            )
            if self.observable_reward_model is None:
                step_rewards = self.compute_proxy_rewards(
                    current,
                    selected_actions,
                )
                step_components = {"coverage_proxy": step_rewards}
            else:
                breakdown = self.observable_reward_model.evaluate(
                    current,
                    selected_actions,
                    next_observations,
                )
                step_rewards = breakdown.total_by_agent
                step_components = breakdown.component_arrays()
            team_component = np.zeros(
                self.num_agents,
                dtype=np.float32,
            )
            for name, component_values in step_components.items():
                if name.startswith("team_"):
                    team_component += component_values
            step_local_rewards = step_rewards - team_component

            observations.append(current.copy())
            masks.append(current_masks.copy())
            actions.append(selected_actions)
            log_probabilities.append(log_probs)
            rewards.append(step_rewards)
            local_rewards.append(step_local_rewards)
            for name, component_values in step_components.items():
                reward_components.setdefault(name, []).append(
                    component_values.copy()
                )
            values.append(value)
            local_values.append(agent_values)
            terminated_flags.append(terminated)
            self._current_observations = next_observations
            self._current_info = info
            final_truncated = truncated
            if terminated:
                break

        final_terminated = bool(terminated_flags[-1])
        if final_terminated:
            bootstrap_value = 0.0
            local_bootstrap_values = np.zeros(
                self.num_agents,
                dtype=np.float32,
            )
        else:
            bootstrap_value, local_bootstrap_values = self.estimate_values(
                self._current_observations
            )
        return RolloutWindow(
            observations=np.asarray(observations, dtype=np.float32),
            action_masks=np.asarray(masks, dtype=bool),
            actions=np.asarray(actions, dtype=np.int64),
            old_log_probabilities=np.asarray(
                log_probabilities,
                dtype=np.float32,
            ),
            rewards_by_agent=np.asarray(rewards, dtype=np.float32),
            local_rewards_by_agent=np.asarray(
                local_rewards,
                dtype=np.float32,
            ),
            reward_components={
                name: np.asarray(component_values, dtype=np.float32)
                for name, component_values in reward_components.items()
            },
            values=np.asarray(values, dtype=np.float32),
            local_values=np.asarray(local_values, dtype=np.float32),
            terminated=np.asarray(terminated_flags, dtype=bool),
            next_observations=self._current_observations.copy(),
            bootstrap_value=float(bootstrap_value),
            local_bootstrap_values=np.asarray(
                local_bootstrap_values,
                dtype=np.float32,
            ),
            truncated=bool(final_truncated),
            scene_id=int(self._current_info["scene_id"]),
            start_scene_slot=start_scene_slot,
            end_scene_slot=int(self._current_info["scene_slot"]),
        )

    def estimate_value(self, observations: np.ndarray) -> float:
        """计算集中 Critic 对一个联合状态的价值估计。"""
        team_value, _ = self.estimate_values(observations)
        return team_value

    def estimate_values(
        self,
        observations: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """计算团队价值和 19 个逐站本地价值。"""
        tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            critic_values = self.critic(tensor)
        return (
            float(critic_values[0].item()),
            critic_values[1:].cpu().numpy().astype(np.float32),
        )

    def update(self, rollout: RolloutWindow) -> dict[str, float]:
        """使用一个 on-policy 采样窗口执行 PPO 更新。"""
        config = self.training_config
        team_rewards = rollout.rewards_by_agent.mean(axis=1)
        advantages, returns = compute_gae(
            rewards=team_rewards,
            values=rollout.values,
            terminated=rollout.terminated,
            bootstrap_value=rollout.bootstrap_value,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        local_advantages, local_returns = compute_multi_agent_gae(
            rewards=rollout.local_rewards_by_agent,
            values=rollout.local_values,
            terminated=rollout.terminated,
            bootstrap_values=rollout.local_bootstrap_values,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )
        current_actor_advantages = combine_credit_advantages(
            team_advantages=advantages,
            local_advantages=local_advantages,
            local_weight=config.local_advantage_weight,
            team_weight=config.team_advantage_weight,
        )
        returns_tensor = torch.as_tensor(
            returns,
            dtype=torch.float32,
            device=self.device,
        )
        local_returns_tensor = torch.as_tensor(
            local_returns,
            dtype=torch.float32,
            device=self.device,
        )
        joint_observations = torch.as_tensor(
            rollout.observations,
            dtype=torch.float32,
            device=self.device,
        )
        joint_actions = torch.as_tensor(
            rollout.actions,
            dtype=torch.int64,
            device=self.device,
        )

        time_steps = rollout.observations.shape[0]
        actor_observations = joint_observations.reshape(
            time_steps * self.num_agents,
            self.observation_dim,
        )
        actor_masks = torch.as_tensor(
            rollout.action_masks.reshape(
                time_steps * self.num_agents,
                self.action_dim,
            ),
            device=self.device,
        )
        counterfactual_advantage_mean = 0.0
        counterfactual_advantage_std = 0.0
        effective_counterfactual_weight = (
            scheduled_counterfactual_weight(
                target_weight=config.counterfactual_advantage_weight,
                completed_updates=self.update_count,
                warmup_updates=config.counterfactual_warmup_updates,
                ramp_updates=config.counterfactual_ramp_updates,
            )
        )
        mixed_actor_advantages = current_actor_advantages
        if self.counterfactual_critic is not None:
            with torch.no_grad():
                behavior_logits = self.actor(
                    actor_observations,
                    actor_masks,
                )
                behavior_probabilities = torch.softmax(
                    behavior_logits,
                    dim=-1,
                ).reshape(time_steps, self.num_agents, self.action_dim)
                q_values = self.counterfactual_critic(
                    joint_observations,
                    joint_actions,
                )
                counterfactual_advantages = (
                    compute_counterfactual_advantages(
                        q_values=q_values,
                        action_probabilities=behavior_probabilities,
                        selected_actions=joint_actions,
                    )
                )
            counterfactual_array = (
                counterfactual_advantages.cpu().numpy().astype(np.float64)
            )
            counterfactual_advantage_mean = float(
                np.mean(counterfactual_array)
            )
            counterfactual_advantage_std = float(
                np.std(counterfactual_array)
            )
            normalized_counterfactual = (
                counterfactual_array - counterfactual_advantage_mean
            ) / (counterfactual_advantage_std + 1e-8)
            mixed_actor_advantages = (
                (1.0 - effective_counterfactual_weight)
                * current_actor_advantages
                + effective_counterfactual_weight
                * normalized_counterfactual
            )
        actor_actions = torch.as_tensor(
            rollout.actions.reshape(-1),
            dtype=torch.int64,
            device=self.device,
        )
        old_log_probabilities = torch.as_tensor(
            rollout.old_log_probabilities.reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        actor_advantages = torch.as_tensor(
            mixed_actor_advantages.reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )

        actor_losses = []
        critic_losses = []
        team_critic_losses = []
        local_critic_losses = []
        counterfactual_critic_losses = []
        actor_sample_count = time_steps * self.num_agents
        actor_batch_size = min(config.minibatch_size, actor_sample_count)
        critic_batch_size = min(config.minibatch_size, time_steps)

        for _ in range(config.ppo_epochs):
            actor_order = torch.randperm(
                actor_sample_count,
                device=self.device,
            )
            for start in range(0, actor_sample_count, actor_batch_size):
                indices = actor_order[start:start + actor_batch_size]
                logits = self.actor(
                    actor_observations[indices],
                    actor_masks[indices],
                )
                distribution = torch.distributions.Categorical(logits=logits)
                new_log_probabilities = distribution.log_prob(
                    actor_actions[indices]
                )
                probability_ratio = torch.exp(
                    new_log_probabilities - old_log_probabilities[indices]
                )
                unclipped = probability_ratio * actor_advantages[indices]
                clipped = torch.clamp(
                    probability_ratio,
                    1.0 - config.clip_epsilon,
                    1.0 + config.clip_epsilon,
                ) * actor_advantages[indices]
                actor_loss = (
                    -torch.minimum(unclipped, clipped).mean()
                    - config.entropy_coefficient
                    * distribution.entropy().mean()
                )

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    config.max_gradient_norm,
                )
                self.actor_optimizer.step()
                actor_losses.append(float(actor_loss.detach().cpu()))

            critic_order = torch.randperm(time_steps, device=self.device)
            for start in range(0, time_steps, critic_batch_size):
                indices = critic_order[start:start + critic_batch_size]
                predictions = self.critic(joint_observations[indices])
                team_critic_loss = torch.mean(
                    (predictions[:, 0] - returns_tensor[indices]) ** 2
                )
                local_critic_loss = torch.mean(
                    (
                        predictions[:, 1:]
                        - local_returns_tensor[indices]
                    )
                    ** 2
                )
                critic_loss = 0.5 * (
                    team_critic_loss + local_critic_loss
                )
                self.critic_optimizer.zero_grad()
                (config.value_coefficient * critic_loss).backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    config.max_gradient_norm,
                )
                self.critic_optimizer.step()
                critic_losses.append(float(critic_loss.detach().cpu()))
                team_critic_losses.append(
                    float(team_critic_loss.detach().cpu())
                )
                local_critic_losses.append(
                    float(local_critic_loss.detach().cpu())
                )
                if self.counterfactual_critic is not None:
                    counterfactual_predictions = self.counterfactual_critic(
                        joint_observations[indices],
                        joint_actions[indices],
                    )
                    selected_predictions = torch.gather(
                        counterfactual_predictions,
                        dim=-1,
                        index=joint_actions[indices].unsqueeze(-1),
                    ).squeeze(-1)
                    counterfactual_critic_loss = torch.mean(
                        (
                            selected_predictions
                            - returns_tensor[indices, None]
                        )
                        ** 2
                    )
                    self.counterfactual_critic_optimizer.zero_grad()
                    (
                        config.value_coefficient
                        * counterfactual_critic_loss
                    ).backward()
                    nn.utils.clip_grad_norm_(
                        self.counterfactual_critic.parameters(),
                        config.max_gradient_norm,
                    )
                    self.counterfactual_critic_optimizer.step()
                    counterfactual_critic_losses.append(
                        float(counterfactual_critic_loss.detach().cpu())
                    )

        self.update_count += 1
        reward_metrics = {
            f"reward_{name}_mean": float(np.mean(component_values))
            for name, component_values in rollout.reward_components.items()
        }
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "team_critic_loss": float(np.mean(team_critic_losses)),
            "local_critic_loss": float(np.mean(local_critic_losses)),
            "mean_team_reward": float(np.mean(team_rewards)),
            "bootstrap_value": float(rollout.bootstrap_value),
            "local_advantage_weight": config.local_advantage_weight,
            "team_advantage_weight": config.team_advantage_weight,
            "counterfactual_advantage_weight": (
                config.counterfactual_advantage_weight
            ),
            "effective_counterfactual_weight": (
                effective_counterfactual_weight
            ),
            "counterfactual_warmup_updates": (
                config.counterfactual_warmup_updates
            ),
            "counterfactual_ramp_updates": (
                config.counterfactual_ramp_updates
            ),
            "counterfactual_critic_loss": (
                float(np.mean(counterfactual_critic_losses))
                if counterfactual_critic_losses
                else 0.0
            ),
            "counterfactual_advantage_mean": (
                counterfactual_advantage_mean
            ),
            "counterfactual_advantage_std": counterfactual_advantage_std,
            **reward_metrics,
        }

    def train_scene(
        self,
        scene_seed: int | None = None,
    ) -> list[dict]:
        """在同一连续场景中依次采样并更新八个窗口。"""
        self.begin_scene(seed=scene_seed)
        scene_metrics = []
        for _ in range(self.environment_config.windows_per_scene):
            rollout = self.collect_window()
            update_metrics = self.update(rollout)
            scene_metrics.append(
                {
                    **update_metrics,
                    "scene_id": rollout.scene_id,
                    "start_scene_slot": rollout.start_scene_slot,
                    "end_scene_slot": rollout.end_scene_slot,
                    "truncated": rollout.truncated,
                    "terminated": bool(rollout.terminated[-1]),
                    "update_count": self.update_count,
                }
            )
            if rollout.terminated[-1]:
                break
        if not scene_metrics[-1]["terminated"]:
            raise RuntimeError("场景未在配置的窗口数量内终止")
        return scene_metrics

    def overfit_fixed_window(
        self,
        scene_seed: int,
        iterations: int,
    ) -> list[dict]:
        """反复重放同一连续场景的首个采样窗口并执行 MAPPO 更新。"""
        if iterations <= 0:
            raise ValueError("固定窗口过拟合迭代次数必须大于零")
        metrics = []
        for iteration in range(iterations):
            self.begin_scene(seed=scene_seed)
            rollout = self.collect_window()
            if (
                rollout.start_scene_slot != 0
                or rollout.end_scene_slot
                != self.environment_config.slots_per_window
                or not rollout.truncated
                or rollout.terminated[-1]
            ):
                raise RuntimeError("固定窗口过拟合必须重放非终止首窗口")
            metrics.append(
                {
                    **self.update(rollout),
                    "iteration": iteration + 1,
                    "scene_seed": int(scene_seed),
                    "start_scene_slot": rollout.start_scene_slot,
                    "end_scene_slot": rollout.end_scene_slot,
                    "truncated": rollout.truncated,
                    "terminated": bool(rollout.terminated[-1]),
                    "update_count": self.update_count,
                }
            )
        return metrics

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        completed_scenes: int,
    ) -> Path:
        """在场景边界原子保存网络、优化器和随机状态。"""
        if (
            self._current_info is not None
            and self._current_info["scene_slot"]
            != self.environment_config.slots_per_scene
        ):
            raise RuntimeError("只允许在 512 时隙场景边界保存训练断点")
        path = Path(checkpoint_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        training_config = asdict(self.training_config)
        # 设备只影响运行位置，不改变训练实验定义，恢复时允许切换。
        training_config.pop("device")
        counterfactual_enabled = self.counterfactual_critic is not None
        if not counterfactual_enabled:
            # β=0 继续使用旧版断点定义，保证已有基线可以恢复。
            training_config.pop("counterfactual_advantage_weight")
            training_config.pop("counterfactual_action_embedding_dim")
            training_config.pop("counterfactual_warmup_updates")
            training_config.pop("counterfactual_ramp_updates")
        credit_assignment = {
            "mode": self.CREDIT_ASSIGNMENT_MODE,
            "local_advantage_weight": (
                self.training_config.local_advantage_weight
            ),
            "team_advantage_weight": (
                self.training_config.team_advantage_weight
            ),
            "critic_output_dim": self.num_agents + 1,
        }
        if counterfactual_enabled:
            credit_assignment.update(
                {
                    "mode": "hybrid-local-team-counterfactual-v1",
                    "counterfactual_advantage_weight": (
                        self.training_config.counterfactual_advantage_weight
                    ),
                    "counterfactual_action_embedding_dim": (
                        self.training_config.counterfactual_action_embedding_dim
                    ),
                    "counterfactual_warmup_updates": (
                        self.training_config.counterfactual_warmup_updates
                    ),
                    "counterfactual_ramp_updates": (
                        self.training_config.counterfactual_ramp_updates
                    ),
                    "counterfactual_q_shape": [
                        self.num_agents,
                        self.action_dim,
                    ],
                }
            )
        payload = {
            "format_version": 4,
            "algorithm": "blind-search-mappo-smoke",
            "training_config": training_config,
            "credit_assignment": credit_assignment,
            "reward_mode": self.reward_mode,
            "reward_config": (
                asdict(self.observable_reward_config)
                if self.observable_reward_config is not None
                else None
            ),
            "feedback_mode": self.feedback_mode,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "num_agents": self.num_agents,
            "actor_state": self.actor.state_dict(),
            "critic_state": self.critic.state_dict(),
            "actor_optimizer_state": self.actor_optimizer.state_dict(),
            "critic_optimizer_state": self.critic_optimizer.state_dict(),
            "counterfactual_critic_state": (
                self.counterfactual_critic.state_dict()
                if counterfactual_enabled
                else None
            ),
            "counterfactual_critic_optimizer_state": (
                self.counterfactual_critic_optimizer.state_dict()
                if counterfactual_enabled
                else None
            ),
            "update_count": self.update_count,
            "completed_scenes": int(completed_scenes),
            "seed": self.seed,
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "torch_cuda_random_state_all": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
        return path

    def load_checkpoint(self, checkpoint_path: str | Path) -> dict:
        """恢复场景边界断点；恢复后从一个新场景继续训练。"""
        payload = torch.load(
            Path(checkpoint_path),
            map_location=self.device,
            weights_only=False,
        )
        training_config = asdict(self.training_config)
        # 允许把同一实验从 CPU 迁移到 CUDA，其他超参数必须一致。
        training_config.pop("device")
        counterfactual_enabled = self.counterfactual_critic is not None
        if not counterfactual_enabled:
            training_config.pop("counterfactual_advantage_weight")
            training_config.pop("counterfactual_action_embedding_dim")
            training_config.pop("counterfactual_warmup_updates")
            training_config.pop("counterfactual_ramp_updates")
        credit_assignment = {
            "mode": self.CREDIT_ASSIGNMENT_MODE,
            "local_advantage_weight": (
                self.training_config.local_advantage_weight
            ),
            "team_advantage_weight": (
                self.training_config.team_advantage_weight
            ),
            "critic_output_dim": self.num_agents + 1,
        }
        if counterfactual_enabled:
            credit_assignment.update(
                {
                    "mode": "hybrid-local-team-counterfactual-v1",
                    "counterfactual_advantage_weight": (
                        self.training_config.counterfactual_advantage_weight
                    ),
                    "counterfactual_action_embedding_dim": (
                        self.training_config.counterfactual_action_embedding_dim
                    ),
                    "counterfactual_warmup_updates": (
                        self.training_config.counterfactual_warmup_updates
                    ),
                    "counterfactual_ramp_updates": (
                        self.training_config.counterfactual_ramp_updates
                    ),
                    "counterfactual_q_shape": [
                        self.num_agents,
                        self.action_dim,
                    ],
                }
            )
        expected = {
            "format_version": 4,
            "algorithm": "blind-search-mappo-smoke",
            "training_config": training_config,
            "credit_assignment": credit_assignment,
            "reward_mode": self.reward_mode,
            "reward_config": (
                asdict(self.observable_reward_config)
                if self.observable_reward_config is not None
                else None
            ),
            "feedback_mode": self.feedback_mode,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "num_agents": self.num_agents,
        }
        actual = dict(payload)
        actual["feedback_mode"] = payload.get("feedback_mode", "smoke")
        mismatches = [
            f"{key}: 断点={actual.get(key)!r}, 当前={value!r}"
            for key, value in expected.items()
            if actual.get(key) != value
        ]
        if mismatches:
            raise ValueError("训练断点与当前配置不兼容：\n" + "\n".join(mismatches))

        self.actor.load_state_dict(payload["actor_state"])
        self.critic.load_state_dict(payload["critic_state"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer_state"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer_state"])
        if counterfactual_enabled:
            self.counterfactual_critic.load_state_dict(
                payload["counterfactual_critic_state"]
            )
            self.counterfactual_critic_optimizer.load_state_dict(
                payload["counterfactual_critic_optimizer_state"]
            )
        self.update_count = int(payload["update_count"])
        np.random.set_state(payload["numpy_random_state"])
        # map_location 会把断点内所有张量迁往训练设备，但随机状态接口
        # 明确要求 CPU ByteTensor，因此恢复前必须移回 CPU。
        torch.set_rng_state(payload["torch_random_state"].cpu())
        if (
            torch.cuda.is_available()
            and payload.get("torch_cuda_random_state_all") is not None
        ):
            torch.cuda.set_rng_state_all(
                [
                    state.cpu()
                    for state in payload["torch_cuda_random_state_all"]
                ]
            )
        self._current_observations = None
        self._current_info = None
        return {
            "completed_scenes": int(payload["completed_scenes"]),
            "update_count": self.update_count,
            "reward_mode": payload["reward_mode"],
            "feedback_mode": payload.get("feedback_mode", "smoke"),
        }

    def _select_actions(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
        deterministic: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        observation_tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )
        mask_tensor = torch.as_tensor(action_masks, device=self.device)
        with torch.no_grad():
            logits = self.actor(observation_tensor, mask_tensor)
            distribution = torch.distributions.Categorical(logits=logits)
            selected = (
                torch.argmax(logits, dim=-1)
                if deterministic
                else distribution.sample()
            )
            log_probabilities = distribution.log_prob(selected)
        return (
            selected.cpu().numpy().astype(np.int64),
            log_probabilities.cpu().numpy().astype(np.float32),
        )

    def compute_proxy_rewards(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        """仅用执行阶段可见历史构造流程验证用代理奖励。"""
        layout = self.environment.observation_layout
        freshness = observations[:, layout["beam_freshness"]]
        selected_freshness = freshness[np.arange(self.num_agents), actions]
        previous_normalized = observations[
            :,
            layout["previous_action"],
        ][:, 0]
        previous_actions = np.rint(
            previous_normalized * max(self.action_dim - 1, 1)
        ).astype(np.int64)
        repeated = previous_actions == actions
        return (
            self.training_config.coverage_novelty_bonus
            * (1.0 - selected_freshness)
            - self.training_config.immediate_repeat_penalty
            * repeated.astype(np.float32)
        ).astype(np.float32)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    bootstrap_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """计算 GAE；采样窗口截断时使用下一状态价值进行自举。"""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    terminated = np.asarray(terminated, dtype=bool)
    if rewards.ndim != 1:
        raise ValueError("rewards 必须是一维数组")
    if values.shape != rewards.shape or terminated.shape != rewards.shape:
        raise ValueError("rewards、values 和 terminated 必须具有相同形状")

    advantages = np.zeros_like(rewards)
    next_advantage = 0.0
    for step in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(terminated[step])
        next_value = (
            float(bootstrap_value)
            if step == len(rewards) - 1
            else values[step + 1]
        )
        delta = (
            rewards[step]
            + gamma * next_value * nonterminal
            - values[step]
        )
        next_advantage = (
            delta
            + gamma * gae_lambda * nonterminal * next_advantage
        )
        advantages[step] = next_advantage
    returns = advantages + values
    return advantages, returns


def compute_multi_agent_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    bootstrap_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """分别计算每个基站的 GAE，不在信用分配前平均奖励。"""
    reward_array = np.asarray(rewards, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    bootstrap_array = np.asarray(bootstrap_values, dtype=np.float64)
    if reward_array.ndim != 2 or value_array.shape != reward_array.shape:
        raise ValueError("逐站 rewards 和 values 必须是相同形状的二维数组")
    if bootstrap_array.shape != (reward_array.shape[1],):
        raise ValueError("逐站 bootstrap_values 尺寸必须等于基站数量")
    advantages = np.empty_like(reward_array)
    returns = np.empty_like(reward_array)
    for agent in range(reward_array.shape[1]):
        agent_advantages, agent_returns = compute_gae(
            rewards=reward_array[:, agent],
            values=value_array[:, agent],
            terminated=terminated,
            bootstrap_value=float(bootstrap_array[agent]),
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        advantages[:, agent] = agent_advantages
        returns[:, agent] = agent_returns
    return advantages, returns


def combine_credit_advantages(
    team_advantages: np.ndarray,
    local_advantages: np.ndarray,
    local_weight: float,
    team_weight: float,
) -> np.ndarray:
    """标准化并混合团队与逐站 advantage，形成 Actor 信用信号。"""
    team = np.asarray(team_advantages, dtype=np.float64)
    local = np.asarray(local_advantages, dtype=np.float64)
    if team.ndim != 1 or local.ndim != 2 or local.shape[0] != team.size:
        raise ValueError("团队和逐站 advantage 的时间维必须一致")
    if local_weight < 0.0 or team_weight < 0.0:
        raise ValueError("信用混合权重不能为负数")
    total_weight = local_weight + team_weight
    if total_weight <= 0.0:
        raise ValueError("至少需要一个正的信用混合权重")
    normalized_team = (team - np.mean(team)) / (np.std(team) + 1e-8)
    normalized_local = (local - np.mean(local)) / (
        np.std(local) + 1e-8
    )
    return (
        local_weight / total_weight * normalized_local
        + team_weight / total_weight * normalized_team[:, None]
    )


def compute_counterfactual_advantages(
    q_values: torch.Tensor,
    action_probabilities: torch.Tensor,
    selected_actions: torch.Tensor,
) -> torch.Tensor:
    """用策略边际基线计算逐站反事实 advantage。"""
    selected_q_values = torch.gather(
        q_values,
        dim=-1,
        index=selected_actions.unsqueeze(-1),
    ).squeeze(-1)
    policy_baseline = torch.sum(
        action_probabilities * q_values,
        dim=-1,
    )
    return selected_q_values - policy_baseline


def scheduled_counterfactual_weight(
    target_weight: float,
    completed_updates: int,
    warmup_updates: int,
    ramp_updates: int,
) -> float:
    """按已完成更新数计算本次 Actor 使用的反事实信用权重。"""
    if not 0.0 <= target_weight <= 1.0:
        raise ValueError("target_weight 必须位于 [0, 1]")
    if min(completed_updates, warmup_updates, ramp_updates) < 0:
        raise ValueError("更新次数不能为负数")
    if target_weight == 0.0 or completed_updates < warmup_updates:
        return 0.0
    if ramp_updates == 0:
        return float(target_weight)
    ramp_progress = min(
        1.0,
        (completed_updates - warmup_updates + 1) / ramp_updates,
    )
    return float(target_weight * ramp_progress)
