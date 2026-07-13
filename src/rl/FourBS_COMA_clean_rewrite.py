"""
四基站波束调度标准COMA重写版

场景保持旧四基站版本一致：
- 4个基站位于正方形四角：(-300,-300), (-300,300), (300,-300), (300,300)
- 每个基站10个波位，波束中心间隔9度，实际覆盖宽度12度
- 目标随机生成在中心区域，数量15-25，距离50-300 m
- 计算本基站目标回波、邻站直达干扰、邻站目标反射干扰和热噪声

训练：
- 标准COMA：集中式critic，分散式actor
- actor状态：本地观测 + 其他基站上一时刻动作/剩余波束摘要
- critic输入：全局联合状态 + 联合动作，输出每个agent每个动作Q值
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(SCRIPT_DIR, ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

LOCAL_PACKAGES_DIR = os.path.join(SCRIPT_DIR, ".python_packages")
USING_CODEX_RUNTIME = "codex-runtimes" in sys.executable.lower()
USE_LOCAL_PACKAGES = os.environ.get("COMA_USE_LOCAL_PACKAGES", "").lower() in {"1", "true", "yes"}
SKIP_LOCAL_PACKAGES = os.environ.get("COMA_SKIP_LOCAL_PACKAGES", "").lower() in {"1", "true", "yes"}
if (
    os.path.isdir(LOCAL_PACKAGES_DIR)
    and LOCAL_PACKAGES_DIR not in sys.path
    and not SKIP_LOCAL_PACKAGES
    and (USING_CODEX_RUNTIME or USE_LOCAL_PACKAGES)
):
    sys.path.insert(0, LOCAL_PACKAGES_DIR)

from dataclasses import dataclass
from datetime import datetime
import copy
import json
import time
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

plt.rcParams["font.sans-serif"] = [u"SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class SeedManager:
    def __init__(self, base_seed: Optional[int] = None):
        self.base_seed = int(time.time() * 1000) % 2**32 if base_seed is None else int(base_seed)
        self.network_seed = self.base_seed
        self.environment_seed_base = self.base_seed + 100000
        self.training_seed_base = self.base_seed + 200000
        self.evaluation_seed = self.base_seed + 300000
        print(f"种子管理器初始化 - 基础种子: {self.base_seed}")

    def get_network_seed(self) -> int:
        return self.network_seed

    def get_environment_seed(self, episode_id: int) -> int:
        return self.environment_seed_base + episode_id

    def get_training_seed(self, step_id: int) -> int:
        return self.training_seed_base + step_id

    def get_evaluation_seed(self) -> int:
        return self.evaluation_seed


class PhysicalConstants:
    def __init__(self):
        self.J = 4
        self.W = 10
        self.theta_center_spacing = np.radians(9.0)
        self.theta_bw = np.radians(12.0)
        self.fc = 3e9
        self.c = 3e8
        self.wavelength = self.c / self.fc
        self.Pt = 100.0
        self.Gmax = 10 ** (25 / 10)
        self.d = 600.0

        self.N0_dBm = -170.0
        self.NF_dB = 10.0
        self.B = 100e6
        self.NF = 10 ** (self.NF_dB / 10)
        self.N0_W_per_Hz = 10 ** (self.N0_dBm / 10) * 1e-3
        self.Pnoise = self.N0_W_per_Hz * self.B * self.NF

        self.target_num_range = (15, 25)
        self.target_distance_range = (50.0, 300.0)
        self.sigma_i = 5.0
        self.base_stations = np.array(
            [[-300.0, -300.0], [-300.0, 300.0], [300.0, -300.0], [300.0, 300.0]],
            dtype=np.float64,
        )
        self.beam_angles = self._calculate_beam_angles()

    def _calculate_beam_angles(self) -> Dict[int, np.ndarray]:
        beam_angles = {}
        for j, bs_pos in enumerate(self.base_stations):
            center = np.arctan2(-bs_pos[1], -bs_pos[0])
            offsets = (np.arange(self.W) - (self.W - 1) / 2) * self.theta_center_spacing
            beam_angles[j] = (center + offsets) % (2 * np.pi)
        return beam_angles


def wrap_angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def safe_value(x, default=0.0):
    return default if x is None else float(x)


class RadarEnvironment:
    def __init__(self, constants: PhysicalConstants, seed_manager: SeedManager = None):
        self.constants = constants
        self.seed_manager = seed_manager or SeedManager()
        self.episode_counter = 0
        self.J = constants.J
        self.W = constants.W
        self.reset()

    def reset(self) -> Dict:
        np.random.seed(self.seed_manager.get_environment_seed(self.episode_counter))
        self.episode_counter += 1
        self.current_timestep = 0
        self.current_beam = {j: None for j in range(self.J)}
        self.B_rem = {j: set(range(self.W)) for j in range(self.J)}
        self._generate_targets()
        self._precompute_geometry()
        return self._get_global_state()

    def _generate_targets(self):
        q = np.random.randint(self.constants.target_num_range[0], self.constants.target_num_range[1] + 1)
        r_min, r_max = self.constants.target_distance_range
        self.targets = {}
        for i in range(q):
            self.targets[i] = {
                "r": float(np.random.uniform(r_min, r_max)),
                "theta": float(np.random.uniform(0, 2 * np.pi)),
                "sigma": self.constants.sigma_i,
            }
        self.I = list(self.targets.keys())

    def _precompute_geometry(self):
        q = len(self.I)
        base = self.constants.base_stations
        target_xy = np.zeros((q, 2), dtype=np.float64)
        sigma = np.zeros(q, dtype=np.float64)
        for i in self.I:
            t = self.targets[i]
            target_xy[i, 0] = t["r"] * np.cos(t["theta"])
            target_xy[i, 1] = t["r"] * np.sin(t["theta"])
            sigma[i] = t["sigma"]

        self.target_distance = np.zeros((self.J, q), dtype=np.float64)
        self.target_angle = np.zeros((self.J, q), dtype=np.float64)
        for j in range(self.J):
            diff = target_xy - base[j]
            self.target_distance[j] = np.linalg.norm(diff, axis=1)
            self.target_angle[j] = np.mod(np.arctan2(diff[:, 1], diff[:, 0]), 2 * np.pi)

        beam_angles = np.stack([self.constants.beam_angles[j] for j in range(self.J)])
        target_diff = wrap_angle(self.target_angle[:, None, :] - beam_angles[:, :, None])
        self.beam_cover_target = np.abs(target_diff) <= self.constants.theta_bw / 2
        self.gain_to_target = self._antenna_gain(target_diff)

        self.base_distance = np.zeros((self.J, self.J), dtype=np.float64)
        self.base_angle = np.zeros((self.J, self.J), dtype=np.float64)
        for m in range(self.J):
            for j in range(self.J):
                if m == j:
                    continue
                diff = base[j] - base[m]
                self.base_distance[m, j] = np.linalg.norm(diff)
                self.base_angle[m, j] = np.mod(np.arctan2(diff[1], diff[0]), 2 * np.pi)

        base_diff = wrap_angle(self.base_angle[:, None, :] - beam_angles[:, :, None])
        self.gain_to_base = self._antenna_gain(base_diff)
        self.beam_cover_base = np.abs(base_diff) <= self.constants.theta_bw / 2

        coeff_signal = (
            self.constants.Pt
            * sigma[None, None, :]
            * self.constants.wavelength ** 2
            / ((4 * np.pi) ** 3)
        )
        self.signal_power_table = (
            coeff_signal
            * self.gain_to_target ** 2
            / np.maximum(self.target_distance[:, None, :] ** 4, 1e-30)
        )
        self.signal_power_table *= self.beam_cover_target

        direct_coeff = self.constants.Pt * self.constants.wavelength ** 2 / ((4 * np.pi) ** 2)
        self.direct_power_table = np.zeros((self.J, self.W, self.J, self.W), dtype=np.float64)
        for m in range(self.J):
            for j in range(self.J):
                if m == j:
                    continue
                denom = max(self.base_distance[m, j] ** 2, 1e-30)
                tx = self.gain_to_base[m, :, j]
                rx = self.gain_to_base[j, :, m]
                cover = self.beam_cover_base[m, :, j][:, None] & self.beam_cover_base[j, :, m][None, :]
                self.direct_power_table[m, :, j, :] = direct_coeff * tx[:, None] * rx[None, :] / denom * cover

        echo_coeff = (
            self.constants.Pt
            * sigma[None, None, :]
            * self.constants.wavelength ** 2
            / ((4 * np.pi) ** 3)
        )
        self.echo_power_table = np.zeros((self.J, self.W, self.J, self.W, q), dtype=np.float64)
        for m in range(self.J):
            for j in range(self.J):
                if m == j:
                    continue
                denom = np.maximum(self.target_distance[m] ** 2 * self.target_distance[j] ** 2, 1e-30)
                cover = self.beam_cover_target[m, :, :][:, None, :] & self.beam_cover_target[j, :, :][None, :, :]
                power = (
                    echo_coeff
                    * self.gain_to_target[m, :, :][:, None, :]
                    * self.gain_to_target[j, :, :][None, :, :]
                    / denom[None, None, :]
                )
                self.echo_power_table[m, :, j, :, :] = power * cover

    def _antenna_gain(self, angle_diff):
        x = angle_diff / self.constants.theta_bw
        return self.constants.Gmax * np.sinc(x) ** 2

    def evaluate_joint_sinr(self, actions: Dict[int, int]) -> Tuple[float, Dict[int, Optional[float]]]:
        sinr_values = {}
        for j in range(self.J):
            beam = actions[j]
            signal = float(self.signal_power_table[j, beam].sum())
            if signal <= 0:
                sinr_values[j] = None
                continue
            interference = 0.0
            for m in range(self.J):
                if m == j:
                    continue
                other_beam = actions[m]
                interference += self.direct_power_table[m, other_beam, j, beam]
                interference += self.echo_power_table[m, other_beam, j, beam].sum()
            sinr_values[j] = signal / (interference + self.constants.Pnoise)
        valid = [v for v in sinr_values.values() if v is not None]
        return (float(np.mean(valid)) if valid else 1e-12), sinr_values

    def step(self, actions: Dict[int, int], timestep: int):
        self.current_timestep = timestep
        global_sinr, sinr_values = self.evaluate_joint_sinr(actions)
        for j, a in actions.items():
            self.current_beam[j] = int(a)
            self.B_rem[j].discard(int(a))
        done = timestep >= self.W - 1
        return self._get_global_state(), global_sinr, done, {
            "global_sinr": global_sinr,
            "sinr_values": sinr_values,
            "actions": actions.copy(),
        }

    def _get_global_state(self):
        return {
            "timestep": self.current_timestep,
            "targets": self.targets,
            "I": self.I.copy(),
            "B_rem": copy.deepcopy(self.B_rem),
            "current_beam": copy.deepcopy(self.current_beam),
        }


class StateEncoder:
    def __init__(self, constants: PhysicalConstants):
        self.constants = constants

    def state_dim(self):
        return self.constants.W + 2 + self.constants.W + 25 * 3 + (self.constants.J - 1) * self.constants.W * 2

    def encode_observation(self, j: int, global_state: Dict) -> np.ndarray:
        features = []
        t = global_state["timestep"]
        t_onehot = np.zeros(self.constants.W, dtype=np.float32)
        if 0 <= t < self.constants.W:
            t_onehot[t] = 1.0
        features.extend(t_onehot)

        current = global_state["current_beam"][j]
        if current is None:
            features.extend([0.0, 0.0])
        else:
            angle = self.constants.beam_angles[j][current]
            features.extend([np.sin(angle), np.cos(angle)])

        own_mask = self.get_action_mask(j, global_state)
        features.extend(own_mask)

        bs_pos = self.constants.base_stations[j]
        for idx in range(25):
            if idx < len(global_state["I"]):
                target = global_state["targets"][global_state["I"][idx]]
                tx = target["r"] * np.cos(target["theta"])
                ty = target["r"] * np.sin(target["theta"])
                dx, dy = tx - bs_pos[0], ty - bs_pos[1]
                dist = np.sqrt(dx * dx + dy * dy)
                theta = np.arctan2(dy, dx)
                features.extend([np.clip(dist / 900.0, 0.0, 1.0), np.sin(theta), np.cos(theta)])
            else:
                features.extend([0.0, 0.0, 0.0])

        for other in range(self.constants.J):
            if other == j:
                continue
            beam = global_state["current_beam"][other]
            beam_onehot = np.zeros(self.constants.W, dtype=np.float32)
            if beam is not None:
                beam_onehot[int(beam)] = 1.0
            features.extend(beam_onehot)
            other_mask = np.zeros(self.constants.W, dtype=np.float32)
            for b in global_state["B_rem"][other]:
                other_mask[b] = 1.0
            features.extend(other_mask)

        return np.asarray(features, dtype=np.float32)

    def get_action_mask(self, j: int, global_state: Dict) -> np.ndarray:
        mask = np.zeros(self.constants.W, dtype=np.float32)
        for b in global_state["B_rem"][j]:
            mask[b] = 1.0
        return mask


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.out = nn.Linear(256, action_dim)

    def forward(self, state, mask=None):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.out(x)
        if mask is not None:
            logits = logits.masked_fill(mask <= 0.5, -1e9)
        return F.softmax(logits, dim=-1)


class CriticNetwork(nn.Module):
    def __init__(self, joint_state_dim: int, joint_action_dim: int, num_agents: int, action_dim: int):
        super().__init__()
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.fc1 = nn.Linear(joint_state_dim + joint_action_dim + num_agents, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.out = nn.Linear(128, action_dim)

    def forward(self, joint_states, joint_actions):
        batch = joint_states.shape[0]
        states = joint_states.unsqueeze(1).expand(-1, self.num_agents, -1)
        other_actions = joint_actions.unsqueeze(1).expand(-1, self.num_agents, -1).clone()
        for agent_id in range(self.num_agents):
            start = agent_id * self.action_dim
            other_actions[:, agent_id, start:start + self.action_dim] = 0.0
        agent_ids = torch.eye(self.num_agents, device=joint_states.device).unsqueeze(0).expand(batch, -1, -1)
        x = torch.cat([states, other_actions, agent_ids], dim=-1).reshape(batch * self.num_agents, -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.out(x).view(batch, self.num_agents, self.action_dim)


class COMAAgent:
    def __init__(self, agent_id: int, constants: PhysicalConstants, seed_manager: SeedManager, actor_lr: float):
        self.agent_id = agent_id
        self.constants = constants
        self.seed_manager = seed_manager
        torch.manual_seed(seed_manager.get_network_seed() + agent_id)
        self.encoder = StateEncoder(constants)
        self.state_dim = self.encoder.state_dim()
        self.action_dim = constants.W
        self.actor = ActorNetwork(self.state_dim, self.action_dim)
        self.optimizer = optim.AdamW(self.actor.parameters(), lr=actor_lr, weight_decay=1e-5)
        self.current_episode = 0
        self.action_counter = 0
        self.eta_start = 0.02
        self.eta_end = 0.001
        self.eta_decay_episodes = 5000

    def entropy_coef(self):
        p = min(1.0, self.current_episode / max(1, self.eta_decay_episodes))
        return self.eta_start + (self.eta_end - self.eta_start) * p

    def select_action(self, global_state: Dict, deterministic=False):
        state = self.encoder.encode_observation(self.agent_id, global_state)
        mask = self.encoder.get_action_mask(self.agent_id, global_state)
        with torch.no_grad():
            probs = self.actor(torch.FloatTensor(state).unsqueeze(0), torch.FloatTensor(mask).unsqueeze(0)).squeeze(0)
        if deterministic:
            return int(torch.argmax(probs).item())
        torch.manual_seed(self.seed_manager.get_training_seed(self.agent_id * 1_000_000 + self.action_counter))
        self.action_counter += 1
        return int(torch.distributions.Categorical(probs).sample().item())


class COMATrainer:
    def __init__(self, constants=None, use_fixed_seed=False, base_seed=42, actor_lr=1e-4, critic_lr=5e-4):
        self.constants = constants or PhysicalConstants()
        self.seed_manager = SeedManager(base_seed if use_fixed_seed else None)
        print(f"{'固定' if use_fixed_seed else '动态'}种子模式，基础种子: {self.seed_manager.base_seed}")
        self.env = RadarEnvironment(self.constants, self.seed_manager)
        self.agents = {j: COMAAgent(j, self.constants, self.seed_manager, actor_lr) for j in range(self.constants.J)}
        state_dim = self.agents[0].state_dim
        self.critic = CriticNetwork(state_dim * self.constants.J, self.constants.W * self.constants.J, self.constants.J, self.constants.W)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), lr=critic_lr, weight_decay=1e-5)
        self.gamma = 0.99
        self.num_rounds = 3
        self.episodes_per_round = 1000
        self.validation_episodes = 50
        self.log_interval = 100
        self.best_actor_states = None
        self.best_validation_sinr = -float("inf")
        self.training_stats = {
            "episode_rewards": {j: [] for j in range(self.constants.J)},
            "episode_sinr": {j: [] for j in range(self.constants.J)},
            "agent_stats": {j: {"actor_losses": [], "critic_losses": []} for j in range(self.constants.J)},
            "round_rewards": [],
            "round_sinr": [],
        }

    def reward_from_sinr(self, sinr, rr_sinr):
        return float(np.clip((sinr - rr_sinr) / 4000.0, -3.0, 3.0))

    def collect_episode(self):
        for agent in self.agents.values():
            agent.current_episode += 1
        state = self.env.reset()
        states, actions, rewards, dones, global_sinr, agent_sinr = [], [], [], [], [], []
        for t in range(self.constants.W):
            state_arr = np.stack([self.agents[j].encoder.encode_observation(j, state) for j in range(self.constants.J)]).astype(np.float32)
            action_arr = np.array([self.agents[j].select_action(state) for j in range(self.constants.J)], dtype=np.int64)
            action_dict = {j: int(action_arr[j]) for j in range(self.constants.J)}
            rr_actions = {j: t for j in range(self.constants.J)}
            rr_sinr, _ = self.env.evaluate_joint_sinr(rr_actions)
            next_state, sinr, done, info = self.env.step(action_dict, t)
            states.append(state_arr)
            actions.append(action_arr)
            rewards.append(self.reward_from_sinr(sinr, rr_sinr))
            dones.append(float(done))
            global_sinr.append(sinr)
            agent_sinr.append([safe_value(info["sinr_values"].get(j)) for j in range(self.constants.J)])
            state = next_state
            if done:
                break
        return {
            "states": np.stack(states).astype(np.float32),
            "actions": np.stack(actions).astype(np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
            "global_sinr": np.asarray(global_sinr, dtype=np.float32),
            "agent_sinr": np.asarray(agent_sinr, dtype=np.float32),
        }

    def build_tensors(self, ep):
        states = ep["states"]
        actions = ep["actions"]
        T = states.shape[0]
        joint_actions = np.zeros((T, self.constants.J, self.constants.W), dtype=np.float32)
        joint_actions[np.arange(T)[:, None], np.arange(self.constants.J)[None, :], actions] = 1.0
        mask_start = self.constants.W + 2
        mask_end = mask_start + self.constants.W
        return {
            "joint_states": torch.FloatTensor(states.reshape(T, -1)),
            "joint_actions": torch.FloatTensor(joint_actions.reshape(T, -1)),
            "states": torch.FloatTensor(states),
            "actions": torch.LongTensor(actions),
            "masks": torch.FloatTensor(states[:, :, mask_start:mask_end]),
            "rewards": torch.FloatTensor(ep["rewards"]),
            "dones": torch.FloatTensor(ep["dones"]),
        }

    def discounted_returns(self, rewards, dones):
        returns = torch.zeros_like(rewards)
        running = 0.0
        for i in reversed(range(len(rewards))):
            if dones[i] > 0.5:
                running = 0.0
            running = rewards[i] + self.gamma * running
            returns[i] = running
        return returns

    def update(self, ep):
        t = self.build_tensors(ep)
        q = self.critic(t["joint_states"], t["joint_actions"])
        with torch.no_grad():
            returns = self.discounted_returns(t["rewards"], t["dones"])
            targets = returns[:, None].expand(-1, self.constants.J)
        chosen_q = q.gather(2, t["actions"].unsqueeze(-1)).squeeze(-1)
        critic_loss = F.smooth_l1_loss(chosen_q, targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        q_actor = self.critic(t["joint_states"], t["joint_actions"]).detach()
        for j in range(self.constants.J):
            probs = self.agents[j].actor(t["states"][:, j, :], t["masks"][:, j, :])
            action_j = t["actions"][:, j]
            logp = torch.log(probs.gather(1, action_j.unsqueeze(1)).squeeze(1) + 1e-8)
            q_j = q_actor[:, j, :]
            selected_q = q_j.gather(1, action_j.unsqueeze(1)).squeeze(1)
            baseline = torch.sum(probs.detach() * q_j, dim=1)
            adv = torch.clamp(selected_q - baseline, -5.0, 5.0)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            actor_loss = -torch.mean(logp * adv + self.agents[j].entropy_coef() * entropy)
            self.agents[j].optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agents[j].actor.parameters(), 1.0)
            self.agents[j].optimizer.step()
            self.training_stats["agent_stats"][j]["actor_losses"].append(float(actor_loss.item()))
            self.training_stats["agent_stats"][j]["critic_losses"].append(float(critic_loss.item()))

    def snapshot(self):
        return {j: copy.deepcopy(self.agents[j].actor.state_dict()) for j in range(self.constants.J)}

    def restore(self, snapshot):
        for j, state in snapshot.items():
            self.agents[j].actor.load_state_dict(state)

    def evaluate_policy(self, episodes=50, eval_seed=None):
        env = RadarEnvironment(self.constants, SeedManager(eval_seed or self.seed_manager.get_evaluation_seed()))
        ep_sinr, agent_sinr = [], {j: [] for j in range(self.constants.J)}
        for _ in range(episodes):
            state = env.reset()
            sinrs, per_agent = [], []
            for t in range(self.constants.W):
                actions = {j: self.agents[j].select_action(state, deterministic=True) for j in range(self.constants.J)}
                state, sinr, done, info = env.step(actions, t)
                sinrs.append(sinr)
                per_agent.append([safe_value(info["sinr_values"].get(j)) for j in range(self.constants.J)])
                if done:
                    break
            ep_sinr.append(float(np.mean(sinrs)))
            per_agent = np.asarray(per_agent)
            for j in range(self.constants.J):
                agent_sinr[j].append(float(per_agent[:, j].mean()))
        return {
            "mean_sinr": float(np.mean(ep_sinr)),
            "std_sinr": float(np.std(ep_sinr)),
            "episode_sinr_values": ep_sinr,
            "agent_sinr": {j: {"mean": float(np.mean(agent_sinr[j])), "std": float(np.std(agent_sinr[j]))} for j in range(self.constants.J)},
        }

    def evaluate_round_robin(self, episodes=50, eval_seed=None):
        env = RadarEnvironment(self.constants, SeedManager(eval_seed or self.seed_manager.get_evaluation_seed()))
        ep_sinr, agent_sinr = [], {j: [] for j in range(self.constants.J)}
        for _ in range(episodes):
            state = env.reset()
            sinrs, per_agent = [], []
            for t in range(self.constants.W):
                actions = {j: t for j in range(self.constants.J)}
                state, sinr, done, info = env.step(actions, t)
                sinrs.append(sinr)
                per_agent.append([safe_value(info["sinr_values"].get(j)) for j in range(self.constants.J)])
                if done:
                    break
            ep_sinr.append(float(np.mean(sinrs)))
            per_agent = np.asarray(per_agent)
            for j in range(self.constants.J):
                agent_sinr[j].append(float(per_agent[:, j].mean()))
        return {
            "mean_sinr": float(np.mean(ep_sinr)),
            "std_sinr": float(np.std(ep_sinr)),
            "episode_sinr_values": ep_sinr,
            "agent_sinr": {j: {"mean": float(np.mean(agent_sinr[j])), "std": float(np.std(agent_sinr[j]))} for j in range(self.constants.J)},
        }

    def update_best(self, round_idx):
        seed = self.seed_manager.get_evaluation_seed()
        result = self.evaluate_policy(self.validation_episodes, seed)
        rr = self.evaluate_round_robin(self.validation_episodes, seed)
        improvement = (result["mean_sinr"] - rr["mean_sinr"]) / max(abs(rr["mean_sinr"]), 1e-12) * 100
        print(f"  验证集: COMA {result['mean_sinr']:.4f}, RR {rr['mean_sinr']:.4f}, 提升 {improvement:.2f}%")
        if result["mean_sinr"] > self.best_validation_sinr:
            self.best_validation_sinr = result["mean_sinr"]
            self.best_actor_states = self.snapshot()
            print(f"  已更新最佳actor快照: round {round_idx + 1}")

    def train(self):
        print("开始四基站COMA训练...")
        self.update_best(-1)
        for r in range(self.num_rounds):
            rewards, sinrs = [], []
            print(f"\n=== COMA训练轮次 {r + 1}/{self.num_rounds} ===")
            for ep_idx in range(self.episodes_per_round):
                ep = self.collect_episode()
                self.update(ep)
                ep_reward = float(ep["rewards"].sum())
                ep_sinr = float(ep["global_sinr"].mean())
                rewards.append(ep_reward)
                sinrs.append(ep_sinr)
                for j in range(self.constants.J):
                    self.training_stats["episode_rewards"][j].append(ep_reward)
                    self.training_stats["episode_sinr"][j].append(float(ep["agent_sinr"][:, j].mean()))
                if (ep_idx + 1) % self.log_interval == 0:
                    print(f"  Episode {ep_idx + 1}/{self.episodes_per_round} - 奖励 {np.mean(rewards[-self.log_interval:]):.4f}, SINR {np.mean(sinrs[-self.log_interval:]):.4f}")
            self.training_stats["round_rewards"].append(float(np.mean(rewards)))
            self.training_stats["round_sinr"].append(float(np.mean(sinrs)))
            self.update_best(r)
        if self.best_actor_states is not None:
            self.restore(self.best_actor_states)
            print("已恢复最佳actor快照")


def smooth_curve(data, window=50):
    if len(data) < window:
        window = max(1, len(data) // 5)
    return uniform_filter1d(np.asarray(data, dtype=float), size=window)


def plot_training_curves(stats, save_path=os.path.join("outputs", "FourBS_COMA_clean_rewrite", "training_curves.png")):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    colors = ["blue", "red", "green", "orange"]
    for j in range(4):
        if stats["episode_rewards"][j]:
            data = stats["episode_rewards"][j]
            axes[0, 0].plot(data, color=colors[j], alpha=0.2)
            axes[0, 0].plot(smooth_curve(data), color=colors[j], label=f"Agent {j+1}")
        if stats["episode_sinr"][j]:
            data = stats["episode_sinr"][j]
            axes[0, 1].plot(data, color=colors[j], alpha=0.2)
            axes[0, 1].plot(smooth_curve(data), color=colors[j], label=f"Agent {j+1}")
        if stats["agent_stats"][j]["actor_losses"]:
            data = stats["agent_stats"][j]["actor_losses"]
            axes[1, 0].plot(smooth_curve(data, 20), color=colors[j], label=f"Agent {j+1}")
        if stats["agent_stats"][j]["critic_losses"]:
            data = stats["agent_stats"][j]["critic_losses"]
            axes[1, 1].plot(smooth_curve(data, 20), color=colors[j], label=f"Agent {j+1}")
    titles = ["Episode Rewards", "Episode SINR", "Actor Loss", "Critic Loss"]
    for ax, title in zip(axes.ravel(), titles):
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存到: {save_path}")


def run_experiment(use_fixed_seed=False, base_seed=42, eval_episodes=50, save_model=False):
    constants = PhysicalConstants()
    trainer = COMATrainer(constants, use_fixed_seed=use_fixed_seed, base_seed=base_seed)
    trainer.train()
    seed = trainer.seed_manager.get_evaluation_seed()
    coma = trainer.evaluate_policy(eval_episodes, seed)
    rr = trainer.evaluate_round_robin(eval_episodes, seed)
    print("\n" + "=" * 40)
    print("性能对比结果")
    print("=" * 40)
    print(f"COMA平均SINR: {coma['mean_sinr']:.6f} ± {coma['std_sinr']:.6f}")
    print(f"Round-Robin平均SINR: {rr['mean_sinr']:.6f} ± {rr['std_sinr']:.6f}")
    improvement = (coma["mean_sinr"] - rr["mean_sinr"]) / max(abs(rr["mean_sinr"]), 1e-12) * 100
    print(f"性能提升: {improvement:.2f}%")
    paired = np.asarray(coma["episode_sinr_values"]) - np.asarray(rr["episode_sinr_values"])
    print(f"配对胜率: {(paired > 1e-9).mean() * 100:.1f}% ({int((paired > 1e-9).sum())}/{len(paired)})")
    print("\n各基站SINR对比:")
    for j in range(constants.J):
        c = coma["agent_sinr"][j]["mean"]
        r = rr["agent_sinr"][j]["mean"]
        print(f"基站{j+1}: COMA {c:.6f}, RR {r:.6f}, 提升 {(c-r)/max(abs(r),1e-12)*100:.2f}%")
    plot_training_curves(trainer.training_stats)
    if save_model:
        model_dir = os.path.join("outputs", "FourBS_COMA_clean_rewrite", "saved_models", f"fourbs_coma_rewrite_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(model_dir, exist_ok=True)
        for j in range(constants.J):
            torch.save(trainer.agents[j].actor.state_dict(), os.path.join(model_dir, f"actor_agent_{j}.pth"))
        torch.save(trainer.critic.state_dict(), os.path.join(model_dir, "critic.pth"))
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump({"state_dim": trainer.agents[0].state_dim, "action_dim": constants.W}, f, indent=2)
        print(f"模型已保存到: {model_dir}")
    return {"coma": coma, "rr": rr, "stats": trainer.training_stats}


if __name__ == "__main__":
    run_experiment(use_fixed_seed=False, save_model=True)
