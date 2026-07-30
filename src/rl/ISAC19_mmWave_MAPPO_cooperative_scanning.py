"""
毫米波ISAC 19站多基站协同扫描 MAPPO 版本

环境复用 ISAC19_mmWave_COMA_cooperative_scanning.py 中的蜂窝归属模型：
- 每个基站当前工作扇区独立生成目标
- light / medium / heavy 表示每站单扇区目标数 10 / 32 / 64
- 每个目标绑定唯一 serving BS
- 目标SINR、发现率和min SINR只按服务基站计算

算法：
- MAPPO：共享分散actor + 集中式value critic
- Actor输入单基站局部观测，Critic输入19个基站联合观测
- GAE(lambda)估计优势，PPO clipped objective 更新
"""

import os
# 兼容部分Windows环境下 MKL/OpenMP 重复加载的问题，避免torch/scipy同时导入时报错。
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Matplotlib使用本地配置目录和Agg后端，保证无GUI环境下也能保存训练曲线。
os.environ.setdefault("MPLCONFIGDIR", os.path.join(SCRIPT_DIR, ".matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

# 默认不强制加载当前目录的.python_packages，避免只读/锁定包导致PermissionError。
# 如需使用本地依赖，可设置 COMA_USE_LOCAL_PACKAGES=1；如需跳过，可设置 COMA_SKIP_LOCAL_PACKAGES=1。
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

from datetime import datetime
import copy
import json
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# 复用COMA版本中已经验证过的19站毫米波ISAC环境、状态编码器和Round-Robin基线。
# MAPPO脚本只负责算法训练逻辑，蜂窝归属目标生成与SINR/IoT计算仍由环境模块统一维护。
from ISAC19_mmWave_COMA_cooperative_scanning import (
    ISAC19Constants,
    ISAC19Environment,
    RoundRobinBaseline,
    SeedManager,
    StateEncoder,
)

plt.rcParams["font.sans-serif"] = [u"SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class MAPPOActor(nn.Module):
    """分散执行的共享Actor网络。

    19个基站共用同一套策略参数；每个基站输入自己的局部观测，输出128个二维DFT波束动作的概率分布。
    共享Actor能显著减少参数量，也让不同基站在同构蜂窝拓扑中学习同一类扫描规律。
    """

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        # 两层MLP用于从局部观测中提取目标、历史动作、剩余波束等特征。
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        # 输出层对应动作空间：16个水平角 × 8个俯仰角 = 128个候选波束。
        self.out = nn.Linear(256, action_dim)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """返回每个动作的概率，用于采样动作或确定性评估。"""
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        logits = self.out(x)
        if mask is not None:
            logits = logits.masked_fill(mask <= 0.5, -1e9)
        return F.softmax(logits, dim=-1)


class CentralValueCritic(nn.Module):
    """集中训练阶段使用的Value Critic。

    Critic接收19个基站局部观测拼接后的联合观测，只输出一个全局状态价值V(s)。
    MAPPO用它估计优势函数，而不是像COMA那样为每个agent每个动作输出反事实Q值。
    """

    def __init__(self, joint_obs_dim: int):
        super().__init__()
        # 训练样本相对联合观测维度有限，使用适中的网络容量降低过拟合和更新开销。
        self.fc1 = nn.Linear(joint_obs_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.value = nn.Linear(128, 1)

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(joint_obs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.value(x).squeeze(-1)


class MAPPOTrainer:
    """MAPPO训练器：负责采样episode、计算GAE、执行PPO更新、验证和保存模型。"""

    def __init__(
        self,
        constants: ISAC19Constants,
        use_fixed_seed: bool = False,
        base_seed: int = 42,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-4,
        reward_avg_weight: float = 0.35,
        reward_p5_weight: float = 0.45,
        reward_min_weight: float = 0.05,
        discovery_bonus: float = 3.0,
        soft_discovery_bonus: float = 3.0,
        new_discovery_bonus: float = 8.0,
        soft_progress_bonus: float = 4.0,
        iot_penalty_weight: float = 0.5,
        num_rounds: int = 2,
        episodes_per_round: int = 3000,
    ):
        # ---------- 环境与随机种子 ----------
        self.constants = constants
        self.seed_manager = SeedManager(base_seed if use_fixed_seed else None)
        print(f"{'使用固定种子模式' if use_fixed_seed else '使用动态种子模式'}，基础种子: {self.seed_manager.base_seed}")

        # 环境负责目标生成、蜂窝归属、SINR/IoT计算；编码器负责把环境状态转成神经网络输入。
        self.env = ISAC19Environment(constants, self.seed_manager)
        self.encoder = StateEncoder(constants)
        self.obs_dim = self.encoder.state_dim()
        self.joint_obs_dim = self.obs_dim * constants.J
        self.action_dim = constants.W

        # ---------- 网络与优化器 ----------
        # Actor共享参数，Critic集中看联合观测；网络初始化种子与环境种子分离，便于复现实验。
        torch.manual_seed(self.seed_manager.get_network_seed())
        self.actor = MAPPOActor(self.obs_dim, self.action_dim)
        self.critic = CentralValueCritic(self.joint_obs_dim)
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), lr=actor_lr, weight_decay=1e-5)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), lr=critic_lr, weight_decay=1e-5)

        # ---------- MAPPO/PPO核心超参数 ----------
        # gamma控制长期回报，gae_lambda控制优势估计的偏差-方差折中，clip_eps限制策略单次更新幅度。
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_eps = 0.2
        self.entropy_coef = 0.01
        self.value_coef = 0.5
        self.update_epochs = 4
        # ---------- MAPPO训练奖励设计 ----------
        # 在线性域中avg SINR和min SINR可相差十几个数量级，因此先转为dB并计算相对门限裕量。
        # p5作为弱目标的稳定训练代理；绝对min只保留很小权重，避免单个零陷目标支配更新。
        # 这里仅重写MAPPO训练使用的reward，不改变环境评估指标和Round-Robin基线。
        self.reward_avg_weight = reward_avg_weight
        self.reward_p5_weight = reward_p5_weight
        self.reward_min_weight = reward_min_weight
        self.discovery_bonus = discovery_bonus
        self.soft_discovery_bonus = soft_discovery_bonus
        self.new_discovery_bonus = new_discovery_bonus
        self.soft_progress_bonus = soft_progress_bonus
        self.iot_penalty_weight = iot_penalty_weight
        self.sinr_db_floor = -120.0
        self.sinr_db_ceiling = 30.0
        self.sinr_reward_scale = 1.0

        # ---------- 训练与验证配置 ----------
        # round用于分段训练和验证；验证集表现最好的快照会在训练结束后恢复。
        self.num_rounds = num_rounds
        self.episodes_per_round = episodes_per_round
        self.validation_episodes = 50
        self.log_interval = 100
        self.restore_best_model = True
        self.best_actor_state = None
        self.best_critic_state = None
        self.best_validation_score = -float("inf")
        self.best_validation_round = -1
        self.action_counter = 0
        # 断点续训位置指向“下一个尚未训练的episode”。round内累计量也必须保存，
        # 否则从半轮恢复后，round统计和验证时机会与连续训练不一致。
        self.current_round = 0
        self.current_episode = 0
        self.current_round_rewards = []
        self.current_round_min_sinr = []
        self.initial_validation_done = False

        # ---------- 训练曲线记录 ----------
        # 这里只记录绘图和诊断所需的核心指标，避免训练时保存过多中间物理量。
        self.training_stats = {
            "round_rewards": [],
            "round_min_sinr": [],
            "episode_rewards": [],
            "episode_min_sinr": [],
            "episode_avg_sinr": [],
            "episode_discovery_rate": [],
            "actor_losses": [],
            "critic_losses": [],
        }

    def _encode_all_agents(self, global_state: Dict) -> np.ndarray:
        """把当前全局环境状态编码为 [J, obs_dim] 的19个基站局部观测矩阵。"""
        return np.stack([
            self.encoder.encode_observation(j, global_state)
            for j in range(self.constants.J)
        ]).astype(np.float32)

    def _action_masks(self, global_state: Dict, used_actions: np.ndarray = None) -> np.ndarray:
        """生成 [J,W] 动作mask：优先扫描本基站未发现目标附近的波束，并减少同一episode内重复扫同一束。"""
        masks = np.stack([
            self.encoder.get_action_mask(j, global_state)
            for j in range(self.constants.J)
        ]).astype(np.float32)
        if used_actions is None:
            return masks

        masked = masks.copy()
        for j in range(self.constants.J):
            available = masked[j].copy()
            available[used_actions[j] > 0] = 0.0
            if np.any(available):
                masked[j] = available
        return masked

    def _compute_training_reward(self, info: Dict) -> float:
        """计算兼顾总体、弱目标、发现率和IoT的MAPPO训练奖励。

        注意：这里使用环境info中基于服务基站统计的SINR指标，因此仍符合蜂窝归属模型。
        """
        def to_db(value: float) -> float:
            db = 10.0 * np.log10(max(float(value), 1e-12))
            return float(np.clip(db, self.sinr_db_floor, self.sinr_db_ceiling))

        threshold_db = self.constants.sinr_discovery_threshold_db
        avg_margin = np.clip((to_db(info["avg_sinr"]) - threshold_db) / 20.0, -2.0, 2.0)
        p5_margin = np.clip((to_db(info["p5_sinr"]) - threshold_db) / 20.0, -2.0, 2.0)
        min_margin = np.clip((to_db(info["min_sinr"]) - threshold_db) / 40.0, -2.0, 2.0)
        discovery_rate = float(info["discovery_rate"])
        soft_discovery_rate = float(info.get("soft_discovery_rate", discovery_rate))
        new_discovery_rate = float(info.get("new_discovery_rate", 0.0))
        soft_discovery_progress = float(info.get("soft_discovery_progress", 0.0))
        iot_db = 10.0 * np.log10(max(float(info["system_iot"]), 1e-12))
        iot_excess = max(0.0, iot_db - self.constants.iot_limit_db) / 10.0

        sinr_reward = (
            self.reward_avg_weight * avg_margin
            + self.reward_p5_weight * p5_margin
            + self.reward_min_weight * min_margin
        ) / self.sinr_reward_scale
        return float(
            sinr_reward
            + self.discovery_bonus * discovery_rate
            + self.soft_discovery_bonus * soft_discovery_rate
            + self.new_discovery_bonus * new_discovery_rate
            + self.soft_progress_bonus * soft_discovery_progress
            - self.iot_penalty_weight * iot_excess
        )

    def _select_actions(self, obs: np.ndarray, masks: np.ndarray = None, deterministic: bool = False):
        """根据Actor输出选择动作。

        训练时从Categorical分布采样以保持探索；评估时取概率最大的动作，保证结果稳定。
        返回动作和旧策略log_prob，后者是PPO重要性采样比率的基准。
        """
        obs_tensor = torch.FloatTensor(obs)
        mask_tensor = torch.FloatTensor(masks) if masks is not None else None
        with torch.no_grad():
            probs = self.actor(obs_tensor, mask_tensor)
        if deterministic:
            # 确定性评估：每个基站选择当前策略概率最大的波束。
            actions = torch.argmax(probs, dim=-1)
            log_probs = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze(1) + 1e-8)
            return actions.cpu().numpy().astype(np.int64), log_probs.cpu().numpy().astype(np.float32)

        # 训练采样：为每次动作采样生成可控随机种子，便于固定种子模式下复现。
        torch.manual_seed(self.seed_manager.get_training_seed(self.action_counter))
        self.action_counter += 1
        dist = torch.distributions.Categorical(probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return actions.cpu().numpy().astype(np.int64), log_probs.cpu().numpy().astype(np.float32)

    def collect_episode(self) -> Dict[str, np.ndarray]:
        """采集一个完整扫描episode。

        每个时隙保存Actor需要的局部观测/动作/log_prob，以及Critic需要的联合观测/value。
        环境返回的min/avg/p5 SINR、发现率和IoT共同构成训练奖励，并同时用于监控效果。
        """
        global_state = self.env.reset()
        obs_list, joint_obs_list, actions_list, log_probs_list = [], [], [], []
        masks_list = []
        rewards, dones, values = [], [], []
        min_sinr, avg_sinr, p5_sinr, discovery_rate, iot = [], [], [], [], []
        used_actions = np.zeros((self.constants.J, self.constants.W), dtype=np.float32)

        for timestep in range(self.constants.slots_per_episode):
            # 局部观测用于Actor；19个局部观测展平成联合观测，用于集中式Critic。
            obs = self._encode_all_agents(global_state)
            joint_obs = obs.reshape(-1)
            with torch.no_grad():
                value = self.critic(torch.FloatTensor(joint_obs).unsqueeze(0)).item()
            masks = self._action_masks(global_state, used_actions)
            actions, log_probs = self._select_actions(obs, masks=masks, deterministic=False)
            # 环境接口使用{基站id: 波束id}字典，这里从批量动作数组转换过去。
            action_dict = {j: int(actions[j]) for j in range(self.constants.J)}
            next_state, env_reward, done, info = self.env.step(action_dict, timestep)
            # MAPPO使用dB综合奖励训练；env_reward保留为环境原始奖励，当前不进入PPO更新。
            reward = self._compute_training_reward(info)

            obs_list.append(obs)
            joint_obs_list.append(joint_obs)
            actions_list.append(actions)
            log_probs_list.append(log_probs)
            masks_list.append(masks)
            rewards.append(float(reward))
            dones.append(float(done))
            values.append(float(value))
            min_sinr.append(info["min_sinr"])
            avg_sinr.append(info["avg_sinr"])
            p5_sinr.append(info["p5_sinr"])
            discovery_rate.append(info["discovery_rate"])
            iot.append(info["system_iot"])

            global_state = next_state
            used_actions[np.arange(self.constants.J), actions] = 1.0
            if done:
                break

        with torch.no_grad():
            # Bootstrap value：GAE需要最后一个状态的V(s_T)来估计未结束轨迹的尾部价值。
            final_obs = self._encode_all_agents(global_state).reshape(-1)
            final_value = self.critic(torch.FloatTensor(final_obs).unsqueeze(0)).item()

        # 统一转为numpy数组，后续PPO更新可以一次性批量张量化。
        return {
            "obs": np.stack(obs_list).astype(np.float32),
            "joint_obs": np.stack(joint_obs_list).astype(np.float32),
            "actions": np.stack(actions_list).astype(np.int64),
            "old_log_probs": np.stack(log_probs_list).astype(np.float32),
            "masks": np.stack(masks_list).astype(np.float32),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
            "values": np.asarray(values, dtype=np.float32),
            "final_value": np.asarray(final_value, dtype=np.float32),
            "min_sinr": np.asarray(min_sinr, dtype=np.float32),
            "avg_sinr": np.asarray(avg_sinr, dtype=np.float32),
            "p5_sinr": np.asarray(p5_sinr, dtype=np.float32),
            "discovery_rate": np.asarray(discovery_rate, dtype=np.float32),
            "iot": np.asarray(iot, dtype=np.float32),
        }

    def _compute_gae(self, rewards, dones, values, final_value):
        """计算GAE优势和Value训练目标。

        advantage_t 表示当前动作相对Critic基线的好坏；returns_t = advantage_t + V(s_t)
        用于训练Critic。GAE比纯蒙特卡洛回报方差更低，也比一步TD偏差更小。
        """
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_adv = 0.0
        for t in reversed(range(T)):
            # 如果当前步已经done，下一状态价值不再贡献回报。
            next_value = final_value if t == T - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t]
            # TD误差：r + gamma*V(s') - V(s)。
            delta = rewards[t] + self.gamma * next_value * nonterminal - values[t]
            # 反向递推累积lambda-return优势。
            last_adv = delta + self.gamma * self.gae_lambda * nonterminal * last_adv
            advantages[t] = last_adv
        returns = advantages + values
        return advantages.astype(np.float32), returns.astype(np.float32)

    def update_mappo(self, episode: Dict[str, np.ndarray]):
        """用一个episode的数据执行MAPPO更新。

        这里采用on-policy更新：刚采集的轨迹立即用于若干轮PPO优化。
        Actor按[T,J]展开成T*J条样本；Critic按T个联合状态训练一个全局V(s)。
        """
        advantages, returns = self._compute_gae(
            episode["rewards"],
            episode["dones"],
            episode["values"],
            float(episode["final_value"]),
        )
        # 优势归一化能稳定PPO更新，避免奖励尺度变化导致策略梯度过大或过小。
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ---------- Actor训练数据 ----------
        # obs/actions/old_log_probs从 [T,J,...] 展平为 [T*J,...]，一次性训练共享Actor。
        T, J, D = episode["obs"].shape
        obs = torch.FloatTensor(episode["obs"].reshape(T * J, D))
        actions = torch.LongTensor(episode["actions"].reshape(T * J))
        old_log_probs = torch.FloatTensor(episode["old_log_probs"].reshape(T * J))
        masks = torch.FloatTensor(episode["masks"].reshape(T * J, self.action_dim))
        # 全局奖励对应整个系统，每个时隙的优势复制给19个基站动作。
        actor_advantages = torch.FloatTensor(np.repeat(advantages, J))

        # ---------- Critic训练数据 ----------
        # 集中式Critic只看每个时隙的联合观测，目标是GAE得到的return。
        joint_obs = torch.FloatTensor(episode["joint_obs"])
        returns_tensor = torch.FloatTensor(returns)

        last_actor_loss = 0.0
        last_critic_loss = 0.0
        for _ in range(self.update_epochs):
            # 重新计算当前策略下动作的log_prob，用于和采样时的old_log_prob构造PPO比率。
            probs = self.actor(obs, masks)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            # PPO clipped objective：限制新旧策略差异，防止单次更新把策略推得太远。
            ratio = torch.exp(new_log_probs - old_log_probs)
            unclipped = ratio * actor_advantages
            clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * actor_advantages
            # 熵奖励鼓励策略保持探索，避免过早坍缩到少数波束。
            actor_loss = -torch.min(unclipped, clipped).mean() - self.entropy_coef * entropy

            # Critic拟合集中式状态价值；smooth_l1对偶发极端SINR奖励更稳健。
            values = self.critic(joint_obs)
            critic_loss = F.smooth_l1_loss(values, returns_tensor)

            # Actor和Critic分开反传、分开裁剪梯度，减少大梯度导致的训练震荡。
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_optimizer.step()

            last_actor_loss = float(actor_loss.item())
            last_critic_loss = float(critic_loss.item())

        self.training_stats["actor_losses"].append(last_actor_loss)
        self.training_stats["critic_losses"].append(last_critic_loss)

    def evaluate_policy_metrics(self, num_episodes: int, eval_seed: int) -> Dict:
        """在固定评估种子上测试当前策略。

        评估时使用确定性动作，并与Round-Robin共用同一个评估种子，从而做到目标场景一一配对比较。
        """
        eval_env = ISAC19Environment(self.constants, SeedManager(eval_seed))
        metrics = {
            "min_sinr": [],
            "avg_sinr": [],
            "p5_sinr": [],
            "discovery_rate": [],
            "soft_discovery_rate": [],
            "iot": [],
        }
        action_counts = np.zeros(self.action_dim, dtype=np.int64)
        total_action_count = 0
        for _ in range(num_episodes):
            global_state = eval_env.reset()
            last_info = None
            used_actions = np.zeros((self.constants.J, self.action_dim), dtype=np.float32)
            for timestep in range(self.constants.slots_per_episode):
                # 评估环境单独创建，但仍复用同一个StateEncoder，保证观测定义与训练完全一致。
                obs = np.stack([
                    self.encoder.encode_observation(j, global_state)
                    for j in range(self.constants.J)
                ]).astype(np.float32)
                masks = self._action_masks(global_state, used_actions)
                actions, _ = self._select_actions(obs, masks=masks, deterministic=True)
                action_counts += np.bincount(actions, minlength=self.action_dim)
                total_action_count += len(actions)
                action_dict = {j: int(actions[j]) for j in range(self.constants.J)}
                global_state, _, done, info = eval_env.step(action_dict, timestep)
                used_actions[np.arange(self.constants.J), actions] = 1.0
                last_info = info
                if done:
                    break
            # 每个episode最终性能以最后一个时隙累计后的系统指标为准。
            metrics["min_sinr"].append(last_info["min_sinr"])
            metrics["avg_sinr"].append(last_info["avg_sinr"])
            metrics["p5_sinr"].append(last_info["p5_sinr"])
            metrics["discovery_rate"].append(last_info["discovery_rate"])
            metrics["soft_discovery_rate"].append(last_info["soft_discovery_rate"])
            metrics["iot"].append(last_info["system_iot"])
        results = {k: float(np.mean(v)) for k, v in metrics.items()} | {
            f"{k}_std": float(np.std(v)) for k, v in metrics.items()
        } | {"episode_min_sinr_values": metrics["min_sinr"]}
        action_prob = action_counts / max(total_action_count, 1)
        nonzero_prob = action_prob[action_prob > 0]
        results["active_beams"] = int(np.count_nonzero(action_counts))
        results["max_beam_share"] = float(np.max(action_prob)) if action_prob.size else 0.0
        results["beam_entropy"] = float(-np.sum(nonzero_prob * np.log(nonzero_prob)))
        return results

    def _snapshot(self):
        """深拷贝当前Actor/Critic权重，用于保存验证集最优模型。"""
        return copy.deepcopy(self.actor.state_dict()), copy.deepcopy(self.critic.state_dict())

    def _restore(self, snapshot):
        """恢复某个快照权重，通常用于训练结束后回到验证集最优点。"""
        actor_state, critic_state = snapshot
        self.actor.load_state_dict(actor_state)
        self.critic.load_state_dict(critic_state)

    def _validation_score(self, metrics: Dict) -> float:
        """使用与训练目标一致的综合分数选择快照，避免被单个异常最小值绑架。"""
        return self._compute_training_reward({
            "avg_sinr": metrics["avg_sinr"],
            "p5_sinr": metrics["p5_sinr"],
            "min_sinr": metrics["min_sinr"],
            "discovery_rate": metrics["discovery_rate"],
            "soft_discovery_rate": metrics["soft_discovery_rate"],
            "system_iot": metrics["iot"],
        })

    def _update_best_snapshot(self, round_idx: int):
        """在固定验证集上按综合分数选择最佳快照。"""
        metrics = self.evaluate_policy_metrics(self.validation_episodes, self.seed_manager.get_evaluation_seed())
        validation_score = self._validation_score(metrics)
        print(
            f"  验证集: minSINR {metrics['min_sinr']:.4e}, "
            f"avgSINR {metrics['avg_sinr']:.4e}, 发现率 {metrics['discovery_rate']:.2%}, "
            f"IoT {10*np.log10(metrics['iot'] + 1e-12):.2f} dB, "
            f"综合分数 {validation_score:.4f}, 有效波束 {metrics['active_beams']}/{self.action_dim}, "
            f"最大波束占比 {metrics['max_beam_share']:.1%}"
        )
        if validation_score > self.best_validation_score:
            self.best_validation_score = validation_score
            self.best_validation_round = round_idx
            self.best_actor_state, self.best_critic_state = self._snapshot()
            print(f"  已更新最佳MAPPO快照: round {round_idx + 1}")

    def _checkpoint_payload(self) -> Dict:
        """构造可无缝续训的完整状态；普通模型文件只适合推理，checkpoint用于续训。"""
        return {
            "format_version": 1,
            "algorithm": "MAPPO",
            "antenna_model": self.constants.antenna_model,
            "load_mode": self.constants.load_mode,
            "obs_dim": self.obs_dim,
            "joint_obs_dim": self.joint_obs_dim,
            "action_dim": self.action_dim,
            "base_seed": self.seed_manager.base_seed,
            "actor_state": self.actor.state_dict(),
            "critic_state": self.critic.state_dict(),
            "actor_optimizer_state": self.actor_optimizer.state_dict(),
            "critic_optimizer_state": self.critic_optimizer.state_dict(),
            "best_actor_state": self.best_actor_state,
            "best_critic_state": self.best_critic_state,
            "best_validation_score": self.best_validation_score,
            "best_validation_round": self.best_validation_round,
            "training_stats": self.training_stats,
            "current_round": self.current_round,
            "current_episode": self.current_episode,
            "current_round_rewards": self.current_round_rewards,
            "current_round_min_sinr": self.current_round_min_sinr,
            "initial_validation_done": self.initial_validation_done,
            "action_counter": self.action_counter,
            "environment_episode_counter": self.env.episode_counter,
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "num_rounds": self.num_rounds,
            "episodes_per_round": self.episodes_per_round,
        }

    def save_checkpoint(self, checkpoint_path: str) -> str:
        """原子保存checkpoint，避免关机或中断发生在写文件时损坏上一份存档。"""
        checkpoint_path = os.path.abspath(checkpoint_path)
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        temporary_path = checkpoint_path + ".tmp"
        torch.save(self._checkpoint_payload(), temporary_path)
        os.replace(temporary_path, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """恢复网络、优化器、计数器、最佳快照、曲线和随机状态。"""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        expected = {
            "algorithm": "MAPPO",
            "antenna_model": self.constants.antenna_model,
            "load_mode": self.constants.load_mode,
            "obs_dim": self.obs_dim,
            "joint_obs_dim": self.joint_obs_dim,
            "action_dim": self.action_dim,
        }
        mismatches = [
            f"{key}: checkpoint={checkpoint.get(key)!r}, current={value!r}"
            for key, value in expected.items()
            if checkpoint.get(key) != value
        ]
        if mismatches:
            raise ValueError("checkpoint与当前实验配置不兼容：\n  " + "\n  ".join(mismatches))

        self.actor.load_state_dict(checkpoint["actor_state"])
        self.critic.load_state_dict(checkpoint["critic_state"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state"])
        self.best_actor_state = checkpoint["best_actor_state"]
        self.best_critic_state = checkpoint["best_critic_state"]
        self.best_validation_score = float(checkpoint["best_validation_score"])
        self.best_validation_round = int(checkpoint["best_validation_round"])
        self.training_stats = checkpoint["training_stats"]
        self.current_round = int(checkpoint["current_round"])
        self.current_episode = int(checkpoint["current_episode"])
        self.current_round_rewards = list(checkpoint["current_round_rewards"])
        self.current_round_min_sinr = list(checkpoint["current_round_min_sinr"])
        self.initial_validation_done = bool(checkpoint["initial_validation_done"])
        self.action_counter = int(checkpoint["action_counter"])
        self.env.episode_counter = int(checkpoint["environment_episode_counter"])
        np.random.set_state(checkpoint["numpy_random_state"])
        torch.set_rng_state(checkpoint["torch_random_state"])
        if self.current_round >= self.num_rounds:
            print(f"已恢复训练断点: {self.num_rounds}个round已全部完成。")
        else:
            print(
                f"已恢复训练断点: round {self.current_round + 1}/{self.num_rounds}, "
                f"下一个episode {self.current_episode + 1}/{self.episodes_per_round}"
            )

    def train(
        self,
        checkpoint_path: Optional[str] = None,
        checkpoint_interval: int = 100,
    ) -> bool:
        """训练并周期保存断点；返回False表示用户中断，调用方应跳过最终评估。"""
        print("开始ISAC19 MAPPO训练...")
        # 先验证未训练策略，作为best snapshot候选，避免训练变差时没有可恢复模型。
        if not self.initial_validation_done:
            try:
                self._update_best_snapshot(round_idx=-1)
            except KeyboardInterrupt:
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path)
                    print(f"\n检测到Ctrl+C，初始状态断点已保存到: {checkpoint_path}")
                return False
            self.initial_validation_done = True
            if checkpoint_path:
                self.save_checkpoint(checkpoint_path)

        try:
            while self.current_round < self.num_rounds:
                round_idx = self.current_round
                print(f"\n=== MAPPO训练轮次 {round_idx + 1}/{self.num_rounds} ===")
                for ep_idx in range(self.current_episode, self.episodes_per_round):
                    # MAPPO是on-policy算法：采一条episode后立刻用这条episode更新当前策略。
                    ep = self.collect_episode()
                    self.update_mappo(ep)
                    ep_reward = float(np.sum(ep["rewards"]))
                    ep_min_sinr = float(ep["min_sinr"][-1])
                    self.current_round_rewards.append(ep_reward)
                    self.current_round_min_sinr.append(ep_min_sinr)
                    self.training_stats["episode_rewards"].append(ep_reward)
                    self.training_stats["episode_min_sinr"].append(ep_min_sinr)
                    self.training_stats["episode_avg_sinr"].append(float(ep["avg_sinr"][-1]))
                    self.training_stats["episode_discovery_rate"].append(float(ep["discovery_rate"][-1]))
                    # 只有episode及其PPO更新全部完成后才前移断点，确保恢复时不会跳过未完成更新。
                    self.current_episode = ep_idx + 1
                    if self.current_episode % self.log_interval == 0 or ep_idx == self.episodes_per_round - 1:
                        print(
                            f"  Episode {self.current_episode}/{self.episodes_per_round} - "
                            f"最近平均奖励: {np.mean(self.current_round_rewards[-self.log_interval:]):.4f}, "
                            f"minSINR: {np.mean(self.current_round_min_sinr[-self.log_interval:]):.4e}, "
                            f"发现率: {float(ep['discovery_rate'][-1]):.2%}"
                        )
                    if (
                        checkpoint_path
                        and checkpoint_interval > 0
                        and self.current_episode % checkpoint_interval == 0
                    ):
                        self.save_checkpoint(checkpoint_path)
                        print(f"  已自动保存训练断点: {checkpoint_path}")

                # 每个round结束后在固定验证集上评估，避免只看训练曲线产生误判。
                self._update_best_snapshot(round_idx)
                # 如果Ctrl+C恰好发生在round收尾的几行之间，恢复后也不能重复追加统计。
                if len(self.training_stats["round_rewards"]) <= round_idx:
                    self.training_stats["round_rewards"].append(float(np.mean(self.current_round_rewards)))
                    self.training_stats["round_min_sinr"].append(float(np.mean(self.current_round_min_sinr)))
                self.current_round += 1
                self.current_episode = 0
                self.current_round_rewards = []
                self.current_round_min_sinr = []
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path)
        except KeyboardInterrupt:
            if checkpoint_path:
                self.save_checkpoint(checkpoint_path)
                print(f"\n检测到Ctrl+C，训练断点已保存到: {checkpoint_path}")
            else:
                print("\n检测到Ctrl+C；本次未配置checkpoint路径，无法保存续训状态。")
            return False

        if self.restore_best_model and self.best_actor_state is not None:
            self._restore((self.best_actor_state, self.best_critic_state))
            print(f"已恢复最佳MAPPO快照: round {self.best_validation_round + 1}")
        # round结束时已经保存最后训练状态；这里不再用最佳评估权重覆盖checkpoint，
        # 以保证未来追加训练时网络参数与优化器动量仍严格对应。
        print("ISAC19 MAPPO训练完成！")
        return True

    def evaluate(self, num_episodes: int = 50, eval_seed: int = None) -> Dict:
        """对训练完成后的策略做最终评估并打印核心指标。"""
        eval_seed = self.seed_manager.get_evaluation_seed() if eval_seed is None else eval_seed
        print(f"开始评估MAPPO，运行 {num_episodes} 个episodes...")
        results = self.evaluate_policy_metrics(num_episodes, eval_seed)
        print("MAPPO评估结果:")
        print(f"min SINR: {results['min_sinr']:.6e} ± {results['min_sinr_std']:.6e}")
        print(f"avg SINR: {results['avg_sinr']:.6e} ± {results['avg_sinr_std']:.6e}")
        print(f"5% SINR: {results['p5_sinr']:.6e} ± {results['p5_sinr_std']:.6e}")
        print(f"发现率: {results['discovery_rate']:.2%} ± {results['discovery_rate_std']:.2%}")
        print(f"软发现得分: {results['soft_discovery_rate']:.2%} ± {results['soft_discovery_rate_std']:.2%}")
        print(f"IoT: {10*np.log10(results['iot'] + 1e-12):.2f} dB")
        print(
            f"波束使用: {results['active_beams']}/{self.action_dim}, "
            f"最大单波束占比 {results['max_beam_share']:.1%}, 熵 {results['beam_entropy']:.3f}"
        )
        return results

    def save_model(self, save_dir: str = os.path.join("outputs", "ISAC19_mmWave_MAPPO_cooperative_scanning", "saved_models")):
        """保存共享Actor、集中式Critic和实验配置到本脚本专属输出目录。"""
        os.makedirs(save_dir, exist_ok=True)
        model_dir = os.path.join(save_dir, f"isac19_mappo_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(model_dir, exist_ok=True)
        # 分开保存Actor/Critic，方便后续只加载执行策略或继续训练。
        torch.save(self.actor.state_dict(), os.path.join(model_dir, "shared_actor.pth"))
        torch.save(self.critic.state_dict(), os.path.join(model_dir, "central_critic.pth"))
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump({
                "algorithm": "MAPPO",
                "scenario": "ISAC19_mmWave_serving_bs",
                "obs_dim": self.obs_dim,
                "joint_obs_dim": self.joint_obs_dim,
                "action_dim": self.action_dim,
                "load_mode": self.constants.load_mode,
                "targets_per_bs": self.constants.targets_per_sector[self.constants.load_mode],
                "array_shape": [self.constants.array_h, self.constants.array_v],
                "element_spacing_wavelength": self.constants.element_spacing_wavelength,
                "antenna_model": self.constants.antenna_model,
                "element_pattern_power": self.constants.element_pattern_power,
                "back_lobe_attenuation_db": self.constants.back_lobe_attenuation_db,
                "beam_codebook": "2d_dft_phase_only",
                "azimuth_grid_deg": self.constants.azimuth_grid_deg.tolist(),
                "elevation_grid_deg": self.constants.elevation_grid_deg.tolist(),
                "target_height_above_bs_m": [
                    self.constants.target_height_above_bs_min,
                    self.constants.target_height_above_bs_max,
                ],
                "action_mask_top_k": self.constants.action_mask_top_k,
                "discovery_threshold_db": self.constants.sinr_discovery_threshold_db,
                "soft_detection_temperature_db": self.constants.soft_detection_temperature_db,
                "reward_mode": "threshold_margin_p5_soft_discovery_progress_iot",
                "reward_avg_weight": self.reward_avg_weight,
                "reward_p5_weight": self.reward_p5_weight,
                "reward_min_weight": self.reward_min_weight,
                "discovery_bonus": self.discovery_bonus,
                "soft_discovery_bonus": self.soft_discovery_bonus,
                "new_discovery_bonus": self.new_discovery_bonus,
                "soft_progress_bonus": self.soft_progress_bonus,
                "iot_penalty_weight": self.iot_penalty_weight,
                "sinr_reward_scale": self.sinr_reward_scale,
                "num_rounds": self.num_rounds,
                "episodes_per_round": self.episodes_per_round,
            }, f, indent=2)
        print(f"MAPPO模型已保存到: {model_dir}")
        return model_dir


def smooth_curve(data, window=50):
    """对训练曲线做滑动平均，便于观察长期趋势。"""
    if len(data) < window:
        window = max(1, len(data) // 5)
    return uniform_filter1d(np.asarray(data, dtype=float), size=window)


def plot_training_curves(stats, save_path=os.path.join("outputs", "ISAC19_mmWave_MAPPO_cooperative_scanning", "training_curves.png")):
    """绘制MAPPO训练诊断曲线。

    图中同时保留原始曲线和滑动平均曲线：原始曲线反映方差，平滑曲线反映训练趋势。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    # Episode总奖励：观察奖励函数是否整体变好。
    if stats["episode_rewards"]:
        axes[0, 0].plot(stats["episode_rewards"], alpha=0.25)
        axes[0, 0].plot(smooth_curve(stats["episode_rewards"]), linewidth=2)
    axes[0, 0].set_title("Episode Rewards")
    # Episode min SINR：本项目最关注的短板目标性能指标。
    if stats["episode_min_sinr"]:
        axes[0, 1].plot(stats["episode_min_sinr"], alpha=0.25)
        axes[0, 1].plot(smooth_curve(stats["episode_min_sinr"]), linewidth=2)
    axes[0, 1].set_title("Episode min SINR")
    # Actor loss：用于判断PPO策略更新是否过大或趋于停滞。
    if stats["actor_losses"]:
        axes[1, 0].plot(smooth_curve(stats["actor_losses"], 20), linewidth=2)
    axes[1, 0].set_title("Actor Loss")
    # Critic loss：用于判断集中式价值函数是否能稳定拟合return。
    if stats["critic_losses"]:
        axes[1, 1].plot(smooth_curve(stats["critic_losses"], 20), linewidth=2)
    axes[1, 1].set_title("Critic Loss")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"MAPPO训练曲线已保存到: {save_path}")


def run_experiment(
    use_fixed_seed: bool = False,
    base_seed: int = 42,
    actor_lr: float = 1e-4,
    critic_lr: float = 1e-4,
    save_model: bool = False,
    eval_episodes: int = 50,
    load_mode: str = "medium",
    antenna_model: str = "ideal_array",
    experiment_name: str = None,
    auto_resume: bool = True,
    checkpoint_interval: int = 100,
):
    """实验入口：创建场景、训练MAPPO、评估并与Round-Robin基线配对比较。"""
    if experiment_name is None:
        experiment_name = f"ISAC19_mmWave_MAPPO_{antenna_model}"
    output_dir = os.path.join("outputs", experiment_name)
    checkpoint_path = os.path.join(output_dir, "checkpoints", "latest_checkpoint.pt")
    print("=" * 60)
    print("毫米波ISAC 19站多基站协同扫描 MAPPO 实验")
    print("=" * 60)
    # 根据负载模式设置每个基站当前扇区内的目标数量。
    constants = ISAC19Constants()
    constants.load_mode = load_mode
    constants.antenna_model = antenna_model
    per_bs_targets = constants.targets_per_sector[load_mode]
    print(f"基站数量: {constants.J}")
    print(f"动作数: {constants.W}")
    print(f"目标负载: {load_mode} ({per_bs_targets} targets/BS/sector, total {per_bs_targets * constants.J})")
    print(f"天线模型: {constants.antenna_model}")
    print(f"发现门限: {constants.sinr_discovery_threshold_db:.1f} dB")
    if auto_resume and os.path.isfile(checkpoint_path):
        checkpoint_metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        base_seed = int(checkpoint_metadata["base_seed"])
        use_fixed_seed = True
        print(f"发现已有训练断点，将使用原始基础种子 {base_seed} 恢复。")
    trainer = MAPPOTrainer(constants, use_fixed_seed=use_fixed_seed, base_seed=base_seed,
                           actor_lr=actor_lr, critic_lr=critic_lr)
    if auto_resume and os.path.isfile(checkpoint_path):
        trainer.load_checkpoint(checkpoint_path)
    training_completed = trainer.train(
        checkpoint_path=checkpoint_path,
        checkpoint_interval=checkpoint_interval,
    )
    if not training_completed:
        return {
            "interrupted": True,
            "checkpoint_path": checkpoint_path,
            "mappo_results": None,
            "rr_results": None,
            "model_path": None,
        }

    # MAPPO和Round-Robin使用相同评估种子，确保两者面对完全相同的一批目标场景。
    shared_eval_seed = trainer.seed_manager.get_evaluation_seed()
    mappo_results = trainer.evaluate(num_episodes=eval_episodes, eval_seed=shared_eval_seed)
    rr_env = ISAC19Environment(constants, SeedManager(shared_eval_seed))
    rr_results = RoundRobinBaseline(constants).evaluate(num_episodes=eval_episodes, eval_env=rr_env)

    print("\n" + "=" * 40)
    print("MAPPO vs Round-Robin")
    print("=" * 40)
    min_improvement = (mappo_results["min_sinr"] - rr_results["min_sinr"]) / max(abs(rr_results["min_sinr"]), 1e-12) * 100
    avg_improvement = (mappo_results["avg_sinr"] - rr_results["avg_sinr"]) / max(abs(rr_results["avg_sinr"]), 1e-12) * 100
    print(f"min SINR提升: {min_improvement:.2f}%")
    print(f"avg SINR提升: {avg_improvement:.2f}%")
    print(f"MAPPO发现率: {mappo_results['discovery_rate']:.2%}, RR发现率: {rr_results['discovery_rate']:.2%}")
    # 配对胜率按episode逐一比较min SINR，能减少目标随机性对均值比较的干扰。
    paired = np.asarray(mappo_results["episode_min_sinr_values"]) - np.asarray(rr_results["episode_min_sinr_values"])
    tol = np.maximum(1e-12, np.abs(rr_results["episode_min_sinr_values"]) * 1e-9)
    wins = paired > tol
    print(f"配对min SINR胜率: {wins.mean()*100:.1f}% ({wins.sum()}/{len(wins)})")

    plot_training_curves(
        trainer.training_stats,
        save_path=os.path.join(output_dir, "training_curves.png"),
    )
    model_path = trainer.save_model(os.path.join(output_dir, "saved_models")) if save_model else None
    return {"mappo_results": mappo_results, "rr_results": rr_results, "model_path": model_path}


if __name__ == "__main__":
    # 直接运行本脚本时的默认实验配置；调参时通常先用light/medium和较少episode快速验证。
    SAVE_MODEL = True
    LOAD_MODE = "medium"  # light / medium / heavy
    run_experiment(use_fixed_seed=False, save_model=SAVE_MODEL, load_mode=LOAD_MODE)
