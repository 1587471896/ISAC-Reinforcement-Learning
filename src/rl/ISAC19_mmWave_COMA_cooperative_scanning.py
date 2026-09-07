"""
毫米波ISAC多基站协同扫描仿真
标准COMA架构：集中式critic + 分散式actor + 反事实优势

场景：
- 19站蜂窝拓扑：中心站 + 第一圈6站 + 第二圈12站
- 站间距1200 m，工作频率26 GHz，带宽400 MHz
- 三扇区覆盖，当前所有基站使用相同编号扇区
- 16H x 8V平面阵列，二维DFT扫描码本，共128个波位
- 第一版忽略混合波束形成、RF链限制、数字通道自由度和零陷形成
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

from datetime import datetime
import copy
import json
import time
from typing import Dict, List, Optional, Tuple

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
    """分层种子管理器。"""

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


class ISAC19Constants:
    """毫米波ISAC 19站场景常数。"""

    def __init__(self):
        self.J = 19
        self.num_agents = self.J
        self.inter_site_distance = 1200.0
        self.fc = 26e9
        self.c = 3e8
        self.wavelength = self.c / self.fc
        self.bandwidth = 400e6
        self.noise_figure_db = 7.0
        self.k_boltzmann = 1.38064852e-23
        self.temperature = 290.0
        self.noise_power = (
            self.k_boltzmann
            * self.temperature
            * self.bandwidth
            * 10 ** (self.noise_figure_db / 10)
        )

        self.tx_power_w = 10.0
        self.array_h = 16
        self.array_v = 8
        self.element_spacing_wavelength = 0.5
        self.antenna_model = "ideal_array"  # ideal_array / element_pattern
        self.element_pattern_power = 1.5
        self.back_lobe_attenuation_db = 30.0
        self.azimuth_grid_deg = np.linspace(-60.0, 60.0, self.array_h)
        self.elevation_grid_deg = np.linspace(0.0, 60.0, self.array_v)
        self.codebook = self._build_codebook()
        self.codebook_weights = self._build_dft_codebook_weights()
        self.W = len(self.codebook)
        self.action_dim = self.W
        self.action_mask_top_k = {"light": 12, "medium": 24, "heavy": 32}

        self.num_sectors = 3
        self.sector_width_deg = 120.0
        self.sector_boresights_deg = np.array([0.0, 120.0, 240.0])
        self.current_sector = 0

        self.slots_per_episode = 16
        self.load_mode = "medium"
        self.targets_per_sector = {"light": 10, "medium": 32, "heavy": 64}
        self.load_targets = self.targets_per_sector
        self.max_targets_per_bs = 64
        self.target_range_min = 150.0
        self.target_range_max = 1000.0
        # 目标高度按服务基站的相对高度生成，确保目标始终位于基站上方。
        self.target_height_above_bs_min = 5.0
        self.target_height_above_bs_max = 55.0
        self.radar_cross_section = 1.0

        # 当前模型使用单次扫描时隙的接收功率SINR，尚未显式加入脉冲压缩或相干积累增益。
        # 在真实近似单元方向图、150~1000 m目标范围下，-30 dB可使约75%的目标在
        # 无干扰且最佳DFT波束对准时具备可达性，兼顾训练反馈和检测要求。
        self.sinr_discovery_threshold_db = -30.0
        self.sinr_discovery_threshold = 10 ** (self.sinr_discovery_threshold_db / 10)
        self.soft_detection_temperature_db = 4.0
        self.iot_limit_db = 6.0
        self.iot_limit = 10 ** (self.iot_limit_db / 10)
        self.reference_sinr = 1.0

        self.base_stations = self._build_19_site_topology()

    def _build_codebook(self) -> List[Tuple[float, float]]:
        """建立128个二维扫描方向，动作顺序为俯仰优先、水平角在内层变化。"""
        codebook = []
        for el_deg in self.elevation_grid_deg:
            for az_deg in self.azimuth_grid_deg:
                codebook.append((np.radians(az_deg), np.radians(el_deg)))
        return codebook

    @staticmethod
    def _direction_cosines(azimuth: np.ndarray, elevation: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """把方位角/俯仰角转换为水平和垂直阵元轴上的方向余弦。"""
        u_h = np.cos(elevation) * np.sin(azimuth)
        u_v = np.sin(elevation)
        return u_h, u_v

    def steering_vector(self, azimuth: float, elevation: float) -> np.ndarray:
        """返回16H x 8V半波长UPA的单位范数复数导向矢量。"""
        u_h, u_v = self._direction_cosines(np.asarray(azimuth), np.asarray(elevation))
        phase_scale = 2.0 * np.pi * self.element_spacing_wavelength
        horizontal = np.exp(1j * phase_scale * np.arange(self.array_h) * u_h) / np.sqrt(self.array_h)
        vertical = np.exp(1j * phase_scale * np.arange(self.array_v) * u_v) / np.sqrt(self.array_v)
        return np.kron(vertical, horizontal).astype(np.complex128)

    def _build_dft_codebook_weights(self) -> np.ndarray:
        """用量化扫描方向的UPA导向矢量生成二维相移（DFT）码本。"""
        return np.stack([
            self.steering_vector(azimuth, elevation)
            for azimuth, elevation in self.codebook
        ])

    def dft_beam_gain(
        self,
        beam_azimuth: np.ndarray,
        beam_elevation: np.ndarray,
        direction_azimuth: np.ndarray,
        direction_elevation: np.ndarray,
    ) -> np.ndarray:
        """计算 N|w^H a|^2；使用阵列因子闭式表达式避免重复构造复数矢量。"""
        beam_u_h, beam_u_v = self._direction_cosines(beam_azimuth, beam_elevation)
        direction_u_h, direction_u_v = self._direction_cosines(direction_azimuth, direction_elevation)
        delta_h = direction_u_h - beam_u_h
        delta_v = direction_u_v - beam_u_v

        spacing = self.element_spacing_wavelength
        gain_h = np.square(
            np.sinc(self.array_h * spacing * delta_h) / np.sinc(spacing * delta_h)
        )
        gain_v = np.square(
            np.sinc(self.array_v * spacing * delta_v) / np.sinc(spacing * delta_v)
        )
        gain = (self.array_h * self.array_v) * gain_h * gain_v
        return np.maximum(np.real(gain), 1e-12)

    def element_pattern_gain(
        self,
        direction_azimuth: np.ndarray,
        direction_elevation: np.ndarray,
    ) -> np.ndarray:
        """简化单元方向图：前向余弦方向性 + 背向额外衰减。

        当前DFT码本仍由阵列因子决定；这个函数只描述单个阵元/阵面本身更偏向前方辐射。
        因此 total_gain = array_factor_gain * element_pattern_gain。
        """
        # 使用|cos(az)|描述前后半空间的基础形状，再对后半空间施加有限背瓣衰减。
        # 不能先把后向cos截断为0，否则30 dB配置会退化成数值下限，产生不现实的120 dB抑制。
        pattern_shape = (
            np.abs(np.cos(direction_azimuth)) ** self.element_pattern_power
            * np.maximum(np.cos(direction_elevation), 0.0) ** self.element_pattern_power
        )
        back_atten = 10 ** (-self.back_lobe_attenuation_db / 10.0)
        is_back = np.abs(direction_azimuth) > (np.pi / 2.0)
        gain = np.where(is_back, pattern_shape * back_atten, pattern_shape)
        return np.maximum(np.real(gain), 1e-12)

    def antenna_gain(
        self,
        beam_azimuth: np.ndarray,
        beam_elevation: np.ndarray,
        direction_azimuth: np.ndarray,
        direction_elevation: np.ndarray,
    ) -> np.ndarray:
        """按配置返回天线总增益。

        ideal_array: 只使用理想DFT阵列因子，保留前后镜像。
        element_pattern: 在DFT阵列因子上乘简化单元方向图，压低背瓣。
        """
        array_gain = self.dft_beam_gain(
            beam_azimuth,
            beam_elevation,
            direction_azimuth,
            direction_elevation,
        )
        if self.antenna_model == "ideal_array":
            return array_gain
        if self.antenna_model == "element_pattern":
            return array_gain * self.element_pattern_gain(direction_azimuth, direction_elevation)
        raise ValueError(f"未知天线模型: {self.antenna_model}")

    def _build_19_site_topology(self) -> np.ndarray:
        coords = []
        radius = 2
        for q in range(-radius, radius + 1):
            for r in range(-radius, radius + 1):
                s = -q - r
                if max(abs(q), abs(r), abs(s)) <= radius:
                    x = self.inter_site_distance * (q + r / 2.0)
                    y = self.inter_site_distance * (np.sqrt(3) / 2.0) * r
                    ring = max(abs(q), abs(r), abs(s))
                    coords.append((ring, x, y))
        coords.sort(key=lambda item: (item[0], np.arctan2(item[2], item[1])))
        return np.array([[x, y, 25.0] for _, x, y in coords], dtype=np.float64)


PhysicalConstants = ISAC19Constants


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def safe_mean(values: List[float], default: float = 0.0) -> float:
    return float(np.mean(values)) if values else default


class ISAC19Environment:
    """19站毫米波ISAC协同扫描环境。"""

    def __init__(self, constants: ISAC19Constants, seed_manager: SeedManager = None):
        self.constants = constants
        self.seed_manager = seed_manager or SeedManager()
        self.episode_counter = 0
        self.current_slot = 0
        self.previous_actions = np.full(self.constants.J, -1, dtype=np.int64)
        self.discovered_targets = None
        self.best_target_sinr = None
        self.targets = None
        self.serving_bs = None
        self.target_features_by_agent = None

    def reset(self, load_mode: Optional[str] = None) -> Dict:
        env_seed = self.seed_manager.get_environment_seed(self.episode_counter)
        np.random.seed(env_seed)
        self.episode_counter += 1
        self.current_slot = 0
        self.previous_actions = np.full(self.constants.J, -1, dtype=np.int64)
        self.load_mode = load_mode or self.constants.load_mode
        self._generate_targets()
        self._precompute_target_geometry()
        self.discovered_targets = np.zeros(len(self.targets), dtype=bool)
        self.best_target_sinr = np.zeros(len(self.targets), dtype=np.float64)
        return self._get_global_state()

    def _generate_targets(self):
        targets_per_bs = self.constants.targets_per_sector[self.load_mode]
        target_counts = np.full(self.constants.J, targets_per_bs, dtype=np.int64)
        serving_bs = np.repeat(np.arange(self.constants.J, dtype=np.int64), target_counts)
        sector_boresight = np.radians(self.constants.sector_boresights_deg[self.constants.current_sector])
        rel_az = np.random.uniform(
            -np.radians(self.constants.sector_width_deg / 2),
            np.radians(self.constants.sector_width_deg / 2),
            size=len(serving_bs),
        )
        ranges = np.random.uniform(
            self.constants.target_range_min,
            self.constants.target_range_max,
            size=len(serving_bs),
        )
        height_above_bs = np.random.uniform(
            self.constants.target_height_above_bs_min,
            self.constants.target_height_above_bs_max,
            size=len(serving_bs),
        )
        bs_xy = self.constants.base_stations[serving_bs, :2]
        heights = self.constants.base_stations[serving_bs, 2] + height_above_bs
        az = sector_boresight + rel_az
        x = bs_xy[:, 0] + ranges * np.cos(az)
        y = bs_xy[:, 1] + ranges * np.sin(az)
        self.targets = np.stack([x, y, heights], axis=1).astype(np.float64)
        self.serving_bs = serving_bs.astype(np.int64)
        permutation = np.random.permutation(len(self.targets))
        self.targets = self.targets[permutation]
        self.serving_bs = self.serving_bs[permutation]

    def _precompute_target_geometry(self):
        bs = self.constants.base_stations
        targets = self.targets
        diff = targets[None, :, :] - bs[:, None, :]
        horizontal = np.linalg.norm(diff[:, :, :2], axis=2)
        distance = np.linalg.norm(diff, axis=2)
        azimuth = np.arctan2(diff[:, :, 1], diff[:, :, 0])
        elevation = np.arctan2(diff[:, :, 2], np.maximum(horizontal, 1e-9))
        self.bs_target_distance = distance
        self.bs_target_azimuth = azimuth
        self.bs_target_elevation = elevation

        bs_diff = bs[None, :, :] - bs[:, None, :]
        bs_horizontal = np.linalg.norm(bs_diff[:, :, :2], axis=2)
        self.bs_distance = np.linalg.norm(bs_diff, axis=2)
        self.bs_azimuth = np.arctan2(bs_diff[:, :, 1], bs_diff[:, :, 0])
        self.bs_elevation = np.arctan2(bs_diff[:, :, 2], np.maximum(bs_horizontal, 1e-9))

    def _array_gain(
        self,
        beam_azimuth: np.ndarray,
        beam_elevation: np.ndarray,
        absolute_direction_azimuth: np.ndarray,
        direction_elevation: np.ndarray,
    ) -> np.ndarray:
        """按当前扇区坐标计算二维DFT码字对给定方向的阵列功率增益。"""
        sector_boresight = np.radians(
            self.constants.sector_boresights_deg[self.constants.current_sector]
        )
        relative_direction_azimuth = wrap_angle(absolute_direction_azimuth - sector_boresight)
        return self.constants.antenna_gain(
            beam_azimuth,
            beam_elevation,
            relative_direction_azimuth,
            direction_elevation,
        )

    def evaluate_joint_actions(self, actions: Dict[int, int]) -> Dict:
        J = self.constants.J
        Q = len(self.targets)
        beam_az = np.zeros(J, dtype=np.float64)
        beam_el = np.zeros(J, dtype=np.float64)
        for j in range(J):
            beam_az[j], beam_el[j] = self.constants.codebook[int(actions[j])]

        target_gain = np.zeros((J, Q), dtype=np.float64)
        for j in range(J):
            target_gain[j] = self._array_gain(
                beam_az[j],
                beam_el[j],
                self.bs_target_azimuth[j],
                self.bs_target_elevation[j],
            )

        lam = self.constants.wavelength
        pt = self.constants.tx_power_w
        sigma = self.constants.radar_cross_section
        noise = self.constants.noise_power

        signal = (
            pt
            * (target_gain ** 2)
            * (lam ** 2)
            * sigma
            / (((4 * np.pi) ** 3) * np.maximum(self.bs_target_distance ** 4, 1e-18))
        )

        direct_interference = np.zeros((J, Q), dtype=np.float64)
        echo_interference = np.zeros((J, Q), dtype=np.float64)
        receiver_direct_interference = np.zeros(J, dtype=np.float64)
        receiver_echo_interference = np.zeros(J, dtype=np.float64)

        for m in range(J):
            for j in range(J):
                if m == j:
                    continue
                tx_gain_to_bs = self._array_gain(
                    beam_az[m],
                    beam_el[m],
                    self.bs_azimuth[m, j],
                    self.bs_elevation[m, j],
                )
                rx_gain_from_m = self._array_gain(
                    beam_az[j],
                    beam_el[j],
                    self.bs_azimuth[j, m],
                    self.bs_elevation[j, m],
                )
                dpi = (
                    pt
                    * tx_gain_to_bs
                    * rx_gain_from_m
                    * (lam / (4 * np.pi * max(self.bs_distance[m, j], 1.0))) ** 2
                )
                direct_interference[j, :] += dpi
                receiver_direct_interference[j] += dpi

                echo = (
                    pt
                    * target_gain[m]
                    * target_gain[j]
                    * (lam ** 2)
                    * sigma
                    / (((4 * np.pi) ** 3)
                       * np.maximum((self.bs_target_distance[m] ** 2)
                                    * (self.bs_target_distance[j] ** 2), 1e-18))
                )
                echo_interference[j] += echo
                receiver_echo_interference[j] += float(np.sum(echo))

        receiver_interference = receiver_direct_interference + receiver_echo_interference
        sinr_by_agent_target = signal / (direct_interference + echo_interference + noise)
        target_indices = np.arange(Q)
        serving_sinr = sinr_by_agent_target[self.serving_bs, target_indices]
        discovered_now = serving_sinr >= self.constants.sinr_discovery_threshold
        iot_by_agent = (receiver_interference + noise) / noise

        return {
            "target_sinr": serving_sinr,
            "sinr_by_agent_target": sinr_by_agent_target,
            "serving_bs": self.serving_bs.copy(),
            "targets_per_bs": np.bincount(self.serving_bs, minlength=self.constants.J),
            "discovered_now": discovered_now,
            "direct_interference_by_agent_target": direct_interference,
            "echo_interference_by_agent_target": echo_interference,
            "receiver_direct_interference": receiver_direct_interference,
            "receiver_echo_interference": receiver_echo_interference,
            "receiver_total_interference": receiver_interference,
            "iot_by_agent": iot_by_agent,
            "system_iot": float(np.mean(iot_by_agent)),
            "avg_sinr": float(np.mean(serving_sinr)),
            "min_sinr": float(np.min(serving_sinr)) if Q > 0 else 0.0,
            "p5_sinr": float(np.percentile(serving_sinr, 5)) if Q > 0 else 0.0,
        }

    def _soft_detection_scores(self, target_sinr: np.ndarray) -> np.ndarray:
        """把硬SINR门限平滑为[0,1]接近度，使门限以下的改善也能形成奖励。"""
        sinr_db = 10.0 * np.log10(np.maximum(np.asarray(target_sinr), 1e-12))
        scaled_margin = (
            sinr_db - self.constants.sinr_discovery_threshold_db
        ) / self.constants.soft_detection_temperature_db
        scaled_margin = np.clip(scaled_margin, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-scaled_margin))

    def _update_detection_progress(
        self,
        target_sinr: np.ndarray,
        discovered_now: np.ndarray,
    ) -> Dict:
        """更新累计发现状态，并区分首次发现与重复照射。"""
        previous_soft_rate = float(np.mean(self._soft_detection_scores(self.best_target_sinr)))
        newly_discovered = np.asarray(discovered_now, dtype=bool) & ~self.discovered_targets

        self.discovered_targets |= np.asarray(discovered_now, dtype=bool)
        self.best_target_sinr = np.maximum(self.best_target_sinr, np.asarray(target_sinr))

        soft_rate = float(np.mean(self._soft_detection_scores(self.best_target_sinr)))
        return {
            "newly_discovered": newly_discovered,
            "new_discovery_rate": float(np.mean(newly_discovered)),
            "soft_discovery_rate": soft_rate,
            "soft_discovery_progress": max(0.0, soft_rate - previous_soft_rate),
        }

    def _reward(self, metrics: Dict) -> float:
        discovered_rate = float(np.mean(self.discovered_targets))
        threshold_db = self.constants.sinr_discovery_threshold_db
        p5_db = 10.0 * np.log10(metrics["p5_sinr"] + 1e-12)
        avg_db = 10.0 * np.log10(metrics["avg_sinr"] + 1e-12)
        p5_margin = np.clip((p5_db - threshold_db) / 20.0, -2.0, 2.0)
        avg_margin = np.clip((avg_db - threshold_db) / 20.0, -2.0, 2.0)
        iot_penalty = max(0.0, np.log10(metrics["system_iot"] / self.constants.iot_limit + 1e-12))
        reward = (
            6.0 * metrics["new_discovery_rate"]
            + 3.0 * metrics["soft_discovery_progress"]
            + 1.5 * metrics["soft_discovery_rate"]
            + 1.5 * discovered_rate
            + 0.5 * p5_margin
            + 0.25 * avg_margin
            - 1.0 * iot_penalty
        )
        return float(np.clip(reward, -5.0, 5.0))

    def step(self, actions: Dict[int, int], timestep: int) -> Tuple[Dict, float, bool, Dict]:
        self.current_slot = timestep
        metrics = self.evaluate_joint_actions(actions)
        metrics.update(self._update_detection_progress(
            metrics["target_sinr"],
            metrics["discovered_now"],
        ))
        cumulative_metrics = {
            "avg_sinr": float(np.mean(self.best_target_sinr)),
            "min_sinr": float(np.min(self.best_target_sinr)) if len(self.best_target_sinr) > 0 else 0.0,
            "p5_sinr": float(np.percentile(self.best_target_sinr, 5)) if len(self.best_target_sinr) > 0 else 0.0,
            "best_target_sinr": self.best_target_sinr.copy(),
            "instant_avg_sinr": metrics["avg_sinr"],
            "instant_min_sinr": metrics["min_sinr"],
            "instant_p5_sinr": metrics["p5_sinr"],
        }
        metrics.update(cumulative_metrics)
        reward = self._reward(metrics)
        self.previous_actions = np.array([actions[j] for j in range(self.constants.J)], dtype=np.int64)
        done = timestep >= self.constants.slots_per_episode - 1
        next_state = self._get_global_state()
        info = {
            **metrics,
            "discovery_rate": float(np.mean(self.discovered_targets)),
            "actions": actions.copy(),
        }
        return next_state, reward, done, info

    def _get_global_state(self) -> Dict:
        return {
            "slot": self.current_slot,
            "sector": self.constants.current_sector,
            "previous_actions": self.previous_actions.copy(),
            "targets": self.targets.copy(),
            "serving_bs": self.serving_bs.copy(),
            "targets_per_bs": np.bincount(self.serving_bs, minlength=self.constants.J),
            "discovered_targets": self.discovered_targets.copy() if self.discovered_targets is not None else None,
            "best_target_sinr": self.best_target_sinr.copy() if self.best_target_sinr is not None else None,
            "load_mode": self.load_mode,
        }


RadarEnvironment = ISAC19Environment


class StateEncoder:
    """分散式actor观测编码。"""

    def __init__(self, constants: ISAC19Constants):
        self.constants = constants

    def state_dim(self) -> int:
        return (
            self.constants.slots_per_episode
            + 2
            + self.constants.num_sectors
            + self.constants.W
            + self.constants.max_targets_per_bs * 4
            + (self.constants.J - 1) * 2
        )

    def encode_observation(self, j: int, global_state: Dict) -> np.ndarray:
        features = []
        slot = int(global_state["slot"])
        slot_onehot = np.zeros(self.constants.slots_per_episode, dtype=np.float32)
        if 0 <= slot < self.constants.slots_per_episode:
            slot_onehot[slot] = 1.0
        features.extend(slot_onehot)

        pos = self.constants.base_stations[j, :2] / (2.5 * self.constants.inter_site_distance)
        features.extend(pos.astype(np.float32))

        sector_onehot = np.zeros(self.constants.num_sectors, dtype=np.float32)
        sector_onehot[int(global_state["sector"])] = 1.0
        features.extend(sector_onehot)

        prev_action = int(global_state["previous_actions"][j])
        prev_onehot = np.zeros(self.constants.W, dtype=np.float32)
        if 0 <= prev_action < self.constants.W:
            prev_onehot[prev_action] = 1.0
        features.extend(prev_onehot)

        bs_pos = self.constants.base_stations[j]
        target_features = []
        targets = global_state["targets"]
        serving_bs = global_state["serving_bs"]
        local_targets = targets[serving_bs == j]
        for idx in range(self.constants.max_targets_per_bs):
            if idx < len(local_targets):
                diff = local_targets[idx] - bs_pos
                horizontal = np.linalg.norm(diff[:2])
                distance = np.linalg.norm(diff)
                azimuth = np.arctan2(diff[1], diff[0])
                elevation = np.arctan2(diff[2], max(horizontal, 1e-9))
                target_features.extend([
                    np.clip(distance / 2500.0, 0.0, 1.0),
                    np.sin(azimuth),
                    np.cos(azimuth),
                    np.clip(elevation / np.radians(60.0), 0.0, 1.0),
                ])
            else:
                target_features.extend([0.0, 0.0, 0.0, 0.0])
        features.extend(target_features)

        for other in range(self.constants.J):
            if other == j:
                continue
            action = int(global_state["previous_actions"][other])
            if 0 <= action < self.constants.W:
                az, el = self.constants.codebook[action]
                features.extend([az / np.radians(60.0), el / np.radians(60.0)])
            else:
                features.extend([0.0, 0.0])

        return np.asarray(features, dtype=np.float32)

    def get_action_mask(self, j: int, global_state: Dict) -> np.ndarray:
        targets = global_state["targets"]
        serving_bs = global_state["serving_bs"]
        discovered = global_state.get("discovered_targets")
        local_indices = np.flatnonzero(serving_bs == j)
        if discovered is not None:
            pending_indices = local_indices[~discovered[local_indices]]
            if len(pending_indices) > 0:
                local_indices = pending_indices
        if len(local_indices) == 0:
            return np.ones(self.constants.W, dtype=np.float32)

        local_targets = targets[local_indices]
        bs_pos = self.constants.base_stations[j]
        diff = local_targets - bs_pos
        horizontal = np.linalg.norm(diff[:, :2], axis=1)
        target_az = wrap_angle(np.arctan2(diff[:, 1], diff[:, 0]))
        sector_boresight = np.radians(self.constants.sector_boresights_deg[self.constants.current_sector])
        target_rel_az = wrap_angle(target_az - sector_boresight)
        target_el = np.arctan2(diff[:, 2], np.maximum(horizontal, 1e-9))

        beam_angles = np.asarray(self.constants.codebook, dtype=np.float64)
        gains = self.constants.antenna_gain(
            beam_angles[:, 0, None],
            beam_angles[:, 1, None],
            target_rel_az[None, :],
            target_el[None, :],
        )

        # 远距离及历史最佳SINR较低的目标获得更高权重，避免mask只偏向容易覆盖的近目标。
        target_weights = 1.0 + np.clip(horizontal / self.constants.target_range_max, 0.0, 1.0)
        best_target_sinr = global_state.get("best_target_sinr")
        if best_target_sinr is not None:
            best_db = 10.0 * np.log10(np.maximum(best_target_sinr[local_indices], 1e-12))
            weakness = 1.0 + np.clip(
                (self.constants.sinr_discovery_threshold_db - best_db) / 40.0,
                0.0,
                2.0,
            )
            target_weights *= weakness

        scores = gains @ target_weights
        top_k = min(
            self.constants.action_mask_top_k.get(global_state.get("load_mode", "medium"), 24),
            self.constants.W,
        )
        selected_actions = np.argpartition(scores, -top_k)[-top_k:]
        mask = np.zeros(self.constants.W, dtype=np.float32)
        mask[selected_actions] = 1.0
        return mask


class ActorNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.output = nn.Linear(256, action_dim)

    def forward(self, state: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.output(x)
        if mask is not None:
            logits = logits.masked_fill(mask <= 0.5, -1e9)
        return F.softmax(logits, dim=-1)


class CriticNetwork(nn.Module):
    """集中式critic：Q_i(s, a_-i, a_i)。"""

    def __init__(self, joint_state_dim: int, joint_action_dim: int, num_agents: int, action_dim: int):
        super().__init__()
        self.num_agents = num_agents
        self.action_dim = action_dim
        input_dim = joint_state_dim + joint_action_dim + num_agents
        self.fc1 = nn.Linear(input_dim, 768)
        self.fc2 = nn.Linear(768, 384)
        self.fc3 = nn.Linear(384, 192)
        self.output = nn.Linear(192, action_dim)

    def forward(self, joint_states: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        batch_size = joint_states.size(0)
        states = joint_states.unsqueeze(1).expand(-1, self.num_agents, -1)
        other_actions = joint_actions.unsqueeze(1).expand(-1, self.num_agents, -1).clone()
        for agent_id in range(self.num_agents):
            start = agent_id * self.action_dim
            end = start + self.action_dim
            other_actions[:, agent_id, start:end] = 0.0
        agent_ids = torch.eye(self.num_agents, device=joint_states.device).unsqueeze(0).expand(batch_size, -1, -1)
        critic_inputs = torch.cat([states, other_actions, agent_ids], dim=-1)
        critic_inputs = critic_inputs.reshape(batch_size * self.num_agents, -1)
        x = F.relu(self.fc1(critic_inputs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.output(x).view(batch_size, self.num_agents, self.action_dim)


class ISACAgent:
    def __init__(self, agent_id: int, constants: ISAC19Constants, seed_manager: SeedManager, actor_lr: float):
        self.agent_id = agent_id
        self.constants = constants
        self.seed_manager = seed_manager
        torch.manual_seed(seed_manager.get_network_seed() + agent_id)
        self.state_encoder = StateEncoder(constants)
        self.state_dim = self.state_encoder.state_dim()
        self.action_dim = constants.W
        self.actor = ActorNetwork(self.state_dim, self.action_dim)
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), lr=actor_lr, weight_decay=1e-5)
        self.eta_start = 0.02
        self.eta_end = 0.001
        self.eta_decay_episodes = 5000
        self.current_episode = 0
        self.action_counter = 0

    def get_current_eta(self) -> float:
        progress = min(1.0, self.current_episode / max(1, self.eta_decay_episodes))
        return self.eta_start + (self.eta_end - self.eta_start) * progress

    def select_action(self, global_state: Dict, deterministic: bool = False) -> int:
        state = self.state_encoder.encode_observation(self.agent_id, global_state)
        mask = self.state_encoder.get_action_mask(self.agent_id, global_state)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        mask_tensor = torch.FloatTensor(mask).unsqueeze(0)
        with torch.no_grad():
            probs = self.actor(state_tensor, mask_tensor).squeeze(0)
        if deterministic:
            return int(torch.argmax(probs).item())
        torch.manual_seed(self.seed_manager.get_training_seed(self.agent_id * 1_000_000 + self.action_counter))
        self.action_counter += 1
        return int(torch.distributions.Categorical(probs).sample().item())


class CTDETrainer:
    """ISAC19标准COMA训练器。"""

    def __init__(self, constants: ISAC19Constants, use_fixed_seed: bool = False, base_seed: int = 42,
                 actor_lr: float = 1e-4, critic_lr: float = 5e-4):
        self.seed_manager = SeedManager(base_seed if use_fixed_seed else None)
        print(f"{'使用固定种子模式' if use_fixed_seed else '使用动态种子模式'}，基础种子: {self.seed_manager.base_seed}")
        self.constants = constants
        self.env = ISAC19Environment(constants, self.seed_manager)
        self.agents = {j: ISACAgent(j, constants, self.seed_manager, actor_lr) for j in range(constants.J)}

        individual_state_dim = self.agents[0].state_dim
        joint_state_dim = individual_state_dim * constants.J
        joint_action_dim = constants.W * constants.J
        self.global_critic = CriticNetwork(joint_state_dim, joint_action_dim, constants.J, constants.W)
        self.global_critic_optimizer = optim.AdamW(self.global_critic.parameters(), lr=critic_lr, weight_decay=1e-5)

        self.gamma = 0.99
        self.update_counter = 0
        # 19智能体、128动作场景下500个episode仅适合冒烟测试；按轮验证共训练3000个episode。
        self.num_rounds = 3
        self.episodes_per_agent = 1000
        self.log_interval = 100
        self.validation_episodes = 50
        self.restore_best_model = True
        self.best_actor_states = None
        self.best_validation_min_sinr = -float("inf")
        self.best_validation_round = -1
        self.current_round = 0

        self.training_stats = {
            "round_rewards": [],
            "round_min_sinr": [],
            "episode_rewards": {j: [] for j in range(constants.J)},
            "episode_sinr": {j: [] for j in range(constants.J)},
            "agent_stats": {j: {"actor_losses": [], "critic_losses": [], "rewards": [], "sinr": []}
                            for j in range(constants.J)},
        }

    def _build_joint_tensors(self, episode_data: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        states = episode_data["states"]
        actions = episode_data["actions"]
        T = states.shape[0]
        joint_actions = np.zeros((T, self.constants.J, self.constants.W), dtype=np.float32)
        joint_actions[np.arange(T)[:, None], np.arange(self.constants.J)[None, :], actions] = 1.0
        return {
            "joint_states": torch.FloatTensor(states.reshape(T, -1)),
            "joint_actions": torch.FloatTensor(joint_actions.reshape(T, -1)),
            "rewards": torch.FloatTensor(episode_data["rewards"]),
            "dones": torch.FloatTensor(episode_data["dones"]),
            "individual_states": torch.FloatTensor(states),
            "individual_actions": torch.LongTensor(actions),
            "individual_masks": torch.ones((T, self.constants.J, self.constants.W), dtype=torch.float32),
        }

    def _discounted_returns(self, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        returns = torch.zeros_like(rewards)
        running = 0.0
        for idx in reversed(range(len(rewards))):
            if dones[idx] > 0.5:
                running = 0.0
            running = rewards[idx] + self.gamma * running
            returns[idx] = running
        return returns

    def collect_episode(self) -> Dict[str, np.ndarray]:
        for j in range(self.constants.J):
            self.agents[j].current_episode += 1
        global_state = self.env.reset()
        states, actions_batch, rewards, dones = [], [], [], []
        min_sinr, avg_sinr, p5_sinr, discovery_rate, iot = [], [], [], [], []

        for timestep in range(self.constants.slots_per_episode):
            state_array = np.stack([
                self.agents[j].state_encoder.encode_observation(j, global_state)
                for j in range(self.constants.J)
            ]).astype(np.float32)
            actions_array = np.array([
                self.agents[j].select_action(global_state)
                for j in range(self.constants.J)
            ], dtype=np.int64)
            actions = {j: int(actions_array[j]) for j in range(self.constants.J)}
            next_state, reward, done, info = self.env.step(actions, timestep)
            states.append(state_array)
            actions_batch.append(actions_array)
            rewards.append(reward)
            dones.append(float(done))
            min_sinr.append(info["min_sinr"])
            avg_sinr.append(info["avg_sinr"])
            p5_sinr.append(info["p5_sinr"])
            discovery_rate.append(info["discovery_rate"])
            iot.append(info["system_iot"])
            global_state = next_state
            if done:
                break

        return {
            "states": np.stack(states).astype(np.float32),
            "actions": np.stack(actions_batch).astype(np.int64),
            "rewards": np.array(rewards, dtype=np.float32),
            "dones": np.array(dones, dtype=np.float32),
            "min_sinr": np.array(min_sinr, dtype=np.float32),
            "avg_sinr": np.array(avg_sinr, dtype=np.float32),
            "p5_sinr": np.array(p5_sinr, dtype=np.float32),
            "discovery_rate": np.array(discovery_rate, dtype=np.float32),
            "iot": np.array(iot, dtype=np.float32),
        }

    def update_coma(self, episode_data: Dict[str, np.ndarray]):
        tensors = self._build_joint_tensors(episode_data)
        joint_states = tensors["joint_states"]
        joint_actions = tensors["joint_actions"]
        rewards = tensors["rewards"]
        dones = tensors["dones"]
        q_values = self.global_critic(joint_states, joint_actions)
        with torch.no_grad():
            returns = self._discounted_returns(rewards, dones)
            critic_targets = returns[:, None].expand(-1, self.constants.J)
        actual_q = q_values.gather(2, tensors["individual_actions"].unsqueeze(-1)).squeeze(-1)
        critic_loss = F.smooth_l1_loss(actual_q, critic_targets)
        self.global_critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.global_critic.parameters(), 1.0)
        self.global_critic_optimizer.step()

        self.update_counter += 1
        q_values_for_actor = self.global_critic(joint_states, joint_actions).detach()
        for j in range(self.constants.J):
            states_j = tensors["individual_states"][:, j, :]
            actions_j = tensors["individual_actions"][:, j]
            masks_j = tensors["individual_masks"][:, j, :]
            probs = self.agents[j].actor(states_j, masks_j)
            log_probs = torch.log(probs.gather(1, actions_j.unsqueeze(1)).squeeze(1) + 1e-8)
            q_j = q_values_for_actor[:, j, :]
            chosen_q = q_j.gather(1, actions_j.unsqueeze(1)).squeeze(1)
            baseline = torch.sum(probs.detach() * q_j, dim=1)
            advantages = torch.clamp(chosen_q - baseline, -5.0, 5.0)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            eta = self.agents[j].get_current_eta()
            actor_loss = -torch.mean(log_probs * advantages + eta * entropy)
            self.agents[j].actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agents[j].actor.parameters(), 1.0)
            self.agents[j].actor_optimizer.step()
            self.training_stats["agent_stats"][j]["actor_losses"].append(float(actor_loss.item()))
            self.training_stats["agent_stats"][j]["critic_losses"].append(float(critic_loss.item()))

    def _snapshot_actor_states(self) -> Dict[int, Dict]:
        return {j: copy.deepcopy(self.agents[j].actor.state_dict()) for j in range(self.constants.J)}

    def _restore_actor_states(self, states: Dict[int, Dict]):
        for j, state in states.items():
            self.agents[j].actor.load_state_dict(state)

    def evaluate_policy_metrics(self, num_episodes: int, eval_seed: int, deterministic_policy: bool = True) -> Dict:
        eval_env = ISAC19Environment(self.constants, SeedManager(eval_seed))
        episode_metrics = {"min_sinr": [], "avg_sinr": [], "p5_sinr": [], "discovery_rate": [], "iot": []}
        for _ in range(num_episodes):
            global_state = eval_env.reset()
            last_info = None
            for timestep in range(self.constants.slots_per_episode):
                actions = {
                    j: self.agents[j].select_action(global_state, deterministic=deterministic_policy)
                    for j in range(self.constants.J)
                }
                global_state, _, done, info = eval_env.step(actions, timestep)
                last_info = info
                if done:
                    break
            episode_metrics["min_sinr"].append(last_info["min_sinr"])
            episode_metrics["avg_sinr"].append(last_info["avg_sinr"])
            episode_metrics["p5_sinr"].append(last_info["p5_sinr"])
            episode_metrics["discovery_rate"].append(last_info["discovery_rate"])
            episode_metrics["iot"].append(last_info["system_iot"])
        return {k: float(np.mean(v)) for k, v in episode_metrics.items()} | {
            f"{k}_std": float(np.std(v)) for k, v in episode_metrics.items()
        } | {"episode_min_sinr_values": episode_metrics["min_sinr"]}

    def _update_best_actor_snapshot(self, round_idx: int):
        metrics = self.evaluate_policy_metrics(self.validation_episodes, self.seed_manager.get_evaluation_seed())
        print(
            f"  验证集: minSINR {metrics['min_sinr']:.4e}, "
            f"avgSINR {metrics['avg_sinr']:.4e}, 发现率 {metrics['discovery_rate']:.2%}, "
            f"IoT {10*np.log10(metrics['iot'] + 1e-12):.2f} dB"
        )
        if metrics["min_sinr"] > self.best_validation_min_sinr:
            self.best_validation_min_sinr = metrics["min_sinr"]
            self.best_validation_round = round_idx
            self.best_actor_states = self._snapshot_actor_states()
            print(f"  已更新最佳actor快照: round {round_idx + 1}, minSINR {metrics['min_sinr']:.4e}")

    def train(self):
        print("开始ISAC19标准COMA训练...")
        self._update_best_actor_snapshot(round_idx=-1)
        for round_idx in range(self.num_rounds):
            self.current_round = round_idx
            round_rewards, round_min_sinr = [], []
            print(f"\n=== COMA训练轮次 {round_idx + 1}/{self.num_rounds} ===")
            for episode in range(self.episodes_per_agent):
                episode_data = self.collect_episode()
                self.update_coma(episode_data)
                episode_reward = float(np.sum(episode_data["rewards"]))
                episode_min_sinr = float(episode_data["min_sinr"][-1])
                round_rewards.append(episode_reward)
                round_min_sinr.append(episode_min_sinr)
                for j in range(self.constants.J):
                    self.training_stats["episode_rewards"][j].append(episode_reward)
                    self.training_stats["episode_sinr"][j].append(float(episode_data["avg_sinr"][-1]))
                if (episode + 1) % self.log_interval == 0 or episode == self.episodes_per_agent - 1:
                    print(
                        f"  Episode {episode + 1}/{self.episodes_per_agent} - "
                        f"最近平均奖励: {np.mean(round_rewards[-self.log_interval:]):.4f}, "
                        f"minSINR: {np.mean(round_min_sinr[-self.log_interval:]):.4e}"
                    )
            self.training_stats["round_rewards"].append(float(np.mean(round_rewards)))
            self.training_stats["round_min_sinr"].append(float(np.mean(round_min_sinr)))
            for j in range(self.constants.J):
                self.training_stats["agent_stats"][j]["rewards"].extend(round_rewards)
                self.training_stats["agent_stats"][j]["sinr"].extend(round_min_sinr)
            self._update_best_actor_snapshot(round_idx)
        if self.restore_best_model and self.best_actor_states is not None:
            self._restore_actor_states(self.best_actor_states)
            print(f"已恢复最佳actor快照: round {self.best_validation_round + 1}")
        print("ISAC19标准COMA训练完成！")

    def evaluate(self, num_episodes: int = 50, eval_seed: int = None) -> Dict:
        eval_seed = self.seed_manager.get_evaluation_seed() if eval_seed is None else eval_seed
        print(f"开始评估COMA，运行 {num_episodes} 个episodes...")
        results = self.evaluate_policy_metrics(num_episodes, eval_seed)
        print("评估结果:")
        print(f"min SINR: {results['min_sinr']:.6e} ± {results['min_sinr_std']:.6e}")
        print(f"avg SINR: {results['avg_sinr']:.6e} ± {results['avg_sinr_std']:.6e}")
        print(f"5% SINR: {results['p5_sinr']:.6e} ± {results['p5_sinr_std']:.6e}")
        print(f"发现率: {results['discovery_rate']:.2%} ± {results['discovery_rate_std']:.2%}")
        print(f"IoT: {10*np.log10(results['iot'] + 1e-12):.2f} dB")
        return results

    def save_model(self, save_dir: str = os.path.join("outputs", "ISAC19_mmWave_COMA_cooperative_scanning", "saved_models"), model_name: str = None,
                   save_for_continue_training: bool = False) -> str:
        os.makedirs(save_dir, exist_ok=True)
        if model_name is None:
            model_name = f"isac19_coma_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(save_dir, model_name)
        os.makedirs(model_path, exist_ok=True)
        actor_dir = os.path.join(model_path, "actors")
        os.makedirs(actor_dir, exist_ok=True)
        for j in range(self.constants.J):
            torch.save(self.agents[j].actor.state_dict(), os.path.join(actor_dir, f"actor_agent_{j}.pth"))
        torch.save(self.global_critic.state_dict(), os.path.join(model_path, "global_critic.pth"))
        if save_for_continue_training:
            optim_dir = os.path.join(model_path, "optimizers")
            os.makedirs(optim_dir, exist_ok=True)
            for j in range(self.constants.J):
                torch.save(self.agents[j].actor_optimizer.state_dict(), os.path.join(optim_dir, f"actor_optimizer_{j}.pth"))
            torch.save(self.global_critic_optimizer.state_dict(), os.path.join(optim_dir, "critic_optimizer.pth"))
            with open(os.path.join(model_path, "training_state.json"), "w") as f:
                json.dump({
                    "current_round": self.current_round,
                    "agent_episodes": {j: self.agents[j].current_episode for j in range(self.constants.J)},
                    "episode_counter": self.env.episode_counter,
                    "action_counters": {j: self.agents[j].action_counter for j in range(self.constants.J)},
                }, f, indent=2)
        with open(os.path.join(model_path, "model_config.json"), "w") as f:
            json.dump({
                "scenario": "isac19_mmwave_coma",
                "J": self.constants.J,
                "action_dim": self.constants.W,
                "state_dim": self.agents[0].state_dim,
                "fc": self.constants.fc,
                "bandwidth": self.constants.bandwidth,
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
                "reward_mode": "first_discovery_soft_progress_p5_margin_iot",
                "load_mode": self.constants.load_mode,
                "targets_per_bs": self.constants.targets_per_sector[self.constants.load_mode],
                "total_targets": self.constants.targets_per_sector[self.constants.load_mode] * self.constants.J,
            }, f, indent=2)
        with open(os.path.join(model_path, "training_stats.json"), "w") as f:
            json.dump(_serialize_stats(self.training_stats), f, indent=2)
        print(f"模型已保存到: {model_path}")
        return model_path

    def load_model(self, model_path: str, for_continue_training: bool = False):
        actor_dir = os.path.join(model_path, "actors")
        for j in range(self.constants.J):
            actor_path = os.path.join(actor_dir, f"actor_agent_{j}.pth")
            if os.path.exists(actor_path):
                self.agents[j].actor.load_state_dict(torch.load(actor_path))
        critic_path = os.path.join(model_path, "global_critic.pth")
        if os.path.exists(critic_path):
            self.global_critic.load_state_dict(torch.load(critic_path))
        print(f"模型已加载: {model_path}")


class RoundRobinBaseline:
    """所有基站同频、同时、同向扫描同一个码本序号。"""

    def __init__(self, constants: ISAC19Constants):
        self.constants = constants

    def evaluate(self, num_episodes: int = 50, eval_env: ISAC19Environment = None) -> Dict:
        env = eval_env or ISAC19Environment(self.constants)
        metrics = {"min_sinr": [], "avg_sinr": [], "p5_sinr": [], "discovery_rate": [], "iot": []}
        print(f"评估Round-Robin基线，运行 {num_episodes} 个episodes...")
        for _ in range(num_episodes):
            state = env.reset()
            last_info = None
            for timestep in range(self.constants.slots_per_episode):
                action = timestep % self.constants.W
                actions = {j: action for j in range(self.constants.J)}
                state, _, done, info = env.step(actions, timestep)
                last_info = info
                if done:
                    break
            metrics["min_sinr"].append(last_info["min_sinr"])
            metrics["avg_sinr"].append(last_info["avg_sinr"])
            metrics["p5_sinr"].append(last_info["p5_sinr"])
            metrics["discovery_rate"].append(last_info["discovery_rate"])
            metrics["iot"].append(last_info["system_iot"])
        results = {k: float(np.mean(v)) for k, v in metrics.items()} | {
            f"{k}_std": float(np.std(v)) for k, v in metrics.items()
        } | {"episode_min_sinr_values": metrics["min_sinr"]}
        print(f"Round-Robin min SINR: {results['min_sinr']:.6e} ± {results['min_sinr_std']:.6e}")
        print(f"Round-Robin avg SINR: {results['avg_sinr']:.6e} ± {results['avg_sinr_std']:.6e}")
        print(f"Round-Robin 发现率: {results['discovery_rate']:.2%}")
        print(f"Round-Robin IoT: {10*np.log10(results['iot'] + 1e-12):.2f} dB")
        return results


def _serialize_stats(stats: Dict) -> Dict:
    if isinstance(stats, dict):
        return {str(k): _serialize_stats(v) for k, v in stats.items()}
    if isinstance(stats, list):
        return [float(x) for x in stats]
    if isinstance(stats, np.ndarray):
        return [float(x) for x in stats.tolist()]
    return stats


def smooth_curve(data, window_size=50):
    if len(data) < window_size:
        window_size = max(1, len(data) // 5)
    return uniform_filter1d(np.array(data, dtype=float), size=window_size)


def plot_training_curves(training_stats: Dict, save_path: str = os.path.join("outputs", "ISAC19_mmWave_COMA_cooperative_scanning", "training_curves.png")):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    colors = ["blue", "red", "green", "orange"]
    plotted_agents = list(range(min(4, len(training_stats["episode_rewards"]))))
    for j in plotted_agents:
        data = training_stats["episode_rewards"][j]
        if data:
            ax1.plot(data, color=colors[j], alpha=0.25, linewidth=0.5)
            ax1.plot(smooth_curve(data), label=f"Agent {j+1}", color=colors[j], linewidth=2)
    ax1.set_title("Episode Rewards")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    for j in plotted_agents:
        data = training_stats["episode_sinr"][j]
        if data:
            ax2.plot(data, color=colors[j], alpha=0.25, linewidth=0.5)
            ax2.plot(smooth_curve(data), label=f"Agent {j+1}", color=colors[j], linewidth=2)
    ax2.set_title("Average SINR")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("SINR")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    for j in plotted_agents:
        data = training_stats["agent_stats"][j]["actor_losses"]
        if data:
            ax3.plot(data, color=colors[j], alpha=0.25, linewidth=0.5)
            ax3.plot(smooth_curve(data, 20), label=f"Agent {j+1}", color=colors[j], linewidth=2)
    ax3.set_title("Actor Losses")
    ax3.set_xlabel("Update")
    ax3.set_ylabel("Loss")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    for j in plotted_agents:
        data = training_stats["agent_stats"][j]["critic_losses"]
        if data:
            ax4.plot(data, color=colors[j], alpha=0.25, linewidth=0.5)
            ax4.plot(smooth_curve(data, 20), label=f"Agent {j+1}", color=colors[j], linewidth=2)
    ax4.set_title("Critic Losses")
    ax4.set_xlabel("Update")
    ax4.set_ylabel("Loss")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存到: {save_path}")


def run_experiment(use_fixed_seed: bool = False, base_seed: int = 42,
                   actor_lr: float = 1e-4, critic_lr: float = 5e-4,
                   save_model: bool = False, model_save_dir: str = os.path.join("outputs", "ISAC19_mmWave_COMA_cooperative_scanning", "saved_models"),
                   load_model_path: str = None, continue_training: bool = False,
                   additional_rounds: int = None, additional_episodes_per_agent: int = None,
                   eval_episodes: int = 50, load_mode: str = "medium"):
    print("=" * 60)
    print("毫米波ISAC 19站多基站协同扫描实验")
    print("基于标准COMA架构")
    print("=" * 60)
    constants = ISAC19Constants()
    constants.load_mode = load_mode
    print(f"基站数量: {constants.J}")
    print(f"站间距: {constants.inter_site_distance:.0f} m")
    print(f"载频: {constants.fc/1e9:.1f} GHz")
    print(f"带宽: {constants.bandwidth/1e6:.0f} MHz")
    print(f"阵列: {constants.array_h}H x {constants.array_v}V")
    print(f"动作数: {constants.W}")
    print(f"发现门限: {constants.sinr_discovery_threshold_db:.1f} dB")
    per_bs_targets = constants.targets_per_sector[load_mode]
    print(f"目标负载: {load_mode} ({per_bs_targets} targets/BS/sector, total {per_bs_targets * constants.J})")
    trainer = CTDETrainer(constants, use_fixed_seed=use_fixed_seed, base_seed=base_seed,
                          actor_lr=actor_lr, critic_lr=critic_lr)
    if load_model_path:
        trainer.load_model(load_model_path, for_continue_training=continue_training)
    else:
        trainer.train()
    if save_model:
        model_path = trainer.save_model(save_dir=model_save_dir, save_for_continue_training=True)

    shared_eval_seed = trainer.seed_manager.get_evaluation_seed()
    print("\n" + "=" * 40)
    print("评估训练好的COMA模型")
    print("=" * 40)
    coma_results = trainer.evaluate(num_episodes=eval_episodes, eval_seed=shared_eval_seed)
    print("\n" + "=" * 40)
    print("评估Round-Robin基线")
    print("=" * 40)
    rr_env = ISAC19Environment(constants, SeedManager(shared_eval_seed))
    rr_results = RoundRobinBaseline(constants).evaluate(num_episodes=eval_episodes, eval_env=rr_env)

    print("\n" + "=" * 40)
    print("性能对比结果")
    print("=" * 40)
    min_improvement = (coma_results["min_sinr"] - rr_results["min_sinr"]) / max(abs(rr_results["min_sinr"]), 1e-12) * 100
    avg_improvement = (coma_results["avg_sinr"] - rr_results["avg_sinr"]) / max(abs(rr_results["avg_sinr"]), 1e-12) * 100
    print(f"COMA min SINR: {coma_results['min_sinr']:.6e}")
    print(f"RR   min SINR: {rr_results['min_sinr']:.6e}")
    print(f"min SINR提升: {min_improvement:.2f}%")
    print(f"avg SINR提升: {avg_improvement:.2f}%")
    print(f"COMA发现率: {coma_results['discovery_rate']:.2%}, RR发现率: {rr_results['discovery_rate']:.2%}")
    paired_coma = np.asarray(coma_results["episode_min_sinr_values"], dtype=np.float64)
    paired_rr = np.asarray(rr_results["episode_min_sinr_values"], dtype=np.float64)
    if paired_coma.size == paired_rr.size and paired_coma.size > 0:
        diff = paired_coma - paired_rr
        tol = np.maximum(1e-12, np.abs(paired_rr) * 1e-9)
        wins = diff > tol
        losses = diff < -tol
        ties = ~(wins | losses)
        print(f"配对min SINR平均提升: {diff.mean():.6e}")
        print(f"配对胜率: {wins.mean()*100:.1f}% ({wins.sum()}/{diff.size})")
        print(f"配对负率: {losses.mean()*100:.1f}% ({losses.sum()}/{diff.size}), 平局率: {ties.mean()*100:.1f}% ({ties.sum()}/{diff.size})")
    plot_training_curves(trainer.training_stats)
    print("\n实验完成！")
    result = {"coma_results": coma_results, "rr_results": rr_results, "training_stats": trainer.training_stats}
    if save_model:
        result["model_path"] = model_path
    return result


if __name__ == "__main__":
    USE_TRAINING_MODE = True
    SAVE_MODEL = True
    LOAD_MODE = "medium"  # light / medium / heavy
    TEST_SAVED_MODEL = False
    TEST_MODEL_PATH = None

    if TEST_SAVED_MODEL and TEST_MODEL_PATH:
        constants = ISAC19Constants()
        trainer = CTDETrainer(constants, use_fixed_seed=True)
        trainer.load_model(TEST_MODEL_PATH)
        trainer.evaluate(num_episodes=50)
    elif USE_TRAINING_MODE:
        print("训练模式：ISAC19毫米波协同扫描")
        run_experiment(use_fixed_seed=False, save_model=SAVE_MODEL, model_save_dir=os.path.join("outputs", "ISAC19_mmWave_COMA_cooperative_scanning", "saved_models"), load_mode=LOAD_MODE)
    else:
        print("评估模式")
        run_experiment(use_fixed_seed=True, save_model=False, load_mode=LOAD_MODE)
