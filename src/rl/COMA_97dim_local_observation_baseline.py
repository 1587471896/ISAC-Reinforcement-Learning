"""
多雷达基站波束资源调度仿真
基于深度强化学习的多雷达基站目标检测波束资源调度方法研究
标准COMA架构：集中式critic + 分散式actor + 反事实优势

*** COMA基线版本：移除其他智能体策略快照信息 ***
状态维度：97维（原版本129维）

*** critic输出每个智能体每个动作的Q值，用于COMA反事实基线 ***
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MPL_DIR = os.path.join(SCRIPT_DIR, ".matplotlib")
os.environ.setdefault("MPLCONFIGDIR", LOCAL_MPL_DIR)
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

import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import itertools
import random
from typing import Dict, List, Tuple, Optional, Union
import copy
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
plt.rcParams['font.sans-serif'] = [u'SimHei']
plt.rcParams['axes.unicode_minus'] = False
import time
from typing import Optional

class SeedManager:
    """分层种子管理器"""
    def __init__(self, base_seed: Optional[int] = None):
        if base_seed is None:
            self.base_seed = int(time.time() * 1000) % 2**32
        else:
            self.base_seed = base_seed
        
        # 为不同组件分配独立的种子空间
        self.network_seed = self.base_seed
        self.environment_seed_base = self.base_seed + 100000
        self.training_seed_base = self.base_seed + 200000
        self.evaluation_seed = self.base_seed + 300000
        
        print(f"种子管理器初始化 - 基础种子: {self.base_seed}")
    
    def get_network_seed(self):
        """网络初始化种子（固定）"""
        return self.network_seed
    
    def get_environment_seed(self, episode_id: int):
        """环境种子（每个episode不同）"""
        return self.environment_seed_base + episode_id
    
    def get_training_seed(self, step_id: int):
        """训练种子（每个训练步不同）"""
        return self.training_seed_base + step_id
    
    def get_evaluation_seed(self):
        """评估种子（固定）"""
        return self.evaluation_seed

# =====================================================================
# 1. 物理常数和参数配置 
# =====================================================================

class PhysicalConstants:
    """物理常数配置类"""
    def __init__(self):
        # 几何与波束参数
        self.J = 4  # 基站数
        self.W = 10  # 每站波位数
        self.theta_center_spacing = np.radians(9)  # 波束中心间隔9°（不变）
        self.theta_bw = np.radians(12)  # 实际波束覆盖宽度改为12°
        self.coverage_angle = np.radians(90)  # 总覆盖角度改为90° (10波位×9°中心间隔)
        self.fc = 3e9  # 载频 3 GHz
        self.c = 3e8  # 光速
        self.wavelength = self.c / self.fc  # 波长 λ = c/fc = 0.1 m
        self.Pt = 100  # 100W
        self.Gmax = 10**(25/10)  # 30 dB = 1000 
        self.d = 600  # 基站围成的正方形边长（从-300到300）
        
        # 信号与噪声参数
        self.N0_dBm = -170         # 热噪声谱密度 dBm/Hz 
        self.NF_dB = 10            # 接收机噪声系数 dB
        self.B = 100e6             # 系统带宽 Hz
        
        # 转换为线性值
        self.NF = 10**(self.NF_dB/10)
        self.N0_W_per_Hz = 10**(self.N0_dBm/10) * 1e-3  # W/Hz
        self.Pnoise = self.N0_W_per_Hz * self.B * self.NF  # W
        
        # 目标参数（保持不变）
        self.target_num_range = (15, 25)  # 目标集合大小
        self.sigma_i = 5.0  # 目标RCS
        self.target_distance_range = (50, 300)  # 目标距离范围 50-300m
        
        # 基站坐标（保持不变）
        self.base_stations = np.array([
            [-300, -300],   # 基站1: (-300, -300)
            [-300, 300],    # 基站2: (-300, 300)
            [300, -300],    # 基站3: (300, -300)
            [300, 300]      # 基站4: (300, 300)
        ])
        
        # 计算每个基站的波位角度
        self.beam_angles = self._calculate_beam_angles()
    
    def _calculate_beam_angles(self):
        """计算每个基站的波位角度 - 波束中心按9°间隔，但实际覆盖12°"""
        beam_angles = {}
        
        # 每个基站指向原点的中心角度
        center_angles = []
        for i in range(self.J):
            bs_pos = self.base_stations[i]
            center_angle = np.arctan2(-bs_pos[1], -bs_pos[0])
            center_angles.append(center_angle)
        
        # 为每个基站计算10个波位角度
        for j in range(self.J):
            center = center_angles[j]
            
            # 10个波位，中心间隔9°，总共90°
            # 但每个波束实际覆盖12°宽度
            angles = []
            for w in range(self.W):
                # 相对于中心角度的偏移：使用9°间隔计算波束中心
                offset = (w - (self.W - 1) / 2) * self.theta_center_spacing
                angle = center + offset
                # 确保角度在[0, 2π]范围内
                angle = angle % (2 * np.pi)
                angles.append(angle)
            
            beam_angles[j] = np.array(angles)
        
        return beam_angles

# =====================================================================
# 2. 雷达环境仿真
# =====================================================================

class RadarEnvironment:
    """雷达环境仿真类"""
    def __init__(self, constants: PhysicalConstants, seed_manager: SeedManager = None):
        self.constants = constants
        self.J = constants.J
        self.W = constants.W
        self.seed_manager = seed_manager or SeedManager()
        self.episode_counter = 0
        self.reset()

    def reset(self):
        """重置环境"""
        env_seed = self.seed_manager.get_environment_seed(self.episode_counter)
        np.random.seed(env_seed)
        
        self._generate_targets()
        self._precompute_episode_geometry()
        
        self.B_rem = {j: set(range(self.W)) for j in range(self.J)}
        self.current_timestep = 0
        self.current_beam = {j: None for j in range(self.J)}
        
        self.episode_counter += 1
        return self._get_global_state()
    
    def _generate_targets(self):
        """生成目标分布 - 正方形内生成，排除基站100m范围"""
        Q = np.random.randint(self.constants.target_num_range[0], 
                            self.constants.target_num_range[1] + 1)
        self.I = list(range(Q))
        self.targets = {}
        
        for i in self.I:
            # 在正方形[-300, 300] × [-300, 300]内生成目标，排除基站周围100m区域
            x, y = self._sample_with_exclusion()
            
            # 转换为极坐标
            ri = np.sqrt(x**2 + y**2)
            theta_i = np.arctan2(y, x)
            if theta_i < 0:
                theta_i += 2 * np.pi
            
            self.targets[i] = {
                'r': ri,
                'theta': theta_i,
                'sigma': self.constants.sigma_i
            }

    def _precompute_episode_geometry(self):
        """预计算当前episode内固定的几何、覆盖和功率查表。"""
        Q = len(self.I)
        J, W = self.J, self.W
        beam_angles = np.stack([self.constants.beam_angles[j] for j in range(J)])
        base_positions = self.constants.base_stations
        
        target_xy = np.zeros((Q, 2), dtype=np.float64)
        for i in self.I:
            target = self.targets[i]
            target_xy[i, 0] = target['r'] * np.cos(target['theta'])
            target_xy[i, 1] = target['r'] * np.sin(target['theta'])
        
        self.target_distance = np.zeros((J, Q), dtype=np.float64)
        self.target_angle = np.zeros((J, Q), dtype=np.float64)
        for j in range(J):
            dx = target_xy[:, 0] - base_positions[j, 0]
            dy = target_xy[:, 1] - base_positions[j, 1]
            self.target_distance[j] = np.sqrt(dx**2 + dy**2)
            self.target_angle[j] = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        
        target_diff = ((self.target_angle[:, None, :] - beam_angles[:, :, None] + np.pi) %
                       (2 * np.pi)) - np.pi
        self.beam_cover_target = np.abs(target_diff) <= (self.constants.theta_bw / 2)
        self.gain_to_target = self._antenna_gain_from_diff(target_diff)
        
        self.base_distance = np.zeros((J, J), dtype=np.float64)
        self.base_angle = np.zeros((J, J), dtype=np.float64)
        for m in range(J):
            for j in range(J):
                if m == j:
                    continue
                dx = base_positions[j, 0] - base_positions[m, 0]
                dy = base_positions[j, 1] - base_positions[m, 1]
                self.base_distance[m, j] = np.sqrt(dx**2 + dy**2)
                self.base_angle[m, j] = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        
        base_diff = ((self.base_angle[:, None, :] - beam_angles[:, :, None] + np.pi) %
                     (2 * np.pi)) - np.pi
        self.beam_cover_base = np.abs(base_diff) <= (self.constants.theta_bw / 2)
        self.gain_to_base = self._antenna_gain_from_diff(base_diff)
        
        signal_coeff = (
            self.constants.Pt * self.constants.sigma_i * (self.constants.wavelength ** 2)
        ) / ((4 * np.pi) ** 3)
        self.signal_power_table = (
            signal_coeff
            * (self.gain_to_target ** 2)
            / np.maximum(self.target_distance[:, None, :] ** 4, 1e-30)
        )
        self.signal_power_table *= self.beam_cover_target
        
        direct_coeff = self.constants.Pt * (self.constants.wavelength ** 2) / ((4 * np.pi) ** 2)
        self.direct_power_table = np.zeros((J, W, J, W), dtype=np.float64)
        echo_coeff = (
            self.constants.Pt * self.constants.sigma_i * (self.constants.wavelength ** 2)
        ) / ((4 * np.pi) ** 3)
        self.echo_power_table = np.zeros((J, W, J, W, Q), dtype=np.float64)
        
        for m in range(J):
            for j in range(J):
                if m == j:
                    continue
                
                direct_cover = (
                    self.beam_cover_base[m, :, j][:, None]
                    & self.beam_cover_base[j, :, m][None, :]
                )
                self.direct_power_table[m, :, j, :] = (
                    direct_coeff
                    * self.gain_to_base[m, :, j][:, None]
                    * self.gain_to_base[j, :, m][None, :]
                    / max(self.base_distance[m, j] ** 2, 1e-30)
                ) * direct_cover
                
                for i in self.I:
                    echo_cover = (
                        self.beam_cover_target[m, :, i][:, None]
                        & self.beam_cover_target[j, :, i][None, :]
                    )
                    denom = max((self.target_distance[m, i] ** 2) *
                                (self.target_distance[j, i] ** 2), 1e-30)
                    self.echo_power_table[m, :, j, :, i] = (
                        echo_coeff
                        * self.gain_to_target[m, :, i][:, None]
                        * self.gain_to_target[j, :, i][None, :]
                        / denom
                    ) * echo_cover
    
    def _antenna_gain_from_diff(self, angle_diff: np.ndarray) -> np.ndarray:
        """由角度差向量化计算天线增益。"""
        x = angle_diff / self.constants.theta_bw
        sinc_val = np.ones_like(x, dtype=np.float64)
        mask = np.abs(x) >= 1e-10
        sinc_val[mask] = np.sin(np.pi * x[mask]) / (np.pi * x[mask])
        return self.constants.Gmax * (sinc_val ** 2)

    def _sample_with_exclusion(self):
        """在正方形内采样，排除基站周围100m区域"""
        max_attempts = 1000
        exclusion_radius = 100.0  # 基站周围排除半径100m
        
        for attempt in range(max_attempts):
            # 在正方形[-300, 300] × [-300, 300]内随机采样
            x = np.random.uniform(-300, 300)
            y = np.random.uniform(-300, 300)
            
            # 检查是否在任何基站的排除区域内
            valid_position = True
            for j in range(self.constants.J):
                bs_pos = self.constants.base_stations[j]
                distance_to_base = np.sqrt((x - bs_pos[0])**2 + (y - bs_pos[1])**2)
                
                if distance_to_base < exclusion_radius:
                    valid_position = False
                    break
            
            if valid_position:
                return x, y
        
        # 如果采样失败，使用备用策略：在正方形中心区域采样
        print("警告：目标采样失败，使用备用区域采样")
        return self._fallback_sampling()
    
    def _fallback_sampling(self):
        """备用采样策略：在正方形中心安全区域采样"""
        # 在中心较小区域[-150, 150] × [-150, 150]采样，这个区域距离所有基站都超过100m
        safe_zone = 150
        max_attempts = 100
        exclusion_radius = 100.0
        
        for attempt in range(max_attempts):
            x = np.random.uniform(-safe_zone, safe_zone)
            y = np.random.uniform(-safe_zone, safe_zone)
            
            # 验证是否确实安全
            valid_position = True
            for j in range(self.constants.J):
                bs_pos = self.constants.base_stations[j]
                distance_to_base = np.sqrt((x - bs_pos[0])**2 + (y - bs_pos[1])**2)
                
                if distance_to_base < exclusion_radius:
                    valid_position = False
                    break
            
            if valid_position:
                return x, y
        
        # 最后的备用位置：原点附近，距离所有基站都约424m
        return np.random.uniform(-10, 10), np.random.uniform(-10, 10)
    
    def _calculate_distance(self, base_station_idx: int, target_idx: int) -> float:
        """计算基站到目标的距离"""
        bs_pos = self.constants.base_stations[base_station_idx]
        target = self.targets[target_idx]
        target_x = target['r'] * np.cos(target['theta'])
        target_y = target['r'] * np.sin(target['theta'])
        distance = np.sqrt((bs_pos[0] - target_x)**2 + (bs_pos[1] - target_y)**2)
        return distance
    
    def _calculate_angle_to_target(self, base_station_idx: int, target_idx: int) -> float:
        """计算基站到目标的方位角"""
        bs_pos = self.constants.base_stations[base_station_idx]
        target = self.targets[target_idx]
        target_x = target['r'] * np.cos(target['theta'])
        target_y = target['r'] * np.sin(target['theta'])
        dx = target_x - bs_pos[0]
        dy = target_y - bs_pos[1]
        angle = np.arctan2(dy, dx)
        if angle < 0:
            angle += 2 * np.pi
        return angle
    
    def _calculate_angle_between_bases(self, from_base: int, to_base: int) -> float:
        """计算基站间的方位角"""
        from_pos = self.constants.base_stations[from_base]
        to_pos = self.constants.base_stations[to_base]
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        angle = np.arctan2(dy, dx)
        if angle < 0:
            angle += 2 * np.pi
        return angle
    
    def _calculate_antenna_gain(self, theta: float, theta_0: float) -> float:
        """计算天线方向图增益 - 使用新的9°波束宽度"""
        # 确保角度在[0, 2π]范围内
        theta = theta % (2 * np.pi)
        theta_0 = theta_0 % (2 * np.pi)
        
        # 计算角度差，处理边界情况
        angle_diff = theta - theta_0
        
        # 将角度差归一化到[-π, π]
        while angle_diff > np.pi:
            angle_diff -= 2 * np.pi
        while angle_diff < -np.pi:
            angle_diff += 2 * np.pi
        
        # 计算归一化角度差（使用新的9°波束宽度）
        x = angle_diff / self.constants.theta_bw
        
        # 处理sinc函数的数值稳定性
        if abs(x) < 1e-10:
            sinc_val = 1.0
        else:
            sinc_val = np.sin(np.pi * x) / (np.pi * x)
        
        # 天线增益计算：G(θ, θ_0) = G_max * sinc²((θ - θ_0)/θ_bw)
        gain = self.constants.Gmax * (sinc_val ** 2)
        
        # 确保增益非负
        gain = max(0.0, gain)
        
        return gain
    
    def _calculate_signal_power(self, base_station_j: int, target_i: int, beam_angle: float) -> float:
        """计算信号功率"""
        R_ji = self._calculate_distance(base_station_j, target_i)
        theta_ji = self._calculate_angle_to_target(base_station_j, target_i)
        
        G_t = self._calculate_antenna_gain(theta_ji, beam_angle)
        G_r = G_t
        sigma_i = self.targets[target_i]['sigma']
        
        numerator = (self.constants.Pt * G_t * G_r * sigma_i * 
                    (self.constants.wavelength ** 2))
        denominator = ((4 * np.pi) ** 3) * (R_ji ** 4)
        
        P_sig = numerator / denominator
        return P_sig
    
    def _calculate_direct_interference(self, interfering_base_m: int, victim_base_j: int, 
                                    interfering_beam: float, victim_beam: float) -> float:
        """计算直射干扰功率"""
        if interfering_base_m == victim_base_j:
            return 0.0
        
        # 条件1：干扰基站的波束必须照射到受害基站
        condition1 = self._is_base_illuminated_by_beam(interfering_base_m, victim_base_j, interfering_beam)
        
        # 条件2：受害基站的波束必须指向干扰基站（接收方向）
        condition2 = self._is_base_illuminated_by_beam(victim_base_j, interfering_base_m, victim_beam)
        
        # 只有两个条件都满足才产生直射干扰
        if not (condition1 and condition2):
            return 0.0
        
        # 计算直射干扰功率
        d_mj = np.linalg.norm(self.constants.base_stations[interfering_base_m] - 
                            self.constants.base_stations[victim_base_j])
        
        theta_mj = self._calculate_angle_between_bases(interfering_base_m, victim_base_j)
        theta_jm = self._calculate_angle_between_bases(victim_base_j, interfering_base_m)
        
        G_t_m = self._calculate_antenna_gain(theta_mj, interfering_beam)
        G_r_j = self._calculate_antenna_gain(theta_jm, victim_beam)
        
        numerator = (self.constants.Pt * G_t_m * G_r_j * 
                    (self.constants.wavelength ** 2))
        denominator = ((4 * np.pi) ** 2) * (d_mj ** 2)
        
        P_dir = numerator / denominator
        return P_dir
    
    def _calculate_echo_interference(self, interfering_base_m: int, victim_base_j: int,
                                   target_i: int, interfering_beam: float, victim_beam: float) -> float:
        """计算反射干扰功率"""
        if interfering_base_m == victim_base_j:
            return 0.0
        
        R_mi = self._calculate_distance(interfering_base_m, target_i)
        R_ji = self._calculate_distance(victim_base_j, target_i)
        
        theta_mi = self._calculate_angle_to_target(interfering_base_m, target_i)
        theta_ji = self._calculate_angle_to_target(victim_base_j, target_i)
        
        G_t_m = self._calculate_antenna_gain(theta_mi, interfering_beam)
        G_r_j = self._calculate_antenna_gain(theta_ji, victim_beam)
        
        sigma_i = self.targets[target_i]['sigma']
        
        numerator = (self.constants.Pt * G_t_m * G_r_j * sigma_i * 
                    (self.constants.wavelength ** 2))
        denominator = ((4 * np.pi) ** 3) * (R_mi ** 2) * (R_ji ** 2)
        
        P_echo = numerator / denominator
        return P_echo
    
    def _is_target_illuminated_by_beam(self, base_station: int, target_idx: int, beam_angle: float) -> bool:
        """检查目标是否在基站波束照射范围内 - 使用12°实际覆盖宽度"""
        target_angle = self._calculate_angle_to_target(base_station, target_idx)
        
        # 计算最小角度差
        angle_diff = target_angle - beam_angle
        angle_diff = ((angle_diff + np.pi) % (2 * np.pi)) - np.pi
        
        # 波束半宽度（现在是6°，因为总宽度是12°）
        half_beamwidth = self.constants.theta_bw / 2
        
        # 检查是否在波束覆盖范围内
        return abs(angle_diff) <= half_beamwidth
    
    def _is_base_illuminated_by_beam(self, illuminating_base: int, target_base: int, beam_angle: float) -> bool:
        """检查目标基站是否被照射基站的波束照射"""
        target_angle = self._calculate_angle_between_bases(illuminating_base, target_base)
        
        # 计算最小角度差
        angle_diff = target_angle - beam_angle
        angle_diff = ((angle_diff + np.pi) % (2 * np.pi)) - np.pi
        
        # 波束半宽度（现在是6°，因为总宽度是12°）
        half_beamwidth = self.constants.theta_bw / 2
        
        # 检查是否在波束覆盖范围内
        return abs(angle_diff) <= half_beamwidth
    
    def _calculate_total_interference(self, victim_base_j: int, victim_beam: float,
                                other_base_actions: Dict[int, float]) -> float:
        """计算总干扰功率"""
        total_interference = 0.0
        
        for m in range(self.J):
            if m == victim_base_j:
                continue
                
            interfering_beam = other_base_actions[m]
            
            # 直射干扰
            P_dir = self._calculate_direct_interference(m, victim_base_j, 
                                                    interfering_beam, victim_beam)
            total_interference += P_dir
            
            # 反射干扰 
            for i in self.I:
                # 条件1：干扰基站m是否照射到目标i
                condition1 = self._is_target_illuminated_by_beam(m, i, interfering_beam)
                # 条件2：受害基站j是否照射到目标i  
                condition2 = self._is_target_illuminated_by_beam(victim_base_j, i, victim_beam)
                
                # 只有两个条件都满足才产生反射干扰
                if condition1 and condition2:
                    P_echo = self._calculate_echo_interference(m, victim_base_j, i,
                                                            interfering_beam, victim_beam)
                    total_interference += P_echo
        
        return total_interference
    
    def _calculate_sinr(self, base_station_j: int, beam_angle: float,
                        other_base_actions: Dict[int, float]) -> Optional[float]:
            """计算SINR，如果波束内无目标则返回None"""
            total_signal_power = 0.0
            
            # 只计算被当前基站波束照射到的目标的信号功率
            for i in self.I:
                if self._is_target_illuminated_by_beam(base_station_j, i, beam_angle):
                    P_sig = self._calculate_signal_power(base_station_j, i, beam_angle)
                    total_signal_power += P_sig
            
            # ✅ 如果没有信号功率，返回None表示无目标
            if total_signal_power <= 0:
                return None
            
            total_interference = self._calculate_total_interference(base_station_j, beam_angle,
                                                                other_base_actions)
            
            sinr = total_signal_power / (total_interference + self.constants.Pnoise)
            return sinr
    
    def _calculate_sinr_fast(self, base_station_j: int, beam_idx: int,
                             action_indices: Dict[int, int]) -> Optional[float]:
        """查表计算SINR，避免训练时重复几何和天线增益计算。"""
        total_signal_power = float(self.signal_power_table[base_station_j, beam_idx].sum())
        if total_signal_power <= 0:
            return None
        
        total_interference = 0.0
        for m in range(self.J):
            if m == base_station_j:
                continue
            interfering_beam_idx = action_indices[m]
            total_interference += self.direct_power_table[
                m, interfering_beam_idx, base_station_j, beam_idx
            ]
            total_interference += self.echo_power_table[
                m, interfering_beam_idx, base_station_j, beam_idx
            ].sum()
        
        return total_signal_power / (total_interference + self.constants.Pnoise)
    
    def evaluate_joint_sinr_fast(self, action_indices: Dict[int, int]) -> Tuple[float, Dict[int, Optional[float]]]:
        """不改变环境状态，快速评估任意联合动作的全局SINR。"""
        sinr_values = {}
        for j in range(self.J):
            sinr_values[j] = self._calculate_sinr_fast(j, action_indices[j], action_indices)
        
        valid_sinrs = [v for v in sinr_values.values() if v is not None]
        if valid_sinrs:
            global_sinr = sum(valid_sinrs) / len(valid_sinrs)
        else:
            global_sinr = 1e-12
        
        return global_sinr, sinr_values
    
    def count_interference_targets(self, actions: Dict[int, int]) -> int:
        """统计当前时间步被2个及以上基站照射的目标数量"""
        interference_count = 0
        
        for i in self.I:
            target = self.targets[i]
            target_x = target['r'] * np.cos(target['theta'])
            target_y = target['r'] * np.sin(target['theta'])
            
            # 统计有多少个基站照射到这个目标
            illuminating_bases = 0
            for j in range(self.J):
                beam_idx = actions[j]
                beam_angle = self.constants.beam_angles[j][beam_idx]
                if self._is_target_illuminated_by_beam(j, i, beam_angle):
                    illuminating_bases += 1
            
            # 如果被2个及以上基站照射，算作干扰目标
            if illuminating_bases >= 2:
                interference_count += 1
        
        return interference_count

    def count_direct_interference_events(self, actions: Dict[int, int]) -> int:
        """统计当前时间步产生的直射干扰事件总数"""
        direct_interference_count = 0
        
        # 将动作转换为波束角度
        beam_actions = {}
        for j, action_idx in actions.items():
            beam_actions[j] = self.constants.beam_angles[j][action_idx]
        
        # 遍历所有基站对
        for m in range(self.J):
            for j in range(self.J):
                if m == j:
                    continue
                
                interfering_beam = beam_actions[m]
                victim_beam = beam_actions[j]
                
                # 计算直射干扰功率
                P_dir = self._calculate_direct_interference(m, j, interfering_beam, victim_beam)
                
                # 如果产生了直射干扰（P_dir > 0），计数
                if P_dir > 1e-15:  # 使用小阈值避免浮点误差
                    direct_interference_count += 1
        
        return direct_interference_count
    
    def step(self, actions: Dict[int, int], timestep: int) -> Tuple[Dict, float, bool, Dict]:
        """执行一个时间步"""
        self.current_timestep = timestep
        
        beam_actions = {}
        for j, action_idx in actions.items():
            beam_actions[j] = self.constants.beam_angles[j][action_idx]
            self.current_beam[j] = action_idx
        
        sinr_values = {}
        global_sinr, sinr_values = self.evaluate_joint_sinr_fast(actions)
        
        for j, action_idx in actions.items():
            if action_idx in self.B_rem[j]:
                self.B_rem[j].remove(action_idx)
        
        done = timestep >= self.W - 1
        next_state = self._get_global_state()
        info = {
            'sinr_values': sinr_values,
            'global_sinr': global_sinr,
            'timestep': timestep,
            'targets': self.targets,
            'I': self.I,
            'current_beam': self.current_beam.copy()
        }
        
        return next_state, global_sinr, done, info
    
    def _get_global_state(self) -> Dict:
        """获取全局状态"""
        state = {
            'timestep': self.current_timestep,
            'targets': self.targets,
            'B_rem': copy.deepcopy(self.B_rem),
            'current_beam': copy.deepcopy(self.current_beam),
            'I': self.I.copy()
        }
        return state

# =====================================================================
# 3. 神经网络架构
# =====================================================================

class ActorNetwork(nn.Module):
    """Actor网络"""
    def __init__(self, state_dim: int, action_dim: int):
        super(ActorNetwork, self).__init__()
        # 输入层：观测状态经编码后的特征向量（维度128）
        # 隐藏层：两层全连接层，每层256个神经元，使用ReLU激活函数
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        # 输出层：对应动作空间大小W的logits，经Softmax得到动作概率分布
        self.output = nn.Linear(256, action_dim)
        
    def forward(self, state: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.output(x)
        
        if mask is not None:
            logits = logits + (mask - 1) * 1e9
        
        probs = F.softmax(logits, dim=-1)
        return probs

class CriticNetwork(nn.Module):
    """标准COMA集中式Critic网络。

    对每个智能体i，critic只接收全局状态、其他智能体动作a_{-i}和agent id，
    输出该智能体所有候选动作的Q值：Q_i(s, a_{-i}, a_i)。
    这样反事实基线不会泄漏智能体i实际采取的动作。
    """
    def __init__(self, joint_state_dim: int, joint_action_dim: int,
                 num_agents: int, action_dim: int):
        super(CriticNetwork, self).__init__()
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.joint_action_dim = joint_action_dim
        input_dim = joint_state_dim + joint_action_dim + num_agents
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.output = nn.Linear(128, action_dim)
    
    def forward(self, joint_states: torch.Tensor, joint_actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            joint_states: [batch_size, state_dim * J]
            joint_actions: [batch_size, action_dim * J] one-hot联合动作
        Returns:
            q_values: [batch_size, J, action_dim]
        """
        batch_size = joint_states.size(0)
        device = joint_states.device
        
        states = joint_states.unsqueeze(1).expand(-1, self.num_agents, -1)
        other_actions = joint_actions.unsqueeze(1).expand(-1, self.num_agents, -1).clone()
        
        for agent_id in range(self.num_agents):
            start = agent_id * self.action_dim
            end = start + self.action_dim
            other_actions[:, agent_id, start:end] = 0.0
        
        agent_ids = torch.eye(self.num_agents, device=device).unsqueeze(0).expand(batch_size, -1, -1)
        critic_inputs = torch.cat([states, other_actions, agent_ids], dim=-1)
        critic_inputs = critic_inputs.reshape(batch_size * self.num_agents, -1)
        
        x = F.relu(self.fc1(critic_inputs))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        q_values = self.output(x)
        return q_values.view(batch_size, self.num_agents, self.action_dim)

# =====================================================================
# 4. 状态编码器
# =====================================================================

class StateEncoder:
    """状态编码器 - 消融版本：移除其他智能体策略快照"""
    def __init__(self, constants: PhysicalConstants):
        self.constants = constants
        self.W = constants.W
        
    def encode_observation(self, j: int, global_state: Dict) -> np.ndarray:
        """编码观测状态o^(t)_j - 不包含其他基站信息"""
        features = []
        
        # 1. t：当前时间片编号 - one-hot编码
        timestep = global_state['timestep']
        timestep_onehot = np.zeros(self.W)
        if 0 <= timestep < self.W:
            timestep_onehot[timestep] = 1.0
        features.extend(timestep_onehot) 
        
        # 2. θ^curr_{0,j}：基站j当前波位的方位角 - 正弦余弦编码
        current_beam = global_state['current_beam'][j]
        if current_beam is not None:
            angle = self.constants.beam_angles[j][current_beam]
            features.extend([np.sin(angle), np.cos(angle)])
        else:
            features.extend([0.0, 0.0])  # 2维
        
        # 3. B^rem_j(t)：当前剩余未使用的波位集合 - 二进制掩码
        remaining_mask = np.zeros(self.W)
        for beam_idx in global_state['B_rem'][j]:
            remaining_mask[beam_idx] = 1.0
        features.extend(remaining_mask)
        
        # 4. {(θ̂_i, R̂_i)}_{i∈I}：对目标i的方位角与距离估计
        max_targets = 25
        target_features = []
        
        for i in range(max_targets):
            if i < len(global_state['I']):
                target_idx = global_state['I'][i]
                target = global_state['targets'][target_idx]
                
                # 计算基站j视角下的目标估计
                bs_pos = self.constants.base_stations[j]
                target_x = target['r'] * np.cos(target['theta'])
                target_y = target['r'] * np.sin(target['theta'])
                
                # R̂_i：距离估计（归一化到[0,1]）
                dx = target_x - bs_pos[0]
                dy = target_y - bs_pos[1]
                estimated_r = np.sqrt(dx**2 + dy**2)
                r_norm = np.clip(estimated_r / 600.0, 0, 1)  # 最大距离归一化
                
                # θ̂_i：方位角估计（sin/cos编码）
                estimated_theta = np.arctan2(dy, dx)
                if estimated_theta < 0:
                    estimated_theta += 2 * np.pi
                
                target_features.extend([r_norm, np.sin(estimated_theta), np.cos(estimated_theta)])
            else:
                target_features.extend([0.0, 0.0, 0.0])  # 填充空目标
        
        features.extend(target_features)  
        
        # *** 移除了第5部分：其他基站策略快照信息 ***
        
        # 总维度：10 + 2 + 10 + 75 = 97维
        result = np.array(features, dtype=np.float32)
        return result
    
    def get_action_mask(self, j: int, global_state: Dict) -> np.ndarray:
        """获取动作掩码"""
        mask = np.zeros(self.W)
        for beam_idx in global_state['B_rem'][j]:
            mask[beam_idx] = 1.0
        return mask

# =====================================================================
# 5. 奖励归一化器
# =====================================================================

class SaturatedLogRewardTransformer:
    """SINR奖励变换器。

    默认使用相对差值奖励，直接优化相对同场景基线SINR的绝对提升：
    reward = clip((SINR - baseline_sinr) / reference_sinr, -clip, clip)
    """
    def __init__(self,
                 saturation_factor: float = 2.0,     # 越大越不易饱和（斜率更平缓）
                 max_sinr_clip: float = 1e9,         # 视尾部大小；先取 1e9 或 P99.5
                 reference_sinr: float = 4.0e3,      # 当前任务典型SINR/基线附近
                 mode: str = "relative_difference",
                 reward_clip: float = 2.0):
        assert max_sinr_clip > 1e-8
        assert reference_sinr > 0
        self.saturation_factor = float(saturation_factor)
        self.max_sinr_clip = float(max_sinr_clip)
        self.reference_sinr = float(reference_sinr)
        self.mode = mode
        self.reward_clip = float(reward_clip)
        self._log_ref = np.log10(self.reference_sinr)

    def _safe_clip(self, x: float) -> float:
        return min(max(x, 1e-12), self.max_sinr_clip)

    def normalize_reward(self, sinr: float) -> float:
        safe_sinr = self._safe_clip(sinr)
        if self.mode == "log_ratio":
            reward = np.log(safe_sinr / self.reference_sinr)
            return float(np.clip(reward, -self.reward_clip, self.reward_clip))
        if self.mode == "relative_log_ratio":
            reward = np.log(safe_sinr / self.reference_sinr)
            return float(np.clip(reward, -self.reward_clip, self.reward_clip))
        if self.mode == "relative_difference":
            reward = (safe_sinr - self.reference_sinr) / self.reference_sinr
            return float(np.clip(reward, -self.reward_clip, self.reward_clip))
        
        x_log = np.log10(safe_sinr)                    # 线性 -> 对数
        z = x_log - self._log_ref                      # 围绕reference_sinr居中
        k = 1.0 / max(self.saturation_factor, 1e-6)    # 可调饱和速度
        y = 1.0 / (1.0 + np.exp(-k * z))               # (0,1)
        eps = 0.01                                     
        return float(eps + (1 - 2*eps) * y)            # 输出在 (0.01, 0.99)

    def normalize_relative_reward(self, sinr: float, baseline_sinr: float) -> float:
        """相对同一状态基线动作的奖励，正值表示优于基线。"""
        safe_sinr = self._safe_clip(sinr)
        safe_baseline = self._safe_clip(baseline_sinr)
        if self.mode == "relative_difference":
            reward = (safe_sinr - safe_baseline) / self.reference_sinr
            return float(np.clip(reward, -self.reward_clip, self.reward_clip))
        reward = np.log(safe_sinr / safe_baseline)
        return float(np.clip(reward, -self.reward_clip, self.reward_clip))

def safe_sinr_value(value: Optional[float], default: float = 0.0) -> float:
    """把无目标波束的None SINR转换为可统计数值。"""
    return default if value is None else float(value)

# =====================================================================
# 6. 经验回放缓存
# =====================================================================

class ReplayBuffer:
    """经验回放缓存"""
    def __init__(self, capacity: int = 50000, seed_manager: SeedManager = None):
        self.capacity = capacity
        self.episodes = deque(maxlen=capacity)
        self.seed_manager = seed_manager or SeedManager()
        self.sample_counter = 0  # 采样计数器
    
    def add_episode(self, episode_data: List[Tuple]):
        """添加一个完整episode"""
        self.episodes.append(episode_data)
    
    def sample_batch(self, batch_size: int) -> List[Tuple]:
        """采样批量数据 - 使用动态种子"""
        # 为每次采样设置不同的种子
        sample_seed = self.seed_manager.get_training_seed(10000 + self.sample_counter)
        random.seed(sample_seed)
        
        sampled_episodes = random.sample(self.episodes, min(batch_size, len(self.episodes)))
        batch_data = []
        for episode in sampled_episodes:
            batch_data.extend(episode)
        
        self.sample_counter += 1
        return batch_data
    
    def __len__(self):
        return len(self.episodes)

# =====================================================================
# 7. COMA智能体
# =====================================================================

class ActorOnlyAgent:
    """只包含Actor的智能体类 - 用于COMA分散式执行"""
    def __init__(self, agent_id: int, constants: PhysicalConstants, 
                 seed_manager: SeedManager = None, actor_lr: float = 5e-5):
        self.agent_id = agent_id
        self.constants = constants
        self.seed_manager = seed_manager or SeedManager()
        
        # 为每个智能体使用不同的网络初始化种子
        torch.manual_seed(self.seed_manager.get_network_seed() + agent_id)
        
        self.state_encoder = StateEncoder(constants)
        self.state_dim = self._calculate_state_dim()
        self.action_dim = constants.W
        
        self.actor = ActorNetwork(self.state_dim, self.action_dim)
        self.actor_optimizer = optim.AdamW(self.actor.parameters(), lr=actor_lr, weight_decay=1e-5)

        # 添加目标Actor网络
        self.target_actor = ActorNetwork(self.state_dim, self.action_dim)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_actor.eval()  # 设为评估模式
        
        # 探索参数
        self.eta_start = 0.10
        self.eta_end = 0.02
        self.eta_decay_episodes = 10000
        self.epsilon_start = 0.25
        self.epsilon_end = 0.03
        self.epsilon_decay = 0.9985
        self.exploration_balance = 0.8
        self.last_exploration_type = "policy_guided"
        
        self.current_episode = 0
        self.action_counter = 0
        
    def _calculate_state_dim(self) -> int:
        """计算状态维度 - 消融版本"""
        dim = 0
        dim += self.constants.W  # 时间片 (10)
        dim += 2  # 当前波位sin/cos
        dim += self.constants.W  # 剩余波位掩码 (10)
        dim += 25 * 3  # 目标信息 (75)
        # *** 移除了 32 维的其他基站信息 ***
        return dim  # 新的总维度：10 + 2 + 10 + 75 = 97
    
    def get_current_eta(self) -> float:
        """获取当前熵系数"""
        if self.current_episode >= self.eta_decay_episodes:
            return self.eta_end
        
        progress = self.current_episode / self.eta_decay_episodes
        eta = self.eta_start + (self.eta_end - self.eta_start) * progress
        return eta
    
    def select_action(self, global_state: Dict, deterministic: bool = False,
                      use_epsilon: bool = True) -> int:
        """动作选择：熵探索和ε-贪婪"""
        state = self.state_encoder.encode_observation(self.agent_id, global_state)
        mask = self.state_encoder.get_action_mask(self.agent_id, global_state)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        mask_tensor = torch.FloatTensor(mask).unsqueeze(0)
        
        with torch.no_grad():
            action_probs = self.actor(state_tensor, mask_tensor)
            action_probs = action_probs.squeeze(0)
        
        if deterministic:
            action = torch.argmax(action_probs).item()
        else:
            current_epsilon = max(self.epsilon_end, 
                                self.epsilon_start * (self.epsilon_decay ** self.current_episode))
            
            available_actions = [i for i, m in enumerate(mask) if m > 0.5]
            
            if use_epsilon and np.random.random() < current_epsilon * (1 - self.exploration_balance):
                action = np.random.choice(available_actions)
                self.last_exploration_type = "epsilon_random"
            else:
                explore_seed = self.seed_manager.get_training_seed(self.action_counter)
                torch.manual_seed(explore_seed)
                
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample().item()
                self.last_exploration_type = "policy_guided"
            
            self.action_counter += 1
        
        return action

# =====================================================================
# 8. COMA训练器
# =====================================================================

class CTDETrainer:
    """标准COMA训练器（保留类名以兼容旧脚本调用）"""
    def __init__(self, constants: PhysicalConstants, use_fixed_seed: bool = False, base_seed: int = 42,
                 actor_lr: float = 1e-4, critic_lr: float = 1e-3):  
        
        # 初始化种子管理器
        if use_fixed_seed:
            self.seed_manager = SeedManager(base_seed)
            print(f"使用固定种子模式，基础种子: {base_seed}")
        else:
            self.seed_manager = SeedManager(None)
            print(f"使用动态种子模式，基础种子: {self.seed_manager.base_seed}")

        self.constants = constants
        
        # 创建环境
        self.env = RadarEnvironment(constants, self.seed_manager)
        
        # 全局Critic
        individual_state_dim = self._calculate_state_dim()
        joint_state_dim = individual_state_dim * constants.J
        joint_action_dim = constants.W * constants.J
        
        self.global_critic = CriticNetwork(joint_state_dim, joint_action_dim, constants.J, constants.W)
        # 标准COMA使用当前critic进行TD学习；保留target字段仅用于兼容旧模型保存接口。
        self.target_global_critic = CriticNetwork(joint_state_dim, joint_action_dim, constants.J, constants.W)
        self.target_global_critic.load_state_dict(self.global_critic.state_dict())
        self.global_critic_optimizer = optim.AdamW(self.global_critic.parameters(), lr=critic_lr, weight_decay=1e-5)
        
        # 智能体只包含Actor
        self.agents = {}
        for j in range(constants.J):
            self.agents[j] = ActorOnlyAgent(j, constants, self.seed_manager, actor_lr)
        
        # 标准COMA采用当前轨迹更新；保留缓存字段仅兼容旧调用，不参与训练。
        self.replay_buffer = ReplayBuffer(capacity=50000, seed_manager=self.seed_manager)
        
        self.fixed_policies = {}
        self.reward_transformer = SaturatedLogRewardTransformer(
            reference_sinr=4.0e3,
            mode="relative_difference",
            reward_clip=3.0,
            max_sinr_clip=1e9
        )
        
        self.batch_size = 1
        self.gamma = 0.99  
        self.update_counter = 0
        self.target_update_interval = 50
        self.actor_update_interval = 1
        self.log_interval = 100
        self.use_rr_warm_start = False
        self.use_greedy_warm_start = False
        self.rr_warm_start_episodes = 200
        self.rr_warm_start_epochs = 20
        self.greedy_warm_start_episodes = 80
        self.greedy_warm_start_epochs = 12
        self.rr_bc_coef = 0.0
        self.rr_bc_decay_updates = 10000
        self.best_response_bc_coef = 0.05
        self.validation_episodes = 50
        self.restore_best_model = True
        self.best_actor_states = None
        self.best_validation_sinr = -float("inf")
        self.best_validation_round = -1
        self._did_warm_start = False
        
        self.num_rounds = 5
        self.episodes_per_agent = 1000
        self.current_round = 0
        self.current_training_agent = 0
        
        self.training_stats = {
            'round_rewards': [],
            'round_sinr': [],
            'episode_rewards': {j: [] for j in range(constants.J)},
            'episode_sinr': {j: [] for j in range(constants.J)},
            'agent_stats': {j: {'rewards': [], 'sinr': [], 'actor_losses': [], 'critic_losses': []} 
                           for j in range(constants.J)}
        }

    def _calculate_state_dim(self) -> int:
        """计算状态维度 - 消融版本"""
        dim = 0
        dim += self.constants.W  # 时间片 (10)
        dim += 2  # 当前波位sin/cos
        dim += self.constants.W  # 剩余波位掩码 (10)
        dim += 25 * 3  # 目标信息 (75)
        # *** 移除了 32 维的其他基站信息 ***
        return dim  # 新的总维度：10 + 2 + 10 + 75 = 97
    
    def _build_joint_tensors(self, episode_data: Dict[str, np.ndarray]):
        """把数组化episode整理成COMA训练张量。"""
        states = episode_data['states']
        actions = episode_data['actions']
        next_states = episode_data['next_states']
        T = states.shape[0]
        
        joint_actions = np.zeros((T, self.constants.J, self.constants.W), dtype=np.float32)
        joint_actions[
            np.arange(T)[:, None],
            np.arange(self.constants.J)[None, :],
            actions
        ] = 1.0
        
        mask_start = self.constants.W + 2
        mask_end = mask_start + self.constants.W
        
        return {
            'joint_states': torch.FloatTensor(states.reshape(T, -1)),
            'joint_actions': torch.FloatTensor(joint_actions.reshape(T, -1)),
            'rewards': torch.FloatTensor(episode_data['rewards']),
            'next_joint_states': torch.FloatTensor(next_states.reshape(T, -1)),
            'dones': torch.FloatTensor(episode_data['dones']),
            'individual_states': torch.FloatTensor(states),
            'individual_actions': torch.LongTensor(actions),
            'individual_masks': torch.FloatTensor(states[:, :, mask_start:mask_end]),
            'counterfactual_rewards': torch.FloatTensor(episode_data['counterfactual_rewards'])
        }

    def _select_next_greedy_actions(self, next_state_dict: Dict[int, np.ndarray], done: bool) -> np.ndarray:
        """为critic TD目标构造下一步联合动作。"""
        next_joint_action = np.zeros(self.constants.W * self.constants.J, dtype=np.float32)
        if done:
            return next_joint_action

        for j in range(self.constants.J):
            next_state_j = next_state_dict[j]
            mask_start = self.constants.W + 2
            mask_end = mask_start + self.constants.W
            next_mask = next_state_j[mask_start:mask_end]
            state_tensor = torch.FloatTensor(next_state_j).unsqueeze(0)
            mask_tensor = torch.FloatTensor(next_mask).unsqueeze(0)

            with torch.no_grad():
                probs = self.agents[j].actor(state_tensor, mask_tensor).squeeze(0)
                action = torch.argmax(probs).item()

            next_joint_action[j * self.constants.W + action] = 1.0

        return next_joint_action

    def _discounted_returns(self, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """计算on-policy episode return，作为COMA critic的监督目标。"""
        returns = torch.zeros_like(rewards)
        running_return = 0.0
        for idx in reversed(range(len(rewards))):
            if dones[idx] > 0.5:
                running_return = 0.0
            running_return = rewards[idx] + self.gamma * running_return
            returns[idx] = running_return
        return returns

    def update_agent(self, agent_id: int, batch_data: List[Tuple]):
        """兼容旧调用；标准COMA会忽略agent_id并同时更新所有actor。"""
        self.update_coma(batch_data)

    def update_coma(self, episode_data: Dict[str, np.ndarray]):
        """标准COMA更新：集中critic拟合回报 + 分散actor反事实优势。"""
        if episode_data is None or len(episode_data['rewards']) == 0:
            return

        tensors = self._build_joint_tensors(episode_data)
        joint_states = tensors['joint_states']
        joint_actions = tensors['joint_actions']
        rewards = tensors['rewards']
        dones = tensors['dones']

        q_values = self.global_critic(joint_states, joint_actions)
        
        with torch.no_grad():
            returns = self._discounted_returns(rewards, dones)
            future_returns = torch.zeros_like(returns)
            if len(returns) > 1:
                future_returns[:-1] = returns[1:]
            counterfactual_targets = (
                tensors['counterfactual_rewards']
                + self.gamma * future_returns[:, None, None] * (1.0 - dones[:, None, None])
            )
            critic_mask = tensors['individual_masks'] > 0.5

        critic_loss = F.smooth_l1_loss(q_values[critic_mask], counterfactual_targets[critic_mask])
        self.global_critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.global_critic.parameters(), 1.0)
        self.global_critic_optimizer.step()
        
        self.update_counter += 1
        for j in range(self.constants.J):
            self.training_stats['agent_stats'][j]['critic_losses'].append(critic_loss.item())
        
        if self.update_counter % self.actor_update_interval != 0:
            if self.update_counter % self.target_update_interval == 0:
                self.update_target_network()
            return

        q_values_for_actor = self.global_critic(joint_states, joint_actions).detach()

        for j in range(self.constants.J):
            states_j = tensors['individual_states'][:, j, :]
            actions_j = tensors['individual_actions'][:, j]
            masks_j = tensors['individual_masks'][:, j, :]
            action_probs = self.agents[j].actor(states_j, masks_j)
            log_probs = torch.log(action_probs.gather(1, actions_j.unsqueeze(1)).squeeze(1) + 1e-8)

            q_j = q_values_for_actor[:, j, :]
            chosen_q = q_j.gather(1, actions_j.unsqueeze(1)).squeeze(1)
            counterfactual_baseline = torch.sum(action_probs.detach() * q_j, dim=1)
            advantages = chosen_q - counterfactual_baseline
            advantages = torch.clamp(advantages, -5.0, 5.0)

            current_eta = self.agents[j].get_current_eta()
            entropy = -torch.sum(action_probs * torch.log(action_probs + 1e-8), dim=1)
            policy_loss = -torch.mean(log_probs * advantages + current_eta * entropy)
            
            rr_targets = torch.argmax(states_j[:, :self.constants.W], dim=1)
            rr_log_probs = torch.log(
                action_probs.gather(1, rr_targets.unsqueeze(1)).squeeze(1) + 1e-8
            )
            rr_bc_weight = self.rr_bc_coef * max(
                0.0,
                1.0 - (self.update_counter / max(1, self.rr_bc_decay_updates))
            )
            cf_rewards_j = tensors['counterfactual_rewards'][:, j, :]
            masked_cf_rewards = cf_rewards_j.masked_fill(masks_j <= 0.5, -1e9)
            best_response_targets = torch.argmax(masked_cf_rewards, dim=1)
            best_response_log_probs = torch.log(
                action_probs.gather(1, best_response_targets.unsqueeze(1)).squeeze(1) + 1e-8
            )
            best_response_loss = -best_response_log_probs.mean()
            actor_loss = (
                policy_loss
                + rr_bc_weight * (-rr_log_probs.mean())
                + self.best_response_bc_coef * best_response_loss
            )

            self.agents[j].actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agents[j].actor.parameters(), 1.0)
            self.agents[j].actor_optimizer.step()

            self.training_stats['agent_stats'][j]['actor_losses'].append(actor_loss.item())

        if self.update_counter % self.target_update_interval == 0:
            self.update_target_network()

    def update_target_network(self, tau: float = 1.0):
        """兼容旧接口；标准COMA不使用慢速目标网络。"""
        self.target_global_critic.load_state_dict(self.global_critic.state_dict())
        for j in range(self.constants.J):
            self.agents[j].target_actor.load_state_dict(self.agents[j].actor.state_dict())

    def _snapshot_actor_states(self) -> Dict[int, Dict]:
        """复制当前actor参数，用于最佳模型回滚。"""
        return {
            j: copy.deepcopy(self.agents[j].actor.state_dict())
            for j in range(self.constants.J)
        }

    def _restore_actor_states(self, actor_states: Dict[int, Dict]):
        """恢复actor参数，并同步target actor。"""
        for j, state_dict in actor_states.items():
            self.agents[j].actor.load_state_dict(state_dict)
            self.agents[j].target_actor.load_state_dict(state_dict)

    def warm_start_round_robin_policy(self, num_episodes: int = None):
        """用Round-Robin行为克隆初始化actor，避免训练从弱随机协调开始。"""
        num_episodes = num_episodes or self.rr_warm_start_episodes
        if num_episodes <= 0:
            return

        print(f"Round-Robin warm start: {num_episodes} episodes")
        warm_env = RadarEnvironment(self.constants, SeedManager(self.seed_manager.base_seed + 500000))
        states_by_agent = {j: [] for j in range(self.constants.J)}
        actions_by_agent = {j: [] for j in range(self.constants.J)}
        masks_by_agent = {j: [] for j in range(self.constants.J)}

        for _ in range(num_episodes):
            global_state = warm_env.reset()
            for timestep in range(self.constants.W):
                target_action = timestep
                for j in range(self.constants.J):
                    state_j = self.agents[j].state_encoder.encode_observation(j, global_state)
                    mask_j = self.agents[j].state_encoder.get_action_mask(j, global_state)
                    states_by_agent[j].append(state_j)
                    actions_by_agent[j].append(target_action)
                    masks_by_agent[j].append(mask_j)

                actions = {j: target_action for j in range(self.constants.J)}
                next_global_state, _, done, _ = warm_env.step(actions, timestep)
                global_state = next_global_state
                if done:
                    break

        for j in range(self.constants.J):
            states = torch.FloatTensor(np.stack(states_by_agent[j]))
            actions = torch.LongTensor(actions_by_agent[j])
            masks = torch.FloatTensor(np.stack(masks_by_agent[j]))
            for _ in range(self.rr_warm_start_epochs):
                probs = self.agents[j].actor(states, masks)
                loss = F.nll_loss(torch.log(probs + 1e-8), actions)
                self.agents[j].actor_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agents[j].actor.parameters(), 1.0)
                self.agents[j].actor_optimizer.step()

        self.update_target_network()
        self._did_warm_start = True

    def _greedy_joint_actions(self, env: RadarEnvironment) -> Dict[int, int]:
        """枚举当前可用联合动作，选择当前时间步SINR最高的一组动作。"""
        best_sinr = -float("inf")
        best_actions = None
        available_actions = [list(env.B_rem[j]) for j in range(self.constants.J)]

        for combo in itertools.product(*available_actions):
            actions = {j: int(combo[j]) for j in range(self.constants.J)}
            sinr, _ = env.evaluate_joint_sinr_fast(actions)
            if sinr > best_sinr:
                best_sinr = sinr
                best_actions = actions

        return best_actions

    def warm_start_greedy_policy(self, num_episodes: int = None):
        """用逐步贪心专家预训练actor，避免策略被Round-Robin参照组锁死。"""
        num_episodes = num_episodes or self.greedy_warm_start_episodes
        if num_episodes <= 0:
            return

        print(f"Greedy expert warm start: {num_episodes} episodes")
        warm_env = RadarEnvironment(self.constants, SeedManager(self.seed_manager.base_seed + 500000))
        states_by_agent = {j: [] for j in range(self.constants.J)}
        actions_by_agent = {j: [] for j in range(self.constants.J)}
        masks_by_agent = {j: [] for j in range(self.constants.J)}
        expert_sinrs = []
        rr_sinrs = []

        for _ in range(num_episodes):
            global_state = warm_env.reset()
            episode_expert_sinr = []
            episode_rr_sinr = []
            for timestep in range(self.constants.W):
                expert_actions = self._greedy_joint_actions(warm_env)
                rr_actions = {j: timestep for j in range(self.constants.J)}
                rr_sinr, _ = warm_env.evaluate_joint_sinr_fast(rr_actions)

                for j in range(self.constants.J):
                    state_j = self.agents[j].state_encoder.encode_observation(j, global_state)
                    mask_j = self.agents[j].state_encoder.get_action_mask(j, global_state)
                    states_by_agent[j].append(state_j)
                    actions_by_agent[j].append(expert_actions[j])
                    masks_by_agent[j].append(mask_j)

                next_global_state, expert_sinr, done, _ = warm_env.step(expert_actions, timestep)
                episode_expert_sinr.append(expert_sinr)
                episode_rr_sinr.append(rr_sinr)
                global_state = next_global_state
                if done:
                    break

            expert_sinrs.append(float(np.mean(episode_expert_sinr)))
            rr_sinrs.append(float(np.mean(episode_rr_sinr)))

        for j in range(self.constants.J):
            states = torch.FloatTensor(np.stack(states_by_agent[j]))
            actions = torch.LongTensor(actions_by_agent[j])
            masks = torch.FloatTensor(np.stack(masks_by_agent[j]))
            for _ in range(self.greedy_warm_start_epochs):
                probs = self.agents[j].actor(states, masks)
                loss = F.nll_loss(torch.log(probs + 1e-8), actions)
                self.agents[j].actor_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agents[j].actor.parameters(), 1.0)
                self.agents[j].actor_optimizer.step()

        expert_mean = float(np.mean(expert_sinrs))
        rr_mean = float(np.mean(rr_sinrs))
        improvement = ((expert_mean - rr_mean) / max(abs(rr_mean), 1e-12)) * 100.0
        print(f"  Greedy expert mean SINR: {expert_mean:.4f}, "
              f"Round-Robin: {rr_mean:.4f}, 提升 {improvement:.2f}%")
        self.update_target_network()
        self._did_warm_start = True

    def evaluate_policy_mean_sinr(self, num_episodes: int, eval_seed: int) -> float:
        """静默评估当前actor的平均SINR。"""
        eval_env = RadarEnvironment(self.constants, SeedManager(eval_seed))
        episode_sinr = []
        for _ in range(num_episodes):
            global_state = eval_env.reset()
            step_sinrs = []
            for timestep in range(self.constants.W):
                actions = {
                    j: self.agents[j].select_action(global_state, deterministic=True)
                    for j in range(self.constants.J)
                }
                next_global_state, sinr, done, _ = eval_env.step(actions, timestep)
                step_sinrs.append(sinr)
                global_state = next_global_state
                if done:
                    break
            episode_sinr.append(float(np.mean(step_sinrs)))
        return float(np.mean(episode_sinr))

    def evaluate_round_robin_mean_sinr(self, num_episodes: int, eval_seed: int) -> float:
        """静默评估Round-Robin平均SINR。"""
        eval_env = RadarEnvironment(self.constants, SeedManager(eval_seed))
        episode_sinr = []
        for _ in range(num_episodes):
            global_state = eval_env.reset()
            step_sinrs = []
            for timestep in range(self.constants.W):
                actions = {j: timestep for j in range(self.constants.J)}
                next_global_state, sinr, done, _ = eval_env.step(actions, timestep)
                step_sinrs.append(sinr)
                global_state = next_global_state
                if done:
                    break
            episode_sinr.append(float(np.mean(step_sinrs)))
        return float(np.mean(episode_sinr))

    def _update_best_actor_snapshot(self, round_idx: int):
        """用固定验证集保存当前最好actor，避免最终策略退化。"""
        eval_seed = self.seed_manager.get_evaluation_seed()
        policy_sinr = self.evaluate_policy_mean_sinr(self.validation_episodes, eval_seed)
        rr_sinr = self.evaluate_round_robin_mean_sinr(self.validation_episodes, eval_seed)
        improvement = ((policy_sinr - rr_sinr) / rr_sinr) * 100 if rr_sinr > 0 else 0.0
        print(f"  验证集: COMA {policy_sinr:.4f}, Round-Robin {rr_sinr:.4f}, 提升 {improvement:.2f}%")

        if policy_sinr > self.best_validation_sinr:
            self.best_validation_sinr = policy_sinr
            self.best_validation_round = round_idx
            self.best_actor_states = self._snapshot_actor_states()
            print(f"  已更新最佳actor快照: round {round_idx + 1}, SINR {policy_sinr:.4f}")

    def collect_episode(self, training_agent_id: int = None) -> Dict[str, np.ndarray]:
        """收集一个on-policy COMA episode，所有智能体同时按当前策略采样。"""
        for j in range(self.constants.J):
            self.agents[j].current_episode += 1

        states = []
        next_states = []
        actions_batch = []
        rewards = []
        dones = []
        global_sinr = []
        agent_sinr = []
        counterfactual_rewards = []
        global_state = self.env.reset()

        for timestep in range(self.constants.W):
            state_array = np.stack([
                self.agents[j].state_encoder.encode_observation(j, global_state)
                for j in range(self.constants.J)
            ]).astype(np.float32)
            actions_array = np.array([
                self.agents[j].select_action(global_state, use_epsilon=False)
                for j in range(self.constants.J)
            ], dtype=np.int64)
            actions = {j: int(actions_array[j]) for j in range(self.constants.J)}
            baseline_actions = {j: timestep for j in range(self.constants.J)}
            baseline_sinr, _ = self.env.evaluate_joint_sinr_fast(baseline_actions)
            
            cf_rewards = np.zeros((self.constants.J, self.constants.W), dtype=np.float32)
            mask_start = self.constants.W + 2
            mask_end = mask_start + self.constants.W
            action_masks = state_array[:, mask_start:mask_end]
            for agent_id in range(self.constants.J):
                available_actions = np.flatnonzero(action_masks[agent_id] > 0.5)
                for candidate_action in available_actions:
                    cf_actions = actions.copy()
                    cf_actions[agent_id] = int(candidate_action)
                    cf_sinr, _ = self.env.evaluate_joint_sinr_fast(cf_actions)
                    cf_rewards[agent_id, candidate_action] = (
                        self.reward_transformer.normalize_relative_reward(cf_sinr, baseline_sinr)
                    )

            next_global_state, sinr, done, info = self.env.step(actions, timestep)
            transformed_reward = self.reward_transformer.normalize_relative_reward(sinr, baseline_sinr)
            next_state_array = np.stack([
                self.agents[j].state_encoder.encode_observation(j, next_global_state)
                for j in range(self.constants.J)
            ]).astype(np.float32)
            
            states.append(state_array)
            next_states.append(next_state_array)
            actions_batch.append(actions_array)
            rewards.append(transformed_reward)
            dones.append(float(done))
            global_sinr.append(info['global_sinr'])
            agent_sinr.append([
                safe_sinr_value(info['sinr_values'].get(j))
                for j in range(self.constants.J)
            ])
            counterfactual_rewards.append(cf_rewards)
            global_state = next_global_state

            if done:
                break

        return {
            'states': np.stack(states).astype(np.float32),
            'actions': np.stack(actions_batch).astype(np.int64),
            'rewards': np.array(rewards, dtype=np.float32),
            'next_states': np.stack(next_states).astype(np.float32),
            'dones': np.array(dones, dtype=np.float32),
            'global_sinr': np.array(global_sinr, dtype=np.float32),
            'agent_sinr': np.array(agent_sinr, dtype=np.float32),
            'counterfactual_rewards': np.stack(counterfactual_rewards).astype(np.float32)
        }

    def train(self):
        """执行标准COMA训练。"""
        print("开始标准COMA训练...")
        if self.use_greedy_warm_start and not self._did_warm_start:
            self.warm_start_greedy_policy()
        elif self.use_rr_warm_start and not self._did_warm_start:
            self.warm_start_round_robin_policy()
        self._update_best_actor_snapshot(round_idx=-1)

        for round_idx in range(self.num_rounds):
            self.current_round = round_idx
            round_rewards = []
            round_sinr = []
            print(f"\n=== COMA训练轮次 {round_idx + 1}/{self.num_rounds} ===")

            for episode in range(self.episodes_per_agent):
                episode_data = self.collect_episode()
                self.update_coma(episode_data)

                episode_reward = float(episode_data['rewards'].sum())
                episode_sinr_avg = float(episode_data['global_sinr'].mean())
                round_rewards.append(episode_reward)
                round_sinr.append(episode_sinr_avg)

                for j in range(self.constants.J):
                    self.training_stats['episode_rewards'][j].append(episode_reward)
                    self.training_stats['episode_sinr'][j].append(
                        float(episode_data['agent_sinr'][:, j].mean())
                    )

                if (episode + 1) % self.log_interval == 0 or episode == self.episodes_per_agent - 1:
                    recent_rewards = round_rewards[-self.log_interval:]
                    recent_sinr = round_sinr[-self.log_interval:]
                    print(f"  Episode {episode + 1}/{self.episodes_per_agent} - "
                          f"最近平均奖励: {np.mean(recent_rewards):.4f}, "
                          f"平均SINR: {np.mean(recent_sinr):.4f}")

            self.training_stats['round_rewards'].append(float(np.mean(round_rewards)))
            self.training_stats['round_sinr'].append(float(np.mean(round_sinr)))
            for j in range(self.constants.J):
                self.training_stats['agent_stats'][j]['rewards'].extend(round_rewards)
                self.training_stats['agent_stats'][j]['sinr'].extend(round_sinr)

            print(f"轮次 {round_idx + 1} 平均奖励: {np.mean(round_rewards):.4f}, "
                  f"平均SINR: {np.mean(round_sinr):.4f}")
            self._update_best_actor_snapshot(round_idx)

        if self.restore_best_model and self.best_actor_states is not None:
            self._restore_actor_states(self.best_actor_states)
            print(f"已恢复最佳actor快照: round {self.best_validation_round + 1}, "
                  f"验证SINR {self.best_validation_sinr:.4f}")
        
        print("标准COMA训练完成！")
    
    def evaluate(self, num_episodes: int = 100, eval_seed: int = None) -> Dict:
        """评估训练好的模型"""
        print(f"开始评估，运行 {num_episodes} 个episodes...")
        
        # 创建独立的评估环境，使用固定的评估种子
        eval_seed_manager = SeedManager(eval_seed if eval_seed is not None else self.seed_manager.get_evaluation_seed())
        eval_env = RadarEnvironment(self.constants, eval_seed_manager)
        
        episode_rewards = []
        episode_sinr = []
        agent_sinr = {j: [] for j in range(self.constants.J)}
        
        for episode in range(num_episodes):
            global_state = eval_env.reset()
            episode_data = []
            
            for timestep in range(self.constants.W):
                actions = {}
                
                # 所有智能体都使用确定性策略
                for j in range(self.constants.J):
                    action = self.agents[j].select_action(global_state, deterministic=True)
                    actions[j] = action
                
                next_global_state, sinr, done, info = eval_env.step(actions, timestep)
                if self.reward_transformer.mode in {"relative_log_ratio", "relative_difference"}:
                    baseline_actions = {j: timestep for j in range(self.constants.J)}
                    baseline_sinr, _ = eval_env.evaluate_joint_sinr_fast(baseline_actions)
                    reward = self.reward_transformer.normalize_relative_reward(sinr, baseline_sinr)
                else:
                    reward = self.reward_transformer.normalize_reward(sinr)
                
                episode_data.append({
                    'timestep': timestep,
                    'actions': actions,
                    'sinr': sinr,
                    'sinr_values': info['sinr_values'],
                    'reward': reward
                })
                
                global_state = next_global_state
                
                if done:
                    break
            
            # 统计计算
            episode_sinr_avg = np.mean([step['sinr'] for step in episode_data])
            episode_sinr.append(episode_sinr_avg)
            
            episode_reward = sum(step['reward'] for step in episode_data)
            episode_rewards.append(episode_reward)
            
            for j in range(self.constants.J):
                agent_avg_sinr = np.mean([
                    safe_sinr_value(step['sinr_values'].get(j))
                    for step in episode_data
                ])
                agent_sinr[j].append(agent_avg_sinr)
        
        results = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_sinr': np.mean(episode_sinr),
            'std_sinr': np.std(episode_sinr),
            'episode_rewards': episode_rewards,
            'episode_sinr_values': episode_sinr,
            'agent_sinr': {j: {'mean': np.mean(agent_sinr[j]), 'std': np.std(agent_sinr[j])} 
                        for j in range(self.constants.J)}
        }
        
        print("评估结果:")
        print(f"平均奖励: {results['mean_reward']:.4f} ± {results['std_reward']:.4f}")
        print(f"平均SINR: {results['mean_sinr']:.4f} ± {results['std_sinr']:.4f}")
        for j in range(self.constants.J):
            print(f"基站 {j+1} SINR: {results['agent_sinr'][j]['mean']:.4f} ± {results['agent_sinr'][j]['std']:.4f}")
        
        return results
    
    def save_model(self, save_dir: str = os.path.join("outputs", "COMA_97dim_local_observation_baseline", "saved_models"), model_name: str = None, 
                   save_for_continue_training: bool = False):
        """
        保存训练好的模型
        
        Args:
            save_dir: 保存目录
            model_name: 模型名称，如果为None则自动生成
            save_for_continue_training: 是否保存用于继续训练的完整状态
        """
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 生成模型名称（如果未指定）
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"coma_model_{timestamp}"
        
        model_path = os.path.join(save_dir, model_name)
        os.makedirs(model_path, exist_ok=True)
        
        print(f"正在保存模型到: {model_path}")
        
        # 1. 保存所有Actor网络
        actor_dir = os.path.join(model_path, "actors")
        os.makedirs(actor_dir, exist_ok=True)
        
        for j in range(self.constants.J):
            actor_path = os.path.join(actor_dir, f"actor_agent_{j}.pth")
            torch.save(self.agents[j].actor.state_dict(), actor_path)
            print(f"  已保存Actor {j}: {actor_path}")
        
        # 1.5. 保存所有Target Actor网络
        target_actor_dir = os.path.join(model_path, "target_actors")
        os.makedirs(target_actor_dir, exist_ok=True)

        for j in range(self.constants.J):
            target_actor_path = os.path.join(target_actor_dir, f"target_actor_agent_{j}.pth")
            torch.save(self.agents[j].target_actor.state_dict(), target_actor_path)
            print(f"  已保存Target Actor {j}: {target_actor_path}")
        
        # 2. 保存全局Critic网络
        critic_path = os.path.join(model_path, "global_critic.pth")
        torch.save(self.global_critic.state_dict(), critic_path)
        print(f"  已保存Global Critic: {critic_path}")
        
        # 3. 如果需要继续训练，保存完整状态
        if save_for_continue_training:
            # 保存目标网络
            target_critic_path = os.path.join(model_path, "target_global_critic.pth")
            torch.save(self.target_global_critic.state_dict(), target_critic_path)
            print(f"  已保存Target Critic: {target_critic_path}")
            
            # 保存优化器状态
            optim_dir = os.path.join(model_path, "optimizers")
            os.makedirs(optim_dir, exist_ok=True)
            
            # Actor优化器
            for j in range(self.constants.J):
                actor_optim_path = os.path.join(optim_dir, f"actor_optimizer_{j}.pth")
                torch.save(self.agents[j].actor_optimizer.state_dict(), actor_optim_path)
            
            # Critic优化器
            critic_optim_path = os.path.join(optim_dir, "critic_optimizer.pth")
            torch.save(self.global_critic_optimizer.state_dict(), critic_optim_path)
            print(f"  已保存优化器状态")
            
            # 保存训练状态
            training_state = {
                'current_round': self.current_round,
                'current_training_agent': self.current_training_agent,
                'agent_episodes': {j: self.agents[j].current_episode for j in range(self.constants.J)},
                'fixed_policies_available': list(self.fixed_policies.keys()),
                'episode_counter': self.env.episode_counter,
                'action_counters': {j: self.agents[j].action_counter for j in range(self.constants.J)},
            }
            
            training_state_path = os.path.join(model_path, "training_state.json")
            with open(training_state_path, 'w') as f:
                json.dump(training_state, f, indent=2)
            print(f"  已保存训练状态")
            
            # 保存固定策略
            if self.fixed_policies:
                policies_dir = os.path.join(model_path, "fixed_policies")
                os.makedirs(policies_dir, exist_ok=True)
                
                for agent_id, policy_state in self.fixed_policies.items():
                    policy_path = os.path.join(policies_dir, f"fixed_policy_agent_{agent_id}.pth")
                    torch.save(policy_state, policy_path)
                print(f"  已保存固定策略")
        
        # 4. 保存奖励归一化器参数
        transformer_data = {
            'saturation_factor': float(self.reward_transformer.saturation_factor),
            'max_sinr_clip': float(self.reward_transformer.max_sinr_clip),
            'reference_sinr': float(self.reward_transformer.reference_sinr),
            'mode': self.reward_transformer.mode,
            'reward_clip': float(self.reward_transformer.reward_clip)
        }
        transformer_path = os.path.join(model_path, "reward_transformer.json")
        with open(transformer_path, 'w') as f:
            json.dump(transformer_data, f, indent=2)
        print(f"  已保存奖励归一化器: {transformer_path}")
        
        # 5. 保存模型配置和训练信息
        config_data = {
            'constants': {
                'J': self.constants.J,
                'W': self.constants.W,
                'theta_bw': float(self.constants.theta_bw),
                'fc': float(self.constants.fc),
                'Pt': float(self.constants.Pt),
                'Gmax': float(self.constants.Gmax),
                'd': float(self.constants.d),
                'target_num_range': self.constants.target_num_range,
                'sigma_i': float(self.constants.sigma_i),
                'target_distance_range': self.constants.target_distance_range,
            },
            'training_params': {
                'num_rounds': self.num_rounds,
                'episodes_per_agent': self.episodes_per_agent,
                'batch_size': self.batch_size,
                'gamma': self.gamma,
            },
            'network_architecture': {
                'state_dim': self.agents[0].state_dim,
                'action_dim': self.agents[0].action_dim,
                'joint_state_dim': self.agents[0].state_dim * self.constants.J,
                'joint_action_dim': self.constants.W * self.constants.J
            },
            'ablation_info': {  # *** 新增 ***
                'version': 'no_other_agents_info',
                'description': 'Standard COMA baseline: centralized critic with decentralized actors',
                'removed_features': '32 dims (other agents current beam, remaining beams)',
                'original_state_dim': 129,
                'current_state_dim': 97
            },
            'seed_info': {
                'base_seed': self.seed_manager.base_seed,
                'network_seed': self.seed_manager.get_network_seed()
            },
            'save_timestamp': datetime.now().isoformat(),
            'saved_for_continue_training': save_for_continue_training
        }
        
        config_path = os.path.join(model_path, "model_config.json")
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)
        print(f"  已保存模型配置: {config_path}")
        
        # 6. 保存训练统计（可选）
        stats_path = os.path.join(model_path, "training_stats.json")
        
        # 将numpy数组转换为列表以便JSON序列化
        serializable_stats = self._serialize_training_stats()
        
        with open(stats_path, 'w') as f:
            json.dump(serializable_stats, f, indent=2)
        print(f"  已保存训练统计: {stats_path}")
        
        print(f"✅ 模型保存完成！路径: {model_path}")
        return model_path
    
    def _serialize_training_stats(self):
        """序列化训练统计数据"""
        serializable_stats = {}
        for key, value in self.training_stats.items():
            if isinstance(value, dict):
                serializable_stats[key] = {}
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, (list, np.ndarray)):
                        serializable_stats[key][sub_key] = [float(x) for x in sub_value]
                    elif isinstance(sub_value, dict):
                        serializable_stats[key][sub_key] = {}
                        for ssub_key, ssub_value in sub_value.items():
                            if isinstance(ssub_value, (list, np.ndarray)):
                                serializable_stats[key][sub_key][ssub_key] = [float(x) for x in ssub_value]
                            else:
                                serializable_stats[key][sub_key][ssub_key] = ssub_value
                    else:
                        serializable_stats[key][sub_key] = sub_value
            elif isinstance(value, (list, np.ndarray)):
                serializable_stats[key] = [float(x) for x in value]
            else:
                serializable_stats[key] = value
        return serializable_stats
    
    def load_model(self, model_path: str, for_continue_training: bool = False):
        """
        加载保存的模型
        
        Args:
            model_path: 模型目录路径
            for_continue_training: 是否用于继续训练（会加载更多状态）
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型路径不存在: {model_path}")
        
        print(f"正在加载模型: {model_path}")
        
        # 1. 加载模型配置
        config_path = os.path.join(model_path, "model_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            print(f"  已加载模型配置")
            
            # 验证配置兼容性
            if config_data['constants']['J'] != self.constants.J:
                raise ValueError(f"基站数量不匹配: 期望{self.constants.J}, 实际{config_data['constants']['J']}")
            if config_data['constants']['W'] != self.constants.W:
                raise ValueError(f"波位数不匹配: 期望{self.constants.W}, 实际{config_data['constants']['W']}")
        
            # *** 状态维度兼容性检查 ***
            expected_state_dim = self._calculate_state_dim()
            saved_state_dim = config_data['network_architecture']['state_dim']
            if saved_state_dim != expected_state_dim:
                raise ValueError(
                    f"⚠️ 状态维度不匹配！\n"
                    f"  当前版本: {expected_state_dim}维\n"
                    f"  保存的模型: {saved_state_dim}维\n"
                    f"  {'消融版本不能加载完整版本的模型' if expected_state_dim < saved_state_dim else '完整版本不能加载消融版本的模型'}！"
                )
        
        # 2. 加载Actor网络
        actor_dir = os.path.join(model_path, "actors")
        for j in range(self.constants.J):
            actor_path = os.path.join(actor_dir, f"actor_agent_{j}.pth")
            if os.path.exists(actor_path):
                self.agents[j].actor.load_state_dict(torch.load(actor_path))
                print(f"  已加载Actor {j}")
        
        # 2.5. 加载Target Actor网络
        target_actor_dir = os.path.join(model_path, "target_actors")
        for j in range(self.constants.J):
            target_actor_path = os.path.join(target_actor_dir, f"target_actor_agent_{j}.pth")
            if os.path.exists(target_actor_path):
                self.agents[j].target_actor.load_state_dict(torch.load(target_actor_path))
                print(f"  已加载Target Actor {j}")
            else:
                # 如果没有保存的target_actor，用当前actor初始化
                print(f"  Target Actor {j} 不存在，使用当前Actor初始化")
                self.agents[j].target_actor.load_state_dict(self.agents[j].actor.state_dict())
        
        # 3. 加载全局Critic网络
        critic_path = os.path.join(model_path, "global_critic.pth")
        if os.path.exists(critic_path):
            self.global_critic.load_state_dict(torch.load(critic_path))
            print(f"  已加载Global Critic")
        
        # 4. 如果是继续训练，加载完整状态
        if for_continue_training:
            # 加载目标网络
            target_critic_path = os.path.join(model_path, "target_global_critic.pth")
            if os.path.exists(target_critic_path):
                self.target_global_critic.load_state_dict(torch.load(target_critic_path))
                print(f"  已加载Target Critic")
            
            # 加载优化器状态
            optim_dir = os.path.join(model_path, "optimizers")
            if os.path.exists(optim_dir):
                # Actor优化器
                for j in range(self.constants.J):
                    actor_optim_path = os.path.join(optim_dir, f"actor_optimizer_{j}.pth")
                    if os.path.exists(actor_optim_path):
                        self.agents[j].actor_optimizer.load_state_dict(torch.load(actor_optim_path))
                
                # Critic优化器
                critic_optim_path = os.path.join(optim_dir, "critic_optimizer.pth")
                if os.path.exists(critic_optim_path):
                    self.global_critic_optimizer.load_state_dict(torch.load(critic_optim_path))
                
                print(f"  已加载优化器状态")
            
            # 加载训练状态
            training_state_path = os.path.join(model_path, "training_state.json")
            if os.path.exists(training_state_path):
                with open(training_state_path, 'r') as f:
                    training_state = json.load(f)
                
                self.current_round = training_state.get('current_round', 0)
                self.current_training_agent = training_state.get('current_training_agent', 0)
                self.env.episode_counter = training_state.get('episode_counter', 0)
                
                # 恢复智能体状态
                for j in range(self.constants.J):
                    if str(j) in training_state.get('agent_episodes', {}):
                        self.agents[j].current_episode = training_state['agent_episodes'][str(j)]
                    if str(j) in training_state.get('action_counters', {}):
                        self.agents[j].action_counter = training_state['action_counters'][str(j)]
                
                print(f"  已加载训练状态 (轮次: {self.current_round})")
            
            # 加载固定策略
            policies_dir = os.path.join(model_path, "fixed_policies")
            if os.path.exists(policies_dir):
                self.fixed_policies = {}
                for j in range(self.constants.J):
                    policy_path = os.path.join(policies_dir, f"fixed_policy_agent_{j}.pth")
                    if os.path.exists(policy_path):
                        self.fixed_policies[j] = torch.load(policy_path)
                print(f"  已加载固定策略 ({len(self.fixed_policies)} 个)")
        
        # 5. 加载奖励归一化器
        transformer_path = os.path.join(model_path, "reward_transformer.json")
        if os.path.exists(transformer_path):
            with open(transformer_path, 'r') as f:
                transformer_data = json.load(f)
            
            self.reward_transformer.saturation_factor = transformer_data['saturation_factor']
            self.reward_transformer.max_sinr_clip = transformer_data.get('max_sinr_clip', 500.0)
            self.reward_transformer.reference_sinr = transformer_data.get(
                'reference_sinr',
                self.reward_transformer.reference_sinr
            )
            self.reward_transformer.mode = transformer_data.get(
                'mode',
                self.reward_transformer.mode
            )
            self.reward_transformer.reward_clip = transformer_data.get(
                'reward_clip',
                self.reward_transformer.reward_clip
            )
            self.reward_transformer._log_ref = np.log10(self.reward_transformer.reference_sinr)
            print(f"  已加载奖励变换器")
        
        print(f"✅ 模型加载完成！")
    
    def continue_training(self, additional_rounds: int = None, additional_episodes_per_agent: int = None):
        """
        继续训练已加载的COMA模型
        
        Args:
            additional_rounds: 额外训练轮次（如果为None，继续原计划）
            additional_episodes_per_agent: 每轮额外的episode数
        """
        if additional_rounds is not None:
            self.num_rounds = self.current_round + additional_rounds
            print(f"继续训练 {additional_rounds} 轮 (从第 {self.current_round + 1} 轮开始)")
        
        if additional_episodes_per_agent is not None:
            self.episodes_per_agent = additional_episodes_per_agent
            print(f"每轮训练 {additional_episodes_per_agent} 个episodes")

        self.train()
        print("继续训练完成！")

# =====================================================================
# 9. 模型测试
# =====================================================================

class ModelTester:
    """模型测试工具类"""
    
    def __init__(self, constants: PhysicalConstants = None):
        self.constants = constants or PhysicalConstants()
    
    def load_and_test_model(self, model_path: str, num_test_episodes: int = 50):
        """
        加载保存的模型并进行测试
        
        Args:
            model_path: 保存的模型路径
            num_test_episodes: 测试episode数量
        
        Returns:
            测试结果字典
        """
        # 读取模型配置
        config_path = os.path.join(model_path, "model_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"模型配置文件不存在: {config_path}")
        
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        print(f"加载模型配置:")
        print(f"  保存时间: {config_data['save_timestamp']}")
        print(f"  基站数: {config_data['constants']['J']}")
        print(f"  波位数: {config_data['constants']['W']}")
        print(f"  用于继续训练: {config_data.get('saved_for_continue_training', False)}")
        
        # 重建环境和训练器
        trainer = CTDETrainer(self.constants)
        
        # 加载模型（仅用于推理）
        trainer.load_model(model_path, for_continue_training=False)
        
        # 测试模型
        print(f"\n开始测试模型，运行 {num_test_episodes} 个episodes...")
        test_results = trainer.evaluate(num_episodes=num_test_episodes)
        
        print("\n测试结果:")
        print(f"平均SINR: {test_results['mean_sinr']:.6f} ± {test_results['std_sinr']:.6f}")
        for j in range(self.constants.J):
            print(f"基站{j+1}: {test_results['agent_sinr'][j]['mean']:.6f} ± {test_results['agent_sinr'][j]['std']:.6f}")
        
        return test_results
    
    def compare_models(self, model_paths: List[str], model_names: List[str] = None, 
                      num_test_episodes: int = 100):
        """
        比较多个模型的性能
        
        Args:
            model_paths: 模型路径列表
            model_names: 模型名称列表
            num_test_episodes: 测试episode数量
        """
        if model_names is None:
            model_names = [f"Model_{i+1}" for i in range(len(model_paths))]
        
        print(f"开始比较 {len(model_paths)} 个模型的性能...")
        
        results = {}
        for i, (path, name) in enumerate(zip(model_paths, model_names)):
            print(f"\n=== 测试 {name} ===")
            results[name] = self.load_and_test_model(path, num_test_episodes)
        
        # 性能对比
        print(f"\n{'='*50}")
        print("模型性能对比")
        print(f"{'='*50}")
        print(f"{'模型名称':<15} {'平均SINR':<12} {'标准差':<10} {'基站1':<10} {'基站2':<10} {'基站3':<10} {'基站4':<10}")
        print("-" * 80)
        
        for name, result in results.items():
            agent_sinrs = [f"{result['agent_sinr'][j]['mean']:.4f}" for j in range(self.constants.J)]
            print(f"{name:<15} {result['mean_sinr']:<12.6f} {result['std_sinr']:<10.4f} " + 
                  " ".join(f"{sinr:<10}" for sinr in agent_sinrs))
        
        return results
    
# =====================================================================
# 10. 基线方法：Round-Robin调度
# =====================================================================

class RoundRobinBaseline:
    """Round-Robin基线方法"""
    def __init__(self, constants: PhysicalConstants):
        self.constants = constants
        self.env = RadarEnvironment(constants)
        
        self.schedule = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 固定序列，所有基站同步
        print(f"   📋 规则：时间步t，所有基站使用波束{self.schedule}[t]")
    
    def evaluate(self, num_episodes: int = 100, eval_env: RadarEnvironment = None) -> Dict:
        """评估Round-Robin基线"""
        print(f"🔄 评估Round-Robin基线，运行 {num_episodes} 个episodes...")
        
        env = eval_env if eval_env is not None else self.env
        
        episode_sinr = []
        agent_sinr = {j: [] for j in range(self.constants.J)}
        
        # 验证前几个episodes的轮询执行
        debug_episodes = min(3, num_episodes)
        
        for episode in range(num_episodes):
            global_state = env.reset()
            episode_data = []
            
            # 记录动作序列用于验证
            episode_actions = []
            
            for timestep in range(self.constants.W):
                actions = {}
                
                # 核心逻辑：所有基站在时间步t使用波束schedule[t]
                target_beam = self.schedule[timestep]
                
                # 所有基站使用相同的目标波束
                for j in range(self.constants.J):
                    # 检查波束是否可用（正常情况下应该总是可用）
                    if target_beam in env.B_rem[j]:
                        actions[j] = target_beam
                    else:
                        # 异常情况：理论上不应该发生
                        available = list(env.B_rem[j])
                        actions[j] = available[0] if available else target_beam
                        if episode < debug_episodes:
                            print(f"⚠️  Episode {episode+1}, 时间步{timestep}: 基站{j}无法使用波束{target_beam}")
                
                episode_actions.append([actions[j] for j in range(self.constants.J)])
                
                # 执行动作
                next_global_state, sinr, done, info = env.step(actions, timestep)
                
                episode_data.append({
                    'timestep': timestep,
                    'actions': actions,
                    'sinr': sinr,
                    'sinr_values': info['sinr_values']
                })
                
                global_state = next_global_state
                if done:
                    break
            
            # 验证轮询序列（仅前几个episodes）
            if episode < debug_episodes:
                print(f"\n🔍 Episode {episode + 1} 轮询验证:")
                print(f"   期望序列: {self.schedule}")
                
                all_correct = True
                for j in range(self.constants.J):
                    actual_seq = [episode_actions[t][j] for t in range(len(episode_actions))]
                    is_correct = actual_seq == self.schedule
                    status = "✅" if is_correct else "❌"
                    print(f"   基站{j}: {actual_seq} {status}")
                    if not is_correct:
                        all_correct = False
                
                print(f"   所有基站轮询正确: {'✅' if all_correct else '❌'}")
            
            # 统计episode结果
            episode_sinr_avg = np.mean([step['sinr'] for step in episode_data])
            episode_sinr.append(episode_sinr_avg)
            
            # 统计各基站SINR
            for j in range(self.constants.J):
                agent_avg_sinr = np.mean([
                    safe_sinr_value(step['sinr_values'].get(j))
                    for step in episode_data
                ])
                agent_sinr[j].append(agent_avg_sinr)
        
        # 最终结果
        results = {
            'mean_sinr': np.mean(episode_sinr),
            'std_sinr': np.std(episode_sinr),
            'episode_sinr_values': episode_sinr,
            'agent_sinr': {j: {'mean': np.mean(agent_sinr[j]), 'std': np.std(agent_sinr[j])} 
                          for j in range(self.constants.J)}
        }
        
        print(f"\n✅ Round-Robin评估结果:")
        print(f"   平均SINR: {results['mean_sinr']:.6f} ± {results['std_sinr']:.6f}")
        for j in range(self.constants.J):
            print(f"   基站{j+1}: {results['agent_sinr'][j]['mean']:.6f} ± {results['agent_sinr'][j]['std']:.6f}")
        
        return results

# =====================================================================
# 11. 主函数和实验运行
# =====================================================================

def smooth_curve(data, window_size=50):
    """使用移动平均对曲线进行平滑处理"""
    if len(data) < window_size:
        window_size = max(1, len(data) // 5)  # 动态调整窗口大小
    
    # 使用uniform_filter1d进行移动平均
    smoothed = uniform_filter1d(np.array(data, dtype=float), size=window_size)
    return smoothed

def plot_training_curves(training_stats: Dict, save_path: str = os.path.join("outputs", "COMA_97dim_local_observation_baseline", "training_curves.png")):
    """训练曲线绘制函数"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    colors = ['blue', 'red', 'green', 'orange']
    window_size = 50  # 平滑窗口大小，可调整
    
    # 1. 各智能体Episode Rewards（原始+平滑）
    for j in range(4):
        if j in training_stats['episode_rewards'] and training_stats['episode_rewards'][j]:
            data = training_stats['episode_rewards'][j]
            episodes = range(len(data))
            
            # 原始数据（透明）
            ax1.plot(episodes, data, color=colors[j], alpha=0.3, linewidth=0.5)
            
            # 平滑数据（突出）
            smoothed_data = smooth_curve(data, window_size)
            ax1.plot(episodes, smoothed_data, label=f'Agent {j+1}', 
                    color=colors[j], linewidth=2)
    
    ax1.set_title('Episode Rewards by Agent (Smoothed)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 各智能体Episode SINR（原始+平滑）
    for j in range(4):
        if j in training_stats['episode_sinr'] and training_stats['episode_sinr'][j]:
            data = training_stats['episode_sinr'][j]
            episodes = range(len(data))
            
            # 原始数据（透明）
            ax2.plot(episodes, data, color=colors[j], alpha=0.3, linewidth=0.5)
            
            # 平滑数据（突出）
            smoothed_data = smooth_curve(data, window_size)
            ax2.plot(episodes, smoothed_data, label=f'Agent {j+1}', 
                    color=colors[j], linewidth=2)
    
    ax2.set_title('Episode SINR by Agent (Smoothed)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('SINR')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Actor损失（平滑）
    loss_window = 20  # 损失曲线用较小的窗口
    for j in range(4):
        if training_stats['agent_stats'][j]['actor_losses']:
            data = training_stats['agent_stats'][j]['actor_losses']
            steps = range(len(data))
            
            # 原始数据（透明）
            ax3.plot(steps, data, color=colors[j], alpha=0.2, linewidth=0.5)
            
            # 平滑数据
            smoothed_data = smooth_curve(data, loss_window)
            ax3.plot(steps, smoothed_data, label=f'Agent {j+1}', 
                    color=colors[j], linewidth=2)
    
    ax3.set_title('Actor Losses (Smoothed)')
    ax3.set_xlabel('Update Steps')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Critic损失（平滑）
    for j in range(4):
        if training_stats['agent_stats'][j]['critic_losses']:
            data = training_stats['agent_stats'][j]['critic_losses']
            steps = range(len(data))
            
            # 原始数据（透明）
            ax4.plot(steps, data, color=colors[j], alpha=0.2, linewidth=0.5)
            
            # 平滑数据
            smoothed_data = smooth_curve(data, loss_window)
            ax4.plot(steps, smoothed_data, label=f'Agent {j+1}', 
                    color=colors[j], linewidth=2)
    
    ax4.set_title('Critic Losses (Smoothed)')
    ax4.set_xlabel('Update Steps')
    ax4.set_ylabel('Loss')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"训练曲线已保存到: {save_path}")

def run_experiment(use_fixed_seed: bool = False, base_seed: int = 42,
                  actor_lr: float = 1e-4, critic_lr: float = 5e-4,
                  save_model: bool = False, model_save_dir: str = os.path.join("outputs", "COMA_97dim_local_observation_baseline", "saved_models"),
                  load_model_path: str = None, continue_training: bool = False,
                  additional_rounds: int = None, additional_episodes_per_agent: int = None,
                  eval_episodes: int = 50):
    """
    运行完整实验
    
    Args:
        use_fixed_seed: True=调试模式(完全可复现), False=训练模式(目标多样化)
        base_seed: 固定种子模式下的基础种子
        actor_lr: Actor学习率
        critic_lr: Critic学习率
        save_model: 是否保存训练好的模型
        model_save_dir: 模型保存目录
        load_model_path: 要加载的模型路径（如果不为None）
        continue_training: 是否继续训练加载的模型
        additional_rounds: 继续训练的额外轮次
        eval_episodes: COMA和Round-Robin共用的公平评估episode数
    """
    print("=" * 60)
    print("多雷达基站波束资源调度仿真实验")
    print("基于标准COMA架构")
    print("=" * 60)
    
    # 初始化物理常数
    constants = PhysicalConstants()
    print(f"仿真参数:")
    print(f"  基站数量: {constants.J}")
    print(f"  每站波位数: {constants.W}")
    print(f"  载频: {constants.fc/1e9:.1f} GHz")
    print(f"  基站覆盖区域: {constants.d}m × {constants.d}m")
    print(f"  目标数量范围: {constants.target_num_range}")
    
    # 创建训练器
    trainer = CTDETrainer(constants, use_fixed_seed=use_fixed_seed, base_seed=base_seed,
                     actor_lr=actor_lr, critic_lr=critic_lr)
    
    # 如果指定了加载路径
    if load_model_path:
        print(f"\n加载预训练模型: {load_model_path}")
        trainer.load_model(load_model_path, for_continue_training=continue_training)
        
        if continue_training:
            print("继续训练模式")
            trainer.continue_training(additional_rounds=additional_rounds, 
                                      additional_episodes_per_agent=additional_episodes_per_agent)
        else:
            print("仅用于评估的加载模式")
    else:
        # 从头开始训练
        trainer.train()
    
    # 保存模型
    if save_model:
        print("\n" + "="*40)
        print("保存训练好的模型")
        print("="*40)
        model_path = trainer.save_model(save_dir=model_save_dir, save_for_continue_training=True)
    
    # 评估COMA模型
    print("\n" + "="*40)
    print("评估训练好的COMA模型")
    print("="*40)
    shared_eval_seed = trainer.seed_manager.get_evaluation_seed()
    ctde_results = trainer.evaluate(num_episodes=eval_episodes, eval_seed=shared_eval_seed)
    
    # 评估Round-Robin基线
    print("\n" + "="*40)
    print("评估Round-Robin基线")
    print("="*40)
    rr_baseline = RoundRobinBaseline(constants)
    rr_eval_env = RadarEnvironment(constants, SeedManager(shared_eval_seed))
    rr_results = rr_baseline.evaluate(num_episodes=eval_episodes, eval_env=rr_eval_env)
    
    # 性能对比
    print("\n" + "="*40)
    print("性能对比结果")
    print("="*40)
    print(f"COMA平均SINR: {ctde_results['mean_sinr']:.6f} ± {ctde_results['std_sinr']:.6f}")
    print(f"Round-Robin平均SINR: {rr_results['mean_sinr']:.6f} ± {rr_results['std_sinr']:.6f}")
    
    improvement = ((ctde_results['mean_sinr'] - rr_results['mean_sinr']) / rr_results['mean_sinr']) * 100
    print(f"性能提升: {improvement:.2f}%")
    paired_ctde = np.asarray(ctde_results.get('episode_sinr_values', []), dtype=np.float64)
    paired_rr = np.asarray(rr_results.get('episode_sinr_values', []), dtype=np.float64)
    if paired_ctde.size == paired_rr.size and paired_ctde.size > 0:
        paired_diff = paired_ctde - paired_rr
        paired_ratio = paired_diff / np.maximum(np.abs(paired_rr), 1e-12) * 100.0
        win_tolerance = np.maximum(1e-6, np.abs(paired_rr) * 1e-9)
        paired_wins = paired_diff > win_tolerance
        paired_losses = paired_diff < -win_tolerance
        paired_ties = ~(paired_wins | paired_losses)
        print(f"配对平均提升: {paired_diff.mean():.6f} SINR ({paired_ratio.mean():.2f}%)")
        print(f"配对胜率: {paired_wins.mean() * 100:.1f}% ({int(paired_wins.sum())}/{paired_diff.size})")
        print(f"配对负率: {paired_losses.mean() * 100:.1f}% ({int(paired_losses.sum())}/{paired_diff.size}), "
              f"平局率: {paired_ties.mean() * 100:.1f}% ({int(paired_ties.sum())}/{paired_diff.size})")
    
    # 各基站性能对比
    print("\n各基站SINR对比:")
    print("基站\tCOMA\t\tRound-Robin\t提升")
    print("-" * 50)
    for j in range(constants.J):
        ctde_sinr = ctde_results['agent_sinr'][j]['mean']
        rr_sinr = rr_results['agent_sinr'][j]['mean']
        improvement_j = ((ctde_sinr - rr_sinr) / rr_sinr) * 100
        print(f"{j+1}\t{ctde_sinr:.6f}\t{rr_sinr:.6f}\t{improvement_j:.2f}%")
    
    # 绘制训练曲线
    plot_training_curves(trainer.training_stats)
    
    print("\n实验完成！")
    
    result = {
        'ctde_results': ctde_results,
        'rr_results': rr_results,
        'training_stats': trainer.training_stats
    }
    
    # 如果保存了模型，将路径添加到结果中
    if save_model:
        result['model_path'] = model_path
    
    return result


if __name__ == "__main__":
    USE_TRAINING_MODE = True  # 训练模式开关
    SAVE_MODEL = True  # 保存模型开关
    
    # 继续训练模式开关
    CONTINUE_TRAINING = False
    LOAD_MODEL_PATH = None  # 如果要继续训练，设置为模型路径
    ADDITIONAL_ROUNDS = 30   # 继续训练的轮次
    EPISODES_PER_AGENT_CONTINUE = 1000   # 继续训练各智能体episode数
    
    # 测试模式开关
    TEST_SAVED_MODEL = False
    TEST_MODEL_PATH = None  # 要测试的模型路径
    
    if TEST_SAVED_MODEL and TEST_MODEL_PATH:
        # 纯测试模式
        print("=" * 60)
        print("模型测试模式")
        print("=" * 60)
        
        tester = ModelTester()
        test_results = tester.load_and_test_model(TEST_MODEL_PATH, num_test_episodes=100)
        
    elif CONTINUE_TRAINING and LOAD_MODEL_PATH:
        # 继续训练模式
        print("继续训练模式")
        results = run_experiment(
            use_fixed_seed=False,
            save_model=SAVE_MODEL,
            load_model_path=LOAD_MODEL_PATH,
            continue_training=True,
            additional_rounds=ADDITIONAL_ROUNDS,
            additional_episodes_per_agent=EPISODES_PER_AGENT_CONTINUE
        )
        
    else:
        # 正常训练模式
        if USE_TRAINING_MODE:
            print("训练模式：目标多样化，网络可复现")
            results = run_experiment(
                use_fixed_seed=False, 
                save_model=SAVE_MODEL,
                model_save_dir=os.path.join("outputs", "COMA_97dim_local_observation_baseline", "saved_models")
            )
            
        else:
            print("调试模式：完全可复现，便于调试")
            results = run_experiment(
                use_fixed_seed=True, 
                base_seed=42,
                save_model=SAVE_MODEL,
                model_save_dir=os.path.join("outputs", "COMA_97dim_local_observation_baseline", "debug_models")
            )
        
        # 如果保存了模型，打印保存路径
        if SAVE_MODEL and 'model_path' in results:
            print(f"\n模型已保存到: {results['model_path']}")
