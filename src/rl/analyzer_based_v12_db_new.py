"""
扩展的策略分析模块（带时间戳版本，dB值版本）
=====================================

功能：
1. Round-Robin策略分析（原有功能）
2. CTDE模型分析（新增功能）
3. 生成相同格式的详细数据和可视化
4. 所有保存文件都带有时间戳
5. 所有SINR值以dB为单位显示
会议论文用的就是这一版

作者：基于Round-Robin分析模块扩展
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
import matplotlib.animation as animation
from datetime import datetime
import json
import torch
from typing import Dict, List, Tuple, Optional
import copy
import importlib
import sys
import random

# 导入原训练代码中的类
from v12_1_90degree_normsinr_realscene_bf import (
    PhysicalConstants, 
    RadarEnvironment, 
    RoundRobinBaseline,
    SeedManager
    # CTDETrainer,
    # ActorNetwork,
    # StateEncoder
)

# 设置中文字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 13

def import_from_version(version: str):
    """
    根据版本动态导入对应的类
    
    Args:
        version: 'v12_4' 或 'v12_5'
    """
    if version == 'v12_4':
        module_name = 'v12_4_trdexpect_normsinr_realscene_bf'
    elif version == 'v12_5':
        module_name = 'v12_5_noplcyss_trdca_normsinr_realscene_bf'
    else:
        raise ValueError(f"不支持的版本: {version}")
    
    try:
        module = importlib.import_module(module_name)
        return {
            'ActorNetwork': module.ActorNetwork,
            'StateEncoder': module.StateEncoder,
            'CTDETrainer': module.CTDETrainer
        }
    except ImportError as e:
        raise ImportError(f"无法导入 {module_name}: {e}")

def linear_to_db(linear_value):
    """将线性值转换为dB值，None表示无目标"""
    if linear_value is None or (isinstance(linear_value, float) and np.isnan(linear_value)):
        return None  # ✅ 保持None
    if linear_value <= 0:
        return -np.inf
    return 10 * np.log10(linear_value)

def get_timestamp() -> str:
    """获取当前时间戳字符串，格式：YYYYMMDD_HHMMSS"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_timestamped_dir(base_dir: str = "analysis_results") -> str:
    """创建带时间戳的结果目录"""
    timestamp = get_timestamp()
    timestamped_dir = os.path.join(base_dir, f"analysis_{timestamp}")
    os.makedirs(timestamped_dir, exist_ok=True)
    return timestamped_dir

class DetailedRoundRobinAnalyzer:
    """详细的Round-Robin分析器（原有功能）"""
    
    def __init__(self, constants: PhysicalConstants = None, seed: int = 42):
        self.constants = constants or PhysicalConstants()
        self.seed_manager = SeedManager(seed)
        self.env = RadarEnvironment(self.constants, self.seed_manager)
        
        # 轮询序列
        self.schedule = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        
        # 存储分析数据
        self.episode_data = []
        self.sinr_statistics = {}
        
        print(f"Round-Robin分析器初始化完成")
        print(f"基站数量: {self.constants.J}")
        print(f"波位数: {self.constants.W}")
        print(f"轮询序列: {self.schedule}")
    
    def run_analysis(self, num_episodes: int = 100) -> Dict:
        """运行完整分析"""
        print(f"\n开始运行 {num_episodes} 个episode的Round-Robin分析...")
        
        all_episode_sinr = []
        all_agent_sinr = {j: [] for j in range(self.constants.J)}
        detailed_last_episode = None

        all_interference_targets = []  # 每个episode的干扰目标总数
        all_direct_interferences = []  # 每个episode的直射干扰事件总数
        
        for episode in range(num_episodes):
            # 重置环境
            global_state = self.env.reset()
            episode_sinr_data = []
            episode_detailed_data = []

            ep_interference_targets = 0
            ep_direct_interferences = 0
            
            for timestep in range(self.constants.W):
                # Round-Robin策略：所有基站使用相同波束
                target_beam = self.schedule[timestep]
                actions = {j: target_beam for j in range(self.constants.J)}
                
                interference_count = self.env.count_interference_targets(actions)
                direct_interference_count = self.env.count_direct_interference_events(actions)
                ep_interference_targets += interference_count
                ep_direct_interferences += direct_interference_count

                # 执行动作
                next_global_state, sinr, done, info = self.env.step(actions, timestep)
                
                # 将线性值转换为dB值
                sinr_db = linear_to_db(sinr)
                sinr_values_db = {j: linear_to_db(info['sinr_values'][j]) for j in range(self.constants.J)}
                
                # 记录详细数据
                step_data = {
                    'timestep': timestep,
                    'actions': actions.copy(),
                    'sinr': sinr_db,
                    'sinr_values': sinr_values_db,
                    'targets': copy.deepcopy(info['targets']),
                    'I': info['I'].copy(),
                    'current_beam': info['current_beam'].copy()
                }
                
                episode_sinr_data.append(sinr_db)
                episode_detailed_data.append(step_data)
                
                global_state = next_global_state
                if done:
                    break
            
            # ✅ 记录episode统计（排除None值）
            valid_sinr_data = [s for s in episode_sinr_data if s is not None]
            if valid_sinr_data:
                episode_avg_sinr = np.mean(valid_sinr_data)
            else:
                episode_avg_sinr = None
            all_episode_sinr.append(episode_avg_sinr)
            
            # ✅ 记录各基站SINR（排除None值）
            for j in range(self.constants.J):
                agent_episode_sinr = [step['sinr_values'][j] for step in episode_detailed_data 
                                     if step['sinr_values'][j] is not None]
                if agent_episode_sinr:
                    agent_avg_sinr = np.mean(agent_episode_sinr)
                else:
                    agent_avg_sinr = None
                all_agent_sinr[j].append(agent_avg_sinr)
            
            all_interference_targets.append(ep_interference_targets)
            all_direct_interferences.append(ep_direct_interferences)
            
            # 保存最后一个episode的详细数据
            if episode == num_episodes - 1:
                detailed_last_episode = episode_detailed_data
            
            # 进度显示
            if (episode + 1) % 20 == 0:
                print(f"完成 {episode + 1}/{num_episodes} episodes...")
        
        # 计算统计数据（排除None值）
        valid_global_sinr = [s for s in all_episode_sinr if s is not None]
        self.sinr_statistics = {
            'strategy_name': 'Round-Robin',
            'num_episodes': num_episodes,
            'global_mean_sinr': np.mean(valid_global_sinr) if valid_global_sinr else None,
            'global_std_sinr': np.std(valid_global_sinr) if valid_global_sinr else None,
            'agent_statistics': {},
            'last_episode_detail': detailed_last_episode,
            'analysis_timestamp': get_timestamp(),
            'interference_targets': all_interference_targets,
            'direct_interferences': all_direct_interferences,
            'mean_interference_targets': np.mean(all_interference_targets),
            'std_interference_targets': np.std(all_interference_targets),
            'mean_direct_interferences': np.mean(all_direct_interferences),
            'std_direct_interferences': np.std(all_direct_interferences)
        }
        
        for j in range(self.constants.J):
            # ✅ 排除None值
            valid_agent_sinr = [s for s in all_agent_sinr[j] if s is not None]
            self.sinr_statistics['agent_statistics'][j] = {
                'mean_sinr': np.mean(valid_agent_sinr) if valid_agent_sinr else None,
                'std_sinr': np.std(valid_agent_sinr) if valid_agent_sinr else None,
                'episode_sinr_list': all_agent_sinr[j]
            }
        
        print(f"Round-Robin分析完成！")
        print(f"全局平均SINR: {self.sinr_statistics['global_mean_sinr']:.6f} dB")
        print(f"平均干扰目标数: {self.sinr_statistics['mean_interference_targets']:.2f}")
        print(f"平均直射干扰事件数: {self.sinr_statistics['mean_direct_interferences']:.2f}")
        
        return self.sinr_statistics

class DetailedRandomBeamAnalyzer:
    """详细的随机波束分析器（完全对齐RR/CTDE评估流程）"""
    
    def __init__(self, constants: PhysicalConstants = None, seed: int = 42):
        self.constants = constants or PhysicalConstants()
        self.seed_manager = SeedManager(seed)
        self.env = RadarEnvironment(self.constants, self.seed_manager)
        
        # 存储分析数据
        self.episode_data = []
        self.sinr_statistics = {}
        
        print(f"随机波束分析器初始化完成")
        print(f"基站数量: {self.constants.J}")
        print(f"波位数: {self.constants.W}")
        print(f"   📋 规则：每个时间步，每个基站从剩余波束中随机选择")
    
    def run_analysis(self, num_episodes: int = 100) -> Dict:
        """运行完整分析（与RR/CTDE流程完全一致）"""
        print(f"\n开始运行 {num_episodes} 个episode的随机波束分析...")
        
        all_episode_sinr = []
        all_agent_sinr = {j: [] for j in range(self.constants.J)}
        detailed_last_episode = None

        all_interference_targets = []  # 每个episode的干扰目标总数
        all_direct_interferences = []  # 每个episode的直射干扰事件总数
        
        for episode in range(num_episodes):
            # 为每个episode设置随机种子
            episode_seed = self.seed_manager.get_environment_seed(episode)
            np.random.seed(episode_seed)
            random.seed(episode_seed)
            
            # 重置环境
            global_state = self.env.reset()
            episode_sinr_data = []
            episode_detailed_data = []

            ep_interference_targets = 0
            ep_direct_interferences = 0
            
            for timestep in range(self.constants.W):
                # 随机策略：每个基站从剩余可用波束中随机选择
                actions = {}
                for j in range(self.constants.J):
                    available_beams = list(global_state['B_rem'][j])
                    
                    if available_beams:
                        actions[j] = random.choice(available_beams)
                    else:
                        # 理论上不应该发生
                        actions[j] = 0
                
                # 统计干扰
                interference_count = self.env.count_interference_targets(actions)
                direct_interference_count = self.env.count_direct_interference_events(actions)
                ep_interference_targets += interference_count
                ep_direct_interferences += direct_interference_count

                # 执行动作
                next_global_state, sinr, done, info = self.env.step(actions, timestep)
                
                # 将线性值转换为dB值
                sinr_db = linear_to_db(sinr)
                sinr_values_db = {j: linear_to_db(info['sinr_values'][j]) for j in range(self.constants.J)}
                
                # ✅ 记录详细数据（与RR/CTDE完全一致）
                step_data = {
                    'timestep': timestep,
                    'actions': actions.copy(),
                    'sinr': sinr_db,
                    'sinr_values': sinr_values_db,
                    'targets': copy.deepcopy(info['targets']),
                    'I': info['I'].copy(),
                    'current_beam': info['current_beam'].copy()
                }
                
                episode_sinr_data.append(sinr_db)
                episode_detailed_data.append(step_data)
                
                global_state = next_global_state
                if done:
                    break
            
            # ✅ 记录episode统计（排除None值）
            valid_sinr_data = [s for s in episode_sinr_data if s is not None]
            if valid_sinr_data:
                episode_avg_sinr = np.mean(valid_sinr_data)
            else:
                episode_avg_sinr = None
            all_episode_sinr.append(episode_avg_sinr)
            
            # ✅ 记录各基站SINR（排除None值）
            for j in range(self.constants.J):
                agent_episode_sinr = [step['sinr_values'][j] for step in episode_detailed_data 
                                     if step['sinr_values'][j] is not None]
                if agent_episode_sinr:
                    agent_avg_sinr = np.mean(agent_episode_sinr)
                else:
                    agent_avg_sinr = None
                all_agent_sinr[j].append(agent_avg_sinr)
            
            all_interference_targets.append(ep_interference_targets)
            all_direct_interferences.append(ep_direct_interferences)
            
            # 保存最后一个episode的详细数据
            if episode == num_episodes - 1:
                detailed_last_episode = episode_detailed_data
            
            # 进度显示
            if (episode + 1) % 20 == 0:
                print(f"完成 {episode + 1}/{num_episodes} episodes...")
        
        # ✅ 计算统计数据（排除None值，格式与RR/CTDE完全一致）
        valid_global_sinr = [s for s in all_episode_sinr if s is not None]
        self.sinr_statistics = {
            'strategy_name': 'Random-Beam',
            'num_episodes': num_episodes,
            'global_mean_sinr': np.mean(valid_global_sinr) if valid_global_sinr else None,
            'global_std_sinr': np.std(valid_global_sinr) if valid_global_sinr else None,
            'agent_statistics': {},
            'last_episode_detail': detailed_last_episode,
            'analysis_timestamp': get_timestamp(),
            'interference_targets': all_interference_targets,
            'direct_interferences': all_direct_interferences,
            'mean_interference_targets': np.mean(all_interference_targets),
            'std_interference_targets': np.std(all_interference_targets),
            'mean_direct_interferences': np.mean(all_direct_interferences),
            'std_direct_interferences': np.std(all_direct_interferences)
        }
        
        for j in range(self.constants.J):
            # ✅ 排除None值
            valid_agent_sinr = [s for s in all_agent_sinr[j] if s is not None]
            self.sinr_statistics['agent_statistics'][j] = {
                'mean_sinr': np.mean(valid_agent_sinr) if valid_agent_sinr else None,
                'std_sinr': np.std(valid_agent_sinr) if valid_agent_sinr else None,
                'episode_sinr_list': all_agent_sinr[j]
            }
        
        print(f"随机波束分析完成！")
        print(f"全局平均SINR: {self.sinr_statistics['global_mean_sinr']:.6f} dB")
        print(f"平均干扰目标数: {self.sinr_statistics['mean_interference_targets']:.2f}")
        print(f"平均直射干扰事件数: {self.sinr_statistics['mean_direct_interferences']:.2f}")
        
        return self.sinr_statistics

class DetailedCTDEAnalyzer:
    """详细的CTDE模型分析器（新增功能）"""
    
    def __init__(self, constants: PhysicalConstants = None, seed: int = 42):
        self.constants = constants or PhysicalConstants()
        self.seed_manager = SeedManager(seed)
        self.env = RadarEnvironment(self.constants, self.seed_manager)
        
        # CTDE相关 - 延迟初始化
        self.agents = {}
        self.state_encoders = {}

        self.model_path = None

        # ✅ 新增：存储导入的类（在load_model时初始化）
        self.ActorNetwork = None
        self.StateEncoder = None
        self.model_version = None
        
        # 存储分析数据
        self.episode_data = []
        self.sinr_statistics = {}
        
        print(f"CTDE分析器初始化完成")
        print(f"基站数量: {self.constants.J}")
        print(f"波位数: {self.constants.W}")
    
    def load_model(self, model_path: str):
        """加载保存的CTDE模型 - ✅ 自动检测并导入对应版本"""
        print(f"正在加载CTDE模型: {model_path}")
        
        self.model_path = model_path

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型路径不存在: {model_path}")
        
        # 1. 加载模型配置，检测版本
        config_path = os.path.join(model_path, "model_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"模型配置文件不存在: {config_path}")
        
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        # ✅ 关键：根据配置判断版本
        if 'ablation_info' in config_data:
            # v12_5 消融版本
            self.model_version = 'v12_5'
            expected_state_dim = 97
            print(f"  ✅ 检测到 v12_5 消融版本模型")
            print(f"     - 状态维度: 97维（移除了其他基站策略快照）")
        else:
            # v12_4 完整版本
            self.model_version = 'v12_4'
            expected_state_dim = 129
            print(f"  ✅ 检测到 v12_4 完整版本模型")
            print(f"     - 状态维度: 129维（包含其他基站策略快照）")
        
        # ✅ 2. 动态导入对应版本的类
        print(f"  正在导入 {self.model_version} 版本的类...")
        imported_classes = import_from_version(self.model_version)
        self.ActorNetwork = imported_classes['ActorNetwork']
        self.StateEncoder = imported_classes['StateEncoder']
        print(f"  ✅ 成功导入 {self.model_version} 版本的类")
        
        # 3. 验证配置兼容性
        if config_data['constants']['J'] != self.constants.J:
            raise ValueError(f"基站数量不匹配: 期望{self.constants.J}, 实际{config_data['constants']['J']}")
        if config_data['constants']['W'] != self.constants.W:
            raise ValueError(f"波位数不匹配: 期望{self.constants.W}, 实际{config_data['constants']['W']}")
        
        saved_state_dim = config_data['network_architecture']['state_dim']
        if saved_state_dim != expected_state_dim:
            raise ValueError(f"状态维度不匹配: 期望{expected_state_dim}, 实际{saved_state_dim}")
        
        # 4. 初始化Actor网络和状态编码器
        state_dim = expected_state_dim
        action_dim = self.constants.W
        
        for j in range(self.constants.J):
            # 创建状态编码器（使用导入的类）
            self.state_encoders[j] = self.StateEncoder(self.constants)
            
            # 创建Actor网络（使用导入的类）
            self.agents[j] = self.ActorNetwork(state_dim, action_dim)
        
        # 5. 加载Actor网络权重
        actor_dir = os.path.join(model_path, "actors")
        for j in range(self.constants.J):
            actor_path = os.path.join(actor_dir, f"actor_agent_{j}.pth")
            if os.path.exists(actor_path):
                self.agents[j].load_state_dict(torch.load(actor_path))
                self.agents[j].eval()
                print(f"  已加载Actor {j}")
        
        print("✅ CTDE模型加载完成！")
    
    def select_action(self, agent_id: int, global_state: Dict) -> int:
        """使用CTDE模型选择动作"""
        # 使用对应版本的StateEncoder进行编码
        state = self.state_encoders[agent_id].encode_observation(agent_id, global_state)
        mask = self.state_encoders[agent_id].get_action_mask(agent_id, global_state)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        mask_tensor = torch.FloatTensor(mask).unsqueeze(0)
        
        with torch.no_grad():
            action_probs = self.agents[agent_id](state_tensor, mask_tensor)
            action_probs = action_probs.squeeze(0)
            
            # 确定性选择（贪婪策略）
            action = torch.argmax(action_probs).item()
        
        return action
    
    def run_analysis(self, num_episodes: int = 100) -> Dict:
        """运行完整分析"""
        print(f"\n开始运行 {num_episodes} 个episode的CTDE分析...")
        
        all_episode_sinr = []
        all_agent_sinr = {j: [] for j in range(self.constants.J)}
        detailed_last_episode = None

        all_interference_targets = []
        all_direct_interferences = []
        
        for episode in range(num_episodes):
            # 重置环境
            global_state = self.env.reset()
            episode_sinr_data = []
            episode_detailed_data = []

            ep_interference_targets = 0
            ep_direct_interferences = 0
            
            for timestep in range(self.constants.W):
                # CTDE策略：每个智能体独立决策
                actions = {}
                for j in range(self.constants.J):
                    actions[j] = self.select_action(j, global_state)

                interference_count = self.env.count_interference_targets(actions)
                direct_interference_count = self.env.count_direct_interference_events(actions)
                ep_interference_targets += interference_count
                ep_direct_interferences += direct_interference_count
                
                # 执行动作
                next_global_state, sinr, done, info = self.env.step(actions, timestep)
                
                # 将线性值转换为dB值
                sinr_db = linear_to_db(sinr)
                sinr_values_db = {j: linear_to_db(info['sinr_values'][j]) for j in range(self.constants.J)}
                
                # 记录详细数据
                step_data = {
                    'timestep': timestep,
                    'actions': actions.copy(),
                    'sinr': sinr_db,
                    'sinr_values': sinr_values_db,
                    'targets': copy.deepcopy(info['targets']),
                    'I': info['I'].copy(),
                    'current_beam': info['current_beam'].copy()
                }
                
                episode_sinr_data.append(sinr_db)
                episode_detailed_data.append(step_data)
                
                global_state = next_global_state
                if done:
                    break
            
            # ✅ 记录episode统计（排除None值）
            valid_sinr_data = [s for s in episode_sinr_data if s is not None]
            if valid_sinr_data:
                episode_avg_sinr = np.mean(valid_sinr_data)
            else:
                episode_avg_sinr = None
            all_episode_sinr.append(episode_avg_sinr)
            
            # ✅ 记录各基站SINR（排除None值）
            for j in range(self.constants.J):
                agent_episode_sinr = [step['sinr_values'][j] for step in episode_detailed_data 
                                     if step['sinr_values'][j] is not None]
                if agent_episode_sinr:
                    agent_avg_sinr = np.mean(agent_episode_sinr)
                else:
                    agent_avg_sinr = None
                all_agent_sinr[j].append(agent_avg_sinr)
        
            all_interference_targets.append(ep_interference_targets)
            all_direct_interferences.append(ep_direct_interferences)
            
            # 保存最后一个episode的详细数据
            if episode == num_episodes - 1:
                detailed_last_episode = episode_detailed_data
            
            # 进度显示
            if (episode + 1) % 20 == 0:
                print(f"完成 {episode + 1}/{num_episodes} episodes...")
        
        # 计算统计数据（排除None值）
        valid_global_sinr = [s for s in all_episode_sinr if s is not None]
        self.sinr_statistics = {
            'strategy_name': 'CTDE',
            'num_episodes': num_episodes,
            'global_mean_sinr': np.mean(valid_global_sinr) if valid_global_sinr else None,
            'global_std_sinr': np.std(valid_global_sinr) if valid_global_sinr else None,
            'agent_statistics': {},
            'last_episode_detail': detailed_last_episode,
            'analysis_timestamp': get_timestamp(),
            'model_path': self.model_path,  # 添加这行
            'model_version': self.model_version,  # 添加这行
            'interference_targets': all_interference_targets,
            'direct_interferences': all_direct_interferences,
            'mean_interference_targets': np.mean(all_interference_targets),
            'std_interference_targets': np.std(all_interference_targets),
            'mean_direct_interferences': np.mean(all_direct_interferences),
            'std_direct_interferences': np.std(all_direct_interferences)
        }
        
        for j in range(self.constants.J):
            # ✅ 排除None值
            valid_agent_sinr = [s for s in all_agent_sinr[j] if s is not None]
            self.sinr_statistics['agent_statistics'][j] = {
                'mean_sinr': np.mean(valid_agent_sinr) if valid_agent_sinr else None,
                'std_sinr': np.std(valid_agent_sinr) if valid_agent_sinr else None,
                'episode_sinr_list': all_agent_sinr[j]
            }
        
        print(f"CTDE分析完成！")
        print(f"全局平均SINR: {self.sinr_statistics['global_mean_sinr']:.6f} dB")
        print(f"平均干扰目标数: {self.sinr_statistics['mean_interference_targets']:.2f}")
        print(f"平均直射干扰事件数: {self.sinr_statistics['mean_direct_interferences']:.2f}")
        
        return self.sinr_statistics

class BeamVisualizator:
    """波束可视化器（支持两种策略，突出显示干扰目标，带时间戳）"""
    
    def __init__(self, constants: PhysicalConstants, output_dir: str = None):
        self.constants = constants
        self.output_dir = output_dir or create_timestamped_dir()
        
    def _calculate_beam_sector(self, base_station_idx: int, beam_idx: int, 
                              max_range: float = 800) -> Tuple[np.ndarray, np.ndarray]:
        """计算波束扇形区域的坐标"""
        bs_pos = self.constants.base_stations[base_station_idx]
        beam_angle = self.constants.beam_angles[base_station_idx][beam_idx]
        
        # 波束半宽度
        half_beamwidth = self.constants.theta_bw / 2
        
        # 扇形角度范围
        angles = np.linspace(beam_angle - half_beamwidth, 
                           beam_angle + half_beamwidth, 50)
        
        # 计算扇形边界
        x_coords = []
        y_coords = []
        
        # 起始点（基站位置）
        x_coords.append(bs_pos[0])
        y_coords.append(bs_pos[1])
        
        # 扇形弧线
        for angle in angles:
            x = bs_pos[0] + max_range * np.cos(angle)
            y = bs_pos[1] + max_range * np.sin(angle)
            x_coords.append(x)
            y_coords.append(y)
        
        # 回到起始点
        x_coords.append(bs_pos[0])
        y_coords.append(bs_pos[1])
        
        return np.array(x_coords), np.array(y_coords)
    
    def _is_target_in_beam(self, base_station_idx: int, beam_idx: int, target_pos: Tuple[float, float]) -> bool:
        """判断目标是否在波束照射范围内"""
        bs_pos = self.constants.base_stations[base_station_idx]
        beam_angle = self.constants.beam_angles[base_station_idx][beam_idx]
        
        # 计算目标相对基站的角度
        dx = target_pos[0] - bs_pos[0]
        dy = target_pos[1] - bs_pos[1]
        target_angle = np.arctan2(dy, dx)
        if target_angle < 0:
            target_angle += 2 * np.pi
        
        # 计算角度差
        angle_diff = target_angle - beam_angle
        angle_diff = ((angle_diff + np.pi) % (2 * np.pi)) - np.pi
        
        # 波束半宽度
        half_beamwidth = self.constants.theta_bw / 2
        
        return abs(angle_diff) <= half_beamwidth
    
    def _analyze_target_illumination(self, target_pos: Tuple[float, float], actions: Dict) -> Tuple[bool, int, List[int]]:
        """分析目标的照射情况
        
        返回:
            is_illuminated: 是否被照射
            illumination_count: 照射基站数量
            illuminating_stations: 照射基站列表
        """
        illuminating_stations = []
        
        for j in range(self.constants.J):
            beam_idx = actions[j]
            if self._is_target_in_beam(j, beam_idx, target_pos):
                illuminating_stations.append(j)
        
        illumination_count = len(illuminating_stations)
        is_illuminated = illumination_count > 0
        
        return is_illuminated, illumination_count, illuminating_stations
    
    def _get_target_display_style(self, illumination_count: int) -> Tuple[str, str, int]:
        """根据照射情况获取目标显示样式
        
        返回:
            color: 颜色
            marker: 标记形状
            size: 大小
        """
        if illumination_count >= 2:
            # 干扰目标：被多个基站照射，红色大圆圈
            return 'red', 'o', 8
        elif illumination_count == 1:
            # 普通照射目标：被单个基站照射，黄色圆点
            return 'yellow', 'o', 6
        else:
            # 未照射目标：黑色小点
            return 'black', '.', 4
    
    def create_static_visualization(self, episode_data: List[Dict], strategy_name: str,
                                  save_path: str = None):
        """创建静态多子图可视化（突出显示干扰目标）"""
        timestamp = get_timestamp()
        if save_path is None:
            save_path = os.path.join(self.output_dir, f"{strategy_name.lower()}_beam_patterns_static_{timestamp}.png")
        
        print(f"生成{strategy_name}静态多子图可视化（突出干扰目标）...")
        
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 设置图形
        fig, axes = plt.subplots(2, 5, figsize=(25, 10))
        axes = axes.flatten()
        
        # 颜色设置
        base_colors = ['red', 'blue', 'green', 'orange']
        
        # 用于统计干扰目标数量
        total_interference_targets = 0
        
        for timestep in range(self.constants.W):
            ax = axes[timestep]
            step_data = episode_data[timestep]
            
            # 绘制基站
            for j in range(self.constants.J):
                bs_pos = self.constants.base_stations[j]
                ax.plot(bs_pos[0], bs_pos[1], 's', color=base_colors[j], 
                       markersize=12, label=f'基站{j+1}' if timestep == 0 else "")
                
                # ✅ 在基站旁边标注SINR值（处理None情况）
                sinr_value = step_data['sinr_values'][j]
                if sinr_value is None:
                    sinr_text = 'SINR: N/A'
                else:
                    sinr_text = f'SINR:{sinr_value:.2f}dB'
                
                ax.text(bs_pos[0] + 20, bs_pos[1] + 20, sinr_text, 
                       fontsize=9, color=base_colors[j], fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
                
                # 绘制波束扇形
                beam_idx = step_data['actions'][j]
                x_coords, y_coords = self._calculate_beam_sector(j, beam_idx)
                ax.fill(x_coords, y_coords, color=base_colors[j], alpha=0.3)
                ax.plot(x_coords, y_coords, color=base_colors[j], linewidth=2)
            
            # 绘制目标（按照新的分类）
            targets = step_data['targets']
            target_ids = step_data['I']
            
            # 统计本时间片的目标数量
            interference_count = 0
            normal_illuminated_count = 0
            unilluminated_count = 0
            
            for target_id in target_ids:
                target = targets[target_id]
                target_x = target['r'] * np.cos(target['theta'])
                target_y = target['r'] * np.sin(target['theta'])
                target_pos = (target_x, target_y)
                
                # 分析照射情况
                is_illuminated, illumination_count, illuminating_stations = \
                    self._analyze_target_illumination(target_pos, step_data['actions'])
                
                # 获取显示样式
                color, marker, size = self._get_target_display_style(illumination_count)
                
                # 绘制目标
                ax.plot(target_x, target_y, marker, color=color, markersize=size)
                
                # 统计数量
                if illumination_count >= 2:
                    interference_count += 1
                elif illumination_count == 1:
                    normal_illuminated_count += 1
                else:
                    unilluminated_count += 1
            
            total_interference_targets += interference_count
            
            # 设置图形属性
            ax.set_xlim(-400, 400)
            ax.set_ylim(-400, 400)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
            # 显示波束选择信息和目标统计
            # ✅ 处理None值
            beam_info = []
            for j in range(self.constants.J):
                sinr_val = step_data['sinr_values'][j]
                if sinr_val is None:
                    beam_info.append(f"基站{j+1}:波束{step_data['actions'][j]}(SINR:N/A)")
                else:
                    beam_info.append(f"基站{j+1}:波束{step_data['actions'][j]}(SINR:{sinr_val:.2f}dB)")
            beam_text = "\n".join(beam_info)
            
            target_stats = f"干扰目标:{interference_count} | 普通照射:{normal_illuminated_count} | 未照射:{unilluminated_count}"
            
            # ✅ 处理全局SINR的None值
            global_sinr_val = step_data["sinr"]
            if global_sinr_val is None:
                global_sinr_text = "SINR: N/A"
            else:
                global_sinr_text = f"SINR: {global_sinr_val:.2f}dB"
            
            ax.set_title(f'{strategy_name} - 时间片 {timestep}\n{beam_text}\n{global_sinr_text}\n{target_stats}', 
                        fontsize=10)
        
        # 在整个图的标题中显示总体统计和时间戳
        fig.suptitle(f'{strategy_name}策略波束选择可视化 ({timestamp})\n总干扰目标数: {total_interference_targets}', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"静态图已保存: {save_path}")
        print(f"总干扰目标数量: {total_interference_targets}")
        
        return save_path
    
    def create_animated_visualization(self, episode_data: List[Dict], strategy_name: str,
                                    save_path: str = None):
        """创建动态GIF可视化（突出显示干扰目标）"""
        timestamp = get_timestamp()
        if save_path is None:
            save_path = os.path.join(self.output_dir, f"{strategy_name.lower()}_beam_patterns_animation_{timestamp}.gif")
        
        print(f"生成{strategy_name}动态GIF可视化（突出干扰目标）...")
        
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(12, 12))
        
        # 颜色设置
        base_colors = ['red', 'blue', 'green', 'orange']
        
        def animate(frame):
            ax.clear()
            
            timestep = frame
            step_data = episode_data[timestep]
            
            # 绘制基站
            for j in range(self.constants.J):
                bs_pos = self.constants.base_stations[j]
                ax.plot(bs_pos[0], bs_pos[1], 's', color=base_colors[j], 
                       markersize=15, label=f'基站{j+1}')
                
                # ✅ 在基站旁边标注SINR值（处理None情况）
                sinr_value = step_data['sinr_values'][j]
                if sinr_value is None:
                    sinr_text = 'SINR: N/A'
                else:
                    sinr_text = f'SINR:{sinr_value:.2f}dB'
                
                ax.text(bs_pos[0] + 25, bs_pos[1] + 25, sinr_text, 
                       fontsize=11, color=base_colors[j], fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
                
                # 绘制波束扇形
                beam_idx = step_data['actions'][j]
                x_coords, y_coords = self._calculate_beam_sector(j, beam_idx)
                ax.fill(x_coords, y_coords, color=base_colors[j], alpha=0.4)
                ax.plot(x_coords, y_coords, color=base_colors[j], linewidth=3)
            
            # 绘制目标（按照新的分类）
            targets = step_data['targets']
            target_ids = step_data['I']
            
            # 统计本时间片的目标数量
            interference_count = 0
            normal_illuminated_count = 0
            unilluminated_count = 0
            interference_details = []
            
            for target_id in target_ids:
                target = targets[target_id]
                target_x = target['r'] * np.cos(target['theta'])
                target_y = target['r'] * np.sin(target['theta'])
                target_pos = (target_x, target_y)
                
                # 分析照射情况
                is_illuminated, illumination_count, illuminating_stations = \
                    self._analyze_target_illumination(target_pos, step_data['actions'])
                
                # 获取显示样式
                color, marker, size = self._get_target_display_style(illumination_count)
                
                # 绘制目标
                ax.plot(target_x, target_y, marker, color=color, markersize=size)
                
                # 统计数量和详细信息
                if illumination_count >= 2:
                    interference_count += 1
                    stations_str = ','.join([str(s+1) for s in illuminating_stations])
                    interference_details.append(f"目标{target_id}(基站:{stations_str})")
                elif illumination_count == 1:
                    normal_illuminated_count += 1
                else:
                    unilluminated_count += 1
            
            # 设置图形属性
            ax.set_xlim(-450, 450)
            ax.set_ylim(-450, 450)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
            # ✅ 显示详细的波束选择信息（处理None值）
            beam_info = []
            for j in range(self.constants.J):
                sinr_val = step_data['sinr_values'][j]
                if sinr_val is None:
                    beam_info.append(f"基站{j+1}: 波束{step_data['actions'][j]}(SINR:N/A)")
                else:
                    beam_info.append(f"基站{j+1}: 波束{step_data['actions'][j]}(SINR:{sinr_val:.2f}dB)")
            beam_text = " | ".join(beam_info)
            
            # 目标统计信息
            target_stats = f"干扰目标:{interference_count} | 普通照射:{normal_illuminated_count} | 未照射:{unilluminated_count}"
            
            # ✅ 处理全局SINR的None值
            global_sinr_val = step_data["sinr"]
            if global_sinr_val is None:
                global_sinr_text = "SINR: N/A"
            else:
                global_sinr_text = f"SINR: {global_sinr_val:.2f}dB"
            
            ax.set_title(f'{strategy_name}波束选择策略 ({timestamp})\n时间片: {timestep} | {beam_text}\n{global_sinr_text}\n{target_stats}', 
                        fontsize=14, fontweight='bold')
            
            # 基站图例
            ax.legend(loc='upper right')
        
        # 创建动画
        anim = animation.FuncAnimation(fig, animate, frames=self.constants.W, 
                                     interval=1000, repeat=True, blit=False)
        
        # 保存为GIF
        anim.save(save_path, writer='pillow', fps=1, dpi=150)
        plt.show()
        print(f"动态GIF已保存: {save_path}")
        
        return save_path

class ReportGenerator:
    """报告生成器（支持两种策略，带时间戳）"""
    
    def __init__(self, constants: PhysicalConstants, output_dir: str = None):
        self.constants = constants
        self.output_dir = output_dir or create_timestamped_dir()
    
    def generate_report(self, statistics: Dict, save_path: str = None):
        """生成SINR统计报告"""
        strategy_name = statistics['strategy_name']
        timestamp = statistics.get('analysis_timestamp', get_timestamp())
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, f"{strategy_name.lower()}_sinr_report_{timestamp}.txt")
        
        print(f"生成{strategy_name}SINR统计报告...")
        
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{strategy_name}策略SINR性能分析报告（dB值）\n")
            f.write("=" * 80 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"分析时间戳: {timestamp}\n")
            f.write(f"策略类型: {strategy_name}\n")

            if strategy_name == 'CTDE' and 'model_path' in statistics:
                f.write(f"\nCTDE模型信息:\n")
                f.write(f"  模型路径: {statistics['model_path']}\n")
                f.write(f"  模型版本: {statistics.get('model_version', 'Unknown')}\n")

            f.write(f"分析episode数: {statistics['num_episodes']}\n")
            f.write(f"基站数量: {self.constants.J}\n")
            f.write(f"波位数: {self.constants.W}\n")
            f.write("\n")
            
            # 全局统计
            f.write("=" * 50 + "\n")
            f.write(f"全局SINR统计 ({statistics['num_episodes']}个episode) [dB]\n")
            f.write("=" * 50 + "\n")
            f.write(f"平均SINR: {statistics['global_mean_sinr']:.6f} dB\n")
            f.write(f"标准差: {statistics['global_std_sinr']:.6f} dB\n")
            f.write("\n")
            
            # 各基站统计
            f.write("=" * 50 + "\n")
            f.write(f"各基站SINR统计 ({statistics['num_episodes']}个episode) [dB]\n")
            f.write("=" * 50 + "\n")
            for j in range(self.constants.J):
                agent_stats = statistics['agent_statistics'][j]
                f.write(f"基站 {j+1}:\n")
                f.write(f"  平均SINR: {agent_stats['mean_sinr']:.6f} dB\n")
                f.write(f"  标准差: {agent_stats['std_sinr']:.6f} dB\n")
                f.write("\n")
            
            # 最后一个episode详细数据
            f.write("=" * 50 + "\n")
            f.write("最后一个Episode详细SINR数据 [dB]\n")
            f.write("=" * 50 + "\n")
            
            last_episode = statistics['last_episode_detail']
            
            # 表头
            f.write(f"{'时间片':<8} {'基站1波束':<10} {'基站2波束':<10} {'基站3波束':<10} {'基站4波束':<10} {'全局SINR':<15}")
            for j in range(self.constants.J):
                f.write(f"基站{j+1}SINR{'':<8}")
            f.write("\n")
            f.write("-" * (65 + 15 * self.constants.J) + "\n")
            
            # ✅ 数据行（处理None值）
            for step_data in last_episode:
                t = step_data['timestep']
                global_sinr = step_data['sinr']
                
                f.write(f"{t:<8} ")
                for j in range(self.constants.J):
                    beam = step_data['actions'][j]
                    f.write(f"{beam:<10} ")
                
                # 处理全局SINR
                if global_sinr is None:
                    f.write(f"{'N/A':<15}")
                else:
                    f.write(f"{global_sinr:<15.6f}")
                
                # 处理各基站SINR
                for j in range(self.constants.J):
                    agent_sinr = step_data['sinr_values'][j]
                    if agent_sinr is None:
                        f.write(f"{'N/A':<15}")
                    else:
                        f.write(f"{agent_sinr:<15.6f}")
                f.write("\n")
            
            # ✅ 最后一个episode统计（排除None值）
            f.write("\n")
            f.write("最后一个episode统计 [dB]:\n")
            valid_global_sinr = [step['sinr'] for step in last_episode if step['sinr'] is not None]
            if valid_global_sinr:
                last_episode_global_avg = np.mean(valid_global_sinr)
                f.write(f"全局平均SINR: {last_episode_global_avg:.6f} dB\n")
            else:
                f.write(f"全局平均SINR: N/A (所有波束无目标)\n")
            
            for j in range(self.constants.J):
                valid_agent_sinr = [step['sinr_values'][j] for step in last_episode 
                                   if step['sinr_values'][j] is not None]
                if valid_agent_sinr:
                    agent_avg = np.mean(valid_agent_sinr)
                    f.write(f"基站{j+1}平均SINR: {agent_avg:.6f} dB\n")
                else:
                    f.write(f"基站{j+1}平均SINR: N/A (所有时间片无目标)\n")
            
            # 波束使用统计
            f.write("\n")
            f.write("=" * 50 + "\n")
            f.write("波束使用统计（最后一个episode）\n")
            f.write("=" * 50 + "\n")
            
            for j in range(self.constants.J):
                beam_usage = {}
                for step in last_episode:
                    beam = step['actions'][j]
                    beam_usage[beam] = beam_usage.get(beam, 0) + 1
                
                f.write(f"基站{j+1}波束使用情况:\n")
                for beam, count in sorted(beam_usage.items()):
                    f.write(f"  波束{beam}: {count}次\n")
                f.write("\n")
            
            f.write("=" * 80 + "\n")
            f.write("报告结束\n")
            f.write("=" * 80 + "\n")
        
        print(f"报告已保存: {save_path}")
        return save_path

class InterferenceComparator:
    """干扰对比可视化器"""
    
    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or create_timestamped_dir()
    
    def plot_interference_comparison(self, rr_statistics: Dict, ctde_statistics: Dict, 
                                    random_statistics: Dict = None,
                                    save_path: str = None):
        """
        绘制干扰目标和直射干扰对比图（支持三策略）
        
        Args:
            rr_statistics: Round-Robin统计结果
            ctde_statistics: CTDE统计结果
            random_statistics: Random-Beam统计结果（可选）
            save_path: 保存路径（可选）
        """
        timestamp = get_timestamp()
        if save_path is None:
            suffix = "three_way" if random_statistics else "two_way"
            save_path = os.path.join(self.output_dir, f"interference_comparison_{suffix}_{timestamp}.png")
        
        print(f"生成干扰对比图...")
        
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig1, ax1 = plt.subplots(1, 1, figsize=(10, 7))
        
        num_episodes = len(rr_statistics['interference_targets'])
        episodes = range(1, num_episodes + 1)
        
        # ========== 图1：干扰目标总数对比 ==========
        # CTDE
        ax1.plot(episodes, ctde_statistics['interference_targets'], 
                label='CTDE', color='blue', linestyle='-', linewidth=2.5)

        ax1.plot(episodes, rr_statistics['interference_targets'], 
                label='Round-Robin', color='red', linestyle='--', linewidth=2.0)

        if random_statistics:
            ax1.plot(episodes, random_statistics['interference_targets'], 
                    label='Random-Beam', color='green', linestyle='-.', linewidth=2.0)
        
        # 标注平均值
        ctde_mean = ctde_statistics['mean_interference_targets']
        rr_mean = rr_statistics['mean_interference_targets']
        
        ax1.axhline(y=ctde_mean, color='blue', linestyle=':', linewidth=2.5,
                label=f'CTDE Mean: {ctde_mean:.2f}dB')
        ax1.axhline(y=rr_mean, color='red', linestyle=':', linewidth=2.5,
                label=f'RR Mean: {rr_mean:.2f}dB')

        if random_statistics:
            random_mean = random_statistics['global_mean_sinr']
            ax1.axhline(y=random_mean, color='green', linestyle=':', linewidth=2.5,
                    label=f'Random Mean: {random_mean:.2f}dB')
        
        ax1.set_xlabel('Episode', fontsize=15, fontweight='bold')
        ax1.set_ylabel('Interference Target Count', fontsize=15, fontweight='bold')
        ax1.legend(loc='best', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        fig1.tight_layout()
        save_path1 = save_path.replace('.png', '_int_left.png')
        fig1.savefig(save_path1, dpi=300, bbox_inches='tight')
        plt.show()

        # ========== 图2：直射干扰事件总数对比 ==========
        fig2, ax2 = plt.subplots(1, 1, figsize=(10, 7))
        # CTDE
        ax2.plot(episodes, ctde_statistics['direct_interferences'], 
                label='CTDE', color='blue', linestyle='-', linewidth=2.5)

        ax2.plot(episodes, rr_statistics['direct_interferences'], 
                label='Round-Robin', color='red', linestyle='--', linewidth=2.0)

        if random_statistics:
            ax2.plot(episodes, random_statistics['direct_interferences'], 
                    label='Random-Beam', color='green', linestyle='-.', linewidth=2.0)
        
        # 标注平均值
        ctde_mean_dir = ctde_statistics['mean_direct_interferences']
        rr_mean_dir = rr_statistics['mean_direct_interferences']
        
        ax2.axhline(y=ctde_mean_dir, color='blue', linestyle=':', linewidth=2.5,
                    label=f'CTDE Mean: {ctde_mean_dir:.2f}')
        ax2.axhline(y=rr_mean_dir, color='red', linestyle=':', linewidth=2.5,
                    label=f'RR Mean: {rr_mean_dir:.2f}')

        if random_statistics:
            random_mean_dir = random_statistics['mean_direct_interferences']
            ax2.axhline(y=random_mean_dir, color='green', linestyle=':', linewidth=2.5,
                        label=f'Random Mean: {random_mean_dir:.2f}')
        
        ax2.set_xlabel('Episode', fontsize=15, fontweight='bold')
        ax2.set_ylabel('Direct Interference Event Count', fontsize=15, fontweight='bold')
        ax2.legend(loc='best', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        fig2.tight_layout()
        save_path2 = save_path.replace('.png', '_int_right.png')
        fig2.savefig(save_path2, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"干扰对比图已保存: {save_path1}, {save_path2}")
        
    # 打印详细统计（支持三策略）
        print(f"\n{'='*60}")
        print("干扰统计详细对比")
        print(f"{'='*60}")
        print(f"\n1. 干扰目标统计:")
        print(f"   CTDE: {ctde_mean:.2f} ± {ctde_statistics['std_interference_targets']:.2f}")
        print(f"   Round-Robin: {rr_mean:.2f} ± {rr_statistics['std_interference_targets']:.2f}")
        if random_statistics:
            print(f"   Random-Beam: {random_mean:.2f} ± {random_statistics['std_interference_targets']:.2f}")
        
        # ✅ 改为显示CTDE的改进（重新计算，确保变量存在）
        if rr_mean > 0:
            improvement_targets_vs_rr_print = ((rr_mean - ctde_mean) / rr_mean) * 100
            print(f"   CTDE相较RR改进: {improvement_targets_vs_rr_print:+.2f}%")
        if random_statistics and random_mean > 0:
            improvement_targets_vs_random_print = ((random_mean - ctde_mean) / random_mean) * 100
            print(f"   CTDE相较Random改进: {improvement_targets_vs_random_print:+.2f}%")
        
        print(f"\n2. 直射干扰事件统计:")
        print(f"   CTDE: {ctde_mean_dir:.2f} ± {ctde_statistics['std_direct_interferences']:.2f}")
        print(f"   Round-Robin: {rr_mean_dir:.2f} ± {rr_statistics['std_direct_interferences']:.2f}")
        if random_statistics:
            print(f"   Random-Beam: {random_mean_dir:.2f} ± {random_statistics['std_direct_interferences']:.2f}")
        
        # ✅ 改为显示CTDE的改进（重新计算，确保变量存在）
        if rr_mean_dir > 0:
            improvement_direct_vs_rr_print = ((rr_mean_dir - ctde_mean_dir) / rr_mean_dir) * 100
            print(f"   CTDE相较RR改进: {improvement_direct_vs_rr_print:+.2f}%")
        if random_statistics and random_mean_dir > 0:
            improvement_direct_vs_random_print = ((random_mean_dir - ctde_mean_dir) / random_mean_dir) * 100
            print(f"   CTDE相较Random改进: {improvement_direct_vs_random_print:+.2f}%")
        print(f"{'='*60}\n")
        
        return save_path

class SINRComparator:
    """SINR性能对比可视化器"""
    
    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or create_timestamped_dir()
    
    def plot_sinr_comparison(self, rr_statistics: Dict, ctde_statistics: Dict, 
                            random_statistics: Dict = None,
                            save_path: str = None):
        """
        绘制SINR性能对比图（支持三策略）
        
        Args:
            rr_statistics: Round-Robin统计结果
            ctde_statistics: CTDE统计结果
            random_statistics: Random-Beam统计结果（可选）
            save_path: 保存路径（可选）
        """
        timestamp = get_timestamp()
        if save_path is None:
            suffix = "three_way" if random_statistics else "two_way"
            save_path = os.path.join(self.output_dir, f"sinr_comparison_{suffix}_{timestamp}.png")
        
        print(f"生成SINR性能对比图...")
        
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 创建图形
        fig1, ax1 = plt.subplots(1, 1, figsize=(10, 7))
        
        num_episodes = len(rr_statistics['interference_targets'])
        episodes = range(1, num_episodes + 1)
        
        # ========== 图1：各episode的平均SINR对比 ==========
        # 提取每个episode的平均SINR
        ctde_episode_sinr = []
        rr_episode_sinr = []
        random_episode_sinr = []
        
        # CTDE的episode SINR
        for j in range(4):  # 假设有4个基站
            agent_sinr = ctde_statistics['agent_statistics'][j]['episode_sinr_list']
            if not ctde_episode_sinr:
                ctde_episode_sinr = [s if s is not None else 0 for s in agent_sinr]
            else:
                for i, s in enumerate(agent_sinr):
                    if s is not None:
                        ctde_episode_sinr[i] += s
        ctde_episode_sinr = [s / 4 for s in ctde_episode_sinr]
        
        # Round-Robin的episode SINR
        for j in range(4):
            agent_sinr = rr_statistics['agent_statistics'][j]['episode_sinr_list']
            if not rr_episode_sinr:
                rr_episode_sinr = [s if s is not None else 0 for s in agent_sinr]
            else:
                for i, s in enumerate(agent_sinr):
                    if s is not None:
                        rr_episode_sinr[i] += s
        rr_episode_sinr = [s / 4 for s in rr_episode_sinr]
        
        # Random-Beam的episode SINR
        if random_statistics:
            for j in range(4):
                agent_sinr = random_statistics['agent_statistics'][j]['episode_sinr_list']
                if not random_episode_sinr:
                    random_episode_sinr = [s if s is not None else 0 for s in agent_sinr]
                else:
                    for i, s in enumerate(agent_sinr):
                        if s is not None:
                            random_episode_sinr[i] += s
            random_episode_sinr = [s / 4 for s in random_episode_sinr]
        
        ax1.plot(episodes, ctde_episode_sinr, label='CTDE', color='blue', linestyle='-', linewidth=2.5)
        ax1.plot(episodes, rr_episode_sinr, label='Round-Robin', color='red', linestyle='--', linewidth=2.0)
        if random_statistics:
            ax1.plot(episodes, random_episode_sinr, label='Random-Beam', color='green', linestyle='-.', linewidth=2.0)
        
        # 标注平均值
        ctde_mean = ctde_statistics['global_mean_sinr']
        rr_mean = rr_statistics['global_mean_sinr']
        
        ax1.axhline(y=ctde_mean, color='blue', linestyle=':', linewidth=2.5,
                    label=f'CTDE Mean: {ctde_mean:.2f}')
        ax1.axhline(y=rr_mean, color='red', linestyle=':', linewidth=2.5,
                    label=f'RR Mean: {rr_mean:.2f}')

        if random_statistics:
            random_mean = random_statistics['mean_interference_targets']
            ax1.axhline(y=random_mean, color='green', linestyle=':', linewidth=2.5,
                        label=f'Random Mean: {random_mean:.2f}')
        
        ax1.set_xlabel('Episode', fontsize=15, fontweight='bold')
        ax1.set_ylabel('Average SINR (dB)', fontsize=15, fontweight='bold')
        ax1.legend(loc='best', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        fig1.tight_layout()
        save_path1 = save_path.replace('.png', '_sinr_left.png')
        fig1.savefig(save_path1, dpi=300, bbox_inches='tight')
        plt.show()

        # ========== 图2：平均SINR柱状图对比 ==========
        fig2, ax2 = plt.subplots(1, 1, figsize=(8, 7))
        strategies = ['CTDE', 'Round-Robin']
        means = [ctde_mean, rr_mean]
        stds = [ctde_statistics['global_std_sinr'], rr_statistics['global_std_sinr']]
        colors = ['blue', 'red']
        hatches = ['///', '\\\\\\']

        if random_statistics:
            strategies.append('Random-Beam')
            means.append(random_mean)
            stds.append(random_statistics['global_std_sinr'])
            colors.append('green')
            hatches.append('xxx')

        x_pos = np.arange(len(strategies))
        bars = ax2.bar(x_pos, means, yerr=stds, color=colors, alpha=0.7,
                    capsize=10, width=0.6, edgecolor='black', linewidth=2)

        # 为每个柱子添加填充图案
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
        
        # 在柱子上标注数值
        for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.2,
                    f'{mean:.2f}dB',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
            ax2.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'±{std:.2f}',
                    ha='center', va='center', fontsize=9, color='white', fontweight='bold')
        
        ax2.set_xlabel('Strategy', fontsize=15, fontweight='bold')
        ax2.set_ylabel('Average SINR (dB)', fontsize=15, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(strategies, fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加水平参考线（最优值）
        best_mean = max(means)
        ax2.axhline(y=best_mean, color='gold', linestyle=':', linewidth=2.5, 
                label=f'Best: {best_mean:.2f}dB')
        ax2.legend(loc='upper right', fontsize=14)
        
        fig2.tight_layout()
        save_path2 = save_path.replace('.png', '_sinr_right.png')
        fig2.savefig(save_path2, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"SINR对比图已保存: {save_path1}, {save_path2}")
        
        # 打印详细统计
        print(f"\n{'='*60}")
        print("SINR性能详细对比")
        print(f"{'='*60}")
        print(f"\n策略性能排名（从高到低）:")
        
        # 创建排名列表
        ranking = []
        ranking.append(('CTDE', ctde_mean, ctde_statistics['global_std_sinr']))
        ranking.append(('Round-Robin', rr_mean, rr_statistics['global_std_sinr']))
        if random_statistics:
            ranking.append(('Random-Beam', random_mean, random_statistics['global_std_sinr']))
        
        ranking.sort(key=lambda x: x[1], reverse=True)
        
        for i, (name, mean, std) in enumerate(ranking, 1):
            print(f"{i}. {name}: {mean:.4f} ± {std:.4f} dB")
        
        print(f"\nCTDE性能提升:")
        if rr_mean != 0:
            improvement_vs_rr = ((ctde_mean - rr_mean) / abs(rr_mean)) * 100
            print(f"  相较Round-Robin: {improvement_vs_rr:+.2f}%")
        if random_statistics and random_mean != 0:
            improvement_vs_random = ((ctde_mean - random_mean) / abs(random_mean)) * 100
            print(f"  相较Random-Beam: {improvement_vs_random:+.2f}%")
        
        print(f"{'='*60}\n")
        
        return save_path

def run_complete_analysis(model_path: str = None, num_episodes: int = 100):
    """运行完整的多策略分析（带时间戳版本）"""
    print("完整策略分析（带时间戳版本，dB值版本）")
    print("=" * 60)
    
    # 创建带时间戳的输出目录
    output_dir = create_timestamped_dir()
    timestamp = get_timestamp()
    
    print(f"输出目录: {output_dir}")
    print(f"时间戳: {timestamp}")
    
    # 初始化
    constants = PhysicalConstants()
    visualizer = BeamVisualizator(constants, output_dir)
    reporter = ReportGenerator(constants, output_dir)
    comparator = InterferenceComparator(output_dir)
    
    # 存储生成的文件路径
    generated_files = {
        'round_robin': {},
        'random_beam': {},  # ✅ 新增
        'ctde': {},
        'output_dir': output_dir,
        'timestamp': timestamp
    }
    
    # 1. Round-Robin分析
    print("\n" + "=" * 40)
    print("步骤1: Round-Robin策略分析")
    print("=" * 40)
    
    rr_analyzer = DetailedRoundRobinAnalyzer(constants, seed=42)
    rr_statistics = rr_analyzer.run_analysis(num_episodes=num_episodes)
    
    print("\n生成Round-Robin可视化...")
    rr_episode_data = rr_statistics['last_episode_detail']
    rr_static_path = visualizer.create_static_visualization(rr_episode_data, "Round-Robin")
    rr_animated_path = visualizer.create_animated_visualization(rr_episode_data, "Round-Robin")
    
    print("\n生成Round-Robin报告...")
    rr_report_path = reporter.generate_report(rr_statistics)
    
    generated_files['round_robin'] = {
        'static_image': rr_static_path,
        'animated_gif': rr_animated_path,
        'report': rr_report_path
    }
    
    # ✅ 2. 随机波束分析
    print("\n" + "=" * 40)
    print("步骤2: 随机波束策略分析")
    print("=" * 40)

    random_analyzer = DetailedRandomBeamAnalyzer(constants, seed=42)
    random_statistics = random_analyzer.run_analysis(num_episodes=num_episodes)

    print("\n生成随机波束可视化...")
    random_episode_data = random_statistics['last_episode_detail']
    random_static_path = visualizer.create_static_visualization(random_episode_data, "Random-Beam")
    random_animated_path = visualizer.create_animated_visualization(random_episode_data, "Random-Beam")

    print("\n生成随机波束报告...")
    random_report_path = reporter.generate_report(random_statistics)

    generated_files['random_beam'] = {
        'static_image': random_static_path,
        'animated_gif': random_animated_path,
        'report': random_report_path
    }
    
    # 3. CTDE分析（如果提供了模型路径）
    if model_path:
        print("\n" + "=" * 40)
        print("步骤3: CTDE策略分析")
        print("=" * 40)
        
        try:
            ctde_analyzer = DetailedCTDEAnalyzer(constants, seed=42)
            ctde_analyzer.load_model(model_path)
            ctde_statistics = ctde_analyzer.run_analysis(num_episodes=num_episodes)
            
            print("\n生成CTDE可视化...")
            ctde_episode_data = ctde_statistics['last_episode_detail']
            ctde_static_path = visualizer.create_static_visualization(ctde_episode_data, "CTDE")
            ctde_animated_path = visualizer.create_animated_visualization(ctde_episode_data, "CTDE")
            
            print("\n生成CTDE报告...")
            ctde_report_path = reporter.generate_report(ctde_statistics)
            
            generated_files['ctde'] = {
                'static_image': ctde_static_path,
                'animated_gif': ctde_animated_path,
                'report': ctde_report_path
            }
            
            # 生成干扰对比图（三策略）
            print("\n" + "=" * 40)
            print("步骤4: 生成干扰对比图（三策略）")  # ✅ 改为步骤4
            print("=" * 40)
            interference_comparison_path = comparator.plot_interference_comparison(
                rr_statistics, ctde_statistics, random_statistics  # ✅ 传入random_statistics
            )
            generated_files['interference_comparison'] = interference_comparison_path

            # 生成SINR性能对比图（三策略）
            print("\n" + "=" * 40)
            print("步骤5: 生成SINR性能对比图（三策略）")
            print("=" * 40)
            sinr_comparator = SINRComparator(output_dir)
            sinr_comparison_path = sinr_comparator.plot_sinr_comparison(
                rr_statistics, ctde_statistics, random_statistics
            )
            generated_files['sinr_comparison'] = sinr_comparison_path
            
            # 三策略性能对比
            print("\n" + "=" * 40)
            print("性能对比摘要（三种策略）")
            print("=" * 40)
            print(f"CTDE平均SINR: {ctde_statistics['global_mean_sinr']:.6f} dB")  # ✅ CTDE放最前
            print(f"Round-Robin平均SINR: {rr_statistics['global_mean_sinr']:.6f} dB")
            print(f"Random Beam平均SINR: {random_statistics['global_mean_sinr']:.6f} dB")
            
            # ✅ 计算CTDE相对于其他策略的改进
            ctde_base = ctde_statistics['global_mean_sinr']
            rr_base = rr_statistics['global_mean_sinr']
            random_base = random_statistics['global_mean_sinr']
            
            # CTDE相对于RR的改进
            ctde_vs_rr = ((ctde_base - rr_base) / abs(rr_base)) * 100 if rr_base != 0 else 0
            # CTDE相对于Random的改进
            ctde_vs_random = ((ctde_base - random_base) / abs(random_base)) * 100 if random_base != 0 else 0
            
            print(f"\nCTDE性能提升:")  # ✅ 改为"CTDE性能提升"
            print(f"相较Round-Robin: {ctde_vs_rr:+.2f}%")
            print(f"相较Random Beam: {ctde_vs_random:+.2f}%")
            
            # 生成对比摘要文件
            comparison_path = os.path.join(output_dir, f"three_way_comparison_{timestamp}.txt")
            with open(comparison_path, 'w', encoding='utf-8') as f:
                f.write("三策略性能对比摘要（dB值）\n")
                f.write("=" * 50 + "\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"时间戳: {timestamp}\n")
                f.write(f"分析episode数: {num_episodes}\n")
                # ✅ 添加CTDE模型信息
                f.write(f"\nCTDE模型信息:\n")
                f.write(f"  模型路径: {ctde_statistics.get('model_path', 'Unknown')}\n")
                f.write(f"  模型版本: {ctde_statistics.get('model_version', 'Unknown')}\n")
                f.write("\n")
                
                f.write("=" * 50 + "\n")
                f.write("SINR性能对比\n")
                f.write("=" * 50 + "\n")
                # ✅ 调整表格显示，CTDE放第一行，添加"CTDE改进"列
                f.write(f"{'策略':<15} {'平均SINR (dB)':<20} {'标准差 (dB)':<15} {'CTDE改进':<15}\n")
                f.write("-" * 65 + "\n")
                f.write(f"{'CTDE':<15} {ctde_statistics['global_mean_sinr']:<20.6f} {ctde_statistics['global_std_sinr']:<15.6f} {'baseline':<15}\n")
                f.write(f"{'Round-Robin':<15} {rr_statistics['global_mean_sinr']:<20.6f} {rr_statistics['global_std_sinr']:<15.6f} {ctde_vs_rr:+.2f}%\n")
                f.write(f"{'Random-Beam':<15} {random_statistics['global_mean_sinr']:<20.6f} {random_statistics['global_std_sinr']:<15.6f} {ctde_vs_random:+.2f}%\n")
                
                f.write("=" * 50 + "\n")
                f.write("各基站SINR对比\n")
                f.write("=" * 50 + "\n")
                for j in range(constants.J):
                    f.write(f"\n基站{j+1}:\n")
                    f.write(f"  CTDE: {ctde_statistics['agent_statistics'][j]['mean_sinr']:.6f} dB\n")  # ✅ CTDE放最前
                    f.write(f"  Round-Robin: {rr_statistics['agent_statistics'][j]['mean_sinr']:.6f} dB\n")
                    f.write(f"  Random-Beam: {random_statistics['agent_statistics'][j]['mean_sinr']:.6f} dB\n")
                
                f.write("=" * 50 + "\n")
                f.write("干扰统计对比\n")
                f.write("=" * 50 + "\n")
                f.write(f"CTDE平均干扰目标数: {ctde_statistics['mean_interference_targets']:.2f}\n")  # ✅ CTDE放最前
                f.write(f"Round-Robin平均干扰目标数: {rr_statistics['mean_interference_targets']:.2f}\n")
                f.write(f"Random-Beam平均干扰目标数: {random_statistics['mean_interference_targets']:.2f}\n")

                # ✅ 改为显示CTDE的改进
                if rr_statistics['mean_interference_targets'] > 0:
                    target_reduction_vs_rr = ((rr_statistics['mean_interference_targets'] - 
                                              ctde_statistics['mean_interference_targets']) / 
                                              rr_statistics['mean_interference_targets']) * 100
                    f.write(f"CTDE相较RR减少干扰目标: {target_reduction_vs_rr:.2f}%\n")
                
                if random_statistics['mean_interference_targets'] > 0:
                    target_reduction_vs_random = ((random_statistics['mean_interference_targets'] - 
                                                  ctde_statistics['mean_interference_targets']) / 
                                                  random_statistics['mean_interference_targets']) * 100
                    f.write(f"CTDE相较Random减少干扰目标: {target_reduction_vs_random:.2f}%\n")

                f.write("\n")
                f.write(f"CTDE平均直射干扰事件数: {ctde_statistics['mean_direct_interferences']:.2f}\n")  # ✅ CTDE放最前
                f.write(f"Round-Robin平均直射干扰事件数: {rr_statistics['mean_direct_interferences']:.2f}\n")
                f.write(f"Random-Beam平均直射干扰事件数: {random_statistics['mean_direct_interferences']:.2f}\n")

                # ✅ 改为显示CTDE的改进
                if rr_statistics['mean_direct_interferences'] > 0:
                    direct_reduction_vs_rr = ((rr_statistics['mean_direct_interferences'] - 
                                              ctde_statistics['mean_direct_interferences']) / 
                                              rr_statistics['mean_direct_interferences']) * 100
                    f.write(f"CTDE相较RR减少直射干扰: {direct_reduction_vs_rr:.2f}%\n")
                
                if random_statistics['mean_direct_interferences'] > 0:
                    direct_reduction_vs_random = ((random_statistics['mean_direct_interferences'] - 
                                                  ctde_statistics['mean_direct_interferences']) / 
                                                  random_statistics['mean_direct_interferences']) * 100
                    f.write(f"CTDE相较Random减少直射干扰: {direct_reduction_vs_random:.2f}%\n")
            
            generated_files['three_way_comparison'] = comparison_path
            
        except Exception as e:
            print(f"CTDE分析失败: {e}")
            print("仅完成Round-Robin和Random Beam分析")
    
    # 生成文件清单
    manifest_path = os.path.join(output_dir, f"file_manifest_{timestamp}.txt")
    with open(manifest_path, 'w', encoding='utf-8') as f:
        f.write("生成文件清单（dB值版本）\n")
        f.write("=" * 40 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"时间戳: {timestamp}\n")
        f.write(f"输出目录: {output_dir}\n")
        f.write("\n")
        
        f.write("Round-Robin策略文件:\n")
        f.write(f"- 静态图: {os.path.basename(generated_files['round_robin']['static_image'])}\n")
        f.write(f"- 动态图: {os.path.basename(generated_files['round_robin']['animated_gif'])}\n")
        f.write(f"- 报告: {os.path.basename(generated_files['round_robin']['report'])}\n")
        
        # 添加Random-Beam文件信息
        f.write("\nRandom-Beam策略文件:\n")
        f.write(f"- 静态图: {os.path.basename(generated_files['random_beam']['static_image'])}\n")
        f.write(f"- 动态图: {os.path.basename(generated_files['random_beam']['animated_gif'])}\n")
        f.write(f"- 报告: {os.path.basename(generated_files['random_beam']['report'])}\n")
        
        if 'ctde' in generated_files and generated_files['ctde']:
            f.write("\nCTDE策略文件:\n")
            f.write(f"- 静态图: {os.path.basename(generated_files['ctde']['static_image'])}\n")
            f.write(f"- 动态图: {os.path.basename(generated_files['ctde']['animated_gif'])}\n")
            f.write(f"- 报告: {os.path.basename(generated_files['ctde']['report'])}\n")
            
            if 'three_way_comparison' in generated_files:
                f.write(f"\n三策略对比报告: {os.path.basename(generated_files['three_way_comparison'])}\n")

            if 'interference_comparison' in generated_files:
                f.write(f"干扰对比图: {os.path.basename(generated_files['interference_comparison'])}\n")

            if 'sinr_comparison' in generated_files:
                f.write(f"SINR性能对比图: {os.path.basename(generated_files['sinr_comparison'])}\n")
    
    print("\n" + "=" * 60)
    print("分析完成！")
    print(f"所有文件已保存到: {output_dir}")
    print(f"时间戳: {timestamp}")
    print(f"文件清单: {manifest_path}")
    print("=" * 60)
    
    return generated_files

def main():
    """主函数"""
    # 配置参数
    MODEL_PATH = os.path.join("saved_models", "ctde_model_20251108_204112")  # 设置为你的CTDE模型路径
    # MODEL_PATH = False  # 设置为你的CTDE模型路径
    NUM_EPISODES = 100
    
    print(f"分析参数:")
    print(f"- 模型路径: {MODEL_PATH}")
    print(f"- Episode数量: {NUM_EPISODES}")
    print(f"- 时间戳格式: {get_timestamp()}")
    print(f"- 所有SINR值以dB为单位显示")
    
    print(f"- 评估策略: Round-Robin, Random-Beam, CTDE")  # ✅ 更新

    if MODEL_PATH and os.path.exists(MODEL_PATH):
        print(f"将分析Round-Robin、Random-Beam和CTDE三种策略")  # ✅ 更新
    else:
        print(f"仅分析Round-Robin和Random-Beam两种策略(未提供有效的CTDE模型路径)")  # ✅ 更新
        if MODEL_PATH:
            print(f"模型路径不存在: {MODEL_PATH}")
    
    generated_files = run_complete_analysis(model_path=MODEL_PATH, num_episodes=NUM_EPISODES)
    
    print("\n" + "=" * 50)
    print("文件生成摘要:")
    print(f"输出目录: {generated_files['output_dir']}")
    print(f"时间戳: {generated_files['timestamp']}")
    print("=" * 50)

if __name__ == "__main__":
    main()
