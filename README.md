# Multi-Agent Reinforcement Learning for Cooperative ISAC Scanning

本项目研究多基站毫米波 ISAC（Integrated Sensing and Communication，通感一体化）协同扫描，包含 COMA 与 MAPPO 两类多智能体强化学习实现。

## 主要场景

- 四基站 COMA 基线与增强观测版本。
- 19 站蜂窝拓扑：中心站、第一圈 6 站、第二圈 12 站。
- 每个基站负责自身当前扇区内的目标，目标绑定唯一服务基站。
- 16H x 8V 二维 DFT 波束码本，共 128 个候选波束。
- 支持 light / medium / heavy 三种目标负载。
- 统计最小 SINR、平均 SINR、5% 分位 SINR、目标发现率与 IoT。

## 算法

- **COMA**：集中式 Q Critic、分散式 Actor、反事实优势函数。
- **MAPPO**：共享分散式 Actor、集中式 Value Critic、GAE 与 PPO clipped objective。

## 目录

```text
src/rl/
  COMA_97dim_local_observation_baseline.py
  COMA_157dim_enhanced_observation_clean.py
  FourBS_COMA_clean_rewrite.py
  ISAC19_mmWave_COMA_cooperative_scanning.py
  ISAC19_mmWave_MAPPO_cooperative_scanning.py
docs/
  Python与MAPPO代码学习手册.docx
scripts/
  build_mappo_python_tutorial.py
  mappo_tutorial_expansions.py
requirements.txt
```

训练输出、模型权重、本地 Python 依赖和临时文件不会提交到仓库。

## 安装依赖

建议使用 Python 3.10 或 3.11，并在独立虚拟环境中安装依赖：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 运行 19 站 MAPPO

从项目根目录运行：

```powershell
python .\src\rl\ISAC19_mmWave_MAPPO_cooperative_scanning.py
```

## 运行 19 站 COMA

```powershell
python .\src\rl\ISAC19_mmWave_COMA_cooperative_scanning.py
```

## 说明

- MAPPO 环境复用 19 站 COMA 文件中的环境、状态编码器和 Round-Robin 基线。
- 评估时 MAPPO 与 Round-Robin 使用相同随机种子，保证面对相同目标场景。
- 正式长时间训练前，建议先用 light 负载和少量 episode 做冒烟测试。
