# 20 MHz 多基站探测仿真参考包

## 1. 推荐环境

- MATLAB R2023b 或更高版本
- 建议内存不低于 16 GB
- 主程序使用 MATLAB 基础矩阵运算、绘图和表格接口，不依赖额外工程文件

## 2. 目录说明

### `run`

- `Main_20260727_SINR_IOT_range_only.m`
  - 本包主入口。
  - 保留距离维匹配以及方位角、俯仰角二维收发波束增益。
  - 关闭相对多普勒差带来的慢时间抑制。
- `Main_20260725_SINR_IOT_wiener_noise.m`
  - 20 MHz、保留距离和多普勒两维匹配的对照程序。
- `beam_codebook_filtered.mat`
  - 512 个 DFT 波束筛选后保留的 149 个波束及其方向图数据。
- `single_element_gain.mat`
  - 单阵元方位角/俯仰角方向图。

### `codebook_generation`

- `savebeam.m`
  - 从原始 Excel 数据生成 `single_element_gain.mat`。
- `save_all_beam_gain.m`
  - 生成全部 512 个 DFT 波束方向图和 `beam_codebook_512.mat`。
- `save_sele_beam_gain.m`
  - 根据扇区显著峰准则筛选波束，生成 `beam_codebook_filtered.mat`。
- `单天线方向图原始数据.xlsx`
  - 单阵元方向图原始数据。
- `single_element_gain.mat`
  - 已生成的单阵元方向图，可直接从第二步开始。

当前 SINR 主程序在运行时由保留索引重新构造理想 DFT 权重。阵元误差和通道误差在主程序中按每个基站、每个天线独立生成，不使用旧版预先加入随机幅相误差的码本。

### `results`

- `range_only_20MHz`
  - 本次距离维消融实验的完整 50 次蒙特卡洛结果。
- `with_doppler_20MHz_reference`
  - 相同带宽、保留多普勒维处理的对照结果。

每个结果目录包含：

- 场景图、SINR5 和 IoT95 动态曲线及均值柱状图，格式为 PNG 和可编辑 FIG。
- `mc_metrics.csv`：每个组合、每次蒙特卡洛的指标。
- `mc_average_summary.csv`：50 次蒙特卡洛均值、标准差和范围。
- `mc_best_worst_summary.csv`：最好和最坏时隙排列。
- `mc_slot_orders.mat`：所有基站的时隙顺序。
- `mc_aggregate_metrics.mat`：汇总指标矩阵。
- `mc_fixed_scene.mat`：固定目标、速度、基站和配置。
- `comparison_vs_with_doppler_20MHz.csv`：仅在距离维结果目录中，给出两种处理方式的逐组合差值。

## 3. 运行方法

在 MATLAB 中将当前文件夹切换到本包的 `run` 目录，然后运行：

```matlab
Main_20260727_SINR_IOT_range_only
```

运行含多普勒维的对照版本：

```matlab
Main_20260725_SINR_IOT_wiener_noise
```

默认执行全部 149 个时隙、50 次蒙特卡洛和以下 9 个组合：

```matlab
N_BS_set = [1 7 19];
Ntarget_set = [183 548 1095];
```

## 4. 主要参数

| 参数 | 默认值 |
|---|---:|
| 载频 | 26 GHz |
| 带宽 | 20 MHz |
| 脉冲宽度 | 2 us |
| PRI | 625 us |
| 相参脉冲数 | 32 |
| 目标 RCS | 0.01 m^2 |
| 发射功率链增益 | 40 dB |
| 阵元幅度/相位误差 1 sigma | 2 dB / 20 deg |
| 通道幅度/相位误差 1 sigma | 3 dB / 30 deg |
| 发射端维纳相噪增量方差 | 1e-4 rad^2/sample |
| 接收端维纳相噪增量方差 | 1e-6 rad^2/sample |
| 接收噪声密度 | -105 dBm/MHz |
| 目标撒点半径 | 2400 m |
| 禁区半径 | 300 m |

## 5. 距离维消融的含义

距离维版本用于定量观察多普勒维提供的干扰抑制能力：

- 保留 LFM 快时间距离匹配。
- 保留方位角和俯仰角上的发射、接收绝对波束增益。
- 不再使用相对多普勒偏移对应的 Dirichlet 抑制。
- 维纳相噪泄漏仅按照距离偏移取零多普勒行。
- 为了控制变量，仍保留 `M_pulse=32` 以及原来的慢时间噪声归一化。

因此，该版本是处理维度消融实验，不等同于完全取消慢时间处理的实际接收机。若彻底取消 32 脉冲的慢时间处理增益，热噪声还应增加：

```text
10*log10(32) = 15.05 dB
```

## 6. 本次主要结果

取消多普勒抑制后，IoT95 相比含多普勒版本提高约 12.6 至 20.7 dB。

| 基站数 | 目标数 | SINR5 / dB | IoT95 / dB |
|---:|---:|---:|---:|
| 1 | 183 | 11.95 | -4.52 |
| 1 | 548 | 8.58 | 12.35 |
| 1 | 1095 | 3.21 | 15.46 |
| 7 | 183 | 16.23 | 12.17 |
| 7 | 548 | 13.62 | 14.61 |
| 7 | 1095 | 12.33 | 17.45 |
| 19 | 183 | 19.00 | 12.94 |
| 19 | 548 | 16.17 | 15.41 |
| 19 | 1095 | 13.67 | 18.36 |

除最稀疏的 1 基站、183 目标组合外，其余组合均表现为干扰功率高于热噪声功率。目标数量增加时，IoT95 严格上升，SINR5 明显下降。

## 7. 可选环境变量

程序支持通过环境变量覆盖常用参数，例如：

```text
CODEX_B_HZ
CODEX_N_MC
CODEX_N_BS_SET
CODEX_NTAR_SET
CODEX_MAX_SLOT_TO_RUN
CODEX_M_PULSE
CODEX_NOISE_PSD_DBM_PER_MHZ
CODEX_WIENER_TX_VARIANCE
CODEX_WIENER_RX_VARIANCE
CODEX_FIG_OUTPUT_DIR
```

不设置环境变量时使用主程序中的默认值。
