# 项目当前状态

**更新日期**：2026-07-30

**当前分支**：`codex/blind-search-spec`

**当前目标**：在保留有位置先验版本的前提下，设计并实现独立的 19 站无先验持续扫描 MAPPO 环境。

## 1. 当前代码基线

当前 Python 核心代码仍然实现旧的“有位置先验”场景：

- `src/rl/ISAC19_mmWave_COMA_cooperative_scanning.py`
- `src/rl/ISAC19_mmWave_MAPPO_cooperative_scanning.py`
- `src/rl/ISAC19_mmWave_MAPPO_element_pattern.py`
- `src/rl/ISAC19_mmWave_MAPPO_ideal_array.py`

该版本的主要特征是：

- 19 个基站；
- 400 MHz 带宽；
- \(16H\times8V\) 阵列；
- 128 个扫描动作；
- 每个 episode 16 个时隙；
- 每个 episode 重新生成静止目标；
- Actor 观测包含服务目标真实距离、方位角和俯仰角；
- 动作掩码根据未发现目标真实位置计算 Top-K 波束；
- 使用固定 \(-30\) dB SINR 发现门限；
- 目标在生成时固定绑定服务基站。

因此，该代码应命名为“有位置先验基线”或“理想先验上界”，不能再作为无先验盲搜索主模型。

## 2. 已保存的Git基线

有位置先验版本及相关实验工具已保存为：

- 分支：`codex/blind-search-spec`
- 基线提交：`af3d85c chore: snapshot prior-informed ISAC experiments`
- 计划标签：`prior-informed-mappo-v1`

该提交通过：

- 12 项 `unittest` 测试；
- 核心训练、评估、分析和报告脚本语法检查。

测试入口：

```powershell
& 'C:\Users\Administrator\AppData\Local\Python\pythoncore-3.14-64\python.exe' `
  tests\test_isac19_dft_codebook.py
```

## 3. 新无先验方案

新环境的权威规格为：

- [19 站毫米波 ISAC 无先验协同扫描环境规格](environment/BLIND_SEARCH_SPEC.md)
- [项目术语](../CONTEXT.md)
- [关键设计决策](adr/)

已经确认：

- Actor 不接收目标真实位置；
- 删除目标真值 Top-K 动作掩码；
- 使用有限测量反馈和波束历史；
- 允许重复扫描，但使用软重复惩罚；
- 使用 512 时隙连续场景；
- 每 64 时隙采集并更新一次 MAPPO；
- 目标跨窗口持续运动；
- 发现状态按 64 时隙扫描周期重新统计；
- 使用动态空间责任区，不永久绑定目标；
- 初始全局目标约 608 个，局部负载动态变化；
- 目标离开整体区域后补充新进入目标；
- 主物理模型使用距离-多普勒处理；
- range-only 作为消融实验；
- 26 GHz、20 MHz、1200 m、19 站；
- \(32H\times16V\) 阵列；
- 512 个原始 DFT 波束筛选为 149 个工作波束；
- 同时计算发射与接收方向图；
- 使用实测单阵元方向图；
- 考虑阵元误差、通道误差和维纳相位噪声；
- 慢变硬件误差按 scene 采样，快相位噪声按脉冲/时隙变化；
- 使用 \(P_{\mathrm{FA}}=10^{-6}\) 的概率检测模型；
- 一个时隙为 20 ms，64 时隙为 1.28 s，scene 为 10.24 s。

尚未实现：

- 无先验环境类；
- 动态目标运动和开放边界；
- 动态空间责任区；
- 149 动作 Python 码本；
- 距离-多普勒快速物理计算；
- 概率检测采样；
- 非终止 rollout window 和 GAE 末端自举；
- 无先验观测编码器；
- 新奖励函数；
- 新环境自动化测试。

## 4. MATLAB物理参考包

本地参考目录：

`Main_20260727_range_only_20MHz_reference_package/`

Git保留：

- MATLAB主程序；
- 码本生成脚本；
- 原始单元方向图 Excel 数据；
- 运行说明和校验清单。

Git忽略：

- 40 MB 生成码本；
- `.mat` 中间产物；
- Monte Carlo 结果；
- `.fig` 图形文件。

该包只提供物理参数、方向图、误差和距离-多普勒建模参考。新 Python 环境不会继承其以下任务定义：

- 全局圆形目标撒点；
- 目标位置静止；
- 全网最优接收基站；
- 149 波束完整随机排列；
- 只改变时隙顺序的 Monte Carlo 实验。

## 5. 当前风险

1. **信息泄漏**：旧 `StateEncoder` 和 `get_action_mask()` 直接使用目标真值，不能在新环境中复用。
2. **模型混淆**：README 中的 128 波束描述仅适用于旧基线。
3. **计算成本**：19 站、608 目标、149 波束、距离-多普勒泄漏和动态目标可能无法直接在每个训练时隙完整重算。
4. **奖励未定**：奖励权重和本地/全局归因仍需确认。
5. **物理参数未闭合**：发射功率、RCS、噪声系数和目标运动分布尚未最终确认。
6. **连续轨迹处理**：当前训练器按 episode 终止计算 GAE，必须改为区分 `terminated` 与 `truncated`。

## 6. 下一步

下一个专用开发对话应只完成“阶段 A1：无先验环境骨架”，顺序如下：

1. 新建独立环境文件，不修改有位置先验基线；
2. 建立新环境配置对象和 149 波束索引加载器；
3. 实现 512/64 时隙生命周期；
4. 实现全局运动目标和动态空间责任区；
5. 定义严格不含目标真值的观测结构；
6. 为信息泄漏、责任唯一性和窗口连续性先写测试；
7. 通过测试后再接入物理信号模型。

新对话开始语建议：

> 请读取 `CONTEXT.md`、`docs/CURRENT_STATE.md`、`docs/environment/BLIND_SEARCH_SPEC.md` 和 `docs/adr/`，只实施规格中的阶段 A1，不修改有位置先验基线。
