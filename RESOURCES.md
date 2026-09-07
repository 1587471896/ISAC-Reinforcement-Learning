# 毫米波 ISAC 无先验盲扫学习资源

## Knowledge

- [盲扫环境权威规格](docs/environment/BLIND_SEARCH_SPEC.md)
  本项目无先验信息边界、场景时间结构、物理参数和检测流程的首要依据。
- [当前实现状态](docs/CURRENT_STATE.md)
  记录已经实现、已经验证和仍属假设的内容。用于判断哪些结果可以相信。
- [项目领域术语](CONTEXT.md)
  统一“无先验扫描”“空间责任归属”“rollout window”等词的含义。
- [连续场景 ADR](docs/adr/0002-use-continuous-scenes-and-rollout-windows.md)
  解释为什么 64 时隙只截断训练数据，而不终止 512 时隙物理场景。
- [MAPPO 训练入口](scripts/train_blind_search_mappo.py)
  从配置到环境、训练、验证和断点保存的实际执行入口。

## Wisdom (Communities)

- 暂不加入外部社区；当前先以项目规格、可重复测试和配对仿真结果为判断依据。

## Gaps

- 发射功率含义、RCS、噪声预算、窗函数和目标运动分布仍需要领域专家确认。
- 当前奖励与信用分配尚没有足够长程、多 seed 实验支持最优性结论。
