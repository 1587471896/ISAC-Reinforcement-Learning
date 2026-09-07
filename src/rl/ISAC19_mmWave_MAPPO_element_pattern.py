"""============================================================
MAPPO版本B：DFT阵列因子 + 简化单元方向图天线模型
============================================================

这个文件用于运行“考虑单元方向图的真实近似版本”的 MAPPO 训练。

【怎么区分】
本版本仍然使用 16H x 8V 的二维DFT码本，但是在阵列因子外面乘了一个
简化单元方向图，并对背向区域做额外衰减。
因此它比理想阵列版本更接近真实阵列雷达/毫米波基站天线。

【物理含义】
- 128个动作仍然是二维DFT码本波束；
- 主瓣和旁瓣来自有限阵元阵列因子；
- 单元方向图让正前方更强、侧向逐渐衰减；
- 背向区域默认额外衰减 30 dB；
- 不会把背部镜像看成和前向主瓣一样强。

【适合用途】
- 更接近真实工程天线的训练结果；
- 观察降低背向DPI干扰后，MAPPO性能是否更合理；
- 和理想阵列版本进行公平对比。

【输出目录】
outputs/ISAC19_mmWave_MAPPO_element_pattern/

【运行命令】
py -3 src\\rl\\ISAC19_mmWave_MAPPO_element_pattern.py

"""

from ISAC19_mmWave_MAPPO_cooperative_scanning import run_experiment


if __name__ == "__main__":
    SAVE_MODEL = True
    AUTO_RESUME = True  # 自动读取本版本专属目录中的latest_checkpoint.pt。
    CHECKPOINT_INTERVAL = 100  # 每完成100个episode保存一次；Ctrl+C时还会立即再保存。
    LOAD_MODE = "medium"  # light / medium / heavy
    BASE_SEED = 20260720  # 两个天线版本共用同一随机场景序列，便于公平比较。
    run_experiment(
        use_fixed_seed=True,
        base_seed=BASE_SEED,
        save_model=SAVE_MODEL,
        load_mode=LOAD_MODE,
        antenna_model="element_pattern",
        experiment_name="ISAC19_mmWave_MAPPO_element_pattern",
        auto_resume=AUTO_RESUME,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )
