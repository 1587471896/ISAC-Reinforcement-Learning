"""============================================================
MAPPO版本A：理想DFT阵列因子天线模型
============================================================

这个文件用于运行“理想阵列天线版本”的 MAPPO 训练。

【怎么区分】
本版本只使用 16H x 8V 平面阵列的 DFT 阵列因子，不考虑单个天线单元的方向图。
因此它是一个偏理论、偏理想化的版本。

【物理含义】
- 128个动作仍然是二维DFT码本波束；
- 主瓣和旁瓣来自有限阵元阵列因子；
- 不考虑阵元本身的前向辐射特性；
- 不额外压制背向方向；
- 所以可能出现明显的前后向镜像瓣。

【适合用途】
- 作为理论基线；
- 和考虑单元方向图版本做对比；
- 观察纯DFT阵列因子下 MAPPO 是否能学习协同扫描。

【输出目录】
outputs/ISAC19_mmWave_MAPPO_ideal_array/

【运行命令】
py -3 src\\rl\\ISAC19_mmWave_MAPPO_ideal_array.py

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
        antenna_model="ideal_array",
        experiment_name="ISAC19_mmWave_MAPPO_ideal_array",
        auto_resume=AUTO_RESUME,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )
