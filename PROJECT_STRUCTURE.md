# 项目结构

仓库只包含多智能体强化学习和毫米波 ISAC 协同扫描相关内容：

```text
.
|-- src/rl/          # COMA、MAPPO、四基站和 19 站实验代码
|-- scripts/         # MAPPO/Python 学习手册的生成与扩充脚本
|-- docs/            # 中文学习手册
|-- requirements.txt # Python 依赖
|-- README.md        # 项目介绍和运行方法
`-- .gitignore       # 本地环境、模型和训练产物排除规则
```

训练模型、曲线和实验日志会写入本地 `outputs/`，该目录不会提交到
GitHub，避免大文件覆盖和仓库膨胀。

建议从项目根目录运行强化学习脚本，例如：

```powershell
cd <项目目录>
python .\src\rl\ISAC19_mmWave_MAPPO_cooperative_scanning.py
```
