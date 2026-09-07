# Git版本管理约定

## 1. 分支职责

- `main`：只保存经过验证、可复现的稳定版本。
- `codex/blind-search-spec`：保存无先验扫描规格和当前有位置先验基线快照。
- 后续实现建议使用 `codex/blind-search-env`。
- 物理模型移植建议使用 `codex/range-doppler-model`。
- MAPPO连续窗口改造建议使用 `codex/mappo-continuous-rollout`。

不要在同一个分支同时大改环境物理模型、Actor观测和MAPPO更新器。

## 2. 提交粒度

推荐提交顺序：

1. `test: define blind-search environment invariants`
2. `feat: add 149-beam physical configuration`
3. `feat: add continuous moving-target scene`
4. `feat: add dynamic spatial responsibility`
5. `feat: add limited measurement feedback`
6. `feat: add probabilistic detector`
7. `feat: bootstrap GAE across rollout windows`
8. `feat: add blind-search reward and evaluation`

每个提交只解决一个可以独立验证的问题。训练曲线变化不能替代自动化测试。

## 3. 文件管理

应提交：

- Python和MATLAB源代码；
- 测试；
- 配置模板；
- 小型原始方向图数据；
- 规格、ADR和实验说明；
- 生成资产所需脚本。

不应提交：

- 模型权重和训练断点；
- `outputs/`；
- 大型生成码本；
- MATLAB Monte Carlo 中间结果；
- Python缓存；
- 临时截图和Word锁文件。

大型、不可再生成且必须共享的二进制资产应使用 Git LFS，不能直接混入普通Git历史。

## 4. 实验可复现性

每个正式实验输出目录应保存：

- 当前 Git commit；
- 配置文件；
- Python、PyTorch和CUDA版本；
- 训练、验证和测试种子；
- 天线/硬件配置种子；
- checkpoint；
- 训练日志和评估摘要。

建议目录名：

```text
outputs/<environment>/<algorithm>/<timestamp>_<short_commit>_<seed>/
```

模型文件本身不进入Git，配置和结果摘要可以整理后进入 `docs/experiments/`。

## 5. 常用检查

查看当前分支和改动：

```powershell
git status --short --branch
```

查看最近提交：

```powershell
git log --oneline --decorate -10
```

只暂存本次相关文件：

```powershell
git add -- <明确文件列表>
```

提交前检查：

```powershell
git diff --cached --check
git diff --cached --stat
```

禁止用 `git add .` 把训练输出、参考结果或无关文件一起提交。

## 6. 恢复基线

有位置先验基线使用标签：

```powershell
git switch --detach prior-informed-mappo-v1
```

返回开发分支：

```powershell
git switch codex/blind-search-spec
```

切换前先确认工作区状态，避免覆盖未提交修改。
