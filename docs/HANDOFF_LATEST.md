# 最新源码交接：V9 MAPPO + DCG v2 / R6

本次从本机 D:\ISAC\Train 发布完整源码快照；原目录无Git历史。发布工作目录为 D:\ISAC\GitHub-Publish，从远程main创建独立分支。原目录保留，不回写、不清理。以后统一在GitHub-Publish开发，Train作为本次迁移前快照；不要交替在两个目录改代码。服务器项目根目录仍为 C:\ISAC\Train。

## 实际版本和入口

- V9：scripts/train_document_search_mappo.py，scripts/evaluate_document_search_multiseed.py；对应根目录RUN_TRUE_SUBSLOT_MOVING_V9.ps1和EVALUATE_TRUE_SUBSLOT_THREE_POLICY_10SEED_V9.ps1，均支持ProjectRoot、PythonExe。
- DCG：src/rl/document_search_dcg.py，scripts/train_document_search_dcg.py。检查点标识 recurrent-dcg-reflection-residual-v2；不是已定义的V10。
- R2/R3/R4：安装编码、NumPy日志序列化、149波束尾组5有效+3静默修复。
- R5：逐组/周期JSONL和实时终端进度。
- R6：反射特征缓存、回放批内复用、减少逐边同步、选束/物理/更新分项计时。
- MATLAB参考代码、约202KB单阵元方向图XLSX及约83KB黄金MAT测试夹具均为必要小型资源，随代码发布。

## 场景与验证边界

当前400MHz/1000W全多径配置：configs/document_search/reference_400mhz_v18_static_1095_full_multipath_1000w_v3.json。19站、149波束、每组8子槽、19组/周期、8周期/场景；移动目标和20ms跟踪空档由启动参数启用。配置名中的static不代表启动时必定静止。

本机使用Python 3.11及CPU PyTorch；requirements.txt提供CPU依赖。服务器此前报告PyTorch 2.5.1+cu121及A100可用；服务器Python版本仍应现场核实。依赖文件未完全锁版本。requirements-gpu.txt是旧电脑Python 3.14/CUDA 13.0配置，不能直接用于当前A100服务器，也不应在CPU开发机执行。

新建CPU环境可使用已有Conda：`conda create -n isac python=3.11`，然后 `conda run -n isac python -m pip install -r requirements.txt`。已有可用环境不要重复创建；服务器保留已验证的CUDA环境。本机测试前在PowerShell设置 `$env:PYTHONUTF8='1'`，避免中文CLI子进程编码不一致。

DCG风险是启发式代理：反射项使用检测门控后的理想共享航迹；残差项由总站间SINR损失更新，不能当作分离出的弥散物理功率。回放训练使用当前图上下文及存储隐藏态；没有逐样本历史动态图重建。尚无独立DCG多seed评价入口，MAPPO评价脚本不能用于DCG检查点。不能宣称DCG优于MAPPO或R6逐位等价；完整服务器数值/性能对照仍需做。

断点在场景结束保存；回放和全部随机流未保存，恢复并非逐步精确重放。中断场景日志保留，恢复从最后保存场景继续。训练指标中的新发现按周期去重，不是场景级全新目标计数。

## 使用方法

打开 D:\ISAC\GitHub-Publish，在VS Code选择 D:\ISAC\Miniconda3\envs\isac\python.exe（仅本机设置，不提交个人解释器路径）。

```powershell
& .\RUN_DCG.ps1 -ProjectRoot "D:\ISAC\GitHub-Publish" -PythonExe "D:\ISAC\Miniconda3\envs\isac\python.exe" -SmokeTest
```

服务器启动示例（先核对原运行配置及实际输出目录；示例目录不是自动探测结果，不能据此覆盖已有运行）：

```powershell
& .\RUN_DCG.ps1 -ProjectRoot "C:\ISAC\Train" -PythonExe "C:\Users\Administrator\miniconda3\envs\isac\python.exe" -Scenes 10 -OutputDir "C:\ISAC\Train\outputs\document_search_dcg\dcg_reflection_400mhz_r4" -Resume
```

发布验证结果见 RELEASE_VALIDATION.md。CUDA正式训练、多seed评价和大型仿真未在本机执行。

## 后续提交

在GitHub-Publish运行 git status，检查 git diff，按明确路径 git add，然后 git commit 和 git push。不要把outputs、模型、环境、更新ZIP或服务器备份加入提交；不要覆盖main。若必须从Train取回后续修改，先逐文件比较再同步到Git目录，避免覆盖Git目录中的新改动。
