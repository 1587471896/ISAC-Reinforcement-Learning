# 发布检查：2026-09-07

工作目录：D:\ISAC\GitHub-Publish。原始源码：D:\ISAC\Train，未改动。

## 已执行

- Python 3.11.16，PyTorch 2.14.0+cpu；CUDA不可用，符合本机用途。
- 79个Python文件使用内置compile进行语法检查：通过。
- document_search_dcg、document_search_mappo、document_search_environment、document_search_physics、document_search_multiseed_evaluation导入：通过。
- train_document_search_dcg.py、train_document_search_mappo.py、evaluate_document_search_multiseed.py、evaluate_document_search_inter_bs.py的--help：退出码均为0。
- `RUN_DCG.ps1 -PythonExe <解释器> -SmokeTest`：19站、46条动态协调边，每站8个无重复波束；未推进物理环境、未启动训练。
- 4个根目录PowerShell脚本解析：0错误。
- `$env:PYTHONUTF8='1'; & <解释器> -m unittest discover -s tests -q`：250项，249通过、1跳过，181.198秒。包含CPU环境/物理反馈小样本与短步训练回归；不是正式训练。
- 首次未设置PYTHONUTF8时9项CLI测试因中文输出解码报错；设置UTF-8后完整复测通过，没有修改算法或测试断言。
- src/scripts/tests/configs及MATLAB资源与原目录逐文件哈希核对：除排除的Matplotlib缓存外一致；本次只新增发布入口、文档和忽略规则。
- 运行源码、配置和VS Code入口未发现D盘本机或Linux服务器绝对路径依赖；VS Code使用workspaceFolder。部署示例区分本机D:\ISAC\Train、迁移后的Git工作目录及服务器C:\ISAC\Train。
- 待提交文件经过目录、扩展名、大小及常见令牌/私钥特征检查；未发现匹配凭据。此检查不替代完整安全审计。
- 最大小型资源为约202KB方向图XLSX；MATLAB黄金MAT为必要测试夹具，均保留。

## 未执行

- `test_blind_search_mappo.BlindSearchMAPPOTests.test_cuda_checkpoint_restores_random_states_on_expected_devices`（以测试文件实际类名为准）：CUDA检查点随机状态恢复测试自动跳过，需服务器运行。
- A100/CUDA物理运行、正式训练、10-seed评价、大规模仿真、MATLAB生成流程以及R6加速前后服务器数值/性能对照。
- 未验证DCG独立多seed评价：当前没有对应入口，不应使用MAPPO评价脚本加载DCG模型。

## 发布范围

包含源代码、训练评价入口、场景配置、测试、小型必要参考资源、依赖说明、PowerShell运行验证脚本、项目文档及交接记录。远程main已有跟踪文件在本机均存在，未发现需要推断删除的远程独有旧文件；早期基线保留作对照，不替代最新入口。

排除训练输出、权重/断点、环境、依赖与字体缓存、历史更新包/备份、日志、个人解释器设置及无关个人文档。测试产生的本地outputs和缓存受忽略规则保护，未上传。

历史Markdown规格中的两处行尾双空格用于换行，保留；按允许行尾空格的规则执行其余diff格式检查。
