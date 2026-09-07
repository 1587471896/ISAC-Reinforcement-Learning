# 项目当前状态

> 此文件下文为截至2026-09-02的历史记录。当前代码已经包含V9及后续DCG/R6，请先阅读 [最新交接说明](HANDOFF_LATEST.md)。不要按下文的旧硬件路径或200 MHz/320 W描述启动当前实验。

**更新日期**：2026-09-02

**当前分支**：`codex/document-search-env`

**当前目标**：优先实现站间干扰规避；本站其他目标反射只监测、不参与奖励；可疑后验暂缓。

**当前实现**：V5.1采用独立Intent Head、可微风险重算、对数风险压缩、团队/受扰站
混合子槽信用和基于顺序扫描配对提升的站间干扰选模。V5旧断点保留用于基线评价，
V5.1必须从新断点开始训练。

## 站间干扰规避奖励与双干扰监测

当前物理反馈分别计算两类干扰：邻站直达波与双基地反射构成站间干扰，
`self_interference_power_w`构成本站其他目标反射。两者都转换为“移除该类干扰
前后的SINR损失dB”，每站、每子时隙取最严重5%目标的均值；Actor观测不增加目标
位置、身份、所属波束或干扰来源真值。

在1095目标、300–1000 m有效探测距离、320 W阵口总功率、方法一34.0927 dBi阵列峰值、89.1442 dBm最大EIRP、
seed `20260824`、顺序扫描完整149波束周期上重新标定。首轮继续采用站间`1 dB`、
其他目标`0.02 dB`归一化尺度，
当前只启用站间惩罚，权重为`0.05`；本站其他目标反射权重设为`0.0`，只记录其物理
损失。这避免把通常可由距离—多普勒分辨、且当前均值约为站间干扰9.5%的其他目标
回波人为放大成主要学习目标。`0.02 dB`尺度暂予保留，供后续分辨单元重叠模型或
消融使用；评价仍记录两类未归一化物理损失及其合计值。

新增干扰规避得分：`100/(1+两类合计尾部SINR损失dB)`，越高越好；100分表示
近似无损失，50分对应1 dB，25分对应3 dB。同一顺序扫描基线的站间/其他目标/
合计平均损失为`0.60343/0.05707/0.65890 dB`，规避得分`60.28108`，发现率
`0.65388`、发现AUC `0.37626`。原始检测1919次、组内重复784次、全周期冗余1203次。
后续MAPPO必须同时超过该规避得分并报告发现指标，
不能只以训练reward下降宣称实现干扰规避。

显式配置为`configs/document_search/interference_avoidance_v1.json`，VS Code提供
`λ=0/0.05/0.10`三个300–1000 m独立实验入口。训练、验证、多seed评价和断点
签名均记录两项权重及尺度；不同物理或奖励口径拒绝静默续训。

离线评价新增300–600、600–800、800–1000 m三段发现AUC/最终发现率，以及
`全周期原始检测数-全周期唯一新发现数`定义的全周期冗余。最佳断点改为：发现率相对
顺序扫描下降不超过1个百分点的模型才合格，再在合格模型中最大化干扰规避得分。

本轮环境、评价、物理与训练入口相关58项回归通过；完成顺序基线物理标定，没有启动
MAPPO训练。

## 320 W与方法一阵列增益（当前口径）

当前200 MHz文档搜索剖面采用阵列端口总功率320 W。峰值阵列增益按方法一计算：
`7 dBi + 10log10(32×16) = 34.0927 dBi`，其中7 dBi为单阵元峰值，512为阵元数。
因此阵口功率为`55.0515 dBm`，最大方向EIRP为`55.0515 + 34.0927 = 89.1442 dBm`。
绝对Tx复合方向图只承载这一次阵列增益，不再额外叠加40 dB链增益；Rx阵列增益和
`BT_pM=12800`接收机处理增益仍分别保留。旧70 dBm及300–1200 m断点不得续训；
新实验使用`range1000_interference_lambda0/005/010_01`三个独立目录。

## 70 dBm最大EIRP口径确认（历史，已被当前口径取代）

用户于2026-08-24确认：40 dB已经包含发射阵列增益。当前200 MHz文档搜索剖面
统一采用阵列端口总功率1 W、发射阵列最大增益40 dBi，因此最大方向EIRP为
`30 dBm + 40 dBi = 70 dBm`。绝对Tx复合方向图继续用于描述主瓣、边缘和旁瓣，
其原生峰值约34.09 dBi，现只对Tx场幅度做统一峰值校准至40 dBi；不再先把1 W乘
40 dB变成10 kW链路功率后又乘绝对Tx方向图。Rx方向图不做该EIRP校准，Rx绝对阵列增益和
`BT_pM=12800`接收机处理增益仍分别保留。

显式配置`configs/document_search/reference_200mhz_v17_static_1095_v1.json`现将
`chain_gain_db`置为0，并记录`array_peak_gain_db=40`、`max_eirp_dbm=70`。物理配置
加载器会校验端口功率、非阵列链增益、阵列峰值增益和最大EIRP的一致性；训练日志与
物理诊断报告也单列这三个量。

该决定改变了物理反馈尺度。此前50场景纯发现、干扰压力测试、v1/v2/v3以及v4本机
短训和消融均是在旧的重复增益口径下完成，只能作为算法链与历史趋势证据，不能与
70 dBm新口径直接数值比较，也不得从旧断点继续训练。下一步应使用全新实验目录先做
首组物理诊断和1至2场景短训，重新检查SINR、Pd、发现AUC与候选信息量；暂不长训。

TDD验证覆盖“不重复计入40 dB”“参考最大方向得到70 dBm EIRP”“峰值标定只改变
Tx、不改变Rx”和“物理profile变化拒绝旧断点”。文档搜索物理专项19项、原盲扫物理
与训练入口36项以及全项目190项测试均通过；本轮没有启动训练。

## 距离—多普勒可疑测量观测v4

已完成第一个可运行闭环`document-search-suspicious-measurement-observation-v4`，保持
正式检测器、多站融合、按功率相加干扰、纯发现奖励和周期内硬性不重复不变：

- 目标候选弱峰只在物理反馈层使用理论单基地距离/多普勒形成接收机代理；先加入独立
  测量噪声，再量化为距离单元和32点循环多普勒单元。Actor不接收连续距离、速度、
  目标编号、真实坐标、真实所属波束、真实SINR或Pd；
- v1的`(p_s-u)/(p_s-p_d)`是伯努利门限区间内的随机位置，条件触发后近似均匀，
  不能用于跨波束幅度匹配。v4改用独立采样的非中心卡方接收单元能量；只有能量位于
  候选门限与正式门限之间时形成弱测量，强度按两门限间能量裕量归一化；
- 64个独立噪声背景代理单元生成完全相同格式的假峰。v4使用新的独立随机流，开启
  v4前后的既有观测前缀、正式检测、奖励和v1原始弱峰随机序列逐项不变；
- 每个子时隙物理反馈使用固定Top-K张量
  `(range_bin, doppler_bin, score, valid)`，环境每站只保留最高置信测量，避免展开
  `149×距离×多普勒`完整立方体；反馈结构不含目标身份；
- 跨波束证据只在距离单元和循环多普勒单元均相邻时关联。每个测量簇先对同一源波束
  去重，再在未知幅度尺度下拟合标称方向图响应比例；只有单波束证据时保留宽分布；
- 多个测量簇按置信度和新鲜度融合为149维
  `beam_suspicious_measurement_posterior`，已扫描波束强制为0，剩余候选重新归一化；
- Actor继续保留149维v1原始弱峰，并以149维v4后验替代v3候选切片；v4总观测维度
  仍为1348。断点签名包含全部v4测量、关联和方向匹配参数，明确拒绝v1/v2/v3互载；
- 正常/置零推理消融会同时清零原始弱峰和v4后验，但环境继续生成测量和推进物理、
  检测及测量随机流。

独立配置为
`configs/document_search/suspicious_measurement_observation_v4.json`；VS Code入口为
“文档搜索：随机1095距离—多普勒可疑测量v4短训（可选场景数）”。该入口仅为短程
链路验证准备；本机已完成1个1095目标物理场景，此后停止，没有继续长训。

新增只读信息量诊断
`scripts/diagnose_document_search_candidate_information.py`，使用顺序无重复扫描采集
v4后验，输出ROC-AUC、Precision@K及相对随机提升。当前标签是“未发现且满足距离/
扇区条件目标的标称主覆盖波束”，只在显式特权接口中计算，调用不改变Actor观测或
动作掩码。它是几何主覆盖代理，不是精确的“下一次伯努利扫描必然新增检测”反事实；
报告必须保留这一限制。

本机正式环境为Python 3.14.5、PyTorch 2.12.0+cu130和RTX 5060 Ti。全项目191项测试
通过（88.173 s）；v4参数的19目标CUDA smoke完成1场景、8次MAPPO更新并写入
`latest.pt`。smoke只验证入口、1348维网络、更新与断点链路，不代表训练收益。

5个未见seed、每seed前18组的1095目标只读诊断结果：逐站—组平均ROC-AUC为
`0.62177`；Precision@8为`0.11747`，相对随机基准平均提升`1.14671`倍。逐seed平均
AUC为`0.6197/0.6018/0.6455/0.6201/0.6213`；Precision@8提升在4/5 seed高于1。
这说明v4后验具有弱但跨seed稳定的可分性，足以支持最多1至2场景短训，不足以支持
长训或收益声明。原始报告为
`outputs/document_search/suspicious_measurement_v4_information_5seed_energy_score.json`。
池化全部快照后再取“全局Top-8”没有统计意义；诊断入口已改为池化只报告AUC，
Precision@K按站—组快照和seed汇总。

本机随后完成1个1095目标物理训练场景、8次MAPPO更新，输出目录为
`outputs/document_search/random_1095_suspicious_measurement_v4_local_01`。每轮物理
采样约24.73至25.66秒，PPO更新约0.04至0.16秒；固定验证中MAPPO条件发现AUC为
`0.7655`，顺序基线为`0.6018`。这是不同策略的绝对对比，不能归因于v4观测。

使用同一个`best.pt`在5个未见seed上进行“正常测量输入/同时清零原始弱峰与v4后验”
推理消融：条件发现AUC均值为`0.882483/0.881183`，平均差`+0.001300`，逐seed
差值标准差`0.002447`，正常输入胜率4/5；条件最终发现率平均差为`-0.000212`。
因此v4输入对已训练策略只有轻微且不稳定的贡献，尚无最终发现率收益，不能支持
因果收益声明或扩大训练预算。训练已停止。原始报告为
`outputs/document_search/random_1095_suspicious_measurement_v4_local_01/suspicious_measurement_v4_ablation_5seed.json`。

## 可疑主覆盖波束观测v3

用户澄清原始意图不是“弱峰后回访已扫描波束”，也不是按DFT网格距离对称扩散；
目标应主要位于某个未扫描波束的主覆盖区，但可能先通过已扫波束的边缘或旁瓣产生
弱响应。已新增独立实验`document-search-suspicious-coverage-observation-v3`：

- 在每个候选波束的标称主覆盖单元内按`5×5`方向网格取样，由32H×16V DFT码本
  计算“已扫波束→候选主覆盖波束”的相对功率耦合矩阵；
- 候选分数采用`1-prod(1-raw_score*coupling)`，允许多个已扫波束的弱证据累积；
- 当前周期已扫描波束的候选分数强制为0，不回访，不改变硬性不重复；
- Actor保留149维原始弱峰并新增149维`beam_suspicious_coverage_score`；不读取目标
  位置、编号、真实SINR、Pd或干扰类别；
- 当前概率检测器、按功率相加干扰模型、发现奖励和干扰Pd惩罚全部保持不变；
- 新配置为`configs/document_search/suspicious_coverage_observation_v3.json`，必须使用
  独立新断点，不能续训v1/v2；VS Code入口为“文档搜索：随机1095可疑主覆盖波束
  观测短训（可选场景数）”。启动时输入累计场景数，默认2，建议先填1或2；仍逐场景
  验证，不再强制一次运行10个场景。另有“继续可疑主覆盖波束观测训练（可选累计
  场景数）”，使用同一实验名和`--resume`；例如已完成2场景时输入4，只追加训练到
  累计4场景。
- TDD专项34项通过；全项目176项通过（77.823 s）；带v3参数的1场景smoke训练完成
  8次更新并成功写入`latest.pt`。只验证运行链路，未启动1095目标正式物理训练。

需要明确：v3仍把每个波束的全部弱峰压缩成一个最大分数，单次标量弱响应本身不能
唯一判断目标位于波束哪一侧。当前通过跨波束证据和方向图耦合缓解歧义；若短训/消融
仍无收益，下一步不继续堆训练量，而是保留距离—多普勒单元身份，只融合相同测量单元
的跨波束弱峰。

## 可疑信号邻近波束观测v2

服务器使用`keyi1/best.pt`完成v1同断点5种子推理屏蔽消融。正常输入与将149维
原始弱峰置零的条件发现AUC分别为`0.893438`和`0.893137`，平均差仅
`+0.000301`；逐seed差值标准差约`0.000992`，最终条件发现率差仅
`+0.000205`。因此当前不能认为Actor稳定利用了v1弱峰观测。

结构原因是v1只把弱峰写入已经扫描的波束，而这些动作在当前380 ms周期内已被
硬性屏蔽。新增独立实验观测
`document-search-suspicious-neighbor-observation-v2`：

- 保留v1的149维原始已扫描弱峰，再追加149维未扫描邻近候选分数；
- 使用筛选后DFT码本的二维网格作为系统先验，水平维按32格循环距离、垂直维按
  普通距离计算，不使用目标位置、目标编号、SINR、Pd或干扰标签；
- 候选分数取`max(source_score * 0.5^grid_distance)`，实验半径为2；一格衰减
  到50%，两格衰减到25%；当前周期已经扫描的候选动作强制置零；
- 半径2下149个动作均有邻居，邻居数最少2、平均14.72、最多21；
- 正式检测器、物理随机流、硬性不重复和奖励保持不变；训练日志新增邻近候选均值
  与最大值；推理屏蔽消融同时清零原始弱峰和邻近候选图；
- v2观测总维度为1348，比v1再增加149维。`keyi1`等v1断点不得续训，必须使用
  独立新实验目录；断点加载会显式拒绝配置不一致。

VS Code新增：

- “文档搜索：随机1095可疑邻近波束观测短训（10场景）”：每场景验证；
- “文档搜索：继续可疑邻近波束观测长训（200 MHz）”：每5场景验证；
- “文档搜索：可疑邻近波束观测5种子屏蔽消融”。

显式配置为
`configs/document_search/suspicious_neighbor_observation_v2.json`。本阶段只完成实现、
单元回归和smoke端到端验证，尚未启动1095目标物理长训。文档搜索相关专项32项
通过；全项目174项通过（78.861 s）。

服务器随后完成v2的10场景短训与`best.pt`五种子屏蔽消融。短训固定验证AUC从
场景1的`0.76635`升至场景10的`0.80663`，场景6达到最佳`0.81889`；但同断点
消融中，正常输入与全部可疑观测清零的条件发现AUC分别为`0.938866`和
`0.939355`，正常输入平均低`0.000489`，只在2/5个seed获胜。最终条件发现率差
为`-0.000208`。因此较高AUC来自网络学到的场景统计/固定高价值扫描顺序，不能
归因于v2可疑观测；v2不进入长训。

训练中邻近候选均值约`0.193`，最大值在80个周期中均为`0.5`，结合原始弱峰均值
约`0.446`，提示64个背景代理单元可能令候选图过密并饱和。下一步应先做只读的
观测信息量诊断：用特权标签离线比较高价值/低价值未扫描波束的候选分数分布、
ROC-AUC、Precision@K和相对随机提升；只有候选观测本身具有可分性，才继续调整
Actor结构或训练预算。

## 双门限可疑信号观测

根据用户决定，下一阶段暂不继续修改或增强干扰。当前Python与V17均覆盖本站其他
目标回波、邻站直达波和邻站双基地反射三类主要干扰；Python继续把相位噪声泄漏
和热噪声单列，并保持各类功率相加与`P_FA=1e-6`非中心卡方Pd/伯努利检测器。

新增独立实验观测`document-search-suspicious-observation-v1`：

- 正式检测器和奖励不变；候选弱峰门限默认使用`P_FA=1e-3`；
- 候选门限与正式门限复用同一个目标单元均匀判决量，只有未正式检出但通过候选
  门限的单元产生`[0,1]`弱峰分数；
- 每站每个已扫描波束取最强弱峰，并加入64个独立噪声背景代理单元；背景使用独立
  随机流，不扰动原检测序列；
- Actor新增149维`beam_suspicious_signal_score`，只记录实际扫描波束，不包含目标
  编号、位置、真实SINR、Pd或干扰类别；可疑分数不直接进入奖励；
- 一组8个动作完成后才获得反馈，周期内硬性不重复不变，因此弱峰最早影响下一组
  相邻波束或下一周期回访；
- 默认关闭时观测维度、检测、奖励和旧断点保持兼容；启用后观测维度变化，必须使用
  独立实验目录，加载旧断点会明确报告参数不匹配；
- 显式配置：`configs/document_search/suspicious_observation_v1.json`；
- VS Code新增首次训练和续训入口“随机1095可疑信号观测实验（200 MHz）”。

物理集成测试确认：相同seed下启用前后的原观测、正式检测数和奖励逐项一致；新增
分数有限且位于`[0,1]`，未扫描波束保持为0。当前背景单元仍是计算量受控代理，
不是完整距离—多普勒图或CA-CFAR参考窗，尚未启动正式训练。

验证结果：文档搜索相关专项46项通过；全项目171项通过（77.279 s）。

服务器完成可疑观测版本10个随机场景、80次更新。固定验证seed结果：第1、5、10
场景发现AUC分别为`0.747128/0.777361/0.779476`，顺序扫描固定为`0.603797`；
最终发现率约`0.8712`，主要收益仍是提前发现。逐场景可疑分数均值位于
`0.4296～0.4611`，没有归零或饱和，物理rollout稳定在约37 s/周期。此前关闭可疑
观测的纯发现模型第10场景固定验证AUC约`0.78371`，当前单seed结果没有显示明显
额外收益，而且两者网络输入维度不同，不能直接作因果结论。

现新增同断点推理屏蔽消融：`mappo_suspicious_measured`正常使用149维弱峰，
`mappo_suspicious_zero`只在Actor入口将该切片置零。二者保持同场景/物理/动作采样
seed，环境仍正常生成可疑反馈和检测事件。多seed汇总新增正常减置零的条件AUC差、
标准差、胜率、最终发现率差、原始检测差和重复检测差。VS Code入口为“文档搜索：
可疑信号观测5种子屏蔽消融”，输出
`suspicious_observation_ablation_5seed.json`。该消融不训练网络。

## 增强邻站干扰压力测试

服务器A100完成原物理强度、`lambda=0.03`的5场景短训。固定seed验证中MAPPO发现
AUC为`0.77385`，顺序扫描为`0.60380`，但MAPPO的Pd尾部损失均值
`0.006049`高于顺序扫描`0.005735`约5.47%。训练内实际惩罚平均只占发现奖励约
0.40%，因此该结果证明早发现策略仍有效，尚不能证明干扰规避。

现新增独立压力测试字段`inter_bs_interference_gain_db`，只按功率放大邻站直达波
和双基地反射，不改变目标回波、自干扰、相位噪声、热噪声和当前概率检测器。固定
seed、1095目标、首组0至7波束探针结果：

| 邻站干扰增强 | 唯一发现 | Pd尾损均值 | `lambda=0.1`平均惩罚 |
|---:|---:|---:|---:|
| 0 dB | 228 | 0.039462 | 0.003946 |
| +3 dB | 227 | 0.045783 | 0.004578 |
| +6 dB | 225 | 0.052198 | 0.005220 |
| +10 dB | 222 | 0.061603 | 0.006160 |

选择`+6 dB`作为第一轮：邻站干扰功率放大3.981倍，Pd尾损提高32.3%，同时保留
98.7%的首组唯一发现，能增强规避信号而未把检测场景淹没。新实验必须使用独立
目录`random_1095_interference_gain6db_lambda01_01`；该倍率只用于算法压力测试，
不代表已完成真实物理校准。配置见
`configs/document_search/inter_bs_stress_gain6db_lambda01_v1.json`。

## 随机1095五十场景结果与站间干扰奖励

服务器A100完成 `random_1095_train_01` 的50个随机场景、400次MAPPO更新。固定验证
seed的发现AUC从第10场景`0.78371`提高到第50场景`0.79673`；第50场景为当前
`best.pt`。优化版40个续训场景的物理rollout平均`33.18 s/周期`，PPO更新平均
`0.065 s/周期`，计算时间仍主要在物理模型。

第50场景断点在20个未见seed上与随机无重复扫描配对：

| 指标 | MAPPO | 随机无重复 | 差值 |
|---|---:|---:|---:|
| 条件发现AUC | 0.91241 | 0.86664 | +0.04576 |
| 全目标发现AUC | 0.81104 | 0.77035 | +0.04069 |
| 条件最终发现率 | 0.99604 | 0.99574 | +0.00031 |
| 平均重复检测 | 2120.55 | 2120.40 | +0.15 |

MAPPO在20/20个seed上取得更高条件AUC，证明纯发现奖励稳定学会了更早扫描高价值
波束；最终发现率、原始检测和重复检测基本相同，不能据此声称主动干扰规避。

现新增独立实验奖励 `document-search-inter-bs-pd-tail-v1`：从已有功率分量直接计算
移除邻站直达波和双基地反射前后的检测概率差`Delta Pd`，无需再次运行完整物理
仿真。每站每子时隙取最严重5%观测的平均值，组内对有效子时隙求平均，并以
`lambda_inter`从新发现奖励中扣除。第一轮候选权重为`0/0.01/0.03/0.1`，建议先
运行`0.03`。

工程保护：

- 权重0保持原奖励并跳过额外Pd计算，原20 MHz盲扫路径不调用该逻辑；
- AUC改为直接累计`group_fused_new_detection_count`，不受负奖励污染；
- 日志分别记录发现奖励、实际惩罚、Pd尾部损失及MAPPO/顺序扫描验证差值；
- `best.pt`按`AUC差值 - lambda_inter * Pd尾损差值`选择，权重0退化为原AUC规则；
- 奖励权重与尾部比例写入断点；不同权重续训会明确拒绝，必须使用新实验目录；
- 显式配置：`configs/document_search/reward_inter_bs_pd_tail_v1.json`；
- VS Code新增干扰惩罚首次训练和续训入口，默认`lambda_inter=0.03`。

## A100训练路径第一阶段性能优化

服务器监控显示单进程只使用GPU 0，利用率约37%–39%、显存约2040 MiB、功耗
39–48 W；其余三张A100空闲。针对该证据完成以下不改变检测器和MAPPO奖励语义的
优化：

- 训练入口新增 `--validation-every N`，最终场景始终验证，`latest.pt`仍每场景保存；
- 正式随机1095的VS Code首次训练和续训入口默认每5场景验证一次；
- 每周期日志新增 `rollout_elapsed_s`、`update_elapsed_s`和`cycle_elapsed_s`；验证日志
  新增MAPPO、顺序扫描及合计验证耗时；
- 静态目标场景把候选站距离排序从每组8次降为首次构建后复用；连续运动608路径不
  使用该缓存；
- 训练路径把候选层的SINR、IoT和检测结果合并后一次传回CPU；
- 新增目标×候选站矩阵物理接口。每个子时隙只建立一次完整场景路径并按19个接收站
  计算，替代按候选站距离排名重复调用完整链路模型；原20 MHz盲扫仍使用原
  `evaluate()`路径，未改变其执行逻辑。

本机固定1095、seed `20260807`、同步波束0～7的剖析中，旧路径一组调用链路模型
16次并执行288次接收站路径求和，`evaluate()`累计占`3.708/3.802 s`。交替基准结果：

| 路径 | 两次单组耗时 | 融合奖励 | 原始检测 | 重复检测 |
|---|---:|---:|---:|---:|
| 旧候选排名重复评价 | 3.506 / 2.956 s | 4.025570 | 522 | 290 |
| 候选站矩阵批量评价 | 1.518 / 1.500 s | 4.025570 | 522 | 290 |

即本机单组约加速2.0–2.3倍。缓存开/关、延迟传回开/关、候选站批量开/关均增加
同seed等价性测试，观测、奖励、检测统计、目标—站审计和SINR一致。A100上的场景级
收益必须使用新增计时字段实测，不能直接用本机单组倍数外推。

TDD与回归结果：全项目155项测试通过（78.571 s）；原20 MHz盲扫的既有
`RangeDopplerInterferenceModel.evaluate()`实现未改，新增矩阵接口只由文档搜索
物理反馈调用。

## 随机1095正式训练入口与首个未见场景检查

新增场景剖面 `random-1095-train`。它完整沿用固定1095版本已确认的场景、物理、
检测器和多站融合设置，但不再每个周期重放同一seed：每个训练场景使用
`seed + scene_index`重新生成目标、速度标签、硬件和检测随机状态；同一场景内8个
380 ms周期共享该场景，周期边界仍清空检测门控Oracle摘要。目标位置继续静止，
速度只影响多普勒。

VS Code“运行和调试”新增：

- `文档搜索：随机1095正式训练（200 MHz）`；
- `文档搜索：继续随机1095正式训练（200 MHz）`。

首次训练会要求实验名和累计场景数；若输出目录已有断点或日志则拒绝覆盖。续训
必须使用同一实验名，并从 `latest.pt`继续到输入的累计场景总数。本轮只验证了
2场景smoke路径的seed依次为20260807、20260808，没有启动物理正式训练。

同时新增 `scripts/evaluate_document_search_multiseed.py` 和三种无真值基线：随机
不重复、同步顺序、错位轮询。默认评价只跑MAPPO与随机不重复，避免扩展基线增加
物理计算。使用固定断点 `outputs/document_search/1095v1/checkpoints/best.pt` 在首个
未见seed `20360808`完成一次配对物理评价：

| 指标 | MAPPO | 随机不重复 |
|---|---:|---:|
| 条件发现AUC | 0.85234 | 0.86974 |
| 全目标发现AUC | 0.76049 | 0.77602 |
| 条件最终发现率 | 0.99386 | 0.99386 |
| 全目标最终发现率 | 0.88676 | 0.88676 |

该seed中MAPPO条件AUC比随机低0.01740，因此固定场景的学习优势尚不能视为随机场景
泛化证据。按用户要求，后续多seed评价在确认入口可运行后停止；当前报告只包含1个
完整未见seed：`outputs/document_search/1095v1/multiseed_evaluation.json`。

## 固定1095目标、200 MHz调试版本

根据对 `Main_20260807_CFAR_V17_span3.m` 的逐项比较和用户选择，新增独立场景名
`fixed-1095-debug`。它部分采纳V17场景参数，但保留当前Python概率检测器、干扰功率
相加模型和文档式19组调度，不采用V17的CA-CFAR、全路径复数相干合成或随机完整
149波束排列。

已实现的场景语义：

- 1095个目标在中心站为圆心、半径2400 m的圆盘内按面积均匀生成；
- 目标高度固定125 m；`vx`、`vy`独立服从 `N(0, 8²) m/s`，水平速度截断到20 m/s；
- 调试阶段速度只进入多普勒，目标空间位置不更新，也不执行开放边界替换；
- 物理检测资格使用300–1000 m三维距离和当前工作扇区；圆盘中不可被任何站覆盖的目标仍保留；
- 每个380 ms周期末清空检测门控的Oracle固定位置摘要；周期内不按速度做CV外推；
- 仍为每组8个不同波束、19组覆盖149波束、末组5波束加3个静默子时隙；周期内硬性不重复；
- 主模式为 `multi-station-fusion`，`unique-responsibility`继续保留作消融；
- 一份融合新目标信用在同时检测站之间均分，站级奖励为 `19*c_j/N_total`，因此19站平均奖励等于全网唯一新发现数除以总目标数；
- 固定调试训练在每个周期用同一seed重新生成目标、速度、硬件、相位噪声和检测随机流，只保留并更新网络参数；
- 当前阶段奖励只有新发现信用，不加入IoT惩罚。

新增物理配置：

- `configs/document_search/reference_200mhz_v17_static_1095_v1.json`；
- 26 GHz、200 MHz、2 us LFM、32脉冲、625 us PRI；
- 当前采用320 W阵列端口总功率；Tx峰值阵列增益按方法一取34.0927 dBi，对应最大
  EIRP 89.1442 dBm；不再额外乘40 dB链增益，Rx绝对方向图继续保留；
- 固定RCS `0.01 m²`，不含Swerling起伏；
- 保留 `P_FA=1e-6` 的非中心卡方Pd与伯努利检测器；
- 保留各干扰类别功率相加和 `-105 dBm/MHz` 输入噪声、`BT×32`处理增益。

训练入口新增：

```powershell
python scripts/train_document_search_mappo.py `
  --scenario-profile fixed-1095-debug `
  --scenes 1 `
  --feedback-mode physical `
  --detection-mode multi-station-fusion `
  --device cuda `
  --physics-device cuda `
  --output-dir outputs/document_search/fixed_1095_debug_01
```

VS Code新增“文档搜索：固定1095目标调试训练（200 MHz）”。该按钮会进行训练，
本轮没有启动它；只运行了一次固定seed、同步波束0～7的CUDA物理单组验证：

```text
targets=1095
coverable_targets=969
elapsed=3.405 s
fused_new_detections=232
raw_detections=522
duplicate_detections=290
positions_static=True
```

同一环境以seed `20260807`完整重置两次并重复上述动作后，目标位置、速度标签、
硬件样本ID、19站奖励、原始检测数和融合新发现数均逐项完全相同；两次均为原始
检测522、融合新发现232，确认固定周期确实重放了物理与检测随机状态。

这组数字只证明200 MHz/1095目标/多站融合物理链路可运行，不代表MAPPO性能，
也不能用于宣称干扰规避收益。正式训练前仍需在固定场景上确认损失、熵、AUC和
策略行为确实随更新改善，再进入随机1095场景；548和183负载放在之后的课程阶段。

TDD验证：文档搜索相关21项测试通过；全项目144项测试通过（54.813 s）。原20 MHz
盲扫模块及其配置未修改。

### 固定1095断点的站间干扰离线评价

新增 `scripts/evaluate_document_search_inter_bs.py`，只读MAPPO断点并以同一seed重新
运行MAPPO概率采样策略和同步顺序扫描。评价对所有合格目标–候选站–子时隙观测
计算：

```text
InterBSLoss = SINR_noInterBS_dB - SINR_full_dB
```

其中 `noInterBS`只移除邻站直达波和双基地反射，保留同站其他目标、自身相位噪声
和热噪声。该指标是离线特权评价，不进入Actor观测或训练奖励。

使用 `outputs/document_search/1095v1/checkpoints/best.pt`、评价seed `20360807`，
MAPPO采用可复现概率采样，得到：

| 指标 | MAPPO | 同步顺序扫描 |
|---|---:|---:|
| 可覆盖目标/总目标 | 960/1095 | 960/1095 |
| 全目标发现AUC | 0.7572 | 0.6018 |
| 条件发现AUC | 0.8637 | 0.6864 |
| 全目标最终发现率 | 0.8721 | 0.8712 |
| 条件最终发现率 | 0.9948 | 0.9937 |
| InterBSLoss50 | 0.00062 dB | 0.00057 dB |
| InterBSLoss95 | 0.2530 dB | 0.2483 dB |
| InterBSLoss99 | 3.0099 dB | 3.9159 dB |
| InterBSLoss最大值 | 34.2492 dB | 65.6143 dB |
| 损失>6 dB比例 | 0.4466% | 0.7194% |
| 损失>10 dB比例 | 0.1871% | 0.4358% |

解释：

1. 两种策略的InterBSLoss95都约0.25 dB，说明至少95%的合格观测中站间干扰确实很小；
2. 双基地干扰尤其弱，其99分位仍低于噪声约16 dB；站间干扰尾部主要来自直达波；
3. MAPPO没有改善95分位，却降低了99分位、最大值和>6/>10 dB比例，表明它可能偶然或间接避开少量严重直达波对齐；当前奖励只有发现信用，不能把该变化归因于显式干扰规避学习；
4. 两种策略最终发现率相近的首要原因是完整149波束周期后都达到约99.4%的可覆盖目标发现率，并受87.67%几何覆盖上限限制；
5. 条件AUC相差0.1772，说明MAPPO主要改变发现顺序、让目标更早被发现，而不是提高周期末覆盖；仅看最终发现率会掩盖这一差异。

原始报告：`outputs/document_search/1095v1/inter_bs_evaluation.json`。加入该离线指标后
全项目145项测试通过（78.754 s）。

## 文档搜索首组8波束物理诊断

新增只读诊断能力：

- `DocumentSearchPhysicalFeedback(..., collect_diagnostics=True)`显式开启逐子时隙、逐站—目标对的特权物理诊断；默认关闭，不增加训练路径的149波束全方向图计算；
- `summarize_group_diagnostics()`分别汇总“实际最强波束在当前组内/组外”目标的方向图增益、相对最强波束衰减、五类功率、SINR、Pd、采样检测和目标级累计Pd；
- `scripts/diagnose_document_search_physics.py`使用相同scene seed逐项改变有效功率、RCS或处理后噪声，并输出JSON；该入口只运行一个20 ms搜索组，不训练网络。

固定scene seed `20260807`、608目标、19站同步扫描波束0～7、CUDA的参考结果与交接数据一致：

```text
unique-responsibility: 融合发现302，原始检测820，重复检测518
multi-station-fusion: 融合发现320，原始检测1129，重复检测809
```

唯一责任模式的逐目标诊断给出：

- 只有58/608个目标（9.5%）的实际最强波束位于0～7，这58个目标全部发现；
- 其余550个目标的理论期望发现数为241.23，实际采样发现244个，因此约一半发现率的主体确定来自“当前未扫描最强波束”的目标；
- 这些最强波束在组外的目标，其8个已扫波束中最好一个相对真正最强波束的增益衰减中位数为-35.40 dB，25%/75%分位为-42.08/-29.79 dB；
- 尽管有上述衰减，它们8次评价中的最大SINR中位数仍为9.12 dB，25%/75%分位为1.37/17.05 dB；在当前`P_FA=1e-6`检测器下，9.12 dB对应`Pd≈0.134`，15 dB已对应`Pd≈0.997`；
- 最强波束在组外目标的最大单次Pd中位数为0.134，8次累计Pd中位数为0.151；累计提升中位数仅约`3.2e-5`，说明主要原因是某一个已扫非最强响应被链路预算抬到可检测区，而不是8个很小Pd简单累积。

以下为旧重复增益口径的历史诊断派生量，现已废止，仅用于解释旧结果：

```text
有效发射功率 = 1 W × 40 dB = 10,000 W
400 MHz带内输入噪声 = 1.2649e-11 W
处理增益 = 400 MHz × 2 μs × 32 = 25,600
处理后噪声 = 4.9411e-16 W（接收波束硬件增益前）
```

相同seed、一次只改变一个量的唯一责任模式结果：

| 配置 | 融合发现 | 原始检测 | 最强波束在组外的理论期望发现 |
|---|---:|---:|---:|
| 当前参考：10 kW、RCS 0.01、当前噪声 | 302 | 820 | 241.23 |
| 有效功率100 W | 83 | 168 | 26.43 |
| 有效功率1 W | 17 | 18 | 3.61 |
| RCS 0.001 m² | 157 | 340 | 96.69 |
| RCS 0.0001 m² | 83 | 168 | 26.42 |
| 处理后噪声×32（去掉32脉冲增益探针） | 107 | 226 | 47.77 |
| 处理后噪声×800（去掉快时间增益探针） | 52 | 88 | 10.61 |
| 处理后噪声×25,600（去掉全部处理增益探针） | 15 | 15 | 1.31 |

诊断结论和未决边界：

1. 当前高发现率不是波束0～7恰好覆盖约一半目标，也不是主要由8次伯努利累计造成；直接原因是约-30～-40 dB的最佳已扫旁瓣在当前功率/RCS/噪声预算下仍产生较高SINR。
2. 当前采用320 W阵口总功率和方法一34.0927 dBi Tx峰值阵列增益，最大EIRP为89.1442 dBm；旧重复增益口径及70 dBm口径的断点和数值结果不得续用或与当前口径直接比较。
3. 当前噪声公式没有额外使用256个代理采样点；在“-105 dBm/MHz是输入PSD、矩形匹配滤波、32脉冲相参积累”的假设下，`带内噪声/(BT×32)`内部一致。噪声探针只证明发现率对该假设敏感，不能单独证明处理增益错误。
4. 固定`RCS=0.01 m²`对结果影响显著，但是否偏大取决于目标类型；当前没有Swerling起伏，不能在目标定义确认前静默改小。
5. 多站模式共有2217个候选站—目标对；155个目标至少在一个候选站的最强波束落入0～7，其余453个中实际发现165个。多站融合提高主瓣机会并增加重复检测，但没有改变上述链路预算根因。

诊断原始报告：

- `outputs/document_search/physical_diagnosis_20260811.json`
- `outputs/document_search/physical_diagnosis_multi_20260811.json`

本轮没有修改`configs/document_search/reference_400mhz_v1.json`中的默认物理参数，没有修改原20 MHz盲扫基线，也没有启动正式训练。

## 多站物理检测与融合责任分离

文档搜索环境新增可配置检测模式：

- `unique-responsibility`：只有动态责任站产生检测，作为低成本基线；
- `multi-station-fusion`：所有距离/扇区覆盖站分别检测，全网对目标去重后只奖励一次。

动态责任站继续保留，但语义改为融合、去重和航迹管理责任，不再硬性代表其他站看不见该目标。多站同时首次发现同一目标时，一份局部信用在参与站之间均分；Actor只接收自己的站级检测反馈和融合后的预测波束摘要，不接收真实目标编号。

物理反馈按候选站距离排名分批计算，每批保留完整真实目标集合做干扰源，避免复制目标造成虚假的附加散射。训练日志新增原始检测、融合新发现和重复检测；训练入口新增 `--detection-mode`，默认使用 `multi-station-fusion`。

新增一键对比入口和VS Code按钮：

- `scripts/run_document_search_detection_mode_comparison.py`
- “文档搜索：责任机制同seed短训对比”

入口使用相同训练seed和验证seed依次训练两种模式，分别保存断点，并生成发现AUC、最终发现率、原始检测次数和重复检测次数四联图。

验证结果：

```text
全项目回归：136项通过，45.621 s
19目标 smoke 单场景：
  unique MAPPO AUC = 0.4792
  multi  MAPPO AUC = 0.8061
608目标 CUDA 单组、固定波束0~7、2 μs实际脉宽：
  unique: 1.543 s, 融合发现302, 原始检测820, 重复518
  multi:  7.283 s, 融合发现320, 原始检测1129, 重复809
```

19目标smoke只验证机制和对比工具链，不能代表物理收益。2 μs修正把处理增益从1,000,000降至25,600，并把唯一责任模式单组发现从559降至302；多站模式约慢4.7倍。物理尺度明显改善，但8/149波束仍发现约一半目标，需要继续校准功率、旁瓣、RCS和检测概率后再进行正式责任机制消融。

## 文档式 19 站分组搜索版本

新增独立模块，不修改现有20 MHz盲扫环境：

- `src/rl/document_search_environment.py`
- `src/rl/document_search_physics.py`
- `src/rl/document_search_mappo.py`
- `src/rl/document_search_baselines.py`
- `src/rl/document_search_evaluation.py`
- `scripts/train_document_search_mappo.py`
- `configs/document_search/reference_400mhz_v1.json`
- `docs/environment/DOCUMENT_SEARCH_SPEC.md`

已实现：

- 每站每20 ms自回归选择8个分时波束；
- 19组完成149波束，最后一组5波束加3个静默子时隙；
- 一个380 ms搜索周期内硬性禁止重复波束；
- 608目标按19个责任区各32个初始化，之后保持动态唯一责任归属；
- 检测前不暴露目标状态，概率检测成功后才解锁真实位置和速度；
- 检测后CV预测并投影为逐波束预测目标计数，Actor不接收目标编号列表；
- 8个子时隙分别计算19站联合干扰，但共享一次20 ms维纳相位推进；
- 400 MHz、78.125 μs资源子时隙、2 μs实际LFM脉宽的独立实验物理配置；
- 一个380 ms周期一次MAPPO更新，周期边界正确bootstrap；
- 每个场景8个周期，即3.04 s；
- MAPPO与顺序扫描使用同seed比较最终发现率和发现AUC；
- 场景边界保存 `latest.pt`/`best.pt`，支持 `--resume`；
- VS Code提供快速训练、608目标物理训练和继续训练按钮。

TDD与验证结果：

```text
文档搜索专项测试：15项通过，15.513 s
全项目回归：136项通过，45.621 s
smoke训练：2个连续场景、16次MAPPO更新，断点恢复成功
smoke验证AUC（旧唯一责任模式）：MAPPO 0.4127 -> 0.4875；顺序扫描 0.7147
608目标CUDA物理单组：2.471 s，观测/奖励有限
```

上述smoke结果只说明学习链、断点和评价可运行。训练2个场景后MAPPO仍低于顺序扫描，不能报告性能优势。

已确认78.125 μs是资源子时隙，实际LFM脉宽为2 μs。处理增益由错误解释下的1,000,000修正为`400 MHz × 2 μs × 32 = 25,600`。608目标单组固定扫描波束0～7时，唯一责任模式发现302/608、多站融合发现320/608均属于旧10 kW重复增益口径，只保留为历史诊断，不代表70 dBm新口径。

## 阶段 A2 距离—多普勒物理反馈

新增：

- `src/rl/blind_search_physics.py`
- `src/rl/blind_search_physical_profiles.py`
- `configs/blind_search/reference_20mhz_v1.json`
- `tests/test_blind_search_physics.py`
- `tests/test_blind_search_physical_profile.py`
- `Main_20260727_range_only_20MHz_reference_package/validation/generate_blind_search_physics_golden.m`
- `tests/data/blind_search_physics_matlab_golden.mat`

已实现：

- 与 MATLAB 参考脚本一致的 \(32H\times16V\) 级联二维 DFT 复数码本；
- 从 512 个原始波束中按规格筛选 149 个工作波束；
- 直接读取版本库中的实测单阵元原始 Excel 数据，也兼容 MATLAB 生成的 `.mat` 中间文件；
- 方位周期延拓、俯仰边界限制和 Torch 双线性插值；
- 不按峰值重新归一化的单元-阵列绝对复合场响应与功率增益；
- 同一动作同时用于发射与接收增益的最小单基地 range-only 雷达方程；
- \(R^{-4}\) 距离衰减；
- 每个 scene 独立采样、在 512 时隙内固定的 Tx/Rx 阵元和通道幅相误差；
- 按快时间采样和脉冲连续演化、跨时隙保持相位连续的 Tx/Rx 维纳相位噪声；
- 维纳相干主项和归一化二维 FFT 泄漏核；
- LFM 距离—多普勒复模糊函数、脉宽支持区和多普勒 Dirichlet 响应；
- 同站其他目标泄漏、邻站直达波和邻站经目标双基地反射；
- 分离的相位噪声泄漏、接收波束噪声增益、热噪声、SINR 和 IoT；
- \(P_{\mathrm{FA}}=10^{-6}\) 的二自由度非中心卡方检测概率和伯努利采样接口；
- 环境可选物理反馈提供器，只向 Actor 写入本时隙检测数量、新发现数量、已检测目标 SINR 摘要和 IoT；
- 同一目标每个 64 时隙扫描周期只计一次新发现，下一周期重新统计；
- CPU 与 CUDA 共用的批量 Torch 接口。

`BlindSearchEnvironment` 默认不创建物理模型；传入 `feedback_provider=BlindSearchPhysicalFeedback(...)` 时，环境在目标运动前用当前动作生成物理测量。目标位置、速度、身份和真实责任归属只在环境内部传给物理模型，不进入 Actor 观测或公共 `info`。

规格中尚未确定的发射功率、RCS、噪声功率、LFM 脉宽、快时间采样数和三类附加路径损耗没有写入环境正式默认值。`reference-20MHz-v1` 将 MATLAB 参考值集中放在独立 JSON 中，并标记为 `experimental-reference`。加载器会拒绝与环境的载频、带宽、阵列、脉冲数或 PRI 不一致的配置。

该参考配置当前明确采用以下实验假设，而不是最终物理决策：

- 1 W 源功率和 40 dB 发射链增益相乘，解释为 10 kW 有效功率；尚未确认是否代表 EIRP；
- 所有目标固定 RCS 为 0.01 m²，不含 Swerling 起伏；
- -105 dBm/MHz 解释为接收机输入噪声功率谱密度，再除以快慢时间处理增益；
- LFM 脉宽 2 us、256 个快时间采样；
- 距离维和多普勒维均使用矩形窗；
- 只在真实目标距离—多普勒单元计算检测，尚未统计无目标单元虚警。

当前仍不能作为最终正式实验结果，原因包括：

- 距离—多普勒窗函数和检测单元定义尚未最终确认；
- 未实现 Swerling 起伏、显式 CFAR 参考窗和无目标单元虚警计数；
- 三类干扰按规格作为独立功率项相加，尚需与 MATLAB 的相干合成报告方式做配对消融；
- 可观测物理奖励公式已经接入；`observable-reward-v2` 修正了 v1 的尺度问题，但仍是待过拟合和消融的实验假设。

MATLAB 黄金场景当前覆盖：

- 三个非主轴方向、三个工作动作的理想 Tx/Rx 复响应；
- 显式确定性逐阵元/通道误差下的 Tx/Rx 复响应；
- LFM 主峰、距离偏移、多普勒偏移和脉宽外响应；
- 显式 Tx/Rx 相位轨迹的维纳相干项和完整二维残余核；
- 2 站、2 个运动目标的自回波、同站泄漏、直达波、双基地、热噪声、SINR 和 IoT。

重新生成黄金文件：

```powershell
matlab -batch "addpath('C:/Users/Administrator/Desktop/Codex/Main_20260727_range_only_20MHz_reference_package/validation'); generate_blind_search_physics_golden"
```

黄金生成器只读取版本库中的原始单阵元 Excel，不依赖被 Git 忽略的码本和方向图 `.mat` 中间文件。

## 1. 无先验 MAPPO 训练

新增：

- `src/rl/blind_search_mappo.py`
- `src/rl/blind_search_rewards.py`
- `scripts/train_blind_search_mappo.py`
- `tests/test_blind_search_mappo.py`
- `tests/test_blind_search_rewards.py`
- `configs/blind_search/reward_observable_v1.json`
- `configs/blind_search/reward_observable_v2.json`
- `scripts/overfit_blind_search_mappo.py`
- `src/rl/blind_search_ablation.py`
- `scripts/run_blind_search_credit_ablation.py`

已实现：

- 19 个基站共享参数的分散执行 Actor；
- 读取 19 站联合 Actor 观测的集中 Critic，输出 1 个团队价值头和 19 个逐站价值头；
- 每个采样窗口收集 64 时隙，并立即执行一次 PPO 更新；
- 非终止窗口使用 \(V(s_{64})\) 计算 GAE；
- 团队奖励和 19 路局部奖励分别计算 GAE，并分别使用窗口末端团队/逐站价值自举；
- Actor 默认使用 0.5 逐站 advantage 与 0.5 团队 advantage 的标准化混合信号；
- Critic 同时拟合团队 return 和 19 路逐站 return；
- 场景真正终止时不从下一场景自举；
- 网络更新后保留环境目标、空间责任和扫描记忆；
- 一个连续场景内完成 8 个窗口和 8 次更新，第 512 时隙后才重置；
- 场景边界原子断点，保存网络、优化器、更新计数和 CPU/CUDA 随机状态；
- 支持显式选择 `cpu`、`cuda` 或自动选择可用 CUDA 的 `auto`；
- 训练器可注入带物理反馈的环境，rollout 实际消费检测、测得 SINR 和 IoT；
- 物理模式在动作执行后计算奖励，确保使用当前动作刚产生的测量；
- rollout 保存局部新检测、弱测量、IoT、近期重复、紧邻重复和团队新检测六个分量；
- PPO 更新和命令行逐窗口输出六个分量均值；
- 奖励权重写入断点，并拒绝使用不同权重恢复训练；
- 信用分配模式、混合权重和 Critic 输出维数写入断点，并拒绝不兼容恢复；
- 断点记录 `smoke` 或 `physical-reference` 反馈模式，并拒绝跨模式误恢复；
- 命令行提供独立的快速反馈和物理反馈模式，二者默认使用不同断点目录；
- 共享 Actor 可通过只读适配器进入独立评价器；正式 `execution_policy()` 使用固定种子可复现概率采样，argmax 只保留为塌缩诊断；
- 独立评价报告记录策略熵、top-1 概率、top-1/2 概率差、逐站平均/最小唯一波束数；
- 可反复重放同一场景首个 64 时隙窗口进行少目标过拟合，目标、运动、慢变硬件、相位噪声和检测随机流由同一 scene seed 重建；
- 固定窗口实验在训练前后和三种无先验基线上使用同一个场景 seed 和同一套独立指标；
- 固定窗口实验强制训练 seed 与独立测试 seed 不同，并分别报告训练前后执行策略；
- 固定窗口入口显式暴露熵系数、局部 advantage 权重和团队 advantage 权重，便于单变量消融；
- 独立测试 seed 同时运行随机无放回基线，防止把训练前已有优势误认为训练收益；
- 多 seed 批量消融原子保存 JSON 原始试验和汇总；
- 批量汇总训练增量、独立测试增量、测试相对随机差值、测试改善胜率和超过随机基线胜率；
- 可直接运行的命令行训练入口。

快速反馈模式仍使用 `observable-coverage-smoke-test`：

\[
r_{j,t}
=
\lambda_{\mathrm{novelty}}\left(1-h_{j,a_{j,t},t}\right)
-
\lambda_{\mathrm{repeat}}
\mathbb I[a_{j,t}=a_{j,t-1}].
\]

它只读取 Actor 执行时已有的波束新鲜度和上一动作，不使用目标真值，仅用于快速回归。

物理反馈模式默认使用 `observable-physical-v2`。奖励总和由以下独立日志分量构成：

- 本站当前扫描周期的新检测数量经 \(1-\exp(-N_{\mathrm{new}})\) 有界变换后的贡献；
- 可选的 19 站平均新检测团队项；v2 中关闭，避免和平均本站奖励重复计分；
- 已检测目标平均测量 SINR 的有界连续效用；
- 超过免罚值后的有界 IoT 惩罚；
- 最近 8 时隙内按所选波束新鲜度计算的轻微重复惩罚，超过 8 时隙不罚；
- 连续两个时隙选择相同波束的额外明显惩罚。

奖励接口只接收动作前 Actor 观测、动作和动作后 Actor 观测，不接收目标位置、身份、真实 SINR、检测概率或真实责任归属。`observable-reward-v2` 标记为 `experimental-reference`，其权重和 SINR/IoT 分段点必须通过少目标过拟合、消融和验证集调参后才能作为正式实验配置。

当前 MAPPO 已实现显式的逐站信用分配：集中式 Critic 输出一个团队价值和 19 个逐站价值；团队 return 使用 19 站总奖励的均值，逐站 return 使用去除 `team_*` 广播项后的本站奖励。共享 Actor 的每个样本使用本站局部 advantage 与团队 advantage 的加权和，默认权重各 0.5。这样可以区分“本站动作的可观测贡献”和“全网协作结果”，同时保留集中训练、分散执行。

这属于混合局部/团队 advantage，不是 COMA 式反事实信用分配：它没有逐个替换某站动作并计算反事实基线，因此仍可能受局部奖励噪声和跨站干扰耦合影响。`--local-advantage-weight` 与 `--team-advantage-weight` 可用于后续消融。

运行一个场景：

```powershell
& 'C:\Users\Administrator\AppData\Local\Python\pythoncore-3.14-64\python.exe' `
  scripts\train_blind_search_mappo.py --scenes 1 --device cpu
```

当前小型冒烟网络建议显式使用 CPU。测试 CUDA 路径：

```powershell
& 'C:\Users\Administrator\AppData\Local\Python\pythoncore-3.14-64\python.exe' `
  scripts\train_blind_search_mappo.py --scenes 1 --device cuda
```

从场景边界断点继续到第 10 个场景：

```powershell
& 'C:\Users\Administrator\AppData\Local\Python\pythoncore-3.14-64\python.exe' `
  scripts\train_blind_search_mappo.py --scenes 10 --device cpu --resume
```

使用 GPU 距离—多普勒反馈运行物理参考模式：

```powershell
& 'C:\Users\Administrator\AppData\Local\Python\pythoncore-3.14-64\python.exe' `
  scripts\train_blind_search_mappo.py `
  --feedback-mode physical `
  --physics-device cuda `
  --device cuda `
  --scenes 1
```

其中 `--physics-device` 控制物理张量计算设备，`--device` 控制 Actor、Critic 和 PPO 更新设备。`auto` 会优先选择 CUDA。物理模式默认读取：

- `configs/blind_search/reference_20mhz_v1.json`
- `configs/blind_search/reward_observable_v2.json`
- `Main_20260727_range_only_20MHz_reference_package/codebook_generation/单天线方向图原始数据.xlsx`
- `outputs/blind_search/mappo_physical_observable_v2_hybrid_credit/checkpoints/latest.pt`

物理模式使用检测、测得 SINR、IoT 和扫描历史学习，但当前权重只能用于首轮算法验证，不能据此报告策略优于基线。

信用分配版本使用 20 头 Critic，旧的单标量 Critic 断点不能续训；新目录用于明确隔离两种网络和训练语义。

固定少目标首窗口过拟合：

```powershell
py -3.14 scripts\overfit_blind_search_mappo.py `
  --feedback-mode physical `
  --physics-device cuda `
  --device cuda `
  --iterations 64 `
  --initial-targets 8
```

该入口同时报告 MAPPO 正式执行策略、argmax 诊断以及三种基线。正式执行策略使用自己的 Torch 随机流按 Actor 概率采样，不改变训练器的全局随机状态；相同 seed 可重放同一动作序列。

未饱和早期发现与信用权重消融示例：

```powershell
py -3.14 scripts\overfit_blind_search_mappo.py `
  --feedback-mode physical `
  --physics-device cuda `
  --device cuda `
  --scene-seed 20260731 `
  --test-seed 20260732 `
  --initial-targets 32 `
  --evaluation-slots 16 `
  --iterations 12 `
  --local-advantage-weight 1.0 `
  --team-advantage-weight 0.0
```

多 seed 批量信用权重消融：

```powershell
py -3.14 scripts\run_blind_search_credit_ablation.py `
  --feedback-mode physical `
  --physics-device cuda `
  --device cuda `
  --scene-seeds 20260731,20260733 `
  --credit-weights 0:1,0.5:0.5,1:0 `
  --iterations 8 `
  --evaluation-slots 16 `
  --initial-targets 32 `
  --output-json outputs\blind_search\credit_ablation\multiseed_2x3_iter8.json
```

## 2. 独立评价器与公平基线

新增：

- `src/rl/blind_search_evaluation.py`
- `src/rl/blind_search_baselines.py`
- `scripts/evaluate_blind_search_baselines.py`
- `tests/test_blind_search_evaluation.py`
- `tests/test_blind_search_baselines.py`
- `tests/test_evaluate_blind_search_baselines_cli.py`

评价器与 MAPPO 奖励实现完全分离，当前统计：

- 全网使用波束数和 149 波束联合覆盖率；
- 紧邻重复扫描率；
- 最大单波束占比和动作熵；
- 总检测次数、每周期新检测数和产生检测的扫描比例；
- 已检测扫描的测量 SINR 5% 分位和平均值；
- IoT50 和 IoT95；
- 目标级真实 SINR 最小值、5% 分位和平均值；
- 目标级检测事件率和扫描周期发现率；
- 动态空间责任区切换次数。

目标级指标通过名称明确的 `privileged_evaluation_record()` 获取，只允许离线审计。记录包括当前负责基站、真实后处理 SINR 和采样检测事件；它不进入 Actor 观测、公共 `info`、奖励输入或动作 mask。

已实现三种不使用目标真值的公平基线：

1. `random-without-replacement`：每站独立随机排列，一轮内尽量不重复；
2. `sequential-round-robin`：所有站同步顺序轮询；
3. `staggered-round-robin`：不同基站以固定偏移错位轮询。

配对评价命令：

```powershell
py -3.14 scripts\evaluate_blind_search_baselines.py `
  --feedback-mode physical `
  --physics-device cuda `
  --slots 64 `
  --initial-targets 8 `
  --seed 20260731
```

三个策略分别创建新环境，但使用同一个 scene seed，因此重放相同的初始目标、运动、慢变硬件、相位噪声和检测随机流。动作不同导致的物理响应变化属于策略效果。

## 3. 阶段 A1 无先验环境骨架

新增独立模块：

- `src/rl/blind_search_environment.py`
- `tests/test_blind_search_environment.py`

没有修改下列有位置先验基线文件。

已实现：

- 19 站、1200 m 六边形拓扑；
- 26 GHz、20 MHz、\(32H\times16V\) 阵列配置；
- 从 MATLAB `beam_codebook_filtered.mat` 的 `keep` 变量转录并转换为零基索引的 149 个工作波束；
- 32 脉冲、625 us PRI 和 20 ms 时隙；
- 64 时隙非终止采样窗口和 512 时隙连续场景；
- 目标以平面恒速模型跨窗口连续运动；
- 目标离开有效责任区后的开放边界补充和唯一身份更新；
- 根据当前位置、工作扇区候选和最近距离计算隐藏的动态空间责任归属；
- 901 维 Actor 观测：系统先验、窗口进度、上一动作、IoT，以及 149 波束的本周期已扫描掩码、扫描新鲜度、本时隙检测数、新发现数、已检测回波平均/最大测量 SINR；
- 149 个波束全部可选的无真值动作 mask；
- 本周期已扫描掩码每 64 时隙清零，新鲜度和扫描记忆跨窗口保留；
- 默认不硬性禁止重复；可配置为只屏蔽上一时隙的同一波束，选择其他波束后立即恢复；
- `ScanFeedback` 有限测量反馈接口；
- 独立的 `privileged_state()` 集中训练特权状态接口，目标位置、速度、身份和负责基站不进入 Actor 观测或公共 `info`；
- 窗口边界保留目标状态、扫描记忆和硬件配置标识；只有第 512 时隙终止并要求显式 `reset()`。

环境保存硬件配置样本标识；启用物理反馈时，该标识用于按 scene 采样并固定逐阵元/通道慢变误差，同时初始化跨时隙连续的维纳相位过程。

## 4. 有位置先验代码基线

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

## 5. 已保存的 Git 基线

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

## 6. 无先验方案权威规格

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

- 无目标单元虚警指标、多场景配对胜率和奖励权重消融；
- 训练后 MAPPO 策略的统一配对评价适配器；
- 使用训练特权物理信息的固定维度 Critic 编码器；
- 训练、验证、测试的分层随机种子管理。

## 7. MATLAB 物理参考包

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

## 8. 阶段 A1 显式假设

以下参数在主规格中尚未闭合。本阶段通过带 `assumed_` 前缀的配置字段显式暴露，不能视为最终物理参数：

- 目标高度固定为 125 m；
- 水平速度在 2–20 m/s 均匀采样，场景内保持恒速，不含加速度和转弯；
- 初始目标相对抽样基站的距离为 150–1000 m，方位在工作扇区中心的正负 45 度内；
- 工作扇区中心暂取全局 0 度、宽度 120 度；
- 空间责任候选的暂定最大三维距离为 2400 m；
- 开放边界补充目标暂从最外侧正 x 方向基站的扇区前沿进入，速度指向网络中心。

阶段 A2 开始前需要确认或通过新的 ADR 修订这些假设，尤其是有效监视区外边界、进入分布、高度和运动模型。

## 9. 验证结果

2026-07-31 使用 Python 3.14.5 验证：

```text
python -m unittest discover -s tests -v
Ran 92 tests
OK
```

其中包括无先验环境、MAPPO 与逐站信用分配、可观测奖励、固定窗口过拟合、独立评价、公平基线、物理配置、A2 物理模型、命令行和旧有位置先验基线回归测试。

- 149 个 DFT 波束的索引、单位范数和恒模约束；
- 实测方向图的 Excel 重建、方位周期性和双线性插值；
- 单元与阵列绝对复合增益；
- 单基地回波的 \(R^{-4}\) 关系；
- 检测概率与 SciPy 非中心卡方参考值一致；
- 极高 SINR 下检测概率稳定饱和到 1。
- 场景硬件误差的固定性、独立性和可复现性；
- Tx/Rx 复方向图约定和逐路径当前动作快速计算；
- 维纳相位噪声零方差退化、跨时隙演化和频谱能量守恒；
- LFM 主峰、脉宽支持、多普勒栅格和维纳泄漏索引；
- 自干扰、直达波、双基地、相位噪声和热噪声分解；
- 物理反馈到 Actor 有限观测的信息隔离；
- 64 时隙周期内新发现去重和跨周期重新计数。
- MATLAB—Python 理想/硬件复方向图、LFM、维纳核和完整功率分解黄金值。

MAPPO 测试覆盖：

- 非终止窗口的 Critic 价值自举；
- 真正场景终止时关闭自举；
- 两个连续窗口之间不重置场景；
- PPO 更新实际改变共享 Actor 参数；
- 未扫描波束奖励高于紧邻重复扫描；
- 一个场景恰好执行 8 次更新；
- 场景边界断点保存和恢复；
- 注入环境的有限物理反馈进入 rollout；
- 不同反馈模式的断点不能混用；
- 动作后测量产生奖励并记录分量；
- 奖励权重不同的断点不能混用。

奖励测试覆盖：

- 新检测的本站归因和团队平均广播；
- 多目标新检测的有界尺度；
- 弱测量 SINR 效用随质量提高并在上限饱和；
- IoT 低于免罚值不惩罚、超过后线性增加并封顶；
- 首次扫描不罚、8 时隙内重访轻罚、超过窗口不罚、紧邻同波束额外明显惩罚；
- 显式奖励配置的实验状态和假设说明。

环境测试覆盖：

- 149 波束和核心时间/物理配置；
- 目标连续运动；
- 动态唯一空间责任；
- 开放边界目标补充；
- 隐藏目标真值不改变 Actor 观测和动作 mask；
- 有限扫描反馈只写入已扫描波束；
- 64 时隙截断不重置；
- 512 时隙才终止并重采场景。

默认 608 目标、19 站协调轮询的 512 时隙短程运行结果：

```text
slots=512 windows=8 truncations=7 terminated=True
targets=608 unique_ids=608 unassigned=0
observation_shape=(19, 901) finite=True mask_actions=149
elapsed_s=0.600 slots_per_s=853.3
```

该速度只代表 A1 运动/状态骨架，不包含阶段 A2 的阵列、干扰、距离-多普勒和概率检测计算。

默认 608 目标、128 隐藏维度、每窗口 2 个 PPO epoch 的 CPU 冒烟训练完成一个 512 时隙场景耗时约 3.9 秒。

本机 GPU 环境已经验证：

```text
torch=2.12.0+cu130
cuda_runtime=13.0
cuda_available=True
device=NVIDIA GeForce RTX 5060 Ti
```

CPU/GPU 实测：

| 配置 | CPU | GPU | GPU 相对速度 |
|---|---:|---:|---:|
| 默认网络，1 scene | 3.94 s | 4.81 s | 0.82× |
| 默认网络，5 scenes | 8.86 s | 10.28 s | 0.86× |
| 512 隐藏维度、8 PPO epoch，1 scene | 6.72 s | 5.07 s | 1.33× |

当前小网络的逐时隙推理批量较小，CUDA 初始化和 CPU/GPU 数据传输开销超过矩阵计算收益；网络和 PPO 计算增大后 GPU 开始更快。阶段 A2 的物理模型应使用 Torch 批量张量并尽量常驻 GPU，避免每时隙在 NumPy 和 CUDA 之间往返复制。

A2 最小物理切片使用 608 个目标完成 CPU/CUDA 数值对照：

```text
signal_cpu_gpu_close=True
pd_cpu_gpu_max_abs=9.09e-07
```

在 4096 个查询方向、每方向 149 波束、重复 20 次的复合方向图短程测试中：

| 设备 | 用时 |
|---|---:|
| CPU | 0.4501 s |
| RTX 5060 Ti CUDA | 0.0267 s |

该批量矩阵计算中 GPU 约快 16.9 倍。后续应把方向图、干扰和距离-多普勒张量常驻 CUDA；Excel 仅在模型初始化时读取。

完整 A2 物理反馈使用 MATLAB 参考假设
`Pt=1 W`、`RCS=0.01 m²`、`2 us`、`256` 快时间采样和参考噪声预算，在 RTX 5060 Ti 上完成 19 站、608 目标单时隙短程运行：

```text
首次时隙约 0.65 s
预热后约 0.15–0.17 s/slot
峰值显存约 256 MB
observation finite=True
```

CPU/CUDA 小型确定性场景的信号、五类分母功率、SINR 和 IoT 在 `rtol=3e-3` 内一致。当前精确物理模式估计每个 512 时隙场景约需 80–90 秒，后续仍需性能预算和训练并行化；不能把该 MATLAB 参考假设当作正式参数。

物理配置接入 MAPPO 后，使用 RTX 5060 Ti、8 个目标、32 隐藏维度和 1 个 PPO epoch 完成一次真实 64 时隙窗口短跑：

```text
profile=reference-20MHz-v1
slots=64 scene_slot=64
terminated=False truncated=True
bootstrap_finite=True observations_finite=True
collect_seconds=6.713
total_with_update_seconds=6.922
update_count=1
```

该结果确认窗口末端没有重置场景，并使用有限的 \(V(s_{64})\) 自举。少目标短跑只验证数据链，不代表 608 目标训练吞吐或策略质量。

接入 `observable-reward-v1` 后，使用相同 GPU 和 8 目标再次完成一个真实窗口：

```text
observation_dim=901 slots=64
terminated=False truncated=True bootstrap_finite=True
collect_seconds=6.443 total_seconds=6.626
mean_team_reward=0.012146
local_new_detection=0.006579
local_weak_measurement=0.015132
local_iot_penalty=-0.002224
local_short_repeat_penalty=-0.006806
local_immediate_repeat_penalty=-0.001850
team_new_detection=0.001316
```

六个分量均为有限值且真实物理短跑中出现了非零检测信号。该结果只证明奖励链可运行，不证明权重平衡或策略已学会扫描。

按奖励尺度审查结果新增 `observable-reward-v2`：

- `team_new_detection_weight` 从 0.2 调为 0，避免当前团队 advantage 下重复计分；
- `weak_measurement_weight` 从 0.2 调为 0.02；
- 弱测量 SINR 线性区间由 -10～0 dB 暂调为 5～15 dB；
- `short_repeat_penalty_weight` 从 0.05 调为 0.03，并限定最近 8 时隙；
- `immediate_repeat_penalty_weight` 从 0.25 调为 0.20；
- 新检测数量使用有界变换，避免 608 目标场景中的密度放大。

相同 GPU、8 目标、64 时隙的 v2 尺度短跑：

```text
reward_profile=observable-reward-v2
mean_team_reward=0.000142
local_new_detection=0.003830
local_weak_measurement=0.001374
local_iot_penalty=-0.002224
local_short_repeat_penalty=-0.001358
local_immediate_repeat_penalty=-0.001480
team_new_detection=0.000000
bootstrap_finite=True rewards_finite=True
```

v2 中新检测重新成为主要正奖励，弱测量不再压过新检测。总奖励接近零说明各项初步平衡，但是否可学习仍必须由固定场景过拟合验证。

接入逐站/团队混合信用分配后，使用相同 GPU、8 个目标、32 隐藏维度完成一个完整 512 时隙连续场景：

```text
device=cuda physics_device=cuda
credit_local_weight=0.5 credit_team_weight=0.5
windows=8 updates=8
window_1: critic_loss=0.0241 local_critic=0.0415 team_critic=0.0067
window_8: critic_loss=0.0194 local_critic=0.0316 team_critic=0.0071
all_windows_finite=True
```

该短跑确认 19 路局部 return、团队 return、混合 Actor advantage、两个 Critic 损失和场景边界断点均可在 CUDA 上连续运行。它只验证数值和数据链，不代表已解决反事实信用分配，也不证明策略性能提升。

固定 scene seed `20260731`、8 个目标的首窗口过拟合实验结果：

| 策略/阶段 | 联合覆盖率 | 紧邻重复率 | 新发现 | 周期发现率 | IoT95 |
|---|---:|---:|---:|---:|---:|
| 训练前 MAPPO argmax 诊断 | 0.0940 | 0.9616 | 2 | 0.2500 | 19.731 dB |
| 训练前 MAPPO 执行策略 | 1.0000 | 0.0067 | 6 | 0.7500 | 6.050 dB |
| 训练 12 次后 MAPPO argmax 诊断 | 0.0604 | 0.9457 | 4 | 0.5000 | 13.919 dB |
| 训练 12 次后 MAPPO 执行策略 | 1.0000 | 0.0058 | 7 | 0.8750 | 6.822 dB |
| 训练 64 次后 MAPPO argmax 诊断 | 0.0872 | 0.9332 | 6 | 0.7500 | 7.058 dB |
| 随机无放回 | 1.0000 | 0.0000 | 8 | 1.0000 | 8.041 dB |

12 次训练后，MAPPO 执行策略的新发现从 6 增到 7，证明奖励和信用信号能改变有用行为。但当前实验仍不能判定过拟合成功：随机无放回在 8 目标场景已经达到 8/8，缺少检测率提升空间。

动作塌缩诊断确认，训练前 Actor 的平均策略熵为 4.9994，接近理论均匀分布的 \(\ln(149)=5.0039\)，top-1 概率仅 0.00823、top-1/2 差仅 0.000210。argmax 把微小 logit 差异放大为固定动作，逐站平均只使用 1.95 个波束、重复率 0.9616；同一 Actor 按概率采样时逐站平均使用 51.32 个波束、重复率仅 0.0067。12 次训练后执行策略仍保持 51.26 个逐站唯一波束，发现率提高到 0.875。

仅开启“屏蔽上一时隙相同波束”可把紧邻重复率降为零，但会形成 A-B-A-B 循环，两步重复率仍为 0.9711，因此不把它作为塌缩修复。根因是高熵随机策略被错误地用 argmax 当作分类器执行，而不是连续重复惩罚权重太小。MAPPO 正式执行和主评价现统一采用可复现概率采样；argmax 结果只用于监测策略集中度。

为避免完整 64 时隙内随机无放回基线饱和，保持训练窗口仍为 64 时隙，只把独立评价指标改为“前 16 时隙已经发现的目标比例”。这与奖励折扣鼓励早发现的方向一致，不改变连续场景、采样窗口或 GAE 语义。32 目标下：

- 训练 seed `20260731` 的随机无放回前 16 时隙发现率为 20/32，即 0.625；
- 独立测试 seed `20260732` 为 22/32，即 0.6875；
- 两者均有明确提升空间，而完整 64 时隙随机基线为 32/32。

固定相同初始化、物理随机流和 12 次更新，只改变局部/团队 advantage 权重：

| 局部/团队权重 | 训练 seed 训练前→训练后 | 独立测试训练前→训练后 | 训练 reward 首→末 |
|---|---:|---:|---:|
| 0.0 / 1.0 | 18→18 | 24→23 | 0.013997→0.013267 |
| 0.5 / 0.5 | 18→19 | 24→24 | 0.013997→0.013958 |
| 1.0 / 0.0 | 18→20 | 24→24 | 0.013997→0.014621 |

该单 seed 结果显示纯局部 advantage 的固定场景学习增量最好，纯团队 advantage 还导致独立测试退化；这支持保留逐站信用分配。但独立测试没有出现训练后增量，而且训练前 MAPPO 已是 24/32，高于该 seed 随机无放回的 22/32，因此目前只能比较“训练增量”，不能声称训练后的策略泛化超过基线。默认 0.5/0.5 暂不修改，等待多 seed 配对复验。

随后使用训练 seeds `20260731, 20260733`、对应独立测试 seeds `20260732, 20260734`、每组 8 次更新完成 2×3 批量物理消融：

| 局部/团队 | 平均训练增量 | 平均测试增量 | 测试-随机 | 测试改善胜率 | 超过随机胜率 |
|---|---:|---:|---:|---:|---:|
| 0.0 / 1.0 | 0.0 | 0.0 | -1.0 | 0.50 | 0.50 |
| 0.5 / 0.5 | +1.0 | 0.0 | -1.0 | 0.50 | 0.00 |
| 1.0 / 0.0 | +0.5 | +1.0 | 0.0 | 0.50 | 0.50 |

纯局部 advantage 的平均独立测试增量最好，混合权重的训练场景增量最好，说明 0.5/0.5 可能更容易拟合固定训练场景。三种配置的测试改善胜率都只有 50%，纯局部也尚未形成稳定优势。当前不修改正式默认权重，也不进入熵系数消融；应先增加 seed 数和更新次数，避免把短训练随机波动误判为超参数规律。原始 JSON 位于 `outputs/blind_search/credit_ablation/multiseed_2x3_iter8.json`。

使用 scene seed `20260731`、8 个目标和 64 时隙完成三种基线的 RTX 5060 Ti 物理配对短跑：

| 基线 | 联合覆盖率 | 重复率 | 新发现 | 周期发现率 | 目标 SINR 5% 分位 | IoT95 |
|---|---:|---:|---:|---:|---:|---:|
| 随机无放回 | 1.0000 | 0.0000 | 8 | 1.0000 | -31.571 dB | 8.041 dB |
| 同步顺序轮询 | 0.4295 | 0.0000 | 5 | 0.6250 | -34.091 dB | 7.824 dB |
| 基站错位轮询 | 1.0000 | 0.0000 | 6 | 0.7500 | -30.097 dB | 6.433 dB |

这只是单 seed、少目标的评价链验证。随机无放回在该场景发现 8/8，不代表它在 608 目标、多场景统计上必然最好。

### COMA 风格反事实信用分配

现有逐站/团队混合 advantage 保留为默认基线，并新增可选参数
`counterfactual_advantage_weight`（记为 `β`，默认 `0`）。启用后，Actor 使用：

```text
A_actor = (1 - β_effective) * A_local_team + β_effective * A_counterfactual
```

默认调度为前 8 次更新预热、随后 16 次更新线性升权至目标 `β=0.5`。预热期
动作条件 Critic 正常学习，但 `β_effective=0`，不影响 Actor；第 9 次更新从
`0.03125` 开始，第 24 次更新达到 `0.5`。

动作条件集中 Critic 一次输出 `[时间, 19站, 149动作]` 的团队 Q 值。对第 i 站
估值时只编码其他 18 站的已选动作，不输入第 i 站自己的实际动作；反事实基线
固定其他站动作，并对第 i 站 149 个候选波束按行为策略概率加权。该 Critic 只读
rollout 中的联合 Actor 可见观测和联合动作，不读取目标真实位置、目标编号、真实
SINR 或动态责任归属，Actor 的 901 维观测和 149 维动作接口没有改变。

工程保护包括：

- Q 输出层零初始化，首个窗口的反事实信用为零，避免随机 Q 值污染 Actor；
- 初始化动作条件 Critic 后恢复 Torch/CUDA 随机状态，使相同 seed 的基线与反事实实验具有相同初始 Actor、场景和首窗口采样动作；
- `β=0` 时不创建新 Critic、不消耗额外初始化随机数，并兼容已有 v4 基线断点；
- 启用后，动作条件 Critic、优化器、权重、动作嵌入维度和输出形状均写入断点；
- 日志新增 `counterfactual_critic_loss`、`counterfactual_advantage_mean/std`、目标权重和当前 `effective_counterfactual_weight`；
- 新增 `configs/blind_search/training_debug_32_counterfactual_v1.json` 和 VS Code
  “盲扫训练：32目标反事实信用（2场景）”入口，原调试配置保持 `β=0`。
- VS Code 另提供“32目标纯MAPPO”新实验和继续训练入口，显式使用局部权重 `0`、团队权重 `1`、反事实权重 `0`。

测试驱动验证覆盖反事实公式、单站自身动作隔离、中性初始化、配置范围、完整 PPO
更新、预热/线性升权、`β=0` 回退、旧基线断点兼容和反事实断点恢复。完整测试结果：

```text
Ran 114 tests in 26.708s
OK
```

RTX 5060 Ti 上完成 4 目标、物理反馈、目标 `β=0.5`、隐藏维 32、每窗口 1 个
PPO epoch 的三场景短跑。第一场景 8 个窗口的有效 β 全为 `0`；第二场景从
`0.03125` 逐窗升至 `0.25`；从断点恢复第三场景后继续从 `0.28125` 升至
`0.5`。共 1536 时隙、24 次更新，所有窗口损失有限，场景边界断点保存与恢复
成功。该结果只证明调度、CUDA 和断点链可运行，不证明训练效果优于 `β=0`。

启用调度前生成的实验性反事实断点不应直接按新配置续训，因为信用更新语义已经
改变；应使用新实验名重新开始。`β=0` 的原方案和纯 MAPPO v4 断点保持兼容。

### 可持续训练 MVP

现已提供两套显式训练任务配置：

- `configs/blind_search/training_debug_32_v1.json`：32 目标、2 个场景、每场景验证，供链路调试；
- `configs/blind_search/training_debug_32_counterfactual_v1.json`：同规模但启用 `β=0.5`，只用于反事实信用实验；
- `configs/blind_search/training_formal_608_v1.json`：608 目标、100 个场景、每 5 个场景验证，作为长程实验候选配置。

训练入口会逐窗口写入 JSONL，场景边界保存 `latest.pt`，使用不参与训练的
seed 运行独立验证，并在验证分数严格提高时保存 `best.pt`。JSONL 同时记录训练
配置、8 个窗口的损失和奖励分量、验证报告及断点事件。独立验证允许读取目标级
特权信息计算离线指标，但 Actor 的输入和动作 mask 不读取这些信息。

断点格式升级为 v4，记录除运行设备以外的完整 MAPPO 超参数。恢复时允许在 CPU
和 CUDA 之间迁移，但会拒绝学习率、熵系数、网络宽度、PPO epoch、信用权重或
奖励配置悄悄变化。v3 及更旧的无先验训练断点不能直接由新入口恢复；旧版
有位置先验代码和 `prior-informed-mappo-v1` 标签不受影响。

RTX 5060 Ti 上使用 32 目标调试配置完成两个连续物理场景，其中第二个场景由
断点恢复后继续：

```text
scene 1: windows=8, updates=8, validation=0.6406
resume: completed_scenes=1, update_count=8
scene 2: windows=8, total_updates=16, validation=0.6406
latest_checkpoint=True, best_checkpoint=True
```

两次验证均使用独立 seeds `20261731, 20261732` 和前 16 时隙指标。验证分数持平，
因此第二场景没有覆盖第一场景的最佳模型。这只证明训练、恢复、评价和模型选择
链路可运行，不表示策略性能已经提升。

训练诊断入口现已补齐：

- 新实验发现 `metrics.jsonl`、`latest.pt` 或 `best.pt` 已存在时立即拒绝启动，防止同名实验覆盖和日志混写；
- `--resume` 指向不存在的断点时立即报错，防止把续训误变成新训练；
- 新训练在更新前记录 `scene=0` 初始策略验证；
- 每次验证都在完全相同的 seed 和时隙数上配对运行随机无放回基线，并记录 `baseline_score` 与 `score_delta`；
- `scripts/analyze_blind_search_training.py` 生成四联训练图 `training_dashboard.png` 和摘要 `training_summary.json`；
- VS Code 运行菜单新增“盲扫结果：生成并打开训练图”。

对 `vscode_debug_run_01` 的日志审计发现它包含两个非恢复的新实验：2 条
`run_start`、32 个窗口和 4 次验证。两次都是相同 seed 的确定性重跑，不能解释为
连续 4 场景训练。分析器会对此明确报警。用相同验证 seeds 重新配对随机无放回
基线后，当前 MAPPO 平均分数为 `0.640625`，随机基线为 `0.625`；每个 seed 的
胜负方向相反，差值不足以证明策略已经稳定超过随机扫描。

新版诊断链使用 8 目标、1 场景 CUDA 物理短跑完成端到端验证：训练前与训练后均
记录 MAPPO `0.5000`、随机基线 `0.5000`、差值 `0.0000`，8 个训练窗口、断点、
PNG 图和 JSON 摘要均成功生成。该少目标、4 时隙评价只验证工具链，不评价策略质量。

### 三模式八场景一键配对比较

新增：

- `scripts/run_blind_search_three_mode_comparison.py`；
- `src/rl/blind_search_mode_comparison.py`；
- `tests/test_blind_search_mode_comparison.py`；
- VS Code 入口“盲扫对比：三模式各8场景并生成图”。

默认在单张 GPU 上顺序运行，避免三组训练同时争抢显存：

| 模式 | 局部 advantage | 团队 advantage | 目标反事实 β |
|---|---:|---:|---:|
| 纯 MAPPO | 0 | 1 | 0 |
| 原混合方案 | 0.5 | 0.5 | 0 |
| 渐进反事实方案 | 0.5 | 0.5 | 0.5 |

三组显式共享 8 个场景、训练 seed `20260731`、5 个验证 seeds、32 个目标、网络
宽度、PPO epoch、minibatch、物理配置和评价时隙，只改变信用分配。训练前还会
拒绝覆盖已有同名目录。每组分别保存日志、`latest.pt` 和 `best.pt`，根目录保存
`comparison_manifest.json`、`three_mode_comparison.png` 与
`three_mode_comparison_summary.json`。

六联图同时显示：早期发现率、相对随机无放回增量、IoT95、连续重复扫描率、联合
波束覆盖率和策略熵。摘要按最后 3 次验证相对随机基线的平均增量排序，再用发现率
和 IoT95 打破平局；这是透明的单指标优先排序，不虚构跨单位综合分。分析器会验证
三组训练 seed、验证 seeds、评价场景和随机基线曲线完全一致，否则拒绝排名。

三模式正式对比入口现改为 608 个初始目标和 64 时隙独立验证。608 个目标在场景
创建时按 19 个空间责任区严格均衡为每区 32 个；目标随后继续运动，当前负责基站
仍由位置动态计算，不形成永久绑定。少于或不能整除 19 的目标配置也按各区配额差
不超过 1 的方式生成。

VS Code 另提供“盲扫对比：三模式各4场景短训并生成图”入口，用于先以相同的
608 目标、64 时隙验证、训练 seed 和验证 seeds 快速检查三模式趋势；原 8 场景
入口继续保留。4 场景指每种模式各训练 4 个场景，总计运行 12 个训练场景。

评价器新增前 16 时隙发现率、64 时隙窗口末发现率、逐时隙累计发现曲线和归一化
发现 AUC。新的三模式九联图同时保留扫描覆盖、连续重复和策略熵诊断，并使用目标
级有效 IoT95，避免无负责目标基站的零占位污染高分位。排名优先采用最后 3 次验证
的发现 AUC 相对随机无放回基线增量；AUC 同时反映发现速度和窗口末覆盖，最终发现
率不再是唯一比较依据。

TDD 回归和短程验证结果：120 项测试通过；608 目标固定 seed 初始化得到 19 个责任
区各 32 个目标；CUDA 物理反馈 4 时隙短跑得到有限的累计发现曲线、AUC 和目标级
IoT95，确认新指标不再被空基站零占位固定为 0 dB。

使用 smoke、CPU、每组 1 场景和 1 个验证 seed 完成快速端到端验证：三组训练、
独立验证、断点、清单、JSON 摘要和 PNG 均成功生成，图片已经目视检查。正式的
物理反馈 3×8 场景实验尚未启动，不能根据该 smoke 结果判断三种模式优劣。

完整回归：

```text
Ran 118 tests in 27.422s
OK
```

## 10. 当前风险

1. **信息泄漏**：旧 `StateEncoder` 和 `get_action_mask()` 直接使用目标真值，不能在新环境中复用。
2. **模型混淆**：README 中的 128 波束描述仅适用于旧基线。
3. **计算成本**：19 站、608 目标、149 波束、距离-多普勒泄漏和动态目标可能无法直接在每个训练时隙完整重算。
4. **奖励权重未定**：v2 修正了明显尺度问题，但权重、SINR 分段点和 IoT 分段点尚未过拟合或消融确认。
5. **物理参数未闭合**：发射功率、RCS、噪声系数和目标运动分布尚未最终确认。
6. **评价闭环未完成**：训练验证已自动配对随机无放回基线，但多场景置信区间、首次发现时间和无目标单元虚警仍未实现。
7. **边界模型暂定**：A1 的扇区距离和入场边界是可配置假设，不可直接用于正式物理实验。
8. **反馈模式选择**：环境默认反馈仍为快速流程反馈；正式入口应使用显式 physical 训练配置，避免把 smoke 结果误当物理实验。
9. **实验奖励不代表性能**：`observable-reward-v2` 尚未完成过拟合和消融，不能据此报告检测率、SINR 或 IoT 改善。
10. **反事实信用尚未证明有效**：COMA 风格动作条件 Critic 已接入并通过短跑，但 Q 估计可能增加方差；尚无多 seed 配对证据证明它优于当前逐站/团队混合 advantage。
11. **小网络 GPU 利用率低**：CUDA 已启用，但当前冒烟配置在 GPU 上比 CPU 慢；不能把安装 CUDA 等同于训练必然加速。
12. **argmax 不代表执行策略**：高熵扫描策略使用 argmax 会人为制造动作塌缩；正式报告必须使用可复现概率采样，同时保留 argmax、策略熵和 top-1 集中度作为诊断。
13. **完整窗口基线可能饱和**：低目标数下完整 64 时隙随机无放回发现率很高；三模式正式对比现同时记录前 16 时隙、窗口末发现率和累计发现 AUC，仍需在 608 目标多 seed 实验中确认区分度。
14. **信用消融样本不足**：2 对 seed 下纯局部 advantage 的平均测试增量为正，但测试改善胜率仅 50%；当前为尽快获得可训练版本而冻结 0.5/0.5，不能把它解释为已确认最优。
15. **验证指标仍待统计确认**：32 目标旧调试日志只含前 16 时隙周期发现率；新的 608 目标三模式对比使用 64 时隙累计发现 AUC 排名，但启动长程训练前仍需确认其跨训练 seed 方差和饱和程度。
16. **三模式对比仍是单训练 seed**：一键接口中的 5 个验证 seeds 能降低评价噪声，但三种网络都只训练一次；8 场景排名只能用于初筛，不能替代多训练 seed 置信区间。

## 11. 下一步

当前优先目标改为尽快积累可分析的训练曲线：

1. 先通过 VS Code 一键入口完成纯 MAPPO、原混合和渐进反事实各 8 场景的正式物理配对初筛，检查六联图、清单和公平性字段；
2. 在少量 608 目标场景上测量单场景耗时、显存和验证指标饱和程度，再决定长程训练预算；
3. 初筛后把表现较好的模式扩展到至少 5 个训练 seed、每组 10～20 场景；只有反事实方案稳定优于 `β=0` 后，才扩展 `β=0.25/1.0`；
4. 后续性能目标记录为并行环境、混合精度、`torch.compile`、物理张量缓存与 CUDA 批处理优化；
5. 后续模型目标记录为注意力式集中 Critic、无目标单元虚警/CFAR 和更稳健的首次发现时间指标；
6. 继续确认 EIRP、RCS、噪声、窗函数和目标运动分布，确认前不把实验配置写成正式结论。

阶段 A2 的新计算应优先采用 Torch 向量化接口，使 19 站、149 波束和目标批次能够在 CUDA 上成批计算；保留 CPU 后端用于确定性单元测试和数值对照。

新对话开始语建议：

> 请读取 `CONTEXT.md`、`docs/CURRENT_STATE.md`、`docs/environment/BLIND_SEARCH_SPEC.md` 和 `docs/adr/`，检查 32 目标调试训练的 JSONL 曲线，然后运行少量 608 目标场景做吞吐与指标难度验证；先不要扩大超参数消融。
