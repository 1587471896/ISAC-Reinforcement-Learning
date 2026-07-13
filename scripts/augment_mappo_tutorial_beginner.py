from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "docs" / "Python与MAPPO代码学习手册.docx"


def font(run, name="Microsoft YaHei", size=10.5, bold=False, color="111111"):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    for key in ("eastAsia", "ascii", "hAnsi"):
        rpr.rFonts.set(qn(f"w:{key}"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def para(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.32
    font(p.add_run(text))


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.05
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F5F7F9")
    ppr.append(shd)
    run = p.add_run(text)
    font(run, "Consolas", 8.5, color="243447")


def heading(doc, text, level=2):
    doc.add_heading(text, level=level)


def add_appendices(doc):
    doc.add_page_break()
    heading(doc, "附录C  Python通用语法补课", 1)
    heading(doc, "C.1 缩进就是代码结构")
    para(doc, "Python不用大括号表示代码块，而是依靠缩进。冒号后的下一层通常缩进4个空格。for、if、def、class、with和try都会创建新的缩进层级。缩进不仅影响美观，还直接改变程序含义。")
    code(doc, "for timestep in range(16):\n    if done:\n        break\n    global_state = next_state\nprint('episode结束')")
    para(doc, "if属于for，break属于if，global_state更新也属于for；最后的print没有缩进，所以只在整个循环结束后执行一次。阅读时沿着左边缘观察哪些语句处在同一层，可以快速判断控制关系。")
    para(doc, "Tab和空格混用可能产生IndentationError。编辑Python时建议统一使用4个空格，并打开编辑器的缩进参考线。代码突然多缩进或少缩进一级，往往比拼写错误更难察觉。")

    heading(doc, "C.2 变量保存的是对象引用")
    para(doc, "Python变量更像贴在对象上的名字，而不是固定类型的盒子。a=10后a指向整数10；a=np.zeros(3)后，同一个名字又指向数组。阅读时需要追踪变量当前指向的对象类型。")
    code(doc, "a = [1, 2]\nb = a\nb.append(3)\nprint(a)  # [1, 2, 3]")
    para(doc, "b=a没有复制列表，只是让两个名字指向同一个对象。因此通过b修改列表，a也能看到变化。NumPy数组、字典和列表都是可变对象。环境返回历史状态时经常使用array.copy()，就是为了防止后续修改影响已经保存的轨迹。")
    para(doc, "在强化学习中，时间对齐非常重要。如果obs_list中保存的每个obs都只是同一个可变数组的引用，环境下一步修改数组后，过去所有obs可能一起变化。当前代码通过重新编码和stack避免了这种问题，但你以后自己写环境时必须警惕。")

    heading(doc, "C.3 import与模块")
    code(doc, "import numpy as np\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom typing import Dict")
    para(doc, "import把其他模块中的名称带入当前文件。as创建别名，所以np.stack实际是numpy.stack，nn.Linear实际是torch.nn.Linear。from typing import Dict只导入Dict这个名称。")
    para(doc, "项目内部的from ISAC19_mmWave_COMA_cooperative_scanning import StateEncoder表示MAPPO文件复用了另一个文件中的类。遇到不认识的类时，应跳转到定义，查看它真正返回什么，而不是只根据名字猜测。")

    heading(doc, "C.4 if、比较和布尔值")
    code(doc, "if deterministic:\n    actions = torch.argmax(probs, dim=-1)\nelse:\n    actions = dist.sample()")
    para(doc, "if根据True或False选择分支。==表示比较是否相等，=表示赋值；and要求两边都真，or要求至少一边真，not负责取反。训练与评估的动作选择差别就由deterministic这个布尔参数控制。")
    para(doc, "NumPy数组不能总是直接写if array，因为数组包含许多布尔值，Python不知道应当要求全部为真还是任意为真。需要明确使用np.all(array)或np.any(array)。")

    heading(doc, "C.5 f-string与数字格式")
    code(doc, "print(f'Episode {ep_idx + 1}/{self.episodes_per_round} - 奖励 {reward:.4f}')")
    para(doc, "字符串前的f表示格式化字符串。花括号内可以放Python表达式，:.4f表示按小数形式保留4位，:.2%会乘100并添加百分号，:.4e使用科学计数法。")
    para(doc, "日志不只是证明程序仍在运行。好的日志应帮助判断奖励由什么组成、发现率是否改善、动作是否坍缩，以及Critic是否稳定。长训练应降低打印频率，避免终端输出拖慢运行。")

    heading(doc, "C.6 异常与调试")
    code(doc, "try:\n    value = episode['rewards']\nexcept KeyError as error:\n    print('缺少字段:', error)\n    raise")
    para(doc, "异常表示程序不能按当前语句继续。初学阶段不要使用except Exception: pass把所有错误吞掉，否则训练可能悄悄丢失数据。打印必要上下文后重新raise，通常更容易定位。")
    para(doc, "KeyError通常检查字典键；IndexError检查索引范围；ValueError检查reshape、stack和概率；TypeError检查Tensor、ndarray和list是否混用；PyTorch RuntimeError通常优先检查shape、dtype和CPU/GPU设备。")

    doc.add_page_break()
    heading(doc, "附录D  PyTorch最小实验", 1)
    para(doc, "完整19站训练一次耗时较长，不适合学习单个语法。下面的小实验可以复制到practice.py单独运行，每次只验证一个概念。")
    heading(doc, "D.1 观察Linear的输入输出")
    code(doc, "import torch\nimport torch.nn as nn\nlayer = nn.Linear(4, 3)\nx = torch.tensor([[1.,2.,3.,4.], [4.,3.,2.,1.]])\ny = layer(x)\nprint(x.shape)             # [2,4]\nprint(y.shape)             # [2,3]\nprint(layer.weight.shape)  # [3,4]")
    para(doc, "batch中有2条样本，每条4个特征；Linear为每条样本输出3个数。把4和3换成441和256，就是Actor第一层的维度关系。weight第一维等于输出维，第二维等于输入维。")

    heading(doc, "D.2 观察Softmax与Categorical")
    code(doc, "logits = torch.tensor([[1.0, 2.0, 0.0]])\nprobs = torch.softmax(logits, dim=-1)\ndist = torch.distributions.Categorical(probs)\naction = dist.sample()\nprint(probs, probs.sum(dim=-1))\nprint(action, dist.log_prob(action), dist.entropy())")
    para(doc, "多运行几次action可能不同，因为sample负责探索；probs保持不变，因为输入和参数没有变化。换成argmax后，每次都会得到同一个最大概率动作。")

    heading(doc, "D.3 观察梯度与更新")
    code(doc, "layer = nn.Linear(1, 1)\noptimizer = torch.optim.SGD(layer.parameters(), lr=0.1)\nx = torch.tensor([[2.0]])\ntarget = torch.tensor([[4.0]])\noptimizer.zero_grad()\npred = layer(x)\nloss = (pred-target).pow(2).mean()\nloss.backward()\nprint(layer.weight.grad)\noptimizer.step()")
    para(doc, "这就是神经网络训练的最小闭环。MAPPO区别在于target不是人工标签4，而是由奖励、Critic、GAE和PPO目标构造；自动求导和优化器更新机制完全相同。")

    heading(doc, "D.4 观察reshape与优势复制")
    code(doc, "T, J, D = 2, 3, 4\nobs = torch.arange(T*J*D).reshape(T, J, D)\nactor_obs = obs.reshape(T*J, D)\nadv = torch.tensor([0.5, -0.2])\nactor_adv = torch.repeat_interleave(adv, J)\nprint(obs.shape, actor_obs.shape)\nprint(actor_adv)")
    para(doc, "玩具例子把[2,3,4]展平为[6,4]，对应真实代码把[16,19,441]变为[304,441]。每个时间步的全局优势复制给该时隙的所有智能体。")

    doc.add_page_break()
    heading(doc, "附录E  手算一次GAE与PPO", 1)
    heading(doc, "E.1 两时间步GAE")
    para(doc, "设奖励r=[1.0,2.0]，Critic预测V=[0.5,0.8]，最后一步done=1，gamma=0.9，lambda=0.95。GAE必须从最后一步向前计算。")
    code(doc, "t=1:\nnonterminal=0\ndelta_1=2.0-0.8=1.2\nA_1=1.2\n\nt=0:\nnonterminal=1\ndelta_0=1.0+0.9*0.8-0.5=1.22\nA_0=1.22+0.9*0.95*1.2=2.246")
    para(doc, "returns=advantages+values，所以return_0=2.746，return_1=2.0。Critic尝试让V(s_0)从0.5靠近2.746，让V(s_1)从0.8靠近2.0。Actor则根据优势正负改变动作概率。")

    heading(doc, "E.2 PPO概率比率")
    para(doc, "假设某动作采样时旧概率为0.20，更新后新概率为0.26，则ratio=1.30。clip_eps=0.2时，允许范围大约是[0.8,1.2]。")
    code(doc, "old_prob=0.20\nnew_prob=0.26\nratio=new_prob/old_prob  # 1.30\nclipped_ratio=1.20")
    para(doc, "若优势为+2，未裁剪目标是2.60，裁剪目标是2.40，PPO选择更保守的结果。网络可以提高好动作概率，但不能用一批旧数据把策略推得过远。")
    para(doc, "优势为负时符号会改变，min操作的方向看起来更绕。初学阶段先掌握目的：PPO允许策略改善，同时限制一次更新幅度；等你能熟练跟踪ratio和advantage后再推导完整分段情况。")

    heading(doc, "E.3 公式正确为什么仍可能学不好")
    para(doc, "算法公式实现正确不代表任务一定训练成功。奖励可能没有表达发现率，观测可能缺少必要信息，动作空间可能过大，Critic可能不准确，训练样本也可能不足。强化学习调试必须同时检查算法、环境和任务定义。")
    para(doc, "对当前19站场景，建议按顺序检查：目标是否按服务基站生成；发现是否只由服务基站判断；奖励是否兼顾发现率和弱目标；Actor是否重复少数波束；验证种子是否固定；MAPPO和Round-Robin是否面对相同目标。")
    para(doc, "学习公式时允许分三遍：第一遍只理解方向，第二遍配合数字手算，第三遍回到代码逐行对应。强化学习概念需要反复往返，不是看一遍就应该全部记住。")


def main():
    doc = Document(PATH)
    add_appendices(doc)
    doc.save(PATH)
    print(PATH)


if __name__ == "__main__":
    main()
