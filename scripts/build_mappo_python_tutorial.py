from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from mappo_tutorial_expansions import CHAPTER_EXPANSIONS, CHAPTER_WALKTHROUGHS


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "Python与MAPPO代码学习手册.docx"

BLUE = "1F4E79"
DARK = "17324D"
LIGHT_BLUE = "E8F1F8"
LIGHT_GRAY = "F3F5F7"
PALE_YELLOW = "FFF5D6"
GREEN = "2E7D5B"
RED = "9B2C2C"
MUTED = "667788"
WHITE = "FFFFFF"
BLACK = "111111"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_paragraph_shading(paragraph, fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = p_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        p_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_paragraph_border(paragraph, color, side="left", size=18, space=8):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    border = OxmlElement(f"w:{side}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), str(size))
    border.set(qn("w:space"), str(space))
    border.set(qn("w:color"), color)
    p_bdr.append(border)


def set_cell_margins(cell, top=100, start=130, bottom=100, end=130):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_widths(table, widths):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    total = sum(widths)
    tbl_w.set(qn("w:w"), str(total))
    tbl_w.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        grid.append(grid_col)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths[idx]))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_run_font(run, name="Microsoft YaHei", size=10.5, bold=None, color=BLACK, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_field(run, instruction):
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = instruction
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def configure_styles(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.78)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.88)
    section.right_margin = Inches(0.88)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.32

    tokens = {
        "Title": (28, DARK, 0, 8),
        "Subtitle": (13, MUTED, 0, 8),
        "Heading 1": (17, BLUE, 16, 8),
        "Heading 2": (13.5, BLUE, 12, 6),
        "Heading 3": (11.5, DARK, 9, 4),
    }
    for name, (size, color, before, after) in tokens.items():
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = name != "Subtitle"
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(10.5)
        style.paragraph_format.left_indent = Inches(0.36)
        style.paragraph_format.first_line_indent = Inches(-0.18)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.line_spacing = 1.25


def add_header_footer(doc):
    section = doc.sections[0]
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(0)
    set_run_font(hp.add_run("Python + MAPPO 代码学习手册"), size=8.5, color=MUTED)
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(fp.add_run("第 "), size=8.5, color=MUTED)
    add_field(fp.add_run(), "PAGE")
    set_run_font(fp.add_run(" 页"), size=8.5, color=MUTED)


def add_title(doc, text, subtitle=None):
    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run(text), size=28, bold=True, color=DARK)
    if subtitle:
        sp = doc.add_paragraph(style="Subtitle")
        sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(sp.add_run(subtitle), size=13, color=MUTED)


def add_paragraph(doc, text="", bold_prefix=None, color=BLACK, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if bold_prefix and text.startswith(bold_prefix):
        set_run_font(p.add_run(bold_prefix), bold=True, color=color)
        set_run_font(p.add_run(text[len(bold_prefix):]), color=color)
    else:
        set_run_font(p.add_run(text), color=color)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        set_run_font(p.add_run(item))


def add_numbers(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        set_run_font(p.add_run(item))


def add_code(doc, code, caption=None):
    if caption:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(3)
        set_run_font(p.add_run(caption), size=9.5, bold=True, color=BLUE)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.10)
    p.paragraph_format.right_indent = Inches(0.10)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.05
    set_paragraph_shading(p, "F5F7F9")
    set_paragraph_border(p, "B8C7D3", side="left", size=20, space=7)
    run = p.add_run(code.strip("\n"))
    set_run_font(run, name="Consolas", size=8.4, color="243447")


def add_callout(doc, title, body, kind="note"):
    fill = {"note": LIGHT_BLUE, "warning": PALE_YELLOW, "key": "EAF5EF"}[kind]
    color = {"note": BLUE, "warning": "7A5A00", "key": GREEN}[kind]
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.08)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.22
    set_paragraph_shading(p, fill)
    set_paragraph_border(p, color, side="left", size=22, space=8)
    set_run_font(p.add_run(title + "  "), bold=True, color=color)
    set_run_font(p.add_run(body), color=BLACK)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_widths(table, widths)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, LIGHT_BLUE)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(header), size=9.5, bold=True, color=DARK)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            p = cells[idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if idx else WD_ALIGN_PARAGRAPH.CENTER
            set_run_font(p.add_run(str(value)), size=9.2)
    set_table_widths(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def chapter(doc, number, title, objective):
    if number > 1:
        doc.add_page_break()
    doc.add_heading(f"第{number}章  {title}", level=1)
    add_callout(doc, "本章目标", objective, "key")
    doc.add_heading("先把本章讲明白", level=2)
    for paragraph in CHAPTER_EXPANSIONS[number]:
        add_paragraph(doc, paragraph)
    doc.add_heading("带着问题读代码", level=2)
    for paragraph in CHAPTER_WALKTHROUGHS[number]:
        add_paragraph(doc, paragraph)


def build_document():
    doc = Document()
    configure_styles(doc)
    add_header_footer(doc)

    for _ in range(5):
        doc.add_paragraph()
    add_title(doc, "Python 与 MAPPO 代码学习手册", "以19基站毫米波ISAC协同扫描代码为主线")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    set_run_font(p.add_run("适合对象：Python初学者 / 强化学习入门者 / 需要读懂并修改当前工程代码的学习者"), size=10.5, color=MUTED)
    add_callout(doc, "学习原则", "每一节都按“Python语法 → 张量形状 → MAPPO含义 → 亲手练习”的顺序展开。不要只背公式，也不要只记代码。", "note")
    doc.add_paragraph()
    add_paragraph(doc, "对应源码：src/rl/ISAC19_mmWave_MAPPO_cooperative_scanning.py", color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "环境与状态编码：src/rl/ISAC19_mmWave_COMA_cooperative_scanning.py", color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    doc.add_heading("学习路线与目录", level=1)
    toc = [
        "如何阅读一份强化学习工程代码", "Python的class、对象和self", "__init__、继承与super",
        "函数、参数、返回值与类型提示", "列表、字典、循环和推导式", "NumPy数组与维度思维",
        "PyTorch Tensor、梯度与优化器", "Actor网络：从观测到动作概率", "Critic与集中训练分散执行",
        "collect_episode：环境交互与轨迹", "Categorical、动作采样与log_prob", "奖励、回报与价值函数",
        "GAE优势估计", "PPO裁剪目标与MAPPO更新", "当前19站代码的完整数据流",
        "训练诊断与常见误区", "练习、阅读清单与术语表",
    ]
    add_numbers(doc, [f"第{i+1}章：{name}" for i, name in enumerate(toc)])
    add_callout(doc, "推荐节奏", "每天学习1章，先运行小例子，再回到源码找同类语句。每学完3章，用自己的话写一遍流程。", "warning")

    chapter(doc, 1, toc[0], "建立正确读码顺序，知道环境、Actor、Critic和训练器分别负责什么。")
    add_paragraph(doc, "不要从文件第一行机械地读到最后一行。强化学习工程通常同时包含物理环境、神经网络、训练算法、评估和绘图，顺序阅读容易迷路。")
    doc.add_heading("1.1 从入口函数反向追踪", level=2)
    add_code(doc, "run_experiment()\n    ├─ constants = ISAC19Constants()\n    ├─ trainer = MAPPOTrainer(...)\n    ├─ trainer.train()\n    ├─ trainer.evaluate()\n    └─ RoundRobinBaseline.evaluate()", "项目主线")
    add_paragraph(doc, "阅读时先问四个问题：谁创建环境？谁选择动作？奖励从哪里来？参数在哪里更新？能回答这四个问题，就抓住了算法骨架。")
    add_table(doc, ["模块", "职责", "先关注什么"], [
        ("ISAC19Environment", "生成目标、计算SINR/IoT、返回奖励与下一状态", "reset()、step()"),
        ("StateEncoder", "把字典状态变成固定长度数字向量", "state_dim()、encode_observation()"),
        ("MAPPOActor", "根据单站局部观测输出128个波束概率", "__init__()、forward()"),
        ("CentralValueCritic", "根据19站联合观测估计V(s)", "forward()"),
        ("MAPPOTrainer", "采样、GAE、PPO更新、验证、保存", "collect_episode()、update_mappo()"),
    ], [1500, 4700, 3100])
    doc.add_heading("1.2 读代码时总是写下shape", level=2)
    add_callout(doc, "核心习惯", "看到数组或Tensor时，在旁边写出shape。强化学习代码中，大量错误不是公式错误，而是维度错误。", "key")

    chapter(doc, 2, toc[1], "理解class是蓝图、对象是实例，并能看懂self.xxx的含义。")
    add_paragraph(doc, "class（类）是一种由你定义的数据类型。它把一组相关数据和操作这些数据的函数放在一起。")
    add_code(doc, "class BaseStation:\n    def __init__(self, bs_id, power):\n        self.bs_id = bs_id\n        self.power = power\n\n    def show(self):\n        print(self.bs_id, self.power)\n\nbs1 = BaseStation(1, 10.0)\nbs1.show()")
    add_paragraph(doc, "这里BaseStation是类，bs1是对象。self表示“当前这个对象”。执行bs1.show()时，Python等价地调用BaseStation.show(bs1)。")
    add_table(doc, ["概念", "代码例子", "在MAPPO中的对应"], [
        ("类", "class MAPPOActor", "Actor网络的蓝图"),
        ("对象", "self.actor = MAPPOActor(...) ", "真正参与训练的网络实例"),
        ("属性", "self.actor_optimizer", "对象保存的优化器"),
        ("方法", "self.collect_episode()", "对象可以执行的采样操作"),
    ], [1400, 3300, 4600])
    add_callout(doc, "容易混淆", "self不是Python关键字，但类的实例方法约定把第一个参数写成self。名字可以改，但不要改，因为所有Python程序员都用self。", "warning")

    chapter(doc, 3, toc[2], "理解对象创建时发生什么，以及MAPPOActor为什么必须继承nn.Module。")
    doc.add_heading("3.1 __init__不是创建对象，而是初始化对象", level=2)
    add_paragraph(doc, "严格地说，Python先通过__new__创建对象，再自动调用__init__填写对象属性。入门阶段可以把__init__理解为“对象出生后立即执行的初始化过程”。")
    add_code(doc, "actor = MAPPOActor(obs_dim=441, action_dim=128)\n\n# 概念上相当于：\nMAPPOActor.__init__(actor, 441, 128)")
    doc.add_heading("3.2 super().__init__()", level=2)
    add_paragraph(doc, "MAPPOActor继承nn.Module。super().__init__()调用父类初始化，让PyTorch能够登记子网络、参数和训练模式。缺少它时，给self.fc1赋值可能直接报错。")
    add_code(doc, "class MAPPOActor(nn.Module):\n    def __init__(self, obs_dim, action_dim):\n        super().__init__()\n        self.fc1 = nn.Linear(obs_dim, 256)")
    add_bullets(doc, ["state_dict()可以保存所有参数。", "parameters()可以把参数交给优化器。", "train()和eval()可以切换训练/评估模式。", "把网络放到GPU时，to(device)能够递归移动子模块。"])

    chapter(doc, 4, toc[3], "能拆解def语句、默认参数、类型提示、多返回值和私有命名习惯。")
    add_code(doc, "def _select_actions(\n    self,\n    obs: np.ndarray,\n    deterministic: bool = False,\n):\n    ...\n    return actions, log_probs")
    add_table(doc, ["部分", "含义"], [
        ("def", "定义函数或方法"), ("_select_actions", "前导下划线表示内部使用的约定"),
        ("obs: np.ndarray", "参数obs建议是NumPy数组，属于类型提示"),
        ("deterministic=False", "调用者不传时使用False"),
        ("return actions, log_probs", "返回一个二元组，可以直接拆包"),
    ], [2600, 6700])
    add_code(doc, "actions, log_probs = self._select_actions(obs)\n# 等价写法：\nresult = self._select_actions(obs)\nactions = result[0]\nlog_probs = result[1]")
    add_callout(doc, "类型提示", "类型提示主要帮助读者和编辑器，不会自动保证运行时类型正确。真正的shape和dtype仍要通过打印、断言或测试确认。", "note")

    chapter(doc, 5, toc[4], "看懂轨迹列表、环境字典、for循环、if判断和字典推导式。")
    add_code(doc, "obs_list, actions_list, rewards = [], [], []\n\nfor timestep in range(16):\n    obs_list.append(obs)\n    rewards.append(float(reward))")
    add_paragraph(doc, "列表适合按时间顺序追加数据。一个episode结束后，再用np.stack或np.asarray把列表批量转换为规则数组。")
    add_code(doc, "action_dict = {\n    j: int(actions[j])\n    for j in range(self.constants.J)\n}")
    add_paragraph(doc, "这是字典推导式。若J=19，结果是{0: 动作0, 1: 动作1, ..., 18: 动作18}，符合环境step()接口。")
    add_table(doc, ["数据结构", "适合保存", "本项目例子"], [
        ("list", "有顺序、不断追加的数据", "一个episode的rewards"),
        ("dict", "通过名称或编号查找的数据", "global_state、info、action_dict"),
        ("tuple", "固定数量的返回项", "next_state, reward, done, info"),
        ("ndarray", "可批量数值运算的规则数组", "[T,J,D]观测矩阵"),
    ], [1500, 3600, 4200])

    chapter(doc, 6, toc[5], "掌握shape、axis、reshape、stack、dtype，并能计算当前观测维度。")
    doc.add_heading("6.1 当前单基站观测为什么是441维", level=2)
    add_table(doc, ["特征", "维度", "说明"], [
        ("时隙one-hot", "16", "当前扫描时隙"), ("基站二维位置", "2", "归一化x、y"),
        ("扇区one-hot", "3", "当前工作扇区"), ("本站上一动作one-hot", "128", "二维DFT波束编号"),
        ("64个目标×4特征", "256", "距离、sin方位、cos方位、俯仰"),
        ("18个邻站×2特征", "36", "邻站上一波束方位和俯仰"),
        ("合计", "441", "16+2+3+128+256+36"),
    ], [3100, 1300, 4900])
    add_paragraph(doc, "19个基站的观测堆叠后，obs.shape=(19,441)。Critic把它展平为joint_obs.shape=(8379,)，因为19×441=8379。")
    add_code(doc, "obs = np.stack(agent_obs).astype(np.float32)  # [19, 441]\njoint_obs = obs.reshape(-1)                 # [8379]\nobs_batch = np.stack(obs_list)              # [T, 19, 441]")
    add_callout(doc, "-1的含义", "reshape(-1)让NumPy自动计算这一维的长度；reshape(T*J, D)则把时间和智能体两个维度合并。", "note")

    chapter(doc, 7, toc[6], "理解Tensor、batch维、no_grad、反向传播、梯度清零和优化器更新。")
    add_table(doc, ["NumPy", "PyTorch", "主要差别"], [
        ("np.ndarray", "torch.Tensor", "Tensor可记录计算图并自动求梯度"),
        ("np.float32", "torch.float32", "神经网络常用32位浮点"),
        ("reshape", "reshape/view", "都可改变形状"),
        ("无自动梯度", "requires_grad", "PyTorch可计算loss对参数的偏导"),
    ], [2200, 2400, 4700])
    add_code(doc, "with torch.no_grad():\n    value = self.critic(\n        torch.FloatTensor(joint_obs).unsqueeze(0)\n    ).item()")
    add_paragraph(doc, "unsqueeze(0)把[8379]变成[1,8379]，前面的1是batch size。item()把只含一个元素的Tensor转成普通Python数字。")
    add_code(doc, "optimizer.zero_grad()  # 清除上一轮梯度\nloss.backward()       # 反向传播，计算每个参数的梯度\noptimizer.step()      # 按学习率修改参数")
    add_callout(doc, "为什么先zero_grad", "PyTorch默认累加梯度。如果不清零，本轮梯度会叠加到上一轮，通常不是我们想要的行为。", "warning")

    chapter(doc, 8, toc[7], "读懂Actor的每一层、ReLU、logits、Softmax以及共享参数的意义。")
    add_code(doc, "class MAPPOActor(nn.Module):\n    def __init__(self, obs_dim, action_dim):\n        super().__init__()\n        self.fc1 = nn.Linear(obs_dim, 256)\n        self.fc2 = nn.Linear(256, 256)\n        self.out = nn.Linear(256, action_dim)\n\n    def forward(self, obs):\n        x = F.relu(self.fc1(obs))\n        x = F.relu(self.fc2(x))\n        return F.softmax(self.out(x), dim=-1)")
    add_table(doc, ["阶段", "输入shape", "输出shape", "含义"], [
        ("fc1", "[19,441]", "[19,256]", "提取第一层特征"),
        ("ReLU", "[19,256]", "[19,256]", "加入非线性"),
        ("fc2", "[19,256]", "[19,256]", "组合更高层特征"),
        ("out", "[19,256]", "[19,128]", "产生动作logits"),
        ("Softmax", "[19,128]", "[19,128]", "每站128个概率和为1"),
    ], [1500, 1900, 1900, 4000])
    add_paragraph(doc, "19个基站使用同一个Actor对象，因此参数共享。每个基站输入不同观测，得到不同概率；共享的是规则，不是动作。")
    add_callout(doc, "为什么需要ReLU", "多个Linear层若没有激活函数，整体仍等价于一个线性变换。ReLU让网络能够表达目标角度、干扰和历史动作之间的复杂条件关系。", "key")

    chapter(doc, 9, toc[8], "理解V(s)、联合观测和CTDE，并区分MAPPO Critic与COMA Critic。")
    add_code(doc, "joint_obs: [8379]\n    ↓ Linear(8379,512)\n    ↓ ReLU\n    ↓ Linear(512,256)\n    ↓ ReLU\n    ↓ Linear(256,128)\n    ↓ ReLU\nvalue: [1]")
    add_paragraph(doc, "Actor只看单站局部观测o_j，Critic训练时看19站联合观测s。这叫集中训练、分散执行（CTDE）。执行阶段不需要Critic。")
    add_table(doc, ["项目", "MAPPO", "COMA"], [
        ("Critic输出", "V(s)，一个状态价值", "Q_i(s,a)，智能体各动作价值"),
        ("优势", "GAE/TD构造", "反事实基线构造"),
        ("策略约束", "PPO clip", "普通策略梯度"),
        ("本项目用途", "共享Actor + 集中Value Critic", "集中Q Critic + 分散Actor"),
    ], [1800, 3650, 3850])
    add_callout(doc, "参数规模", "8379维输入使第一层占据Critic绝大多数参数。将隐藏层从1024-512-256缩小到512-256-128，是为了降低过拟合和计算量。", "note")

    chapter(doc, 10, toc[9], "逐步读懂环境重置、时间循环、状态编码、动作、step和轨迹保存。")
    add_code(doc, "global_state = self.env.reset()\nfor timestep in range(self.constants.slots_per_episode):\n    obs = self._encode_all_agents(global_state)\n    joint_obs = obs.reshape(-1)\n    value = self.critic(...)\n    actions, log_probs = self._select_actions(obs)\n    next_state, env_reward, done, info = self.env.step(action_dict, timestep)\n    reward = self._compute_training_reward(info)\n    ...\n    global_state = next_state")
    add_paragraph(doc, "这段代码实现强化学习的基本闭环：(s_t,o_t) → a_t → 环境 → r_t,s_{t+1}。列表append保存的不是“回放池”，而是当前on-policy策略刚产生的一条轨迹。")
    add_table(doc, ["变量", "典型shape", "用途"], [
        ("obs", "[19,441]", "Actor输入"), ("joint_obs", "[8379]", "Critic输入"),
        ("actions", "[19]", "19站当前动作"), ("log_probs", "[19]", "采样动作的旧策略对数概率"),
        ("reward", "标量", "全局协作奖励"), ("value", "标量", "V(s_t)"),
        ("done", "布尔/0或1", "episode是否结束"), ("info", "字典", "SINR、发现率、IoT等诊断指标"),
    ], [1900, 1900, 5500])
    add_callout(doc, "env_reward为何没有使用", "当前MAPPO训练器单独用info计算dB综合奖励，环境原始奖励仍保留但不进入PPO更新。读代码时要分清“环境返回了什么”和“训练最终用了什么”。", "warning")

    chapter(doc, 11, toc[10], "理解概率分布采样、探索、确定性评估和旧策略log_prob。")
    add_code(doc, "probs = self.actor(obs_tensor)\ndist = torch.distributions.Categorical(probs)\nactions = dist.sample()\nlog_probs = dist.log_prob(actions)")
    add_paragraph(doc, "Categorical表示离散类别分布。128个波束就是128个类别。训练时sample()按概率随机选择，用于探索；评估时argmax()选择最大概率动作，保证结果稳定。")
    add_code(doc, "# 假设三个动作概率\nprobs = [0.1, 0.2, 0.7]\n# 采到动作2（从0计数）\nlog_prob = log(0.7) ≈ -0.357")
    add_paragraph(doc, "PPO必须保存采样时的old_log_prob。更新时重新计算new_log_prob，两者之差取指数得到概率比率。")
    add_code(doc, "ratio = torch.exp(new_log_probs - old_log_probs)\n# 等价于 π_new(a|s) / π_old(a|s)")
    add_callout(doc, "为什么用log", "很多小概率直接相乘容易数值下溢；对数把乘法变成加法，也让概率比率可以稳定地写成exp(new_log-old_log)。", "note")

    chapter(doc, 12, toc[11], "区分即时奖励、折扣回报、V(s)、Q(s,a)和优势A(s,a)。")
    add_table(doc, ["符号", "名称", "直观含义"], [
        ("r_t", "即时奖励", "当前动作之后立即得到的反馈"),
        ("G_t", "折扣回报", "从t开始未来奖励的折扣和"),
        ("V(s_t)", "状态价值", "处在该状态未来大约能获得多少回报"),
        ("Q(s_t,a_t)", "动作价值", "在该状态执行该动作后未来回报"),
        ("A(s_t,a_t)", "优势", "这个动作比该状态下的平均水平好多少"),
    ], [1400, 2200, 5700])
    add_code(doc, "G_t = r_t + γ r_(t+1) + γ² r_(t+2) + ...\nA_t ≈ G_t - V(s_t)")
    add_paragraph(doc, "如果优势为正，Actor应提高该动作概率；优势为负，Actor应降低该动作概率。Critic的任务是提供一个合理基线，让策略梯度方差更小。")
    doc.add_heading("12.1 当前综合奖励", level=2)
    add_code(doc, "reward = (0.4*avg_dB + 0.3*p5_dB + 0.2*min_dB)/10\n         + 10*discovery_rate\n         - 0.5*iot_excess")
    add_paragraph(doc, "平均SINR保证总体性能，5%分位关注一批弱目标，最小SINR关注最差目标，发现率避免策略只照顾少量高SINR目标，IoT惩罚限制同频干扰。")

    chapter(doc, 13, toc[12], "从TD误差推导GAE，能逐行解释反向递推代码。")
    add_code(doc, "delta = rewards[t] + gamma * next_value * nonterminal - values[t]\nlast_adv = delta + gamma * gae_lambda * nonterminal * last_adv\nadvantages[t] = last_adv")
    add_paragraph(doc, "第一行计算一步TD误差δ_t。第二行把未来TD误差按γλ衰减后加入当前优势。代码必须从最后一个时间步向前遍历，因为A_t依赖A_{t+1}。")
    add_code(doc, "δ_t = r_t + γV(s_(t+1)) - V(s_t)\nA_t^GAE = δ_t + γλδ_(t+1) + (γλ)²δ_(t+2) + ...")
    add_table(doc, ["参数", "偏小", "偏大"], [
        ("gamma", "更重视眼前奖励", "更重视长期扫描结果"),
        ("lambda", "偏差较大、方差较小", "更接近蒙特卡洛，方差较大"),
    ], [1700, 3700, 3900])
    add_callout(doc, "done的作用", "episode结束后不能把下一个episode的V值接到当前回报上，所以用nonterminal=1-done切断递推。", "warning")

    chapter(doc, 14, toc[13], "理解PPO ratio、clip、熵奖励、Actor loss和Critic loss。")
    add_code(doc, "unclipped = ratio * advantage\nclipped = clamp(ratio, 1-eps, 1+eps) * advantage\nactor_loss = -min(unclipped, clipped).mean() - entropy_coef * entropy")
    add_paragraph(doc, "ratio表示新策略对旧动作的概率改变了多少。clip把改变限制在大约[0.8,1.2]，避免一次更新过猛。前面的负号是因为优化器默认最小化loss，而策略目标希望最大化。")
    add_code(doc, "values = self.critic(joint_obs)\ncritic_loss = smooth_l1_loss(values, returns_tensor)")
    add_paragraph(doc, "Critic拟合returns。Smooth L1在误差小时像平方损失，在误差大时近似绝对值损失，对极端奖励更稳健。")
    add_table(doc, ["训练对象", "输入样本数", "目标"], [
        ("共享Actor", "T×19", "每个时隙、每个基站的动作概率"),
        ("集中Critic", "T", "每个时隙一个全局V(s)"),
    ], [1900, 2400, 5000])
    add_callout(doc, "MAPPO的多智能体部分", "全局优势会复制给同一时隙的19个智能体动作。这样实现完全协作，但也带来信用分配困难。", "note")

    chapter(doc, 15, toc[14], "把环境、观测、Actor、Critic、奖励、GAE和PPO串成一条可追踪的数据流。")
    add_code(doc, "环境字典global_state\n  ↓ StateEncoder（每站一次）\nobs [19,441] ─────────────→ 共享Actor → probs [19,128] → actions [19]\n  ↓ reshape(-1)                                      ↓\njoint_obs [8379] → Central Critic → value标量       env.step(actions)\n                                                      ↓\n                                      next_state, reward指标, done\n                                                      ↓\n                         episode字典 [T,...] → GAE → PPO更新")
    add_table(doc, ["轨迹字段", "最终shape（T=16）", "更新阶段使用者"], [
        ("obs", "[16,19,441]", "Actor"), ("joint_obs", "[16,8379]", "Critic"),
        ("actions", "[16,19]", "Actor"), ("old_log_probs", "[16,19]", "Actor/PPO ratio"),
        ("rewards", "[16]", "GAE"), ("values", "[16]", "GAE"),
        ("dones", "[16]", "GAE边界"), ("final_value", "标量", "GAE bootstrap"),
    ], [2300, 2600, 4400])
    doc.add_heading("15.1 亲自追踪一次shape", level=2)
    add_numbers(doc, ["在collect_episode开头打印obs.shape和joint_obs.shape。", "在返回前打印episode字典每个数组的shape。", "在update_mappo中打印展平后的Actor输入shape。", "确认Actor样本是16×19=304条，Critic样本是16条。", "删除调试打印，避免长期训练变慢。"])

    chapter(doc, 16, toc[15], "学会从曲线、概率分布、验证集和数值范围定位训练问题。")
    add_table(doc, ["现象", "优先怀疑", "检查方法"], [
        ("发现率低、avg SINR高", "策略只照顾少量容易目标", "检查奖励权重和波束分布"),
        ("Actor概率集中到少数波束", "策略坍缩", "看最大波束占比、熵、有效波束数"),
        ("Critic loss很低但验证差", "Critic过拟合", "比较训练与固定验证集"),
        ("loss出现NaN", "奖励/概率数值不稳", "检查log(0)、除零、极端SINR"),
        ("训练奖励涨但最终指标不涨", "奖励和评价指标不一致", "逐项打印奖励组成"),
        ("训练非常慢", "环境物理计算或大Critic", "分别计时采样和更新"),
    ], [2700, 3000, 3600])
    doc.add_heading("16.1 动作mask应该怎样理解", level=2)
    add_paragraph(doc, "动作mask不是把128个动作永久改成10个，而是在当前状态下把明显无效的动作概率设为0，再对剩余概率归一化。对多目标二维波束场景，建议按所有未发现服务目标的覆盖得分选择Top-K，而不是围绕单一θ固定截取。")
    add_bullets(doc, ["训练采样必须使用mask。", "保存old_log_prob时必须基于同一个mask。", "PPO更新重新计算new_log_prob时必须恢复当时的mask。", "确定性评估也必须使用mask。", "至少保留一个有效动作，防止全0概率。"])
    add_callout(doc, "实验纪律", "一次只改变一个主要因素，并固定验证种子。否则结果变好或变差时，你无法判断是哪项改动造成的。", "key")

    chapter(doc, 17, toc[16], "通过小练习建立独立阅读和修改代码的能力，并形成术语速查表。")
    doc.add_heading("17.1 Python练习", level=2)
    add_numbers(doc, [
        "定义一个Beam类，属性包括azimuth、elevation和beam_id，并写show()方法。",
        "把[0,1,2,3]通过字典推导式转换成{0:0,1:1,2:2,3:3}。",
        "创建shape为(19,441)的全零NumPy数组，并reshape为一维。",
        "写一个函数，输入线性SINR，返回裁剪到[-120,30]的dB值。",
        "解释为什么函数return actions, log_probs可以用两个变量接收。",
    ])
    doc.add_heading("17.2 MAPPO练习", level=2)
    add_numbers(doc, [
        "用自己的话解释Actor和Critic分别看到什么信息。",
        "给出obs、joint_obs、actions、rewards在T=16时的shape。",
        "假设old_prob=0.2、new_prob=0.3，计算ratio。",
        "说明优势为负时，PPO希望动作概率怎样变化。",
        "解释为什么训练时sample，评估时argmax。",
        "画出collect_episode到update_mappo的数据流。",
    ])
    doc.add_heading("17.3 术语速查", level=2)
    add_table(doc, ["术语", "一句话解释"], [
        ("Agent", "做决策的智能体，本项目中是基站"), ("Observation", "单个智能体可见的信息"),
        ("State", "训练时用于描述系统整体的信息"), ("Action", "基站选择的二维DFT波束编号"),
        ("Policy", "从观测到动作概率的映射π(a|o)"), ("Episode", "从环境reset到done的一条完整轨迹"),
        ("On-policy", "用当前策略刚采集的数据更新当前策略"), ("Value", "状态未来折扣回报的期望"),
        ("Advantage", "动作相对当前状态平均水平的好坏"), ("Entropy", "动作概率分布的不确定程度"),
        ("Bootstrap", "用下一状态价值估计尚未观测的未来回报"), ("CTDE", "集中训练、分散执行"),
        ("GAE", "用多步TD误差折中偏差与方差"), ("PPO clip", "限制新旧策略概率变化幅度"),
        ("Action mask", "按状态屏蔽明显无效动作"), ("Beam collapse", "策略长期集中选择少数波束"),
    ], [2300, 7000])
    doc.add_heading("17.4 下一阶段学习顺序", level=2)
    add_numbers(doc, ["逐行运行_select_actions()，观察probs、actions和log_probs。", "手算一个3时隙的GAE，再与代码输出比较。", "逐行理解update_mappo()的ratio和clip。", "为动作mask写一个独立小测试。", "最后再阅读环境SINR和IoT计算，避免同时学习过多物理公式。"])
    add_callout(doc, "毕业标准", "你能够不看讲解，独立说明一次episode如何产生、每个数组的shape是什么、Actor和Critic如何更新，并能安全修改一个超参数或奖励项。", "key")

    doc.add_page_break()
    doc.add_heading("附录A  阅读源码时的检查清单", level=1)
    add_bullets(doc, [
        "这个变量是什么类型？Python数字、list、dict、ndarray还是Tensor？",
        "它的shape是什么？每个维度代表时间、智能体、特征还是动作？",
        "它是在采样阶段使用，还是在更新阶段使用？",
        "它是否需要梯度？是否被torch.no_grad()包围？",
        "奖励来自env_reward还是由info重新计算？",
        "评估是否使用固定种子和deterministic=True？",
        "训练与评估是否使用完全一致的观测编码和动作约束？",
        "改动后是否做了最小episode冒烟测试？",
    ])
    doc.add_heading("附录B  建议的学习记录模板", level=1)
    add_table(doc, ["字段", "你应该填写的内容"], [
        ("代码位置", "文件名、类名、函数名"), ("Python语法", "本段出现的新语法"),
        ("输入", "类型、shape、范围"), ("输出", "类型、shape、用途"),
        ("算法含义", "对应MAPPO的哪个概念或公式"), ("我的疑问", "暂时不懂的词或步骤"),
        ("小实验", "准备打印什么、修改什么、预期结果"), ("验证结果", "实际输出和结论"),
    ], [2200, 7100])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
