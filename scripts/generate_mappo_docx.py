from __future__ import annotations

import os
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "docs"
OUT_PATH = OUT_DIR / "ISAC19_MAPPO代码说明_组会讲解版.docx"
CN_FONT = "SimSun"
EN_FONT = "Times New Roman"
MATH_FONT = "Cambria Math"


def apply_mixed_font(run, size=None, bold=None, color=None):
    """中文使用宋体，英文/数字使用 Times New Roman。"""
    run.font.name = EN_FONT
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), EN_FONT)
    r_fonts.set(qn("w:hAnsi"), EN_FONT)
    r_fonts.set(qn("w:cs"), EN_FONT)
    r_fonts.set(qn("w:eastAsia"), CN_FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color) if isinstance(color, str) else color


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_border(cell, color="D0D7DE", size="8"):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_table_widths(table, widths):
    for row in table.rows:
        for idx, width in enumerate(widths):
            cell = row.cells[idx]
            cell.width = Inches(width)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(int(width * 1440)))
            tc_w.set(qn("w:type"), "dxa")


def style_document(doc: Document):
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    section.header_distance = Inches(0.45)
    section.footer_distance = Inches(0.45)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = EN_FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), EN_FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), EN_FONT)
    normal._element.rPr.rFonts.set(qn("w:cs"), EN_FONT)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.18

    for name, size, color, before, after in [
        ("Heading 1", 16, "1F4E79", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 11.5, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = EN_FONT
        style._element.rPr.rFonts.set(qn("w:ascii"), EN_FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), EN_FONT)
        style._element.rPr.rFonts.set(qn("w:cs"), EN_FONT)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.text = "ISAC19 MAPPO 代码说明与组会讲解稿"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if header.runs:
        apply_mixed_font(header.runs[0], size=9, color=RGBColor(100, 100, 100))

    footer = section.footer.paragraphs[0]
    footer.text = "运行结果章节待训练稳定后补充"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if footer.runs:
        apply_mixed_font(footer.runs[0], size=9, color=RGBColor(110, 110, 110))


def add_title(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("毫米波 ISAC 19 站多基站协同扫描 MAPPO 代码说明")
    apply_mixed_font(run, size=22, bold=True, color=RGBColor(20, 58, 92))

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("研究生组会讲解版 | 场景建模、天线模型、奖励函数、MAPPO训练流程与代码结构")
    apply_mixed_font(r, size=11, color=RGBColor(90, 90, 90))

    table = doc.add_table(rows=4, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(table, [1.55, 4.95])
    rows = [
        ("适用代码", "ISAC19_mmWave_MAPPO_cooperative_scanning.py 及两个入口版本"),
        ("场景对象", "19 个蜂窝基站、三扇区、16H x 8V 阵列、128 个二维 DFT 扫描波束"),
        ("算法类型", "MAPPO：共享分散 Actor + 集中式 Value Critic + GAE + PPO clipped objective"),
        ("文档状态", "运行结果章节预留；待完整训练结果稳定后补充图表与对比结论"),
    ]
    for i, (k, v) in enumerate(rows):
        table.cell(i, 0).text = k
        table.cell(i, 1).text = v
        set_cell_shading(table.cell(i, 0), "E8EEF5")
        set_cell_border(table.cell(i, 0))
        set_cell_border(table.cell(i, 1))
        for cell in table.rows[i].cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                for run in para.runs:
                    apply_mixed_font(run, size=9.5)


def add_para(doc, text, style=None):
    p = doc.add_paragraph(style=style)
    p.add_run(text)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.add_run(item)


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(3)
        p.add_run(item)


def add_formula(doc, formula, note=None):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(table, [6.3])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F6F8FA")
    set_cell_border(cell, "D0D7DE", "6")
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_omml_equation(p, formula)
    if note:
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p2.add_run(note)
        apply_mixed_font(r, size=8.5, color=RGBColor(100, 100, 100))


def add_omml_equation(paragraph, formula: str):
    """插入 Word 原生 OMML 公式对象。

    说明：MathType 的专有 OLE 对象不适合脚本直接生成；OMML 是 Word 原生公式格式，
    在 Word 中可编辑，安装 MathType 插件后通常也可以转换/处理。
    """
    omath_para = OxmlElement("m:oMathPara")
    omath_para_pr = OxmlElement("m:oMathParaPr")
    jc = OxmlElement("m:jc")
    jc.set(qn("m:val"), "center")
    omath_para_pr.append(jc)
    omath_para.append(omath_para_pr)

    omath = OxmlElement("m:oMath")
    mr = OxmlElement("m:r")
    mr_pr = OxmlElement("m:rPr")
    sty = OxmlElement("m:sty")
    sty.set(qn("m:val"), "p")
    mr_pr.append(sty)
    mr.append(mr_pr)
    mt = OxmlElement("m:t")
    mt.text = formula
    mr.append(mt)
    omath.append(mr)
    omath_para.append(omath)
    paragraph._p.append(omath_para)


def add_placeholder(doc, title, description):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(table, [6.3])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "FFF8E5")
    set_cell_border(cell, "C9A227", "10")
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(18)
    r = p.add_run(title + "\n")
    apply_mixed_font(r, size=11, bold=True, color=RGBColor(122, 90, 0))
    r2 = p.add_run(description)
    apply_mixed_font(r2, size=9.5, color=RGBColor(90, 70, 20))


def add_comparison_table(doc):
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(table, [1.45, 1.65, 1.65, 1.55])
    headers = ["维度", "理想阵列版本", "单元方向图版本", "说明"]
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
        set_cell_shading(table.cell(0, i), "E8EEF5")
    rows = [
        ("入口文件", "ISAC19_mmWave_MAPPO_ideal_array.py", "ISAC19_mmWave_MAPPO_element_pattern.py", "两者调用同一个 MAPPO 训练器"),
        ("天线增益", "DFT 阵列因子", "阵列因子 × 单元方向图", "保持码本一致，只改物理增益模型"),
        ("背向镜像", "保留", "默认 30 dB 衰减", "真实阵列通常不会有同强度背瓣"),
        ("输出目录", "outputs/ISAC19_mmWave_MAPPO_ideal_array", "outputs/ISAC19_mmWave_MAPPO_element_pattern", "避免结果互相覆盖"),
        ("用途", "理论基线", "工程近似模型", "便于对比模型假设对训练结果的影响"),
    ]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                for run in para.runs:
                    apply_mixed_font(run, size=8.5)


def add_arch_table(doc):
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_widths(table, [1.85, 2.25, 2.2])
    headers = ["模块/类", "主要职责", "组会讲解要点"]
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
        set_cell_shading(table.cell(0, i), "E8EEF5")
    rows = [
        ("ISAC19Constants", "保存系统常数、拓扑、码本、天线模型参数", "所有物理假设集中在这里，便于对比两个版本"),
        ("ISAC19Environment", "生成目标、计算 SINR/IoT、维护发现状态", "环境只按服务基站评价目标，不允许其他基站替代发现"),
        ("StateEncoder", "把全局状态编码为单基站局部观测", "体现分散执行：Actor 看局部信息和邻站上一时刻动作摘要"),
        ("MAPPOActor", "共享策略网络，输出 128 个波束概率", "19 个基站共享参数，减少训练难度"),
        ("CentralValueCritic", "集中式价值网络，输入 19 站联合观测", "训练时使用全局信息，执行时不需要 Critic"),
        ("MAPPOTrainer", "采样、GAE、PPO 更新、验证、保存模型", "主流程都在这里，适合按函数顺序讲代码"),
        ("RoundRobinBaseline", "固定轮询基线", "用于和强化学习策略做配对评估"),
    ]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell)
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                for run in para.runs:
                    apply_mixed_font(run, size=8.5)


def normalize_document_fonts(doc: Document):
    """兜底规范化：普通文本中文宋体，英文/数字 Times New Roman。"""
    containers = [doc]
    for section in doc.sections:
        containers.extend([section.header, section.footer])
    for container in containers:
        for paragraph in container.paragraphs:
            for run in paragraph.runs:
                apply_mixed_font(run)
        for table in container.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            apply_mixed_font(run)


def build_doc():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    style_document(doc)
    add_title(doc)

    doc.add_heading("0. 汇报时的核心主线", level=1)
    add_para(doc, "这份代码的核心工作，是把毫米波 ISAC 多基站协同扫描问题建模为一个多智能体强化学习问题，并用 MAPPO 学习每个基站在每个时隙应该选择哪个二维 DFT 扫描波束。组会讲解时可以围绕“为什么需要协同、场景怎么建模、MAPPO如何训练、两个天线版本有什么区别、后续如何验证效果”这条主线展开。")
    add_bullets(doc, [
        "研究对象：19 站蜂窝拓扑下的同频、同时、同向毫米波 ISAC 协同扫描。",
        "智能体定义：每个基站是一个智能体，共 19 个智能体。",
        "动作定义：每个基站每个时隙从 128 个二维 DFT 波束中选择一个波束。",
        "训练方式：集中训练、分散执行；Actor 只看本基站观测，Critic 训练时看 19 站联合观测。",
        "评价重点：最小 SINR、平均 SINR、5% 分位 SINR、目标发现率、IoT 以及与 Round-Robin 基线的配对比较。",
    ])
    add_placeholder(doc, "图位 0：组会首页示意图", "建议插入：19站拓扑图 + 16H×8V阵列 + MAPPO流程的组合图。")

    doc.add_heading("1. 问题背景与研究目标", level=1)
    add_para(doc, "毫米波 ISAC 系统在感知阶段需要通过窄波束扫描目标。单个基站独立扫描时，容易忽略邻站同频干扰；多个基站同时扫描时，如果波束方向选择不协调，就会产生直达波干扰 DPI、邻站目标反射干扰以及接收端 IoT 上升。代码中的强化学习目标不是简单让某一个基站性能最高，而是希望在多基站同时工作时，提高服务基站负责目标的发现率和弱目标 SINR，同时控制系统干扰水平。")
    add_para(doc, "这里采用 MAPPO 的原因是：该任务是完全协作型多智能体问题，所有基站共同影响系统级指标；但是执行阶段每个基站又只能基于自己的局部观测做决策。因此采用“共享 Actor + 集中式 Critic”的结构，既符合集中训练分散执行，也比每个基站单独训练一个大策略更容易收敛。")

    doc.add_heading("2. 场景建模", level=1)
    add_para(doc, "场景采用标准 19 站蜂窝拓扑：1 个中心基站、第一圈 6 个邻近基站、第二圈 12 个邻近基站。站间距为 1200 m，中心站位于坐标原点，所有基站高度为 25 m。当前版本只考虑三扇区中的一个工作扇区，所有基站在同一个扇区内同时扫描。")
    add_bullets(doc, [
        "工作频率 fc = 26 GHz，对应波长 λ = c / fc。",
        "带宽 B = 400 MHz，噪声功率由 kTB 与噪声系数共同决定。",
        "每个基站采用 16H × 8V UPA，半波长阵元间距。",
        "水平扫描角离散为 16 个方向，俯仰角离散为 8 个方向，共 128 个候选波束。",
        "目标负载：light / medium / heavy 分别约等于每个基站当前扇区 10 / 32 / 64 个目标。",
        "目标按服务基站独立撒点，并绑定唯一 serving BS；其他基站不能代替服务基站完成发现。",
    ])
    add_formula(doc, "λ = c / f_c,    P_n = k T B · 10^(NF/10)", "噪声功率和波长是后续路径损耗、SINR计算的基础。")
    add_placeholder(doc, "图位 1：19站蜂窝拓扑图", "建议插入：中心站、第一圈6站、第二圈12站，以及当前工作扇区示意。")

    doc.add_heading("3. 目标生成与蜂窝归属模型", level=1)
    add_para(doc, "当前代码已经从“全局原点附近生成目标”改为“每个基站在自己的当前工作扇区内独立生成目标”。这点很重要，因为本项目研究的是蜂窝归属模型，不是全网融合探测模型。每个目标在生成时就绑定唯一服务基站，后续发现状态、SINR统计、最小SINR和奖励都基于服务基站计算。")
    add_formula(doc, "q ∈ T_j  ⇔  serving_bs(q) = j", "目标 q 只属于一个服务基站 j。")
    add_formula(doc, "SINR_q = SINR_{serving_bs(q), q}", "即使其他基站对目标 q 有更高 SINR，也不计为该目标被发现。")
    add_para(doc, "目标高度采用相对服务基站高度生成：目标高度 = 基站高度 + 随机高度差。这样可以保证目标始终位于服务基站上方，避免俯仰角出现与当前场景不一致的下视目标。")

    doc.add_heading("4. 天线与码本模型：两个版本", level=1)
    add_para(doc, "当前 MAPPO 代码被拆成两个入口版本，但共享同一套训练器。这样做的好处是：训练流程、奖励函数、动作mask和评估方式完全一致，唯一变化是物理天线增益模型。组会中可以把它作为一个“物理假设对学习结果影响”的对比实验。")
    add_comparison_table(doc)
    add_formula(doc, "u_h = cos(φ) sin(θ),    u_v = sin(φ)", "θ 为方位角，φ 为俯仰角；这与代码中的 direction_cosines() 一致。")
    add_formula(doc, "a(θ,φ) = a_v(u_v) ⊗ a_h(u_h)", "二维UPA导向矢量由水平和垂直方向导向矢量 Kronecker 积得到。")
    add_formula(doc, "G_array(w, θ, φ) = N | w^H a(θ,φ) |^2", "理想阵列版本只使用该阵列因子，N = 16×8 = 128。")
    add_formula(doc, "G_total = G_array · G_element", "单元方向图版本在阵列因子外乘单元方向图。")
    add_para(doc, "理想阵列版本容易出现前后镜像，因为它把阵元视为各向同性，只看阵列相位叠加。考虑单元方向图后，前向区域保留较高增益，侧向和背向会被压低，默认背向额外衰减为 30 dB。")
    add_placeholder(doc, "图位 2：两种天线模型的3D方向图对比", "建议插入 MATLAB 生成的纯DFT空间方向图和考虑单元方向图后的空间方向图。")

    doc.add_heading("5. 强化学习建模", level=1)
    doc.add_heading("5.1 智能体、状态、动作", level=2)
    add_para(doc, "每个基站对应一个智能体。第 j 个基站在时隙 t 的局部观测由 StateEncoder 编码，Actor 根据该观测输出 128 个动作概率。动作 a_j ∈ {0,…,127} 表示选择一个二维 DFT 波束。")
    add_bullets(doc, [
        "时间步 one-hot：告诉策略当前扫描到第几个时隙。",
        "基站位置归一化坐标：让共享 Actor 能区分不同空间位置的基站。",
        "扇区 one-hot：保留多扇区扩展能力。",
        "本基站上一时刻动作 one-hot：帮助策略理解历史扫描行为。",
        "本基站服务目标特征：距离、方位角正弦余弦、俯仰角归一化。",
        "其他基站上一时刻动作摘要：用其他基站波束方位/俯仰角近似表示邻站扫描状态。",
    ])
    add_formula(doc, "o_j^t = [time_t, pos_j, sector, prev_a_j, target_features_j, neighbor_prev_actions]", "Actor 输入是单基站局部观测。")
    add_formula(doc, "s^t = concat(o_1^t, o_2^t, …, o_19^t)", "Critic 输入是 19 个局部观测拼接后的联合观测。")

    doc.add_heading("5.2 动作 Mask", level=2)
    add_para(doc, "由于每个智能体有 128 个动作，19 个基站的联合动作空间巨大。代码中加入了基于目标方向的 Top-K 动作 mask：对本基站尚未发现的服务目标计算每个 DFT 波束的覆盖得分，只保留得分最高的 K 个候选波束。这样不会直接替 Actor 选择最优动作，而是排除明显不相关的波束，降低探索难度。")
    add_formula(doc, "score_{j,w} = Σ_{q∈T_j^pending} G(w, θ_q, φ_q) · ω_q", "ω_q 会提高远距离目标和历史弱SINR目标的权重。")
    add_bullets(doc, [
        "light：保留 12 个候选波束。",
        "medium：保留 24 个候选波束。",
        "heavy：保留 32 个候选波束。",
        "训练采样、PPO更新和确定性评估使用同一套 mask，避免训练和评估不一致。",
        "同一个 episode 内会尽量减少重复选择已经扫过的波束，缓解波束坍缩。",
    ])

    doc.add_heading("6. 环境物理量与评价指标", level=1)
    add_para(doc, "环境每一步会根据 19 个基站同时选择的波束计算服务基站目标的回波信号、邻站直达波干扰、邻站目标反射干扰和热噪声。最终每个目标只取其服务基站对应的 SINR，用于发现状态和系统指标统计。")
    add_formula(doc, "S_{j,q} ∝ P_t · G_{j,q}^2 · λ^2 · σ / ((4π)^3 d_{j,q}^4)", "单基地雷达回波信号随距离四次方衰减，且发射/接收波束增益共同起作用。")
    add_formula(doc, "DPI_{m→j} ∝ P_t · G_{m→j} · G_{j←m} · (λ / (4π d_{m,j}))^2", "邻站直达波干扰与基站间距离和双方波束方向有关。")
    add_formula(doc, "SINR_q = S_{serving(q),q} / (I_DPI + I_echo + P_n)", "目标 q 的 SINR 只基于服务基站计算。")
    add_bullets(doc, [
        "min SINR：所有目标中最差目标的服务基站SINR，是弱目标保障指标。",
        "avg SINR：所有目标服务基站SINR的平均值，是总体感知质量指标。",
        "p5 SINR：5%分位SINR，比纯min更稳健，用于关注弱目标群体。",
        "discovery rate：服务基站已发现目标比例。",
        "IoT：系统干扰抬升程度，用于约束同频干扰。",
    ])

    doc.add_heading("7. MAPPO 算法结构", level=1)
    add_para(doc, "MAPPO 的核心思想是集中训练、分散执行。训练阶段 Critic 可以看到 19 个基站的联合观测，估计全局状态价值；执行阶段只保留共享 Actor，每个基站根据自己的局部观测和动作 mask 选择波束。")
    add_placeholder(doc, "图位 3：MAPPO训练流程图", "建议插入：环境 reset → Actor采样动作 → 环境step → GAE → PPO更新 → 验证集选择快照。")
    doc.add_heading("7.1 Actor 与 Critic", level=2)
    add_formula(doc, "π_θ(a_j^t | o_j^t) = Actor(o_j^t)", "共享 Actor 输出第 j 个基站的波束选择概率。")
    add_formula(doc, "V_ψ(s^t) = Critic(concat(o_1^t,…,o_19^t))", "集中式 Critic 估计当前全局状态价值。")
    add_para(doc, "Actor 是两层 256 隐藏单元的 MLP，输出维度为 128。Critic 是 512-256-128 的 MLP，输出一个标量 V(s)。Actor 使用共享参数，因此所有基站学习同一类策略；Critic 只在训练时使用，不参与实际执行。")

    doc.add_heading("7.2 训练奖励设计", level=2)
    add_para(doc, "由于线性 SINR 的 avg 与 min 可能相差十几个数量级，代码先把 SINR 转成 dB 再加权。奖励同时考虑总体性能、弱目标、发现率和 IoT 超限惩罚，避免策略只追求少数目标高 SINR 而牺牲发现率。")
    add_formula(doc, "r_t = (α·avg_dB + β·p5_dB + γ·min_dB)/scale + η·P_detect − μ·IoT_excess")
    add_bullets(doc, [
        "默认权重：avg 0.4，p5 0.3，min 0.2。",
        "发现率奖励默认乘 10，鼓励覆盖更多目标。",
        "IoT 超过限制后施加惩罚，体现干扰约束。",
        "该奖励只用于 MAPPO 训练，不改变环境输出指标和 Round-Robin 评估指标。",
    ])

    doc.add_heading("7.3 GAE 与 PPO 更新", level=2)
    add_para(doc, "采集一个 episode 后，代码用 GAE 计算优势函数。优势表示当前动作相对于 Critic 基线好多少，随后用 PPO clipped objective 更新 Actor，用 return 拟合 Critic。")
    add_formula(doc, "δ_t = r_t + γ V(s_{t+1}) − V(s_t)")
    add_formula(doc, "A_t = δ_t + γλ A_{t+1}")
    add_formula(doc, "R_t = A_t + V(s_t)")
    add_formula(doc, "ρ_t(θ) = exp(log π_θ(a_t|o_t) − log π_old(a_t|o_t))")
    add_formula(doc, "L_actor = − E[min(ρ_t A_t, clip(ρ_t,1−ε,1+ε) A_t)] − c_H H(π_θ)")
    add_formula(doc, "L_critic = SmoothL1(V_ψ(s_t), R_t)")
    add_para(doc, "PPO 的 clip 机制限制新旧策略差异，防止单次更新过大。熵项鼓励探索，降低策略过早集中到一个波束的风险。代码中每条 episode 采集后进行若干轮 on-policy 更新。")

    doc.add_heading("8. 代码结构说明", level=1)
    add_arch_table(doc)
    add_para(doc, "讲解代码时，建议先讲环境文件，再讲 MAPPO 文件。环境文件定义“世界规则”，MAPPO 文件定义“学习方法”。两个入口文件只负责选择天线模型和输出目录，核心训练逻辑仍集中在一个 MAPPO 文件中，避免两个版本训练代码漂移。")
    add_numbered(doc, [
        "先看 ISAC19Constants：确定所有物理参数、码本、天线模型和负载设置。",
        "再看 ISAC19Environment：理解目标生成、几何预计算、SINR和IoT计算。",
        "再看 StateEncoder：理解一个基站到底能看到什么。",
        "最后看 MAPPOTrainer：从 collect_episode 到 update_mappo，再到 train/evaluate。",
    ])

    doc.add_heading("9. 训练与评估流程", level=1)
    add_para(doc, "训练开始前会先在固定验证集上评估未训练策略。每个 round 内，MAPPO 按 episode 采样并更新。每个 round 结束后，在固定验证集上计算综合分数，并保存当前最优 Actor/Critic 快照。训练结束后恢复验证集最优模型，再与 Round-Robin 基线在相同评估种子下做配对比较。")
    add_numbered(doc, [
        "创建 constants，并设置 load_mode 与 antenna_model。",
        "初始化环境、状态编码器、共享 Actor、集中 Critic 和优化器。",
        "调用 collect_episode：每个时隙编码观测、生成mask、采样动作、环境step、记录奖励和指标。",
        "调用 update_mappo：计算GAE，展平 Actor 样本，执行 PPO clipped 更新。",
        "每个 round 后调用 evaluate_policy_metrics：确定性策略评估并统计有效波束数和最大波束占比。",
        "最终调用 RoundRobinBaseline，在同一批评估场景下比较 min SINR、avg SINR、发现率和配对胜率。",
    ])
    add_formula(doc, "paired_win = count(minSINR_MAPPO > minSINR_RR + tol) / N_eval", "配对胜率用于减少随机目标场景对比较结论的干扰。")

    doc.add_heading("10. 运行方式与输出目录", level=1)
    add_para(doc, "当前有两个入口脚本，可以直接运行。它们共享同一个训练器，但输出到不同目录，避免训练曲线和模型互相覆盖。")
    add_formula(doc, "py -3 src\\rl\\ISAC19_mmWave_MAPPO_ideal_array.py", "运行理想阵列版本。")
    add_formula(doc, "py -3 src\\rl\\ISAC19_mmWave_MAPPO_element_pattern.py", "运行考虑单元方向图版本。")
    add_bullets(doc, [
        "理想阵列输出：outputs/ISAC19_mmWave_MAPPO_ideal_array/",
        "单元方向图输出：outputs/ISAC19_mmWave_MAPPO_element_pattern/",
        "模型保存内容：shared_actor.pth、central_critic.pth、config.json。",
        "训练曲线：training_curves.png。",
    ])

    doc.add_heading("11. 运行结果展示占位", level=1)
    add_para(doc, "本章节暂时预留。等你后续把两个版本训练稳定后，可以补充训练曲线、方向图、最终评估表和组会结论。建议至少展示以下内容。")
    add_placeholder(doc, "图位 4：理想阵列版本训练曲线", "建议插入 outputs/ISAC19_mmWave_MAPPO_ideal_array/training_curves.png。")
    add_placeholder(doc, "图位 5：考虑单元方向图版本训练曲线", "建议插入 outputs/ISAC19_mmWave_MAPPO_element_pattern/training_curves.png。")
    add_placeholder(doc, "表位 1：MAPPO vs Round-Robin 结果表", "建议包含 min SINR、avg SINR、p5 SINR、发现率、IoT、配对胜率。")
    add_placeholder(doc, "图位 6：两种天线模型最终性能对比柱状图", "建议比较发现率、min SINR、IoT 和有效波束数量。")

    doc.add_heading("12. 当前实现的优点、风险与后续工作", level=1)
    add_para(doc, "当前实现的主要优点是场景、物理模型、强化学习流程和评估基线已经拆分清楚，且两个天线版本可以公平比较。需要重点关注的风险是：奖励函数仍可能导致平均SINR提升但发现率下降；动作mask如果过强，会让强化学习退化为启发式搜索；目标数量较大时训练方差会明显增加。")
    add_bullets(doc, [
        "优点一：蜂窝归属模型清楚，目标只由服务基站负责。",
        "优点二：动作mask基于所有未发现服务目标，而不是单目标θ±30°，更适合多目标二维波束场景。",
        "优点三：训练和评估使用同一mask，减少训练/验证不一致。",
        "风险一：min SINR 对异常弱目标非常敏感，需要结合 p5 SINR 一起看。",
        "风险二：若确定性评估出现有效波束过少，要检查策略坍缩和熵系数。",
        "风险三：单元方向图目前是简化工程近似，后续若有实测天线方向图，应替换为真实表格或插值模型。",
    ])

    doc.add_heading("附录 A：组会讲解建议", level=1)
    add_para(doc, "建议组会讲解时间按 15 到 20 分钟组织。前 3 分钟讲为什么要做多基站协同扫描；中间 8 到 10 分钟讲场景建模和 MAPPO；最后 5 分钟讲两个天线版本、当前训练现象和下一步实验计划。")
    add_numbered(doc, [
        "先讲问题：同频同时扫描会带来多源干扰，单站策略无法处理全局协同。",
        "再讲建模：19站、服务基站目标、128个DFT波束、两个天线版本。",
        "再讲算法：共享Actor、集中Critic、动作mask、奖励函数、GAE和PPO更新。",
        "再讲代码：入口文件、环境文件、训练器文件、输出目录。",
        "最后讲实验计划：理想阵列与单元方向图版本分别训练，对比MAPPO和Round-Robin。",
    ])

    doc.add_heading("附录 B：关键文件索引", level=1)
    add_bullets(doc, [
        "src/rl/ISAC19_mmWave_MAPPO_ideal_array.py：理想阵列版本入口。",
        "src/rl/ISAC19_mmWave_MAPPO_element_pattern.py：考虑单元方向图版本入口。",
        "src/rl/ISAC19_mmWave_MAPPO_cooperative_scanning.py：MAPPO算法主体。",
        "src/rl/ISAC19_mmWave_COMA_cooperative_scanning.py：19站ISAC环境、码本、天线模型、状态编码器和Round-Robin基线。",
        "scripts/matlab/plot_isac19_dft_patterns.m：MATLAB方向图可视化脚本。",
        "tests/test_isac19_dft_codebook.py：码本、天线模型和目标生成的单元测试。",
    ])

    normalize_document_fonts(doc)
    doc.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    print(build_doc())
