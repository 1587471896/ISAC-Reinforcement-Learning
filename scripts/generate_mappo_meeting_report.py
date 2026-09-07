from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "docs"
OUT_PATH = OUT_DIR / "ISAC19_MAPPO组会汇报_原理场景与实验结果版.docx"
INTERFERENCE_DIR = ROOT / "outputs" / "ISAC19_interference_comparison"
SELECTED_BEAM_FIGURE = INTERFERENCE_DIR / "selected_beam_interference_comparison.png"
ALL_BEAMS_FIGURE = INTERFERENCE_DIR / "all_beams_interference_comparison.png"
REPORT_ASSET_DIR = OUT_DIR / "report_assets"
ELEMENT_EVAL_FIGURE = REPORT_ASSET_DIR / "element_pattern_eval_100ep.png"
ELEMENT_TRAIN_FIGURE = REPORT_ASSET_DIR / "element_pattern_training_curve.png"
IDEAL_EVAL_FIGURE = REPORT_ASSET_DIR / "ideal_array_eval_100ep.png"
IDEAL_TRAIN_FIGURE = REPORT_ASSET_DIR / "ideal_array_training_curve.png"
ELEMENT_FULL_EVAL_FIGURE = REPORT_ASSET_DIR / "element_pattern_full_eval_100ep.png"
IDEAL_FULL_EVAL_FIGURE = REPORT_ASSET_DIR / "ideal_array_full_eval_100ep.png"

CN_FONT = "SimSun"
EN_FONT = "Times New Roman"


def apply_font(run, size=None, bold=None, color=None):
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


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def border(cell, color="D0D7DE", size="6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        element = borders.find(qn("w:" + edge))
        if element is None:
            element = OxmlElement("w:" + edge)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_widths(table, widths):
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


def style_doc(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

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
    header.text = "MAPPO 多基站 ISAC 协同扫描组会汇报"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if header.runs:
        apply_font(header.runs[0], size=9, color=RGBColor(100, 100, 100))

    footer = section.footer.paragraphs[0]
    footer.text = "MAPPO 19站 ISAC协同扫描：原理、场景、物理干扰与阶段性实验结果"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if footer.runs:
        apply_font(footer.runs[0], size=9, color=RGBColor(110, 110, 110))


def p(doc, text="", style=None):
    para = doc.add_paragraph(style=style)
    if text:
        r = para.add_run(text)
        apply_font(r)
    return para


def bullets(doc, items):
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        para.paragraph_format.space_after = Pt(3)
        r = para.add_run(item)
        apply_font(r)


def numbers(doc, items):
    for item in items:
        para = doc.add_paragraph(style="List Number")
        para.paragraph_format.space_after = Pt(3)
        r = para.add_run(item)
        apply_font(r)


def latex_block(doc, latex: str, caption: str | None = None):
    r"""插入 MathType 友好的 LaTeX 普通段落。

    公式不放入表格/文本框，不使用 Word 公式对象，只保留形如 \[...\] 的源码。
    这样后续可以直接复制到 MathType 的 TeX 输入窗口进行转换。
    """
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(4)
    para.paragraph_format.space_after = Pt(2)
    run = para.add_run(r"\[" + "\n" + latex + "\n" + r"\]")
    apply_font(run, size=10.5, color=RGBColor(20, 58, 92))
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(6)
        rr = cap.add_run(caption)
        apply_font(rr, size=8.5, color=RGBColor(100, 100, 100))


def placeholder(doc, title, desc):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_widths(table, [6.35])
    cell = table.cell(0, 0)
    shade(cell, "FFF8E5")
    border(cell, "C9A227", "10")
    para = cell.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(9)
    para.paragraph_format.space_after = Pt(9)
    r1 = para.add_run(title + "\n")
    apply_font(r1, size=11, bold=True, color=RGBColor(122, 90, 0))
    r2 = para.add_run(desc)
    apply_font(r2, size=9.5, color=RGBColor(90, 70, 20))


def add_figure(doc, image_path: Path, caption: str, width: float = 6.35):
    """插入居中图片和图注，并让图注与图片保持在同一页附近。"""
    if not image_path.is_file():
        raise FileNotFoundError(f"缺少报告图片: {image_path}")
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(4)
    para.paragraph_format.space_after = Pt(3)
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(image_path), width=Inches(width))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    run = cap.add_run(caption)
    apply_font(run, size=9, color=RGBColor(80, 80, 80))
    return para


def simple_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_widths(table, widths)
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
        shade(table.cell(0, i), "E8EEF5")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for cell in row.cells:
            border(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                for run in para.runs:
                    apply_font(run, size=8.8)
    # 防止表头孤零零落在页尾；Word/LibreOffice会尽量把表头和第一条数据放在同页。
    for cell in table.rows[0].cells:
        for para in cell.paragraphs:
            para.paragraph_format.keep_with_next = True
    return table


def normalize_fonts(doc):
    containers = [doc]
    for section in doc.sections:
        containers.extend([section.header, section.footer])
    for container in containers:
        for para in container.paragraphs:
            for run in para.runs:
                apply_font(run)
        for table in container.tables:
            for row in table.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            apply_font(run)


def add_title(doc):
    para = doc.add_paragraph()
    para.paragraph_format.space_after = Pt(4)
    r = para.add_run("基于 MAPPO 的毫米波 ISAC 19 站多基站协同扫描研究")
    apply_font(r, size=22, bold=True, color=RGBColor(20, 58, 92))

    para = doc.add_paragraph()
    para.paragraph_format.space_after = Pt(12)
    r = para.add_run("组会汇报材料：场景建模、MAPPO 原理、训练设计与结果展示框架")
    apply_font(r, size=11, color=RGBColor(90, 90, 90))

    simple_table(
        doc,
        ["项目", "内容"],
        [
            ("研究问题", "多基站同频同时扫描下的波束协同选择与干扰抑制"),
            ("算法方法", "MAPPO：共享 Actor、集中式 Critic、GAE 优势估计、PPO 裁剪更新"),
            ("场景规模", "19 个基站，16H×8V UPA，128 个二维 DFT 波束，每站独立服务目标"),
            ("结果状态", "已完成两种天线模型的累计训练曲线与 100-episode 配对评估"),
        ],
        [1.35, 5.0],
    )


def build():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    style_doc(doc)
    add_title(doc)

    doc.add_heading("1. 汇报定位与研究问题", level=1)
    p(doc, "本次工作关注毫米波 ISAC 场景下的多基站协同扫描问题。与传统通信资源分配不同，扫描阶段的核心任务不是给用户分配速率，而是在有限时隙内选择合适的窄波束，使各服务基站能够发现其负责的目标，同时降低邻站同频干扰和系统 IoT。")
    p(doc, "在 19 站蜂窝拓扑中，所有基站同频、同时、同向进行扫描。如果各基站独立轮询波束，虽然覆盖性较强，但会产生较高的直达波干扰；如果策略只追求少数方向高 SINR，又可能牺牲大量目标发现率。因此，本工作将该问题建模为完全协作型多智能体强化学习任务，并使用 MAPPO 进行训练。")
    bullets(doc, [
        "研究目标一：提高服务基站负责目标的发现率。",
        "研究目标二：提升弱目标性能，重点关注最小 SINR 和 5% 分位 SINR。",
        "研究目标三：控制邻站同频干扰，降低系统 IoT。",
        "研究目标四：比较理想阵列模型与考虑单元方向图模型下的训练差异。",
    ])
    placeholder(doc, "图 1：研究问题示意图", "建议插入：19站拓扑、同频同时扫描、服务目标和邻站干扰路径。")

    doc.add_heading("2. 19 站毫米波 ISAC 场景布置", level=1)
    p(doc, "网络采用标准 19 站蜂窝拓扑，由 1 个中心基站、第一圈 6 个邻近基站和第二圈 12 个邻近基站组成。站间距设置为 1200 m，中心站位于坐标原点。所有基站采用三扇区覆盖模型，当前实验只考虑一个工作扇区，所有基站使用相同编号扇区进行同步扫描。")
    simple_table(
        doc,
        ["参数", "设置", "说明"],
        [
            ("基站数量", "19", "中心站 + 第一圈 6 站 + 第二圈 12 站"),
            ("站间距", "1200 m", "蜂窝拓扑几何尺度"),
            ("工作频率", "26 GHz", "毫米波频段"),
            ("带宽", "400 MHz", "用于热噪声计算"),
            ("阵列规模", "16H × 8V", "共 128 个阵元"),
            ("码本规模", "16 × 8 = 128", "二维 DFT 扫描波束"),
            ("目标负载", "10 / 32 / 64 per BS", "light / medium / heavy 三种负载"),
            ("扫描时隙", "16 slots / episode", "一个 episode 表示一个完整扫描周期"),
            ("发现门限", "-30 dB SINR", "基于服务基站累计最佳 SINR 判定"),
            ("IoT限制", "6 dB", "超过该值的部分进入训练惩罚"),
        ],
        [1.35, 1.7, 3.3],
    )
    latex_block(doc, r"\lambda = \frac{c}{f_c}, \qquad P_n = k T B \cdot 10^{\frac{F_{\mathrm{NF}}}{10}}", "波长与热噪声功率。")
    placeholder(doc, "图 2：19 站蜂窝拓扑与当前扇区目标撒点", "建议插入：不同颜色表示中心站、第一圈和第二圈基站，目标按服务基站着色。")

    doc.add_heading("3. 蜂窝归属目标模型", level=1)
    p(doc, "本工作采用蜂窝归属模型，而不是理想全局融合模型。每个目标在生成时被绑定到唯一服务基站。服务基站负责该目标的发现状态、SINR 统计和奖励贡献。其他基站即使在某一时隙对该目标具有更高 SINR，也不能代替服务基站完成发现。")
    latex_block(doc, r"q \in \mathcal{T}_j \Longleftrightarrow b(q)=j", "目标 q 属于服务基站 j 的目标集合。")
    latex_block(doc, r"\mathrm{SINR}_q = \mathrm{SINR}_{b(q),q}", "目标最终 SINR 只取服务基站对应链路。")
    latex_block(doc, r"\mathbb{I}_q^{\mathrm{det}} = \mathbf{1}\left(\max_{t} \mathrm{SINR}_{b(q),q}^{(t)} \ge \Gamma_{\mathrm{det}}\right)", "目标发现状态只由服务基站的历史最佳 SINR 决定。")
    p(doc, "该设定使训练目标更符合蜂窝系统的任务划分：每个基站需要照顾自己的扇区目标，同时通过协同选择波束降低对邻站的干扰。")

    doc.add_heading("4. 二维 DFT 码本与天线模型", level=1)
    p(doc, "每个基站采用 16H×8V 平面阵列，水平角在 [-60°, 60°] 离散为 16 个方向，俯仰角在 [0°, 60°] 离散为 8 个方向，共形成 128 个候选波束。每个动作对应一个二维 DFT 扫描波束。")
    latex_block(doc, r"u_h=\cos\phi\sin\theta,\qquad u_v=\sin\phi", "方向余弦定义，θ 为方位角，φ 为俯仰角。")
    latex_block(doc, r"\mathbf{a}(\theta,\phi)=\mathbf{a}_v(u_v)\otimes \mathbf{a}_h(u_h)", "二维 UPA 导向矢量。")
    latex_block(doc, r"G_{\mathrm{array}}(w,\theta,\phi)=N\left|\mathbf{w}^{H}\mathbf{a}(\theta,\phi)\right|^2,\qquad N=16\times 8", "理想阵列因子增益。")
    p(doc, "目前保留两个天线版本用于对比：一是理想阵列版本，只考虑 DFT 阵列因子；二是考虑单元方向图版本，在阵列因子外乘简化单元方向图并压制背向镜像。当前工程近似取单元方向图指数 1.5，并对后半空间施加 30 dB 有限后瓣衰减。")
    simple_table(
        doc,
        ["版本", "天线增益模型", "物理意义"],
        [
            ("理想阵列版本", r"G_{\mathrm{array}}", "理论基线，保留平面阵列前后镜像"),
            ("单元方向图版本", r"G_{\mathrm{array}}G_{\mathrm{elem}}", "更接近真实阵列，背向方向默认额外衰减"),
        ],
        [1.5, 2.2, 2.65],
    )
    latex_block(doc, r"G_{\mathrm{tot}}(w,\theta,\phi)=G_{\mathrm{array}}(w,\theta,\phi)\,G_{\mathrm{elem}}(\theta,\phi)", "考虑单元方向图后的总增益。")
    latex_block(doc, r"G_{\mathrm{elem}}(\theta,\phi)=|\cos\theta|^{1.5}[\cos\phi]_{+}^{1.5}\,A_{\mathrm{back}}(\theta),\qquad A_{\mathrm{back}}=10^{-30/10}", "当前简化单元方向图；后半空间额外衰减 30 dB。")
    placeholder(doc, "图 3：理想阵列与单元方向图版本的 3D 方向图", "建议插入 MATLAB 生成的 x-y-z 空间方向图。")

    doc.add_heading("5. 信号、干扰与评价指标", level=1)
    p(doc, "扫描时，每个基站同时发射一个波束。目标回波由服务基站发射和接收波束共同决定，同时受到邻站直达波干扰和邻站目标反射干扰。环境中使用自由空间路径损耗和雷达方程近似描述这些物理量。")
    latex_block(doc, r"S_{j,q}^{(t)}=\frac{P_t G_{j,q}^{2} \lambda^2 \sigma_q}{(4\pi)^3 d_{j,q}^{4}}", "基站 j 对目标 q 的单基地回波信号功率。")
    latex_block(doc, r"I_{m\rightarrow j}^{\mathrm{DPI}}=\frac{P_t G_{m\rightarrow j}^{\mathrm{tx}}G_{j\leftarrow m}^{\mathrm{rx}}\lambda^2}{(4\pi d_{m,j})^2}", "邻站 m 到基站 j 的直达波干扰。")
    latex_block(doc, r"\mathrm{SINR}_{j,q}^{(t)}=\frac{S_{j,q}^{(t)}}{I_{j,q}^{\mathrm{DPI}}+I_{j,q}^{\mathrm{echo}}+P_n}", "目标级 SINR。")
    latex_block(doc, r"\mathrm{IoT}_j=\frac{I_j+P_n}{P_n}", "接收端干扰抬升。")
    bullets(doc, [
        "最小 SINR：衡量最差目标性能，是弱目标保障的核心指标。",
        "平均 SINR：衡量整体感知质量。",
        "5% 分位 SINR：衡量弱目标群体，相比单个最小值更稳定。",
        "发现率：服务基站成功发现目标的比例。",
        "IoT：衡量系统同频干扰水平。",
    ])

    doc.add_heading("5.1 目标发现判定与连续接近度", level=2)
    p(doc, "目标发现采用服务基站链路的累计最佳 SINR，而不是当前时隙瞬时值或全网最优基站值。当前硬发现门限设置为 -30 dB：只要服务基站在 16 个扫描时隙中的任一时隙达到门限，该目标就在本 episode 内保持已发现状态。")
    latex_block(doc, r"d_q^{(t)}=\mathbf{1}\!\left(10\log_{10}\Gamma_{b(q),q}^{(t)}\ge -30\;\mathrm{dB}\right),\qquad D_q^{(t)}=D_q^{(t-1)}\lor d_q^{(t)}", "服务基站硬发现与episode内累计发现状态。")
    p(doc, "仅使用 0/1 硬门限会使门限以下的改善无法反映到奖励中，因此代码同时引入温度参数为 4 dB 的 Sigmoid 软发现得分。目标 SINR 越接近 -30 dB，软得分越高；即使尚未越过门限，策略也能获得连续的学习信号。")
    latex_block(doc, r"p_q^{\mathrm{soft}}=\sigma\!\left(\frac{\Gamma_{q,\mathrm{dB}}-\Gamma_{\mathrm{th,dB}}}{T_{\mathrm{soft}}}\right),\qquad \Gamma_{\mathrm{th,dB}}=-30,\;T_{\mathrm{soft}}=4\;\mathrm{dB}", "软发现接近度。")
    bullets(doc, [
        "discovery rate：截至当前时隙已经越过硬门限的目标比例。",
        "new discovery rate：当前时隙首次越过门限的目标比例，避免重复照射已发现目标仍获得同等奖励。",
        "soft discovery rate：所有目标累计最佳 SINR 对应的平均软发现得分。",
        "soft discovery progress：当前时隙相对上一时隙新增的软发现进步，只保留非负改善。",
    ])

    doc.add_heading("5.2 两种天线模型的受控干扰对比方法", level=2)
    p(doc, "为了单独观察单元方向图对干扰建模的影响，构造一个受控对比实验：理想阵列模型与单元方向图模型使用完全相同的 19 站拓扑、目标坐标、服务基站绑定、发射功率、噪声功率、随机种子和联合波束动作，唯一变化是天线增益模型。因此，图中的差异可以归因于单元方向图对侧向和背向辐射的抑制，而不是目标随机性或强化学习策略差异。")
    latex_block(doc, r"G_{\mathrm{ideal}}=G_{\mathrm{array}},\qquad G_{\mathrm{element}}=G_{\mathrm{array}}G_{\mathrm{elem}}", "受控实验中唯一改变的物理因素。")
    p(doc, "需要强调：本节比较的是物理环境在相同动作下计算出的干扰，不是 MAPPO 训练后的算法收益。该实验的作用是验证两种天线假设会把同一空间链路建模成多大的干扰。")

    doc.add_heading("5.3 选定波束下的基站间干扰热力图", level=2)
    p(doc, "选取二维 DFT 码本中的波束 7，方位角约为 -4°、俯仰角为 0°，并令 19 个基站同时使用该波束。热力图的纵轴为干扰发射基站 m，横轴为接收基站 j，每个非对角元素表示 m 到 j 的直达波干扰（DPI）接收功率。左上和右上两图采用相同 dBm 色标，因此颜色可以直接横向比较；颜色越亮表示该站间链路的 DPI 越强。")
    doc.add_page_break()
    add_figure(
        doc,
        SELECTED_BEAM_FIGURE,
        "图 4  同一目标场景和波束 7 下，理想 DFT 阵列与考虑单元方向图模型的干扰对比",
    )
    p(doc, "图 4 左下给出逐链路 DPI 抑制度。正值表示单元方向图模型预测的干扰更小，例如 30 dB 表示干扰功率下降约 1000 倍。右下分别汇总每个接收基站从其余 18 个基站接收到的 DPI，以及邻站照射目标后形成的反射干扰。")
    latex_block(doc, r"\Delta I_{\mathrm{DPI}}=10\log_{10}\left(\frac{I_{\mathrm{ideal}}}{I_{\mathrm{element}}}\right)", "两种天线模型之间的站间 DPI 抑制度。")
    simple_table(
        doc,
        ["指标", "理想阵列 / 对比结果", "物理解释"],
        [
            ("系统 IoT", "33.24 dB → 4.92 dB", "选定波束下干扰抬升显著下降"),
            ("DPI 总功率降低", "30.00 dB", "直达干扰约下降 1000 倍"),
            ("反射干扰降低", "6.83 dB", "目标位于工作扇区前方，抑制弱于后向 DPI"),
        ],
        [1.55, 1.8, 3.0],
    )
    p(doc, "结果表明，单元方向图对基站间直达波干扰的影响最明显。原因是许多邻站位于当前阵面侧向或背向区域，加入有限前后比后，其发射增益和接收增益都会受到抑制；目标反射链路通常位于工作扇区前方，因此降幅相对较小。")

    doc.add_heading("5.4 128 个二维 DFT 波束的干扰扫描曲线", level=2)
    p(doc, "为了避免结论只依赖某一个波束，进一步让所有基站依次共同使用动作 0 至 127，并记录每个波束下的系统 IoT、平均 DPI、邻站目标反射干扰及其降低量。动作按俯仰角优先排列：每连续 16 个动作遍历一次 [-60°, 60°] 的方位角，随后俯仰角从 0° 逐级增加到 60°。")
    latex_block(doc, r"a=16n_{\mathrm{el}}+n_{\mathrm{az}},\qquad n_{\mathrm{el}}\in\{0,\ldots,7\},\;n_{\mathrm{az}}\in\{0,\ldots,15\}", "二维 DFT 码本动作编号与俯仰/方位索引的关系。")
    add_figure(
        doc,
        ALL_BEAMS_FIGURE,
        "图 5  两种天线模型在全部 128 个共同波束下的 IoT、DPI 与反射干扰扫描结果",
    )
    p(doc, "曲线总体呈现低编号波束 DPI 较强的趋势，是因为动作 0 至 15 的俯仰角为 0°，与近似等高的基站间水平直达路径匹配；随着俯仰角升高，波束逐渐偏离邻站方向，DPI下降。每 16 个动作内的局部起伏来自方位角扫描与六边形拓扑中不同邻站方向的匹配关系。")
    simple_table(
        doc,
        ["128 波束统计", "平均降低量", "说明"],
        [
            ("DPI", "32.41 dB", "单元方向图主要抑制站间直达链路"),
            ("邻站目标反射干扰", "8.24 dB", "目标方向分散且多位于阵面前方"),
            ("系统 IoT", "3.24 dB", "部分波束已接近噪声底，IoT存在压底效应"),
        ],
        [2.05, 1.45, 2.85],
    )
    p(doc, "IoT 的平均降低量小于 DPI 降低量并不矛盾。当前 IoT 定义为 (I+N)/N；当某些波束下干扰已经低于热噪声时，即使 DPI 继续下降，IoT 也只能逐渐接近 0 dB，因此不会保持与 DPI 相同的 dB 降幅。")
    doc.add_heading("5.5 对后续 MAPPO 实验的意义", level=2)
    bullets(doc, [
        "理想阵列模型可能显著高估侧向和背向的站间 DPI，可作为理论上界或对照基线。",
        "单元方向图模型使系统从极强干扰受限状态转向更接近工程阵列的干扰水平，更适合作为主要训练场景。",
        "干扰降低不等于目标 SINR 必然提升，因为单元方向图也会改变期望目标回波增益；最终仍需联合报告 SINR、发现率和 IoT。",
        "两种 MAPPO 模型必须使用相同种子、目标场景、训练预算和评估集，才能把算法表现差异与天线物理假设对应起来。",
    ])

    doc.add_heading("6. MAPPO 建模", level=1)
    doc.add_heading("6.1 多智能体强化学习元素", level=2)
    p(doc, "该问题被建模为完全协作型多智能体马尔可夫决策过程。每个基站是一个智能体，共享全局团队奖励。训练阶段可以使用全局信息，执行阶段每个基站只依赖本地观测。")
    simple_table(
        doc,
        ["RL元素", "本任务中的定义"],
        [
            ("Agent", "每个基站是一个智能体，共 19 个智能体"),
            ("Observation", "时间步、基站位置、扇区、本基站历史动作、本基站目标特征、邻站上一时刻动作摘要"),
            ("Action", "从 128 个二维 DFT 波束中选择一个扫描波束"),
            ("Reward", "由 avg/p5/min SINR、发现率和 IoT 惩罚组成的系统级奖励"),
            ("Episode", "一个扫描周期，包含多个扫描时隙"),
        ],
        [1.5, 4.85],
    )
    latex_block(doc, r"o_j^t=\left[\tau^t,\mathbf{p}_j,\mathbf{s},a_j^{t-1},\mathbf{z}_j,\mathbf{a}_{-j}^{t-1}\right]", "第 j 个基站的局部观测。")
    latex_block(doc, r"a_j^t\in\{0,1,\ldots,127\}", "每个动作对应一个二维 DFT 波束。")
    latex_block(doc, r"s^t=\mathrm{concat}\left(o_1^t,o_2^t,\ldots,o_{19}^t\right)", "集中式 Critic 使用的联合观测。")

    doc.add_heading("6.2 动作 Mask 设计", level=2)
    p(doc, "动作空间为 128 个波束，19 个基站联合动作空间非常大。为了降低探索难度，使用基于未发现服务目标的 Top-K 动作 mask。该 mask 不直接决定最优动作，只排除明显不可能覆盖本地目标的波束。")
    latex_block(doc, r"\mathrm{score}_{j,w}^{(t)}=\sum_{q\in\mathcal{T}_j^{\mathrm{undetected}}}G(w,\theta_q,\phi_q)\,\omega_q", "波束 w 对基站 j 未发现目标集合的覆盖得分。")
    latex_block(doc, r"\mathcal{A}_{j,\mathrm{mask}}^t=\operatorname{TopK}_{w}\left(\mathrm{score}_{j,w}^{(t)}\right)", "只保留得分最高的 K 个候选动作。")
    bullets(doc, [
        "light 负载：K = 12。",
        "medium 负载：K = 24。",
        "heavy 负载：K = 32。",
        "mask 根据尚未发现目标动态变化，避免策略长期集中在已发现目标方向。",
        "训练采样、PPO 更新和确定性评估使用同一套 mask。",
    ])

    doc.add_heading("7. MAPPO 原理细节", level=1)
    p(doc, "MAPPO 可以理解为 PPO 在多智能体协作场景下的扩展。本工作采用共享 Actor 和集中式 Critic。Actor 输入单基站局部观测，输出本基站动作概率；Critic 输入 19 个基站联合观测，估计全局状态价值。")
    latex_block(doc, r"\pi_\theta(a_j^t|o_j^t)=\mathrm{Actor}_\theta(o_j^t)", "共享策略网络。")
    latex_block(doc, r"V_\psi(s^t)=\mathrm{Critic}_\psi(s^t)", "集中式价值函数。")
    p(doc, "训练时先采集一个 episode 的轨迹，然后用 GAE 估计优势函数。优势函数表示某一时刻动作相对于 Critic 基线的好坏，随后用 PPO 的裁剪目标更新策略，限制新旧策略差异。")
    latex_block(doc, r"\delta_t=r_t+\gamma V_\psi(s^{t+1})-V_\psi(s^t)", "TD 误差。")
    latex_block(doc, r"\hat{A}_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}", "GAE 优势估计。")
    latex_block(doc, r"\hat{R}_t=\hat{A}_t+V_\psi(s^t)", "Critic 的回归目标。")
    latex_block(doc, r"\rho_t(\theta)=\frac{\pi_\theta(a_t|o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|o_t)}", "PPO 重要性采样比率。")
    latex_block(doc, r"\mathcal{L}_{\mathrm{actor}}(\theta)=-\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat{A}_t\right)\right]-\beta\mathcal{H}(\pi_\theta)", "PPO clipped actor loss。")
    latex_block(doc, r"\mathcal{L}_{\mathrm{critic}}(\psi)=\mathbb{E}_t\left[\left(V_\psi(s^t)-\hat{R}_t\right)^2\right]", "Value critic loss。")
    placeholder(doc, "图 6：MAPPO 训练流程图", "建议插入：环境交互、轨迹采样、GAE、PPO 更新、验证评估。")

    doc.add_heading("8. 奖励函数设计", level=1)
    p(doc, "奖励函数是本任务的关键。若只优化平均 SINR，策略可能集中覆盖少数容易目标，导致发现率降低；若只优化最小 SINR，又容易被单个异常目标主导。当前 MAPPO 不直接使用环境原始奖励，而是根据环境返回的服务基站累计指标构造专用训练奖励。")
    latex_block(doc, r"\bar{\Gamma}_{\mathrm{dB}}=10\log_{10}\left(\frac{1}{Q}\sum_{q=1}^{Q}\Gamma_q+\varepsilon\right)", "平均 SINR 的 dB 表示。")
    latex_block(doc, r"m_{\mathrm{avg}}=\mathrm{clip}\!\left(\frac{\bar{\Gamma}_{\mathrm{dB}}-\Gamma_{\mathrm{th,dB}}}{20},-2,2\right),\quad m_{5\%}=\mathrm{clip}\!\left(\frac{\Gamma_{5\%,\mathrm{dB}}-\Gamma_{\mathrm{th,dB}}}{20},-2,2\right)", "平均与5%分位 SINR 相对发现门限的归一化裕量。")
    latex_block(doc, r"m_{\min}=\mathrm{clip}\!\left(\frac{\Gamma_{\min,\mathrm{dB}}-\Gamma_{\mathrm{th,dB}}}{40},-2,2\right),\qquad e_{\mathrm{IoT}}=\frac{[\mathrm{IoT}_{\mathrm{dB}}-6]^+}{10}", "最小 SINR 使用更宽尺度；IoT只惩罚超过6 dB的部分。")
    p(doc, "当前 MAPPO 训练奖励由感知质量、发现进展和 IoT 超限三部分组成：")
    latex_block(doc, r"r_t=r_{\mathrm{SINR}}+r_{\mathrm{det}}-r_{\mathrm{IoT}}")
    latex_block(doc, r"r_{\mathrm{SINR}}=0.35m_{\mathrm{avg}}+0.45m_{5\%}+0.05m_{\min}", "SINR质量分量。")
    latex_block(doc, r"r_{\mathrm{det}}=3P_{\mathrm{det}}+3P_{\mathrm{soft}}+8P_{\mathrm{new}}+4\Delta P_{\mathrm{soft}},\qquad r_{\mathrm{IoT}}=0.5e_{\mathrm{IoT}}", "硬发现、软发现、首次发现、软进步与IoT超限分量。")
    simple_table(
        doc,
        ["奖励分量", "当前权重", "作用"],
        [
            ("avg / p5 / min裕量", "0.35 / 0.45 / 0.05", "以p5为主要弱目标代理，降低单个极端min的支配"),
            ("硬发现率", "3.0", "保持整体任务完成率"),
            ("软发现率", "3.0", "为门限附近目标提供连续反馈"),
            ("首次发现率", "8.0", "鼓励扫描新的未发现目标"),
            ("软发现进步", "4.0", "奖励相对上一时隙的正向改善"),
            ("IoT超限", "-0.5", "仅惩罚超过6 dB的归一化超限量"),
        ],
        [2.05, 1.35, 2.95],
    )
    bullets(doc, [
        "平均 SINR 项保证总体感知性能。",
        "5% 分位 SINR 项关注弱目标群体，稳定性优于单纯 min SINR。",
        "最小 SINR 项强调最差目标保障。",
        "硬发现、软发现、首次发现和进步项共同缓解早期奖励稀疏与重复扫描问题。",
        "IoT 惩罚项体现多基站同频干扰约束。",
    ])

    doc.add_heading("9. 训练与评估方案", level=1)
    p(doc, "训练流程是本工作的核心。MAPPO 属于 on-policy 策略梯度方法，即当前策略采集到的轨迹主要用于更新当前策略，不能像 DQN 那样长期反复复用旧经验。因此每个 episode 的采样、优势估计和 PPO 更新需要保持一致，尤其是动作 mask、旧策略概率和奖励定义不能在采样与更新之间发生变化。")

    doc.add_heading("9.1 初始化阶段：确定场景、网络与随机种子", level=2)
    p(doc, "训练开始时首先确定物理场景和目标负载，包括基站拓扑、天线模型、目标数量、码本大小和 episode 时隙数。随后初始化共享 Actor 和集中式 Critic。Actor 参数在 19 个基站之间共享，Critic 则输入 19 个基站的联合观测。")
    bullets(doc, [
        "共享 Actor 的意义：不同基站处于同构蜂窝环境中，参数共享可以减少模型参数量，并提高样本利用效率。",
        "集中式 Critic 的意义：训练时 Critic 能看到全局联合状态，从而给出更稳定的价值估计，缓解多智能体 credit assignment 问题。",
        "固定验证种子的意义：每轮训练后面对同一批目标场景评估，避免因为目标随机生成不同而误判策略好坏。",
    ])
    latex_block(doc, r"\theta_0 \sim \mathrm{Init}(\pi_\theta), \qquad \psi_0 \sim \mathrm{Init}(V_\psi)", "初始化 Actor 参数 θ 和 Critic 参数 ψ。")
    simple_table(
        doc,
        ["训练配置", "当前设置", "说明"],
        [
            ("训练预算", "2 rounds × 3000 episodes", "每轮结束后执行固定验证"),
            ("Episode长度", "16 slots", "一个完整同步扫描周期"),
            ("验证集", "50 episodes", "固定验证种子选择最佳快照"),
            ("学习率", "Actor 1e-4 / Critic 1e-4", "均使用 AdamW，weight decay 1e-5"),
            ("GAE / PPO", "γ=0.99, λ=0.95, ε=0.2", "每条轨迹执行4个PPO更新epoch"),
            ("熵系数", "0.01", "保持策略探索，缓解波束坍缩"),
        ],
        [1.7, 2.25, 2.4],
    )

    doc.add_heading("9.2 Episode 采样阶段：同步扫描与轨迹收集", level=2)
    p(doc, "每个 episode 表示一个完整扫描周期，包含多个时隙。在每个时隙中，19 个基站同时根据各自局部观测选择一个波束。环境接收联合动作后，计算目标回波、邻站直达波干扰、邻站目标反射干扰、热噪声、目标 SINR、发现状态和 IoT，并返回系统奖励。")
    latex_block(doc, r"\tau=\left\{s^t,\mathbf{o}^t,\mathbf{a}^t,r_t,s^{t+1}\right\}_{t=0}^{T-1}", "一个 episode 采集到的轨迹。")
    latex_block(doc, r"\mathbf{a}^t=\left(a_1^t,a_2^t,\ldots,a_{19}^t\right)", "19 个基站在时隙 t 的联合动作。")
    p(doc, "采样阶段需要保存的不只是动作和奖励，还要保存旧策略下该动作的 log probability。PPO 更新时需要比较新旧策略概率之比，如果没有保存旧 log probability，就无法构造稳定的 clipped objective。")
    latex_block(doc, r"\log \pi_{\theta_{\mathrm{old}}}\left(a_j^t\mid o_j^t\right)", "采样时保存的旧策略动作对数概率。")

    doc.add_heading("9.3 训练时随机采样，评估时确定性选择", level=2)
    p(doc, "训练阶段从 Actor 输出的概率分布中随机采样动作，这是为了保持探索。如果训练时总是选择最大概率动作，早期随机初始化造成的偶然偏好会被快速放大，导致策略过早集中在少数波束上。评估阶段则采用确定性动作，即选择概率最大的波束，使结果稳定、可复现。")
    latex_block(doc, r"a_j^t \sim \pi_\theta(\cdot\mid o_j^t), \qquad \text{training}", "训练阶段使用随机采样。")
    latex_block(doc, r"a_j^t=\arg\max_a \pi_\theta(a\mid o_j^t), \qquad \text{evaluation}", "评估阶段使用确定性策略。")
    p(doc, "动作 mask 在训练和评估中保持一致。它只限制候选动作集合，不直接指定最终动作。这样既保留强化学习的决策空间，又避免 Actor 在明显无效的远离目标方向上浪费大量探索。")

    doc.add_heading("9.4 奖励计算：把物理指标转化为可学习信号", level=2)
    p(doc, "环境输出的是物理指标，例如 avg SINR、p5 SINR、min SINR、发现率和 IoT。训练奖励需要把这些物理指标压缩成一个标量。由于线性 SINR 动态范围很大，直接相加会导致平均值项压倒最小值项，因此先将 SINR 转为 dB 域，再做加权组合。")
    latex_block(doc, r"\Gamma_{\mathrm{dB}}=10\log_{10}\left(\Gamma+\varepsilon\right)", "SINR 转换到 dB 域。")
    latex_block(doc, r"r_t=f\left(\bar{\Gamma}_{\mathrm{dB}},\Gamma_{5\%,\mathrm{dB}},\Gamma_{\min,\mathrm{dB}},P_{\mathrm{det}},\mathrm{IoT}_{\mathrm{dB}}\right)", "系统奖励由感知质量、发现率和干扰约束共同决定。")
    p(doc, "该奖励的设计思路是：平均 SINR 保证整体水平，5% 分位 SINR 约束弱目标群体，min SINR 关注最差目标，发现率避免策略只覆盖少数高收益目标，IoT 惩罚项抑制同频干扰。")

    doc.add_heading("9.5 GAE 优势估计：降低策略梯度方差", level=2)
    p(doc, "采样完成后，需要判断每个时隙的联合动作到底比 Critic 预期好还是差。最直接的方法是用蒙特卡洛回报减去价值函数，但方差较大；只用一步 TD 误差虽然方差低，但偏差较大。GAE 在二者之间折中，用 λ 控制偏差-方差关系。")
    latex_block(doc, r"\delta_t=r_t+\gamma V_\psi(s^{t+1})-V_\psi(s^t)", "一步 TD 误差。")
    latex_block(doc, r"\hat{A}_t=\delta_t+\gamma\lambda\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots", "GAE 将未来 TD 误差按指数衰减累加。")
    latex_block(doc, r"\hat{R}_t=\hat{A}_t+V_\psi(s^t)", "Critic 的监督目标。")
    p(doc, "在多智能体环境中，奖励由所有基站共同作用产生，单个基站动作的贡献不容易直接分离。当前实现使用系统级优势，并将同一时隙的优势复制给所有基站动作。这符合完全协作任务设定，但也意味着 credit assignment 依赖 Critic 和奖励设计的稳定性。")

    doc.add_heading("9.6 PPO 更新阶段：限制策略单次变化幅度", level=2)
    p(doc, "PPO 的核心是限制新策略相对旧策略变化过大。策略梯度方法如果更新过猛，可能导致已经学到的较好策略被一次更新破坏。PPO 通过概率比率和 clip 函数限制更新幅度，在稳定性和实现复杂度之间取得较好平衡。")
    latex_block(doc, r"\rho_t(\theta)=\frac{\pi_\theta(a_t|o_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|o_t)}=\exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right)", "新旧策略概率比率。")
    latex_block(doc, r"\mathcal{L}^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat{A}_t\right)\right]", "PPO 裁剪目标。")
    latex_block(doc, r"\mathcal{L}_{\mathrm{actor}}=-\mathcal{L}^{\mathrm{CLIP}}-\beta\mathcal{H}\left(\pi_\theta\right)", "Actor 损失中加入熵正则以保持探索。")
    latex_block(doc, r"\mathcal{L}_{\mathrm{critic}}=\mathbb{E}_t\left[\ell\left(V_\psi(s^t),\hat{R}_t\right)\right]", "Critic 拟合 GAE return，实际实现中可使用 MSE 或 SmoothL1。")
    p(doc, "Actor 更新使用所有基站的局部样本，即把 [T,19] 的样本展平成 T×19 条策略训练样本。Critic 更新使用每个时隙的联合状态，共 T 条价值函数样本。这样符合 MAPPO 的分散 Actor、集中 Critic 结构。")

    doc.add_heading("9.7 验证集选择与最终评估", level=2)
    p(doc, "强化学习训练曲线往往具有明显波动，不能只根据最后一个 episode 的表现保存模型。因此每轮训练结束后，在固定验证集上评估当前策略，并根据综合分数保存最优快照。训练结束后恢复验证集最优 Actor，而不是直接使用最后一轮参数。")
    latex_block(doc, r"\theta^\star=\arg\max_{\theta_k}\;J_{\mathrm{val}}(\theta_k)", "从多轮训练快照中选择验证集表现最好的策略。")
    p(doc, "最终评估时，MAPPO 和 Round-Robin 使用相同随机种子生成同一批目标场景。这样每个 episode 都可以一一配对比较，减少目标随机性对结论的影响。")
    latex_block(doc, r"\mathrm{WinRate}=\frac{1}{N}\sum_{e=1}^{N}\mathbf{1}\left(\Gamma_{\min,\mathrm{MAPPO}}^{(e)}>\Gamma_{\min,\mathrm{RR}}^{(e)}+\tau\right)", "配对最小 SINR 胜率。")
    p(doc, "组会展示时建议将训练结果分成三类：第一类是训练过程曲线，用于说明是否收敛；第二类是最终性能表，用于说明 MAPPO 相对基线是否提升；第三类是策略诊断指标，例如有效波束数、最大单波束占比和波束熵，用于判断是否发生波束坍缩。")

    doc.add_heading("9.8 训练断点保存与关机后续训", level=2)
    p(doc, "由于 19 个基站、608 个目标和 128 个动作使单次训练耗时较长，当前两个 MAPPO 天线版本都启用了自动断点续训。程序每完成 100 个 episode 原子写入一次 latest_checkpoint.pt；训练中按 Ctrl+C 时会在返回命令行前立即再保存一次。重新运行同一版本脚本后，程序自动读取该版本专属断点并从下一个尚未完成的 episode 继续。")
    p(doc, "断点文件不仅包含 Actor/Critic 权重，还保存优化器动量、当前 round/episode、环境与动作计数器、随机数状态、训练曲线、当前轮累计量以及验证集最佳快照。这样恢复后的训练轨迹尽可能等价于连续运行。理想阵列与单元方向图版本使用不同输出目录，不会互相覆盖。")
    simple_table(
        doc,
        ["保存对象", "用途"],
        [
            ("latest checkpoint", "保留最后训练状态及对应优化器状态，用于无缝继续训练"),
            ("best validation snapshot", "按固定验证集综合分数选择，训练完成后用于最终评估"),
            ("final model files", "单独保存共享Actor和集中式Critic，便于推理与结果归档"),
        ],
        [2.0, 4.35],
    )
    p(doc, "实际训练结果与分析见第 10 章。当前曲线保留了前期训练与后续 2 rounds × 3000 episodes 续训的累计历史，因此横轴约为 9000 episodes。")

    doc.add_heading("10. 阶段性训练与评估结果", level=1)
    p(doc, "两种天线模型均在 medium 负载下训练，每个基站扇区生成 32 个服务目标，全网共 608 个目标。评估阶段在相同的 100 个随机目标场景上对 MAPPO 与 Round-Robin 进行配对比较。以下结果是当前训练配置下的阶段性结果，不代表多随机种子统计意义上的最终结论。")

    doc.add_heading("10.1 考虑单元方向图的真实近似模型", level=2)
    add_figure(doc, ELEMENT_TRAIN_FIGURE, "图 7  考虑单元方向图模型的累计训练曲线", width=6.45)
    p(doc, "Reward 平滑曲线由约 59 逐步上升至 73 左右，中期在 3000–5000 episode 附近发生一次明显的策略调整，之后进入较高奖励平台。这说明策略并非只在初始快速收敛，而是继续学习了更好的波束协同方式。")
    p(doc, "Episode min SINR 的平滑值从约 0.2×10^-6 上升到 1.0×10^-6 量级，表明弱目标性能获得持续改善。但原始曲线波动较大，说明最差目标对随机场景和联合动作仍很敏感，不能仅根据单个 episode 判断性能。Actor loss 保持为负值且缓慢向零靠近，Critic loss 从初始约 30 快速降至 1 以下并保持稳定，未见长时间发散。")
    add_figure(doc, ELEMENT_FULL_EVAL_FIGURE, "图 8  考虑单元方向图模型的 100-episode 完整评估指标", width=6.15)
    p(doc, "绝对性能方面，MAPPO 的 min SINR 为 4.970×10^-7 ± 3.536×10^-7，avg SINR 为 2.271×10^-2 ± 3.663×10^-3，5% 分位 SINR 为 5.280×10^-5 ± 1.814×10^-5。对应的 Round-Robin min SINR 为 1.102×10^-7 ± 4.503×10^-7，avg SINR 为 1.371×10^-2 ± 2.262×10^-3。min SINR 的标准差相对较大，表明最差目标指标对随机目标场景很敏感，因此需要配对胜率辅助判断。")
    p(doc, "MAPPO 的硬发现率为 61.67% ± 1.81%，软发现得分为 59.85% ± 1.31%。系统 IoT 为 0.29 dB，Round-Robin 为 0.11 dB，MAPPO 高出 0.18 dB，但两者均远低于 6 dB 约束，因此该差异在当前限制下不构成超限问题。")
    p(doc, "确定性评估中共使用 33/128 个波束，最大单波束占比为 6.1%，动作熵为 2.992。这说明策略并未坍缩成单一波束，但波束分布仍然具有明显偏好，符合协同策略聚焦于部分低干扰、高价值波束的特征。")
    add_figure(doc, ELEMENT_EVAL_FIGURE, "图 9  考虑单元方向图模型的相对提升与配对胜率摘要", width=5.7)
    p(doc, "MAPPO 相对 Round-Robin 的 min SINR 提升 351.20%，avg SINR 提升 65.69%，且在 100 个配对场景中有 92 个场景的 min SINR 更高。这说明 MAPPO 对最差目标的保障并非由少数极端样本造成，而是在大多数配对场景中都有改善。")
    p(doc, "同时，MAPPO 发现率为 61.67%，低于 Round-Robin 的 65.34%，下降 3.67 个百分点。这个结果反映了当前奖励函数的性能权衡：策略优先提高已重点扫描目标的 SINR 并降低干扰，但没有像均匀轮询那样充分覆盖全部方向。因此，该模型已实现“提升弱目标质量”，但若研究目标同时要求发现率不低于轮询，还需增强首次发现奖励或放宽动作 mask。")

    doc.add_heading("10.2 理想阵列天线模型", level=2)
    add_figure(doc, IDEAL_TRAIN_FIGURE, "图 10  理想阵列天线模型的累计训练曲线", width=6.45)
    p(doc, "理想阵列模型的 Reward 在前期从约 27 快速上升至 50 以上，约 2000 episode 后进入 58–62 的平台区间。这表明主要策略结构在训练早期已形成，后续更新主要用于微调不同波束之间的干扰权衡。")
    p(doc, "min SINR 平滑值由约 0.06×10^-6 上升到 0.3–0.4×10^-6，虽然绝对数值低于单元方向图模型，但相对其高干扰的 Round-Robin 基线有更大的改善空间。Critic loss 从约 19 快速降至 1 左右，后期继续缓慢下降；Actor loss 波动但未出现持续异常增大，整体训练过程稳定。")
    add_figure(doc, IDEAL_FULL_EVAL_FIGURE, "图 11  理想阵列天线模型的 100-episode 完整评估指标", width=6.15)
    p(doc, "绝对性能方面，MAPPO 的 min SINR 为 5.577×10^-8 ± 7.810×10^-8，avg SINR 为 1.987×10^-2 ± 3.626×10^-3，5% 分位 SINR 为 8.563×10^-6 ± 2.748×10^-6。Round-Robin min SINR 仅为 3.135×10^-9 ± 1.107×10^-8，avg SINR 为 1.580×10^-3 ± 3.572×10^-4。这些绝对值证明巨大的相对百分比既来自 MAPPO 的提升，也来自理想阵列下 Round-Robin 基线受到严重干扰。")
    p(doc, "MAPPO 的硬发现率为 42.27% ± 2.06%，软发现得分为 44.47% ± 1.61%。MAPPO 将 IoT 从 Round-Robin 的 22.80 dB 降低到 14.56 dB，降幅为 8.24 dB，说明协同策略确实学会了干扰规避。但 14.56 dB 仍高于当前 6 dB 限制，因此在该物理假设下，现有奖励和 16 时隙资源还不足以使系统满足 IoT 约束。")
    p(doc, "评估时共使用 56/128 个波束，最大单波束占比为 6.1%，动作熵为 3.095。与单元方向图版本相比，理想阵列策略使用了更广的波束集合，这可能是因为强干扰环境下需要在更多候选方向之间进行规避与权衡。")
    add_figure(doc, IDEAL_EVAL_FIGURE, "图 12  理想阵列天线模型的相对提升与配对胜率摘要", width=5.7)
    p(doc, "在理想阵列模型下，MAPPO 的 min SINR 相对 Round-Robin 提升 1679.22%，avg SINR 提升 1157.51%，配对 min SINR 胜率达到 97.0%。同时，MAPPO 发现率为 42.27%，明显高于 Round-Robin 的 17.66%，增加 24.61 个百分点。这表明在理想阵列的较强旁瓣/背向干扰假设下，均匀轮询会频繁选到高干扰波束，而 MAPPO 能够通过联合策略避开部分严重干扰组合。")
    p(doc, "需要注意，1679.22% 和 1157.51% 是相对百分比，其幅度会受 Round-Robin 基线绝对值较小的影响。因此汇报时应同时展示绝对 SINR、配对胜率和发现率，不应只强调百分比提升。")

    doc.add_heading("10.3 两种天线模型的结果对比", level=2)
    simple_table(
        doc,
        ["天线模型", "min SINR提升", "avg SINR提升", "MAPPO发现率", "RR发现率", "配对min胜率"],
        [
            ("单元方向图", "351.20%", "65.69%", "61.67%", "65.34%", "92/100"),
            ("理想阵列", "1679.22%", "1157.51%", "42.27%", "17.66%", "97/100"),
        ],
        [1.35, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    simple_table(
        doc,
        ["指标", "单元-MAPPO", "单元-RR", "理想-MAPPO", "理想-RR"],
        [
            ("min SINR", "4.970e-7", "1.102e-7", "5.577e-8", "3.135e-9"),
            ("avg SINR", "2.271e-2", "1.371e-2", "1.987e-2", "1.580e-3"),
            ("发现率", "61.67%", "65.34%", "42.27%", "17.66%"),
            ("IoT", "0.29 dB", "0.11 dB", "14.56 dB", "22.80 dB"),
            ("使用波束", "33/128", "—", "56/128", "—"),
        ],
        [1.25, 1.28, 1.28, 1.28, 1.28],
    )
    p(doc, "两组结果的共同点是：MAPPO 都显著提高了最差目标和平均目标的 SINR，而且配对胜率均超过 90%。这说明策略学习到了具有普遍性的干扰规避与弱目标保障行为。")
    p(doc, "两组结果的差异主要来自物理干扰水平。考虑单元方向图后，侧向和背向增益受抑制，Round-Robin 本身已能取得较高发现率，MAPPO 的主要优势表现为提升 SINR；理想阵列模型的干扰更强，Round-Robin 基线显著受损，因而 MAPPO 在 SINR 和发现率上都展现出更大的相对优势。")
    p(doc, "从工程角度看，单元方向图模型更接近实际阵列雷达，因此建议将其作为主结果，将理想阵列模型作为机理对照和上界/敏感性实验。下一步应在多个随机种子下报告均值、标准差或 95% 置信区间，并增加 p5 SINR、IoT 和波束使用熵，才能形成更完整的论文级实验结论。")

    doc.add_heading("11. 组会汇报时可以强调的结论", level=1)
    bullets(doc, [
        "该问题不是单站波束选择，而是多基站同频同时扫描下的协同决策问题。",
        "蜂窝归属模型避免了“全网最优基站代替服务基站发现目标”的不合理假设。",
        "MAPPO 的集中训练分散执行结构适合该问题：执行时每个基站只需本地观测，训练时 Critic 使用全局信息稳定优势估计。",
        "动作 mask 是降低 128 动作空间探索难度的关键，但它只筛掉明显不相关波束，不直接替代 Actor 决策。",
        "奖励函数必须同时考虑发现率、弱目标 SINR 和 IoT，否则容易出现平均 SINR 提升但发现率下降的问题。",
        "理想阵列版本和单元方向图版本的对比，可以说明天线物理建模对干扰水平和学习策略有明显影响。",
    ])

    doc.add_heading("12. 后续工作计划", level=1)
    bullets(doc, [
        "完成两个天线版本在 light / medium / heavy 负载下的重复训练。",
        "统计多个随机种子下的均值和置信区间，避免单次训练偶然性。",
        "检查 deterministic evaluation 下的波束使用熵，判断是否仍有波束坍缩。",
        "进一步调节奖励权重，尤其是发现率项、p5 SINR 项和 IoT 惩罚项。",
        "引入实测或高保真阵列方向图，并完成论文的问题建模、算法框图、奖励函数与实验对比章节。",
    ])

    normalize_fonts(doc)
    doc.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    print(build())
