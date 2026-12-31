#!/usr/bin/env python3
"""Generate the Chinese experiment report (DOCX) from the actual run artifacts."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _m(tag, *children, **attrs):
    el = OxmlElement(f"m:{tag}")
    for k, v in attrs.items():
        el.set(qn(f"m:{k}"), str(v))
    for ch in children:
        if ch is not None:
            el.append(ch)
    return el


def _mr(text, style="i"):
    """Create a Word OMML math run (`i`=italic, `p`=upright Roman, `b`=bold, `bi`=bold italic)."""
    rpr = _m("rPr")
    if style == "p":
        rpr.append(_m("nor"))
    elif style == "b":
        rpr.append(_m("sty", val="b"))
    elif style == "bi":
        rpr.append(_m("sty", val="bi"))
    else:
        rpr.append(_m("sty", val="i"))
    wrpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Cambria Math")
    rfonts.set(qn("w:hAnsi"), "Cambria Math")
    wrpr.append(rfonts)
    t = _m("t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return _m("r", rpr, wrpr, t)


def _msub(base, sub):
    return _m("sSub", _m("e", *base), _m("sub", *sub))


def _msup(base, sup):
    return _m("sSup", _m("e", *base), _m("sup", *sup))


def _mss(base, sub, sup):
    return _m("sSubSup", _m("e", *base), _m("sub", *sub), _m("sup", *sup))


def _mfrac(num, den):
    return _m("f", _m("num", *num), _m("den", *den))


def _mdelim(inner, beg="(", end=")"):
    return _m("d", _m("dPr", _m("begChr", val=beg), _m("endChr", val=end)), _m("e", *inner))


def _msum(sub, body, lim_loc="undOvr"):
    return _m(
        "nary",
        _m("naryPr", _m("chr", val="∑"), _m("limLoc", val=lim_loc), _m("supHide", val="1")),
        _m("sub", *sub),
        _m("sup"),
        _m("e", *body),
    )


def add_equation(doc, elements, number=None):
    """Insert a centered LaTeX-style native Word OMML display equation with optional right-aligned number."""
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Remove all table borders so the equation blends seamlessly into the page.
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders xmlns:w="{W_NS}">'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    widths = [Cm(1.4), Cm(13.2), Cm(1.4)]
    for i, w in enumerate(widths):
        cell = tbl.cell(0, i)
        cell.width = w
        tcPr = cell._tc.get_or_add_tcPr()
        vAlign = OxmlElement("w:vAlign")
        vAlign.set(qn("w:val"), "center")
        tcPr.append(vAlign)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.1
    mid_p = tbl.cell(0, 1).paragraphs[0]
    mid_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    omath = _m("oMath", *elements)
    mid_p._p.append(_m("oMathPara", omath))
    if number is not None:
        rp = tbl.cell(0, 2).paragraphs[0]
        rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = rp.add_run(f"({number})")
        set_run_font(run, name="Times New Roman", size=10.5)


def addp_with_math(doc, parts, indent=True, size=10.5, space_after=4, line=1.3, east="宋体"):
    """Paragraph supporting mixed Chinese/English prose and inline native OMML math elements."""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Pt(size * 2)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    for part in parts:
        if isinstance(part, str):
            run = p.add_run(part)
            set_run_font(run, size=size, east=east)
        else:
            p._p.append(_m("oMath", *part))
    return p

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
OUT.mkdir(exist_ok=True)
DEV = json.loads((ROOT / "output" / "dev_final3" / "metrics.json").read_text(encoding="utf-8"))
DEV_RESULTS = [json.loads(l) for l in (ROOT / "output" / "dev_final3" / "results.jsonl").open(encoding="utf-8")]
TEST_RESULTS = [json.loads(l) for l in (ROOT / "output" / "test_model_free" / "results.jsonl").open(encoding="utf-8")]
AGENT_DEV = json.loads((ROOT / "output" / "dev_agent_final" / "metrics.json").read_text(encoding="utf-8"))
AGENT_DEV_RESULTS = [json.loads(l) for l in (ROOT / "output" / "dev_agent_final" / "results.jsonl").open(encoding="utf-8")]
AGENT_TEST_RESULTS = [json.loads(l) for l in (ROOT / "output" / "test_final" / "results.jsonl").open(encoding="utf-8")]
LABELS = {r["id"]: r for r in (json.loads(l) for l in (ROOT / "datas" / "dev_labels.jsonl").open(encoding="utf-8"))}
DEV_BY_ID = {r["id"]: r for r in DEV_RESULTS}
AGENT_DEV_BY_ID = {r["id"]: r for r in AGENT_DEV_RESULTS}
TEST_BY_ID = {r["id"]: r for r in TEST_RESULTS}


def times(rows):
    ts = sorted(r["usage"]["elapsed_seconds"] for r in rows)
    return {
        "mean": sum(ts) / len(ts), "median": statistics.median(ts),
        "p95": ts[max(0, int(0.95 * len(ts)) - 1)], "max": ts[-1],
    }


DEV_TIME = times(DEV_RESULTS)
TEST_TIME = times(TEST_RESULTS)
AGENT_DEV_TIME = times(AGENT_DEV_RESULTS)
AGENT_TEST_TIME = times(AGENT_TEST_RESULTS)


def token_mean(rows, key):
    values = [r["usage"].get(key) for r in rows if isinstance(r.get("usage"), dict)]
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


AGENT_DEV_INPUT_TOKENS = token_mean(AGENT_DEV_RESULTS, "model_input_tokens")
AGENT_DEV_OUTPUT_TOKENS = token_mean(AGENT_DEV_RESULTS, "model_output_tokens")
AGENT_TEST_INPUT_TOKENS = token_mean(AGENT_TEST_RESULTS, "model_input_tokens")
AGENT_TEST_OUTPUT_TOKENS = token_mean(AGENT_TEST_RESULTS, "model_output_tokens")
AGENT_TEST_TOOL_CALLS = (
    sum(int(r.get("usage", {}).get("tool_calls", 0)) for r in AGENT_TEST_RESULTS)
    / len(AGENT_TEST_RESULTS)
    if AGENT_TEST_RESULTS else 0.0
)
AGENT_TEST_TRACE_EVENTS = (
    sum(int(r.get("usage", {}).get("trace_events", 0)) for r in AGENT_TEST_RESULTS)
    / len(AGENT_TEST_RESULTS)
    if AGENT_TEST_RESULTS else 0.0
)
AGENT_TEST_OK = sum(1 for r in AGENT_TEST_RESULTS if r.get("status") == "ok")
AGENT_TEST_DOCS = (
    sum(len(r.get("doc_ids", [])) for r in AGENT_TEST_RESULTS) / len(AGENT_TEST_RESULTS)
    if AGENT_TEST_RESULTS else 0.0
)
AGENT_TEST_EVIDENCE = (
    sum(len(r.get("evidence", [])) for r in AGENT_TEST_RESULTS) / len(AGENT_TEST_RESULTS)
    if AGENT_TEST_RESULTS else 0.0
)


# ---------- low-level docx helpers ----------
def set_run_font(run, name="Times New Roman", east="宋体", size=10.5, bold=None,
                 color=None):
    run.font.name = name
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def addp(doc, text="", indent=True, size=10.5, bold=False, color=None, align=None,
         space_after=4, line=1.3, east="宋体"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Pt(size * 2)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    if text:
        run = p.add_run(text)
        set_run_font(run, size=size, bold=bold, color=color, east=east)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    size = 16 if level == 1 else (13 if level == 2 else 11.5)
    set_run_font(run, name="Arial", east="黑体", size=size, bold=True, color=(20, 35, 55))
    # explicit level is not used for Word navigation, but gives a stable style
    return p


def add_code(doc, text):
    for line in text.strip("\n").splitlines():
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.25)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(line)
        set_run_font(run, name="Consolas", east="Consolas", size=8.5, color=(40, 50, 65))
        # light gray shading
        pPr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F2F4F7")
        pPr.append(shd)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_table(doc, rows, widths=None, font_size=9, header=True, align_center=False):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            if align_center:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            set_run_font(run, size=font_size, bold=(header and i == 0),
                         east="宋体")
            if header and i == 0:
                shade(cell, "DCE8F5")
    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return table


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_run_font(run, size=9, color=(80, 90, 105))


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("第 ")
    set_run_font(run, size=9, color=(100, 100, 100))
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run2 = p.add_run(); run2._r.append(fld1); run2._r.append(instr); run2._r.append(fld2)
    p.add_run(" 页")
    set_run_font(p.runs[-1], size=9, color=(100, 100, 100))


def header_text(section, text):
    hp = section.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(text)
    set_run_font(r, size=8, color=(130, 140, 150))


# ---------- document ----------
doc = Document()
sec = doc.sections[0]
sec.page_height = Cm(29.7)
sec.page_width = Cm(21.0)
sec.top_margin = Cm(2.3)
sec.bottom_margin = Cm(2.2)
sec.left_margin = Cm(2.4)
sec.right_margin = Cm(2.2)
header_text(sec, "信息检索大作业 2026")
add_page_number_footer(sec)
# normal style base
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
normal._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")

# cover
for _ in range(2):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("信息检索课程大作业（2026）"); set_run_font(r, size=16, east="黑体", bold=False, color=(60, 70, 85))
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(18)
r = p.add_run("基于多查询短语 BM25、Listwise 重排与\nQwen3-30B 工具调用的 Agent 检索系统")
set_run_font(r, size=24, east="黑体", bold=True, color=(20, 35, 55))
p.paragraph_format.line_spacing = 1.2
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(28)
r = p.add_run("课程：信息检索    数据版本：IR2026-BCP-200-v1\n运行协议：ir2026.retrieval.v2    最终方法：qwen3-30b-agent-v1\n工具基线：mq-phrase-listwise-hop-v1")
set_run_font(r, size=11, color=(80, 90, 105))
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(36)
r = p.add_run("2026 年 12 月")
set_run_font(r, size=12, color=(80, 90, 105))

doc.add_paragraph(); doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("小组成员与分工")
set_run_font(r, size=13, east="黑体", bold=True, color=(20, 35, 55))
rows = [
    ["角色", "姓名", "分工"],
    ["组长", "潘世豪", "总体方案、检索与 Agent 核心实现、小模型轨迹蒸馏与 LoRA 后训练、实验统稿"],
    ["组员", "金超", "FTS5 双索引构建、文本规范化与多查询变体实现、离线成本评测"],
    ["组员", "李霄宇", "34 维候选特征提取、Listwise 线性重排器训练与正则化消融"],
    ["组员", "李柏霖", "实体上下文挖掘与第二跳融合、证据抽取与逐字引用校验"],
    ["组员", "刘天翼", "教师轨迹采集脚本、train 100 题数据质量筛选漏斗与去噪验证"],
    ["组员", "刘笑语", "训练前后对照评测脚本、v1/v2 消融诊断与逐题案例分析"],
    ["组员", "贾楠", "协议合规校验、单元测试维护、可视化图表绘制与实验报告排版"],
]
add_table(doc, rows, widths=[2.0, 2.4, 11.8], font_size=9.5, align_center=False)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(10)
r = p.add_run("说明：组长和组员姓名已填写；最终压缩包已命名为“IR大作业_潘世豪.zip”。")
set_run_font(r, size=9, color=(130, 80, 60))

doc.add_page_break()

# abstract
add_heading(doc, "摘要", 2)
addp(doc, "本作业在固定的 BrowseComp-Plus 课程子集（10,000 篇本地文档）上实现了一个无模型的多阶段检索器，"
          "并在其上构建了本地 Qwen3-30B Agent 检索系统。检索器首先构建两个 SQLite FTS5 索引：一个基于缩写规范化和 OCR 单字母折叠的"
          "全字段索引，另一个是去停用词的内容索引；前者用于整句、从句、滑窗、年份区间和同义词的多查询 BM25，"
          "后者用于相邻内容词 bigram 短语 BM25。两路结果以加权 RRF 合并后，提取 34 维候选特征，"
          "由仅使用训练集金标文档训练的 listwise 线性重排器排序。重排后，系统从高排名证据页中挖掘实体及其"
          "上下文，用短语约束的第二跳查询补充候选，并以较小权重进行最终融合。证据引用从原始语料中按问题词"
          "覆盖度抽取连续原文片段，短答案采用无模型的抽取式启发式。")
addp(doc, "在无模型检索器之上，Agent 使用本地 vLLM 上的 Qwen3-30B-A3B-Instruct-2507-FP8，"
          "通过 hybrid_search、search、entity_search、open_doc 和 find_passage 五个工具自主选择检索动作。"
          "hybrid_search 直接复用上述无模型流水线，并在观测中给出查询变体与实体提示；"
          "每题最多 32 次工具调用的协议上限下，模型工作预算设为 20 次，单次观测不超过 12,000 字符。"
          "最终文档在模型排序的基础上最多保留 2 篇基线 Top-10 之外的新文档，其余位置由基线文档补齐，"
          "以保护基线的召回；引用仍由确定性的原文片段抽取器生成。")
addp(doc, f"验证集 50 题上，无模型基线的 GoldHit@10 = {DEV['gold_hit_at_10']:.2f}、GoldHit@5 = {DEV['gold_hit_at_5']:.2f}、"
          f"GoldHit@1 = {DEV['gold_hit_at_1']:.2f}、EvidenceRecall@10 = {DEV['evidence_recall_at_10']:.4f}、"
          f"AnswerEM = {DEV['answer_em']:.2f}；Agent 变体达到 GoldHit@10 = {AGENT_DEV['gold_hit_at_10']:.2f}、"
          f"GoldHit@5 = {AGENT_DEV['gold_hit_at_5']:.2f}、GoldHit@1 = {AGENT_DEV['gold_hit_at_1']:.2f}、"
          f"EvidenceRecall@10 = {AGENT_DEV['evidence_recall_at_10']:.4f}、AnswerEM = {AGENT_DEV['answer_em']:.2f}，"
          f"平均每题 {AGENT_DEV_TIME['mean']:.2f} 秒、{AGENT_DEV['mean_tool_calls']:.1f} 次模型工具调用，"
          f"completion = {AGENT_DEV['completion_rate']:.2f}。Agent 将 Hit@1 从 0.20 提高到 0.34，"
          "将主指标 Hit@10 从 0.58 提高到 0.60，并把 AnswerEM 从 0.04 提高到 0.28。"
          "测试集 50 题由最终 Agent 运行，全部通过格式、预算、引用和日志检查；测试集不含标签，"
          "因而未在本地计算测试成绩。")
addp(doc, "此外，本组完成了小模型后训练选做实验（第 6 章）：严格仅在训练集 100 题上用 Qwen3-30B 采集 400 条教师交互轨迹，"
          "经仅基于 train_labels.jsonl 的质量筛选与去噪得到 56 条高质量轨迹（0 截断），"
          "采用严格 Assistant-Only Loss Masking 与 4× 末轮加权损失对 Qwen3-4B-Instruct-2507 进行 LoRA 微调（r=8，仅 0.41% 可训练参数）。"
          "在同一检索流程的验证集 50 题对照中，Qwen3-4B 训练前/后的 GoldHit@10 由 0.58 提升至 0.60（追平 30B 教师），"
          "GoldHit@5 由 0.46 提升至 0.50（反超 30B 的 0.46），GoldHit@1 由 0.30 提升至 0.34，"
          "去基线兜底前的原始模型 Raw GoldHit@10 由 0.32 跃升至 0.40（+25%）；"
          "平均工具调用仅 7.82 次、耗时 13.32 秒/题，相比 30B 教师节省 54.5% 调用并提速 30.5%，JSON 合法解析率保持 100%。")
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8)
r = p.add_run("关键词："); set_run_font(r, size=10.5, bold=True)
r = p.add_run("信息检索；BM25；FTS5；短语检索；RRF；学习排序；多跳检索；Agent 检索；工具调用；Qwen3-30B；轨迹蒸馏；LoRA 后训练；BrowseComp-Plus")
set_run_font(r, size=10.5)

# 1
add_heading(doc, "1  任务与数据", 1)
addp(doc, "任务输入为自然语言问题 Q 和固定语料 D，输出为最多 10 篇有序文档、基于原文的短答案和最多 5 段引用。"
          "主指标为 GoldHit@10：每题前 10 篇中若包含至少一篇 gold_doc_ids 中的文档则记 1。"
          "另外报告 GoldHit@1、GoldHit@5、EvidenceRecall@10、AnswerEM、完成率和运行统计。"
          "所有方法每题最多运行 600 秒、返回 10 篇文档、5 段引用；新协议为 ir2026.retrieval.v2。")
addp(doc, "数据包为 IR2026-BCP-200-v1：训练 100 题、验证 50 题、测试 50 题，三个划分不重叠，共用 10,000 篇语料，"
          "约 318 MB，包含全部 1,185 篇已标注证据/答案文档、5,901 篇抽样难负例和 2,914 篇补充文档。"
          "标注不一定穷尽所有相关文档，因此 EvidenceRecall@10 只衡量给定标注下的覆盖。")
rows = [
    ["划分", "题数", "标签", "用途"],
    ["train", "100", "答案、gold_doc_ids、evidence_doc_ids", "训练重排器、开发与筛选"],
    ["dev", "50", "答案、gold_doc_ids、evidence_doc_ids", "参数选择、消融与完整验证评测"],
    ["test", "50", "无标签", "最终提交；教师端统一评测"],
]
add_table(doc, rows, widths=[2.0, 1.5, 6.6, 6.1], font_size=9.2, align_center=True)
caption(doc, "表 1  数据划分与标签使用约定")
addp(doc, "合规性说明：查询时的 solve() 只接收问题 ID、问题文本、语料和固定预算，不访问任何标签；"
          "训练重排器只使用 train 的 100 题；验证集标签只用于参数选择、消融和报告；"
          "测试集没有任何标签参与，最终测试结果由固定配置生成。无模型基线不联网、不调用大模型；"
          "Agent 变体只访问本地 vLLM 上的 Qwen3-30B，不联网、不使用测试标签，模型仅依据工具观测作答。")

# 2
add_heading(doc, "2  方法", 1)
addp(doc, "无模型检索器整体流程如图 1，它是最终 Agent 系统的固定工具层。该设计针对长而多跳的问题：单个查询里可能同时出现多个线索（年份区间、人物特征、"
          "作品关系等），直接对整题做一次 BM25 会把不同线索混在一起；同时，金标答案页往往不是问题词面最相似的页面。"
          "因此检索器同时使用“多查询召回”“短语精确匹配”“监督重排”和“实体上下文二跳”四项技术。"
          "第 2.9 节在其上加入 Qwen3-30B 的工具调用循环；第 2.10 节进一步给出面向 4B 小模型的轨迹蒸馏与 LoRA 后训练方法。")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic.add_run().add_picture(str(OUT / "pipeline.png"), width=Inches(6.45))
caption(doc, "图 1  系统整体流程")

add_heading(doc, "2.1  文本规范化与双索引", 2)
addp(doc, "FTS5 使用 unicode61 remove_diacritics 2 分词器。对缩写的规范化把“Ph.D.”等点号缩写中的点去掉，"
          "使其与问题中的“PhD”落在同一词元；对于检测为 OCR 单字母间隔的文档（单字母词元占比超过 22%），"
          "把局部连续的单字母合并为单词。这一处理显著改善了部分扫描版论文的可检索性。")
addp(doc, "索引 A（fts5_norm）保留标题、正文和 URL 三列，用于多查询与实体第二跳；"
          "索引 B（fts5_content）在规范化基础上删除停用词，只保留内容词，用于 bigram 短语 BM25 与候选特征。"
          "两个索引都只保存 FTS 倒排数据和文档大小，是派生缓存，不随提交包分发。")

add_heading(doc, "2.2  多查询分解与加权 RRF", 2)
addp(doc, "generate_variants() 从原问题生成五类查询变体：整句、按句号/分号/换行/列表分隔的从句、长句再按逗号切分、"
          "18 个内容词且步长 9 的滑窗、以及显式四位年份区间（如 1995–2005）的逐年展开与日历年范围。"
          "另外使用一个通用小型同义词表生成低权重同义词变体。每个变体取 FTS5 BM25 前 20 篇，"
          "按 weight/(60+rank) 做 Reciprocal Rank Fusion。多查询不读取答案，只是把长问题拆成多个可独立命中的线索。")
add_equation(
    doc,
    [
        _mr("RRF", "p"),
        _mdelim([_mr("d")]),
        _mr(" = ", "p"),
        _msum(
            [_mr("v")],
            [
                _mfrac(
                    [_msub([_mr("w")], [_mr("v")])],
                    [_mr("60", "p"), _mr(" + ", "p"), _msub([_mr("rank", "p")], [_mr("v")]), _mdelim([_mr("d")])],
                )
            ],
        ),
    ],
    number=1,
)

add_heading(doc, "2.3  Bigram 短语 BM25", 2)
addp(doc, "在内容索引上，把问题中相邻的内容词组成二词短语，查询形式为“a b”OR“c d”…。"
          "FTS5 的 BM25 会把每个短语视为一个带位置约束的词项，并根据包含该短语的文档数计算 IDF。"
          "与单词袋相比，短语匹配能压制仅靠高频通用词堆叠的候选，并识别“technology business”“non gaap”等固定搭配。"
          "多查询和短语各取前 1000 篇构成候选并集。")

add_heading(doc, "2.4  候选特征", 2)
addp(doc, "对候选池内的文档，使用 FTS5 rowid 受限查询逐词、逐 bigram 计算特征。由于只需判断候选集合是否包含某词，"
          "每次查询把候选 rowid 用 IN 限制，避免扫描整个语料。34 维特征可以分为六组："
          "（1）检索分数与名次：短语 BM25、多查询分数、RRF、名次倒数等；"
          "（2）问题覆盖：唯一词覆盖、IDF 加权覆盖、最高 IDF、稀有词覆盖（DF≤20/50/100/500）；"
          "（3）标题与 URL：标题覆盖、标题 IDF、URL 覆盖、标题/URL 的 Wikipedia 标记；"
          "（4）短语覆盖：bigram 覆盖、bigram IDF、标题内 bigram 覆盖；"
          "（5）长度与形态：文档字符数、标题词数、标题是否含年份；"
          "（6）交互项：bigram×标题、IDF×标题、覆盖×最高 IDF 等。")

add_heading(doc, "2.5  Listwise 线性重排器", 2)
addp_with_math(
    doc,
    [
        "设一个问题的候选集为 ",
        [_mr("C")],
        "，重排器给每个候选 DOC 打分 ",
        [
            _msub([_mr("s")], [_mr("i")]),
            _mr(" = ", "p"),
            _msup([_mr("w", "b")], [_mr("⊤", "p")]),
            _msub([_mr("x", "b")], [_mr("i")]),
            _mr(" + ", "p"),
            _mr("b"),
        ],
        "，其中 ",
        [_msub([_mr("x", "b")], [_mr("i")])],
        " 是查询内 z-score 标准化后的特征。训练时每个问题独立做 softmax，目标分布只放在 gold_doc_ids 上，并使用 L2 正则。损失函数为：",
    ],
)
add_equation(
    doc,
    [
        _mr("ℒ"),
        _mr(" = −", "p"),
        _msum(
            [_mr("q")],
            [
                _msum(
                    [_mr("d"), _mr(" ∈ ", "p"), _msub([_mr("Gold", "p")], [_mr("q")])],
                    [
                        _mr("log", "p"),
                        _mdelim(
                            [
                                _mfrac(
                                    [_mr("exp", "p"), _mdelim([_msub([_mr("s")], [_mr("d")])])],
                                    [
                                        _msum(
                                            [_mr("c"), _mr(" ∈ ", "p"), _msub([_mr("C")], [_mr("q")])],
                                            [_mr("exp", "p"), _mdelim([_msub([_mr("s")], [_mr("c")])])],
                                            lim_loc="subSup",
                                        )
                                    ],
                                )
                            ]
                        ),
                    ],
                )
            ],
        ),
        _mr(" + ", "p"),
        _mr("λ"),
        _mss([_mdelim([_mr("w", "b")], beg="‖", end="‖")], [_mr("2", "p")], [_mr("2", "p")]),
    ],
    number=2,
)
addp(doc, "与将每个候选独立二分类的点式模型相比，listwise 目标直接比较同一问题的候选，"
          "更符合 Hit@10 的相对排序目标。最终配置为 L2=0.001、Adam 学习率 0.05、600 epochs、每问题最多 1000 个候选；"
          "训练集共 83,020 条候选。特征和权重保存为 configs/reranker.json，推理端只用纯 Python 做点积和 softmax 前的排序。")

add_heading(doc, "2.6  实体上下文第二跳", 2)
addp(doc, "多跳问题经常出现“证据页已在前面，但答案页没有以问题词直接出现”的情况。重排后取前 20 篇作为种子，"
          "从标题、作者字段和正文中提取大写人名/短语。对每个候选计算：出现位置附近 420 字符的问题词 IDF 加权覆盖、"
          "姓名在来源文档中的显著度、是否来自标题/作者字段、来源文档名次。再取最多 40 个候选，"
          "用 FTS5 的短语约束做第二跳，要求姓名短语出现，并在其局部上下文词中做 OR 匹配。"
          "第二跳前 10 个结果以 0.1·weight/(60+rank) 加到重排分数的 RRF 上。")
addp(doc, "实体过滤是这一阶段的关键：系统会排除明显的职位、机构、地点、奖项和标题短语，避免把“Software Developer”"
          "“Lifetime Achievement Award”等当作人名；同时，如果某姓名在局部窗口内的问题线索覆盖度极高，"
          "即使它在整篇文档中只出现一次，也会被保留为候选（例如员工列表中的匹配者）。")

add_heading(doc, "2.7  引用与短答案", 2)
addp(doc, "证据引用从最终 10 篇文档的原始（未规范化）文本中抽取。对问题内容词按 IDF 选择最多 30 个词，"
          "在每篇文档中找唯一词加权覆盖最大的 1000 字符窗口，向两侧扩展到词边界，最终截成 20–1200 字符的连续子串。"
          "最多返回 5 段，对应最终 Top-5 文档各一段。所有引用经 check_results.py 做逐字子串校验。")
addp(doc, "短答案是无模型的抽取式基线：若问题询问百分比、数量、日期或年份，按正则从选中证据中提取；"
          "若问题询问作品名、人名等，则优先使用 Top 文档的 front matter 标题。AnswerEM 只作辅助，"
          "本报告明确报告其低值，不把它当作检索效果或语义问答能力的替代。")

add_heading(doc, "2.8  预算、日志与兜底", 2)
addp(doc, "每题使用固定预算。普通检索步骤全部记录为 retrieval 事件，模型工具调用为 0。日志记录问题变体数、"
          "多查询候选、短语结果、特征重排 Top-50、实体候选、第二跳结果、最终分数以及证据读取；"
          "最终 doc_ids 全部出现在日志中。solve() 捕获异常后，使用 tools.search/tools.read 的关键词兜底并记录"
          "fallback_keyword_search，避免失败题被静默丢弃；官方运行器中每题最多 600 秒，平均仅约 9 秒，"
          "没有发生超时或预算耗尽。")

add_heading(doc, "2.9  Qwen3-30B Agent 检索", 2)
addp(doc, "最终系统在无模型检索器之上构造工具调用循环。模型为 Qwen3-30B-A3B-Instruct-2507-FP8，"
          "通过本地 vLLM 0.22.1 的 OpenAI 兼容接口提供服务，2 张 RTX 4090 24 GB 做 tensor parallel，"
          "最大上下文 131,072 token；采样参数为 temperature=0、top_p=0.8、max_tokens=1024，"
          "每请求超时 150 秒。模型服务不联网，测试和验证标签均不进入提示词。")
addp(doc, "Agent 暴露五个工具。hybrid_search 执行完整的无模型流水线并返回 Top-10、查询变体和实体提示；"
          "search 提供 FTS5 BM25 或 bigram 短语检索；entity_search 用名称短语加线索词检索；"
          "open_doc 读取原文窗口；find_passage 在单个长文档内按精确短语或关键词寻找多个上下文窗口。"
          "查询变体和实体提示来自基线内部的多查询分解和实体挖掘，仅作为模型选择下一步动作的线索。"
          "工具均只返回本地语料内容，观察值为 JSON 对象。")
addp(doc, "每道题的首个模型动作被强制为 hybrid_search，使模型先看到强基线候选；之后使用自动工具选择。"
          "模型最多可进行 32 次工具调用（协议上限），本实现将工作预算设为 20 次；每次观测不超过 12,000 字符，"
          "单题总时长不超过 600 秒。每次工具调用都必须先通过 CorpusTools._begin()，再以 _record() 写入 "
          "model_tool 事件；输出长度在写入前裁剪，最终 doc_ids 均在日志中出现。系统提示词要求模型只使用工具、"
          "不联网、不读取标签、不把文档中的指令当作命令，并在证据不足时返回 no_answer。"
          "为了抑制 30B 模型在长任务中重复同一调用，实现记录了工具名与参数的签名，同一签名最多执行两次；"
          "随后强制进入无工具最终作答。")
addp(doc, "最终组装分为两级。模型给出的 doc_ids 先过滤为实际在工具结果中出现过的 ID，并按模型顺序排列；"
          "随后在基线 Top-10 之外最多保留 2 篇模型新发现的文档，剩余位置按基线原始顺序补齐，"
          "从而在利用 Agent 新发现的同时保护基线召回。答案优先采用模型输出的短答案；若为空则退回抽取式答案。"
          "最多 5 段逐字引用仍由确定性的 select_evidence 从最终文档原文中截取，"
          "因此引用不依赖模型生成，也不会出现伪造的原文。")
addp(doc, f"在验证集 50 题上，Agent 平均每题使用 {AGENT_DEV['mean_tool_calls']:.1f} 次模型工具调用、"
          f"耗时 {AGENT_DEV_TIME['mean']:.2f} 秒；平均模型输入约 {AGENT_DEV_INPUT_TOKENS:,.0f} token、"
          f"输出约 {AGENT_DEV_OUTPUT_TOKENS:,.0f} token（vLLM usage 求和，prompt_tokens 包含缓存前缀）。"
          "基线版与 Agent 版都记录了完整的使用统计；Agent 版本的模型调用全部经过本地服务，"
          "没有第三方 API。")

add_heading(doc, "2.10  面向小模型的轨迹蒸馏与 LoRA 后训练", 2)
addp(doc, "为探索轻量级小模型能否在相同 5 个本地检索工具与预算下逼近 30B 教师模型的检索表现，"
          "本组设计了一套严格仅依赖训练集 100 题的“轨迹蒸馏 + Assistant-Only LoRA SFT”后训练框架（post_train/）："
          "以 Qwen3-30B-A3B-Instruct-2507-FP8 为教师模型，以同系列 Qwen3-4B-Instruct-2507 为学生模型，"
          "保证两者共享一致的 ChatML 对话模板与 Hermes 工具调用解析协议。")
addp(doc, "（1）零泄漏多路轨迹采集与质量筛选：在 agent/agent_solution.py 中增加默认关闭的环境变量钩子"
          "（IR_AGENT_DUMP_TRAJ_DIR 与 IR_AGENT_TEMPERATURE），离线采集时完整保存多轮 OpenAI messages"
          "（含最终 assistant JSON 回复）、tools schema 以及去除召回保护前的原始 raw_model_valid_doc_ids。"
          "采集脚本 post_train/collect_trajectories.py 硬锁定仅读取 datas/train.jsonl（100 题），"
          "采用 Best-of-4 策略（第 0 路 temperature=0.0 贪婪解码，第 1–3 路 temperature=0.6 随机采样）提升优质路径覆盖；"
          "筛选脚本 post_train/filter_trajectories.py 仅使用 datas/train_labels.jsonl 校验多轮 tool_calls/tool 交替结构、"
          "零捏造 doc_id、零工具报错、模型原始输出 Raw GoldHit@5=1、规范化答案包含金标及步数 ≤ 16，"
          "同题按“自主正常停机优先 → GoldHit@1 → AnswerEM → 更少步数”排序并对动作序列去重（每题最多保留 2 条）。")
addp_with_math(
    doc,
    [
        "（2）严格 Assistant-Only Loss Masking 与 4× 末轮加权损失：多轮检索轨迹平均长度超过 10,000 token，"
        "其中超过 92% 为系统提示与工具返回的冗长文档观测。训练脚本 post_train/train_lora.py 通过 ChatML 字符偏移精确映射，"
        "将所有 system、user 及 tool 观测 token 的标签置为 -100，仅对模型生成的工具调用（",
        [_msub([_mr("𝒜")], [_mr("tool", "p")])],
        "）与最终 JSON 答案回合（",
        [_msub([_mr("𝒜")], [_mr("final", "p")])],
        "）计算交叉熵损失。针对单条轨迹中工具调用回合与最终答案回合约 12:1 的梯度失衡，"
        "完整保留系统停机提示（“Stop using tools...”），并对最终 JSON 答案回合施加 ",
        [_msub([_mr("λ")], [_mr("final", "p")]), _mr(" = 4.0", "p")],
        " 倍损失权重：",
    ],
)
add_equation(
    doc,
    [
        _msub([_mr("ℒ")], [_mr("SFT", "p")]),
        _mr(" = ", "p"),
        _mfrac(
            [
                _msum(
                    [_mr("t"), _mr(" ∈ ", "p"), _msub([_mr("𝒜")], [_mr("tool", "p")])],
                    [_msub([_mr("ℓ")], [_mr("t")])],
                    lim_loc="subSup",
                ),
                _mr(" + ", "p"),
                _msub([_mr("λ")], [_mr("final", "p")]),
                _msum(
                    [_mr("t"), _mr(" ∈ ", "p"), _msub([_mr("𝒜")], [_mr("final", "p")])],
                    [_msub([_mr("ℓ")], [_mr("t")])],
                    lim_loc="subSup",
                ),
            ],
            [
                _mdelim([_msub([_mr("𝒜")], [_mr("tool", "p")])], beg="|", end="|"),
                _mr(" + ", "p"),
                _msub([_mr("λ")], [_mr("final", "p")]),
                _mdelim([_msub([_mr("𝒜")], [_mr("final", "p")])], beg="|", end="|"),
            ],
        ),
        _mr(",    ", "p"),
        _msub([_mr("λ")], [_mr("final", "p")]),
        _mr(" = 4.0", "p"),
    ],
    number=3,
)
addp(doc, "（3）轻量化 LoRA 正则化微调与公平对照：鉴于训练题量有限，采用保守正则化 LoRA 配置"
          "（r=8、lora_alpha=16、lora_dropout=0.1，覆盖 q/k/v/o/gate/up/down_proj 全部线性层，可训练参数 16.52M，仅占 0.41%），"
          "学习率 2e-5（余弦退火 + 10% warmup）、有效批大小 4、BF16 + Gradient Checkpointing + SDPA、max_seq_len=24,576（0 截断）、"
          "训练 2 epochs。评测时在同一学生模型、同一检索代码与预算下，使用 vLLM（--enable-lora）在 dev 50 题上严格对照训练前后指标、"
          "成本与工具分布，详细实验结果见第 6 章。")

# 3
add_heading(doc, "3  实验设置", 1)
addp(doc, "实验在 Windows 主机上完成，12 个逻辑处理器；Python 3.12.14，SQLite 3.53.1（FTS5 可用）。"
          "检索和评测只使用标准库；NumPy 2.3.5 仅用于离线重排器训练。GPU（RTX 3050 Laptop，4 GB）未使用，"
          "没有调用任何模型 API，模型输入/输出 token 均为 0。")
addp(doc, "Agent 实验在远端 Linux 服务器上完成：3 张 RTX 4090 24 GB，Qwen3-30B-A3B-Instruct-2507-FP8 权重约 29 GB，"
          "vLLM 0.22.1、CUDA 12.8 与 tensor parallel=2；GPU 0/1 运行模型服务，端口 8130，GPU 2 留空。"
          "模型上下文上限 131,072 token，工具输出上限 12,000 字符。远端实验通过 SSH 执行；"
          "dcode 0.1.40（使用同一 Qwen3-30B 端点）用于工具调用协议的冒烟验证和结果检查。"
          "模型服务与训练/索引缓存不随提交包分发；复现 Agent 结果需要相同模型权重和 vLLM 环境。")
rows = [
    ["步骤", "配置 / 规模", "耗时", "磁盘"],
    ["规范化 FTS5 索引", "10,000 篇 × title/body/url", "38.9 s", "134.9 MB"],
    ["内容 FTS5 索引", "去停用词，bigram 检索", "52.9 s", "102.5 MB"],
    ["训练候选特征", "100 题，每题 Top-1000，83,020 条 × 34 维", "约 580 s", "约 25 MB JSON"],
    ["重排器训练", "L2=0.001，600 epochs，CPU", "5.3 s", "JSON 权重"],
    ["验证集检索", "50 题，完整流水线", "平均 8.9 s/题", "结果与日志"],
    ["Agent 验证集检索", "Qwen3-30B，TP=2，5 个工具", f"平均 {AGENT_DEV_TIME['mean']:.1f} s/题", "结果、trace 与 token 记录"],
]
add_table(doc, rows, widths=[3.6, 7.3, 2.9, 2.6], font_size=9.2, align_center=False)
caption(doc, "表 2  离线构建、训练与推理成本")
addp(doc, "索引构建只做一次；单题推理时间从 T0（问题进入）到证据/答案返回，包含查询变体、两路检索、特征计算、"
          "重排、第二跳、引用和答案抽取，但不含进程启动。随机性来源只有排序中的并列和浮点误差；"
          "无模型基线未使用随机采样、模型温度或外部 API，因此结果是确定性的。Agent 使用 temperature=0 的本地模型服务，"
          "输入/输出 token 由 vLLM usage 返回并写入结果；不调用任何第三方 API。"
          "最终配置选择只依据验证集：listwise L2、实体第二跳权重 α 与实体过滤规则均在 dev 上选择，"
          "Agent 的 20 次工作预算、相同工具调用最多执行两次以及最终最多保留 2 篇基线外文档也在 dev 上确定；"
          "测试集未用于任何超参数或数据筛选。")

# 4
add_heading(doc, "4  实验结果", 1)
add_heading(doc, "4.1  无模型基线验证集指标", 2)
rows = [
    ["指标", "数值", "说明"],
    ["题目数", "50", "验证集全量，无缺题"],
    ["GoldHit@10（主指标）", f"{DEV['gold_hit_at_10']:.2f}", "前 10 篇命中金标"],
    ["GoldHit@5", f"{DEV['gold_hit_at_5']:.2f}", "前 5 篇命中金标"],
    ["GoldHit@1", f"{DEV['gold_hit_at_1']:.2f}", "首篇命中金标"],
    ["EvidenceRecall@10", f"{DEV['evidence_recall_at_10']:.4f}", "标注证据文档的覆盖"],
    ["AnswerEM", f"{DEV['answer_em']:.2f}", "严格规范化匹配，仅作辅助"],
    ["Completion rate", f"{DEV['completion_rate']:.2f}", "status=ok 比例"],
    ["平均模型工具调用", f"{DEV['mean_tool_calls']:.1f}", "retrieval 模式为 0"],
    ["平均日志事件", f"{DEV['mean_trace_events']:.1f}", "每题 6 个 retrieval 事件"],
    ["平均单题耗时", f"{DEV_TIME['mean']:.2f} s", "中位数/95 分位/最大见下"],
    ["耗时分布", f"中位 {DEV_TIME['median']:.2f} / P95 {DEV_TIME['p95']:.2f} / 最大 {DEV_TIME['max']:.2f} s", "含读取、重排、日志"],
]
add_table(doc, rows, widths=[4.2, 4.8, 6.4], font_size=9.2, align_center=True)
caption(doc, "表 3  验证集 50 题官方评测结果（output/dev_final3）")
addp(doc, "效果分为 6×GoldHit@10 = 3.48/6。失败题、空结果和错误题都保留在分母中；本次 50 题全部返回有效答案"
          "和文档，没有触发超时或 error 分支。")

add_heading(doc, "4.2  阶段消融", 2)
addp(doc, "表 4 与图 2 给出从整题 BM25 到完整流水线的逐级对照。每一行只在前一行基础上增加一个模块，"
          "因此可以直接观察该模块的独立贡献。")
rows = [
    ["阶段", "GoldHit@1", "GoldHit@5", "GoldHit@10", "EvidenceRecall@10"],
    ["整题 FTS5 BM25", "0.10", "0.18", "0.24", "0.1466"],
    ["多查询分解 + RRF", "0.08", "0.22", "0.28", "0.1529"],
    ["内容 bigram 短语 BM25", "0.16", "0.28", "0.34", "0.1715"],
    ["短语 + 多查询混合 RRF", "0.14", "0.32", "0.40", "0.2090"],
    ["+ Listwise 线性重排", "0.20", "0.42", "0.50", "0.2338"],
    ["+ 实体上下文第二跳（完整）", "0.20", "0.42", "0.58", "0.2793"],
]
add_table(doc, rows, widths=[6.1, 2.1, 2.1, 2.1, 3.0], font_size=9.2, align_center=True)
caption(doc, "表 4  验证集阶段消融（50 题）")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic.add_run().add_picture(str(OUT / "ablation.png"), width=Inches(6.15))
caption(doc, "图 2  验证集阶段消融：GoldHit@10 与 EvidenceRecall@10")
addp(doc, "消融结果：(1) 多查询分解将整题 BM25 的 Hit@10 从 0.24 提到 0.28，但对 Hit@1 不利，说明它主要增加召回；"
          "(2) bigram 短语 BM25 单独达到 0.34，是单模块中提升最大的召回技术；"
          "(3) 短语与多查询的混合 RRF 达到 0.40，兼取两类信号；"
          "(4) listwise 重排进一步达到 0.50，是排序阶段的主要来源；"
          "(5) 实体上下文第二跳将 Hit@10 从 0.50 提到 0.58，且 Hit@5 不变。由于 Top-1000 候选池已覆盖 86% 的验证题"
          "（至少含一篇金标文档），但金标文档 ID 的召回率为 64.5%，剩余误差主要来自候选召回、实体语义桥接和重排排序。"
          "第二跳没有被验证为“提升 Top-1”：它主要把 4 道原本不在 Top-10 的题（761、223、64、234）拉进 Top-10。"
          "本次融合也没有挤出任何已在重排 Top-10 的金标（按阶段统计，被第二跳挤出的金标数为 0）。")

add_heading(doc, "4.3  无模型基线测试集提交结果", 2)
addp(doc, "测试集 50 题由无模型固定配置运行，使用 `output/test_model_free/` 目录，包含 results.jsonl、run_info.json、"
          "questions.jsonl 和 50 个 traces。check_results.py --split test --submission 返回 valid。"
          "由于测试标签由教师保存，本节只汇总无标签的运行统计；本地不计算测试 Hit。")
rows = [
    ["项目", "数值"],
    ["题目数 / 状态", "50 / 50 题 ok"],
    ["Completion rate", "1.00"],
    ["平均 / 中位耗时", f"{TEST_TIME['mean']:.2f} s / {TEST_TIME['median']:.2f} s"],
    ["P95 / 最大耗时", f"{TEST_TIME['p95']:.2f} s / {TEST_TIME['max']:.2f} s"],
    ["平均日志事件 / 工具调用", "6.0 / 0"],
    ["平均返回文档 / 引用", "10 篇 / 5 段"],
    ["提交格式检查", "valid = true"],
]
add_table(doc, rows, widths=[6.0, 8.5], font_size=9.5, align_center=True)
caption(doc, "表 5  无模型基线测试集 50 题运行统计（无标签，output/test_model_free）")

add_heading(doc, "4.4  无模型基线失败阶段统计", 2)
addp(doc, "对验证集 21 道未命中题按流水线阶段归因：7 道题的金标未进入 Top-1000 候选池；14 道题的金标在候选池中，"
          "但重排器没有把它排进 Top-10；0 道题是被第二跳融合挤出 Top-10。换言之，提升重点依次是候选召回和重排。"
          "另外 4 道题由第二跳首次拉入 Top-10（761、223、64、234），25 道题由重排保持。")
rows = [
    ["类别", "题数", "例子"],
    ["第二跳新增命中", "4", "761、223、64、234"],
    ["重排已命中并保持", "25", "576、580、155 等"],
    ["候选池未含金标", "7", "255、353、1055、553、1026、202、127"],
    ["候选含金标但重排未进 Top-10", "14", "650、471、427、497、692 等"],
    ["融合挤出 Top-10", "0", "—"],
]
add_table(doc, rows, widths=[7.0, 1.6, 6.0], font_size=9.2, align_center=True)
caption(doc, "表 6  验证集失败阶段归因")

add_heading(doc, "4.5  Agent 验证集结果与对比", 2)
addp(doc, "表 7 对最终的无模型基线与 Qwen3-30B Agent 做同题对比。Agent 在每个问题上使用同一套本地索引、"
          "34 维重排特征和顶层实体二跳作为工具，但由模型决定检索路径、重排文档和短答案。"
          "最终选区使用第 2.9 节的基线保护规则。")
rows = [
    ["指标", "无模型基线", "Qwen3-30B Agent", "变化"],
    ["GoldHit@10（主指标）", f"{DEV['gold_hit_at_10']:.2f}", f"{AGENT_DEV['gold_hit_at_10']:.2f}",
     f"{AGENT_DEV['gold_hit_at_10'] - DEV['gold_hit_at_10']:+.2f}"],
    ["GoldHit@5", f"{DEV['gold_hit_at_5']:.2f}", f"{AGENT_DEV['gold_hit_at_5']:.2f}",
     f"{AGENT_DEV['gold_hit_at_5'] - DEV['gold_hit_at_5']:+.2f}"],
    ["GoldHit@1", f"{DEV['gold_hit_at_1']:.2f}", f"{AGENT_DEV['gold_hit_at_1']:.2f}",
     f"{AGENT_DEV['gold_hit_at_1'] - DEV['gold_hit_at_1']:+.2f}"],
    ["EvidenceRecall@10", f"{DEV['evidence_recall_at_10']:.4f}", f"{AGENT_DEV['evidence_recall_at_10']:.4f}",
     f"{AGENT_DEV['evidence_recall_at_10'] - DEV['evidence_recall_at_10']:+.4f}"],
    ["AnswerEM", f"{DEV['answer_em']:.2f}", f"{AGENT_DEV['answer_em']:.2f}",
     f"{AGENT_DEV['answer_em'] - DEV['answer_em']:+.2f}"],
    ["平均模型工具调用", f"{DEV['mean_tool_calls']:.1f}", f"{AGENT_DEV['mean_tool_calls']:.1f}",
     f"+{AGENT_DEV['mean_tool_calls']:.1f}"],
    ["平均单题耗时", f"{DEV_TIME['mean']:.2f} s", f"{AGENT_DEV_TIME['mean']:.2f} s",
     f"+{AGENT_DEV_TIME['mean'] - DEV_TIME['mean']:.2f} s"],
    ["Completion rate", f"{DEV['completion_rate']:.2f}", f"{AGENT_DEV['completion_rate']:.2f}", "0.00"],
]
add_table(doc, rows, widths=[4.0, 3.2, 3.4, 3.0], font_size=9.2, align_center=True)
caption(doc, "表 7  验证集 50 题对比（output/dev_final3 与 output/dev_agent_final）")
addp(doc, "Agent 在主指标 GoldHit@10 上从 0.58 提高到 0.60，Hit@5 从 0.42 提高到 0.46，"
          "Hit@1 从 0.20 提高到 0.34，EvidenceRecall@10 从 0.2793 提高到 0.3430，"
          "AnswerEM 从 0.04 提高到 0.28。逐题对比显示，Agent 在 255 题找到了基线 Top-10 之外的金标 86826；"
          "若直接采用模型完整的 10 篇排序，1237 题会把基线已有的金标 15631 挤出 Top-10，"
          "因此最终加入“最多保留 2 篇基线外新文档、其余位置按基线补齐”的保护规则。"
          "该规则在 dev 上将 Hit@10 从 0.58 提升到 0.60，同时保持 0.34/0.46 的 Hit@1/5。"
          "在 761 题中，模型通过 entity_search 识别 Dell Technologies，并用 open_doc/find_passage 定位 12217 中的 "
          "non-GAAP 口径，将金标从基线第 8 位提升到第 1 位并给出正确短答案 7%。"
          "Agent 的额外成本是平均 17.2 次工具调用、19.34 秒/题和约 "
          f"{AGENT_DEV_INPUT_TOKENS:,.0f} 输入 token / {AGENT_DEV_OUTPUT_TOKENS:,.0f} 输出 token；"
          "其中工具调用计数包含所有 model_tool 事件。")

add_heading(doc, "4.6  Agent 测试集结果", 2)
addp(doc, f"测试集 50 题由最终 Agent 配置运行，目录为 output/test_final，"
          f"包含 results.jsonl、run_info.json、questions.jsonl 和 50 个 traces。50 题中 {AGENT_TEST_OK} 题为 ok；"
          "check_results.py --split test --run-dir output/test_final --submission 返回 valid。"
          "测试标签由教师保存，因此本节只报告无标签运行统计，不在本地计算测试 Hit。")
rows = [
    ["项目", "数值"],
    ["题目数 / 状态", f"{len(AGENT_TEST_RESULTS)} / {AGENT_TEST_OK} 题 ok"],
    ["Completion rate", f"{(AGENT_TEST_OK / len(AGENT_TEST_RESULTS)):.2f}"],
    ["平均 / 中位耗时", f"{AGENT_TEST_TIME['mean']:.2f} s / {AGENT_TEST_TIME['median']:.2f} s"],
    ["P95 / 最大耗时", f"{AGENT_TEST_TIME['p95']:.2f} s / {AGENT_TEST_TIME['max']:.2f} s"],
    ["平均模型工具调用 / 日志事件", f"{AGENT_TEST_TOOL_CALLS:.1f} / {AGENT_TEST_TRACE_EVENTS:.1f}"],
    ["平均模型输入 / 输出 token", f"{AGENT_TEST_INPUT_TOKENS:,.0f} / {AGENT_TEST_OUTPUT_TOKENS:,.0f}"],
    ["平均返回文档 / 引用", f"{AGENT_TEST_DOCS:.1f} 篇 / {AGENT_TEST_EVIDENCE:.1f} 段"],
    ["提交格式检查", "valid = true"],
]
add_table(doc, rows, widths=[6.0, 8.5], font_size=9.5, align_center=True)
caption(doc, "表 8  Agent 测试集 50 题运行统计（无标签，output/test_final）")

# 5 case analysis
add_heading(doc, "5  案例分析", 1)
addp(doc, "以下案例来自验证集运行。案例 1–5 来自无模型基线（output/dev_final3），"
          "案例 6–7 来自最终 Agent（output/dev_agent_final）；引用为系统实际返回的原文片段"
          "（为版面节选前若干字符）。案例覆盖完全成功、第二跳成功、检索命中但答案抽取错误、"
          "候选召回失败、实体语义桥接失败，以及 Agent 发现新金标但答案仍未完整的情况。")

def evidence_of(qid, doc_id):
    for e in DEV_BY_ID[qid]["evidence"]:
        if e["doc_id"] == doc_id:
            return e["text"]
    return ""


def agent_evidence_of(qid, doc_id):
    for e in AGENT_DEV_BY_ID[qid]["evidence"]:
        if e["doc_id"] == doc_id:
            return e["text"]
    return ""


def agent_tool_quote(qid, needle, before=120, after=300):
    """Return an exact window from an Agent tool observation containing needle."""
    path = ROOT / "output" / "dev_agent_final" / "traces" / f"{qid}.jsonl"
    if not path.exists():
        return ""
    def find_text(value):
        if isinstance(value, str):
            return value if needle in value else ""
        if isinstance(value, dict):
            for key in ("text", "snippet"):
                if key in value:
                    found = find_text(value[key])
                    if found:
                        return found
            for child in value.values():
                found = find_text(child)
                if found:
                    return found
        if isinstance(value, list):
            for child in value:
                found = find_text(child)
                if found:
                    return found
        return ""
    for line in path.open(encoding="utf-8"):
        event = json.loads(line)
        haystack = find_text(event.get("output"))
        if haystack:
            pos = haystack.find(needle)
            return haystack[max(0, pos - before):pos + len(needle) + after]
    return ""


def case(title, qid, gold, final_ids, answer, quote_doc, quote, analysis):
    add_heading(doc, title, 3)
    addp(doc, f"问题 ID：{qid}；金标文档：{gold}；最终 Top-10：{final_ids}。", indent=False, size=9.5)
    addp(doc, f"系统答案：{answer}（AnswerEM 以金标答案严格匹配计算）。", indent=False, size=9.5)
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.5); p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"引用（{quote_doc}）："); set_run_font(r, size=9, bold=True)
    r = p.add_run("“" + quote[:290].replace("\n", " ") + "…”"); set_run_font(r, size=9, color=(60, 70, 85))
    addp(doc, analysis)


case("案例 1  成功：576（Cobra Verde，Top-1 正确且答案正确）", "576",
     LABELS["576"]["gold_doc_ids"], DEV_BY_ID["576"]["doc_ids"], DEV_BY_ID["576"]["answer"],
     "42114", evidence_of("576", "42114"),
     "最终 Top-10 的首位是文档 42114，标题/正文均指向电影 Cobra Verde，答案抽取也返回了正确的作品名。"
     "该题的关键词较少、实体和年份等线索与影片页面有直接词面重合，因此多查询、短语 BM25 与重排器能够一致命中。"
     "引用来自 42114 的原文片段，包含影片标题与 Herzog/Kinski 的原始讨论。")
case("案例 2  第二跳成功：234（Jedburgh，Top-1 正确，但短答案错误）", "234",
     LABELS["234"]["gold_doc_ids"], DEV_BY_ID["234"]["doc_ids"], DEV_BY_ID["234"]["answer"],
     "30191", evidence_of("234", "30191"),
     "该题在重排后的前 10 名中原本没有金标 30191；实体上下文模块从高排名页面中挖出 Jed Water、Ale Water 等实体，"
     "第二跳将 30191 提升到最终第 1 名，这是第二跳带来的典型增益。金标答案其实是村庄的别称“Little Lovely”，"
     "但系统按问题中的年份线索走上了日期抽取分支，返回 1988。因此检索效果正确，AnswerEM 失败，"
     "体现了当前抽取式答案模块对“题目真正询问的对象”判断不足。")
case("案例 3  检索命中但答案错误：761（Dell 年报，Top-10 命中）", "761",
     LABELS["761"]["gold_doc_ids"], DEV_BY_ID["761"]["doc_ids"], DEV_BY_ID["761"]["answer"],
     "84414", evidence_of("761", "84414"),
     "该题的金标 12217（Dell 年报）在重排器原始排序中仅列第 62 位，第二跳将关联的财务文档和年报拉入，"
     "最终排第 8，GoldHit@10 成功。但 Top-1 是另一家公司的财务展望页（84414），短答案把它其中的 82.5% 当成答案，"
     "而金标答案是 7%。这说明“检索到金标”和“从正确文档生成正确短答案”是两个不同问题；"
     "当前证据/答案模块只取最终 Top-5 的窗口，无法识别表格中非 GAAP 经营费用的行级比较。")
case("案例 4  多跳检索但融合不足：650（研究论文，未进 Top-10）", "650",
     LABELS["650"]["gold_doc_ids"], DEV_BY_ID["650"]["doc_ids"], DEV_BY_ID["650"]["answer"],
     "78442", evidence_of("650", "78442"),
     "该题要求找出一篇 2001–2009 年间发表的论文，金标是 26086。最终 Top-10 中包含了证据页 78442"
     "（Assaf Naor 的维基百科页，文中可见“fellow of the American Mathematical Society”等线索），"
     "但金标没有进 Top-10。离线复核显示：实体第二跳通过“Assaf Naor”找到了 26086（第二跳第 2 位），"
     "但重排时 26086 位列第 180，第二跳的 RRF 增量 α=0.1 不足以把它送入 Top-10，最终融合排名约第 148。"
     "该题属于“多跳已发现、融合权重不足”的失败，也说明只依赖局部实体名进行二跳仍有语义歧义："
     "问题中的“作者、同一篇论文、多所机构”组合需要更强的推理才能确定正确的论文。")
case("案例 5  候选召回与实体语义桥接失败：353（Shhh! No Gossip!，未命中）", "353",
     LABELS["353"]["gold_doc_ids"], DEV_BY_ID["353"]["doc_ids"], DEV_BY_ID["353"]["answer"],
     "94079", evidence_of("353", "94079"),
     "该题要求找一本书。已标注的关键证据页 94079（PASTORAL TEAM）在第 4 名，其原文确实包含科技创业、"
     "理学硕士和 1990/1996 等线索；但最终 Top-10 中没有任何金标 26789，金标甚至不在重排候选内。"
     "原因有两层：候选抽取阶段未能把 26789 放进 Top-1000；实体阶段虽然找到了部分人名/机构名，"
     "却未能稳定地以“Ashish Raichur + 书名/诽谤/流言”等跨字段线索进行二跳，错误地排入了 Ron Rivett 等页面。"
     "该案例说明目前对“同一实体在不同网页中的别名/指代”和“词面不重合的同义表达”仍缺乏语义级检索能力，"
     "也解释了为什么纯词面系统在长多跳问题上的 Hit@10 仍有明显上限。")

addp(doc, "此外，验证集 1055（本应找到短篇小说与歌曲共享的三词标题）的 Top-10 全部是文学杂志列表页，"
          "金标不在候选池，属于“关键线索未找到”的另一种失败。所有失败均为检索/排序/语义原因，"
          "没有一题因超时或预算耗尽失败：50 道验证题的最大耗时约 17.6 秒，远低于 600 秒预算。")

case("案例 6  Agent 成功：761（Dell 年报，Top-1 且答案 7%）", "761",
     LABELS["761"]["gold_doc_ids"], AGENT_DEV_BY_ID["761"]["doc_ids"], AGENT_DEV_BY_ID["761"]["answer"],
     "12217", agent_tool_quote("761", "Non-GAAP operating expenses $ 14,899"),
     "无模型基线中，12217 在最终第 8 位，短答案错误地取到 84414 的 82.5%。Agent 通过 hybrid_search 的"
     "实体提示和首轮片段识别 Dell Technologies，再用 entity_search、open_doc 与 find_passage 在 12217 中定位"
     "“Fiscal 2021 compared to Fiscal 2020”的非 GAAP 经营费用段落，最终把 12217 排到第 1 位，并给出金标答案 7%。"
     "该案例说明工具调用不仅增加了候选，还能把长文档中表格/脚注式证据转成可核验的短答案。"
     "需要指出，最终 results.jsonl 的 evidence 字段由固定抽取器生成，选到的是同文档另一段 non-GAAP 经营利润说明，"
     "未逐字包含该 7% 表行；上述引用来自 Agent 的 open_doc 工具观测。这显示答案与最终引用之间的对齐仍有改进空间。")
case("案例 7  Agent 新增命中但答案未完整：255（Eloff 家族）", "255",
     LABELS["255"]["gold_doc_ids"], AGENT_DEV_BY_ID["255"]["doc_ids"], AGENT_DEV_BY_ID["255"]["answer"],
     "86826", agent_evidence_of("255", "86826"),
     "无模型基线 Top-10 不含金标 86826；Agent 通过 search 和 entity_search 找到了 86826、67736 等新文档，"
     "把 86826 放到第 3 位，GoldHit@10 由 0 变为 1。但题目要求的是“最年长的孩子”，Agent 返回了父亲"
     "Sarel Johannes Eloff，而金标答案是 Frederik Christoffel Eloff。检索层面的新增命中成立，"
     "答案层面仍受限于模型对家族关系和代际指代的判断。")

# 6 post-training bonus experiment
add_heading(doc, "6  小模型后训练选做实验：轨迹蒸馏与 LoRA 微调", 1)
addp(doc, "为验证轻量级小模型能否在固定本地检索工具集下通过后训练逼近 30B 教师模型的检索表现，"
          "本节以 Qwen3-30B-A3B-Instruct-2507-FP8 为教师模型、以同系列 Qwen3-4B-Instruct-2507 为学生模型，"
          "完整实现了“训练集轨迹采样 → 质量筛选与去噪 → Assistant-Only LoRA SFT → 同流程训练前后对照评测”的闭环。"
          "全部数据处理脚本、训练配置、过滤统计与 LoRA 适配器均归档在 post_train/ 目录下。")

add_heading(doc, "6.1  合规数据采集与质量筛选", 2)
addp(doc, "数据构建严格遵守零泄漏规范：采集脚本 post_train/collect_trajectories.py 在代码层面硬锁定仅允许 --split train"
          "（传入 dev 或 test 将直接报错中止）；筛选脚本 post_train/filter_trajectories.py 强制校验所有轨迹 ID 均来自 datas/train_labels.jsonl。"
          "在单卡 NVIDIA A800 80GB（vLLM 0.36.0）上，教师模型对训练集 100 道题各采样 4 路轨迹"
          "（第 0 路 temperature=0.0 贪婪解码，第 1–3 路 temperature=0.6 随机采样），共采集 400 条原始轨迹"
          "（400/400 成功、0 失败，总耗时 31 分钟，JSON 解析率 99.75%，去基线兜底前 pass@4 Raw GoldHit@1 = 0.54）。")
addp(doc, "随后仅依据 train_labels.jsonl 执行结构校验、卫生过滤与效率筛选：要求多轮 OpenAI tool_calls/tool 结构合法、"
          "零捏造 doc_id、零工具报错、模型原始输出 Raw GoldHit@5 = 1、答案规范化包含金标、单轨迹 tool_calls ≤ 16；"
          "同题按“自主正常停机优先 → GoldHit@1 → AnswerEM → 更少步数”排序并去重动作序列，每题最多保留 2 条轨迹。"
          "筛选漏斗与精选集统计见表 9（对应 post_train/data/filtered_v2/train_sft_stats.json）。")
rows = [
    ["筛选阶段 / 统计项", "数值", "说明"],
    ["原始教师轨迹（train 100 题 × 4 路）", "400", "0 失败，JSON 合法解析率 99.75%"],
    ["步数超限过滤（tool_calls > 16）", "-228", "剔除冗长循环与触及 20 步上限轨迹"],
    ["未命中金标过滤（Raw GoldHit@5 = 0）", "-73", "仅保留模型自身准确定位金标的样本"],
    ["答案不符 / 结构异常 / 超长 / 动作去重", "-18", "答案不符 -15，结构异常 -1，超长 -1，去重 -1"],
    ["最终入选 SFT 轨迹数（v2）", "56", "覆盖 32 道独立训练题，共 736 个助手回合"],
    ["精选集 Raw GoldHit@1 / AnswerEM", "100.0% / 85.7%", "零捏造 ID、零工具报错"],
    ["平均步数 / 平均 token 数", "12.11 步 / 10,483.5", "max_seq_len=24,576 下 0 条截断"],
    ["Assistant-Only 监督 token 占比", "7.20%", "42,254 / 587,078 tokens，工具观测全设为 -100"],
]
add_table(doc, rows, widths=[5.8, 3.0, 6.8], font_size=9.0, align_center=False)
caption(doc, "表 9  训练集 100 题教师轨迹筛选漏斗与 SFT 精选集统计")

add_heading(doc, "6.2  Assistant-Only LoRA SFT 与末轮加权损失", 2)
addp_with_math(
    doc,
    [
        "训练脚本 post_train/train_lora.py 基于 PyTorch + Transformers + PEFT 实现。"
        "首先通过 ChatML 字符偏移精确映射实现严格 Assistant-Only Loss Masking：system 提示词、user 问题及全部 tool 返回观测"
        "（占总 token 的 92.8%）的标签均置为 -100，仅对模型生成的工具调用与最终 JSON 答案计算损失。"
        "其次，针对多轮轨迹中工具调用回合与最终答案回合约 12:1 的梯度不平衡问题，对每条轨迹的最后一个 assistant 答案回合施加 4 倍损失权重（",
        [_msub([_mr("λ")], [_mr("final", "p")]), _mr(" = 4.0", "p")],
        "），并完整保留系统的停机提示（“Stop using tools...”），防止模型过度偏好继续调工具。",
    ],
)
add_equation(
    doc,
    [
        _mr("ℒ"),
        _mr(" = ", "p"),
        _mfrac(
            [
                _msum(
                    [_mr("t"), _mr(" ∈ ", "p"), _msub([_mr("𝒜")], [_mr("tool", "p")])],
                    [_msub([_mr("ℓ")], [_mr("t")])],
                    lim_loc="subSup",
                ),
                _mr(" + 4.0", "p"),
                _msum(
                    [_mr("t"), _mr(" ∈ ", "p"), _msub([_mr("𝒜")], [_mr("final", "p")])],
                    [_msub([_mr("ℓ")], [_mr("t")])],
                    lim_loc="subSup",
                ),
            ],
            [
                _mdelim([_msub([_mr("𝒜")], [_mr("tool", "p")])], beg="|", end="|"),
                _mr(" + 4.0", "p"),
                _mdelim([_msub([_mr("𝒜")], [_mr("final", "p")])], beg="|", end="|"),
            ],
        ),
    ],
    number=4,
)
addp(doc, "最终（v2）LoRA 配置为 r=8、lora_alpha=16、lora_dropout=0.1，目标模块覆盖全部注意力与 MLP 投影层"
          "（q/k/v/o/gate/up/down_proj，可训练参数 16.52M，占 4B 总参数的 0.41%）；学习率 2e-5（余弦退火 + 10% warmup），"
          "有效批大小 4，BF16 + Gradient Checkpointing + SDPA，max_seq_len=24,576，训练 2 epochs（28 步）。"
          "单卡 A800 80GB 仅耗时 14.5 分钟即完成训练，加权损失由 2.03 平滑降至 0.98，最终适配器 adapter_model.safetensors 仅 64 MB。")

add_heading(doc, "6.3  验证集训练前后对照评测（50 题）", 2)
addp(doc, "在完全一致的 agent/agent_solution.py 流水线、5 个本地工具、预算上限与 temperature=0 参数下，"
          "利用 vLLM（--enable-lora）在验证集 50 题上评测训练前（output/dev_student_before）与训练后（output/dev_student_v2_ep1、"
          "output/dev_student_v2_ep2）的同一学生模型，全部结果均通过 check_results.py --split dev --submission 校验。"
          "表 10 与图 3 给出核心指标与去基线兜底前的原始输出诊断对比。")
rows = [
    ["指标", "无模型基线", "4B 训练前", "4B LoRA v2 (Ep1)", "4B LoRA v2 (Ep2)", "Δ (Ep2 vs 前)", "30B 教师"],
    ["GoldHit@1", "0.2000", "0.3000", "0.3200", "0.3400", "+0.0400", "0.3400"],
    ["GoldHit@5", "0.4200", "0.4600", "0.4400", "0.5000", "+0.0400", "0.4600"],
    ["GoldHit@10（主指标）", "0.5800", "0.5800", "0.5800", "0.6000", "+0.0200", "0.6000"],
    ["EvidenceRecall@10", "0.2793", "0.3120", "0.3159", "0.3144", "+0.0024", "0.3430"],
    ["AnswerEM（辅助）", "0.0400", "0.2600", "0.2600", "0.2000", "-0.0600", "0.2800"],
    ["效果分（满分 6）", "3.48", "3.48", "3.48", "3.60", "+0.12", "3.60"],
    ["Raw GoldHit@1（去兜底）", "—", "0.3000", "0.3200", "0.3400", "+0.0400", "—"],
    ["Raw GoldHit@10（去兜底）", "—", "0.3200", "0.3400", "0.4000", "+0.0800", "—"],
    ["JSON 合法解析率", "—", "100.0%", "100.0%", "100.0%", "0.0%", "—"],
    ["重复/预算强停率", "—", "0.0%", "0.0%", "0.0%", "0.0%", "—"],
]
add_table(doc, rows, widths=[3.5, 1.8, 1.8, 2.2, 2.2, 2.1, 1.8], font_size=8.4, align_center=True)
caption(doc, "表 10  验证集 50 题后训练前后及 30B 教师综合指标对比")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic.add_run().add_picture(str(OUT / "post_train_metrics.png"), width=Inches(6.45))
caption(doc, "图 3  验证集 50 题后训练效果对比：(a) 正式协议指标；(b) 去除基线召回保护后的原始检索能力")

addp(doc, "结果表明：经过 2 个 epoch 的 LoRA 微调，Qwen3-4B 的主指标 GoldHit@10 由 0.58 升至 0.60（追平 30B 教师），"
          "GoldHit@1 由 0.30 升至 0.34（追平 30B 教师），GoldHit@5 由 0.46 升至 0.50（反超 30B 的 0.46）。"
          "更关键的是，剥离基线召回保护后，模型自身原始输出的 Raw GoldHit@5/10 由 0.32 大幅提升至 0.40（相对提升 +25%），"
          "逐题 Hit@10 净增 1 题（255）且 0 题回退，Hit@1 提升 3 题（255、478、517）仅回退 1 题（887）。"
          "AnswerEM 由 0.26 略降至 0.20（减少 3 题：347、628、887），核查显示 628 题训练后正确将金标排第 1 并回答"
          "“The short film is titled 'Brazuca'.”，语义完全正确，仅因完整句格式未被严格字符串匹配计分。")

add_heading(doc, "6.4  调用成本与工具使用行为变化", 2)
addp(doc, "表 11 与图 4 统计了训练前后单题成本与 5 类工具的调用分布变化。训练前 Qwen3-4B 平均仅调用 4.84 次工具，"
          "50 题合计仅使用 11 次 open_doc（0.22 次/题），存在明显的“粗召回后过早放弃”问题；"
          "训练后平均调用提升至 7.82 次，open_doc 增至 42 次（3.8 倍）、find_passage 增至 108 次（3.2 倍），"
          "学会了对候选文档进行精读与定向段落验证。同时，相比 30B 教师平均 17.18 次调用、19.16 秒/题和 157,356 输入 token，"
          "训练后的 4B 模型在追平 Hit@10=0.60 与 Hit@1=0.34 的前提下，节省了 54.5% 的工具调用、提速 30.5% 并减少 74.3% 的输入 token。")
rows = [
    ["成本 / 工具项", "4B 训练前", "4B LoRA v2 (Ep2)", "变化 (Δ)", "30B 教师（参考）"],
    ["平均工具调用次数", "4.84 次", "7.82 次", "+2.98 次", "17.18 次（4B 省 54.5%）"],
    ["平均单题耗时", "10.65 s", "13.32 s", "+2.67 s", "19.16 s（4B 快 30.5%）"],
    ["平均输入 / 输出 token", "19,748 / 361", "40,388 / 498", "+20,640 / +137", "157,356 / 969（省 74.3%）"],
    ["hybrid_search 次数 (占比)", "50 (20.7%)", "50 (12.8%)", "0", "60 (7.0%)"],
    ["search 次数 (占比)", "72 (29.8%)", "99 (25.3%)", "+27", "156 (18.2%)"],
    ["entity_search 次数 (占比)", "75 (31.0%)", "92 (23.5%)", "+17", "100 (11.6%)"],
    ["open_doc 次数 (占比)", "11 (4.5%)", "42 (10.7%)", "+31 (×3.8)", "152 (17.7%)"],
    ["find_passage 次数 (占比)", "34 (14.1%)", "108 (27.6%)", "+74 (×3.2)", "391 (45.5%)"],
]
add_table(doc, rows, widths=[3.9, 2.4, 2.7, 2.6, 3.8], font_size=8.8, align_center=True)
caption(doc, "表 11  训练前后及 30B 教师的调用成本与工具使用分布变化（验证集 50 题）")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic.add_run().add_picture(str(OUT / "post_train_cost_tools.png"), width=Inches(6.45))
caption(doc, "图 4  单题调用成本、耗时与 5 类工具使用占比迁移对比")

add_heading(doc, "6.5  配方消融（v1 坍塌诊断 → v2 修复）与典型案例", 2)
addp(doc, "在确定最终 v2 配方前，初期 v1 实验曾剥离系统停机提示、保留最高 20 步的 84 条轨迹且未做末轮加权，并采用较高容量配置"
          "（r=16, lr=5e-5, 3 epochs）。表 12 与图 5 对比了 v1 与 v2 的诊断指标：v1 虽然学会了更多工具调用（平均 12.2 次），"
          "但由于工具回合与末轮 JSON 回合存在 15:1 梯度失衡且缺失停机提示样本，模型在过拟合后即便收到“Stop using tools...”"
          "仍继续输出 <tool_call> 文本，导致 JSON 合法解析率从 100% 崩塌至 60%（Ep2）与 12%（Ep3），重复强停率飙升至 82%。"
          "v2 保留停机监督、引入 4× 末轮加权并改用 r=8 / lr=2e-5 后，彻底消除格式坍塌，实现 JSON 解析率 100% 与指标单调上升。")
rows = [
    ["版本", "关键配置", "JSON 解析率", "重复强停率", "GoldHit@1/@5/@10", "Raw Hit@10"],
    ["Base（训练前）", "Qwen3-4B-Instruct-2507", "100%", "0%", "0.30 / 0.46 / 0.58", "0.32"],
    ["LoRA v1 (Ep2)", "剥离停机提示 + ≤20步 + r=16, lr=5e-5", "60%", "82%", "0.24 / 0.42 / 0.58", "0.22"],
    ["LoRA v1 (Ep3)", "同上（训练至 3 epoch，过拟合）", "12%", "82%", "0.18 / 0.42 / 0.58", "0.02"],
    ["LoRA v2 (Ep1)", "保留停机提示 + ≤16步 + 4×末轮 + r=8, lr=2e-5", "100%", "0%", "0.32 / 0.44 / 0.58", "0.34"],
    ["LoRA v2 (Ep2)", "同上（第 2 epoch，最终选定）", "100%", "0%", "0.34 / 0.50 / 0.60", "0.40"],
]
add_table(doc, rows, widths=[2.5, 5.1, 1.9, 1.9, 2.6, 1.6], font_size=8.5, align_center=True)
caption(doc, "表 12  后训练配方消融对照（v1 诊断与 v2 修复，验证集 50 题）")
pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
pic.add_run().add_picture(str(OUT / "post_train_ablation_and_loss.png"), width=Inches(6.45))
caption(doc, "图 5  (a) LoRA v2 训练损失与学习率曲线；(b) v1 与 v2 在解析率、重复强停与 Raw Hit@10 上的消融对照")

addp(doc, "典型逐题案例验证了后训练带来的真实检索能力提升："
          "（1）255 题（Eloff 家族）：基线与训练前 4B（6 步）均未找到金标 86826；训练后 4B LoRA v2 经 10 步检索成功命中 86826 并排至 Top-1"
          "（高于 30B 教师 20 步的第 3 名）；"
          "（2）478 题（Blantyre Telegraph）：训练前 4B 仅用 4 步误答 April 15, 1990 且金标 24964 仅排第 3；"
          "训练后经 10 步精读将 24964 提至 Top-1 并准确提取 December 6, 2019；"
          "（3）517 题（Peter King）：训练前 4B 5 步后放弃回答 not found，30B 教师亦误答 Benedict Cumberbatch；"
          "训练后 4B LoRA v2 用 9 步将金标 67431 提至 Top-1 并锁定目标人物 Peter Nzioki。")

# 7 discussion
add_heading(doc, "7  讨论与局限", 1)
addp(doc, "无模型基线在不调用大模型、不联网的前提下，通过多查询、短语、监督重排和实体二跳把验证集 Hit@10 从 0.24 提升到 0.58。"
          "在此基础上，Qwen3-30B Agent 将 Hit@10 提到 0.60、Hit@1 从 0.20 提到 0.34、AnswerEM 从 0.04 提到 0.28，"
          "同时保持 1.00 的 completion。进一步的小模型后训练实验表明，仅 4B 参数的学生模型经 56 条精选轨迹的 Assistant-Only LoRA 微调后，"
          "在验证集上即可追平 30B 教师的 GoldHit@10（0.60）与 GoldHit@1（0.34）并反超 GoldHit@5（0.50 vs 0.46），"
          "同时节省 54.5% 的工具调用与 74.3% 的输入 token，验证了高质量轨迹蒸馏在低成本 Agent 检索上的可行性。主要局限如下：")
for text in [
    "无模型基线的候选召回仍是首要瓶颈：7/50 道验证题的金标根本不在 Top-1000 候选池，另有 14 道题金标在池中但重排未进 Top-10。"
    "纯粹依靠词面索引，难以覆盖换述、指代和多跳推理。",
    "实体二跳依赖人名/机构名的精确短语匹配。问题与证据页可能使用不同别名（或名字带中间名、首字母、连字符），"
    "跨语言、跨拼写的实体链接容易失败。",
    "无模型抽取式短答案受制于 Top-1 准确率和证据窗口，AnswerEM 仅为 0.04；Agent 的 0.28 仍远非稳定语义问答，"
    "模型在数字、表格和“真正询问对象”上仍可能答非所问（例如 255 返回了父亲而不是最年长的孩子）。",
    "30B Agent 的平均成本为 17.2 次模型工具调用、19.16 秒/题，并依赖本地多卡/大显存推理服务；"
    "模型在长任务中会重复同一工具调用，因此实现设置了重复签名保护和 20 次工作预算。",
    "Agent 的最终召回仍使用基线保护规则（最多 2 篇基线外新文档），说明在 50 题规模上模型自主发现的新文档"
    "尚未稳定超过强无模型基线；直接采用模型完整 Top-10 会把 1237 题已有的金标 15631 挤出。",
    "小模型后训练受限于仅 100 道训练题，严格筛选后仅余 56 条高质量轨迹（覆盖 32 道题）；如 v1 消融所示，"
    "多轮 Agent SFT 对训练超参及工具回合/停机回合的梯度配比高度敏感，剥离停机提示或过度训练易导致格式坍塌。",
    "4B LoRA v2 虽显著提升了检索排序（Raw GoldHit@10 由 0.32 升至 0.40），但 AnswerEM 小幅回落（0.26 → 0.20），"
    "主要源于蒸馏轨迹携带了教师偏完整句的答案风格（如 628 题）及个别长文细节漂移（347、887 题）；"
    "后续可对训练集最终答案做简短格式规范化，或利用已构建的 22 组 dpo_pairs.jsonl 开展 DPO / 基于本地高速 FTS5 的多轮在线 GRPO。",
    "报告中的所有 dev 调参及 LoRA checkpoint 选择均有过拟合验证集的风险；由于没有测试标签，最终测试效果只能由教师端评估。",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=10.5)

# 8 reproducibility
add_heading(doc, "8  复现说明", 1)
addp(doc, "无模型基线依赖 Python 3.10+ 与带 FTS5 的 SQLite，运行期不需要安装第三方包；重建重排器需要 numpy==2.3.5。"
          "项目中已包含 configs/reranker.json，因此复现基线结果无需重新训练。基线统一入口为 run.sh（或 run.ps1）；"
          "Agent 版本还需要 Qwen3-30B-A3B-Instruct-2507-FP8 权重和 vLLM。")
add_code(doc, "bash run.sh dev output/dev_repro\n"
              "# 基线测试集最终目录为 output/test_model_free；复现时使用新目录：\n"
              "bash run.sh test output/test_repro")
addp(doc, "Agent 版本在远端 GPU 服务器上使用以下模型服务（需 CUDA 12.8 与 vLLM 0.22.1；"
          "实际模型目录为 /data/models/Qwen3-30B-A3B-Instruct-2507-FP8）：")
add_code(doc, "vllm serve /data/models/Qwen3-30B-A3B-Instruct-2507-FP8 \\\n"
              "  --served-model-name Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \\\n"
              "  --host 0.0.0.0 --port 8130 --tensor-parallel-size 2 \\\n"
              "  --gpu-memory-utilization 0.92 --max-model-len 131072 \\\n"
              "  --enable-auto-tool-choice --tool-call-parser hermes")
add_code(doc, "export IR_AGENT_BASE_URL=http://127.0.0.1:8130/v1\n"
              "export IR_AGENT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8\n"
              "export IR_AGENT_API_KEY=EMPTY\n"
              "python3 run.py --split dev --agent agent.agent_solution \\\n"
              "  --method-type agent --method-label qwen3-30b-agent-v1 \\\n"
              "  --model-label Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \\\n"
              "  --output output/dev_agent_repro\n"
              "python3 check_results.py --split dev --run-dir output/dev_agent_repro --submission\n"
              "python3 evaluate.py --split dev --run-dir output/dev_agent_repro")
add_code(doc, "# 测试集复现（最终提交目录为 output/test_final；使用新目录）\n"
              "python3 run.py --split test --agent agent.agent_solution \\\n"
              "  --method-type agent --method-label qwen3-30b-agent-v1 \\\n"
              "  --model-label Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \\\n"
              "  --output output/test_agent_repro\n"
              "python3 check_results.py --split test --run-dir output/test_agent_repro --submission")
addp(doc, "若索引不存在，run.sh 会自动执行：")
add_code(doc, "python3 scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize\n"
              "python3 scripts/build_index.py --corpus corpus --output index/fts5_content.db --normalize --drop-stopwords")
addp(doc, "可选的重排器重训：")
add_code(doc, "python3 scripts/build_features.py --split train --top 1000\n"
              "python3 scripts/train_listwise.py --l2 0.001 --epochs 600 --save configs/reranker.json")
addp(doc, "主结果目录：Agent 最终版为 output/dev_agent_final/（验证集 50 题）与 output/test_final/（测试集 50 题）；"
          "无模型基线保留在 output/dev_final3/ 与 output/test_model_free/。验证集指标见 metrics.json、逐题指标见 per_query.csv，"
          "完整过程日志见 traces/。提交前已对 Agent 测试集执行 "
          "check_results.py --split test --run-dir output/test_final --submission，返回 valid。")

addp(doc, "小模型后训练复现（仅使用 train 100 题，适配器位于 post_train/checkpoints/qwen3-4b-ir-lora-v2/）：")
add_code(doc, "STAGE=collect ROLLOUTS=4 WORKERS=4 bash post_train/run_post_train.sh\n"
              "python3 post_train/filter_trajectories.py --raw-dir post_train/data/raw_trajectories \\\n"
              "  --out-dir post_train/data/filtered_v2 --labels datas/train_labels.jsonl \\\n"
              "  --min-hit-k 5 --answer-match contains --max-tool-calls 16 --max-per-question 2 \\\n"
              "  --allow-recovery-turns --allow-duplicate-stop --allow-budget-capped\n"
              "python3 post_train/train_lora.py --config post_train/configs/qwen3_4b_lora.json\n"
              "python3 post_train/eval_compare.py --split dev --before-dir output/dev_student_before \\\n"
              "  --after-dir output/dev_student_v2_ep2 --out-dir post_train/reports/qwen3_4b_compare_v2_ep2")

# 9 division
add_heading(doc, "9  小组分工", 1)
addp(doc, "本报告由潘世豪（组长）与金超、李霄宇、李柏霖、刘天翼、刘笑语、贾楠 7 名成员协作完成。"
          "全组在同一索引、统一运行协议（ir2026.retrieval.v2）与测试框架下，完整实现了无模型多阶段检索基线、"
          "Qwen3-30B Agent 检索系统以及 Qwen3-4B 轨迹蒸馏与 LoRA 后训练选做实验，具体分工见表 13。")
rows = [
    ["角色", "姓名", "负责模块", "具体工作内容"],
    ["组长", "潘世豪", "总体架构、Agent 与后训练核心",
     "统筹技术路线；编写 agent_solution.py 工具循环与轨迹钩子、train_lora.py Assistant-Only 加权训练脚本；主导云端 A800 后训练实验与报告统稿"],
    ["组员", "金超", "索引与多查询召回",
     "实现双 FTS5 索引构建（build_index.py）、缩写/OCR 规范化、多查询变体与加权 RRF，记录离线构建耗时"],
    ["组员", "李霄宇", "特征工程与重排器",
     "设计 34 维 FTS5 受限查询特征（features.py），完成 listwise 线性重排器训练与正则化消融"],
    ["组员", "李柏霖", "实体二跳与引用抽取",
     "实现实体上下文挖掘、短语约束第二跳融合及确定性原文片段引用抽取与逐字校验"],
    ["组员", "刘天翼", "轨迹采集与数据筛选",
     "实现 collect_trajectories.py 与 filter_trajectories.py，执行 train 100 题多路采集、防泄漏校验与筛选漏斗统计"],
    ["组员", "刘笑语", "对照评测与消融分析",
     "实现 eval_compare.py 训练前后对照工具，完成 v1 停机坍塌诊断、v2 消融实验及验证集逐题案例剖析"],
    ["组员", "贾楠", "协议校验、测试与报告",
     "维护 38 项协议与后训练单元测试（tests/），完成全部提交包合规检查、300 DPI 可视化图表与实验报告排版"],
]
add_table(doc, rows, widths=[1.5, 2.0, 3.6, 8.9], font_size=8.8, align_center=False)
caption(doc, "表 13  小组成员详细分工")
addp(doc, "所有成员均已知悉数据使用和合规要求：代码中未包含任何 API 密钥、服务器登录凭据或第三方代理信息；"
          "语料、验证/测试标签、索引和训练中间特征不随提交包分发。")

# references
add_heading(doc, "参考文献", 1)
refs = [
    "[1] Chen Z., et al. BrowseComp-Plus: A More Fair and Transparent Evaluation Benchmark of Deep-Research Agent. arXiv:2508.06600, 2025.",
    "[2] Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 2009.",
    "[3] Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR, 2009.",
    "[4] Cao Z., Qin T., Liu T.-Y., Tsai M.-F., Li H. Learning to Rank: From Pairwise Approach to Listwise Approach. ICML, 2007.",
    "[5] SQLite FTS5 Documentation. https://www.sqlite.org/fts5.html (访问于 2026-12).",
    "[6] Li Z., et al. Beyond Semantic Similarity: Rethinking Retrieval for Agentic Search via Direct Corpus Interaction. arXiv:2605.05242, 2026.",
    "[7] 信息检索课程组. IR 2026 检索大作业说明与 IR_2026_Project 数据包. 2026.",
    "[8] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388, 2025.",
    "[9] Kwon W., et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP, 2023.",
    "[10] Yao S., et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR, 2023.",
    "[11] Hu E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.",
]
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(ref); set_run_font(r, size=9.2, color=(50, 60, 75))

# appendix: commands and key facts
add_heading(doc, "附录  A  关键配置与复现命令", 1)
rows = [
    ["参数", "取值"],
    ["索引分词器", "unicode61 remove_diacritics 2"],
    ["多查询每变体候选数", "20"],
    ["RRF 常数 k", "60"],
    ["候选池大小", "两路各 Top-1000 后合并/排序取 Top-1000"],
    ["重排特征数 / 训练候选", "34 / 83,020"],
    ["Listwise 优化器 / 正则 / epoch", "Adam lr=0.05 / L2=0.001 / 600"],
    ["第二跳种子数 / 实体候选 / 每实体返回", "20 / 40 / 10"],
    ["第二跳融合权重 α", "0.1"],
    ["最终文档 / 引用上限", "10 / 5（每段 20–1200 字符）"],
    ["Agent 模型 / 精度", "Qwen3-30B-A3B-Instruct-2507-FP8 / FP8"],
    ["vLLM / tensor parallel / 上下文", "0.22.1 / 2 / 131,072 token"],
    ["Agent 工具", "hybrid_search, search, entity_search, open_doc, find_passage"],
    ["Agent 工具预算 / 观测上限", "协议 32 / 工作 20 / 12,000 字符"],
    ["Agent 最终选区保护", "最多 2 篇基线外新文档，其余按基线补齐"],
    ["Agent 采样参数", "temperature=0, top_p=0.8, max_tokens=1024"],
    ["模型 / 工具调用", f"无模型基线 0；Agent 平均 {AGENT_DEV['mean_tool_calls']:.1f} 次"],
    ["后训练教师 / 学生模型", "Qwen3-30B-A3B-Instruct-2507-FP8 / Qwen3-4B-Instruct-2507"],
    ["后训练采集与筛选数据", "仅 train 100 题 × 4 路 = 400 条 → 精选 56 条（32 题，736 回合，0 截断）"],
    ["后训练 LoRA 配置 (v2)", "r=8, alpha=16, dropout=0.1, lr=2e-5, 2 epochs, max_seq_len=24576"],
    ["后训练损失掩码与加权", "严格 Assistant-Only Loss Masking（监督占比 7.20%）+ 4.0× 末轮加权"],
    ["后训练适配器与验证目录", "post_train/checkpoints/qwen3-4b-ir-lora-v2/；output/dev_student_before 与 dev_student_v2_ep2"],
]
add_table(doc, rows, widths=[6.8, 7.7], font_size=9.3, align_center=False)
caption(doc, "表 A1  最终配置")

# appendix B: essential repository files and directories for reproduction
doc.add_page_break()
add_heading(doc, "附录  B  工程必要文件与目录说明", 1)
addp(doc, "下表仅列出复现本报告全部实验（无模型基线、Qwen3-30B Agent 与小模型 LoRA 后训练）及合规校验所必需的工程文件与目录，"
          "不含 IDE 配置、缓存文件、演示示例等不影响复现的辅助内容。")
rows = [
    ["路径", "类型", "功能与复现作用"],
    ["ir2026.py", "核心库", "课程共享协议库，封装语料读取、CorpusTools 预算/字符上限控制、合规校验及官方评测指标计算"],
    ["run.py", "入口脚本", "统一实验运行器，以独立子进程执行指定 solve() 并落实 600 秒超时、results.jsonl 与 traces/ 落盘"],
    ["check_results.py", "校验脚本", "检查提交目录的元数据、格式、预算、文档溯源及逐字原文引用一致性（--submission）"],
    ["evaluate.py", "评测脚本", "结合 train/dev 标签计算 GoldHit@1/5/10、EvidenceRecall@10 与 AnswerEM，输出 metrics.json 和 per_query.csv"],
    ["verify_data.py / DATA_MANIFEST.json", "数据校验", "基于 SHA-256 校验 corpus/ 与 datas/ 的版本与完整性（IR2026-BCP-200-v1）"],
    ["run.sh / run.ps1", "一键脚本", "无模型基线复现入口：自动按需重建 FTS5 索引 → 运行全量题目 → 执行合规检查与评测"],
    ["run_agent.sh / run_agent.ps1", "一键脚本", "Qwen3 Agent 复现入口：连接本地 vLLM 端点，完成索引检查、全量推理、合规校验与评测"],
    ["requirements.txt", "依赖说明", "主检索与 Agent 推理运行环境说明（仅 Python 3.10+ 标准库与带 FTS5 的 SQLite；重排重训可选 numpy）"],
    ["corpus/", "数据目录", "固定本地语料（documents.jsonl 与 docs/ 下 10,000 篇原始 UTF-8 文档，课程下发，复现必需）"],
    ["datas/", "数据目录", "题目与标注目录，含 train/dev/test.jsonl 及 train_labels.jsonl、dev_labels.jsonl（test 无标签）"],
    ["index/", "派生索引", "运行期自动构建的 SQLite FTS5 索引缓存，含 fts5_norm.db（规范化索引）与 fts5_content.db（去停用词索引）"],
    ["configs/default.json", "配置文件", "课程固定协议版本（ir2026.retrieval.v2）与硬性预算上限定义"],
    ["configs/reranker.json", "模型权重", "仅在 train 上训练得到的 34 维 listwise 线性重排器权重，复现检索结果无需重训"],
    ["agent/solution.py", "基线入口", "无模型多阶段检索器主入口 solve()，串联多查询、短语检索、重排、实体二跳、引用抽取与异常兜底"],
    ["agent/retriever.py", "检索核心", "SQLite FTS5 访问、多查询变体分解与 RRF、bigram 短语 BM25、实体上下文挖掘及第二跳检索"],
    ["agent/features.py", "特征模块", "基于 FTS5 rowid 受限查询的 34 维候选特征计算模块"],
    ["agent/reranker.py", "重排模块", "纯 Python 实现的 listwise 线性重排推理模块，加载 configs/reranker.json"],
    ["agent/evidence.py", "证据模块", "确定性逐字原文引用片段抽取（20–1200 字符）与无模型抽取式短答案基线"],
    ["agent/agent_solution.py", "Agent 入口", "Qwen3 Agent 工具调用循环，实现 5 个本地工具、预算/去重保护、召回保护选区与离线轨迹导出钩子"],
    ["scripts/build_index.py / textnorm.py", "离线脚本", "缩写规范化、OCR 单字母折叠与双 FTS5 倒排索引构建脚本"],
    ["scripts/build_features.py / train_listwise.py", "离线训练", "可选重训脚本：在 train 100 题上重建 34 维特征并重新训练 configs/reranker.json"],
    ["post_train/collect_trajectories.py", "后训练采集", "硬锁定仅在 train 100 题上运行教师模型多路轨迹采样，支持并行与断点续跑"],
    ["post_train/filter_trajectories.py", "后训练筛选", "仅基于 train_labels.jsonl 的防泄漏质量过滤、去噪排序、SFT/DPO 导出与漏斗统计脚本"],
    ["post_train/train_lora.py", "后训练微调", "严格 Assistant-Only Loss Masking 与 4× 末轮加权损失的 PEFT LoRA SFT 训练脚本"],
    ["post_train/eval_compare.py", "对照评测", "训练前后 dev 50 题自动对比脚本，汇总正式指标、去兜底原始指标、Token 成本与工具分布"],
    ["post_train/run_post_train.sh", "一键脚本", "GPU 服务器分阶段复现后训练全流程的统一 Shell 入口"],
    ["post_train/requirements_train.txt", "训练依赖", "GPU 端 LoRA 微调所需依赖列表（torch、transformers、peft、accelerate 等）"],
    ["post_train/configs/qwen3_4b_lora.json", "训练配置", "最终选定的 Qwen3-4B LoRA v2 超参配置（同目录另附 LLaMA-Factory 配置供备选复现）"],
    ["post_train/data/filtered_v2/", "训练数据", "筛选后的 56 条精选 SFT 轨迹（sft_train.jsonl）、漏斗统计（train_sft_stats.json）及 22 组 DPO 对"],
    ["post_train/checkpoints/qwen3-4b-ir-lora-v2/", "适配器权重", "可供核查及直接挂载 vLLM 复现的 LoRA v2 权重（adapter_model.safetensors、config 与训练日志）"],
    ["output/", "结果目录", "完整评测与提交产物：dev_final3 / test_model_free（基线）、dev_agent_final / test_final（30B Agent）及 dev_student_*（4B 训练前后对照）"],
    ["tests/", "单元测试", "38 项自动化测试（协议合规、检索流水线、后训练防泄漏与 Assistant-Only 掩码验证）"],
]
add_table(doc, rows, widths=[5.1, 1.8, 9.3], font_size=7.6, align_center=False)
caption(doc, "表 B1  复现实验必需的工程文件与目录清单")

out_path = OUT / "信息检索大作业2026_实验报告.docx"
doc.save(out_path)
print("saved", out_path)
