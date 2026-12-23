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
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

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
    ["组长", "潘世豪", "总体方案、检索与 Agent 实现、实验评测、报告统稿"],
    ["组员", "金超", "参与检索实现、实验与报告"],
    ["组员", "李霄宇", "参与检索实现、实验与报告"],
    ["组员", "李柏霖", "参与检索实现、实验与报告"],
    ["组员", "刘天翼", "参与检索实现、实验与报告"],
    ["组员", "刘笑语", "参与检索实现、实验与报告"],
    ["组员", "贾楠", "参与检索实现、实验与报告"],
]
add_table(doc, rows, widths=[2.2, 4.8, 9.2], font_size=9.5, align_center=False)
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
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8)
r = p.add_run("关键词："); set_run_font(r, size=10.5, bold=True)
r = p.add_run("信息检索；BM25；FTS5；短语检索；RRF；学习排序；多跳检索；Agent 检索；工具调用；Qwen3-30B；BrowseComp-Plus")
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
          "第 2.9 节在其上加入 Qwen3-30B 的工具调用循环。")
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
add_code(doc, "RRF(d) = Σ_v  w_v / (60 + rank_v(d))")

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
addp(doc, "设一个问题的候选集为 C，重排器给每个候选 DOC 打分 s_i = w^T x_i + b，其中 x_i 是查询内 z-score 标准化后的特征。"
          "训练时每个问题独立做 softmax，目标分布只放在 gold_doc_ids 上，并使用 L2 正则。"
          "损失函数为：")
add_code(doc, "L = - Σ_q Σ_{d ∈ Gold_q} log( exp(s_d) / Σ_{c ∈ C_q} exp(s_c) ) + λ ||w||²")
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

# 6 discussion
add_heading(doc, "6  讨论与局限", 1)
addp(doc, "无模型基线在不调用大模型、不联网的前提下，通过多查询、短语、监督重排和实体二跳把验证集 Hit@10 从 0.24 提升到 0.58。"
          "在此基础上，Qwen3-30B Agent 将 Hit@10 提到 0.60、Hit@1 从 0.20 提到 0.34、AnswerEM 从 0.04 提到 0.28，"
          "同时保持 1.00 的 completion。无模型基线的优势是可复现、低成本、无 token 消耗、日志完整；"
          "Agent 的优势是能进行实体追踪、多轮检索和长文档内定向查找。主要局限如下：")
for text in [
    "无模型基线的候选召回仍是首要瓶颈：7/50 道验证题的金标根本不在 Top-1000 候选池，另有 14 道题金标在池中但重排未进 Top-10。"
    "纯粹依靠词面索引，难以覆盖换述、指代和多跳推理。",
    "实体二跳依赖人名/机构名的精确短语匹配。问题与证据页可能使用不同别名（或名字带中间名、首字母、连字符），"
    "跨语言、跨拼写的实体链接容易失败。",
    "无模型抽取式短答案受制于 Top-1 准确率和证据窗口，AnswerEM 仅为 0.04；Agent 的 0.28 仍远非稳定语义问答，"
    "模型在数字、表格和“真正询问对象”上仍可能答非所问（例如 255 返回了父亲而不是最年长的孩子）。",
    "Agent 的平均成本为 17.2 次模型工具调用、19.34 秒/题，并依赖 Qwen3-30B 本地推理服务；"
    "模型在长任务中会重复同一工具调用，因此实现设置了重复签名保护和 20 次工作预算。",
    "Agent 的最终召回仍使用基线保护规则（最多 2 篇基线外新文档），说明在 50 题规模上模型自主发现的新文档"
    "尚未稳定超过强无模型基线；直接采用模型完整 Top-10 会把 1237 题已有的金标 15631 挤出。",
    "报告中的所有 dev 调参都有过拟合验证集的风险；由于没有测试标签，最终测试效果只能由教师端评估。",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_run_font(r, size=10.5)

# 7 reproducibility
add_heading(doc, "7  复现说明", 1)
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

# 8 division
add_heading(doc, "8  小组分工", 1)
addp(doc, "本报告由潘世豪（组长）与金超、李霄宇、李柏霖、刘天翼、刘笑语、贾楠共同完成。"
          "代码、配置、实验记录与结果目录均由同一统一入口生成，"
          "所有成员均已知悉数据使用和合规要求。")
addp(doc, "本报告同时实现了多查询短语 BM25/listwise 重排/实体二跳的无模型基线和 Qwen3-30B Agent 检索，"
          "两者使用同一索引和评测协议，便于逐项比较。")
addp(doc, "代码中未包含任何 API 密钥、代理地址或个人账号信息；语料、标签、索引和训练中间特征不随提交包分发。")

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
]
add_table(doc, rows, widths=[6.8, 7.7], font_size=9.3, align_center=False)
caption(doc, "表 A1  最终配置")

out_path = OUT / "信息检索大作业2026_实验报告.docx"
doc.save(out_path)
print("saved", out_path)
