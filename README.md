# IR 2026 检索大作业提交说明

本目录包含三套共用同一索引和运行协议（`ir2026.retrieval.v2`）的实现与实验成果：

- **最终提交：Qwen3-30B Agent 检索**，方法标识 `qwen3-30b-agent-v1`，方法类型 `agent`，
  入口 `agent/agent_solution.py`。模型为 `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`，
  运行在本地 vLLM OpenAI 兼容服务上；查询时只访问本地语料和固定检索工具，不联网、
  不读取验证/测试标签。
- **可复现的无模型基线**，方法标识 `mq-phrase-listwise-hop-v1`，方法类型 `retrieval`，
  入口 `agent/solution.py`。它是 Agent 的 `hybrid_search` 工具层，也作为无模型对照保留。
- **选做实验：小模型轨迹蒸馏与 LoRA 后训练**，方法标识 `qwen3-4b-lora-v2`，代码与权重位于
  `post_train/`。仅在训练集 100 题上采样并筛选教师轨迹，对 `Qwen/Qwen3-4B-Instruct-2507`
  进行严格 Assistant-Only LoRA 微调（`r=8`，仅 0.41% 可训练参数，适配器约 64 MB）。

验证集（50 题）上，无模型基线的 GoldHit@10 = 0.58，Qwen3-30B Agent 提高到 0.60（Hit@5 = 0.46、
Hit@1 = 0.34、EvidenceRecall@10 = 0.3430、AnswerEM = 0.28，平均 17.2 次工具调用、19.2 秒/题）；
4B 小模型经 LoRA v2 后训练后，在同一检索流程下 GoldHit@10 由 0.58 升至 **0.60**（追平 30B）、
GoldHit@5 由 0.46 升至 **0.50**（反超 30B）、GoldHit@1 由 0.30 升至 **0.34**，去除基线召回保护前的
Raw GoldHit@10 由 0.32 跃升至 **0.40（+25%）**，平均仅需 **7.82 次调用、13.32 秒/题**（较 30B
节省 54.5% 调用与 74.3% 输入 token），JSON 合法解析率保持 100%。测试集 50 题由最终 30B Agent
生成在 `output/test_final/` 并通过格式/预算检查。
运行时不加载任何测试标签或验证标签；重排器训练与后训练轨迹采集/筛选严格仅使用 `train` 100 题，
超参数与 checkpoint 选择使用 `dev` 评测结果。

提交包只包含实现、配置、报告和结果目录，**不包含** `corpus/`、`datas/`、
训练/验证标签、`index/` 索引、基础模型或训练缓存。复现时请将本包内容覆盖到
课程项目 `IR_2026_Project` 的根目录（该目录应有课程下发的 `corpus/` 与
`datas/`），再执行下面的命令；索引会由 `run.sh` 自动重建。

## 1. 方法概览

```text
问题 Q
  ├─ (A) 规范化 FTS5 BM25（多查询：整句/从句/滑窗/年份区间/同义词）→ 加权 RRF
  ├─ (B) 去停用词内容索引上的 bigram 短语 BM25
  ├─ (A)+(B) 候选并集（各取前 1000，RRF 重排）→ 34 维候选特征
  │      ↓ 基于 train 训练得到的 listwise 线性重排器
  │   重排后的文档排序
  │      ↓ 取前 20 篇的“实体上下文”（人名、地点、机构等）
  ├─ (C) 实体短语约束的第二跳检索 → 与重排结果融合
  └─ 选前 10 篇 → 从原文抽取逐字证据片段 → 抽取式短答案
```

### 1.1 索引

- `index/fts5_norm.db`：SQLite FTS5，`unicode61 remove_diacritics 2`，列
  `title, body, url`；正文做缩写规范化（`Ph.D.`→`PhD`）与 OCR 单字母间隔折叠。
  该索引用于多查询 BM25 与实体第二跳。
- `index/fts5_content.db`：在规范化基础上删除停用词（只保留内容词）的 FTS5
  索引；用于内容 bigram 短语 BM25 和候选特征。
- 索引是派生缓存，不随提交包分发；`run.sh` 会在缺失时自动重建。重建命令：

```bash
python3 scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
python3 scripts/build_index.py --corpus corpus --output index/fts5_content.db \
  --normalize --drop-stopwords
```

### 1.2 多查询 BM25 与 RRF

`agent/retriever.py` 的问题分解包括：整句、句号/分号/换行/列表分隔的从句、
逗号从句、内容词滑窗（18 词、步长 9）、显式四位年份区间的逐年展开、
以及一个很小的通用同义词表。每个查询变体用 FTS5 BM25 取前 20 篇，按
`weight/(60+rank)` 求和（RRF），得到候选池。该步骤的目的是让分散在长问题
不同子句中的线索分别命中不同证据页。

### 1.3 Bigram 短语 BM25

在去停用词内容索引上，把问题相邻内容词组成 bigram 短语，以
`"a b" OR "c d" OR ...` 作为 FTS5 查询，执行 BM25。短语的 IDF 由 FTS5 自动
按包含该短语的文档数计算。该打分弥补了长问题中单词袋匹配容易偏向
“高频通用词堆叠”的问题。

### 1.4 候选特征与 Listwise 重排器

候选并集为短语 BM25 前 1000 与多查询 RRF 前 1000，按 RRF 排序后取前 1000。
对每个候选从 FTS5 的 rowid 受限查询中精确计算 34 维特征，包括：
短语 BM25 分数与名次、多查询 RRF 分数与名次、内容词覆盖数与 IDF 加权覆盖、
最高单词 IDF、稀有词覆盖（DF≤20/50/100/500）、标题与 URL 覆盖、
bigram 覆盖及 IDF、标题长度、文档长度、标题是否含 Wikipedia/年份等。
训练使用 `train` 的 100 道题，每道题取候选池中的 1000 篇，共 83,020 条
候选；标签只把 `gold_doc_ids` 记为 1。模型是线性 listwise softmax
（每个问题内对候选做 softmax，目标分布在金标文档上均匀），
L2=0.001，Adam，600 epochs，训练脚本为 `scripts/train_listwise.py`。
推理权重在 `configs/reranker.json`，纯 Python 加载，不依赖 numpy。

### 1.5 实体上下文第二跳

从重排结果前 20 篇中抽取大写人名/短语，计算其出现处附近 420 字符内与问题
线索词的 IDF 加权重合，并用候选在文档中的姓氏显著度、标题/作者字段位置、
来源文档名次做先验。选区最多 40 个候选，以其短语为硬约束、以局部上下文词
为软条件做第二次 FTS5 BM25 检索；将结果以 `0.1 * weight/(60+rank)` 加到
重排 RRF 分数上。该步骤用于处理“证据页已命中，但金标答案页不在首屏”的
多跳问题。

### 1.6 引用与短答案

`agent/evidence.py` 在最终 10 篇的原文中，用问题内容词的高 IDF 词做滑窗，
选最多 5 段、每段 20–1200 字符的连续原文作为引用；每个引用都经过
`check_results.py` 的逐字子串检查。短答案是无模型的抽取式基线：按问题
类型选文档标题、日期或百分数；AnswerEM 只作辅助指标，不代表语义答案质量。

### 1.7 Qwen3-30B Agent 检索（最终方法）

`agent/agent_solution.py` 通过 OpenAI 兼容接口调用本地 vLLM 上的
`Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`（temperature=0、top_p=0.8、
max_tokens=1024）。模型可使用五个工具：

| 工具 | 作用 |
| --- | --- |
| `hybrid_search` | 调用上述完整无模型流水线，返回 Top-10、查询变体和实体提示 |
| `search` | 规范化索引 BM25 或内容索引 bigram 短语检索 |
| `entity_search` | 名称短语 + 线索词的实体检索 |
| `open_doc` | 读取单篇文档的相关原文窗口 |
| `find_passage` | 在长文档中查找精确短语/关键词的多个上下文 |

首个模型动作强制为 `hybrid_search`，之后自动选择工具；协议上限为每题 32 次，本实现
工作预算为 20 次，每次观测不超过 12,000 字符。每次工具调用都写入 `model_tool` 事件，
并由 `CorpusTools._begin()`/`_record()` 检查预算和输出长度。同一工具+参数签名最多执行
两次，随后强制最终作答。最终文档在模型排序基础上最多保留 2 篇基线 Top-10 之外的新文档，
其余由基线补齐；答案优先用模型短答案，引用始终由确定性的原文片段抽取器生成。
验证集平均 17.2 次工具调用、19.2 秒/题；模型 token 统计见结果文件的 `usage`。

### 1.8 小模型轨迹蒸馏与 LoRA 后训练（选做）

为探索 4B 轻量级模型能否在同一 5 工具检索协议下逼近 30B 教师，本组在 `post_train/`
实现了完整的轨迹蒸馏与 LoRA 微调闭环：

1. **零泄漏多路轨迹采集（`post_train/collect_trajectories.py`）**：硬锁定仅读取
   `datas/train.jsonl`（100 题），以 `Qwen3-30B-A3B-Instruct-2507-FP8` 对每题采样 4 路
   （第 0 路贪婪 `temp=0`，第 1–3 路 `temp=0.6`），共采得 400 条完整多轮轨迹（0 失败），
   借助 `agent/agent_solution.py` 的环境变量钩子（`IR_AGENT_DUMP_TRAJ_DIR`）完整记录
   OpenAI `messages`、工具 schema 与去除召回保护前的原始 `raw_model_valid_doc_ids`。
2. **质量筛选与去噪（`post_train/filter_trajectories.py`）**：硬锁定仅读取
   `datas/train_labels.jsonl`，过滤掉步数 `>16`、工具报错、捏造 `doc_id`、结构异常或未命中
   `Raw GoldHit@5` / 金标答案的轨迹，按自主停机优先与更短步数排序并去重动作序列，最终选出
   **56 条高质量轨迹**（覆盖 32 题、736 个助手回合、`Raw GoldHit@1 = 100%`、`AnswerEM = 85.7%`），
   同时导出 22 组 `dpo_pairs.jsonl`。
3. **Assistant-Only LoRA SFT 与末轮加权（`post_train/train_lora.py`）**：精确将所有
   `system`/`user`/`tool` 观测 token（占 92.8%）的标签置为 `-100`，仅对助手工具调用与最终 JSON
   答案计算损失（监督占比 7.20%）；完整保留系统 `"Stop using tools..."` 停机提示，并对最终
   JSON 答案回合施加 **4.0× 损失权重**，配合保守 LoRA 正则化（`r=8, alpha=16, dropout=0.1,
   lr=2e-5, 2 epochs, max_seq_len=24576`，0 截断，16.52M 可训练参数）。单卡 A800 80GB 训练
   仅耗时 14.5 分钟，适配器保存在 `post_train/checkpoints/qwen3-4b-ir-lora-v2/`。
4. **v1 → v2 配方消融**：初期 v1 实验曾剥离停机提示、未做末轮加权并采用 `r=16, lr=5e-5, 3 epochs`，
   过拟合导致模型收到停机指令仍继续输出 `<tool_call>`（JSON 解析率跌至 12%，重复强停率 82%）；
   v2 配方彻底消除格式坍塌，实现 JSON 解析率 100%、重复强停率 0% 及各项检索指标单调上升。

## 2. 依赖与运行

运行只需要 Python 3.10+ 标准库与带 FTS5 的 SQLite。本机验证环境为 Python
3.12.14、SQLite 3.53.1。离线训练重排器可选依赖 `numpy==2.3.5`；
提交时 `configs/reranker.json` 已包含权重，**复现提交结果无需安装 numpy**。

验证集：

```bash
bash run.sh dev output/dev_repro
# 等价于
python3 run.py --split dev --agent agent.solution --method-type retrieval \
  --method-label mq-phrase-listwise-hop-v1 --output output/dev_repro
python3 check_results.py --split dev --run-dir output/dev_repro --submission
python3 evaluate.py --split dev --run-dir output/dev_repro
```

无模型基线测试集（最终目录已生成在 `output/test_model_free/`，复现时请换新目录）：

```bash
bash run.sh test output/test_repro
python3 check_results.py --split test --run-dir output/test_repro --submission
```

Agent 版本需要额外的本地模型服务。远端示例：

```bash
vllm serve /data/models/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --served-model-name Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --host 0.0.0.0 --port 8130 --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.92 --max-model-len 131072 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

然后运行 Agent 的统一入口 `run_agent.sh`（或 `run_agent.ps1`）：

```bash
export IR_AGENT_BASE_URL=http://127.0.0.1:8130/v1
export IR_AGENT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8
export IR_AGENT_API_KEY=EMPTY
bash run_agent.sh dev output/dev_agent_repro
bash run_agent.sh test output/test_agent_repro
```

Agent 最终目录为 `output/dev_agent_final/`（验证集 50 题）和 `output/test_final/`
（测试集 50 题）；`output/test_final/` 的 `run_info.json` 中 `method_type=agent`、
`model=Qwen3-30B-A3B-Instruct-2507-FP8`。无模型基线保留在 `output/dev_final3/` 和
`output/test_model_free/`，可用 `run.sh` 复现。

如果索引目录不存在，`run.sh` 会先构建两个 FTS5 索引。索引构建是离线步骤：
在本机约 39 秒（规范化索引）和 53 秒（内容索引），分别约 135 MB 和 103 MB；
不计入单题 600 秒预算。查询时单题平均耗时和资源见报告与 `results.jsonl`。

重建重排器（可选，训练数据构建约 10 分钟，需 numpy）：

```bash
python3 scripts/build_features.py --split train --top 1000
python3 scripts/train_listwise.py --l2 0.001 --epochs 600 --save configs/reranker.json
```

小模型后训练复现（仅使用 `train` 100 题，训练端额外依赖见 `post_train/requirements_train.txt`，
详细说明见 `post_train/README.md`）：

```bash
# 1. 采集 train 100 题 × 4 路教师轨迹（需先启动教师 vLLM 服务）
STAGE=collect ROLLOUTS=4 WORKERS=4 bash post_train/run_post_train.sh

# 2. 仅用 train_labels.jsonl 质量筛选与去噪
python3 post_train/filter_trajectories.py \
  --raw-dir post_train/data/raw_trajectories --out-dir post_train/data/filtered_v2 \
  --labels datas/train_labels.jsonl --min-hit-k 5 --answer-match contains \
  --max-tool-calls 16 --max-per-question 2 \
  --allow-recovery-turns --allow-duplicate-stop --allow-budget-capped

# 3. LoRA SFT 微调（严格 Assistant-Only Loss + 4× 末轮加权）
pip install -r post_train/requirements_train.txt
python3 post_train/train_lora.py --config post_train/configs/qwen3_4b_lora.json

# 4. 启动小模型 vLLM（--enable-lora）并评测训练前/后 dev 50 题与生成对照报告
python3 post_train/eval_compare.py --split dev \
  --before-dir output/dev_student_before --after-dir output/dev_student_v2_ep2 \
  --out-dir post_train/reports/qwen3_4b_compare_v2_ep2
```

运行全套单元测试（协议合规、检索流水线与后训练防泄漏/掩码校验，共 38 项，仅需标准库）：

```bash
python3 -m unittest discover -s tests -v
```

## 3. 目录与文件

| 路径 | 说明 |
| --- | --- |
| `agent/solution.py` | `solve(question, tools, config)` 入口、各阶段日志、失败兜底 |
| `agent/retriever.py` | FTS5 访问、问题分解、短语检索、实体挖掘与第二跳 |
| `agent/features.py` | 候选 34 维特征（FTS5 rowid 受限精确查询） |
| `agent/reranker.py` | 纯 Python listwise 重排器推理 |
| `agent/evidence.py` | 逐字引用与抽取式短答案 |
| `agent/agent_solution.py` | Qwen3 Agent 工具循环、5 个检索工具、预算/去重保护、召回保护与离线轨迹导出钩子 |
| `configs/default.json` | 课程固定协议与预算上限配置 |
| `configs/reranker.json` | 重排器权重（由 train 训练，未使用 dev/test 标签） |
| `scripts/build_index.py` / `textnorm.py` | 文本规范化与双 FTS5 索引构建脚本 |
| `scripts/build_features.py` | 为 train/dev 生成 34 维候选特征（训练/验证用） |
| `scripts/train_listwise.py` | listwise 重排器训练入口 |
| `scripts/make_report.py` | 实验报告（DOCX，含原生 OMML 公式与图表）生成脚本 |
| `post_train/collect_trajectories.py` | 硬锁定 `train` 100 题的多路教师轨迹采集脚本 |
| `post_train/filter_trajectories.py` | 仅基于 `train_labels.jsonl` 的质量筛选、去噪与漏斗统计脚本 |
| `post_train/train_lora.py` | Assistant-Only Loss Masking + 4× 末轮加权 PEFT LoRA 训练脚本 |
| `post_train/eval_compare.py` | 训练前后 `dev` 50 题指标、成本、工具分布与原始输出对照脚本 |
| `post_train/make_charts.py` | 后训练 3 张 300 DPI 可视化图表生成脚本 |
| `post_train/configs/qwen3_4b_lora.json` | 最终 Qwen3-4B LoRA v2 超参配置（附 LLaMA-Factory 备选配置） |
| `post_train/data/filtered_v2/` | 精选 56 条 SFT 轨迹、漏斗统计（`train_sft_stats.json`）及 22 组 DPO 对 |
| `post_train/checkpoints/qwen3-4b-ir-lora-v2/` | 可检查的 LoRA v2 适配器权重（`adapter_model.safetensors`、配置与训练日志） |
| `post_train/reports/` | v1 / v2 各 epoch 训练前后对照报告（Markdown + JSON） |
| `run.sh` / `run.ps1` | 无模型基线统一运行入口 |
| `run_agent.sh` / `run_agent.ps1` | Agent 统一运行入口（需本地 vLLM 服务） |
| `output/dev_final3/` / `output/test_model_free/` | 无模型基线 dev / test 完整结果与 traces |
| `output/dev_agent_final/` / `output/test_final/` | Qwen3-30B Agent 正式 dev / test 结果、run_info 与 traces |
| `output/dev_student_before/` / `dev_student_v2_ep2/` | 4B 小模型后训练前 / 后 dev 50 题完整结果与 traces（另附 Ep1 与 v1 消融目录） |
| `tests/` | 38 项单元测试（含 `test_post_train.py` 后训练防泄漏与掩码单测） |
| `agent_experiment/dcode_validation.log` | dcode 0.1.40 + Qwen3-30B 的最终 dev/test 检查记录 |
| `report/` | 实验报告（`docx`/`pdf`）、5 张高清图表与后训练独立章节文档 |

## 4. 结果与合规性

验证集（50 题）核心结果汇总：

| 方法 | GoldHit@1 | GoldHit@5 | GoldHit@10（主指标） | EvidenceRecall@10 | AnswerEM | Raw Hit@10（去兜底） | 平均调用 | 平均耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无模型基线（`dev_final3`） | 0.20 | 0.42 | 0.58 | 0.2793 | 0.04 | — | 0.0 | 8.87 s |
| Qwen3-4B 训练前（`dev_student_before`） | 0.30 | 0.46 | 0.58 | 0.3120 | 0.26 | 0.32 | 4.84 | 10.65 s |
| **Qwen3-4B LoRA v2 Ep2（`dev_student_v2_ep2`）** | **0.34** | **0.50** | **0.60** | **0.3144** | 0.20 | **0.40** | **7.82** | **13.32 s** |
| **Qwen3-30B Agent（`dev_agent_final`，正式提交）** | **0.34** | 0.46 | **0.60** | **0.3430** | **0.28** | — | 17.18 | 19.16 s |

- **Agent 测试集**（`output/test_final/`）50 题：50/50 为 ok，提交前已用
  `check_results.py --split test --submission` 检查；测试标签由教师保存，因此本地
  不计算测试 Hit。测试结果目录包含 50 条 `model_tool` 日志对应的 traces。
- **小模型后训练结果**（`output/dev_student_before/` 与 `output/dev_student_v2_ep2/`）：
  全部 50/50 题通过 `check_results.py --split dev --submission` 校验；训练后在同流程下
  GoldHit@10 追平 30B（0.60）、GoldHit@5 反超 30B（0.50 vs 0.46）、去兜底前 Raw Hit@10
  由 0.32 升至 0.40（+25%），同时工具调用次数减少 54.5%、输入 token 减少 74.3%，JSON
  合法解析率 100%、重复/预算强停率 0%。
- **无模型基线**（`output/dev_final3/` 与 `output/test_model_free/`）：验证集
  GoldHit@10 = 0.58、Hit@5 = 0.42、Hit@1 = 0.20、EvidenceRecall@10 = 0.2793、
  AnswerEM = 0.04、completion = 1.00；每题 0 次模型工具调用、6 个 retrieval 事件。
- Agent 每题的模型工具调用均不超过协议上限 32；本实现工作预算为 20。每次工具
  输出不超过 12,000 字符，返回最多 10 篇文档、5 段引用；最终选区最多保留 2 篇
  基线外新文档，其余由无模型基线补齐。
- 代码不读取验证/测试标签，不联网。无模型基线不调用模型；Agent 与后训练实验均只访问本地
  vLLM 服务。训练标签仅用于离线重排器训练与后训练轨迹筛选（`collect_trajectories.py` 与
  `filter_trajectories.py` 均内置硬防泄漏校验）；验证标签只用于报告、消融与参数/checkpoint
  选择；测试集没有任何标签参与。
- 无模型失败路径：`solve()` 捕获异常后使用 `tools.search`/`tools.read` 的通用关键词
  兜底并写入 `fallback_keyword_search` 日志，不会静默漏题。Agent 失败/模型不可用时
  会优先退回已经由首个强制 `hybrid_search` 暴露的基线结果，并保留其日志。
- 最终 dev/test 的 `check_results.py` 与 dev 指标由远端 dcode 0.1.40（Qwen3-30B 端点）
  再次执行复核，记录见 `agent_experiment/dcode_validation.log`；全部 38 项单元测试通过。

