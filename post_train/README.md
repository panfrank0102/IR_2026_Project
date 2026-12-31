# IR 2026 小模型后训练方案（轨迹蒸馏 + LoRA SFT）

本目录实现了完整的、可复现的检索 Agent 小模型后训练流水线，严格遵循课程后训练规范：

1. **数据零泄漏**：轨迹采集脚本硬锁定只读取 `datas/train.jsonl`（100 题），筛选脚本硬锁定只读取 `datas/train_labels.jsonl`，出现任何非 `train` 题号立即报错中断。
2. **严格 Assistant-Only Loss Masking**：`system`、`user` 及所有 `tool` 返回观测均设 `label = -100`，仅对模型生成的工具调用（`tool_calls`）和最终 JSON 答案计算交叉熵损失。
3. **同流程公平对照**：同一小模型（默认 `Qwen/Qwen3-4B-Instruct-2507`）在同一套 `agent/agent_solution.py` 工具与预算下分别评测训练前（Base）与训练后（Base + LoRA），同时汇报正式协议指标、Token/步数成本、工具分布变化，以及**去除基线召回保护前的模型原始输出指标**。

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `post_train/collect_trajectories.py` | 仅在 `train` 100 题上运行强教师模型，支持 Best-of-N 多采样（第 0 路贪婪 + 后续随机）、多进程并行与断点续跑 |
| `post_train/filter_trajectories.py` | 基于 `train_labels.jsonl` 做结构校验、质量过滤、去重与排序，输出 SFT JSONL、LLaMA-Factory JSON、可选 DPO 对和漏斗统计 |
| `post_train/train_lora.py` | PyTorch + Transformers + PEFT LoRA SFT 训练脚本，内置精确 ChatML / 通用模板 Assistant-Only Masking 与 `--dry-run` 校验 |
| `post_train/configs/qwen3_4b_lora.json` | `Qwen3-4B-Instruct-2507` 推荐 LoRA 超参配置（`r=16, alpha=32, lr=5e-5, epochs=3, max_seq_len=16384`） |
| `post_train/configs/llamafactory_sft.yaml` | 备选 LLaMA-Factory 一键训练配置（配套 `dataset_info.json`） |
| `post_train/eval_compare.py` | 训练前后 `dev` 50 题自动对照脚本，输出 Markdown 对比表、工具分布、成本与逐题增减案例 |
| `post_train/run_post_train.sh` | GPU 服务器端到端分阶段执行脚本 |
| `post_train/requirements_train.txt` | GPU 服务器训练依赖（不影响主项目零第三方依赖推理） |

## GPU 服务器执行流程

### 0. 准备索引与训练依赖

```bash
# 构建两个 FTS5 索引（如尚未构建）
python3 scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize
python3 scripts/build_index.py --corpus corpus --output index/fts5_content.db --normalize --drop-stopwords

# 安装训练依赖（仅 LoRA 训练阶段需要）
pip install -r post_train/requirements_train.txt
```

### 1. 强教师模型采集 `train` 100 题交互轨迹

先启动强教师模型 vLLM 服务（例如 8130 端口运行 `Qwen3-30B-A3B-Instruct-2507-FP8`），再采集每题 4 条轨迹（第 0 条 `temp=0`，第 1–3 条 `temp=0.6`）：

```bash
STAGE=collect ROLLOUTS=4 WORKERS=4 bash post_train/run_post_train.sh
```

### 2. 质量筛选与去噪（仅用 `train_labels.jsonl`）

过滤掉解析失败、捏造 `doc_id`、触发重复强停、触及 20 步上限、工具报错或未命中 `gold_doc_ids` 的轨迹，每题按「Hit@1 → AnswerEM → Hit@5 → 更少步数」保留最多 2 条不同动作序列的优质轨迹：

```bash
STAGE=filter bash post_train/run_post_train.sh
```

过滤统计保存在 `post_train/data/filtered/train_sft_stats.json`，可直接写入实验报告。

### 3. 评测训练前小模型（Base）

启动小模型 vLLM 服务（例如 8131 端口）：

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
  --host 127.0.0.1 --port 8131 \
  --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

运行 `dev` 50 题基线评测（同时自动导出原始诊断轨迹用于对比）：

```bash
STAGE=eval_before bash post_train/run_post_train.sh
```

### 4. 小模型 LoRA SFT 训练

建议先用 `--dry-run` 验证 tokenization 截断比例与 Assistant-Only 监督 token 占比，再正式训练：

```bash
python3 post_train/train_lora.py --config post_train/configs/qwen3_4b_lora.json --dry-run
STAGE=train bash post_train/run_post_train.sh
```

（如更习惯用 LLaMA-Factory，也可直接运行 `llamafactory-cli train post_train/configs/llamafactory_sft.yaml`。）

训练完成后，适配器保存在 `post_train/checkpoints/qwen3-4b-ir-lora/`（每个 epoch 也会保留独立 checkpoint 供 `dev` 选参）。

### 5. 评测训练后小模型（Base + LoRA）并生成对照报告

重启小模型 vLLM 并挂载 LoRA 适配器：

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 \
  --host 127.0.0.1 --port 8131 \
  --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-lora \
  --lora-modules qwen3-4b-ir-lora=post_train/checkpoints/qwen3-4b-ir-lora
```

执行评测与自动对比：

```bash
STAGE=eval_after bash post_train/run_post_train.sh
STAGE=compare    bash post_train/run_post_train.sh
```

对照报告自动生成在 `post_train/reports/qwen3_4b_compare/compare_report.md` 和 `compare_report.json`。

## 扩展接口说明

为配合后训练，`agent/agent_solution.py` 仅新增了三个默认关闭的环境变量钩子（未设置时与原提交代码行为完全一致）：

- `IR_AGENT_TEMPERATURE`：覆盖采样温度（默认 `0.0`，仅 `train` 多路采样时设为 `0.6`）。
- `IR_AGENT_DUMP_TRAJ_DIR`：将每题完整 `messages`、`tools` 与去兜底前的原始 `raw_model_doc_ids` 写入指定目录。
- `IR_AGENT_ROLLOUT_TAG`：为多路采样文件名添加后缀（如 `r0`、`r1`）。
