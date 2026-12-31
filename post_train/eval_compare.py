#!/usr/bin/env python3
"""Compare Before vs. After post-training runs under the exact same retrieval protocol.

Reports:
1. Official dev metrics (`GoldHit@1/5/10`, `EvidenceRecall@10`, `AnswerEM`, `completion_rate`, `effect_points_out_of_6`).
2. Cost & efficiency (`mean_tool_calls`, `mean_elapsed_seconds`, `mean_input_tokens`, `mean_output_tokens`).
3. Tool usage distribution across all 5 agent tools and tool-error rates.
4. Optional raw-model (pre-recall-guard) metrics & format hygiene when `--before-traj-dir` / `--after-traj-dir` are supplied.
5. Per-query win/loss ID lists for qualitative error analysis in the report.

Example:
    python3 post_train/eval_compare.py \
        --split dev \
        --before-dir output/dev_student_before \
        --after-dir output/dev_student_after \
        --before-traj-dir post_train/data/dev_before_trajs \
        --after-traj-dir post_train/data/dev_after_trajs \
        --out-dir post_train/reports/qwen3_4b_compare
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir2026 import evaluate, load_questions, normalize_answer, read_jsonl  # noqa: E402


def _summarize_run(run_dir: Path, split: str, labels_path: Path, traj_dir: Path | None = None) -> dict[str, Any]:
    questions = load_questions(ROOT / "datas" / f"{split}.jsonl")
    results = read_jsonl(run_dir / "results.jsonl")
    labels = read_jsonl(labels_path)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))

    metrics, per_query = evaluate(questions, results, labels)
    per_q_map = {row["id"]: row for row in per_query}

    # Token & latency statistics from results.jsonl.
    in_tokens: list[int] = []
    out_tokens: list[int] = []
    for r in results:
        u = r.get("usage") or {}
        if isinstance(u.get("model_input_tokens"), int):
            in_tokens.append(u["model_input_tokens"])
        if isinstance(u.get("model_output_tokens"), int):
            out_tokens.append(u["model_output_tokens"])

    # Tool usage distribution from traces/*.jsonl.
    tool_counts: Counter[str] = Counter()
    tool_errors = 0
    total_model_tools = 0
    max_tool_budget_hits = 0
    trace_dir = run_dir / "traces"
    for r in results:
        qid = r["id"]
        tpath = trace_dir / f"{qid}.jsonl"
        if not tpath.is_file():
            continue
        events = read_jsonl(tpath)
        q_model_tools = 0
        for ev in events:
            if ev.get("event_type", "model_tool") != "model_tool":
                continue
            q_model_tools += 1
            total_model_tools += 1
            tool_counts[str(ev.get("tool") or "unknown")] += 1
            if ev.get("error"):
                tool_errors += 1
        if q_model_tools >= 20:
            max_tool_budget_hits += 1

    n = len(results)
    cost = {
        "mean_tool_calls": round(metrics["mean_tool_calls"], 3),
        "mean_elapsed_seconds": round(metrics["mean_elapsed_seconds"], 3),
        "mean_input_tokens": round(sum(in_tokens) / len(in_tokens), 1) if in_tokens else None,
        "mean_output_tokens": round(sum(out_tokens) / len(out_tokens), 1) if out_tokens else None,
        "total_input_tokens": sum(in_tokens) if in_tokens else None,
        "total_output_tokens": sum(out_tokens) if out_tokens else None,
        "tool_error_rate": round(tool_errors / total_model_tools, 4) if total_model_tools else 0.0,
        "hit_20_call_cap_rate": round(max_tool_budget_hits / n, 4) if n else 0.0,
        "tool_counts": dict(tool_counts),
        "tool_share": {
            k: round(v / total_model_tools, 4) for k, v in sorted(tool_counts.items())
        } if total_model_tools else {},
    }

    raw_diag: dict[str, Any] | None = None
    if traj_dir is not None and traj_dir.is_dir():
        lmap = {row["id"]: row for row in labels}
        raw_h1 = raw_h5 = raw_h10 = raw_em = parsed_ok = fabricated = dup_stop = cap_stop = rec_turns = 0
        raw_ev_sum = 0.0
        matched = 0
        for q in questions:
            qid = q["id"]
            cand = traj_dir / f"{qid}.json"
            if not cand.is_file():
                matches = sorted(traj_dir.glob(f"{qid}__*.json"))
                cand = matches[0] if matches else cand
            if not cand.is_file():
                continue
            rec = json.loads(cand.read_text(encoding="utf-8"))
            meta = rec.get("meta") or {}
            gold = lmap[qid]
            gids = set(gold["gold_doc_ids"])
            eids = set(gold["evidence_doc_ids"])
            rids = list(meta.get("raw_model_valid_doc_ids") or [])
            rans = str(meta.get("raw_model_answer") or "")
            matched += 1
            raw_h1 += int(bool(set(rids[:1]) & gids))
            raw_h5 += int(bool(set(rids[:5]) & gids))
            raw_h10 += int(bool(set(rids[:10]) & gids))
            raw_ev_sum += len(set(rids[:10]) & eids) / len(eids)
            raw_em += int(bool(rans.strip()) and normalize_answer(rans) == normalize_answer(gold["answer"]))
            parsed_ok += int(bool(meta.get("parsed_ok")))
            fabricated += int(bool(meta.get("fabricated_doc_ids")))
            dup_stop += int(bool(meta.get("duplicate_triggered")))
            cap_stop += int(bool(meta.get("work_budget_capped")))
            rec_turns += int(int(meta.get("recovery_turns_used") or 0) > 0)
        if matched:
            raw_diag = {
                "matched_trajectories": matched,
                "raw_gold_hit_at_1": round(raw_h1 / matched, 4),
                "raw_gold_hit_at_5": round(raw_h5 / matched, 4),
                "raw_gold_hit_at_10": round(raw_h10 / matched, 4),
                "raw_evidence_recall_at_10": round(raw_ev_sum / matched, 4),
                "raw_answer_em": round(raw_em / matched, 4),
                "json_parse_rate": round(parsed_ok / matched, 4),
                "fabricated_doc_id_rate": round(fabricated / matched, 4),
                "duplicate_stop_rate": round(dup_stop / matched, 4),
                "work_budget_cap_rate": round(cap_stop / matched, 4),
                "recovery_turn_rate": round(rec_turns / matched, 4),
            }

    return {
        "run_dir": str(run_dir),
        "method": info.get("method"),
        "method_type": info.get("method_type"),
        "model": info.get("model"),
        "split": split,
        "metrics": metrics,
        "cost": cost,
        "raw_diagnostics": raw_diag,
        "per_query": per_q_map,
    }


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int):
        return str(val)
    return f"{float(val):.{digits}f}"


def _fmt_delta(before: Any, after: Any, digits: int = 4) -> str:
    if before is None or after is None:
        return "N/A"
    diff = float(after) - float(before)
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{digits}f}"


def compare_runs(
    before_dir: Path,
    after_dir: Path,
    split: str = "dev",
    labels_path: Path | None = None,
    before_traj_dir: Path | None = None,
    after_traj_dir: Path | None = None,
    before_label: str = "训练前 (Before)",
    after_label: str = "训练后 (After)",
) -> tuple[dict[str, Any], str]:
    labels_file = labels_path or (ROOT / "datas" / f"{split}_labels.jsonl")
    if not labels_file.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_file}")

    before = _summarize_run(before_dir, split, labels_file, before_traj_dir)
    after = _summarize_run(after_dir, split, labels_file, after_traj_dir)

    qids = sorted(set(before["per_query"]) & set(after["per_query"]))
    diffs = {
        "improved_hit10": [q for q in qids if before["per_query"][q]["gold_hit_at_10"] == 0 and after["per_query"][q]["gold_hit_at_10"] == 1],
        "regressed_hit10": [q for q in qids if before["per_query"][q]["gold_hit_at_10"] == 1 and after["per_query"][q]["gold_hit_at_10"] == 0],
        "improved_hit1": [q for q in qids if before["per_query"][q]["gold_hit_at_1"] == 0 and after["per_query"][q]["gold_hit_at_1"] == 1],
        "regressed_hit1": [q for q in qids if before["per_query"][q]["gold_hit_at_1"] == 1 and after["per_query"][q]["gold_hit_at_1"] == 0],
        "improved_em": [q for q in qids if before["per_query"][q]["answer_em"] == 0 and after["per_query"][q]["answer_em"] == 1],
        "regressed_em": [q for q in qids if before["per_query"][q]["answer_em"] == 1 and after["per_query"][q]["answer_em"] == 0],
    }

    report_obj = {
        "split": split,
        "before_label": before_label,
        "after_label": after_label,
        "before": {k: v for k, v in before.items() if k != "per_query"},
        "after": {k: v for k, v in after.items() if k != "per_query"},
        "query_diffs": diffs,
    }

    lines = [
        f"# 后训练对照评测报告（{split}，{before['metrics']['queries']} 题）",
        "",
        f"- **{before_label}**：`{before['model']}`（目录：`{before['run_dir']}`）",
        f"- **{after_label}**：`{after['model']}`（目录：`{after['run_dir']}`）",
        "",
        "## 1. 核心检索与问答指标（正式协议口径）",
        "",
        f"| 指标 | {before_label} | {after_label} | 变化 (Δ) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, title in (
        ("gold_hit_at_1", "GoldHit@1"),
        ("gold_hit_at_5", "GoldHit@5"),
        ("gold_hit_at_10", "**GoldHit@10（主指标）**"),
        ("evidence_recall_at_10", "EvidenceRecall@10"),
        ("answer_em", "AnswerEM（辅助）"),
        ("completion_rate", "Completion Rate"),
        ("effect_points_out_of_6", "效果分（满分 6）"),
    ):
        b_val = before["metrics"].get(key)
        a_val = after["metrics"].get(key)
        lines.append(f"| {title} | {_fmt_num(b_val)} | {_fmt_num(a_val)} | {_fmt_delta(b_val, a_val)} |")

    lines.extend([
        "",
        "## 2. 调用成本与效率变化",
        "",
        f"| 成本指标 | {before_label} | {after_label} | 变化 (Δ) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for key, title, digits in (
        ("mean_tool_calls", "平均工具调用次数", 2),
        ("mean_elapsed_seconds", "平均单题耗时 (s)", 2),
        ("mean_input_tokens", "平均输入 Token", 1),
        ("mean_output_tokens", "平均输出 Token", 1),
        ("tool_error_rate", "工具报错率", 4),
        ("hit_20_call_cap_rate", "触及 20 步上限比例", 4),
    ):
        b_val = before["cost"].get(key)
        a_val = after["cost"].get(key)
        lines.append(f"| {title} | {_fmt_num(b_val, digits)} | {_fmt_num(a_val, digits)} | {_fmt_delta(b_val, a_val, digits)} |")

    all_tools = sorted(set(before["cost"]["tool_counts"]) | set(after["cost"]["tool_counts"]))
    if all_tools:
        lines.extend([
            "",
            "## 3. 工具使用分布变化",
            "",
            f"| 工具名 | {before_label} 次数 (占比) | {after_label} 次数 (占比) |",
            "| --- | ---: | ---: |",
        ])
        for t in all_tools:
            bc = before["cost"]["tool_counts"].get(t, 0)
            bs = before["cost"]["tool_share"].get(t, 0.0) * 100
            ac = after["cost"]["tool_counts"].get(t, 0)
            as_ = after["cost"]["tool_share"].get(t, 0.0) * 100
            lines.append(f"| `{t}` | {bc} ({bs:.1f}%) | {ac} ({as_:.1f}%) |")

    if before["raw_diagnostics"] and after["raw_diagnostics"]:
        lines.extend([
            "",
            "## 4. 模型原始输出诊断（去除基线召回保护前）",
            "",
            f"| 原始输出指标 | {before_label} | {after_label} | 变化 (Δ) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for key, title in (
            ("raw_gold_hit_at_1", "Raw GoldHit@1"),
            ("raw_gold_hit_at_5", "Raw GoldHit@5"),
            ("raw_gold_hit_at_10", "Raw GoldHit@10"),
            ("raw_evidence_recall_at_10", "Raw EvidenceRecall@10"),
            ("raw_answer_em", "Raw AnswerEM"),
            ("json_parse_rate", "JSON 合法解析率"),
            ("fabricated_doc_id_rate", "捏造文档 ID 比例"),
            ("duplicate_stop_rate", "重复调用强停比例"),
            ("work_budget_cap_rate", "触及工作预算强停比例"),
            ("recovery_turn_rate", "触发格式纠偏追问比例"),
        ):
            b_val = before["raw_diagnostics"].get(key)
            a_val = after["raw_diagnostics"].get(key)
            lines.append(f"| {title} | {_fmt_num(b_val)} | {_fmt_num(a_val)} | {_fmt_delta(b_val, a_val)} |")

    lines.extend([
        "",
        "## 5. 逐题变化明细（用于案例分析）",
        "",
        f"- **Hit@10 提升（{len(diffs['improved_hit10'])} 题）**：`{diffs['improved_hit10']}`",
        f"- **Hit@10 回退（{len(diffs['regressed_hit10'])} 题）**：`{diffs['regressed_hit10']}`",
        f"- **Hit@1 提升（{len(diffs['improved_hit1'])} 题）**：`{diffs['improved_hit1']}`",
        f"- **Hit@1 回退（{len(diffs['regressed_hit1'])} 题）**：`{diffs['regressed_hit1']}`",
        f"- **AnswerEM 提升（{len(diffs['improved_em'])} 题）**：`{diffs['improved_em']}`",
        f"- **AnswerEM 回退（{len(diffs['regressed_em'])} 题）**：`{diffs['regressed_em']}`",
        "",
    ])

    return report_obj, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    parser.add_argument("--before-dir", type=Path, required=True)
    parser.add_argument("--after-dir", type=Path, required=True)
    parser.add_argument("--before-traj-dir", type=Path)
    parser.add_argument("--after-traj-dir", type=Path)
    parser.add_argument("--before-label", default="训练前 (Before)")
    parser.add_argument("--after-label", default="训练后 (After)")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "post_train" / "reports" / "compare")
    args = parser.parse_args(argv)

    report_obj, md_text = compare_runs(
        before_dir=args.before_dir,
        after_dir=args.after_dir,
        split=args.split,
        labels_path=args.labels,
        before_traj_dir=args.before_traj_dir,
        after_traj_dir=args.after_traj_dir,
        before_label=args.before_label,
        after_label=args.after_label,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "compare_report.json"
    md_path = args.out_dir / "compare_report.md"
    json_path.write_text(json.dumps(report_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[eval_compare] Saved {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
