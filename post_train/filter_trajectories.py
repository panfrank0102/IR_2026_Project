#!/usr/bin/env python3
"""Filter and denoise collected teacher trajectories using ONLY train_labels.jsonl.

Outputs:
- sft_train.jsonl        : Clean OpenAI messages+tools dataset for `post_train/train_lora.py`
- sft_llamafactory.json  : Ready-to-use OpenAI-format JSON for LLaMA-Factory
- dpo_pairs.jsonl        : Optional chosen/rejected trajectory pairs on train for Stage-2 DPO
- train_sft_stats.json   : Detailed filtering funnel and length/tool statistics for the report

Strictly refuses any trajectory whose question ID is not in `datas/train_labels.jsonl`.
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

from ir2026 import normalize_answer, read_jsonl  # noqa: E402


def _answer_matches(pred: str, gold: str, mode: str) -> tuple[bool, bool, bool]:
    """Returns (passes_mode, exact_match, contains_match)."""
    p = normalize_answer(pred or "")
    g = normalize_answer(gold or "")
    em = bool(p and g and p == g)
    contains = em or (bool(p and g) and len(g) >= 3 and (g in p or (len(p) >= 3 and p in g)))
    if mode == "em":
        return em, em, contains
    if mode == "contains":
        return contains, em, contains
    return True, em, contains


def _tool_sequence_signature(messages: list[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
    seq: list[tuple[str, str]] = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            args = str(fn.get("arguments") or "")
            seq.append((name, args))
    return tuple(seq)


def _validate_message_structure(messages: list[dict[str, Any]]) -> tuple[bool, str, int, bool]:
    """Validate OpenAI multi-turn tool-calling structure.

    Returns: (is_valid, reason, tool_call_count, has_tool_error)
    """
    if not isinstance(messages, list) or len(messages) < 4:
        return False, "too_short", 0, False
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return False, "bad_prefix_roles", 0, False
    last = messages[-1]
    if last.get("role") != "assistant" or last.get("tool_calls"):
        return False, "bad_final_turn", 0, False
    if not str(last.get("content") or "").strip():
        return False, "empty_final_content", 0, False

    pending_ids: list[str] = []
    tool_calls = 0
    has_tool_error = False
    first_tool_name: str | None = None

    for msg in messages[2:]:
        role = msg.get("role")
        if role == "assistant":
            if pending_ids:
                return False, "unmatched_tool_call_id", tool_calls, has_tool_error
            calls = msg.get("tool_calls") or []
            if calls:
                for c in calls:
                    cid = c.get("id")
                    fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                    fname = fn.get("name")
                    if not cid or not fname:
                        return False, "malformed_tool_call", tool_calls, has_tool_error
                    if first_tool_name is None:
                        first_tool_name = str(fname)
                    pending_ids.append(str(cid))
                    tool_calls += 1
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            if not pending_ids or cid != pending_ids[0]:
                return False, "tool_response_order_mismatch", tool_calls, has_tool_error
            pending_ids.pop(0)
            content = str(msg.get("content") or "")
            try:
                obs = json.loads(content)
                if isinstance(obs, dict) and obs.get("error"):
                    has_tool_error = True
            except Exception:
                has_tool_error = True
        elif role == "user":
            if pending_ids:
                return False, "user_during_pending_tool", tool_calls, has_tool_error
        else:
            return False, f"unexpected_role:{role}", tool_calls, has_tool_error

    if pending_ids:
        return False, "dangling_tool_call", tool_calls, has_tool_error
    if tool_calls < 1:
        return False, "zero_tool_calls", tool_calls, has_tool_error
    if first_tool_name != "hybrid_search":
        return False, "first_tool_not_hybrid_search", tool_calls, has_tool_error
    return True, "ok", tool_calls, has_tool_error


STOP_TOOLS_PROMPT = "Stop using tools. Return only the final JSON object with answer, doc_ids and status."


def _strip_synthetic_stop_prompt(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Remove synthetic 'Stop using tools...' turn when sandwiched between tool and final assistant."""
    if (
        len(messages) >= 5
        and messages[-1].get("role") == "assistant"
        and not messages[-1].get("tool_calls")
        and messages[-2].get("role") == "user"
        and str(messages[-2].get("content") or "").strip() == STOP_TOOLS_PROMPT
        and messages[-3].get("role") == "tool"
    ):
        return messages[:-2] + [messages[-1]], True
    return messages, False


def _total_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False, separators=(",", ":"))) for m in messages)


def filter_trajectories(
    raw_dir: Path,
    labels_path: Path,
    min_hit_k: int = 5,
    answer_match: str = "contains",
    max_tool_calls: int = 18,
    max_per_question: int = 2,
    max_chars: int = 90000,
    allow_duplicate_stop: bool = False,
    allow_budget_capped: bool = False,
    allow_recovery_turns: bool = False,
    allow_tool_errors: bool = False,
    allow_fabricated_docs: bool = False,
    use_final_docs: bool = False,
    strip_stop_prompt: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter raw train trajectories and optionally construct DPO pairs."""
    labels = {row["id"]: row for row in read_jsonl(labels_path)}
    files = sorted(p for p in raw_dir.glob("*.json") if p.name != "collect_summary.json")
    if not files:
        raise FileNotFoundError(f"No trajectory JSON files found in {raw_dir}")

    funnel: Counter[str] = Counter()
    all_scored: dict[str, list[dict[str, Any]]] = {}
    passed_by_q: dict[str, list[dict[str, Any]]] = {}

    for path in files:
        funnel["raw_total"] += 1
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            funnel["drop_invalid_json_file"] += 1
            continue

        qid = str(rec.get("id", ""))
        if qid not in labels:
            raise ValueError(
                f"Leakage guard triggered: trajectory '{path.name}' has id='{qid}' "
                f"which is NOT in {labels_path.name}. Only train trajectories are allowed."
            )

        gold = labels[qid]
        gids = set(gold["gold_doc_ids"])
        eids = set(gold["evidence_doc_ids"])
        messages = rec.get("messages") or []
        tools = rec.get("tools") or []
        result = rec.get("result") or {}
        meta = rec.get("meta") or {}

        struct_ok, struct_reason, msg_tool_calls, has_tool_err = _validate_message_structure(messages)
        total_chars = _total_chars(messages)
        raw_ids = list(meta.get("raw_model_valid_doc_ids") or [])
        final_ids = list(result.get("doc_ids") or [])
        eval_ids = final_ids if use_final_docs else raw_ids

        hit1 = int(bool(set(eval_ids[:1]) & gids))
        hit5 = int(bool(set(eval_ids[:5]) & gids))
        hit10 = int(bool(set(eval_ids[:10]) & gids))
        ev_recall = len(set(eval_ids[:10]) & eids) / len(eids)

        raw_answer = str(meta.get("raw_model_answer") or result.get("answer") or "")
        ans_ok, ans_em, ans_contains = _answer_matches(raw_answer, gold["answer"], answer_match)
        hit_map = {1: hit1, 5: hit5, 10: hit10}
        hit_ok = bool(hit_map[min_hit_k])

        item = {
            "id": qid,
            "rollout_tag": rec.get("rollout_tag"),
            "source_file": path.name,
            "model": rec.get("model"),
            "temperature": rec.get("temperature"),
            "tools": tools,
            "messages": messages,
            "metrics": {
                "gold_hit_at_1": hit1,
                "gold_hit_at_5": hit5,
                "gold_hit_at_10": hit10,
                "evidence_recall_at_10": round(ev_recall, 4),
                "answer_em": int(ans_em),
                "answer_contains": int(ans_contains),
                "tool_calls": msg_tool_calls,
                "total_chars": total_chars,
                "approx_tokens": total_chars // 4,
            },
            "meta": meta,
            "passed": False,
            "drop_reason": None,
        }
        all_scored.setdefault(qid, []).append(item)

        # Ordered quality filter funnel.
        reason: str | None = None
        if not struct_ok:
            reason = f"drop_structure:{struct_reason}"
        elif not meta.get("parsed_ok"):
            reason = "drop_unparsed_json"
        elif result.get("status") != "ok":
            reason = "drop_status_not_ok"
        elif not allow_fabricated_docs and meta.get("fabricated_doc_ids"):
            reason = "drop_fabricated_doc_ids"
        elif not allow_recovery_turns and int(meta.get("recovery_turns_used") or 0) > 0:
            reason = "drop_recovery_turns"
        elif not allow_duplicate_stop and bool(meta.get("duplicate_triggered")):
            reason = "drop_duplicate_stop"
        elif not allow_budget_capped and bool(meta.get("work_budget_capped")):
            reason = "drop_budget_capped"
        elif not allow_tool_errors and has_tool_err:
            reason = "drop_tool_error"
        elif msg_tool_calls > max_tool_calls:
            reason = "drop_too_many_tool_calls"
        elif total_chars > max_chars:
            reason = "drop_too_long_chars"
        elif not hit_ok:
            reason = f"drop_missed_gold_hit_at_{min_hit_k}"
        elif not ans_ok:
            reason = f"drop_answer_mismatch_{answer_match}"

        if reason is not None:
            funnel[reason] += 1
            item["drop_reason"] = reason
            continue

        funnel["passed_all_filters"] += 1
        if strip_stop_prompt:
            cleaned_msgs, stripped = _strip_synthetic_stop_prompt(item["messages"])
            if stripped:
                item["messages"] = cleaned_msgs
                item["metrics"]["total_chars"] = _total_chars(cleaned_msgs)
                item["metrics"]["approx_tokens"] = item["metrics"]["total_chars"] // 4
                funnel["stripped_stop_prompt"] += 1
        item["passed"] = True
        passed_by_q.setdefault(qid, []).append(item)

    # Per-question ranking and action-sequence deduplication.
    # Prefer clean voluntary stops (stop_reason == 'parsed_json') and Hit@1 + EM + shorter trajectories.
    selected: list[dict[str, Any]] = []
    for qid in sorted(passed_by_q):
        cands = passed_by_q[qid]
        cands.sort(
            key=lambda x: (
                0 if (x.get("meta") or {}).get("stop_reason") == "parsed_json" else 1,
                -x["metrics"]["gold_hit_at_1"],
                -x["metrics"]["answer_em"],
                -x["metrics"]["gold_hit_at_5"],
                -x["metrics"]["evidence_recall_at_10"],
                x["metrics"]["tool_calls"],
                x["metrics"]["total_chars"],
            )
        )
        seen_seqs: set[tuple[tuple[str, str], ...]] = set()
        kept = 0
        for cand in cands:
            sig = _tool_sequence_signature(cand["messages"])
            if sig in seen_seqs:
                funnel["drop_duplicate_action_seq"] += 1
                continue
            seen_seqs.add(sig)
            selected.append(cand)
            kept += 1
            if kept >= max_per_question:
                break

    # Build optional DPO pairs: best passed trajectory vs a structurally valid failed/redundant one.
    dpo_pairs: list[dict[str, Any]] = []
    for qid, passed_list in sorted(passed_by_q.items()):
        best = sorted(
            passed_list,
            key=lambda x: (
                -x["metrics"]["gold_hit_at_1"],
                -x["metrics"]["answer_em"],
                x["metrics"]["tool_calls"],
                x["metrics"]["total_chars"],
            ),
        )[0]
        failed_cands = [
            x for x in all_scored.get(qid, [])
            if not x["passed"]
            and isinstance(x.get("messages"), list)
            and len(x["messages"]) >= 4
            and x["messages"][-1].get("role") == "assistant"
            and not x["messages"][-1].get("tool_calls")
        ]
        if not failed_cands:
            continue
        # Prefer a rejected sample that is syntactically complete (easier DPO signal) but missed gold or looped.
        failed_cands.sort(
            key=lambda x: (
                x["metrics"]["gold_hit_at_10"],
                x["metrics"]["answer_em"],
                -x["metrics"]["tool_calls"],
            )
        )
        worst = failed_cands[0]
        dpo_pairs.append({
            "id": qid,
            "tools": best["tools"],
            "chosen": best["messages"],
            "rejected": worst["messages"],
            "chosen_metrics": best["metrics"],
            "rejected_metrics": worst["metrics"],
            "rejected_reason": worst["drop_reason"],
        })

    # Aggregate statistics.
    tool_counts: Counter[str] = Counter()
    assistant_turns = 0
    for rec in selected:
        for msg in rec["messages"]:
            if msg.get("role") == "assistant":
                assistant_turns += 1
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                    tool_counts[str(fn.get("name") or "unknown")] += 1

    n_sel = len(selected)
    chars_list = sorted(x["metrics"]["total_chars"] for x in selected)
    calls_list = sorted(x["metrics"]["tool_calls"] for x in selected)
    stats = {
        "labels_source": str(labels_path.name),
        "total_train_questions": len(labels),
        "filter_config": {
            "min_hit_k": min_hit_k,
            "answer_match": answer_match,
            "max_tool_calls": max_tool_calls,
            "max_per_question": max_per_question,
            "max_chars": max_chars,
            "allow_duplicate_stop": allow_duplicate_stop,
            "allow_budget_capped": allow_budget_capped,
            "allow_recovery_turns": allow_recovery_turns,
            "allow_tool_errors": allow_tool_errors,
            "allow_fabricated_docs": allow_fabricated_docs,
            "use_final_docs": use_final_docs,
            "strip_stop_prompt": strip_stop_prompt,
        },
        "funnel": dict(funnel),
        "selected_trajectories": n_sel,
        "unique_questions_covered": len({x["id"] for x in selected}),
        "total_assistant_turns": assistant_turns,
        "dpo_pairs_count": len(dpo_pairs),
        "mean_tool_calls": round(sum(calls_list) / n_sel, 2) if n_sel else 0.0,
        "median_tool_calls": calls_list[n_sel // 2] if n_sel else 0,
        "mean_chars": round(sum(chars_list) / n_sel, 1) if n_sel else 0.0,
        "p90_chars": chars_list[int(0.9 * (n_sel - 1))] if n_sel else 0,
        "max_chars_observed": chars_list[-1] if n_sel else 0,
        "mean_approx_tokens": round(sum(chars_list) / (4 * n_sel), 1) if n_sel else 0.0,
        "selected_gold_hit_at_1": round(sum(x["metrics"]["gold_hit_at_1"] for x in selected) / n_sel, 4) if n_sel else 0.0,
        "selected_answer_em": round(sum(x["metrics"]["answer_em"] for x in selected) / n_sel, 4) if n_sel else 0.0,
        "tool_distribution": dict(tool_counts),
    }
    return selected, dpo_pairs, stats


def _to_llamafactory_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Convert to LLaMA-Factory OpenAI-messages + tools format."""
    return {
        "messages": rec["messages"],
        "tools": json.dumps(rec["tools"], ensure_ascii=False),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "post_train" / "data" / "raw_trajectories",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "post_train" / "data" / "filtered",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "datas" / "train_labels.jsonl",
        help="Must point to train_labels.jsonl.",
    )
    parser.add_argument("--min-hit-k", type=int, choices=[1, 5, 10], default=5)
    parser.add_argument("--answer-match", choices=["em", "contains", "any"], default="contains")
    parser.add_argument("--max-tool-calls", type=int, default=18)
    parser.add_argument("--max-per-question", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=90000)
    parser.add_argument("--allow-duplicate-stop", action="store_true")
    parser.add_argument("--allow-budget-capped", action="store_true")
    parser.add_argument("--allow-recovery-turns", action="store_true")
    parser.add_argument("--allow-tool-errors", action="store_true")
    parser.add_argument("--allow-fabricated-docs", action="store_true")
    parser.add_argument("--use-final-docs", action="store_true",
                        help="Check gold hit on recall-guarded final docs instead of raw model docs.")
    parser.add_argument("--strip-stop-prompt", action="store_true",
                        help="Strip synthetic 'Stop using tools...' user turn before final JSON so the student learns to stop proactively.")
    args = parser.parse_args(argv)

    if args.labels.name != "train_labels.jsonl":
        raise ValueError(
            f"Refusing labels file '{args.labels.name}'. Only 'train_labels.jsonl' is permitted."
        )

    selected, dpo_pairs, stats = filter_trajectories(
        raw_dir=args.raw_dir,
        labels_path=args.labels,
        min_hit_k=args.min_hit_k,
        answer_match=args.answer_match,
        max_tool_calls=args.max_tool_calls,
        max_per_question=args.max_per_question,
        max_chars=args.max_chars,
        allow_duplicate_stop=args.allow_duplicate_stop,
        allow_budget_capped=args.allow_budget_capped,
        allow_recovery_turns=args.allow_recovery_turns,
        allow_tool_errors=args.allow_tool_errors,
        allow_fabricated_docs=args.allow_fabricated_docs,
        use_final_docs=args.use_final_docs,
        strip_stop_prompt=args.strip_stop_prompt,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "sft_train.jsonl"
    with sft_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in selected:
            row = {
                "id": rec["id"],
                "rollout_tag": rec["rollout_tag"],
                "tools": rec["tools"],
                "messages": rec["messages"],
                "metrics": rec["metrics"],
            }
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    lf_path = args.out_dir / "sft_llamafactory.json"
    lf_rows = [_to_llamafactory_record(rec) for rec in selected]
    lf_path.write_text(json.dumps(lf_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dpo_path = args.out_dir / "dpo_pairs.jsonl"
    with dpo_path.open("w", encoding="utf-8", newline="\n") as fh:
        for pair in dpo_pairs:
            fh.write(json.dumps(pair, ensure_ascii=False, allow_nan=False) + "\n")

    stats_path = args.out_dir / "train_sft_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[filter] Wrote {len(selected)} SFT trajectories -> {sft_path}")
    print(f"[filter] Wrote {len(lf_rows)} LLaMA-Factory records -> {lf_path}")
    print(f"[filter] Wrote {len(dpo_pairs)} DPO pairs -> {dpo_path}")
    print(f"[filter] Stats -> {stats_path}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
