"""Unit tests for the IR2026 post-training pipeline (stdlib-only, no GPU needed)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agent.agent_solution as agent_sol
from ir2026 import Corpus, CorpusTools, read_jsonl
from post_train.collect_trajectories import ensure_train_only
from post_train.eval_compare import compare_runs
from post_train.filter_trajectories import filter_trajectories
from post_train.train_lora import IGNORE_INDEX, build_assistant_only_labels

ROOT = Path(__file__).resolve().parents[1]


def _make_mini_corpus(root: Path) -> Corpus:
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    texts = {
        "101": "Dell Technologies 2022 Annual Report: Non-GAAP operating expenses decreased 7% in FY2021.",
        "102": "Merck 2024 Financial Results: Worldwide sales were $15.6 billion.",
    }
    for doc_id, text in texts.items():
        fpath = docs_dir / f"{doc_id}.txt"
        fpath.write_text(text, encoding="utf-8")
        rows.append({
            "doc_id": doc_id,
            "path": f"docs/{doc_id}.txt",
            "url": f"https://example.test/{doc_id}",
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    (root / "documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return Corpus(root)


class _MockChatMLTokenizer:
    """Deterministic word/marker tokenizer emulating Qwen ChatML with optional offset_mapping."""

    def __init__(self, support_offsets: bool = True):
        self.support_offsets = support_offsets
        self._vocab: dict[str, int] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab) + 1
        return self._vocab[tok]

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            role = m["role"]
            if role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>{m['content']}</tool_response><|im_end|>\n")
            elif role == "assistant":
                body = m.get("content") or ""
                if m.get("tool_calls"):
                    body = "<tool_call>" + json.dumps(m["tool_calls"], separators=(",", ":")) + "</tool_call>"
                parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{m.get('content', '')}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def _split_with_offsets(self, text: str):
        # Split into 1-char tokens so exact boundary verification is airtight.
        ids = [self._id(ch) for ch in text]
        offsets = [(i, i + 1) for i in range(len(text))]
        return ids, offsets

    def __call__(self, text: str, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        if return_offsets_mapping and not self.support_offsets:
            raise TypeError("offsets unsupported")
        ids, offsets = self._split_with_offsets(text)
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens=False):
        ids, _ = self._split_with_offsets(text)
        return ids

    def decode(self, ids: list[int]) -> str:
        rev = {v: k for k, v in self._vocab.items()}
        return "".join(rev[i] for i in ids)


class _MockGenericTokenizer(_MockChatMLTokenizer):
    """Non-ChatML template tokenizer to verify generic incremental prefix-diff masking."""

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        parts = []
        for m in messages:
            role = m["role"].upper()
            content = m.get("content") or ""
            if m.get("tool_calls"):
                content = "CALL:" + json.dumps(m["tool_calls"], separators=(",", ":"))
            parts.append(f"[{role}]{content}[/{role}]\n")
        if add_generation_prompt:
            parts.append("[ASSISTANT]")
        return "".join(parts)


def _sample_trajectory(
    qid: str,
    raw_doc_ids: list[str],
    answer: str,
    *,
    tool_calls: int = 2,
    fabricated: list[str] | None = None,
    duplicate_triggered: bool = False,
    work_budget_capped: bool = False,
    recovery_turns_used: int = 0,
    tool_error: bool = False,
    parsed_ok: bool = True,
    status: str = "ok",
    extra_query: str = "q",
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"Question: {extra_query}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "hybrid_search", "arguments": json.dumps({"query": extra_query})},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": json.dumps({"results": [{"doc_id": d} for d in raw_doc_ids]}),
        },
    ]
    for step in range(1, tool_calls):
        cid = f"call_{step}"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": cid,
                "type": "function",
                "function": {"name": "open_doc", "arguments": json.dumps({"doc_id": raw_doc_ids[0], "step": step})},
            }],
        })
        obs = {"error": "boom"} if (tool_error and step == 1) else {"doc_id": raw_doc_ids[0], "text": "evidence"}
        messages.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(obs)})

    final_json = json.dumps({"answer": answer, "doc_ids": raw_doc_ids, "status": status})
    messages.append({"role": "assistant", "content": final_json})

    return {
        "id": qid,
        "question": extra_query,
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
        "temperature": 0.0,
        "rollout_tag": "r0",
        "tools": agent_sol._tool_schema(),
        "messages": messages,
        "result": {"answer": answer, "doc_ids": raw_doc_ids, "status": status},
        "meta": {
            "parsed_ok": parsed_ok,
            "stop_reason": "duplicate_tool" if duplicate_triggered else "parsed_json",
            "duplicate_triggered": duplicate_triggered,
            "work_budget_capped": work_budget_capped,
            "recovery_turns_used": recovery_turns_used,
            "raw_model_doc_ids": raw_doc_ids + (fabricated or []),
            "raw_model_valid_doc_ids": raw_doc_ids,
            "fabricated_doc_ids": fabricated or [],
            "raw_model_answer": answer,
            "baseline_doc_ids": raw_doc_ids,
            "tool_calls": tool_calls,
            "model_calls": tool_calls + 1,
            "elapsed_seconds": 3.5,
        },
    }


class PostTrainTests(unittest.TestCase):
    def test_collect_train_only_guard(self):
        ensure_train_only("train")
        with self.assertRaises(ValueError):
            ensure_train_only("dev")
        with self.assertRaises(ValueError):
            ensure_train_only("test")

    def test_agent_solution_trajectory_dump_and_temperature(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus = _make_mini_corpus(tmp_path / "corpus")
            dump_dir = tmp_path / "dumped"
            tools = CorpusTools(corpus, "802", method_type="agent")

            responses = [
                {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "hybrid_search", "arguments": '{"query":"Dell FY2021"}'},
                    }],
                },
                {
                    "content": '{"answer":"7%","doc_ids":["101","999999"],"status":"ok"}',
                },
            ]

            def fake_post_chat(ctx, config, messages, schema, tool_choice):
                ctx.model_calls += 1
                ctx.input_tokens += 100
                ctx.output_tokens += 20
                return responses.pop(0)

            def fake_execute_tool(ctx, name, args):
                ctx.baseline_result = {
                    "answer": "7%",
                    "doc_ids": ["101", "102"],
                    "evidence": [{"doc_id": "101", "text": corpus.text("101")[:50]}],
                    "status": "ok",
                }
                ctx.baseline_order = ["101", "102"]
                return {"results": [{"doc_id": "101"}, {"doc_id": "102"}]}, ["101", "102"]

            class _FakeContent:
                def idf(self, term):
                    return 2.0

            env_patch = {
                "IR_AGENT_DUMP_TRAJ_DIR": str(dump_dir),
                "IR_AGENT_ROLLOUT_TAG": "r0",
                "IR_AGENT_TEMPERATURE": "0.6",
            }
            with patch.dict(os.environ, env_patch, clear=False), \
                 patch.object(agent_sol, "_post_chat", side_effect=fake_post_chat), \
                 patch.object(agent_sol, "_execute_tool", side_effect=fake_execute_tool), \
                 patch.object(agent_sol, "_init_state", return_value={"content": _FakeContent()}):
                self.assertAlmostEqual(agent_sol._temperature({}), 0.6)
                res = agent_sol.solve(
                    {"id": "802", "question": "Dell FY2021 decrease?"},
                    tools,
                    {"method_type": "agent", "model": "mock-model"},
                )

            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["answer"], "7%")
            self.assertEqual(res["doc_ids"], ["101", "102"])

            dumped_file = dump_dir / "802__r0.json"
            self.assertTrue(dumped_file.is_file())
            rec = json.loads(dumped_file.read_text(encoding="utf-8"))
            self.assertEqual(rec["id"], "802")
            self.assertEqual(rec["temperature"], 0.6)
            self.assertEqual(len(rec["tools"]), 5)
            # Final assistant JSON turn must be included at the end of messages!
            self.assertEqual(rec["messages"][-1]["role"], "assistant")
            self.assertIn("7%", rec["messages"][-1]["content"])
            self.assertTrue(rec["meta"]["parsed_ok"])
            self.assertEqual(rec["meta"]["raw_model_valid_doc_ids"], ["101"])
            self.assertEqual(rec["meta"]["fabricated_doc_ids"], ["999999"])
            self.assertFalse(rec["meta"]["duplicate_triggered"])
            self.assertEqual(rec["meta"]["recovery_turns_used"], 0)

    def test_filter_trajectories_hygiene_ranking_and_leakage_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            raw_dir.mkdir()
            labels_path = tmp_path / "train_labels.jsonl"
            labels = [
                {
                    "id": "802",
                    "answer": "7%",
                    "gold_doc_ids": ["101"],
                    "evidence_doc_ids": ["101", "102"],
                },
            ]
            labels_path.write_text("\n".join(json.dumps(x) for x in labels) + "\n", encoding="utf-8")

            # 1. Best clean short trajectory (2 calls, hit@1, EM)
            (raw_dir / "802__r0.json").write_text(
                json.dumps(_sample_trajectory("802", ["101", "102"], "7%", tool_calls=2, extra_query="q1")),
                encoding="utf-8",
            )
            # 2. Exact duplicate action sequence as r0 -> should be deduplicated
            (raw_dir / "802__r1.json").write_text(
                json.dumps(_sample_trajectory("802", ["101", "102"], "7%", tool_calls=2, extra_query="q1")),
                encoding="utf-8",
            )
            # 3. Clean diverse longer trajectory (4 calls, hit@1, EM) -> kept as #2
            (raw_dir / "802__r2.json").write_text(
                json.dumps(_sample_trajectory("802", ["101", "102"], "7%", tool_calls=4, extra_query="q2")),
                encoding="utf-8",
            )
            # 4. Dropped: duplicate_triggered
            (raw_dir / "802__r3.json").write_text(
                json.dumps(_sample_trajectory("802", ["101"], "7%", duplicate_triggered=True)),
                encoding="utf-8",
            )
            # 5. Dropped: fabricated doc_id
            (raw_dir / "802__r4.json").write_text(
                json.dumps(_sample_trajectory("802", ["101"], "7%", fabricated=["9999"])),
                encoding="utf-8",
            )
            # 6. Dropped: missed gold -> becomes rejected in DPO pair!
            (raw_dir / "802__r5.json").write_text(
                json.dumps(_sample_trajectory("802", ["102"], "wrong", tool_calls=5)),
                encoding="utf-8",
            )

            selected, dpo_pairs, stats = filter_trajectories(
                raw_dir=raw_dir,
                labels_path=labels_path,
                min_hit_k=5,
                answer_match="contains",
                max_tool_calls=18,
                max_per_question=2,
            )
            self.assertEqual(len(selected), 2)
            # Shortest clean trajectory must be ranked first.
            self.assertEqual(selected[0]["metrics"]["tool_calls"], 2)
            self.assertEqual(selected[1]["metrics"]["tool_calls"], 4)
            self.assertEqual(stats["funnel"]["drop_duplicate_action_seq"], 1)
            self.assertEqual(stats["funnel"]["drop_duplicate_stop"], 1)
            self.assertEqual(stats["funnel"]["drop_fabricated_doc_ids"], 1)
            self.assertEqual(stats["funnel"]["drop_missed_gold_hit_at_5"], 1)
            self.assertEqual(len(dpo_pairs), 1)
            self.assertEqual(dpo_pairs[0]["rejected_reason"], "drop_missed_gold_hit_at_5")

            # Leakage guard: adding a dev/unknown ID must raise ValueError!
            (raw_dir / "761__r0.json").write_text(
                json.dumps(_sample_trajectory("761", ["101"], "7%")),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                filter_trajectories(raw_dir=raw_dir, labels_path=labels_path)

    def test_assistant_only_loss_masking_chatml_and_generic(self):
        sample = _sample_trajectory("802", ["101"], "7%", tool_calls=1)
        messages = sample["messages"]
        tools = sample["tools"]

        for tok in (
            _MockChatMLTokenizer(support_offsets=True),
            _MockChatMLTokenizer(support_offsets=False),
            _MockGenericTokenizer(),
        ):
            encoded = build_assistant_only_labels(messages, tools, tok, max_seq_len=4096)
            self.assertFalse(encoded["truncated"])
            self.assertGreater(encoded["supervised_tokens"], 0)
            self.assertLess(encoded["supervised_tokens"], encoded["total_tokens"])

            supervised_text = tok.decode([y for y in encoded["labels"] if y != IGNORE_INDEX])
            masked_text = tok.decode(
                [x for x, y in zip(encoded["input_ids"], encoded["labels"]) if y == IGNORE_INDEX]
            )
            # Assistant tool call and final JSON answer must be supervised.
            self.assertIn("hybrid_search", supervised_text)
            self.assertIn('"answer": "7%"', supervised_text)
            # System prompt, user question, and tool observations must be masked (-100).
            self.assertNotIn("Question:", supervised_text)
            self.assertNotIn("results", supervised_text)
            self.assertIn("Question:", masked_text)
            self.assertIn("results", masked_text)

        # Truncation check.
        tok = _MockChatMLTokenizer(support_offsets=True)
        trunc = build_assistant_only_labels(messages, tools, tok, max_seq_len=50)
        self.assertTrue(trunc["truncated"])
        self.assertEqual(trunc["total_tokens"], 50)

    def test_eval_compare_on_existing_dev_runs(self):
        before_dir = ROOT / "output" / "dev_final3"
        after_dir = ROOT / "output" / "dev_agent_final"
        if not (before_dir.is_dir() and after_dir.is_dir()):
            self.skipTest("Existing dev outputs not present")

        report, md = compare_runs(
            before_dir=before_dir,
            after_dir=after_dir,
            split="dev",
            before_label="Model-Free Baseline",
            after_label="Qwen3-30B Agent",
        )
        self.assertAlmostEqual(report["before"]["metrics"]["gold_hit_at_10"], 0.58)
        self.assertAlmostEqual(report["after"]["metrics"]["gold_hit_at_10"], 0.60)
        self.assertIn("hybrid_search", report["after"]["cost"]["tool_counts"])
        self.assertIn("GoldHit@10", md)
        self.assertIn("工具使用分布变化", md)


if __name__ == "__main__":
    unittest.main()
