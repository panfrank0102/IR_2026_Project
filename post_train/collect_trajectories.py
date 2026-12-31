#!/usr/bin/env python3
"""Collect multi-rollout teacher trajectories strictly on the train split (100 questions).

Compliance guardrails:
- Hard-locked to `datas/train.jsonl` ONLY. Never touches dev or test splits.
- Runs the exact same `agent.agent_solution.solve` and local FTS5 tools used at inference.
- Captures full OpenAI-compatible `messages` + `tools` schema via IR_AGENT_DUMP_TRAJ_DIR.

Example:
    python3 post_train/collect_trajectories.py \
        --base-url http://127.0.0.1:8130/v1 \
        --model Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
        --rollouts 4 --temperature 0.6 --workers 4 \
        --output-dir post_train/data/raw_trajectories
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir2026 import (  # noqa: E402
    BudgetExceeded,
    Corpus,
    CorpusTools,
    load_policy,
    load_questions,
    normalize_answer,
    read_jsonl,
)

ALLOWED_SPLIT = "train"


def ensure_train_only(split: str) -> None:
    if split != ALLOWED_SPLIT:
        raise ValueError(
            f"Trajectory collection is strictly restricted to split='{ALLOWED_SPLIT}' "
            f"(got '{split}'). Never collect training trajectories from dev or test."
        )


def _traj_file(output_dir: Path, qid: str, rollout_idx: int) -> Path:
    return output_dir / f"{qid}__r{rollout_idx}.json"


def _is_valid_existing(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and isinstance(data.get("messages"), list) and len(data["messages"]) >= 2
    except Exception:
        return False


def _run_one_rollout(task: dict[str, Any]) -> dict[str, Any]:
    """Executed inside an isolated spawned worker process."""
    qid = task["question"]["id"]
    rollout_idx = task["rollout_idx"]
    output_dir = Path(task["output_dir"])
    trace_dir = Path(task["trace_dir"])
    temperature = float(task["temperature"])

    os.environ["IR_AGENT_BASE_URL"] = task["base_url"]
    os.environ["IR_AGENT_MODEL"] = task["model"]
    os.environ["IR_AGENT_API_KEY"] = task["api_key"]
    os.environ["IR_AGENT_TEMPERATURE"] = str(temperature)
    os.environ["IR_AGENT_DUMP_TRAJ_DIR"] = str(output_dir)
    os.environ["IR_AGENT_ROLLOUT_TAG"] = f"r{rollout_idx}"

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import agent.agent_solution as agent_mod  # noqa: E402

    started = time.monotonic()
    config = dict(task["config"])
    config["temperature"] = temperature
    trace_path = trace_dir / f"{qid}__r{rollout_idx}.jsonl"
    trace_dir.mkdir(parents=True, exist_ok=True)

    status = "ok"
    error: str | None = None
    try:
        corpus = Corpus(ROOT / "corpus")
        tools = CorpusTools(
            corpus,
            qid,
            config["limits"],
            trace_path=trace_path,
            method_type="agent",
        )
        result = agent_mod.solve(dict(task["question"]), tools, config)
        status = str(result.get("status", "ok"))
    except BudgetExceeded as exc:
        status = "budget_exceeded"
        error = str(exc)
    except Exception as exc:
        status = "error"
        error = f"{type(exc).__name__}: {exc}"

    elapsed = round(time.monotonic() - started, 3)
    traj_path = _traj_file(output_dir, qid, rollout_idx)
    return {
        "id": qid,
        "rollout": rollout_idx,
        "temperature": temperature,
        "status": status,
        "error": error,
        "elapsed_seconds": elapsed,
        "saved": traj_path.is_file(),
        "path": str(traj_path),
    }


def _summarize_collected(output_dir: Path, labels_path: Path) -> dict[str, Any]:
    labels = {row["id"]: row for row in read_jsonl(labels_path)}
    files = sorted(p for p in output_dir.glob("*.json") if p.name != "collect_summary.json")
    per_q: dict[str, list[dict[str, Any]]] = {}
    parse_ok = 0
    raw_hit1 = 0
    raw_hit5 = 0
    raw_hit10 = 0
    em_ok = 0

    for path in files:
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        qid = str(rec.get("id", ""))
        if qid not in labels:
            continue
        gold = labels[qid]
        gids = set(gold.get("gold_doc_ids", []))
        meta = rec.get("meta") or {}
        raw_ids = list(meta.get("raw_model_valid_doc_ids") or [])
        raw_ans = str(meta.get("raw_model_answer") or "")
        h1 = int(bool(set(raw_ids[:1]) & gids))
        h5 = int(bool(set(raw_ids[:5]) & gids))
        h10 = int(bool(set(raw_ids[:10]) & gids))
        em = int(bool(raw_ans.strip()) and normalize_answer(raw_ans) == normalize_answer(gold["answer"]))
        ok = bool(meta.get("parsed_ok"))
        parse_ok += int(ok)
        raw_hit1 += h1
        raw_hit5 += h5
        raw_hit10 += h10
        em_ok += em
        per_q.setdefault(qid, []).append({"h1": h1, "h5": h5, "h10": h10, "em": em, "ok": ok})

    total = len(files)
    q_count = len(per_q)
    return {
        "split": ALLOWED_SPLIT,
        "total_trajectories": total,
        "unique_questions": q_count,
        "trajectory_parsed_rate": round(parse_ok / total, 4) if total else 0.0,
        "trajectory_raw_gold_hit_at_1": round(raw_hit1 / total, 4) if total else 0.0,
        "trajectory_raw_gold_hit_at_5": round(raw_hit5 / total, 4) if total else 0.0,
        "trajectory_raw_gold_hit_at_10": round(raw_hit10 / total, 4) if total else 0.0,
        "trajectory_raw_answer_em": round(em_ok / total, 4) if total else 0.0,
        "pass_at_n_raw_gold_hit_at_1": round(
            sum(any(x["h1"] for x in xs) for xs in per_q.values()) / q_count, 4
        ) if q_count else 0.0,
        "pass_at_n_raw_gold_hit_at_5": round(
            sum(any(x["h5"] for x in xs) for xs in per_q.values()) / q_count, 4
        ) if q_count else 0.0,
        "pass_at_n_raw_gold_hit_at_10": round(
            sum(any(x["h10"] for x in xs) for xs in per_q.values()) / q_count, 4
        ) if q_count else 0.0,
        "pass_at_n_raw_answer_em": round(
            sum(any(x["em"] for x in xs) for xs in per_q.values()) / q_count, 4
        ) if q_count else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default=ALLOWED_SPLIT, help="Must be 'train' (hard-enforced).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "post_train" / "data" / "raw_trajectories",
        help="Directory for dumped teacher trajectory JSON files.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=ROOT / "post_train" / "data" / "raw_traces",
        help="Directory for CorpusTools trace JSONL files.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("IR_AGENT_BASE_URL", "http://127.0.0.1:8130/v1"),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("IR_AGENT_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"),
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("IR_AGENT_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY")),
    )
    parser.add_argument("--rollouts", type=int, default=4, help="Rollouts per train question.")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature for stochastic rollouts.")
    parser.add_argument(
        "--no-first-greedy",
        action="store_true",
        help="If set, rollout 0 also uses --temperature instead of temperature=0.0.",
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    parser.add_argument("--limit", type=int, help="Optional question limit for smoke testing.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run even if a valid trajectory JSON already exists.",
    )
    args = parser.parse_args(argv)

    ensure_train_only(args.split)
    if args.rollouts < 1:
        parser.error("--rollouts must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    for db_name in ("fts5_norm.db", "fts5_content.db"):
        db_path = ROOT / "index" / db_name
        if not db_path.is_file():
            raise FileNotFoundError(
                f"Missing index {db_path}. Build both FTS5 indexes first:\n"
                "  python3 scripts/build_index.py --corpus corpus --output index/fts5_norm.db --normalize\n"
                "  python3 scripts/build_index.py --corpus corpus --output index/fts5_content.db --normalize --drop-stopwords"
            )

    config = load_policy(ROOT / "configs" / "default.json")
    config.update({"method_type": "agent", "model": args.model})

    questions = load_questions(ROOT / "datas" / "train.jsonl")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be >= 1")
        questions = questions[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.trace_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict[str, Any]] = []
    skipped = 0
    for q in questions:
        for r in range(args.rollouts):
            if not args.no_resume and _is_valid_existing(_traj_file(args.output_dir, q["id"], r)):
                skipped += 1
                continue
            temp = 0.0 if (r == 0 and not args.no_first_greedy) else args.temperature
            tasks.append({
                "question": q,
                "rollout_idx": r,
                "temperature": temp,
                "output_dir": str(args.output_dir),
                "trace_dir": str(args.trace_dir),
                "base_url": args.base_url,
                "model": args.model,
                "api_key": args.api_key,
                "config": config,
            })

    total_planned = len(questions) * args.rollouts
    print(
        f"[collect] split=train questions={len(questions)} rollouts={args.rollouts} "
        f"planned={total_planned} skipped_existing={skipped} to_run={len(tasks)} "
        f"workers={args.workers} model={args.model}",
        flush=True,
    )

    started_all = time.monotonic()
    completed = 0
    failures = 0
    if tasks:
        if args.workers == 1:
            for t in tasks:
                outcome = _run_one_rollout(t)
                completed += 1
                if not outcome["saved"] or outcome["error"]:
                    failures += 1
                print(
                    f"[{completed}/{len(tasks)}] id={outcome['id']} r={outcome['rollout']} "
                    f"temp={outcome['temperature']} status={outcome['status']} "
                    f"saved={outcome['saved']} {outcome['elapsed_seconds']}s"
                    + (f" err={outcome['error']}" if outcome["error"] else ""),
                    flush=True,
                )
        else:
            mp_ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
                future_map = {pool.submit(_run_one_rollout, t): t for t in tasks}
                for fut in as_completed(future_map):
                    outcome = fut.result()
                    completed += 1
                    if not outcome["saved"] or outcome["error"]:
                        failures += 1
                    print(
                        f"[{completed}/{len(tasks)}] id={outcome['id']} r={outcome['rollout']} "
                        f"temp={outcome['temperature']} status={outcome['status']} "
                        f"saved={outcome['saved']} {outcome['elapsed_seconds']}s"
                        + (f" err={outcome['error']}" if outcome["error"] else ""),
                        flush=True,
                    )

    summary = _summarize_collected(args.output_dir, ROOT / "datas" / "train_labels.jsonl")
    summary.update({
        "model": args.model,
        "base_url": args.base_url,
        "rollouts_requested": args.rollouts,
        "temperature": args.temperature,
        "first_greedy": not args.no_first_greedy,
        "skipped_existing": skipped,
        "ran_now": completed,
        "run_failures": failures,
        "wall_seconds": round(time.monotonic() - started_all, 2),
    })
    summary_path = args.output_dir / "collect_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[collect] Summary written to {summary_path}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
