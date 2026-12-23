#!/usr/bin/env python3
"""Fast dev/train evaluation of SQLite FTS5 variants (no labels at query time)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir2026 import evaluate, load_questions, read_jsonl  # noqa: E402
from scripts.textnorm import normalize_abbrev  # noqa: E402

TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
# Very frequent English function words are kept in the BM25 query only if they
# are part of a quoted phrase; as bag-of-word terms they add mostly noise.
STOP = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "so", "of",
    "to", "in", "on", "at", "for", "from", "with", "by", "as", "is", "are",
    "was", "were", "be", "been", "being", "am", "do", "does", "did", "done",
    "have", "has", "had", "having", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "it", "its", "they", "them", "their", "this",
    "that", "these", "those", "which", "who", "whom", "whose", "what",
    "when", "where", "why", "how", "not", "no", "nor", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "also",
    "about", "between", "during", "after", "before", "under", "over",
    "just", "some", "any", "all", "each", "every", "one", "two", "three",
    "such", "both", "either", "neither", "other", "more", "most", "very",
    "there", "here", "known", "name", "named", "called", "question",
    "answer", "please", "provide", "tell", "looking", "find", "following",
    "details", "information", "based", "above", "using", "used", "use",
    "according", "inclusive", "exclusive", "included", "including",
    "many", "much", "into", "onto", "out", "up", "down", "again",
}


def norm_token(tok: str) -> str:
    return unicodedata.normalize("NFKC", tok).casefold().strip("'’")


def query_tokens(text: str, stop: bool = True, min_len: int = 2, max_terms: int | None = None):
    text = normalize_abbrev(text)
    toks = []
    for raw in TOKEN_RE.findall(text):
        t = norm_token(raw)
        if len(t) < min_len or not t.strip():
            continue
        if stop and t in STOP:
            continue
        toks.append(t)
    # preserve order and count
    counts = Counter(toks)
    uniq = list(dict.fromkeys(toks))
    if max_terms:
        uniq = sorted(uniq, key=lambda t: (-counts[t], -len(t), t))[:max_terms]
    return uniq


def build_match(tokens):
    # Quoting every token avoids FTS5 operators and punctuation surprises.
    # FTS5's unicode61 tokenizer will split an internal apostrophe fine.
    parts = []
    for t in tokens:
        if not t:
            continue
        parts.append('"' + t.replace('"', '""') + '"')
    return " OR ".join(parts)


def fts_search(conn, tokens, limit=10, weights=(2.0, 1.0, 1.0)):
    if not tokens:
        return []
    match = build_match(tokens)
    sql = (
        "SELECT d.rowid, m.doc_id, bm25(docs, ?, ?, ?) AS score "
        "FROM docs d JOIN doc_ids m ON m.rowid = d.rowid "
        "WHERE docs MATCH ? ORDER BY score LIMIT ?"
    )
    try:
        rows = conn.execute(sql, (*weights, match, limit)).fetchall()
    except sqlite3.OperationalError:
        # Very long queries can exceed the expression parser depth; split.
        seen = {}
        chunk = 100
        for start in range(0, len(tokens), chunk):
            sub = tokens[start:start + chunk]
            try:
                rs = conn.execute(sql, (*weights, build_match(sub), limit)).fetchall()
            except sqlite3.OperationalError:
                continue
            for _, doc_id, score in rs:
                if doc_id not in seen or score < seen[doc_id]:
                    seen[doc_id] = score
        rows = sorted(seen.items(), key=lambda x: x[1])[:limit]
        return [{"doc_id": doc_id, "score": -score} for doc_id, score in rows]
    return [{"doc_id": r[1], "score": -r[2]} for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--index", type=Path, default=ROOT / "index" / "fts5.db")
    p.add_argument("--title-weight", type=float, default=2.0)
    p.add_argument("--body-weight", type=float, default=1.0)
    p.add_argument("--url-weight", type=float, default=1.0)
    p.add_argument("--stop", action="store_true", default=True)
    p.add_argument("--no-stop", dest="stop", action="store_false")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--max-terms", type=int)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--details", action="store_true")
    args = p.parse_args()

    conn = sqlite3.connect(f"file:{args.index}?mode=ro", uri=True)
    questions = load_questions(ROOT / "datas" / f"{args.split}.jsonl")
    labels = {r["id"]: r for r in read_jsonl(ROOT / "datas" / f"{args.split}_labels.jsonl")}
    rows = []
    all_ids = []
    started = time.monotonic()
    for q in questions:
        toks = query_tokens(q["question"], stop=args.stop, min_len=args.min_len, max_terms=args.max_terms)
        hits = fts_search(conn, toks, args.limit, (args.title_weight, args.body_weight, args.url_weight))
        ids = [h["doc_id"] for h in hits]
        all_ids.append(ids)
        rows.append({"id": q["id"], "doc_ids": ids, "answer": labels[q["id"]]["answer"], "status": "ok", "usage": {}})
    elapsed = time.monotonic() - started
    metrics, per = evaluate(questions, rows, list(labels.values()))
    print(json.dumps({
        "split": args.split, "weights": [args.title_weight, args.body_weight, args.url_weight],
        "stop": args.stop, "min_len": args.min_len, "max_terms": args.max_terms,
        "elapsed_seconds": round(elapsed, 3), "per_query_ms": round(elapsed / len(questions) * 1000, 2),
        "hit@1": metrics["gold_hit_at_1"], "hit@5": metrics["gold_hit_at_5"],
        "hit@10": metrics["gold_hit_at_10"], "evidence_recall@10": metrics["evidence_recall_at_10"],
    }, ensure_ascii=False))
    if args.details:
        for q, row, ids in zip(questions, per, all_ids):
            lab = labels[q["id"]]
            hit = bool(set(ids) & set(lab["gold_doc_ids"]))
            print(("HIT " if hit else "MISS"), q["id"], lab["gold_doc_ids"], "| top:", ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
