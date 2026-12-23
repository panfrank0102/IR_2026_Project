#!/usr/bin/env python3
"""Build reranker candidate features for a split (labels are used only for training)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.features import CandidateFeatures
from agent.retriever import Retriever, content_tokens, generate_variants
from ir2026 import Corpus, load_questions, read_jsonl


def phrase_results(retriever, question, limit=1000):
    toks = content_tokens(question)
    toks = [t for i, t in enumerate(toks) if i == 0 or t != toks[i - 1]]
    if len(toks) < 2:
        return []
    match = " OR ".join('"' + ' '.join(toks[i:i+2]) + '"' for i in range(len(toks) - 1))
    sql = (
        "SELECT m.doc_id, bm25(docs, 2.0, 1.0, 1.0) AS s "
        "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
        "WHERE docs MATCH ? ORDER BY s LIMIT ?"
    )
    try:
        rows = retriever._conn.execute(sql, (match, limit)).fetchall()
    except Exception:
        return []
    return [{"doc_id": d, "score": -float(s)} for d, s in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--top", type=int, default=1000)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    rn = Retriever(ROOT / "index" / "fts5_norm.db", Corpus(ROOT / "corpus"))
    rp = Retriever(ROOT / "index" / "fts5_content.db", Corpus(ROOT / "corpus"))
    feat = CandidateFeatures(rp)
    qs = load_questions(ROOT / "datas" / f"{args.split}.jsonl")
    if args.limit:
        qs = qs[:args.limit]
    labs = {}
    if (ROOT / "datas" / f"{args.split}_labels.jsonl").exists():
        labs = {r["id"]: r for r in read_jsonl(ROOT / "datas" / f"{args.split}_labels.jsonl")}
    out = Path(args.out) if args.out else ROOT / "output" / f"features_v2_{args.split}.json"
    result = []
    started = time.monotonic()
    for qi, q in enumerate(qs, 1):
        phrase = phrase_results(rp, q["question"], args.top)
        ranked, base_scores, _, _ = rn.retrieve_variants(generate_variants(q["question"]))
        multi = ranked[:args.top]
        p_rank = {r["doc_id"]: i for i, r in enumerate(phrase, 1)}
        p_score = {r["doc_id"]: r["score"] for r in phrase}
        m_rank = {d: i for i, (d, s) in enumerate(multi, 1)}
        m_score = {d: s for d, s in multi}
        ids = list(dict.fromkeys([r["doc_id"] for r in phrase] + [d for d, _ in multi]))
        cands = []
        for did in ids:
            pr = p_rank.get(did, 9999)
            mr = m_rank.get(did, 9999)
            cands.append({
                "doc_id": did, "phrase_bm25": p_score.get(did, 0.0), "phrase_rank": pr,
                "multi_rank": mr, "multi_score": m_score.get(did, 0.0),
            })
        # Rank by fused RRF, then keep the configured depth.
        cands.sort(key=lambda c: -(1.0 / (60 + c["phrase_rank"]) + 1.0 / (60 + c["multi_rank"])))
        cands = cands[:args.top]
        rows = feat.compute(q["question"], cands)
        if q["id"] in labs:
            lab = labs[q["id"]]
            gid = set(lab["gold_doc_ids"])
            ev = set(lab["evidence_doc_ids"])
            for row in rows:
                row["y_gold"] = int(row["id"] in gid)
                row["y_evidence"] = int(row["id"] in ev)
        result.append({"id": q["id"], "features": rows})
        if qi % 5 == 0:
            print(f"{qi}/{len(qs)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("saved", out, "queries", len(result), "elapsed", round(time.monotonic() - started, 1))


if __name__ == "__main__":
    main()
