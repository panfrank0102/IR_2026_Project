"""Model-free multi-stage retrieval solver for the IR2026 coursework.

Pipeline: normalized FTS5 BM25 (multi-query RRF) + stopword-free phrase BM25 ->
feature generation -> listwise-trained reranker -> entity-context second hop ->
extractive evidence and answer construction.  No test labels, network calls,
language models or external services are used at query time.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

from agent.evidence import select_evidence, short_answer
from agent.features import CandidateFeatures
from agent.reranker import Reranker
from agent.retriever import Retriever, content_tokens, generate_variants

ROOT = Path(__file__).resolve().parents[1]
NORM_INDEX = ROOT / "index" / "fts5_norm.db"
CONTENT_INDEX = ROOT / "index" / "fts5_content.db"
MODEL_PATH = ROOT / "configs" / "reranker.json"

METHOD_LABEL = "mq-phrase-listwise-hop-v1"
TOP_K = 1000
PER_VARIANT = 20
ENTITY_TOP_DOCS = 20
ENTITY_MAX_CANDIDATES = 40
PER_ENTITY = 10
HOP_ALPHA = 0.1
RRF_K = 60

_STATE = None


def _get_state():
    global _STATE
    if _STATE is None:
        raise RuntimeError("retriever state was not initialised")
    return _STATE


def _init_state(corpus):
    global _STATE
    if _STATE is not None:
        return _STATE
    norm = Retriever(NORM_INDEX, corpus)
    content = Retriever(CONTENT_INDEX, corpus)
    _STATE = {
        "norm": norm,
        "content": content,
        "features": CandidateFeatures(content),
        "reranker": Reranker(MODEL_PATH),
    }
    return _STATE


def _log(tools, stage, arguments, output, doc_ids, elapsed_ms):
    tools.record_retrieval(stage, arguments, output, doc_ids, max(0.0, float(elapsed_ms)))


def _fallback(question, tools, error=None):
    """Last-resort simple keyword retrieval so failures are never silent drops."""
    qid = question["id"]
    terms = content_tokens(question["question"])[:6] or ["research", "study"]
    output = None
    doc_ids = []
    try:
        output = tools.search(terms, limit=10)
        doc_ids = [m["doc_id"] for m in output.get("matches", [])]
    except Exception:
        output = {"error": "fallback search failed"}
    if output is not None:
        try:
            _log(tools, "fallback_keyword_search",
                 {"terms": terms, "limit": 10, "reason": str(error)[:300] if error else "forced"},
                 output, doc_ids, 0.0)
        except Exception:
            pass
    evidence = []
    for m in (output or {}).get("matches", []):
        text = m.get("text", "")
        if 20 <= len(text) <= 1200:
            evidence.append({"doc_id": m["doc_id"], "text": text})
        if len(evidence) >= 5:
            break
    if not evidence and doc_ids:
        # tools.read already logs its own retrieval event in the project runner.
        try:
            read = tools.read(doc_ids[0], start=0, max_chars=600)
            text = read.get("text", "")
            if 20 <= len(text) <= 1200:
                evidence = [{"doc_id": doc_ids[0], "text": text}]
        except Exception:
            pass
    answer = short_answer(question["question"], doc_ids, evidence, tools.corpus) if doc_ids else ""
    return {
        "answer": answer,
        "doc_ids": doc_ids[:10],
        "evidence": evidence[:5],
        "status": "ok" if answer.strip() and doc_ids else "no_answer",
        "usage": {
            "model_input_tokens": 0,
            "model_output_tokens": 0,
            "token_notes": "No model used; extractive fallback retrieval.",
            "tool_calls_complete": True,
        },
    }


def _solve_core(question, tools, config):
    state = _init_state(tools.corpus)
    norm = state["norm"]
    content = state["content"]
    features = state["features"]
    reranker = state["reranker"]
    qtext = question["question"]

    # 1. Multi-query BM25 over the normalised index.
    t0 = time.monotonic()
    variants = generate_variants(qtext)
    ranked, base_scores, best_fts, variant_hits = norm.retrieve_variants(
        variants, per_variant=PER_VARIANT, rrf_k=RRF_K
    )
    t1 = time.monotonic()
    multi = ranked[:TOP_K]
    all_variant_ids = []
    for vh in variant_hits:
        all_variant_ids.extend(vh["hits"])
    all_variant_ids = list(dict.fromkeys(all_variant_ids))
    kinds = Counter(v.kind for v in variants)
    _log(tools, "multi_query_search", {
        "question": qtext, "variant_count": len(variants), "per_variant": PER_VARIANT,
        "top_k": TOP_K, "rrf_k": RRF_K,
    }, {
        "variant_count": len(variants), "variant_kinds": dict(kinds),
        "candidate_count": len(ranked),
        "top": [{"doc_id": d, "score": round(float(s), 8)} for d, s in ranked[:50]],
        "variant_top5": [
            {"kind": v["kind"], "weight": v["weight"], "hits": v["hits"][:5]}
            for v in variant_hits[:80]
        ],
    }, all_variant_ids, (t1 - t0) * 1000.0)

    # 2. Exact content-bigram phrase BM25.
    t0 = time.monotonic()
    phrase = content.phrase_search(qtext, limit=TOP_K)
    t1 = time.monotonic()
    phrase_ids = [h["doc_id"] for h in phrase]
    _log(tools, "phrase_bm25_search", {
        "query_tokens": content_tokens(qtext), "top_k": TOP_K, "phrase_length": 2,
    }, {
        "count": len(phrase),
        "top": [{"doc_id": h["doc_id"], "score": round(float(h["score"]), 6)} for h in phrase[:50]],
    }, phrase_ids, (t1 - t0) * 1000.0)

    # 3. Candidate features + reranker.
    t0 = time.monotonic()
    p_rank = {h["doc_id"]: i for i, h in enumerate(phrase, 1)}
    p_score = {h["doc_id"]: h["score"] for h in phrase}
    m_rank = {d: i for i, (d, s) in enumerate(multi, 1)}
    m_score = {d: s for d, s in multi}
    union = list(dict.fromkeys([h["doc_id"] for h in phrase] + [d for d, _ in multi]))
    cands = []
    for did in union:
        pr = p_rank.get(did, 9999)
        mr = m_rank.get(did, 9999)
        cands.append({
            "doc_id": did, "phrase_bm25": p_score.get(did, 0.0), "phrase_rank": pr,
            "multi_rank": mr, "multi_score": m_score.get(did, 0.0),
        })
    cands.sort(key=lambda c: -(1.0 / (RRF_K + c["phrase_rank"]) + 1.0 / (RRF_K + c["multi_rank"])))
    cands = cands[:TOP_K]
    rows = features.compute(qtext, cands)
    logits = reranker.score(rows)
    order = sorted(range(len(rows)), key=lambda i: -logits[i])
    ranked_rerank = [(rows[i]["id"], float(logits[i])) for i in order]
    t1 = time.monotonic()
    _log(tools, "feature_rerank", {
        "candidate_count": len(rows), "feature_count": len(reranker.feature_names),
        "model": reranker.meta,
    }, {
        "candidate_count": len(rows),
        "top": [{"doc_id": d, "score": round(s, 6)} for d, s in ranked_rerank[:50]],
    }, [d for d, _ in ranked_rerank], (t1 - t0) * 1000.0)

    # 4. Entity-context second hop from the reranked head.
    t0 = time.monotonic()
    entities = norm.mine_entities(
        ranked_rerank, qtext, top_docs=ENTITY_TOP_DOCS, max_candidates=ENTITY_MAX_CANDIDATES
    )
    hop_results = norm.second_hop(entities, qtext, per_entity=PER_ENTITY)
    t1 = time.monotonic()
    seed_ids = [d for d, _ in ranked_rerank[:ENTITY_TOP_DOCS]]
    hop_ids = []
    for ent in hop_results:
        hop_ids.extend(h["doc_id"] for h in ent["hits"])
    hop_ids = list(dict.fromkeys(seed_ids + hop_ids))
    _log(tools, "entity_context_hop", {
        "seed_depth": ENTITY_TOP_DOCS, "max_candidates": ENTITY_MAX_CANDIDATES,
        "per_entity": PER_ENTITY, "alpha": HOP_ALPHA,
    }, {
        "entities": [
            {"name": e["name"], "score": round(float(e["score"]), 4),
             "source_rank": e["best_rank"], "terms": e["terms"][:8]}
            for e in entities[:20]
        ],
        "hop_doc_count": len(hop_ids),
        "top_hop": [
            {"entity": ent["name"], "weight": round(float(ent["weight"]), 4),
             "hits": [h["doc_id"] for h in ent["hits"][:5]]}
            for ent in hop_results[:20]
        ],
    }, hop_ids, (t1 - t0) * 1000.0)

    # 5. Final fusion and selection.
    t0 = time.monotonic()
    fused: dict[str, float] = {}
    for rank, (did, _score) in enumerate(ranked_rerank, 1):
        fused[did] = 1.0 / (RRF_K + rank)
    for ent in hop_results:
        w = ent["weight"]
        for rank, hit in enumerate(ent["hits"], 1):
            did = hit["doc_id"]
            fused[did] = fused.get(did, 0.0) + HOP_ALPHA * w / (RRF_K + rank)
    final = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    final_ids = [d for d, _ in final]
    t1 = time.monotonic()
    _log(tools, "final_selection", {
        "top_k": 10, "alpha": HOP_ALPHA, "rrf_k": RRF_K,
    }, {
        "final": [{"doc_id": d, "score": round(float(s), 8)} for d, s in final],
    }, final_ids, (t1 - t0) * 1000.0)

    # 6. Exact evidence spans from the original (un-normalised) corpus text.
    t0 = time.monotonic()
    evidence = select_evidence(qtext, final_ids, tools.corpus, max_quotes=5, idf_fn=content.idf)
    t1 = time.monotonic()
    _log(tools, "evidence_read", {
        "final_ids": final_ids, "max_quotes": 5,
    }, {
        "doc_ids": [e["doc_id"] for e in evidence],
        "lengths": [len(e["text"]) for e in evidence],
    }, final_ids, (t1 - t0) * 1000.0)

    answer = short_answer(qtext, final_ids, evidence, tools.corpus)
    return {
        "answer": answer,
        "doc_ids": final_ids,
        "evidence": evidence,
        "status": "ok" if answer.strip() else "no_answer",
        "usage": {
            "model_input_tokens": 0,
            "model_output_tokens": 0,
            "token_notes": "No model used: fixed lexical retrieval, trained feature reranker and extractive answering.",
            "tool_calls_complete": True,
        },
    }


def solve(question, tools, config):
    """Entry point used by run.py.  config only supplies method_type/model."""
    try:
        return _solve_core(question, tools, config)
    except Exception as exc:
        return _fallback(question, tools, exc)
