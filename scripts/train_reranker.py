#!/usr/bin/env python3
"""Train a lightweight supervised reranker over FTS candidate features."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ir2026 import load_questions, read_jsonl  # noqa: E402


BASE_FEATURES = [
    "phrase_bm25", "multi_score", "rrf",
    "term_cov", "term_idf", "max_term_idf",
    "rare20", "rare50", "rare100", "rare500", "term_cov_frac", "term_idf_frac",
    "title_cov", "title_idf", "title_cov_frac", "url_cov",
    "bigram_cov", "bigram_idf", "bigram_cov_frac", "bigram_title_cov",
    "title_cov_per_word", "term_cov_per_char", "log_chars", "title_words",
    "title_has_wiki", "title_has_year", "url_wiki",
]


def add_derived(rows: list[dict]) -> None:
    for r in rows:
        r["phrase_rank_inv"] = 1.0 / (60.0 + min(r.get("phrase_rank", 9999), 3000))
        r["multi_rank_inv"] = 1.0 / (60.0 + min(r.get("multi_rank", 9999), 3000))
        r["phrase_log"] = math.log1p(max(0.0, r.get("phrase_bm25", 0.0)))
        r["bigram_x_title"] = r["bigram_cov"] * r["title_cov"]
        r["idf_x_title"] = r["term_idf"] * r["title_cov"]
        r["cov_x_maxidf"] = r["term_cov"] * r["max_term_idf"]
        r["bigram_x_idf"] = r["bigram_cov"] * r["bigram_idf"]


FEATURES = BASE_FEATURES + ["phrase_rank_inv", "multi_rank_inv", "phrase_log",
                            "bigram_x_title", "idf_x_title", "cov_x_maxidf", "bigram_x_idf"]


def query_normalize(rows: list[dict], names: list[str]):
    vals = np.array([[float(r.get(n, 0.0)) for n in names] for r in rows], dtype=np.float64)
    mean = vals.mean(axis=0)
    std = vals.std(axis=0)
    std[std < 1e-9] = 1.0
    return (vals - mean) / std


def load_features(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data


def build_xy(data, label_mode: str, query_weighted: bool = True):
    Xs, ys, ws, qids, row_refs = [], [], [], [], []
    for qi, item in enumerate(data):
        rows = item["features"]
        add_derived(rows)
        X = query_normalize(rows, FEATURES)
        y = np.zeros(len(rows), dtype=np.float64)
        if label_mode == "gold":
            y = np.array([float(r.get("y_gold", 0)) for r in rows])
        elif label_mode == "gold_evidence":
            y = np.array([float(r.get("y_gold", 0)) for r in rows]) + 0.5 * np.array([float(r.get("y_evidence", 0)) for r in rows])
        elif label_mode == "any":
            y = np.array([float(max(r.get("y_gold", 0), r.get("y_evidence", 0))) for r in rows])
        elif label_mode == "gold_evidence_label":
            y = np.array([float(r.get("y_gold", 0)) for r in rows]) + 0.35 * np.array([float(r.get("y_evidence", 0)) for r in rows])
        else:
            raise ValueError(label_mode)
        # Binary probability target: if a doc has a fractional relevance label,
        # treat it as a soft target in [0,1].
        y = np.clip(y, 0.0, 1.0)
        if query_weighted:
            # Each query contributes roughly equal total weight.
            w = np.ones(len(rows), dtype=np.float64) / len(rows)
        else:
            w = np.ones(len(rows), dtype=np.float64)
        Xs.append(X); ys.append(y); ws.append(w)
        qids.extend([item["id"]] * len(rows))
        row_refs.extend(rows)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), qids, row_refs


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def train_logistic(X, y, w, l2=1.0, lr=0.05, epochs=500, verbose=False):
    n, f = X.shape
    # initialize bias so weighted positive rate is represented
    pos = float((w * y).sum())
    tot = float(w.sum())
    b = math.log(max(1e-6, pos) / max(1e-6, tot - pos))
    coef = np.zeros(f, dtype=np.float64)
    m = np.zeros_like(coef); v = np.zeros_like(coef)
    mb = 0.0; vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wsum = w.sum()
    for it in range(1, epochs + 1):
        z = X @ coef + b
        p = sigmoid(z)
        # weighted binary cross entropy
        err = w * (p - y) / wsum
        g = X.T @ err + l2 * coef
        gb = err.sum()
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mb = beta1 * mb + (1 - beta1) * gb
        vb = beta2 * vb + (1 - beta2) * (gb * gb)
        mhat = m / (1 - beta1 ** it); vhat = v / (1 - beta2 ** it)
        mbhat = mb / (1 - beta1 ** it); vbhat = vb / (1 - beta2 ** it)
        coef -= lr * mhat / (np.sqrt(vhat) + eps)
        b -= lr * mbhat / (np.sqrt(vbhat) + eps)
        if verbose and (it % 100 == 0):
            loss = -np.sum(w * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))) / wsum
            print('iter', it, 'loss', round(float(loss), 4), 'b', round(float(b), 3))
    return coef, b


def score_data(data, coef, b):
    outputs = []
    for item in data:
        rows = item["features"]
        add_derived(rows)
        X = query_normalize(rows, FEATURES)
        scores = X @ coef + b
        order = np.argsort(-scores)
        outputs.append((item["id"], [rows[i] for i in order], scores[order]))
    return outputs


def evaluate_outputs(outputs, labels_data, labels, k=10):
    hit = hit1 = hit5 = 0
    ev = 0.0
    missed = []
    for qid, rows, scores in outputs:
        ids = [r["id"] for r in rows[:k]]
        lab = labels[qid]
        gid = set(lab["gold_doc_ids"])
        if set(ids) & gid:
            hit += 1
        else:
            missed.append(qid)
        hit1 += bool(set(ids[:1]) & gid)
        hit5 += bool(set(ids[:5]) & gid)
        ev += len(set(ids) & set(lab["evidence_doc_ids"])) / len(lab["evidence_doc_ids"])
    n = len(outputs)
    return {"hit@1": hit1 / n, "hit@5": hit5 / n, "hit@10": hit / n, "evidence_recall@10": ev / n}, missed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=str(ROOT / "output" / "features_v2_train.json"))
    p.add_argument("--dev", default=str(ROOT / "output" / "features_v2_dev.json"))
    p.add_argument("--labels", default="gold")
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--gold-weight", type=float, default=1.0,
                   help="Additional weight on gold relative to evidence for mixed targets")
    p.add_argument("--save", default=str(ROOT / "output" / "reranker.json"))
    args = p.parse_args()
    train_data = load_features(Path(args.train))
    dev_data = load_features(Path(args.dev))
    labels = {r["id"]: r for r in read_jsonl(ROOT / "datas" / "dev_labels.jsonl")}
    X, y, w, qids, refs = build_xy(train_data, args.labels)
    if args.labels in ("gold_evidence", "gold_evidence_label"):
        # optional extra weight for gold
        gold = np.array([float(r.get("y_gold", 0)) for r in refs])
        w = w * (1.0 + (args.gold_weight - 1.0) * gold)
    print('train shape', X.shape, 'positive weight', round(float(w @ y), 2), 'total', round(float(w.sum()), 3))
    coef, b = train_logistic(X, y, w, l2=args.l2, lr=args.lr, epochs=args.epochs, verbose=True)
    print('coef', dict(zip(FEATURES, [round(float(c), 3) for c in coef])))
    print('bias', b)
    outputs = score_data(dev_data, coef, b)
    metrics, missed = evaluate_outputs(outputs, dev_data, labels)
    print('DEV', json.dumps(metrics))
    print('missed', missed)
    # Also evaluate on train for sanity.
    tr_out = score_data(train_data, coef, b)
    tr_labels = {r["id"]: r for r in read_jsonl(ROOT / "datas" / "train_labels.jsonl")}
    trm, _ = evaluate_outputs(tr_out, train_data, tr_labels)
    print('TRAIN', json.dumps(trm))
    Path(args.save).write_text(json.dumps({
        "features": FEATURES, "coef": coef.tolist(), "bias": b,
        "label_mode": args.labels, "l2": args.l2, "epochs": args.epochs,
        "dev_metrics": metrics,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
