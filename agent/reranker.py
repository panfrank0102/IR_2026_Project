"""Pure-Python inference for the listwise-trained feature reranker."""
from __future__ import annotations

import json
import math
from pathlib import Path


def add_derived(row: dict) -> None:
    row["phrase_rank_inv"] = 1.0 / (60.0 + min(row.get("phrase_rank", 9999), 3000))
    row["multi_rank_inv"] = 1.0 / (60.0 + min(row.get("multi_rank", 9999), 3000))
    row["phrase_log"] = math.log1p(max(0.0, row.get("phrase_bm25", 0.0)))
    row["bigram_x_title"] = row["bigram_cov"] * row["title_cov"]
    row["idf_x_title"] = row["term_idf"] * row["title_cov"]
    row["cov_x_maxidf"] = row["term_cov"] * row["max_term_idf"]
    row["bigram_x_idf"] = row["bigram_cov"] * row["bigram_idf"]


class Reranker:
    def __init__(self, model_path: str | Path):
        data = json.loads(Path(model_path).read_text(encoding="utf-8"))
        self.feature_names: list[str] = list(data["features"])
        self.coef = [float(x) for x in data["coef"]]
        self.bias = float(data["bias"])
        self.meta = {k: v for k, v in data.items() if k not in ("features", "coef", "bias")}

    def score(self, rows: list[dict]) -> list[float]:
        for row in rows:
            add_derived(row)
        # Query-level z-score normalisation.  It was applied during training and
        # is essential for reproducing the reported scores.
        means = {}
        stds = {}
        for name in self.feature_names:
            vals = [float(r.get(name, 0.0)) for r in rows]
            if vals:
                mu = sum(vals) / len(vals)
                var = sum((v - mu) ** 2 for v in vals) / len(vals)
                means[name] = mu
                stds[name] = math.sqrt(var) if var > 1e-18 else 1.0
            else:
                means[name] = 0.0
                stds[name] = 1.0
        scores = []
        for row in rows:
            s = self.bias
            for name, w in zip(self.feature_names, self.coef):
                s += w * (float(row.get(name, 0.0)) - means[name]) / stds[name]
            scores.append(s)
        return scores
