"""Fast candidate feature extraction using FTS5 rowid-restricted queries."""
from __future__ import annotations

import math
import sqlite3
from collections import defaultdict

from agent.retriever import Retriever, content_tokens, SYNONYMS


class CandidateFeatures:
    def __init__(self, retriever: Retriever):
        self.r = retriever
        self.conn = retriever._conn

    @staticmethod
    def _quote(s: str) -> str:
        return '"' + s.replace('"', '""') + '"'

    def _matching_rowids(self, match: str, rowids: list[int]) -> set[int]:
        if not rowids:
            return set()
        # The number of candidates is kept below SQLite's variable limit.
        placeholders = ",".join("?" * len(rowids))
        sql = f"SELECT rowid FROM docs WHERE docs MATCH ? AND rowid IN ({placeholders})"
        try:
            return {int(x[0]) for x in self.conn.execute(sql, (match, *rowids)).fetchall()}
        except sqlite3.OperationalError:
            return set()

    def compute(self, question: str, candidates: list[dict], extra: dict | None = None) -> list[dict]:
        """candidates: list of {doc_id, phrase_bm25, phrase_rank, multi_rank, multi_score}."""
        q_terms = content_tokens(question)
        # Remove duplicates while preserving order for adjacent bigrams.
        q_terms = [t for i, t in enumerate(q_terms) if i == 0 or t != q_terms[i - 1]]
        exp_terms = list(q_terms)
        for t in q_terms:
            for syn in SYNONYMS.get(t, ()):
                if syn not in exp_terms:
                    exp_terms.append(syn)
        idf = {t: self.r.idf(t) for t in set(exp_terms)}
        total_idf = sum(idf[t] for t in exp_terms) or 1.0
        rowids = [int(c["doc_id"]) for c in candidates if str(c["doc_id"]).isdigit()]
        row_to_idx = {rid: i for i, rid in enumerate(rowids)}
        # Only one candidate list is supported; every doc ID in this corpus is numeric.
        feats = []
        for c in candidates:
            rid = int(c["doc_id"]) if str(c["doc_id"]).isdigit() else -1
            title, _ = self.r.parse_frontmatter(self._title_text(c["doc_id"]))
            url = self.r.corpus.docs[c["doc_id"]].get("url", "") if c["doc_id"] in self.r.corpus.docs else ""
            chars = self.r.corpus.docs[c["doc_id"]].get("chars", 0) if c["doc_id"] in self.r.corpus.docs else 0
            title_words = len(title.split())
            feats.append({
                "id": c["doc_id"], "rid": rid,
                "phrase_bm25": c.get("phrase_bm25", 0.0),
                "phrase_rank": c.get("phrase_rank", 9999),
                "multi_rank": c.get("multi_rank", 9999),
                "multi_score": c.get("multi_score", 0.0),
                "rrf": 1.0 / (60 + c.get("phrase_rank", 9999)) + 1.0 / (60 + c.get("multi_rank", 9999)),
                "term_cov": 0, "term_idf": 0.0, "max_term_idf": 0.0,
                "rare20": 0, "rare50": 0, "rare100": 0, "rare500": 0,
                "title_cov": 0, "title_idf": 0.0,
                "url_cov": 0,
                "bigram_cov": 0, "bigram_idf": 0.0,
                "bigram_title_cov": 0,
                "doc_chars": chars, "log_chars": math.log1p(chars),
                "title_words": title_words,
                "title_has_wiki": int("wikipedia" in title.casefold()),
                "title_has_year": int(any(ch.isdigit() for ch in title)),
                "url_wiki": int("wikipedia" in url.casefold()),
            })
        if not rowids:
            return feats
        # Term-level features.  Each FTS query is restricted to the candidate
        # rowids, which makes exact coverage computation very fast.
        for t in exp_terms:
            m = self._matching_rowids(self._quote(t), rowids)
            for rid in m:
                idx = row_to_idx.get(rid)
                if idx is None:
                    continue
                f = feats[idx]
                f["term_cov"] += 1
                f["term_idf"] += idf[t]
                f["max_term_idf"] = max(f["max_term_idf"], idf[t])
                if self.r.df(t) <= 20:
                    f["rare20"] += 1
                if self.r.df(t) <= 50:
                    f["rare50"] += 1
                if self.r.df(t) <= 100:
                    f["rare100"] += 1
                if self.r.df(t) <= 500:
                    f["rare500"] += 1
            tm = self._matching_rowids("title:" + self._quote(t), rowids)
            for rid in tm:
                idx = row_to_idx.get(rid)
                if idx is not None:
                    feats[idx]["title_cov"] += 1
                    feats[idx]["title_idf"] += idf[t]
            um = self._matching_rowids("url:" + self._quote(t), rowids)
            for rid in um:
                idx = row_to_idx.get(rid)
                if idx is not None:
                    feats[idx]["url_cov"] += 1
        # Exact adjacent content bigrams (the stopword-filtered index makes these
        # robust to articles/prepositions between query words).
        for a, b in zip(q_terms, q_terms[1:]):
            w = min(idf.get(a, 1.0), idf.get(b, 1.0))
            m = self._matching_rowids(self._quote(a + " " + b), rowids)
            for rid in m:
                idx = row_to_idx.get(rid)
                if idx is not None:
                    feats[idx]["bigram_cov"] += 1
                    feats[idx]["bigram_idf"] += w
            tm = self._matching_rowids("title:" + self._quote(a + " " + b), rowids)
            for rid in tm:
                idx = row_to_idx.get(rid)
                if idx is not None:
                    feats[idx]["bigram_title_cov"] += 1
        qlen = max(1, len(exp_terms))
        qbig = max(1, len(q_terms) - 1)
        for f in feats:
            f["term_cov_frac"] = f["term_cov"] / qlen
            f["term_idf_frac"] = f["term_idf"] / total_idf
            f["title_cov_frac"] = f["title_cov"] / max(1, len(q_terms))
            f["bigram_cov_frac"] = f["bigram_cov"] / qbig
            f["qlen"] = len(q_terms)
            f["qexp"] = len(exp_terms)
            f["title_cov_per_word"] = f["title_cov"] / max(1, f["title_words"])
            f["term_cov_per_char"] = f["term_cov"] / max(1, math.log1p(f["doc_chars"]))
        return feats

    def _title_text(self, doc_id: str) -> str:
        path = self.r.corpus.docs[doc_id]["resolved_path"]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                head = fh.read(4096)
        except OSError:
            return ""
        return head
