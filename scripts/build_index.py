#!/usr/bin/env python3
"""Build a contentless SQLite FTS5 index for the IR2026 corpus.

Run once before retrieval.  The index is a derived cache and is intentionally
not part of the submitted archive.

    python scripts/build_index.py --corpus corpus --output index/fts5.db
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ir2026 import Corpus, read_jsonl  # noqa: E402
from scripts.textnorm import normalize_text  # noqa: E402
from agent.retriever import STOP, TOKEN_RE  # noqa: E402

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
TITLE_RE = re.compile(r"^title:\s*(.+?)\s*$", re.M)


def extract_title(text: str) -> str:
    match = FRONTMATTER_RE.match(text)
    if match:
        title = TITLE_RE.search(match.group(1))
        if title:
            return title.group(1).strip().strip('"').strip("'")
    # Fall back to a short first line for documents without front matter.
    for line in text.splitlines()[:40]:
        line = line.strip(" #*-_\t")
        if 3 <= len(line) <= 200:
            return line
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    parser.add_argument("--output", type=Path, default=ROOT / "index" / "fts5.db")
    parser.add_argument("--tokenize", default="unicode61 remove_diacritics 2")
    parser.add_argument("--normalize", action="store_true", help="Normalize abbreviations and OCR-spaced letters")
    parser.add_argument("--drop-stopwords", action="store_true", help="Index only content tokens")
    parser.add_argument("--limit", type=int, help="Build on a prefix (debugging only)")
    args = parser.parse_args()

    corpus = Corpus(args.corpus)
    docs = read_jsonl(args.corpus / "documents.jsonl")
    if args.limit:
        docs = docs[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    conn = sqlite3.connect(args.output)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-1000000")
    # Contentless FTS5: only the index and doc sizes are stored.  The text is
    # read from the corpus at evidence extraction time.
    conn.execute(
        "CREATE VIRTUAL TABLE docs USING fts5("
        f"title, body, url, doc_id UNINDEXED, content='', tokenize='{args.tokenize}')"
    )
    started = time.monotonic()
    with conn:
        for i, row in enumerate(docs, 1):
            doc_id = row["doc_id"]
            meta = corpus.docs[doc_id]
            text = meta["resolved_path"].read_text(encoding="utf-8")
            title = extract_title(text)
            if args.normalize:
                text = normalize_text(text)
                title = normalize_text(title, ocr_collapse=False)
            if args.drop_stopwords:
                def keep(s: str) -> str:
                    return " ".join(t.casefold() for t in TOKEN_RE.findall(s) if t.casefold() not in STOP and len(t) >= 2)
                text = keep(text)
                title = keep(title)
                url = keep(row.get("url", ""))
            else:
                url = row.get("url", "")
            conn.execute(
                "INSERT INTO docs(rowid, title, body, url, doc_id) VALUES (?, ?, ?, ?, ?)",
                (int(doc_id) if doc_id.isdigit() else i, title, text, url, doc_id),
            )
            if i % 500 == 0 or i == len(docs):
                print(
                    f"{i}/{len(docs)} docs elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
    conn.execute("INSERT INTO docs(docs) VALUES('optimize')")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS vocab USING fts5vocab(docs,'row')")
    conn.commit()
    # doc_id/rowid mapping is useful for external rerankers and diagnostics.
    conn.execute("CREATE TABLE doc_ids (rowid INTEGER PRIMARY KEY, doc_id TEXT UNIQUE NOT NULL)")
    with conn:
        for i, row in enumerate(docs, 1):
            rid = int(row["doc_id"]) if row["doc_id"].isdigit() else i
            conn.execute("INSERT INTO doc_ids(rowid, doc_id) VALUES (?, ?)", (rid, row["doc_id"]))
    conn.close()
    size_mb = args.output.stat().st_size / 1024 / 1024
    print(f"built {args.output} docs={len(docs)} size={size_mb:.1f} MB elapsed={time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
