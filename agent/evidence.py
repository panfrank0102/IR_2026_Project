"""Extractive evidence and short-answer construction for the model-free pipeline."""
from __future__ import annotations

import re
from pathlib import Path

from agent.retriever import Retriever, content_tokens, SYNONYMS

TITLE_PATTERNS = re.compile(r"\b(title|titled)\b", re.I)
WORK_WORDS = re.compile(
    r"\b(book|novel|film|movie|song|paper|article|story|series|show|album|blog|"
    r"game|play|poem|magazine|publication|ebook|documentary|podcast|newspaper)\b",
    re.I,
)
PERSON_WORDS = re.compile(
    r"\b(who|person|author|writer|director|actor|actress|singer|artist|coach|"
    r"player|founder|ceo|president|husband|wife|father|mother|son|daughter|"
    r"birth name|full name|first and last name|surname)\b",
    re.I,
)
DATE_WORDS = re.compile(r"\b(date|year|month|day|when|born|died|released|published|founded)\b", re.I)
NUMBER_WORDS = re.compile(
    r"\b(percentage|percent|how many|how much|number|amount|rate|score|age|height|"
    r"population|cost|price|revenue|sales|margin|million|billion|minutes|seconds|miles|km)\b",
    re.I,
)
DATE_PATTERNS = [
    re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b", re.I),
    re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b", re.I),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(r"\b(?:1[5-9]\d{2}|20[0-3]\d)\b"),
]
PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?\s?%")
NUMBER_RE = re.compile(r"\b\d[\d,.]*\b")


def _raw(corpus, doc_id: str) -> str:
    return corpus.text(doc_id)


def clean_title(title: str) -> str:
    title = re.sub(r"\s*[-|–—]\s*Wikipedia.*$", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def short_answer(question: str, final_ids: list[str], evidence: list[dict], corpus) -> str:
    """Return a conservative extractive answer (used for the auxiliary EM metric)."""
    if not final_ids:
        return ""
    top = final_ids[0]
    text = _raw(corpus, top)
    title, _ = Retriever.parse_frontmatter(text)
    title = clean_title(title)
    if not title:
        # first non-empty, reasonably short line
        for line in text.splitlines()[:40]:
            line = line.strip(" #*-_\t")
            if 3 <= len(line) <= 160:
                title = line
                break
    quotes = " \n ".join(q.get("text", "") for q in evidence)

    # Percentage/numeric questions: take the most explicit number available in
    # the selected evidence, otherwise a number from the top document's title.
    if PERCENT_RE.search(quotes) and re.search(r"\b(percent|percentage|rate|margin)\b", question, re.I):
        return PERCENT_RE.search(quotes).group(0).strip()
    if NUMBER_WORDS.search(question) and not TITLE_PATTERNS.search(question):
        m = NUMBER_RE.search(quotes)
        if m:
            return m.group(0).strip()
        m = NUMBER_RE.search(title)
        if m:
            return title

    # Date questions.
    if DATE_WORDS.search(question) and not WORK_WORDS.search(question):
        for pattern in DATE_PATTERNS:
            m = pattern.search(quotes)
            if m:
                return m.group(0).strip(' .,;')
        for pattern in DATE_PATTERNS:
            m = pattern.search(title)
            if m:
                return m.group(0).strip(' .,;')

    # Work/title or person/name questions: a page's front-matter title is a
    # concise, source-grounded answer in the common case.
    if TITLE_PATTERNS.search(question) or WORK_WORDS.search(question) or PERSON_WORDS.search(question):
        if title:
            return title[:240]

    # Fallback: title, then the start of the first evidence quote.
    if title:
        return title[:240]
    if quotes.strip():
        return quotes.strip()[:240]
    return ""


def _term_events(raw: str, terms: list[tuple[str, float]], max_chars: int = 300000):
    """Find weighted query-term occurrences in the raw (un-normalised) text."""
    lower = raw[:max_chars].lower()
    events = []
    for term, weight in terms:
        if len(term) < 2:
            continue
        # Terms are simple content tokens (letters/digits/apostrophe).  Searching
        # the lower-cased raw text preserves exact source offsets.
        start = 0
        budget = 800
        while budget > 0:
            pos = lower.find(term.lower(), start)
            if pos < 0:
                break
            events.append((pos, weight, term))
            start = pos + max(1, len(term))
            budget -= 1
    events.sort(key=lambda x: x[0])
    return events


def select_evidence(question: str, final_ids: list[str], corpus, max_quotes: int = 5,
                    idf_fn=None) -> list[dict]:
    """Return up to five exact, contiguous source spans (20-1200 chars)."""
    q_tokens = content_tokens(question)
    # Add generic synonyms for context matching, then keep the highest-IDF terms.
    expanded = list(dict.fromkeys(q_tokens + [s for t in q_tokens for s in SYNONYMS.get(t, ())]))
    if idf_fn is not None:
        terms = sorted(((t, float(idf_fn(t))) for t in expanded), key=lambda x: -x[1])[:30]
    else:
        terms = [(t, 1.0 + len(t) / 10.0) for t in expanded[:30]]
    evidence = []
    for doc_id in final_ids:
        if len(evidence) >= max_quotes:
            break
        try:
            raw = _raw(corpus, doc_id)
        except Exception:
            continue
        if len(raw) < 20:
            continue
        events = _term_events(raw, terms)
        if not events:
            start, end = 0, min(700, len(raw))
        else:
            # Best 1000-character window by unique-term weighted coverage.
            counts: dict[str, int] = {}
            left = 0
            best = -1.0
            best_l = best_r = 0
            for right, (pos, weight, term) in enumerate(events):
                counts[term] = counts.get(term, 0) + 1
                while pos - events[left][0] > 1000:
                    lt = events[left][2]
                    counts[lt] -= 1
                    if counts[lt] <= 0:
                        counts.pop(lt, None)
                    left += 1
                score = sum(w for t, w in terms if counts.get(t, 0) > 0)
                if score > best:
                    best = score
                    best_l = events[left][0]
                    best_r = pos
            start = max(0, best_l - 150)
            end = min(len(raw), max(start + 900, best_r + 350))
            if end - start > 1200:
                start = max(0, best_r - 950)
                end = min(len(raw), start + 1200)
        # Adjust to word boundaries without changing the source text.
        if start > 0:
            next_space = raw.find(" ", start, min(start + 25, len(raw)))
            if next_space >= 0:
                start = next_space + 1
        if end < len(raw):
            prev_space = raw.rfind(" ", max(start, end - 25), end)
            if prev_space >= start:
                end = prev_space
        if end - start < 20:
            end = min(len(raw), start + 600)
            if end - start < 20:
                start = 0
                end = min(len(raw), 600)
        if end - start > 1200:
            end = start + 1200
        text = raw[start:end]
        if 20 <= len(text) <= 1200:
            evidence.append({"doc_id": doc_id, "text": text})
    return evidence
