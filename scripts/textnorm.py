"""Index-side/query-side text normalization shared by the lab and the solver."""
from __future__ import annotations

import re
import unicodedata

# Collapse spaced-letter OCR runs (e.g. "V a l e r i e") in documents that are
# predominantly composed of single letters.  The detector below is applied only
# when the document has a high single-letter token ratio, so normal prose is
# left untouched.
_SINGLE = re.compile(r"[A-Za-z](?:\s+[A-Za-z]){2,}")
_WORD = re.compile(r"[A-Za-z]+|\d+")


def normalize_abbrev(text: str) -> str:
    # Ph.D. -> PhD. ; U.S. -> US. ; J.K. -> JK.  Repeated for U.S.A.-style cases.
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z]\b|[A-Za-z]\.)", "", text)
    return text


def collapse_spaced_letters(text: str) -> str:
    # Only operate on locally spaced runs; DO NOT use on normal prose globally.
    def repl(m: re.Match) -> str:
        return m.group(0).replace(" ", "")

    return _SINGLE.sub(repl, text)


def single_letter_ratio(text: str) -> float:
    words = _WORD.findall(text[:100000])
    if not words:
        return 0.0
    singles = sum(1 for w in words if len(w) == 1 and w.isalpha())
    return singles / len(words)


def normalize_text(text: str, ocr_collapse: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = normalize_abbrev(text)
    if ocr_collapse and single_letter_ratio(text) > 0.22:
        text = collapse_spaced_letters(text)
    return text
