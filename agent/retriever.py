"""Fixed multi-stage retrieval pipeline for the IR2026 coursework.

The pipeline is deliberately model-free:
    1. SQLite FTS5 BM25 over a normalized full-text index.
    2. Query decomposition (sentences, clauses, sliding windows, date-range
       variants and a small synonym lexicon).
    3. Weighted Reciprocal Rank Fusion of all query variants.
    4. Entity-context mining from the top evidence candidates followed by
       phrase-constrained second-hop queries.
    5. Final fusion and extractive evidence/answer construction.

No labels, network access, or test feedback are used anywhere in retrieval.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from scripts.textnorm import normalize_abbrev, normalize_text  # noqa: E402

TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d{2}|20[0-3]\d)(?!\d)")
_PW = r"[A-Z][^\W\d_]*(?:[-'’][A-Z]?[^\W\d_]+)?"
NAME_RE = re.compile(r"\b(" + _PW + r"(?:[ \t]+" + _PW + r"){1,3})\b", re.UNICODE)
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
TITLE_RE = re.compile(r"^title:\s*(.+?)\s*$", re.M)
AUTHOR_RE = re.compile(r"^author:\s*(.+?)\s*$", re.M)

# Deliberately small and generic; it is not tuned to any specific question.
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
    # clue-specific generic words which otherwise dominate long queries
    "exactly", "years", "year", "same", "another", "first", "last", "other",
    "into", "within", "without", "while", "whereas", "although", "though",
    "per", "via", "set", "part", "one", "ones", "its",
}

SYNONYMS = {
    "phd": ("dissertation", "thesis", "doctorate"),
    "doctorate": ("dissertation", "thesis", "phd"),
    "dissertation": ("thesis", "phd"),
    "movie": ("film",),
    "film": ("movie",),
    "book": ("novel",),
    "song": ("track", "single"),
    "television": ("tv",),
    "tv": ("television",),
    "company": ("firm", "corporation"),
    "firm": ("company",),
    "magazine": ("journal",),
    "newspaper": ("paper", "journal"),
    "article": ("paper",),
    "husband": ("spouse",),
    "wife": ("spouse",),
    "spouse": ("husband", "wife"),
    "msc": ("master", "masters", "ms"),
    "ms": ("master", "masters", "msc"),
    "married": ("marriage",),
    "birth": ("born",),
    "born": ("birth",),
    "died": ("death",),
    "death": ("died",),
    "director": ("directed", "directing"),
    "author": ("writer", "authored"),
    "writer": ("author",),
    "university": ("college",),
    "college": ("university",),
}

# Additional generic lexical variants used only when scoring an entity's local
# context.  They are deliberately kept separate from SYNONYMS so the frozen
# feature extractor used by the trained reranker remains unchanged.
ENTITY_SYNONYMS = {k: tuple(v) for k, v in SYNONYMS.items()}
_ENTITY_EXTRA = {
    "tech": ("technology", "it"),
    "entrepreneur": ("business", "businessman", "founder"),
    "pioneering": ("pioneer", "founded", "founding"),
    "establishment": ("organization", "organisation", "institution", "church", "business"),
    "worked": ("work", "working", "spent"),
    "graduated": ("graduate", "graduation", "degree"),
    "msc": ("master", "masters", "ms", "science"),
    "teaches": ("teach", "teaching"),
    "slander": ("gossip", "backbiting"),
    "gossip": ("slander", "backbiting"),
    "quitting": ("quit", "stop"),
    "quit": ("stop",),
    "children": ("child",),
    "child": ("children",),
    "published": ("publish", "publication", "printed"),
    "written": ("wrote", "write", "writing"),
    "married": ("marriage", "spouse", "husband", "wife"),
    "husband": ("spouse", "married"),
    "wife": ("spouse", "married"),
    "died": ("death", "deceased"),
    "born": ("birth",),
    "university": ("college", "school"),
    "company": ("firm", "corporation", "business"),
    "president": ("leader", "chief", "executive"),
    "honored": ("awarded", "recognized", "honoured"),
    "honour": ("honor", "award"),
}
for _k, _vals in _ENTITY_EXTRA.items():
    ENTITY_SYNONYMS[_k] = tuple(dict.fromkeys(ENTITY_SYNONYMS.get(_k, ()) + _vals))

NAME_START_BLACKLIST = {
    "The", "This", "That", "These", "Those", "There", "Their", "They", "Then",
    "Another", "Also", "After", "Before", "During", "In", "On", "At", "For",
    "From", "To", "With", "By", "As", "It", "He", "She", "We", "You", "A",
    "An", "And", "But", "Or", "If", "When", "While", "Where", "Which", "Who",
    "However", "Although", "Though", "One", "Two", "Three", "Four", "Many",
    "Most", "Some", "All", "Each", "Every", "Both", "More", "Less", "Not",
    "No", "Yes", "His", "Her", "Its", "Our", "Your", "My", "Their",
}
NAME_WORD_BLACKLIST = {
    "Wikipedia", "University", "College", "Institute", "Department", "School",
    "Company", "Corporation", "Inc", "Ltd", "LLC", "Report", "Journal",
    "Press", "Review", "Society", "Association", "Council", "Board",
    "Committee", "Team", "Group", "Project", "Program", "Series", "Season",
    "Episode", "Chapter", "Volume", "Page", "Pages", "Professor", "Pastor",
}

# Words that frequently appear inside capitalised organisation, place, award and
# heading phrases.  A candidate containing any of these is not treated as a
# person name.  The list is intentionally generic (it is not tied to any query).
NON_PERSON_WORDS = {
    "United", "States", "American", "America", "Americans", "New", "York",
    "City", "Cities", "North", "South", "East", "West", "Carolina", "Virginia",
    "California", "Texas", "Florida", "Georgia", "London", "Paris", "Berlin",
    "France", "French", "Germany", "German", "British", "Britain", "English",
    "England", "Europe", "European", "Africa", "African", "Asia", "Asian",
    "China", "Chinese", "India", "Indian", "Japan", "Japanese", "Russia",
    "Russian", "Canada", "Canadian", "Australia", "Australian", "Ireland",
    "Irish", "Scotland", "Scottish", "Wales", "Welsh", "Mexico", "Mexican",
    "International", "National", "Congress", "Academy", "Association",
    "Society", "Institute", "Institution", "University", "College", "School",
    "Department", "Faculty", "Board", "Council", "Committee", "Commission",
    "Agency", "Administration", "Authority", "Control", "Databases", "Database",
    "Service", "Services", "Award", "Awards", "Lifetime", "Achievement",
    "Science", "Sciences", "Political", "Politics", "Computer", "Computing",
    "Mathematics", "Mathematical", "Business", "Public", "Health", "Medicine",
    "Medical", "Advanced", "Study", "Studies", "Applied", "Vice", "President",
    "Presidential", "Civil", "War", "Wars", "World", "Second", "First", "Third",
    "Fourth", "Fifth", "Fiscal", "Year", "Years", "Net", "Income", "Exchange",
    "Securities", "Act", "Acts", "Revenue", "Quarter", "Quarterly", "Annual",
    "Report", "Reports", "Group", "Program", "Project", "Series", "Season",
    "Episode", "Chapter", "Volume", "Press", "Review", "Journal", "Magazine",
    "News", "Times", "Post", "Herald", "Tribune", "Daily", "Weekly",
    "St", "Mt", "Los", "San", "Las", "Lake", "River", "County", "State",
    "Theatre", "Theater", "Museum", "Gallery", "Library", "Hospital", "Church",
    "Party", "Democratic", "Republican", "Labor", "Labour", "Union", "Federal",
    "Government", "Military", "Navy", "Army", "Air", "Force", "Royal", "King",
    "Queen", "Prince", "Princess", "Sir", "Lady", "Lord", "General", "Colonel",
    "Captain", "Major", "Lieutenant", "Senator", "Governor", "Mayor", "Judge",
    "Justice", "Court", "Supreme", "House", "Senate", "Parliament", "Ministry",
    "Minister", "Ambassador", "Consul", "Bureau", "Office", "Center", "Centre",
    "Foundation", "Trust", "Fund", "Bank", "Company", "Corporation", "Industry",
    "Industries", "Limited", "Inc", "LLC", "Ltd", "PLC", "GmbH", "Motors",
    "Airlines", "Airways", "Railways", "Telecom", "Energy", "Systems",
    "Technologies", "Technology", "Solutions", "Products", "Holdings",
    "Awarded", "Winner", "Winners", "Prize", "Prizes", "Medal", "Honor",
    "Honours", "Honors", "Fellow", "Fellows", "Fellowship", "Membership",
    "Member", "Members", "Chair", "Chairman", "Chief", "Executive", "Officer",
    "Director", "Manager", "Management", "Leader", "Head", "Dean", "Rector",
    "Chancellor", "Principal", "Superintendent", "Secretary", "Treasurer",
    "Editor", "Editorial", "Author", "Authors", "Writer", "Contributor",
    "Professor", "Dr", "PhD", "Doctor", "Pastor", "Reverend", "Father",
    "Sister", "Brother", "Coach", "Player", "Team", "Club", "League",
    "Championship", "Tournament", "Cup", "Olympic", "Olympics", "Games",
    "Festival", "Concert", "Album", "Song", "Songs", "Film", "Movie", "Show",
    "Series", "Network", "Channel", "Station", "Radio", "Television",
    "Publishing", "Publisher", "Publication", "Editions", "Books", "Book",
    "Chapter", "Issue", "Report", "Paper", "Papers", "Article", "Articles",
    "Working", "Discussion", "Conference", "Symposium", "Workshop", "Forum",
    "Summit", "Convention", "Meeting", "Session", "Panel", "Speakers",
    "Speaker", "Lecture", "Lectures", "Talk", "Talks", "Seminar", "Seminars",
    "Colloquium", "Programme", "Curriculum", "Course", "Class", "Classes",
    "Faculty", "Staff", "Students", "Student", "Alumni", "Graduate",
    "Undergraduate", "Postdoctoral", "Research", "Researcher", "Scientist",
    "Engineer", "Engineers", "Architect", "Artist", "Artists", "Musician",
    "Singer", "Actor", "Actress", "Producer", "Composer", "Conductor",
    "Painter", "Sculptor", "Photographer", "Designer", "Model", "Chef",
    "Entrepreneur", "Founder", "Co-founder", "Inventor", "Explorer",
    "Pioneer", "Veteran", "Volunteer", "Consultant", "Advisor", "Adviser",
    "Hong", "Kong", "Case", "Western", "Reserve", "Mechanical", "Engineering",
    "Electronic", "Electrical", "Biomedical", "Molecular", "Biology", "Aires",
    "Santa", "Barbara", "Ann", "Arbor", "Rhode", "Island", "Chapel", "Hill",
    "Fields", "Medalists", "Massive", "Data", "Sets", "Master", "Master's",
    "Degree", "Scholar", "Lecturer", "Lecturers", "Lectures", "Talks", "Talk",
    "Seminar", "Seminars", "Colloquium", "Workshop", "Forums", "Summit",
    "Session", "Sessions", "Panel", "Panels", "Keynote", "Keynotes",
    "Plenary", "Plenaries", "Invited", "Speaker", "Speakers", "Network",
    "Networks", "Workshops", "Conference", "Conferences", "Symposium",
    "Symposia", "Meeting", "Meetings", "Convention", "Conventions",
    "Google", "Microsoft", "Amazon", "Apple", "Facebook", "Twitter", "Meta",
    "Johns", "Hopkins", "Bell", "Laboratories", "Laboratory", "Institute",
    "Institutes", "Clarivate", "Analytics", "GitHub", "LinkedIn", "YouTube",
    "Machine", "Learning", "Artificial", "Intelligence", "Neural",
    "Electronic", "Editorial", "Board", "Boards", "Committee", "Committees",
    "Council", "Councils", "Fellowship", "Scholarship", "Scholarships",
    "Application", "Applications", "Information", "Technology", "Technologies",
    "Journal", "Journals", "Publication", "Publications", "Publisher",
    "Publishers", "Publishing", "Author", "Authors", "Editor", "Editors",
    "Reader", "Readers", "Review", "Reviews", "Report", "Reports", "Paper",
    "Papers", "Article", "Articles", "Chapter", "Chapters", "Book", "Books",
    "Volume", "Volumes", "Issue", "Issues", "Page", "Pages", "Edition",
    "Editions", "Series", "Annual", "Quarterly", "Monthly", "Weekly", "Daily",
    "Fine", "Arts", "Social", "Work", "Creative", "Writing", "Theoretical",
    "Physics", "Liberal", "Higher", "Education", "Peace", "Corps", "Venture",
    "Capital", "Credit", "Suisse", "Carnegie", "Mellon", "Silicon", "Valley",
    "Bay", "Area", "Czech", "Republic", "Port", "Good", "Blue", "Mountains",
    "Main", "Street", "Pacific", "Ocean", "Long", "Beach", "Notre", "Dame",
    "Round", "Rock", "New", "South", "North", "West", "East", "Central",
    # role / organisation words that frequently follow names in staff lists
    "Counseling", "Counselling", "Developer", "Developers", "Assistant",
    "Assistants", "Coordinator", "Coordinators", "Certification", "Counselors",
    "Ministry", "Ministries", "Staff", "Leadership", "Campus", "Worship",
    "Media", "Communications", "Operations", "Finance", "Resources", "Systems",
    "Solutions", "Engineering", "Development", "Marketing", "Sales",
    "Management", "Administrator", "Administrators", "Programs", "Programme",
    "Technician", "Technicians", "Specialist", "Specialists", "Officer",
    "Officers", "Supervisor", "Supervisors", "Coordinator", "Representative",
    "Director", "Directors", "Executive", "Executives", "Manager", "Managers",
}


def norm_query(text: str) -> str:
    return normalize_abbrev(unicodedata.normalize("NFKC", text))


def all_tokens(text: str) -> list[str]:
    tokens = [t.casefold() for t in TOKEN_RE.findall(norm_query(text))]
    return [t for t in tokens if t]


def content_tokens(text: str) -> list[str]:
    return [t for t in all_tokens(text) if t not in STOP and len(t) >= 2]


def dedupe_preserve(seq: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def expanded_tokens(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        for syn in SYNONYMS.get(t, ()):
            if syn not in out:
                out.append(syn)
    return out


@dataclass
class QueryVariant:
    text: str
    tokens: list[str]
    weight: float
    kind: str


def _clause_texts(question: str) -> list[str]:
    q = norm_query(question)
    out: list[str] = []
    # sentences and bullets
    parts = re.split(r"(?<=[.!?])\s+|\n+|\s+-\s+|;\s*", q)
    for part in parts:
        part = part.strip(" \t\r\n-*•")
        if not part:
            continue
        out.append(part)
        # comma clauses are useful for long multi-clue questions
        if len(all_tokens(part)) > 10:
            for sub in re.split(r",\s+", part):
                sub = sub.strip()
                if len(content_tokens(sub)) >= 3:
                    out.append(sub)
    return out


def _year_expansions(segment: str) -> list[list[str]]:
    """Expand explicit four-digit ranges (e.g. 1995-2005) to individual years."""
    results: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for m in re.finditer(
        r"(?:between\s+|from\s+)?(?:the\s+years?\s+)?"
        r"(\d{4})\s*(?:and|to|–|—|-)\s*(\d{4})",
        segment,
        flags=re.I,
    ):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if y1 > y2:
            y1, y2 = y2, y1
        if y1 < 1500 or y2 > 2035 or y2 - y1 > 40:
            continue
        tail = segment[m.end(): m.end() + 80].casefold()
        exclusive = "exclusive" in tail
        years = list(range(y1 + int(exclusive), y2 - int(exclusive) + 1))
        if len(years) > 18:
            # Avoid hundreds of near-duplicate searches for wide ranges.
            step = max(1, len(years) // 12)
            years = years[::step]
        base = content_tokens(segment)
        base = [t for t in base if t not in {str(y1), str(y2)}]
        for y in years:
            toks = base + [str(y)]
            key = tuple(toks)
            if key in seen:
                continue
            seen.add(key)
            results.append(toks)
    # decade mentions such as the 1990s
    for m in re.finditer(r"\b(1[5-9]\d0|20[0-3]0)s\b", segment, flags=re.I):
        y0 = int(m.group(1))
        base = [t for t in content_tokens(segment) if t != m.group(0).casefold()]
        for y in range(y0, min(y0 + 10, 2036)):
            toks = base + [str(y)]
            key = tuple(toks)
            if key in seen:
                continue
            seen.add(key)
            results.append(toks)
    return results


def generate_variants(question: str, window: int = 18, stride: int = 9) -> list[QueryVariant]:
    variants: list[QueryVariant] = []
    seen: set[tuple[str, ...]] = set()

    def add(tokens: list[str], weight: float, kind: str, text: str = "", synonyms: bool = False):
        tokens = dedupe_preserve(tokens)
        if len(tokens) < 2:
            return
        if synonyms:
            tokens = dedupe_preserve(expanded_tokens(tokens))
        key = tuple(tokens)
        if key in seen:
            return
        seen.add(key)
        variants.append(QueryVariant(text=text or " ".join(tokens), tokens=tokens, weight=weight, kind=kind))

    normalized = norm_query(question)
    full = content_tokens(normalized)
    add(full, 1.4, "full")
    add(full, 1.0, "full_syn", synonyms=True)

    for clause in _clause_texts(question):
        toks = content_tokens(clause)
        if len(toks) >= 3:
            add(toks, 1.0, "clause")
            add(toks, 0.7, "clause_syn", synonyms=True)
            years = [t for t in toks if t in YEAR_RE.findall(clause)]
            if years:
                no_year = [t for t in toks if t not in years]
                add(no_year, 0.8, "clause_no_year")
                add(no_year, 0.7, "clause_no_year_syn", synonyms=True)
        # Year expansion over clauses containing ranges avoids a combinatorial
        # explosion across all overlapping windows.
        for expanded in _year_expansions(clause):
            add(expanded, 0.55, "clause_year")
            add(expanded, 0.45, "clause_year_syn", synonyms=True)

    # Sliding windows over content words.  These are intentionally redundant:
    # FTS5 and RRF are fast enough, and a single clue phrase often lives in a
    # different part of a very long question from the main topic.
    ct = content_tokens(normalized)
    if len(ct) > window:
        for start in range(0, max(1, len(ct) - window + 1), stride):
            chunk = ct[start:start + window]
            add(chunk, 0.6, "window")
            add(chunk, 0.45, "window_syn", synonyms=True)
            years = [t for t in chunk if YEAR_RE.fullmatch(t)]
            if years:
                no_year = [t for t in chunk if t not in years]
                add(no_year, 0.65, "window_no_year")
                add(no_year, 0.5, "window_no_year_syn", synonyms=True)
    else:
        add(ct, 0.9, "window")
    return variants


class Retriever:
    """FTS5 index wrapper plus all ranking logic."""

    def __init__(self, index_path: str | Path, corpus, n_docs: int = 10000):
        self.index_path = str(index_path)
        self.conn = sqlite3.connect(f"file:{self.index_path}?mode=ro", uri=True)
        self.corpus = corpus
        self.n_docs = n_docs
        self._conn = self.conn
        self._df_cache: dict[str, int] = {}
        self._text_cache: dict[str, str] = {}
        self._idf_cache: dict[str, float] = {}
        try:
            self._conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS vocab USING fts5vocab(docs,'row')")
            self._conn.commit()
        except sqlite3.OperationalError:
            pass

    # ---------- basic retrieval ----------
    def df(self, term: str) -> int:
        if term not in self._df_cache:
            row = self._conn.execute("SELECT doc FROM vocab WHERE term=?", (term,)).fetchone()
            self._df_cache[term] = int(row[0]) if row else 0
        return self._df_cache[term]

    def idf(self, term: str) -> float:
        if term not in self._idf_cache:
            self._idf_cache[term] = math.log((self.n_docs + 1) / (self.df(term) + 1)) + 1.0
        return self._idf_cache[term]

    def fts(self, tokens: list[str], limit: int = 20, weights=(2.0, 1.0, 1.0)) -> list[dict]:
        tokens = [t for t in dedupe_preserve(tokens) if t]
        if not tokens:
            return []
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
        sql = (
            "SELECT d.rowid, m.doc_id, bm25(docs, ?, ?, ?) AS score "
            "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
            "WHERE docs MATCH ? ORDER BY score LIMIT ?"
        )
        try:
            rows = self._conn.execute(sql, (*weights, match, limit)).fetchall()
        except sqlite3.OperationalError:
            # FTS5 has a parser depth limit on very long OR expressions.
            # Split into chunks and merge by FTS score.
            best: dict[str, float] = {}
            for start in range(0, len(tokens), 80):
                sub = tokens[start:start + 80]
                m = " OR ".join('"' + t.replace('"', '""') + '"' for t in sub)
                try:
                    rs = self._conn.execute(sql, (*weights, m, limit)).fetchall()
                except sqlite3.OperationalError:
                    continue
                for _, doc_id, score in rs:
                    if doc_id not in best or score < best[doc_id]:
                        best[doc_id] = score
            rows = [(None, doc_id, score) for doc_id, score in sorted(best.items(), key=lambda kv: kv[1])[:limit]]
        return [{"doc_id": r[1], "score": -float(r[2])} for r in rows]

    def fts_filtered(self, phrase_tokens: list[str], query_tokens: list[str], limit: int = 20,
                     weights=(2.0, 1.0, 1.0)) -> list[dict]:
        phrase_tokens = [t for t in dedupe_preserve(phrase_tokens) if t]
        query_tokens = [t for t in dedupe_preserve(query_tokens) if t]
        if not phrase_tokens or not query_tokens:
            return []
        phrase = '"' + " ".join(phrase_tokens).replace('"', '""') + '"'
        body = " OR ".join('"' + t.replace('"', '""') + '"' for t in query_tokens)
        match = f"{phrase} AND ({body})"
        sql = (
            "SELECT d.rowid, m.doc_id, bm25(docs, ?, ?, ?) AS score "
            "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
            "WHERE docs MATCH ? ORDER BY score LIMIT ?"
        )
        try:
            rows = self._conn.execute(sql, (*weights, match, limit)).fetchall()
        except sqlite3.OperationalError:
            # phrase alone fallback
            try:
                rows = self._conn.execute(
                    "SELECT d.rowid, m.doc_id, bm25(docs, ?, ?, ?) AS score "
                    "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
                    "WHERE docs MATCH ? ORDER BY score LIMIT ?",
                    (*weights, phrase, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [{"doc_id": r[1], "score": -float(r[2])} for r in rows]

    # ---------- multi-query retrieval ----------
    def phrase_search(self, question_or_tokens, limit: int = 1000, n: int = 2) -> list[dict]:
        """BM25 over exact adjacent content bigrams from a stopword-free index."""
        if isinstance(question_or_tokens, str):
            tokens = content_tokens(question_or_tokens)
        else:
            tokens = list(question_or_tokens)
        tokens = [t for i, t in enumerate(tokens) if i == 0 or t != tokens[i - 1]]
        if len(tokens) < n:
            return []
        match = " OR ".join(
            '"' + " ".join(tokens[i:i + n]) + '"' for i in range(len(tokens) - n + 1)
        )
        sql = (
            "SELECT m.doc_id, bm25(docs, 2.0, 1.0, 1.0) AS score "
            "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
            "WHERE docs MATCH ? ORDER BY score LIMIT ?"
        )
        try:
            rows = self._conn.execute(sql, (match, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [{"doc_id": d, "score": -float(s)} for d, s in rows]

    def retrieve_variants(self, variants: list[QueryVariant], per_variant: int = 20, rrf_k: int = 60):
        scores: dict[str, float] = defaultdict(float)
        variant_hits: list[dict] = []
        best_fts: dict[str, float] = {}
        for v in variants:
            hits = self.fts(v.tokens, limit=per_variant)
            for rank, hit in enumerate(hits, 1):
                did = hit["doc_id"]
                scores[did] += v.weight / (rrf_k + rank)
                best_fts[did] = max(best_fts.get(did, 0.0), hit["score"])
            variant_hits.append({"kind": v.kind, "weight": v.weight, "tokens": v.tokens,
                                 "hits": [h["doc_id"] for h in hits]})
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], -best_fts.get(kv[0], 0.0)))
        return ranked, scores, best_fts, variant_hits

    # ---------- text / entity helpers ----------
    def text(self, doc_id: str) -> str:
        if doc_id not in self._text_cache:
            self._text_cache[doc_id] = normalize_text(self.corpus.text(doc_id))
        return self._text_cache[doc_id]

    def raw_text(self, doc_id: str) -> str:
        return self.corpus.text(doc_id)

    @staticmethod
    def parse_frontmatter(text: str) -> tuple[str, str]:
        m = FRONTMATTER_RE.match(text)
        if not m:
            return "", ""
        block = m.group(1)
        t = TITLE_RE.search(block)
        a = AUTHOR_RE.search(block)
        return (t.group(1).strip() if t else "", a.group(1).strip() if a else "")

    @staticmethod
    def clean_name(text: str) -> str:
        text = re.sub(r"\s*[-|–—]\s*Wikipedia.*$", "", text, flags=re.I)
        text = re.split(r"\s*[|]\s*", text)[0]
        text = re.split(r"\s+[-–—]\s+", text)[0]
        text = re.sub(r"\s*\([^)]*\)", "", text)
        text = text.replace(".", "")
        text = re.sub(r"['’]s\b", "", text)
        text = re.sub(r"\s+", " ", text).strip(" .,:;\"'")
        return text

    def valid_person_name(self, text: str) -> bool:
        text = self.clean_name(text)
        toks = all_tokens(text)
        if not (2 <= len(toks) <= 4):
            return False
        words = text.split()
        if words and words[0] in NAME_START_BLACKLIST:
            return False
        if any(w.casefold() in STOP for w in words):
            return False
        if len(words[-1].strip(".'’")) < 2:
            return False
        if any(w in NAME_WORD_BLACKLIST for w in words):
            return False
        if any(w in NON_PERSON_WORDS for w in words):
            return False
        if len(words) >= 2 and all(w.isupper() for w in words):
            return False
        if any(len(w) > 1 and w.isupper() for w in words):
            return False
        for w in words:
            for part in re.split(r"[-'’]", w):
                if any(ch.isupper() for ch in part[1:]):
                    if not (part.startswith("Mc") or part.startswith("Mac")):
                        return False
        if any(ch in text for ch in ":;!?()[]{}\"“”"):
            return False
        if any(any(ch.isdigit() for ch in w) for w in words):
            return False
        if sum(any(c.isalpha() for c in w) for w in words) < 2:
            return False
        return True

    def extract_person_mentions(self, text: str, max_chars: int = 60000):
        _, authors = self.parse_frontmatter(text)
        mentions: list[tuple[str, int, str]] = []
        if authors:
            for part in re.split(r"\s*(?:;|,|&|\band\b)\s*", authors):
                nm = self.clean_name(part)
                if self.valid_person_name(nm):
                    mentions.append((nm, max(0, text.find(nm)), "author"))
        for m in NAME_RE.finditer(text[:max_chars]):
            nm = self.clean_name(m.group(1))
            if self.valid_person_name(nm):
                mentions.append((nm, m.start(), "body"))
        # title is often a person's name or a useful entity phrase
        title, _ = self.parse_frontmatter(text)
        title = self.clean_name(title)
        if self.valid_person_name(title):
            mentions.append((title, max(0, text.find(title)), "title"))
        return mentions

    # ---------- entity context mining ----------
    def _context_terms(self, text: str, pos: int, q_terms: set[str], radius: int = 420):
        left = max(0, pos - radius)
        right = min(len(text), pos + radius)
        ctx = all_tokens(text[left:right])
        ctx_set = set(ctx)
        matched = [t for t in q_terms if t in ctx_set]
        # query terms useful for the focused second-hop query
        matched_sorted = sorted(matched, key=lambda t: (-self.idf(t), t))[:10]
        score = sum(self.idf(t) for t in matched_sorted)
        return score, matched_sorted

    def mine_entities(self, ranked_docs: list[tuple[str, float]], question: str,
                      top_docs: int = 80, max_candidates: int = 30):
        q_terms = set(content_tokens(question))
        # Add generic synonyms to the matching vocabulary.
        q_terms |= {s for t in list(q_terms) for s in ENTITY_SYNONYMS.get(t, ())}
        candidates: dict[str, dict] = {}
        rank_map = {d: i + 1 for i, (d, _) in enumerate(ranked_docs)}
        for doc_id, rrf in ranked_docs[:top_docs]:
            text = self.text(doc_id)
            token_counts = Counter(all_tokens(text))
            doc_q = sum(self.idf(t) for t in q_terms if token_counts.get(t, 0) > 0)
            mentions = self.extract_person_mentions(text)
            if not mentions:
                continue
            groups: dict[str, dict] = {}
            for name, pos, kind in mentions:
                key = " ".join(all_tokens(name))
                if not key:
                    continue
                score, terms = self._context_terms(text, pos, q_terms)
                if not terms:
                    continue
                g = groups.setdefault(key, {
                    "name": name, "local": 0.0, "terms": [], "kinds": set(),
                    "mentions": 0,
                })
                g["local"] = max(g["local"], score)
                if len(terms) > len(g["terms"]):
                    g["terms"] = terms
                g["kinds"].add(kind)
                g["mentions"] += 1
            if not groups:
                continue
            # How often does each candidate's surname occur in this document?
            # The dominant person of a biography/news page is a much better
            # second-hop seed than a one-off capitalised phrase.
            for key, g in groups.items():
                toks = key.split()
                surname = toks[-1] if toks else key
                g["salience"] = token_counts.get(surname, 0)
            max_sal = max(g["salience"] for g in groups.values()) or 1
            max_local = max(g["local"] for g in groups.values()) or 1.0
            for key, g in groups.items():
                if g["salience"] <= 1 and not ({"title", "author"} & g["kinds"]) and max_sal >= 3:
                    # A single mention in a page dominated by a different person
                    # is almost always an incidental name.  Exception: a name
                    # whose local context is itself exceptionally query-like
                    # (e.g. the matching profile in a staff list).
                    ratio = min(1.0, max(0.0, g["local"]) / max_local)
                    rel_prior = max(0.15, ratio)
                elif max_sal >= 3 and g["salience"] >= 0.6 * max_sal:
                    rel_prior = 1.4
                else:
                    rel_prior = 1.0
                prior = 1.8 if "title" in g["kinds"] else 1.0
                if "author" in g["kinds"]:
                    prior = max(prior, 1.5)
                prior *= rel_prior
                contribution = (0.30 * doc_q + g["local"]) * prior * (
                    0.55 + 0.45 / max(1.0, math.sqrt(rank_map.get(doc_id, top_docs)))
                )
                c = candidates.setdefault(key, {
                    "name": g["name"], "score": 0.0, "best_ctx": 0.0, "terms": [],
                    "support": 0, "docs": [], "best_rank": 10 ** 9,
                    "title": False, "author": False, "mentions": 0,
                })
                c["score"] += contribution
                c["best_ctx"] = max(c["best_ctx"], g["local"])
                c["support"] += 1
                c["mentions"] += g["mentions"]
                c["title"] = c["title"] or "title" in g["kinds"]
                c["author"] = c["author"] or "author" in g["kinds"]
                if doc_id not in c["docs"]:
                    c["docs"].append(doc_id)
                c["best_rank"] = min(c["best_rank"], rank_map.get(doc_id, 10 ** 9))
                if len(g["terms"]) > len(c["terms"]):
                    c["terms"] = g["terms"]
        ordered = sorted(candidates.values(), key=lambda c: (-c["score"], -c["support"]))
        return ordered[:max_candidates]

    def second_hop(self, entities: list[dict], question: str, per_entity: int = 12):
        results = []
        q_terms = content_tokens(question)
        max_score = max((e["score"] for e in entities), default=1.0) or 1.0
        for e in entities:
            phrase = all_tokens(e["name"])
            # Use the terms that co-occurred with this entity, plus rare query
            # terms as a small safety net.
            terms = list(e["terms"])
            hits = self.fts_filtered(phrase, terms, limit=per_entity)
            if not hits:
                hits = self.fts_filtered(phrase, q_terms, limit=per_entity)
            results.append({
                "name": e["name"],
                "weight": e["score"] / max_score,
                "hits": hits,
            })
        return results

    def fuse(self, base_scores: dict[str, float], hop_results: list[dict], hop_alpha: float = 0.45,
             rrf_k: int = 60):
        scores = defaultdict(float, base_scores)
        for ent in hop_results:
            w = ent["weight"]
            for rank, hit in enumerate(ent["hits"], 1):
                scores[hit["doc_id"]] += hop_alpha * w / (rrf_k + rank)
        return sorted(scores.items(), key=lambda kv: -kv[1])
