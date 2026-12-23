import sys, sqlite3, time, math
sys.path.insert(0, '.')
from agent.retriever import content_tokens, generate_variants, Retriever
from ir2026 import load_questions, read_jsonl, Corpus, evaluate

split = sys.argv[1] if len(sys.argv) > 1 else 'dev'
index_path = sys.argv[2] if len(sys.argv) > 2 else 'index/fts5_content.db'
r = Retriever(index_path, Corpus('corpus'))
qs = load_questions(f'datas/{split}.jsonl')
labs = {x['id']: x for x in read_jsonl(f'datas/{split}_labels.jsonl')}

def search(match, limit=10, weights=(2.0, 1.0, 1.0)):
    sql = ("SELECT d.rowid, m.doc_id, bm25(docs, ?, ?, ?) AS score "
           "FROM docs d JOIN doc_ids m ON m.rowid=d.rowid "
           "WHERE docs MATCH ? ORDER BY score LIMIT ?")
    try:
        rows = r._conn.execute(sql, (*weights, match, limit)).fetchall()
    except sqlite3.OperationalError as e:
        return []
    return [{'doc_id': x[1], 'score': -float(x[2])} for x in rows]

def match_unigrams(toks):
    return ' OR '.join('"' + t + '"' for t in dict.fromkeys(toks))

def match_phrases(toks, n):
    parts = []
    for i in range(len(toks) - n + 1):
        parts.append('"' + ' '.join(toks[i:i+n]) + '"')
    return ' OR '.join(dict.fromkeys(parts))

for kind in ['uni', 'bi', 'tri', 'bi+tri']:
    hit = hit1 = hit5 = 0.0
    ev = 0.0
    t0 = time.monotonic()
    for q in qs:
        toks = content_tokens(q['question'])
        if kind == 'uni':
            m = match_unigrams(toks)
        elif kind == 'bi':
            m = match_phrases(toks, 2)
        elif kind == 'tri':
            m = match_phrases(toks, 3)
        else:
            m = '(' + match_phrases(toks, 2) + ') OR (' + match_phrases(toks, 3) + ')'
        hits = search(m, 10)
        ids = [x['doc_id'] for x in hits]
        lab = labs[q['id']]; gid = set(lab['gold_doc_ids']); evid = set(lab['evidence_doc_ids'])
        hit1 += bool(set(ids[:1]) & gid); hit5 += bool(set(ids[:5]) & gid); hit += bool(set(ids[:10]) & gid)
        ev += len(set(ids) & evid) / len(evid)
    print(kind, 'hit1', hit1/len(qs), 'hit5', hit5/len(qs), 'hit10', hit/len(qs), 'evrec', ev/len(qs), 'time', round(time.monotonic()-t0,2))
