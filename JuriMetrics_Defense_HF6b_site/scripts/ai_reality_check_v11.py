"""Evidence and functional smoke check. Does not contact EDRSR or train on unverified cases."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from jurimetrics_ai.retrieval_v10 import RetrievalIndex


def audit_seed(path: Path):
    records=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    # These fields are self-reported flags: NOT independent verification of sources.
    verified=sum(bool(r.get('source_verified',False)) for r in records)
    long_text=sum(len(str(r.get('text','')))>=700 for r in records)
    complete=sum(bool(r.get('part')) and bool(r.get('article')) and bool(r.get('law_version')) for r in records)
    out={'seed_records':len(records),'self_declared_source_verified':verified,
         'text_length_at_least_700':long_text,'complete_article_part_law_version':complete,
         'real_training_ready':False,
         'warning':'Self-declared verification flags and text lengths are NOT independent legal validation.'}
    print(json.dumps(out,indent=2,ensure_ascii=False))
    return out


def smoke():
    raw=[json.loads(l) for l in (ROOT/'examples/v10/synthetic_cases.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    ix=RetrievalIndex.build(raw,scope='synthetic')
    queries=['чувіха збила пішохода на переході','водій відмовився від огляду','вкрала велосипед']
    for q in queries:
        result=ix.search(q,top=5)
        print(json.dumps({'query':q,'hits':[r['id'] for r in result['hits']],
                          'warning':result['warning']},ensure_ascii=False))
    return {'synthetic_cases':len(raw),'synthetic_queries_checked':len(queries)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'data/legal_ai_seed/cases.jsonl')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    audit_seed(a.data)
    if a.smoke: smoke()

if __name__=='__main__':main()
