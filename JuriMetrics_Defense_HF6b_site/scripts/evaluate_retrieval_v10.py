"""Offline retrieval metric on user-supplied gold queries; never fabricates labels."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jurimetrics_ai.retrieval_v10 import RetrievalIndex

p=argparse.ArgumentParser()
p.add_argument('--corpus',type=Path,default=Path('examples/v10/synthetic_cases.jsonl'))
p.add_argument('--queries',type=Path,default=Path('examples/v10/eval_queries.jsonl'))
p.add_argument('--scope',choices=['synthetic','verified','preliminary'],default='synthetic')
p.add_argument('--top',type=int,default=5)
p.add_argument('--output',type=Path,default=Path('examples/v10/SYNTHETIC_RETRIEVAL_REPORT.json'))
a=p.parse_args()
if not 1 <= a.top <= 30:
    p.error('top should be 1..30')

def read_jsonl(file,limit):
    if not file.is_file() or file.stat().st_size > limit:
        raise ValueError('Missing or oversized input file')
    return [json.loads(line) for line in file.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
rows=read_jsonl(a.corpus,10_000_000)
queries=read_jsonl(a.queries,1_000_000)
idx=RetrievalIndex.build(rows,scope=a.scope)
known={r['id'] for r in idx.rows}
if not queries:raise ValueError('No gold queries')
mrr=hits=recall=0.0
records=[]
for case in queries:
    gold=set(case['relevant_ids'])
    if not gold or not gold<=known:
        raise ValueError('Gold labels must name valid records in the selected corpus')
    result=idx.search(case['query'],top=a.top)
    found=[h['id'] for h in result['hits']]
    first=next((n+1 for n,k in enumerate(found) if k in gold),None)
    hit=bool(first)
    hits+=hit
    mrr+=(1.0/first if first else 0.0)
    coverage=len(gold.intersection(found))/len(gold)
    recall+=coverage
    records.append({'query':case['query'],'gold':sorted(gold),'retrieved':found,
                    'first_relevant_rank':first,'recall_at_k':round(coverage,4)})
report={'scope':a.scope,'backend':'lexical','k':a.top,'query_count':len(queries),
        'hit_rate_at_k':round(hits/len(queries),4),
        'mean_reciprocal_rank_at_k':round(mrr/len(queries),4),
        'mean_recall_at_k':round(recall/len(queries),4),
        'cases_digest':idx.digest,
        'warning':'Scores measured ONLY against the manually supplied gold list. Synthetic fixtures are not evidence of real legal accuracy.',
        'details':records}
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='details'},ensure_ascii=False,indent=2))
