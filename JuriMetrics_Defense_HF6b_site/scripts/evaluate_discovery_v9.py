"""Read-only synthetic/offline evaluation; needs only Python standard library.

Example: python scripts/evaluate_discovery_v9.py --output v9_evaluation.json

Inputs must contain case_id and facts in JSON Lines; this script never connects to a
registry or modifies the Django database. It is *retrieval* evaluation, not legal accuracy.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'apps'))
from analysis.narrative_discovery import understand,search_records,MAX_RESULTS


def load_jsonl(path,max_rows):
    p=Path(path)
    if not p.is_file() or p.stat().st_size>16*1024*1024:
        raise ValueError('Файл відсутній або завеликий (макс. 16 МБ).')
    rows=[]
    with p.open(encoding='utf-8-sig') as handle:
        for number,line in enumerate(handle,1):
            if not line.strip():continue
            if len(line)>250_000:raise ValueError(f'Надто довгий рядок {number}.')
            obj=json.loads(line)
            if not isinstance(obj,dict):raise ValueError(f'Потрібен JSON-об’єкт на рядку {number}.')
            rows.append(obj)
            if len(rows)>max_rows:raise ValueError('Забагато записів.')
    return rows


def evaluate(cases,queries,k=5):
    if not 1<=k<=MAX_RESULTS:raise ValueError('Недопустимий k.')
    ids=[str(x.get('case_id','')) for x in cases]
    if any(not x for x in ids) or len(set(ids))!=len(ids):raise ValueError('Порожні або повторювані ID кейсів.')
    summaries=[]
    for query in queries:
        relevant=set(query.get('relevant_ids',[]))
        if not relevant or not relevant.issubset(ids):
            raise ValueError('Мітки запиту порожні або посилаються на невідомі справи.')
        hits,meta=search_records(cases,understand(query['query']),preliminary=True,limit=k)
        predicted=[h.identifier for h in hits]
        matched=[x for x in predicted if x in relevant]
        first=next((i for i,x in enumerate(predicted,1) if x in relevant),None)
        summaries.append({'query_id':query.get('query_id',''), 'returned':predicted,
                          'relevant':sorted(relevant),'hit_at_k':bool(first),
                          'recall_at_k':round(len(matched)/len(relevant),4),
                          'reciprocal_rank':round(1/first,4) if first else 0.0,
                          'truncated':meta['truncated_scan']})
    size=len(summaries)
    if not size:raise ValueError('Порожній набір запитів.')
    return {'kind':'synthetic_retrieval_benchmark','n_cases':len(cases),'n_queries':size,'k':k,
            'hit_at_k':round(sum(x['hit_at_k'] for x in summaries)/size,4),
            'mean_recall_at_k':round(sum(x['recall_at_k'] for x in summaries)/size,4),
            'mrr_at_k':round(sum(x['reciprocal_rank'] for x in summaries)/size,4),
            'warning':'This evaluates retrieval on specified annotations ONLY, not Ukrainian court decisions.',
            'queries':summaries}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',default=str(ROOT/'examples/v9/synthetic_cases.jsonl'))
    parser.add_argument('--queries',default=str(ROOT/'examples/v9/evaluation_queries.jsonl'))
    parser.add_argument('--k',type=int,default=5)
    parser.add_argument('--output',default='')
    args=parser.parse_args()
    report=evaluate(load_jsonl(args.cases,5000),load_jsonl(args.queries,1000),args.k)
    content=json.dumps(report,ensure_ascii=False,indent=2)
    if args.output:
        Path(args.output).write_text(content+'\n',encoding='utf-8')
    print(content)

if __name__=='__main__':main()
