"""Transparent information-retrieval evaluation on independently annotated queries.

Does NOT make any claim of legal correctness; the validity of qrels depends on
expert annotations. Query text never appears in the generated evaluation report.
"""
from __future__ import annotations
from hashlib import sha256
import json
import math
from collections import defaultdict

METRICS_AT = (1, 3, 5, 10)
ALLOWED_FILTERS = {'article', 'part', 'statute', 'law_version', 'stage'}


def validate_qrels(qrels: list[dict], row_ids: set[str], *, scope: str) -> list[dict]:
    if not qrels or len(qrels) > 5000:
        raise ValueError('Expected 1..5000 queries')
    ids=set(); checked=[]
    for obj in qrels:
        qid=obj.get('query_id')
        text=obj.get('query')
        relevant=obj.get('relevant_ids')
        if not isinstance(qid,str) or not qid or len(qid)>100 or qid in ids:
            raise ValueError('Duplicate or invalid query ID')
        ids.add(qid)
        if not isinstance(text,str) or not 2<=len(text.strip())<=4000:
            raise ValueError('Invalid query text')
        if (not isinstance(relevant,list) or not relevant or
                not all(isinstance(s,str) and s for s in relevant) or
                len(set(relevant)) != len(relevant) or
                set(relevant)-row_ids):
            raise ValueError(f'{qid}: relevance IDs must exist in the index, without duplicates')
        if scope == 'synthetic':
            if obj.get('provenance') != 'synthetic':
                raise ValueError(f'{qid}: a synthetic corpus requires synthetic query labels')
        else:
            if obj.get('provenance') != 'expert_reviewed' or not obj.get('reviewed_by'):
                raise ValueError(f'{qid}: real queries require an explicit reviewer and provenance')
            if len(str(obj.get('rationale') or '').strip()) < 15:
                raise ValueError(f'{qid}: independent relevance rationale is missing')
        filters=obj.get('filters') or {}
        if not isinstance(filters,dict) or set(filters)-ALLOWED_FILTERS or any(not isinstance(v,str) or len(v)>150 for v in filters.values()):
            raise ValueError(f'{qid}: invalid legal filters')
        checked.append({'query_id':qid,'query':text.strip(),'relevant_ids':relevant,'filters':filters,
                        'provenance':obj['provenance']})
    return checked


def dcg(relevances: list[int]) -> float:
    return sum(v/math.log2(i+2) for i,v in enumerate(relevances))


def evaluate_retrieval(index, qrels: list[dict], *, k_values=METRICS_AT, model_dir=None, encoder=None) -> dict:
    ids={r['id'] for r in index.rows}
    qs=validate_qrels(qrels, ids, scope=index.scope)
    ks=tuple(sorted(set(k_values)))
    if not ks or any(type(k)!=int or not 1<=k<=30 for k in ks):
        raise ValueError('k must be between 1 and 30')
    observations=[]
    for q in qs:
        result=index.search(q['query'], top=max(ks), model_dir=model_dir, encoder=encoder, **q['filters'])
        ranked=[r['id'] for r in result['hits']]
        truth=set(q['relevant_ids'])
        metrics={}
        for k in ks:
            hits=[int(cid in truth) for cid in ranked[:k]]
            matched=sum(hits)
            first=next((i for i,c in enumerate(ranked[:k],1) if c in truth),None)
            best=dcg([1]*min(k,len(truth)))
            metrics[f'precision@{k}']=round(matched/k,6)
            metrics[f'recall@{k}']=round(matched/len(truth),6)
            metrics[f'hit@{k}']=int(matched>0)
            metrics[f'mrr@{k}']=round(1/first if first else 0,6)
            metrics[f'ndcg@{k}']=round(dcg(hits)/best if best else 0,6)
        observations.append({'query_id':q['query_id'], 'relevant_count':len(truth),
                             'returned_count':len(ranked), 'retrieved_ids':ranked,
                             'metrics':metrics, 'not_found':sorted(truth-set(ranked))})
    keys=next(iter(observations))['metrics']
    aggregate={k:round(sum(x['metrics'][k] for x in observations)/len(observations),6) for k in keys}
    canonical_data=[{'query_id':q['query_id'],'query':q['query'], 'relevant_ids':q['relevant_ids'],
                     'filters':q['filters']} for q in qs]
    return {'schema':'jurimetrics_retrieval_evaluation_v10_2','scope':index.scope,
            'backend':index.backend,'corpus_size':len(index.rows),'query_count':len(qs),
            'index_sha256':index.digest,
            'annotations_sha256':sha256(json.dumps(canonical_data,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
            'metrics_macro':aggregate,'queries':observations,
            'provenance':'SYNTHETIC DEMONSTRATION' if index.scope=='synthetic' else 'USER-ASSERTED EXPERT LABELS; NOT INDEPENDENTLY VERIFIED',
            'caution':'Technical retrieval metrics, not legal probability or proof of judicial misconduct. Query text omitted from report.'}
