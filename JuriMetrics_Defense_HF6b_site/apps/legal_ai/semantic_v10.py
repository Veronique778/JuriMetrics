"""Thin, read-only Django adapter. No scraping, auto-verification, or implicit training."""
from pathlib import Path
import json
from django.conf import settings
from .models import LegalRecord
from jurimetrics_ai.retrieval_v10 import RetrievalIndex

INDEX_ROOT = Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'semantic_v10'
MODEL_DIR = (Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'models' / 'semantic_e5'
             if getattr(settings, 'JURIMETRICS_DESKTOP_MODE', False)
             else Path(settings.BASE_DIR) / 'models' / 'semantic_e5')


def scope_rows(scope):
    if scope=='synthetic':
        path=Path(settings.BASE_DIR)/'examples'/'v10'/'synthetic_cases.jsonl'
        if path.stat().st_size>100_000: raise ValueError('Oversized synthetic fixture')
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if scope not in ('verified','preliminary'):
        raise ValueError('Unknown corpus')
    # Read from the same database as the expert review interface, not an unrelated demo file.
    qs = LegalRecord.objects.filter(is_synthetic=False).order_by('case_id')
    out=[]
    for c in qs.iterator(chunk_size=500):
        verified=bool(c.source_verified and c.full_text_verified and c.facts_verified and c.safe_source_url)
        if scope=='verified' and not verified:continue
        if scope=='preliminary' and verified:continue
        out.append({'id':c.case_id,'facts':c.facts,'statute':c.statute,'article':c.article,
                    'part':c.part,'law_version':c.law_version,'stage':c.stage,
                    'group':c.case_group,'verified':verified,'synthetic':False})
    return out


def build_index(scope='preliminary',backend='lexical'):
    rows=scope_rows(scope)
    idx=RetrievalIndex.build(rows,scope=scope,backend=backend,
                             model_dir=MODEL_DIR if backend=='e5' else None)
    idx.save(INDEX_ROOT/scope)
    return {'scope':scope,'backend':backend,'indexed':len(idx.rows),
            'digest':idx.digest,'directory':str(INDEX_ROOT/scope)}


def semantic_search(query,scope='preliminary',**filters):
    rows=scope_rows(scope)
    ix=RetrievalIndex.load(INDEX_ROOT/scope,rows)
    result=ix.search(query,model_dir=MODEL_DIR if ix.backend=='e5' else None,**filters)
    # Render links only from validated source URLs (safe_source_url) of CURRENT database rows.
    ids=[hit['id'] for hit in result['hits']]
    records={c.case_id:c for c in LegalRecord.objects.filter(case_id__in=ids)}
    for hit in result['hits']:
        rec=records.get(hit['id'])
        hit['source_url']=rec.safe_source_url if rec and rec.source_verified else ''
    return result
