"""Offline demonstration using *unverified* metadata. No Django or network."""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'apps'))
from decisions.preliminary_search import rank_preliminary

SOURCE = ROOT / 'data/legal_ai_seed/cases.jsonl'
TEXT = (
    "15 вересня 2025 року о 22:40 водій автомобіля був зупинений працівниками поліції. "
    "У водія виявлено ознаки алкогольного сп'яніння: запах алкоголю, порушення координації. "
    "Водій відмовився проходити огляд на стан сп'яніння у встановленому порядку. "
    "Відмову зафіксовано на відеозаписі з нагрудної камери поліцейського."
)

def main():
    records = [json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines() if line.strip()]
    requests = {
        'long_description_without_date_filter': {'q':TEXT,'article':'130 КУпАП','article_part':'1'},
        'long_description_with_2026_filter': {'q':TEXT,'article':'130 КУпАП','article_part':'1','date_from':date(2026,9,16)},
        'short_description_without_date_filter': {'q':'відмова від огляду відео з нагрудної камери','article':'130'},
    }
    results={}
    for label, filters in requests.items():
        hits,summary=rank_preliminary(records, filters, limit=5)
        results[label]={'candidate_count':summary['matched_total'],
                        'preview_ids':[hit.record['case_id'] for hit in hits],
                        'first_preview_signals':[list(hit.matched_signals) for hit in hits]}
    report={
        'version':'8.0.0', 'dataset_type':'UNVERIFIED_PRELIMINARY_NOT_TRAINING_DATA',
        'dataset_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'source_record_count':len(records), 'results':results,
        'warning':'A lexical candidate is not a validated legal match; no legal outcomes predicted.',
    }
    (ROOT/'SEARCH_SMOKE_V8.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__ == '__main__': main()
