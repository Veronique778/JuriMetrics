"""Local, reproducible analysis of a selected corpus; no Java dependency.

Descriptive counts are separate from reviewed, independent scientific cohorts.
No outcome is used to establish factual similarity. No corruption inference.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import json
from types import SimpleNamespace
import unicodedata

from jurimetrics_ai.uncertainty_v12 import prepare, inspect_record, MIN_INDEPENDENT

VERSION = 'selected-cohorts-1.0.0'
UNKNOWN = {'', 'unknown', 'невідомо', 'невідомий', 'не встановлено', 'не визначено',
           'не встановлена', 'не визначена', 'none', 'null', 'n/a', '-'}


def _value(record, key, default=''):
    return str(getattr(record, key, default) or default).strip()


def _known(value):
    return unicodedata.normalize('NFKC', str(value or '')).casefold().strip() not in UNKNOWN


def snapshot_records(records):
    """Include actual analysis inputs, original evidence and provenance, never DB handles."""
    snapshots = []
    for row in records:
        source = getattr(row, 'source', None)
        linked = getattr(row, 'court_case', None)
        day = getattr(row, 'decision_date', None)
        snapshots.append({
            'pk': getattr(row, 'pk', None), 'case_number': _value(row, 'case_number'),
            'court_case_id': getattr(row, 'court_case_id', None),
            'case_verification_status': getattr(linked, 'verification_status', ''),
            'source_id': getattr(row, 'source_id', None),
            'source_name': getattr(source, 'name', ''),
            'source_synthetic': getattr(source, 'is_synthetic', None),
            'source_dataset_version': getattr(source, 'dataset_version', ''),
            'source_url': _value(row, 'source_url'),
            'source_identifier': _value(row, 'source_identifier'),
            'import_batch_id': getattr(row, 'import_batch_id', None),
            'fingerprint': _value(row, 'fingerprint'),
            'verification_status': _value(row, 'verification_status'),
            'article': _value(row, 'article'), 'article_part': _value(row, 'article_part'),
            'procedural_context': _value(row, 'procedural_context'),
            'decision_date': day.isoformat() if hasattr(day, 'isoformat') else day,
            'court_name': _value(row, 'court_name'), 'circumstances': _value(row, 'circumstances'),
            'full_text': _value(row, 'full_text'), 'outcome': _value(row, 'outcome'),
            'features': getattr(row, 'features', {}) or {},
        })
    return snapshots


def restore_records(snapshot):
    """Recompute from saved evidence even after the live corpus has changed."""
    from datetime import date
    records = []
    for item in snapshot:
        row = dict(item)
        row['source'] = (SimpleNamespace(is_synthetic=row['source_synthetic'], name=row['source_name'])
                         if row.get('source_synthetic') is not None else None)
        row['court_case'] = SimpleNamespace(verification_status=row.get('case_verification_status', ''))
        if row.get('decision_date'):
            row['decision_date'] = date.fromisoformat(row['decision_date'])
        records.append(SimpleNamespace(**row))
    return records


def snapshot_digest(snapshot, criteria):
    return sha256(json.dumps({'version': VERSION, 'snapshot': snapshot, 'criteria': criteria},
                             ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _eligible(record):
    if _value(record, 'verification_status') != 'verified':
        return False, 'Джерело ще не підтверджене'
    source = getattr(record, 'source', None)
    if source is None or getattr(source, 'is_synthetic', None) is not False:
        return False, 'Вигадані дані або записи без підтвердженого джерела'
    if not _known(_value(record, 'outcome')):
        return False, 'Результат рішення невідомий'
    if not _known(_value(record, 'article')) or not _known(_value(record, 'article_part')):
        return False, 'Немає статті або частини статті'
    if not getattr(record, 'decision_date', None):
        return False, 'Немає дати рішення'
    if not _known(_value(record, 'procedural_context')):
        return False, 'Не вказано стадію провадження'
    return True, ''


def _scientific_record(row):
    features = getattr(row, 'features', {}) or {}
    source = getattr(row, 'source', None)
    case = getattr(row, 'court_case', None)
    stage = features.get('procedural_stage', '')
    law = features.get('law_version', '')
    # Bare article numbers do not uniquely identify a law. Do not invent its code.
    statute = features.get('statute', '')
    if not statute:
        article = _value(row, 'article').casefold()
        if 'купап' in article: statute = 'КУпАП'
        elif 'кк' in article: statute = 'КК України'
    day = getattr(row, 'decision_date', None)
    return {
        'id': getattr(row, 'pk', None), 'fingerprint': _value(row, 'fingerprint'),
        'court_case_id': getattr(row, 'court_case_id', None),
        'case_verification_status': getattr(case, 'verification_status', ''),
        'source_synthetic': getattr(source, 'is_synthetic', None),
        'verification_status': _value(row, 'verification_status'),
        'source_url': _value(row, 'source_url'), 'full_text': _value(row, 'full_text'),
        'facts_reviewed': features.get('facts_reviewed'),
        'full_text_reviewed': features.get('full_text_reviewed'),
        'article': f'{statute} | {_value(row, "article")}' if _known(statute) else '',
        'article_part': _value(row, 'article_part'),
        'law_version': law if _known(law) else '', 'procedural_stage': stage,
        'facts_group': features.get('facts_group', '') if _known(features.get('facts_group')) else '',
        'outcome_category': features.get('outcome_category') if features.get('outcome_reviewed') is True else '',
        'decision_date': day.isoformat() if hasattr(day, 'isoformat') else day,
        'final_for_analysis': features.get('final_for_analysis'),
        # Calendar-year stratification is explicit, conservative and reproducible.
        'period': str(day.year) if hasattr(day, 'year') else '',
    }


def analyze_sample(records, *, minimum=MIN_INDEPENDENT):
    records = list(records)
    counters = Counter()
    by_case = defaultdict(list)
    for row in records:
        eligible, reason = _eligible(row)
        if not eligible:
            counters[reason] += 1
            continue
        linked_id = getattr(row, 'court_case_id', None)
        number = _value(row, 'case_number')
        key = ('linked', str(linked_id)) if linked_id else ('number', number)
        if not linked_id and not number:
            counters['Невідомий номер провадження'] += 1
            continue
        by_case[key].append(row)
    # Exclude every repeated proceeding, rather than select an arbitrary document.
    safe = []
    for rows in by_case.values():
        if len(rows) == 1: safe.extend(rows)
        else: counters['Кілька рішень одного провадження: оберіть підсумкове'] += len(rows)
    groups = defaultdict(list)
    for row in safe:
        features = getattr(row, 'features', {}) or {}
        day = row.decision_date
        key = (_value(row, 'article'), _value(row, 'article_part'),
               _value(row, 'procedural_context'), str(features.get('law_version') or 'Невідомо'),
               str(day.year))
        groups[key].append(row)
    summaries = []
    for (article, part, stage, law, period), rows in sorted(groups.items()):
        counts = Counter(_value(row, 'outcome') for row in rows)
        summaries.append({'article': article, 'part': part, 'stage': stage, 'law_version': law,
                          'period': period, 'count': len(rows), 'index': None,
                          'outcomes': [{'label': k, 'count': v, 'share': v/len(rows)}
                                       for k, v in counts.most_common()],
                          'warnings': ['Описові частоти; експертна зіставність перевіряється окремо.']})
    by_period = defaultdict(list)
    for row in records:
        scientific = _scientific_record(row)
        by_period[scientific.pop('period')].append(scientific)
    scientific_groups = []
    scientific_exclusions = Counter()
    for period, rows in sorted(by_period.items()):
        report = prepare(rows, mode='verified', minimum=minimum)
        scientific_exclusions.update(report['exclusion_reasons'])
        for group in report['groups']:
            group['period'] = period
            # IDs must distinguish temporal strata for saved results and UI.
            group['id'] = f'{period}:{group["id"]}'
            group['rare_outcome_candidates'] = []
            if group.get('index'):
                rare = {key for key, count in group['counts'].items() if count/group['n'] <= .1}
                valid_rows = [r for r in rows if not inspect_record(r, 'verified') and
                              all(str(r.get(k)).strip() == str(v).strip() for k, v in group['keys'].items())]
                independent_counts = Counter(str(r['court_case_id']) for r in valid_rows)
                group['rare_outcome_candidates'] = [
                    {'id': r['id'], 'outcome': r['outcome_category'],
                     'reason': 'Рідкісний результат (≤10% у цій вибірці); потрібна експертна перевірка.'}
                    for r in valid_rows if r.get('outcome_category') in rare and independent_counts[str(r['court_case_id'])] == 1 and
                    all(str(r.get(k)).strip() == str(v).strip() for k, v in group['keys'].items())]
            scientific_groups.append(group)
    return {'version': VERSION, 'input_count': len(records), 'eligible_count': len(safe),
            'excluded': dict(counters), 'groups': summaries,
            'scientific_groups': scientific_groups,
            'scientific_exclusions': dict(scientific_exclusions),
            'eligible_scientific_groups': sum(bool(g.get('index')) for g in scientific_groups),
            'notice': 'Індекс описує неоднорідність результатів лише всередині експертно розміченої '
                      'групи однієї редакції закону, стадії, фактичного типу та календарного року. '
                      'Він не вимірює корупцію та не прогнозує вирок.',
            'can_claim_inconsistency': False}
