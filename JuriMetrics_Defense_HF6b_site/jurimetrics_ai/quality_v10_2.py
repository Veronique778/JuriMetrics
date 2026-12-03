"""Offline, deterministic training-data triage. No model scores, no private text exports.

This module proposes WHAT to check next, never whether a legal case is similar.
The input rows are lightweight metadata prepared by the Django adapter; no access
or verification of the judicial registry is implied by this diagnostic.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json

VERSION = "10.2.0"
GAP_HINTS = {
    'source_verified': 'Звірити першоджерело з офіційним реєстром вручну',
    'full_text_verified': 'Звірити повний текст рішення',
    'facts_verified': 'Окремо перевірити фактичні обставини',
    'source_url': 'Перевірити точну HTTPS-адресу ЄДРСР та ID',
    'full_text_short': 'Знайти повний текст, а не анотацію',
    'facts_short': 'Виписати юридично значущі факти без результату',
    'facts_copied_from_full_text': 'Відокремити факти від повного рішення',
    'potential_outcome_leakage': 'Прибрати інформацію про результат із ознак схожості',
    'case_number': 'Уточнити номер провадження',
    'case_group': 'Встановити групу провадження за підтвердженим номером',
    'article': 'Звірити статтю закону',
    'part': 'Звірити частину статті',
    'statute': 'Звірити нормативний акт',
    'law_version': 'Встановити редакцію закону, застосовну до події',
    'stage': 'Визначити процесуальну стадію',
    'court': 'Звірити найменування суду',
    'date': 'Звірити дату судового рішення',
    'reviewer': 'Зафіксувати відповідального перевіряльника',
    'synthetic': 'Виключити вигадану справу з реального корпусу',
}
GAP_WEIGHTS = {'source_verified': 15, 'source_url': 15, 'full_text_verified': 12,
               'full_text_short': 11, 'facts_verified': 10, 'facts_short': 8,
               'law_version': 8, 'article': 7, 'part': 7, 'case_number': 6,
               'case_group': 6, 'stage': 6, 'potential_outcome_leakage': 7,
               'synthetic': 25}


def build_review_plan(records: list[dict], pairs: list[dict], *, limit: int = 25) -> dict:
    """Suggest which documents to verify first, not what labels to assign.

    Input record: id, gaps (list[str]), group (str, optional), is_synthetic (bool).
    Input pair: id, left, right, state (need_two|agreed|disputed...), training_ready.
    No raw full texts, human rationales or personal identifiers are in output.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
        raise ValueError('limit must be 1..500')
    ids = set()
    edges = defaultdict(set)
    states = Counter()
    pids = set()
    for pair in pairs:
        pid = str(pair.get('id', ''))
        left, right = str(pair.get('left', '')), str(pair.get('right', ''))
        if not pid or pid in pids or not left or not right or left == right:
            raise ValueError('invalid or duplicate pair')
        pids.add(pid)
        edges[left].add(pid)
        edges[right].add(pid)
        states[str(pair.get('state', 'unreviewed'))] += 1
    gaps_count = Counter()
    queue = []
    group_ids = set()
    ready_records = 0
    for row in records:
        cid = str(row.get('id', ''))
        if not cid or cid in ids:
            raise ValueError('invalid or duplicate record ID')
        ids.add(cid)
        raw_gaps = row.get('gaps', [])
        if not isinstance(raw_gaps, (list, tuple)) or not all(isinstance(g, str) for g in raw_gaps):
            raise ValueError('record gaps must be a list of strings')
        gaps = sorted(set(raw_gaps), key=lambda g: (-GAP_WEIGHTS.get(g, 3), g))
        gaps_count.update(gaps)
        group = str(row.get('group') or '').strip()
        if group: group_ids.add(group)
        is_synthetic = bool(row.get('is_synthetic', False))
        if is_synthetic and 'synthetic' not in gaps:
            gaps.append('synthetic')
            gaps_count['synthetic'] += 1
        if not gaps: ready_records += 1
        linked = len(edges[cid])
        if gaps:
            # Documents linked to more candidate pairs are often better review targets.
            # This is operational prioritization only, never a legal relevance score.
            importance = (min(linked, 30) * 4 +
                          sum(GAP_WEIGHTS.get(g, 3) for g in gaps[:20]))
            queue.append({'id': cid, 'candidate_pairs': linked,
                          'gap_count': len(gaps), 'priority_points': importance,
                          'gaps': gaps[:20], 'next_step': GAP_HINTS.get(gaps[0], 'Перевірити вихідні дані')})
    unknown = (set(edges.keys()) - ids)
    if unknown:
        raise ValueError('pair references unknown record IDs')
    queue.sort(key=lambda r: (-r['priority_points'], -r['candidate_pairs'], r['id']))
    return {
        'version': VERSION, 'dataset_kind': 'unverified_review_workflow',
        'record_count': len(records), 'candidate_pair_count': len(pairs),
        'ready_record_count': ready_records, 'group_count_with_identifiers': len(group_ids),
        'ready_pair_count': sum(bool(p.get('training_ready', False)) for p in pairs),
        'pair_states': dict(sorted(states.items())),
        'record_blockers': dict(gaps_count.most_common()),
        'queue_size': len(queue), 'queue': queue[:limit],
        'note': ('Операційна черга перевірки. Бали пріоритету не є впевненістю ШІ, '
                 'юридичним висновком або перевіркою автентичності рішення.'),
    }


def report_as_csv(report: dict) -> str:
    """CSV for local triage. Escapes spreadsheet formula injection in all cells."""
    import csv
    from io import StringIO
    f = StringIO()
    writer = csv.writer(f)
    writer.writerow(['case_id','priority_points','candidate_pairs','gap_count','blockers','next_step'])
    for row in report.get('queue', []):
        values = [row['id'], row['priority_points'], row['candidate_pairs'],
                  row['gap_count'], '; '.join(row['gaps']), row['next_step']]
        def safe(v):
            s=str(v)
            return "'"+s if s.lstrip().startswith(('=','+','-','@','\t','\r')) else s
        writer.writerow([safe(v) for v in values])
    return f.getvalue()
