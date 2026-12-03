"""Інструмент експертної розмітки пар справ (без показу результату — щоб мітка не залежала від нього).

Мітка «порівнянність»: 0 — непорівнянні, 1 — частково, 2 — порівнянні; додатково — схожість фактів,
доказів, процедури (0/1/2) і чи та сама норма. Пропозиції пар: з однієї статті, змішано
(дуже схожі / середні / випадкові), щоб не навчати модель лише на «легких» прикладах.
Старі 226 «кандидатів» v19 можна завантажити лише як ЧЕРГУ на розмітку — не як мітки.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from .corpus import DbCorpus
from .profile import CaseProfile
from .retrieval import HybridSearch
from .sections import segment
from .storage import Storage
from .understanding import PromptUnderstanding

_SEED_PLACEHOLDER = re.compile(r'потребу\w+\s+перевірки|потрібно\s+перевірити|не\s+підтверджено', re.I)


def outcome_blind_text(text: str, limit: int = 12000) -> str:
    """Текст для розмітника: без резолютивної частини і без речень-результатів."""
    seg = segment(text or '')
    keep = [s.text for s in seg.sentences if s.section != 'dispositive' and s.role != 'outcome']
    out = '\n'.join(keep)
    return out[:limit] + ('…' if len(out) > limit else '')


def propose_pairs(storage: Storage, indexer, *, user_id: int, n: int = 20, article: str = '', seed: int | None = None) -> list[dict]:
    rnd = random.Random(seed)
    labeled = {(a['case_a'], a['case_b']) for a in storage.annotations(user_id)}
    q = ("SELECT id, primary_article FROM ae_cases WHERE is_demo=0 AND text_len>=600 AND verification IN "
         "('source_linked','source_checked','expert_verified')" + (' AND primary_article=?' if article else ''))
    rows = storage.read().execute(q, (article,) if article else ()).fetchall()
    by_art: dict[str, list[int]] = {}
    for cid, art in rows:
        by_art.setdefault(art or '', []).append(cid)
    pool = [ids for ids in by_art.values() if len(ids) >= 2]
    if not pool:
        return []
    corpus = DbCorpus(storage, indexer)
    hs = HybridSearch()
    pu = PromptUnderstanding()
    out: list[dict] = []
    attempts = 0
    while len(out) < n and attempts < n * 20:
        attempts += 1
        ids = rnd.choice(pool)
        a = rnd.choice(ids)
        mode = rnd.choice(('close', 'medium', 'random'))
        if mode == 'random':
            b = rnd.choice(ids)
        else:
            row = storage.get_case(a, with_text=False)
            prof = CaseProfile.from_json(row['profile_json'])
            u = pu.analyze(prof.fact_text[:3000] or 'справа')
            u.desired_outcomes = []
            res = hs.search(u, corpus, limit=12, include_incompatible=True)
            cands = [h.case_id for h in res.hits if h.case_id != a]
            if not cands:
                continue
            b = cands[0] if mode == 'close' else cands[min(len(cands) - 1, rnd.randrange(3, 12))]
        if a == b:
            continue
        key = tuple(sorted((a, b)))
        if key in labeled or any(tuple(sorted((p['a'], p['b']))) == key for p in out):
            continue
        out.append({'a': key[0], 'b': key[1], 'mode': mode})
    return out


def pair_view(storage: Storage, a: int, b: int) -> dict:
    """Дані для вікна розмітки (без результатів)."""
    ra, rb = storage.get_case(a), storage.get_case(b)
    if not ra or not rb:
        raise ValueError('Справу не знайдено.')

    def side(r):
        prof = CaseProfile.from_json(r['profile_json'])
        return {'id': r['id'], 'case_number': r['case_number'], 'court': r['court'], 'date': r['decision_date'],
                'norm': prof.primary_norm, 'url': r['source_url'], 'verification': r['verification'],
                'text': outcome_blind_text(r['text'])}
    return {'a': side(ra), 'b': side(rb)}


def export_annotations(storage: Storage, path: str | Path, user_id: int | None = None) -> int:
    rows = storage.annotations(user_id)
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            ca, cb = storage.get_case(r['case_a'], with_text=False), storage.get_case(r['case_b'], with_text=False)
            fh.write(json.dumps({**r, 'doc_id_a': (ca or {}).get('doc_id'), 'doc_id_b': (cb or {}).get('doc_id'),
                                 'case_number_a': (ca or {}).get('case_number'), 'case_number_b': (cb or {}).get('case_number')},
                                ensure_ascii=False) + '\n')
    return len(rows)


def import_annotations(storage: Storage, path: str | Path, user_id: int) -> dict:
    """Імпорт розмітки (JSONL) за ID ЄДРСР або номером справи. Мітки додаються під поточним акаунтом."""
    done, missing = 0, 0
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)

        def resolve(doc_id, num):
            if doc_id:
                row = storage.lookup_doc_id(str(doc_id))
                if row:
                    return row['id']
            if num:
                rows = storage.lookup_case_number(num)
                if len(rows) == 1:
                    return rows[0]['id']
            return None
        a = resolve(r.get('doc_id_a'), r.get('case_number_a'))
        b = resolve(r.get('doc_id_b'), r.get('case_number_b'))
        if not a or not b or 'comparability' not in r:
            missing += 1
            continue
        storage.upsert_annotation(user_id, a, b, comparability=int(r['comparability']), facts=r.get('facts'),
                                  evidence=r.get('evidence'), procedure=r.get('procedure'), norm_same=r.get('norm_same'),
                                  note=str(r.get('note', ''))[:3000])
        done += 1
    return {'imported': done, 'unresolved': missing}


def import_seed_candidates(storage: Storage, indexer, seed_dir: str | Path, user_id: int = 0) -> dict:
    """Завантажити 100 записів v19 як метадані (без «фактів»-заглушок) і 226 пар як ЧЕРГУ розмітки (без міток)."""
    raise ValueError('Старі 100 кандидатів v19 не підтверджені джерелом; імпорт у робочий корпус заборонено.')
    seed_dir = Path(seed_dir)
    from .importer import LegalImporter
    records = []
    cases_file = seed_dir / 'cases.jsonl'
    if cases_file.is_file():
        for line in cases_file.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            facts = r.get('facts') or r.get('text') or ''
            if _SEED_PLACEHOLDER.search(facts):
                facts = ''
            records.append({'doc_id': r.get('case_id', ''), 'source_url': r.get('source_url', ''), 'article': r.get('article', ''),
                            'part': r.get('part', ''), 'code': 'КУпАП' if 'куп' in str(r.get('statute', '')).casefold() else '',
                            'decision_date': r.get('date', ''), 'court': r.get('court', ''), 'circumstances': facts,
                            'outcome': '' if _SEED_PLACEHOLDER.search(str(r.get('outcome', ''))) else r.get('outcome', '')})
    rep = LegalImporter(storage, indexer, user_id=user_id).import_records(
        records, source=str(cases_file), kind='seed_v19', source_kind='seed_candidates',
        notes='Кандидати v19: метадані з посиланнями на реєстр; повних текстів немає; НЕ перевірено; НЕ є навчальними мітками.')
    queue = []
    pairs_file = seed_dir / 'candidate_pairs_review.csv'
    if pairs_file.is_file():
        with pairs_file.open(encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                queue.append({'doc_a': r.get('left', ''), 'doc_b': r.get('right', ''), 'reason': r.get('selection_reason', '')})
    storage.set_meta('seed_pair_queue', json.dumps(queue, ensure_ascii=False))
    return {'import': rep.as_dict(), 'queued_pairs': len(queue),
            'note': 'Пари додано лише як чергу для експертної розмітки. Для навчання потрібні повні тексти і ваші мітки.'}


def seed_queue(storage: Storage) -> list[dict]:
    raw = storage.get_meta('seed_pair_queue', '[]')
    try:
        q = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out = []
    for item in q:
        a = storage.lookup_doc_id(item.get('doc_a', ''))
        b = storage.lookup_doc_id(item.get('doc_b', ''))
        out.append({**item, 'case_a': a['id'] if a else None, 'case_b': b['id'] if b else None,
                    'ready_for_labeling': bool(a and b and a['text_len'] >= 600 and b['text_len'] >= 600)})
    return out
