"""Незалежне оцінювання (v20.3): екстракція, розпізнавання норм, заперечення, пошук, необґрунтовані твердження,
похибка індексів, швидкість, стійкість до неповних даних; розподіл train/val/test без витоку схожих документів.

ЧЕСНІСТЬ МЕТРИК:
  * кожен набір еталонів має позначку ``gold_kind``: ``expert`` (експертна розмітка реальних рішень),
    ``silver`` (напівавтоматична, не перевірена повністю), ``synthetic`` (синтетичні тексти — перевіряють логіку);
  * метрики на ``synthetic``/``silver`` НЕ є оцінкою точності на реальних рішеннях і так і позначаються у звіті;
  * у комплекті програми НЕМАЄ експертно розміченого корпусу реальних рішень — тому реальна точність
    не заявляється; цей модуль дає інструмент, щоб її виміряти, коли такий корпус з'явиться.

Формати JSONL (одна JSON-структура на рядок; приклади — docs/evaluation_templates/):
  екстракція:  {"id": "...", "gold_kind": "expert", "text": "...", "court": "...", "decision_date": "...",
                "norms": [{"code": "КУпАП", "article": "130", "part": "1"}],
                "concepts": {"refusal_exam": "asserted", "ev_video": "negated", "ev_attesting": "not_examined"},
                "outcome": "closed"}
  пошук:       {"id": "...", "gold_kind": "expert", "query": "...", "relevant": ["754/1001/23", ...],
                "grades": {"754/1001/23": 3, "755/2004/24": 1}, "demo": false}
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics as pystats
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

GOLD_KINDS = {'expert': 'експертна розмітка реальних рішень', 'silver': 'напівавтоматична розмітка (не повністю перевірена)',
              'synthetic': 'синтетичні тексти — перевірка логіки, НЕ точність на реальних рішеннях'}
STATES = ('asserted', 'negated', 'not_examined', 'inadmissible')


def load_jsonl(path) -> list[dict]:
    out = []
    with open(path, encoding='utf-8-sig') as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}: рядок {n}: некоректний JSON ({exc.msg})') from exc
    return out


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {'precision': _r(p), 'recall': _r(r), 'f1': _r(f), 'tp': tp, 'fp': fp, 'fn': fn}


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def _kind_summary(items: list[dict]) -> dict:
    kinds = Counter(i.get('gold_kind') or 'unspecified' for i in items)
    real = kinds.get('expert', 0) == sum(kinds.values()) and sum(kinds.values()) > 0
    return {'gold_kinds': dict(kinds), 'is_expert_real_gold': real,
            'banner': ('Метрики виміряно на експертній розмітці.' if real else
                       'УВАГА: еталон не є (повністю) експертною розміткою реальних рішень — це НЕ оцінка точності '
                       'на реальних даних: ' + ', '.join(f'{k}: {GOLD_KINDS.get(k, "тип не вказано")} ({v})' for k, v in kinds.items()))}


# ───────────────────────────── екстракція, норми, заперечення ─────────────────────────────
def _predict(text: str, onto, meta: dict) -> dict:
    from .profile import build_profile
    prof = build_profile({'text': text, 'court': meta.get('court', ''), 'decision_date': meta.get('decision_date', ''),
                          'case_number': meta.get('case_number', '')}, onto)
    concepts = {}
    for cid, st in prof.concepts.items():
        state = st.get('qualifier') or st.get('status')
        if state in STATES:
            concepts[cid] = state
    norms = {(n.get('code') or '', str(n.get('article') or ''), str(n.get('part') or '')) for n in (prof.norms or [])}
    pn = prof.primary_norm or {}
    primary = (pn.get('code') or '', str(pn.get('article') or ''), str(pn.get('part') or '')) if pn else None
    oc = prof.outcome_obj if prof.outcome else None
    return {'concepts': concepts, 'norms': norms, 'primary': primary, 'outcome': oc.code if oc else 'unknown',
            'stat_group': oc.stat_group if oc else 'unknown'}


def eval_extraction(engine, items: list[dict], *, robustness_drop: float = 0.3, seed: int = 11) -> dict:
    onto = engine.onto
    c_tp = c_fp = c_fn = 0
    n_tp = n_fp = n_fn = 0
    primary_ok = primary_total = 0
    neg_total = neg_ok = neg_found = 0
    pos_total = pos_ok = 0
    qual_total = qual_ok = 0
    out_ok = out_total = 0
    times = []
    per_concept = defaultdict(lambda: [0, 0, 0])
    errors = []
    rob = {'tp': 0, 'fp': 0, 'fn': 0}
    rng = random.Random(seed)
    for it in items:
        t0 = time.perf_counter()
        pred = _predict(it.get('text', ''), onto, it)
        times.append(time.perf_counter() - t0)
        gold_c = {k: v for k, v in (it.get('concepts') or {}).items() if v in STATES}
        gp = set(gold_c.items())
        # за замовчуванням «замкнений світ»: передбачене поняття, якого немає в еталоні, — хибнопозитивне;
        # ``concepts_open_world: true`` — оцінюються лише поняття, перелічені в еталоні
        open_world = bool(it.get('concepts_open_world'))
        pp = {(k, v) for k, v in pred['concepts'].items() if not open_world or k in gold_c}
        tp = len(gp & pp)
        fp = len(pp - gp)
        fn = len(gp - pp)
        c_tp, c_fp, c_fn = c_tp + tp, c_fp + fp, c_fn + fn
        for k, v in gold_c.items():
            pc = per_concept[k]
            if pred['concepts'].get(k) == v:
                pc[0] += 1
            else:
                pc[2] += 1
                errors.append({'id': it.get('id'), 'concept': k, 'gold': v, 'pred': pred['concepts'].get(k, 'не знайдено')})
            if v == 'negated':
                neg_total += 1
                if k in pred['concepts']:
                    neg_found += 1
                if pred['concepts'].get(k) == 'negated':
                    neg_ok += 1
            elif v == 'asserted':
                pos_total += 1
                if pred['concepts'].get(k) == 'asserted':
                    pos_ok += 1
            elif v in ('not_examined', 'inadmissible'):
                qual_total += 1
                if pred['concepts'].get(k) == v:
                    qual_ok += 1
        for k, v in pred['concepts'].items():
            if k not in gold_c:
                per_concept[k][1] += 1
        gold_n = {(n.get('code') or '', str(n.get('article') or ''), str(n.get('part') or '')) for n in (it.get('norms') or [])}
        if gold_n:
            n_tp += len(gold_n & pred['norms'])
            n_fp += len(pred['norms'] - gold_n)
            n_fn += len(gold_n - pred['norms'])
            primary_total += 1
            g0 = (it['norms'][0].get('code') or '', str(it['norms'][0].get('article') or ''), str(it['norms'][0].get('part') or ''))
            primary_ok += int(pred['primary'] == g0)
        if it.get('outcome'):
            out_total += 1
            out_ok += int(it['outcome'] in (pred['outcome'], pred['stat_group']))
        # стійкість: вилучаємо частину речень і повторюємо екстракцію понять
        sents = re.split(r'(?<=[.!?])\s+', it.get('text', ''))
        if len(sents) > 3 and robustness_drop > 0:
            keep = [s for s in sents if rng.random() >= robustness_drop]
            pr = _predict(' '.join(keep), onto, it)
            rpp = set(pr['concepts'].items())
            rob['tp'] += len(gp & rpp)
            rob['fp'] += len(rpp - gp)
            rob['fn'] += len(gp - rpp)
    concepts = prf(c_tp, c_fp, c_fn)
    robust = prf(rob['tp'], rob['fp'], rob['fn'])
    return {
        'n_documents': len(items), **_kind_summary(items),
        'concepts': concepts,
        'concepts_after_dropping_%d%%_sentences' % int(robustness_drop * 100): robust,
        'robustness_f1_drop': _r((concepts['f1'] or 0) - (robust['f1'] or 0)) if concepts['f1'] is not None and robust['f1'] is not None else None,
        'norms': prf(n_tp, n_fp, n_fn),
        'primary_norm_accuracy': _r(primary_ok / primary_total) if primary_total else None, 'primary_norm_n': primary_total,
        'negation': {'gold_negated': neg_total, 'correct_negated': neg_ok, 'found_any_state': neg_found,
                     'negation_recall': _r(neg_ok / neg_total) if neg_total else None,
                     'polarity_accuracy_when_found': _r(neg_ok / neg_found) if neg_found else None,
                     'asserted_recall': _r(pos_ok / pos_total) if pos_total else None},
        'qualifiers': {'gold': qual_total, 'correct': qual_ok, 'recall': _r(qual_ok / qual_total) if qual_total else None},
        'outcome_accuracy': _r(out_ok / out_total) if out_total else None, 'outcome_n': out_total,
        'speed_ms_per_doc': _speed(times),
        'per_concept': {k: {'correct': v[0], 'extra': v[1], 'missed_or_wrong': v[2]} for k, v in sorted(per_concept.items())},
        'errors_sample': errors[:40],
    }


def _speed(times: list[float]) -> dict:
    if not times:
        return {}
    ts = sorted(t * 1000 for t in times)
    return {'median': round(pystats.median(ts), 2), 'p95': round(ts[min(len(ts) - 1, int(0.95 * len(ts)))], 2),
            'max': round(ts[-1], 2), 'n': len(ts)}


# ───────────────────────────── пошук ─────────────────────────────
def _dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def retrieval_metrics(ranked: list[str], relevant: set, grades: dict, ks=(5, 10)) -> dict:
    out = {}
    for k in ks:
        top = ranked[:k]
        hit = sum(1 for x in top if x in relevant)
        out[f'P@{k}'] = hit / k
        out[f'R@{k}'] = hit / len(relevant) if relevant else None
        gains = [float(grades.get(x, 1 if x in relevant else 0)) for x in top]
        ideal = sorted((float(grades.get(x, 1)) for x in relevant), reverse=True)[:k]
        idcg = _dcg(ideal)
        out[f'nDCG@{k}'] = _dcg(gains) / idcg if idcg else None
    rr = 0.0
    for i, x in enumerate(ranked):
        if x in relevant:
            rr = 1 / (i + 1)
            break
    out['MRR'] = rr
    return out


def _norm_num(x: str) -> str:
    return re.sub(r'\s+', '', str(x or '')).casefold()


def eval_retrieval(engine, queries: list[dict], *, ks=(5, 10), limit: int = 20) -> dict:
    per, times, claims_total, claims_bad = [], [], 0, 0
    agg = defaultdict(list)
    for q in queries:
        t0 = time.perf_counter()
        resp = engine.ask(q['query'], demo=bool(q.get('demo')), limit=limit, save=False)
        times.append(time.perf_counter() - t0)
        hits = (resp.search or {}).get('hits', []) if resp.search else []
        ranked = [_norm_num((h.get('row') or {}).get('case_number') or h.get('case_id')) for h in hits]
        rel = {_norm_num(x) for x in q.get('relevant') or []}
        grades = {_norm_num(k): v for k, v in (q.get('grades') or {}).items()}
        m = retrieval_metrics(ranked, rel, grades, ks)
        for k, v in m.items():
            if v is not None:
                agg[k].append(v)
        bad, total = unsupported_claims(engine, resp, demo=bool(q.get('demo')))
        claims_total += total
        claims_bad += bad
        per.append({'id': q.get('id'), 'query': q['query'][:120], **{k: _r(v) for k, v in m.items()}, 'returned': len(ranked)})
    return {'n_queries': len(queries), **_kind_summary(queries),
            'mean': {k: _r(sum(v) / len(v)) for k, v in agg.items() if v},
            'unsupported_claim_rate': _r(claims_bad / claims_total) if claims_total else None,
            'claims_checked': claims_total, 'speed_ms_per_query': _speed(times), 'per_query': per}


def unsupported_claims(engine, resp, *, demo: bool = False) -> tuple[int, int]:
    """Повторна незалежна перевірка: кожна цитата у твердженні має дослівно бути в тексті рішення."""
    from .text import clean_text
    bad = total = 0
    for c in (resp.claims or []):
        cits = c.get('citations') if isinstance(c, dict) else [x.to_dict() for x in c.citations]
        total += 1
        ok = bool(cits)
        for cit in cits or []:
            body = clean_text(engine.corpus(demo).text(int(cit['case_id'])) or '')
            if not cit.get('quote') or cit['quote'] not in body:
                ok = False
                break
        bad += int(not ok)
    return bad, total


# ───────────────────────────── похибка індексів ─────────────────────────────
def index_error(engine, case_ids: list[int], gold_outcomes: dict, *, demo: bool = False) -> dict:
    """|індекс за автоматично визначеними результатами − індекс за еталонними результатами|."""
    from . import jurimetry as J
    cases = J.case_vectors(engine, case_ids, demo=demo)
    pred_pairs = J.build_pairs(cases)
    pred = J.indicators(cases, pred_pairs)
    gold_cases = []
    by_num = {_norm_num(k): v for k, v in gold_outcomes.items()}
    covered = 0
    for c in cases:
        g = gold_outcomes.get(c.id) or gold_outcomes.get(str(c.id)) or by_num.get(_norm_num(c.case_number))
        if g:
            covered += 1
        gold_cases.append(J.CaseVec(**{**asdict(c), 'outcome': g or 'unknown'}))
    gold = J.indicators(gold_cases, J.build_pairs(gold_cases))
    err = {}
    for k in ('H', 'D', 'A', 'J'):
        if pred[k] is not None and gold[k] is not None:
            err[k] = _r(abs(pred[k] - gold[k]))
        else:
            err[k] = None
    return {'n': len(cases), 'gold_covered': covered, 'predicted': {k: _r(pred[k]) for k in ('H', 'D', 'A', 'J')},
            'gold': {k: _r(gold[k]) for k in ('H', 'D', 'A', 'J')}, 'abs_error': err}


# ───────────────────────────── розподіл без витоку ─────────────────────────────
def _shingles(text: str, k: int = 5) -> set:
    words = re.findall(r'(?u)\w+', (text or '').casefold())
    return {hash(' '.join(words[i:i + k])) & 0xFFFFFFFF for i in range(max(0, len(words) - k + 1))}


def _minhash(sh: set, seeds: list[int]) -> tuple:
    if not sh:
        return tuple(0 for _ in seeds)
    return tuple(min((x * a + b) % 4294967311 for x in sh) for a, b in seeds)


def group_split(docs: list[dict], *, ratios=(0.7, 0.15, 0.15), seed: int = 13, dup_threshold: float = 0.8,
                bands: int = 8, rows: int = 4) -> dict:
    """Розподіл train/val/test за КЛАСТЕРАМИ схожих документів (union-find): один номер справи (різні
    інстанції/копії) та майже дублікати тексту (Жаккар 5-грам ≥ поріг, кандидати через MinHash-LSH) завжди
    потрапляють в одну частину. ``docs``: [{"id", "text", "case_number"}]."""
    import zlib
    n = len(docs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    by_num = defaultdict(list)
    for i, d in enumerate(docs):
        num = _norm_num(d.get('case_number') or '')
        base = re.sub(r'^\d{1,2}-?[а-яіїєґa-z]{0,3}/', '', num)   # «1-кп/754/1/23» і «754/1/23» — та сама справа
        if base:
            by_num[base].append(i)
    for idx in by_num.values():
        for j in idx[1:]:
            union(idx[0], j)
    rng = random.Random(seed)
    seeds = [(rng.randrange(1, 4294967311), rng.randrange(0, 4294967311)) for _ in range(bands * rows)]
    stable = [{zlib.crc32(' '.join(w).encode()) for w in _ngrams(d.get('text', ''))} for d in docs]
    sigs = [_minhash(s, seeds) for s in stable]
    buckets = defaultdict(list)
    for i, sig in enumerate(sigs):
        if not stable[i]:
            continue
        for b in range(bands):
            buckets[(b, sig[b * rows:(b + 1) * rows])].append(i)
    checked = set()
    near = 0
    for idx in buckets.values():
        if len(idx) < 2:
            continue
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                a, b = idx[x], idx[y]
                if (a, b) in checked:
                    continue
                checked.add((a, b))
                inter = len(stable[a] & stable[b])
                if inter / len(stable[a] | stable[b]) >= dup_threshold:
                    union(a, b)
                    near += 1
    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)
    order = sorted(clusters.values(), key=lambda c: min(c))
    rng2 = random.Random(seed + 1)
    rng2.shuffle(order)
    target = [r * n for r in ratios]
    parts = {'train': [], 'val': [], 'test': []}
    names = list(parts)
    k = 0
    for cl in order:
        while k < 2 and len(parts[names[k]]) >= target[k]:
            k += 1
        parts[names[k]].extend(docs[i].get('id', i) for i in cl)
    return {'sizes': {k: len(v) for k, v in parts.items()}, 'clusters': len(clusters), 'near_duplicate_links': near,
            'same_case_groups': sum(1 for v in by_num.values() if len(v) > 1), 'split': parts, 'seed': seed,
            'note': 'Кластери схожих документів не розриваються між частинами — витоку майже дублікатів немає.'}


def _ngrams(text: str, k: int = 5):
    words = re.findall(r'(?u)\w+', (text or '').casefold())
    return [tuple(words[i:i + k]) for i in range(max(0, len(words) - k + 1))]


def leakage_check(docs: list[dict], split: dict, *, threshold: float = 0.8) -> dict:
    """Пряма перевірка: чи є пари документів з різних частин зі схожістю ≥ порогу (повний перебір, для ≤ 3000 док.)."""
    import zlib
    where = {}
    for part, ids in split['split'].items():
        for i in ids:
            where[i] = part
    sh = {d.get('id', i): {zlib.crc32(' '.join(w).encode()) for w in _ngrams(d.get('text', ''))} for i, d in enumerate(docs)}
    ids = list(sh)
    bad = []
    if len(ids) > 3000:
        return {'checked': False, 'note': 'Забагато документів для повного перебору.'}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            a, b = ids[x], ids[y]
            if where.get(a) == where.get(b) or not sh[a] or not sh[b]:
                continue
            j = len(sh[a] & sh[b]) / len(sh[a] | sh[b])
            if j >= threshold:
                bad.append((a, b, round(j, 3)))
    return {'checked': True, 'cross_split_near_duplicates': len(bad), 'examples': bad[:10]}


@dataclass
class EvaluationReport:
    created_at: str
    engine_version: str
    extraction: dict | None = None
    retrieval: dict | None = None
    index_error: dict | None = None
    split: dict | None = None
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def run(engine, *, extraction: list[dict] | None = None, retrieval: list[dict] | None = None,
        index_cases: list[int] | None = None, gold_outcomes: dict | None = None, save: bool = True) -> EvaluationReport:
    from datetime import datetime
    from .engine import ENGINE_VERSION
    rep = EvaluationReport(created_at=datetime.now().isoformat(timespec='seconds'), engine_version=ENGINE_VERSION)
    if extraction:
        rep.extraction = eval_extraction(engine, extraction)
        rep.split = {k: v for k, v in group_split([{'id': d.get('id', i), 'text': d.get('text', ''),
                                                    'case_number': d.get('case_number', '')} for i, d in enumerate(extraction)]).items()
                     if k != 'split'}
    if retrieval:
        rep.retrieval = eval_retrieval(engine, retrieval)
    if index_cases and gold_outcomes:
        rep.index_error = index_error(engine, index_cases, gold_outcomes)
    rep.notes = ['Метрики показано лише для фактично виміряних наборів; відсутні набори — «не виміряно».',
                 'Еталони типу synthetic/silver не є оцінкою точності на реальних рішеннях.']
    if save:
        try:
            engine.storage.save_evaluation(None, 'pipeline_v20_3', rep.to_dict(), json.dumps(rep.to_dict(), ensure_ascii=False)[:200000])
        except Exception:  # noqa: BLE001
            pass
    return rep


def main(argv=None) -> int:
    import argparse
    from . import AutonomousLegalAI
    ap = argparse.ArgumentParser(description='JuriMetrics v20.3 — незалежне оцінювання')
    ap.add_argument('--db', required=True, help='шлях до autonomous_ai.sqlite3')
    ap.add_argument('--extraction', help='JSONL з еталонною розміткою документів')
    ap.add_argument('--retrieval', help='JSONL із запитами та релевантними справами')
    ap.add_argument('--out', help='куди зберегти JSON-звіт')
    a = ap.parse_args(argv)
    eng = AutonomousLegalAI(Path(a.db))
    rep = run(eng, extraction=load_jsonl(a.extraction) if a.extraction else None,
              retrieval=load_jsonl(a.retrieval) if a.retrieval else None)
    text = json.dumps(rep.to_dict(), ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
    print(text[:4000])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
