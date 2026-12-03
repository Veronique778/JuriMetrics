"""Навчання JM-PairNet лише на ПЕРЕВІРЕНИХ даних: експертна розмітка пар + рішення з першоджерел.

Чесні правила:
  * ДЕМО/синтетичні записи і нерозмічені кандидати не використовуються як істина;
  * поділ train/val/test — за групами (зв'язні компоненти графа пар + той самий номер справи),
    з перевіркою витоку (спільні справи, номери, ідентичні тексти між частинами);
  * порівняння з базовими методами (повнотекстовий, семантичний RI, правила понять) на тому самому тесті;
  * парний бутстреп для різниці AUC; «готовність» — лише якщо модель статистично краща за базові;
  * інакше модель зберігається як кандидат і НЕ використовується в пошуку (інші функції AI працюють без неї).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from .nn import PairNet, make_sample
from .ontology import Ontology
from .profile import CaseProfile
from .storage import Storage
from .text import content_stems

TRAINABLE_LEVELS = ('source_linked', 'source_checked', 'expert_verified')
READINESS = {
    'min_pairs': 300, 'min_cases': 100, 'min_test_pairs': 40, 'min_test_per_class': 10,
    'min_test_auc': 0.75, 'require_beats_baseline': True,
}


# ───────────────────────────── метрики ─────────────────────────────
def roc_auc(y: list[float], s: list[float]) -> float:
    pos = [sc for yy, sc in zip(y, s) if yy >= 0.5]
    neg = [sc for yy, sc in zip(y, s) if yy < 0.5]
    if not pos or not neg:
        return float('nan')
    ranked = sorted(((sc, i) for i, sc in enumerate(s)))
    ranks = [0.0] * len(s)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[ranked[k][1]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, yy in zip(ranks, y) if yy >= 0.5)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def average_precision(y, s) -> float:
    pairs = sorted(zip(s, y), key=lambda t: -t[0])
    tp, ap, npos = 0, 0.0, sum(1 for v in y if v >= 0.5)
    if not npos:
        return float('nan')
    for i, (_, yy) in enumerate(pairs, start=1):
        if yy >= 0.5:
            tp += 1
            ap += tp / i
    return ap / npos


def best_threshold(y, s) -> float:
    cands = sorted(set(round(v, 4) for v in s))
    best = (-1.0, 0.5)
    for t in cands:
        f = f1(y, s, t)
        if f > best[0]:
            best = (f, t)
    return best[1]


def f1(y, s, t) -> float:
    tp = sum(1 for yy, sc in zip(y, s) if sc >= t and yy >= 0.5)
    fp = sum(1 for yy, sc in zip(y, s) if sc >= t and yy < 0.5)
    fn = sum(1 for yy, sc in zip(y, s) if sc < t and yy >= 0.5)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def brier(y, p) -> float:
    return sum((pp - yy) ** 2 for yy, pp in zip(y, p)) / len(y) if y else float('nan')


def bootstrap_auc_diff(y, s_model, s_base, groups, n: int = 1000, seed: int = 11) -> tuple[float, float, float]:
    """Парний груповий бутстреп різниці AUC (модель − базовий). Повертає (різниця, нижня, верхня) 95%."""
    rnd = random.Random(seed)
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    keys = list(by_g)
    diffs = []
    for _ in range(n):
        idx = [i for _k in range(len(keys)) for i in by_g[keys[rnd.randrange(len(keys))]]]
        yy = [y[i] for i in idx]
        a = roc_auc(yy, [s_model[i] for i in idx])
        b = roc_auc(yy, [s_base[i] for i in idx])
        if not (math.isnan(a) or math.isnan(b)):
            diffs.append(a - b)
    if not diffs:
        return float('nan'), float('nan'), float('nan')
    diffs.sort()
    return (sum(diffs) / len(diffs), diffs[int(0.025 * len(diffs))], diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))])


def cohen_kappa(a: list[int], b: list[int]) -> float:
    if not a:
        return float('nan')
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# ───────────────────────────── дані ─────────────────────────────
@dataclass
class Dataset:
    pairs: list[dict]
    profiles: dict[int, CaseProfile]
    rows: dict[int, dict]
    excluded: Counter = field(default_factory=Counter)
    agreement: dict = field(default_factory=dict)


def collect_dataset(storage: Storage) -> Dataset:
    anns = storage.annotations()
    by_pair: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for a in anns:
        by_pair[(a['case_a'], a['case_b'])].append(a)
    ids = {i for p in by_pair for i in p}
    rows = storage.get_cases(ids, with_text=False)
    excluded = Counter()
    pairs, profiles = [], {}
    kappa_a, kappa_b = [], []
    for (ca, cb), labs in by_pair.items():
        ra, rb = rows.get(ca), rows.get(cb)
        if not ra or not rb:
            excluded['справу видалено'] += 1
            continue
        if ra['is_demo'] or rb['is_demo']:
            excluded['ДЕМО / синтетичні записи'] += 1
            continue
        if ra['verification'] not in TRAINABLE_LEVELS or rb['verification'] not in TRAINABLE_LEVELS:
            excluded['справа без підтвердженого джерела'] += 1
            continue
        if ra['text_len'] < 600 or rb['text_len'] < 600:
            excluded['немає повного тексту'] += 1
            continue
        if len(labs) >= 2:
            kappa_a.append(labs[0]['comparability'])
            kappa_b.append(labs[1]['comparability'])
        mean = sum(l['comparability'] for l in labs) / len(labs)
        y = 1.0 if mean >= 1.5 else (0.0 if mean < 0.5 else 0.5)
        pairs.append({'a': ca, 'b': cb, 'y': y, 'n_annotators': len(labs)})
        for cid, r in ((ca, ra), (cb, rb)):
            if cid not in profiles:
                profiles[cid] = CaseProfile.from_json(r['profile_json'] or '{}')
    agreement = {'pairs_with_2plus_annotators': len(kappa_a)}
    if kappa_a:
        agreement['cohen_kappa'] = round(cohen_kappa(kappa_a, kappa_b), 3)
    return Dataset(pairs, profiles, rows, excluded, agreement)


def group_split(ds: Dataset, seed: int = 42, val_share: float = 0.15, test_share: float = 0.2):
    """Поділ за СПРАВАМИ (не за парами): кожна група справ (той самий номер справи або ідентичний текст)
    потрапляє лише в одну частину; пара лишається, якщо обидві справи в одній частині, інакше відкидається."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    cases = sorted({c for p in ds.pairs for c in (p['a'], p['b'])})
    for cid in cases:
        find(('c', cid))
        r = ds.rows.get(cid, {})
        if r.get('case_number_norm'):
            union(('c', cid), ('n', r['case_number_norm']))
        if r.get('text_sha'):
            union(('c', cid), ('t', r['text_sha']))
    groups: dict = defaultdict(list)
    for cid in cases:
        groups[find(('c', cid))].append(cid)
    keys = sorted(groups, key=repr)
    random.Random(seed).shuffle(keys)
    assign: dict[int, str] = {}
    counts = {'test': 0, 'val': 0, 'train': 0}
    total = len(cases)
    for k in keys:
        part = 'test' if counts['test'] < test_share * total else ('val' if counts['val'] < val_share * total else 'train')
        for cid in groups[k]:
            assign[cid] = part
        counts[part] += len(groups[k])
    gid = {cid: hashlib.sha1(repr(find(('c', cid))).encode()).hexdigest()[:10] for cid in cases}
    split = {'train': [], 'val': [], 'test': []}
    dropped = 0
    for p in ds.pairs:
        pa, pb = assign[p['a']], assign[p['b']]
        if pa != pb:
            dropped += 1
            continue
        p['group'] = gid[p['a']]
        split[pa].append(p)
    split['_dropped_cross'] = dropped
    return split, len(groups)


def leakage_report(split: dict, rows: dict) -> dict:
    def cases(part):
        return {c for p in split[part] for c in (p['a'], p['b'])}
    rep = {}
    for x, y in (('train', 'test'), ('train', 'val'), ('val', 'test')):
        if x not in split or y not in split:
            continue
        cx, cy = cases(x), cases(y)
        nums_x = {rows[c].get('case_number_norm') for c in cx if rows[c].get('case_number_norm')}
        nums_y = {rows[c].get('case_number_norm') for c in cy if rows[c].get('case_number_norm')}
        sha_x = {rows[c].get('text_sha') for c in cx if rows[c].get('text_sha')}
        sha_y = {rows[c].get('text_sha') for c in cy if rows[c].get('text_sha')}
        rep[f'{x}-{y}'] = {'shared_cases': len(cx & cy), 'shared_case_numbers': len(nums_x & nums_y), 'shared_texts': len(sha_x & sha_y)}
    rep['clean'] = all(v['shared_cases'] == 0 and v['shared_case_numbers'] == 0 and v['shared_texts'] == 0
                       for k, v in rep.items() if isinstance(v, dict))
    return rep


# ───────────────────────────── базові методи ─────────────────────────────
def _cos(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def baseline_scores(ds: Dataset, pairs: list[dict], onto: Ontology, sem_lookup=None) -> dict[str, list[float]]:
    bags = {cid: Counter(content_stems(p.fact_text[:30000])) for cid, p in ds.profiles.items()}
    out = {'fulltext': [], 'concepts': []}
    if sem_lookup:
        out['semantic'] = []
    for p in pairs:
        pa, pb = ds.profiles[p['a']], ds.profiles[p['b']]
        out['fulltext'].append(_cos(bags[p['a']], bags[p['b']]))
        va, vb = pa.concept_vector(), pb.concept_vector()
        keys = set(va) & set(vb)
        agree = sum(onto.weight(k) for k in keys if va[k] == vb[k])
        dis = sum(onto.weight(k) for k in keys if va[k] != vb[k])
        same_art = 1.0 if (pa.primary_norm or {}).get('article') and (pa.primary_norm or {}).get('article') == (pb.primary_norm or {}).get('article') else 0.0
        out['concepts'].append((agree - dis) / (agree + dis + 1) * 0.8 + 0.2 * same_art)
        if sem_lookup:
            out['semantic'].append(sem_lookup(p['a'], p['b']))
    return out


def evaluate_scores(y, s, threshold=None) -> dict:
    t = threshold if threshold is not None else best_threshold(y, s)
    return {'auc': round(roc_auc(y, s), 4), 'ap': round(average_precision(y, s), 4), 'f1': round(f1(y, s, t), 4),
            'threshold': round(t, 4), 'brier': round(brier(y, [min(1, max(0, v)) for v in s]), 4)}


# ───────────────────────────── повний цикл ─────────────────────────────
def train_and_evaluate(storage: Storage, onto: Ontology | None = None, *, user_id: int = 0, sem_lookup=None,
                       epochs: int = 40, progress=None, readiness: dict | None = None) -> dict:
    onto = onto or Ontology.default()
    rd = dict(READINESS, **(readiness or {}))
    ds = collect_dataset(storage)
    report: dict = {'created_at': datetime.now().isoformat(timespec='seconds'), 'pairs_usable': len(ds.pairs),
                    'pairs_excluded': dict(ds.excluded), 'agreement': ds.agreement, 'readiness_rules': rd}
    cases = {c for p in ds.pairs for c in (p['a'], p['b'])}
    report['cases'] = len(cases)
    reasons = []
    if len(ds.pairs) < 20 or len({p['y'] for p in ds.pairs} & {0.0, 1.0}) < 2:
        report.update({'ready': False, 'trained': False,
                       'reasons': [f'Замало перевірених розмічених пар обох класів ({len(ds.pairs)}). '
                                   'Навчену модель не створено — інші функції AI працюють без неї.']})
        storage.save_evaluation(None, 'training_attempt', report, 'insufficient data')
        return report
    split, n_groups = group_split(ds)
    dropped = split.pop('_dropped_cross', 0)
    leak = leakage_report(split, ds.rows)
    report.update({'groups': n_groups, 'split_sizes': {k: len(v) for k, v in split.items()}, 'pairs_dropped_cross_split': dropped,
                   'leakage': leak})
    if not leak['clean']:
        reasons.append('Виявлено витік між частинами вибірки — модель не може вважатися готовою.')
    if not split['train'] or not split['test']:
        report.update({'ready': False, 'trained': False,
                       'reasons': ['Неможливо виділити незалежні навчальну і тестову частини (замало різних справ). '
                                   'Розмітьте пари для більшої кількості різних справ.']})
        storage.save_evaluation(None, 'training_attempt', report, 'split impossible')
        return report

    def samples(part):
        return [make_sample(ds.profiles[p['a']], ds.profiles[p['b']], onto, p['y'],
                            sem=sem_lookup(p['a'], p['b']) if sem_lookup else None, group=p['group'], key=f'{p["a"]}-{p["b"]}')
                for p in split[part]]

    tr, va, te = samples('train'), samples('val'), samples('test')
    if progress:
        progress(f'Навчання JM-PairNet: train {len(tr)}, val {len(va)}, test {len(te)} пар')
    net = PairNet()
    fit = net.fit(tr, va or tr[: max(1, len(tr) // 5)], epochs=epochs, progress=progress)
    report['fit'] = fit
    yt = [s.y for s in te]
    if not te or len({1.0 if v >= 0.5 else 0.0 for v in yt}) < 2:
        reasons.append('У тестовій частині немає обох класів — оцінка неможлива.')
        test_metrics = {}
    else:
        yv = [s.y for s in va] if va else [s.y for s in tr]
        sv = [net.predict(s) for s in (va or tr)]
        thr = best_threshold(yv, sv)
        st = [net.predict(s) for s in te]
        test_metrics = {'model': evaluate_scores(yt, st, thr)}
        base = baseline_scores(ds, split['test'], onto, sem_lookup)
        base_val = baseline_scores(ds, split['val'] or split['train'], onto, sem_lookup)
        for name, scores in base.items():
            bthr = best_threshold([p['y'] for p in (split['val'] or split['train'])], base_val[name])
            test_metrics[name] = evaluate_scores(yt, scores, bthr)
        best_base = max(base, key=lambda n: (test_metrics[n]['auc'] if not math.isnan(test_metrics[n]['auc']) else -1))
        d, lo, hi = bootstrap_auc_diff(yt, st, base[best_base], [s.group for s in te])
        test_metrics['vs_best_baseline'] = {'baseline': best_base, 'auc_diff': round(d, 4), 'ci95': [round(lo, 4), round(hi, 4)]}
        pos = sum(1 for v in yt if v >= 0.5)
        if len(ds.pairs) < rd['min_pairs']:
            reasons.append(f'Розмічених перевірених пар {len(ds.pairs)} < {rd["min_pairs"]}.')
        if len(cases) < rd['min_cases']:
            reasons.append(f'Різних справ {len(cases)} < {rd["min_cases"]}.')
        if len(te) < rd['min_test_pairs'] or min(pos, len(te) - pos) < rd['min_test_per_class']:
            reasons.append(f'Тестова вибірка замала ({len(te)} пар; позитивних {pos}).')
        if not (test_metrics['model']['auc'] >= rd['min_test_auc']):
            reasons.append(f'AUC моделі на тесті {test_metrics["model"]["auc"]} < {rd["min_test_auc"]}.')
        if rd['require_beats_baseline'] and not (lo > 0):
            reasons.append(f'Модель статистично не краща за базовий метод «{best_base}» (95% ДІ різниці AUC: {lo:.3f}…{hi:.3f}).')
        if not ds.agreement.get('pairs_with_2plus_annotators'):
            report.setdefault('warnings', []).append('Немає пар із двома незалежними анотаторами — міжанотаторську згоду не оцінено.')
    report['test'] = test_metrics
    report['ready'] = not reasons
    report['reasons'] = reasons or ['Усі критерії готовності виконано.']
    report['trained'] = True
    net.meta = {'trained_at': report['created_at'], 'pairs': len(ds.pairs), 'outcome_blind': True}
    version = datetime.now().strftime('%Y%m%d-%H%M%S')
    snapshot = hashlib.sha256(json.dumps(sorted((p['a'], p['b'], p['y']) for p in ds.pairs)).encode()).hexdigest()[:16]
    model_id = storage.save_model(name='JM-PairNet', version=version, user_id=user_id, weights=net.to_dict(),
                                  metrics=report, data={'snapshot': snapshot, 'split_sizes': report['split_sizes']},
                                  status='candidate' if report['ready'] else 'rejected',
                                  notes='; '.join(reasons)[:2000])
    storage.save_evaluation(model_id, 'test', report, json.dumps(test_metrics, ensure_ascii=False))
    report['model_id'] = model_id
    report['version'] = version
    return report
