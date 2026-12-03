"""JuriMetrics 23.0 — кластеризація оброблених рішень за мотивувальними частинами.

Метод: вектори TF основ слів мотивувальної частини (embeddings 'tf-reasoning', v22) × IDF корпусу, L2-нормування;
сферичний k-means (косинусна схожість), ініціалізація k-means++ з фіксованим зерном, 30 ітерацій; k обирається з 2…8
за середнім коефіцієнтом силуету (косинусна відстань) на підвибірці ≤ 1500 рішень. Для кожного кластера —
розмір, найхарактерніші основи слів (центроїд), розподіл результатів і видів судочинства. Кластер — це група за
мовною схожістю мотивування, а не правова категорія; інтерпретує дослідник.
"""
from __future__ import annotations

import json
import math
import random
import zlib
from collections import Counter


def _load(db, ids=None, limit: int = 5000):
    q = ("SELECT e.decision_id, e.vector, d.category, o.label AS outcome FROM embeddings e JOIN decisions d ON d.id=e.decision_id "
         "LEFT JOIN outcomes o ON o.decision_id=d.id WHERE e.model='tf-reasoning'")
    args: list = []
    if ids:
        q += f' AND e.decision_id IN ({",".join("?" * len(ids))})'
        args = list(ids)
    rows = db.rows(q + ' LIMIT ?', args + [limit])
    out = []
    for r in rows:
        try:
            out.append((r['decision_id'], json.loads(zlib.decompress(r['vector']).decode('utf-8')), r['category'], r['outcome']))
        except (zlib.error, ValueError):
            continue
    return out


def _norm(v: dict) -> dict:
    s = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {k: x / s for k, x in v.items()}


def _dot(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def _kmeans(vecs: list[dict], k: int, seed: int, iters: int = 30):
    rng = random.Random(seed)
    cents = [vecs[rng.randrange(len(vecs))]]
    while len(cents) < k:
        d = [1 - max(_dot(v, c) for c in cents) for v in vecs]
        tot = sum(max(0.0, x) ** 2 for x in d) or 1.0
        r, acc = rng.random() * tot, 0.0
        for v, x in zip(vecs, d):
            acc += max(0.0, x) ** 2
            if acc >= r:
                cents.append(v)
                break
        else:
            cents.append(vecs[rng.randrange(len(vecs))])
    assign = [0] * len(vecs)
    for _ in range(iters):
        new = [max(range(k), key=lambda j: _dot(v, cents[j])) for v in vecs]
        if new == assign and _ > 0:
            break
        assign = new
        for j in range(k):
            acc: Counter = Counter()
            for v, a in zip(vecs, assign):
                if a == j:
                    acc.update(v)
            if acc:
                top = dict(acc.most_common(400))
                cents[j] = _norm(top)
    return assign, cents


def silhouette(vecs, assign, k, sample: int = 400, seed: int = 23) -> float | None:
    idx = list(range(len(vecs)))
    rng = random.Random(seed)
    if len(idx) > sample:
        idx = rng.sample(idx, sample)
    s = []
    for i in idx:
        same = [1 - _dot(vecs[i], vecs[j]) for j in idx if j != i and assign[j] == assign[i]]
        if not same:
            continue
        a = sum(same) / len(same)
        b = min((sum(1 - _dot(vecs[i], vecs[j]) for j in idx if assign[j] == c) / max(1, sum(1 for j in idx if assign[j] == c))
                 for c in range(k) if c != assign[i] and any(assign[j] == c for j in idx)), default=None)
        if b is None:
            continue
        s.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return round(sum(s) / len(s), 4) if s else None


def run(db, *, ids=None, k: int | None = None, seed: int = 23, limit: int = 1500) -> dict:
    from jurimetrics_ai.legal22.similarity import compute_idf
    data = _load(db, ids, limit)
    if len(data) < 10:
        return {'status': f'замало оброблених текстів для кластеризації ({len(data)} < 10)', 'n': len(data)}
    idf = compute_idf(db)
    vecs = [_norm({t: tf * idf.get(t, 1.0) for t, tf in v.items()}) for _i, v, _c, _o in data]
    tried = []
    best = None
    for kk in ([k] if k else range(2, min(8, len(vecs) // 5) + 1)):
        assign, cents = _kmeans(vecs, kk, seed)
        sil = silhouette(vecs, assign, kk)
        tried.append({'k': kk, 'silhouette': sil})
        if best is None or (sil or -1) > (best[2] or -1):
            best = (kk, (assign, cents), sil)
    kk, (assign, cents), sil = best
    clusters = []
    for j in range(kk):
        mem = [d for d, a in zip(data, assign) if a == j]
        if not mem:
            continue
        clusters.append({'cluster': j + 1, 'n': len(mem), 'top_terms': [t for t, _w in sorted(cents[j].items(), key=lambda x: -x[1])[:12]],
                         'categories': dict(Counter(m[2] or 'невідомо' for m in mem).most_common()),
                         'outcomes': dict(Counter(m[3] or 'невідомо' for m in mem).most_common(6)),
                         'decision_ids': [m[0] for m in mem[:50]]})
    return {'n': len(data), 'k': kk, 'silhouette': sil, 'tried': tried, 'clusters': sorted(clusters, key=lambda c: -c['n']),
            'method': 'сферичний k-means на TF-IDF мотивувальних частин; k за силуетом', 'seed': seed,
            'note': 'кластер — група за мовною схожістю мотивування, не правова категорія; силует < 0,25 — структура слабка'}
