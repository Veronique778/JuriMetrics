"""JuriMetrics 23.0 — навчання на розмічених парах і порівняння алгоритмів ранжування з BM25.

Розмітка (людина в циклі): для пари «рішення-запит A — рішення-кандидат B» дослідник ставить одну з міток
  дуже схожі (gain 2) · частково схожі (gain 1) · різні (gain 0) · недостатньо інформації (виключається з метрик,
  але рахується окремо — це ознака того, що тексту / даних замало для оцінки).
Мітки v22 (very / moderate / weak / incompatible) переносяться: very→дуже, moderate→частково, weak/incompatible→різні.

Алгоритми, що порівнюються на ОДНОМУ Й ТОМУ САМОМУ пулі розмічених кандидатів кожного запиту:
  BM25 (k1=1.2, b=0.75; IDF за корпусом оброблених текстів) — базова лінія;
  TF-IDF (косинус векторів основ слів);
  JM-S (модель схожості v22: норма, факти, докази, процедура, мотивування, із штрафами за суперечності);
  JM-LR — логістична регресія на ознаках [BM25, TF-IDF, компоненти S] (навчається лише на розмітці; крос-валідація
  з поділом за ЗАПИТАМИ, тобто пари одного рішення-запиту ніколи не потрапляють одночасно в навчання й перевірку).
Метрики (на запит, потім середнє з бутстреп-ДІ за запитами): P@5, P@10, Recall@5, Recall@10, MRR, nDCG@10, MAP.
Стабільність: стандартне відхилення метрик між повторами крос-валідації з різними зернами; парне порівняння з BM25 —
бутстреп різниці nDCG@10 (частка повторів, де різниця ≤ 0, як одностороннє p).
Обмеження: оцінюються лише розмічені кандидати (нерозмічені не вважаються ні релевантними, ні нерелевантними).
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter

from jurimetrics_ai.autonomous_engine.text import content_stems

from .lawbase import now

LABELS23 = {'very': 'дуже схожі', 'partial': 'частково схожі', 'different': 'різні', 'insufficient': 'недостатньо інформації'}
GAIN = {'very': 2, 'partial': 1, 'different': 0}
FROM_V22 = {'very': 'very', 'moderate': 'partial', 'weak': 'different', 'incompatible': 'different'}
TASK = 'similarity_pair'
SYSTEMS = ('BM25', 'TF-IDF', 'JM-S', 'JM-LR')


def add_label(db, owner_id: int, a: int, b: int, label: str, *, note: str = '', source: str = 'human') -> None:
    if label not in LABELS23:
        raise ValueError(f'мітка має бути одна з: {", ".join(LABELS23.values())}')
    if a == b:
        raise ValueError('рішення не порівнюється саме з собою')
    verified = db.scalar("SELECT count(*) FROM decisions WHERE id IN (?,?) AND data_level='official_metadata'", (a,b))
    if verified != 2 or source.casefold().find('synthetic') >= 0:
        raise ValueError('Розмітка можлива лише для двох офіційних рішень, не для синтетичних/legacy.')
    with db.write() as c:
        c.execute('INSERT INTO training_examples(owner_id, task, decision_id, input_text, label, group_key, source, created_at, note) '
                  'VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(owner_id, task, decision_id, group_key) DO UPDATE SET label=excluded.label, '
                  'note=excluded.note, created_at=excluded.created_at',
                  (owner_id, TASK, a, json.dumps({'a': a, 'b': b}), label, f'{a}:{b}', source, now(), note))


def labels(db, owner_id: int) -> list[tuple[int, int, str]]:
    out = []
    for r in db.rows("SELECT input_text, label FROM training_examples WHERE owner_id=? AND task=? "
                     "AND source NOT LIKE '%synthetic%'", (owner_id, TASK)):
        try:
            d = json.loads(r['input_text'])
            a, b = int(d['a']), int(d['b'])
            if db.scalar("SELECT count(*) FROM decisions WHERE id IN (?,?) AND data_level='official_metadata'", (a, b)) == 2:
                out.append((a, b, r['label']))
        except (ValueError, KeyError, TypeError):
            continue
    return out


def import_v22_pairs(db, owner_id: int) -> int:
    n = 0
    for r in db.rows("SELECT sp.a_id, sp.b_id, sp.label, sp.synthetic FROM similarity_pairs sp "
                     "JOIN decisions a ON a.id=sp.a_id AND a.data_level='official_metadata' "
                     "JOIN decisions b ON b.id=sp.b_id AND b.data_level='official_metadata' "
                     "WHERE sp.owner_id=? AND sp.synthetic=0", (owner_id,)):
        if r['label'] in FROM_V22:
            add_label(db, owner_id, r['a_id'], r['b_id'], FROM_V22[r['label']],
                      source='v22_synthetic' if r['synthetic'] else 'v22_human', note='перенесено з розмітки v22')
            n += 1
    return n


def candidates_for(corpus, a: int, *, k: int = 10, owner_id: int | None = None) -> list[dict]:
    """Кандидати для розмітки: найближчі за BM25 оброблені рішення того самого виду судочинства (без уже розмічених)."""
    db = corpus.db
    row = db.rows("SELECT category FROM decisions WHERE id=? AND data_level='official_metadata' AND has_text=1 "
                  "AND (text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t "
                  "WHERE t.decision_id=decisions.id AND t.status='verified'))", (a,))
    if not row:
        return []
    cat = row[0]['category']
    pool = [r['id'] for r in db.rows("SELECT id FROM decisions WHERE data_level='official_metadata' AND has_text=1 "
                                     "AND (text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t "
                                     "WHERE t.decision_id=decisions.id AND t.status='verified')) "
                                     "AND pipeline_state='done' AND id != ? "
                                     "AND (category IS ? OR ? IS NULL) ORDER BY id LIMIT 3000", (a, cat, cat))]
    done = {b for x, b, _ in labels(db, owner_id)} if owner_id else set()
    docs = _stems(db, [a] + pool)
    idf, avgdl = _idf(docs)
    q = docs.get(a, [])
    scored = sorted(((bm25(q, docs.get(b, []), idf, avgdl), b) for b in pool if b not in done), reverse=True)[:k]
    meta = {r['id']: r for r in db.rows(f'SELECT id, doc_id, cause_num, adjudication_date FROM decisions WHERE id IN '
                                        f'({",".join("?" * len(scored)) or "NULL"})', [b for _s, b in scored])}
    return [dict(meta.get(b, {}), id=b, bm25=round(s, 3)) for s, b in scored]


# ───────────────────────────── представлення текстів ─────────────────────────────
def _stems(db, ids: list[int]) -> dict[int, list[str]]:
    out = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        from jurimetrics_ai.juridata.core import verified_texts_db as verified_texts
        for did, text in verified_texts(db, part).items():
            if did not in out and text:
                out[did] = content_stems(text[:60000])
    return out


def _idf(docs: dict[int, list[str]]):
    df = Counter()
    for st in docs.values():
        df.update(set(st))
    n = len(docs) or 1
    idf = {t: math.log(1 + (n - k + 0.5) / (k + 0.5)) for t, k in df.items()}
    avgdl = sum(len(v) for v in docs.values()) / n if docs else 1.0
    return idf, avgdl or 1.0


def bm25(q: list[str], d: list[str], idf: dict, avgdl: float, k1: float = 1.2, b: float = 0.75) -> float:
    if not q or not d:
        return 0.0
    tf = Counter(d)
    L = len(d)
    s = 0.0
    for t in set(q):
        f = tf.get(t, 0)
        if f:
            s += idf.get(t, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avgdl))
    return s


def tfidf_cos(q: list[str], d: list[str], idf: dict) -> float:
    a, b = Counter(q), Counter(d)
    va = {t: (1 + math.log(c)) * idf.get(t, 0) for t, c in a.items()}
    vb = {t: (1 + math.log(c)) * idf.get(t, 0) for t, c in b.items()}
    num = sum(v * vb.get(t, 0) for t, v in va.items())
    den = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(sum(v * v for v in vb.values()))
    return num / den if den else 0.0


# ───────────────────────────── метрики ─────────────────────────────
def query_metrics(ranked_gains: list[int]) -> dict:
    rel = [1 if g >= 1 else 0 for g in ranked_gains]
    n_rel = sum(rel)
    out = {'n_judged': len(rel), 'n_relevant': n_rel}
    for k in (5, 10):
        out[f'P@{k}'] = sum(rel[:k]) / min(k, len(rel)) if rel else None
        out[f'Recall@{k}'] = sum(rel[:k]) / n_rel if n_rel else None
    first = next((i for i, r in enumerate(rel) if r), None)
    out['MRR'] = 1 / (first + 1) if first is not None else (0.0 if rel else None)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ranked_gains[:10]))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(ranked_gains, reverse=True)[:10]))
    out['nDCG@10'] = dcg / idcg if idcg else None
    hits, ap = 0, 0.0
    for i, r in enumerate(rel):
        if r:
            hits += 1
            ap += hits / (i + 1)
    out['MAP'] = ap / n_rel if n_rel else None
    return out


METRICS = ('P@5', 'P@10', 'Recall@5', 'Recall@10', 'MRR', 'nDCG@10', 'MAP')


def _mean_ci(vals: list[float], B: int = 500, seed: int = 23):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 5:
        return round(m, 4), None
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(B))
    return round(m, 4), [round(bs[int(0.025 * B)], 4), round(bs[int(0.975 * B) - 1], 4)]


# ───────────────────────────── логістична регресія ─────────────────────────────
def fit_logreg(X: list[list[float]], y: list[int], *, l2: float = 1.0, iters: int = 300, lr: float = 0.3):
    """Логістична регресія (градієнтний спуск, L2). Ознаки стандартизуються; повертає (ваги, зсув, середні, стд)."""
    n, d = len(X), len(X[0]) if X else 0
    mu = [sum(r[j] for r in X) / n for j in range(d)]
    sd = [math.sqrt(sum((r[j] - mu[j]) ** 2 for r in X) / n) or 1.0 for j in range(d)]
    Z = [[(r[j] - mu[j]) / sd[j] for j in range(d)] for r in X]
    w, b0 = [0.0] * d, 0.0
    for _ in range(iters):
        gw, gb = [0.0] * d, 0.0
        for z, t in zip(Z, y):
            p = 1 / (1 + math.exp(-max(-30, min(30, b0 + sum(wi * zi for wi, zi in zip(w, z))))))
            e = p - t
            gb += e
            for j in range(d):
                gw[j] += e * z[j]
        b0 -= lr * gb / n
        w = [wj - lr * (gw[j] / n + l2 * wj / n) for j, wj in enumerate(w)]
    return w, b0, mu, sd


def predict_logreg(model, x: list[float]) -> float:
    w, b0, mu, sd = model
    z = [(x[j] - mu[j]) / sd[j] for j in range(len(x))]
    return 1 / (1 + math.exp(-max(-30, min(30, b0 + sum(wi * zi for wi, zi in zip(w, z))))))


FEATURES = ('bm25', 'tfidf', 'S', 'N', 'F', 'E', 'P', 'R')


def evaluate(corpus, owner_id: int, *, folds: int = 5, repeats: int = 3, seed: int = 23) -> dict:
    """Порівняння BM25 / TF-IDF / JM-S / JM-LR на розмічених парах користувача."""
    from jurimetrics_ai.legal22.similarity import SimilarityModel, compute_idf, load_vectors
    db = corpus.db
    lab = labels(db, owner_id)
    insufficient = sum(1 for _a, _b, l in lab if l == 'insufficient')
    pairs = [(a, b, l) for a, b, l in lab if l in GAIN]
    by_q: dict[int, list[tuple[int, int]]] = {}
    for a, b, l in pairs:
        by_q.setdefault(a, []).append((b, GAIN[l]))
    by_q = {q: v for q, v in by_q.items() if len(v) >= 2 and any(g >= 1 for _b, g in v)}
    res = {'labels_total': len(lab), 'labels_insufficient': insufficient, 'pairs_used': sum(len(v) for v in by_q.values()),
           'queries': len(by_q), 'label_names': LABELS23, 'created_at': now()}
    if len(by_q) < 3:
        res['status'] = ('Замало розмітки для оцінювання: потрібно щонайменше 3 рішення-запити, кожне з ≥ 2 розміченими кандидатами '
                         'і хоча б одним «дуже / частково схожим».')
        return res
    ids = sorted({q for q in by_q} | {b for v in by_q.values() for b, _g in v})
    docs = _stems(db, ids)
    extra = [r['id'] for r in db.rows("SELECT id FROM decisions WHERE data_level='official_metadata' "
                                       "AND has_text=1 AND (text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t "
                                       "WHERE t.decision_id=decisions.id AND t.status='verified')) "
                                       "AND pipeline_state='done' ORDER BY id LIMIT 3000")]
    idf_docs = dict(docs)
    idf_docs.update(_stems(db, [i for i in extra if i not in docs][:2000]))
    idf, avgdl = _idf(idf_docs)
    vec = load_vectors(db, ids)
    model = SimilarityModel(onto=corpus.engine.onto, idf=compute_idf(db))
    feats: dict[tuple[int, int], list[float]] = {}
    for q, items in by_q.items():
        for b, _g in items:
            if q in vec and b in vec:
                r = model.compare(vec[q], vec[b])
                comp = r.components or {}
                S = r.S
            else:
                comp, S = {}, 0.0
            feats[(q, b)] = [bm25(docs.get(q, []), docs.get(b, []), idf, avgdl), tfidf_cos(docs.get(q, []), docs.get(b, []), idf),
                             S] + [float(comp.get(k) or 0.0) for k in ('N', 'F', 'E', 'P', 'R')]
    qs = sorted(by_q)
    per_sys: dict[str, dict[int, dict]] = {s: {} for s in SYSTEMS}
    reps: dict[str, list[dict]] = {s: [] for s in SYSTEMS}
    coef_runs = []
    for rep in range(repeats):
        rng = random.Random(seed + rep)
        order = qs[:]
        rng.shuffle(order)
        fold_of = {q: i % folds for i, q in enumerate(order)}
        run: dict[str, dict[int, dict]] = {s: {} for s in SYSTEMS}
        for f in range(min(folds, len(qs))):
            train = [(q, b, g) for q in qs if fold_of[q] != f for b, g in by_q[q]]
            X = [feats[(q, b)] for q, b, _g in train]
            y = [1 if g >= 1 else 0 for _q, _b, g in train]
            lr = fit_logreg(X, y) if X and 0 < sum(y) < len(y) else None
            if lr:
                coef_runs.append(lr[0])
            for q in (q for q in qs if fold_of[q] == f):
                items = by_q[q]
                for s, key in (('BM25', 0), ('TF-IDF', 1), ('JM-S', 2)):
                    ranked = sorted(items, key=lambda it: (-feats[(q, it[0])][key], it[0]))
                    run[s][q] = query_metrics([g for _b, g in ranked])
                ranked = sorted(items, key=lambda it: (-(predict_logreg(lr, feats[(q, it[0])]) if lr else feats[(q, it[0])][2]), it[0]))
                run['JM-LR'][q] = query_metrics([g for _b, g in ranked])
        for s in SYSTEMS:
            reps[s].append({m: (sum(v[m] for v in run[s].values() if v[m] is not None) /
                                max(1, sum(1 for v in run[s].values() if v[m] is not None))) for m in METRICS})
            if rep == 0:
                per_sys[s] = run[s]
    table = {}
    for s in SYSTEMS:
        row = {}
        for m in METRICS:
            mean, ci = _mean_ci([v[m] for v in per_sys[s].values()])
            vals = [r[m] for r in reps[s]]
            sd = math.sqrt(sum((x - sum(vals) / len(vals)) ** 2 for x in vals) / len(vals)) if len(vals) > 1 else 0.0
            row[m] = {'mean': mean, 'ci95': ci, 'sd_repeats': round(sd, 4)}
        table[s] = row
    comp = {}
    rng = random.Random(seed)
    for s in SYSTEMS[1:]:
        diffs = [per_sys[s][q]['nDCG@10'] - per_sys['BM25'][q]['nDCG@10'] for q in qs
                 if per_sys[s][q]['nDCG@10'] is not None and per_sys['BM25'][q]['nDCG@10'] is not None]
        if not diffs:
            continue
        boots = [sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(1000)]
        comp[s] = {'mean_diff_nDCG@10': round(sum(diffs) / len(diffs), 4),
                   'p_one_sided': round(sum(1 for x in boots if x <= 0) / len(boots), 4), 'n_queries': len(diffs),
                   'ci95': [round(sorted(boots)[25], 4), round(sorted(boots)[974], 4)]}
    if coef_runs:
        res['logreg_coefficients'] = {FEATURES[j]: round(sum(c[j] for c in coef_runs) / len(coef_runs), 4) for j in range(len(FEATURES))}
    res.update(metrics=table, vs_bm25=comp, folds=folds, repeats=repeats, seed=seed,
               protocol=('крос-валідація з поділом за рішеннями-запитами; метрики на однаковому пулі розмічених кандидатів; '
                         'релевантні — «дуже схожі» і «частково схожі»; «недостатньо інформації» виключено'),
               synthetic_share=_synthetic_share(db, ids))
    with db.write() as c:
        c.execute('INSERT INTO model_versions(owner_id, kind, version, params, metrics, method, active, created_at, note) '
                  'VALUES(?,?,?,?,?,?,?,?,?)', (owner_id, 'ranking_logreg', 'v23-' + now()[:19], json.dumps(
                      {'features': FEATURES, 'coef': res.get('logreg_coefficients')}, ensure_ascii=False),
                      json.dumps(table, ensure_ascii=False), 'logistic_regression_cv', 0, now(),
                      f'{len(qs)} запитів, {res["pairs_used"]} пар'))
    return res


def _synthetic_share(db, ids) -> float:
    if not ids:
        return 0.0
    k = int(db.scalar(f"SELECT count(*) FROM decisions WHERE data_level='synthetic' AND id IN ({','.join('?' * len(ids))})", ids) or 0)
    return round(k / len(ids), 4)


def report_text(res: dict) -> str:
    if res.get('status'):
        return res['status']
    lines = [f'Запитів: {res["queries"]}; пар: {res["pairs_used"]}; «недостатньо інформації»: {res["labels_insufficient"]}.',
             f'Протокол: {res["protocol"]}.']
    if res.get('synthetic_share'):
        lines.append(f'УВАГА: частка синтетичних рішень у розмітці — {res["synthetic_share"]:.0%}; це перевірка програми, '
                     'а не наукова оцінка на реальних даних.')
    lines.append('Система | ' + ' | '.join(METRICS))
    for s, row in res['metrics'].items():
        lines.append(s + ' | ' + ' | '.join('—' if row[m]['mean'] is None else f'{row[m]["mean"]:.3f}' for m in METRICS))
    for s, c in res.get('vs_bm25', {}).items():
        lines.append(f'{s} − BM25: ΔnDCG@10 = {c["mean_diff_nDCG@10"]:+.3f} (95% ДІ {c["ci95"][0]:+.3f}…{c["ci95"][1]:+.3f}; '
                     f'одностороннє p = {c["p_one_sided"]})')
    if res.get('logreg_coefficients'):
        lines.append('Коефіцієнти JM-LR (стандартизовані ознаки): ' +
                     ', '.join(f'{k}={v:+.2f}' for k, v in res['logreg_coefficients'].items()))
    return '\n'.join(lines)
