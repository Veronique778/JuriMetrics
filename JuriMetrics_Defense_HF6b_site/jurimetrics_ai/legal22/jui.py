"""JuriMetrics 22.0 — наукове ядро: кількісний аналіз правової невизначеності та індекс JUI.

Формули (документовано в docs/v22/ALGORITHMS_V22.md):

  Вибірка G — рішення, що відповідають фільтрам; результати — групи модуля категорії (свої в кожній категорії).
  Невідомі результати (unknown) і проміжні ухвали ВИКЛЮЧАЮТЬСЯ зі знаменника; їх частка показується окремо.

  1) Ентропія результатів:  H = −Σ p_k ln p_k / ln K,  K — кількість груп результатів категорії (нормована, 0…1);
     поправка Міллера — Медова H_MM = (H·ln K + (m−1)/(2n)) / ln K;  95 % ДІ — бутстреп (B=400, фіксоване зерно).
  2) Неоднорідність між судами: таблиця суди × групи (лише суди з n ≥ n_min); χ² Пірсона, df=(r−1)(c−1), p — через
     регуляризовану гамма-функцію; V Крамера з поправкою Бергсми (2013) Ṽ ∈ [0,1]. Окремо — частка основного результату
     в кожному суді з ДІ Вілсона й стандартизованим залишком; |z| ≥ 3 → «статистична аномалія» (НЕ доказ порушень).
  3) Суперечливі правові позиції: частка пар дуже схожих рішень (S ≥ τ, повнота ≥ c) з протилежними групами
     результатів (напр. обвинувачення підтримано ↔ не підтримано; позов задоволено ↔ відмовлено), ДІ Вілсона.
  4) Вплив нормативних змін: розподіл результатів до/після межі редакції — χ²; різниця часток основного результату
     з ДІ Ньюкомба; ефект — h Коена.
  5) Невизначеність через неповноту даних: U = частка невідомих результатів; окремо — без тексту, без дати, без суду.

  JUI (правова неоднорідність, експериментальний композит) = середнє доступних нормованих компонентів {H_MM, Ṽ, C}.
  U (неповнота даних) показується ОКРЕМО і не додається до JUI: це невизначеність вимірювання, а не практики.
  Якщо n_known < 30 — компонент не обчислюється («недостатньо даних»), а не дорівнює 0.
  Статистична аномалія не доводить корупцію чи порушення — лише підстава для експертного дослідження.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from jurimetrics_ai.autonomous_engine.statistics import holm, wilson

from . import categories as cats
from .search import Filters, build_where

JUI_VERSION = 'jui-22.0.1'
MIN_N = 30
OPPOSITE = {('accusation_upheld', 'accusation_not_upheld'), ('claim_granted', 'claim_refused'),
            ('appeal_upheld', 'appeal_overturned')}
DISCLAIMER = ('Статистична аномалія не доводить корупцію чи порушення закону. Вона може бути лише підставою для подальшого '
              'експертного дослідження з урахуванням фактичних обставин справ.')


# ───────────────────────────── базові статистичні функції ─────────────────────────────
def _gammainc_upper_reg(s: float, x: float) -> float:
    """Q(s, x) — регуляризована верхня неповна гамма-функція (ряд / ланцюговий дріб, Numerical Recipes)."""
    if x <= 0:
        return 1.0
    if x < s + 1:
        term = total = 1.0 / s
        a = s
        for _ in range(500):
            a += 1
            term *= x / a
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return max(0.0, 1.0 - total * math.exp(-x + s * math.log(x) - math.lgamma(s)))
    b = x + 1 - s
    c = 1 / 1e-300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - s)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, math.exp(-x + s * math.log(x) - math.lgamma(s)) * h)


def chi2_sf(x: float, df: int) -> float:
    if df <= 0:
        return 1.0
    return _gammainc_upper_reg(df / 2.0, x / 2.0)


def entropy(counts: dict, K: int) -> float | None:
    n = sum(counts.values())
    if n == 0 or K < 2:
        return None
    h = -sum((c / n) * math.log(c / n) for c in counts.values() if c)
    return h / math.log(K)


def entropy_mm(counts: dict, K: int) -> float | None:
    n = sum(counts.values())
    if n == 0 or K < 2:
        return None
    m = sum(1 for c in counts.values() if c)
    h = -sum((c / n) * math.log(c / n) for c in counts.values() if c) + (m - 1) / (2 * n)
    return min(1.0, h / math.log(K))


def bootstrap_ci(values: list, stat, B: int = 400, seed: int = 22, alpha: float = 0.05):
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    res = []
    for _ in range(B):
        s = stat([values[rng.randrange(n)] for _ in range(n)])
        if s is not None:
            res.append(s)
    if not res:
        return None
    res.sort()
    lo = res[int(alpha / 2 * len(res))]
    hi = res[min(len(res) - 1, int((1 - alpha / 2) * len(res)))]
    return round(lo, 4), round(hi, 4)


def chi2_table(table: list[list[int]]) -> dict:
    rows = [r for r in table if sum(r)]
    if len(rows) < 2:
        return {'chi2': None, 'df': None, 'p_value': None, 'cramers_v': None, 'cramers_v_corrected': None}
    cols = [j for j in range(len(rows[0])) if sum(r[j] for r in rows)]
    t = [[r[j] for j in cols] for r in rows]
    R, C = len(t), len(cols)
    if C < 2:
        return {'chi2': None, 'df': None, 'p_value': None, 'cramers_v': None, 'cramers_v_corrected': None,
                'note': 'у всіх судах однаковий результат'}
    n = sum(map(sum, t))
    rs = [sum(r) for r in t]
    cs = [sum(t[i][j] for i in range(R)) for j in range(C)]
    chi = 0.0
    small = 0
    for i in range(R):
        for j in range(C):
            e = rs[i] * cs[j] / n
            if e < 5:
                small += 1
            chi += (t[i][j] - e) ** 2 / e if e else 0.0
    df = (R - 1) * (C - 1)
    v = math.sqrt(chi / (n * min(R - 1, C - 1))) if n and min(R, C) > 1 else None
    phi2 = chi / n
    phi2c = max(0.0, phi2 - (C - 1) * (R - 1) / (n - 1)) if n > 1 else 0.0
    rc = R - (R - 1) ** 2 / (n - 1) if n > 1 else R
    cc = C - (C - 1) ** 2 / (n - 1) if n > 1 else C
    vc = math.sqrt(phi2c / min(cc - 1, rc - 1)) if min(cc - 1, rc - 1) > 0 else None
    return {'chi2': round(chi, 4), 'df': df, 'p_value': round(chi2_sf(chi, df), 6), 'cramers_v': round(v, 4) if v is not None else None,
            'cramers_v_corrected': round(vc, 4) if vc is not None else None, 'n': n,
            'small_expected_cells': small, 'cells': R * C,
            'warning': ('понад 20 % клітинок мають очікувану частоту < 5 — p-значення χ² наближене' if small > 0.2 * R * C else '')}


def newcombe_diff(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float] | None:
    if not n1 or not n2:
        return None
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return round(d, 4), round(lo, 4), round(hi, 4)


def cohens_h(p1: float, p2: float) -> float:
    return round(2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2)), 4)


# ───────────────────────────── дані вибірки ─────────────────────────────
def load_sample(db, filters: Filters | None = None, ids: list[int] | None = None) -> list[dict]:
    with db.read() as c:
        if ids is not None:
            rows = []
            for i in range(0, len(ids), 800):
                part = ids[i:i + 800]
                rows += [dict(r) for r in c.execute(
                    f'SELECT d.id, d.category, d.instance, d.court_id, ct.name AS court, d.adjudication_date, d.has_text, d.data_level, d.verification, '
                    f'd.text_level, o.code, o.group_code, o.final, o.verified AS o_verified FROM decisions d LEFT JOIN courts ct ON '
                    f'ct.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id WHERE d.data_level=\'official_metadata\' '
                    f'AND (d.has_text=0 OR d.text_level=\'official_text\' OR EXISTS (SELECT 1 FROM text_link_checks t '
                    f'WHERE t.decision_id=d.id AND t.status=\'verified\')) '
                    f'AND d.id IN ({",".join("?" * len(part))})', part)]
            return rows
        where, args = build_where(filters or Filters())
        return [dict(r) for r in c.execute(
            f'SELECT d.id, d.category, d.instance, d.court_id, ct.name AS court, d.adjudication_date, d.has_text, d.data_level, d.verification, '
            f'd.text_level, o.code, o.group_code, o.final, o.verified AS o_verified FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
            f'LEFT JOIN outcomes o ON o.decision_id=d.id WHERE {where}', args)]


def _known(rows):
    return [r for r in rows if r.get('code') and r['code'] not in ('unknown', 'interim') and r.get('group_code')]


def sample_quality(rows: list[dict]) -> dict:
    n = len(rows)
    known = _known(rows)
    q = {'n_total': n, 'n_known_outcome': len(known),
         'share_unknown_outcome': round(1 - len(known) / n, 4) if n else None,
         'share_with_text': round(sum(1 for r in rows if r['has_text']) / n, 4) if n else None,
         'share_expert_verified': round(sum(1 for r in rows if (r.get('o_verified') or '').startswith('expert')) / n, 4) if n else None,
         'share_official': round(sum(1 for r in rows if r['data_level'] == 'official_metadata') / n, 4) if n else None,
         'share_synthetic': round(sum(1 for r in rows if r['data_level'] == 'synthetic') / n, 4) if n else None,
         'share_no_date': round(sum(1 for r in rows if not r['adjudication_date']) / n, 4) if n else None,
         'share_no_court': round(sum(1 for r in rows if not r['court_id']) / n, 4) if n else None,
         'categories': dict(Counter(r['category'] or 'невизначена' for r in rows))}
    k = len(known)
    q['grade'] = 'достатня' if k >= 100 else 'обмежена' if k >= MIN_N else 'недостатня'
    q['grade_note'] = {'достатня': 'n ≥ 100 відомих результатів', 'обмежена': '30 ≤ n < 100 — широкі довірчі інтервали',
                       'недостатня': f'менше {MIN_N} відомих результатів — показники не обчислюються'}[q['grade']]
    if q['share_synthetic']:
        q['warning'] = 'У вибірці є СИНТЕТИЧНІ дані — висновки не стосуються реальної судової практики.'
    return q


# ───────────────────────────── аналіз ─────────────────────────────
def analyze(db, *, filters: Filters | None = None, ids: list[int] | None = None, min_court_n: int = 10,
            boundary: str | None = None, contradiction_pairs: dict | None = None, seed: int = 22) -> dict:
    rows = load_sample(db, filters, ids)
    out = {'version': JUI_VERSION, 'disclaimer': DISCLAIMER, 'quality': sample_quality(rows), 'components': {}, 'hypotheses': [],
           'charts': {}}
    cats_present = Counter(r['category'] for r in rows if r['category'])
    known = _known(rows)
    if len(cats_present) > 1:
        out['warning_mixed'] = ('У вибірці кілька видів судочинства з різними системами результатів — ентропія й порівняння судів '
                                'обчислюються окремо для кожної категорії та інстанції.')
    per_cat = {}
    # блоки «категорія × інстанція»: перший розгляд і перегляд мають різні системи результатів — не змішуються
    blocks = Counter((r['category'], r.get('instance') or 'unknown') for r in rows if r['category'])
    for (cat, inst), _n in blocks.most_common():
        mod = cats.get(cat)
        crow = [r for r in known if r['category'] == cat and (r.get('instance') or 'unknown') == inst]
        groups = sorted({r['group_code'] for r in crow} | ({g for g in (mod.groups.values() if mod else []) if g != 'interim'}
                                                            if inst in ('first', 'unknown') else set()))
        key = f'{cat}/{inst}'
        per_cat[key] = _category_block(cat, mod, crow, groups, [r for r in rows if r['category'] == cat and
                                                                (r.get('instance') or 'unknown') == inst], min_court_n, boundary, seed)
        per_cat[key]['instance'] = inst
        per_cat[key]['title'] += {'first': ' · перша інстанція', 'appeal': ' · апеляційний перегляд', 'cassation': ' · касація'}.get(
            inst, ' · інстанція невідома')
    out['per_category'] = per_cat
    # підсумкові компоненти — для найбільшого блоку (інші — окремо в per_category)
    main = max(per_cat, key=lambda k: per_cat[k]['n_known']) if per_cat else None
    if main:
        blk = per_cat[main]
        out['components'] = {k: blk[k] for k in ('entropy', 'courts', 'normative_change') if k in blk}
        out['main_category'] = main
    out['components']['incompleteness'] = {
        'U_outcome': out['quality']['share_unknown_outcome'], 'U_text': (round(1 - out['quality']['share_with_text'], 4)
                                                                         if out['quality']['share_with_text'] is not None else None),
        'U_date': out['quality']['share_no_date'], 'U_court': out['quality']['share_no_court'],
        'note': 'невизначеність вимірювання (неповнота даних) — показується окремо й не входить до JUI'}
    if contradiction_pairs is not None:
        out['components']['contradictions'] = contradiction_pairs
    legal = []
    e = out['components'].get('entropy') or {}
    if e.get('H_mm') is not None:
        legal.append(('H', e['H_mm']))
    ct = out['components'].get('courts') or {}
    if ct.get('cramers_v_corrected') is not None:
        legal.append(('V', ct['cramers_v_corrected']))
    cp = out['components'].get('contradictions') or {}
    if cp.get('share') is not None:
        legal.append(('C', cp['share']))
    if legal and len(known) >= MIN_N:
        jui = sum(v for _k, v in legal) / len(legal)
        out['JUI'] = {'value': round(jui, 4), 'components_used': [k for k, _ in legal], 'formula':
                      'JUI = середнє(' + ', '.join(f'{k}={v:.3f}' for k, v in legal) + ')',
                      'interpretation': _interp(jui), 'status': 'експериментальний показник — потребує валідації'}
        if (out['quality']['share_unknown_outcome'] or 0) > 0.5:
            out['JUI']['warning'] = 'Понад 50 % результатів невідомі — JUI ненадійний.'
    else:
        out['JUI'] = {'value': None, 'status': f'недостатньо даних (потрібно ≥ {MIN_N} відомих результатів і хоча б один компонент)'}
    out['hypotheses'] = [h for blk in per_cat.values() for h in blk.get('hypotheses', [])]
    out['charts'] = {cat: blk.get('charts', {}) for cat, blk in per_cat.items()}
    return out


def _interp(x: float) -> str:
    return 'низька неоднорідність' if x < 0.25 else 'помірна неоднорідність' if x < 0.5 else 'висока неоднорідність'


def _category_block(cat, mod, crow, groups, allrows, min_court_n, boundary, seed) -> dict:
    blk = {'category': cat, 'title': mod.title if mod else cat, 'n_known': len(crow), 'n_total': len(allrows),
           'groups': groups, 'group_labels': {g: (mod.group_labels.get(g, g) if mod else g) for g in groups}}
    counts = Counter(r['group_code'] for r in crow)
    n = len(crow)
    blk['distribution'] = [{'group': g, 'label': blk['group_labels'][g], 'k': counts.get(g, 0), 'n': n,
                            'share': round(counts.get(g, 0) / n, 4) if n else None,
                            'ci95': [round(x, 4) for x in wilson(counts.get(g, 0), n)] if n else None} for g in groups]
    blk['charts'] = {'distribution': blk['distribution']}
    K = max(2, len(groups))
    if n >= MIN_N:
        labels = [r['group_code'] for r in crow]
        blk['entropy'] = {'H': round(entropy(counts, K), 4), 'H_mm': round(entropy_mm(counts, K), 4), 'K': K, 'n': n,
                          'ci95': bootstrap_ci(labels, lambda v: entropy(Counter(v), K), seed=seed),
                          'formula': 'H = −Σ p·ln p / ln K; H_MM = (−Σ p·ln p + (m−1)/2n) / ln K'}
    else:
        blk['entropy'] = {'H': None, 'n': n, 'status': f'недостатньо даних (n={n} < {MIN_N})'}
    # суди
    by_court = defaultdict(list)
    for r in crow:
        if r['court_id']:
            by_court[(r['court_id'], r['court'] or f'суд #{r["court_id"]}')].append(r['group_code'])
    eligible = {k: v for k, v in by_court.items() if len(v) >= min_court_n}
    main_group = counts.most_common(1)[0][0] if counts else None
    if len(eligible) >= 2 and main_group:
        table = [[Counter(v).get(g, 0) for g in groups] for v in eligible.values()]
        res = chi2_table(table)
        p_all = sum(Counter(v).get(main_group, 0) for v in eligible.values()) / sum(len(v) for v in eligible.values())
        courts = []
        pvals = []
        for (cid, name), v in eligible.items():
            k = Counter(v).get(main_group, 0)
            m = len(v)
            se = math.sqrt(p_all * (1 - p_all) / m) if 0 < p_all < 1 else None
            z = round((k / m - p_all) / se, 3) if se else None
            pv = math.erfc(abs(z) / math.sqrt(2)) if z is not None else 1.0
            pvals.append(pv)
            courts.append({'court_id': cid, 'court': name, 'n': m, 'k': k, 'share': round(k / m, 4),
                           'ci95': [round(x, 4) for x in wilson(k, m)], 'z': z, 'p': round(pv, 6)})
        for c, adj in zip(courts, holm(pvals)):
            c['p_holm'] = round(adj, 6)
            c['anomaly'] = bool(c['z'] is not None and abs(c['z']) >= 3 and adj < 0.05)
        res.update({'main_group': main_group, 'main_label': blk['group_labels'].get(main_group, main_group), 'overall_share':
                    round(p_all, 4), 'courts': sorted(courts, key=lambda x: -x['n']), 'min_court_n': min_court_n,
                    'excluded_courts': len(by_court) - len(eligible)})
        blk['courts'] = res
        blk['charts']['courts'] = courts
        for c in courts:
            if c['anomaly']:
                blk.setdefault('hypotheses', []).append({
                    'text': f'Частка результату «{res["main_label"]}» у суді «{c["court"]}» ({c["share"]:.1%}, n={c["n"]}) відрізняється '
                            f'від загальної ({p_all:.1%}); z={c["z"]}, p(Холм)={c["p_holm"]}.',
                    'status': 'гіпотеза — потребує перевірки', 'checks': ['порівняти фактичні обставини справ (склад, докази)',
                                                                           'перевірити якість класифікації результатів вручну',
                                                                           'урахувати різний розподіл категорій / інстанцій'],
                    'disclaimer': DISCLAIMER})
    else:
        blk['courts'] = {'status': f'недостатньо судів з n ≥ {min_court_n} для порівняння (є {len(eligible)})',
                         'courts': [{'court': name, 'n': len(v)} for (cid, name), v in by_court.items()]}
    # нормативна зміна
    if boundary:
        before = [r for r in crow if r['adjudication_date'] and r['adjudication_date'] < boundary]
        after = [r for r in crow if r['adjudication_date'] and r['adjudication_date'] >= boundary]
        if len(before) >= 10 and len(after) >= 10 and main_group:
            t = [[Counter(r['group_code'] for r in before).get(g, 0) for g in groups],
                 [Counter(r['group_code'] for r in after).get(g, 0) for g in groups]]
            res = chi2_table(t)
            k1 = sum(1 for r in before if r['group_code'] == main_group)
            k2 = sum(1 for r in after if r['group_code'] == main_group)
            res.update({'boundary': boundary, 'n_before': len(before), 'n_after': len(after), 'main_group': main_group,
                        'share_before': round(k1 / len(before), 4), 'share_after': round(k2 / len(after), 4),
                        'diff_newcombe_ci': newcombe_diff(k2, len(after), k1, len(before)),
                        'cohens_h': cohens_h(k2 / len(after), k1 / len(before)),
                        'note': 'зміна в часі може мати інші причини, ніж нова редакція (склад справ, практика ВС)'})
            blk['normative_change'] = res
        else:
            blk['normative_change'] = {'status': f'недостатньо рішень до/після {boundary} (потрібно ≥ 10 у кожній групі)',
                                       'n_before': len(before), 'n_after': len(after)}
    # динаміка за місяцями (для графіка; лише реальні підрахунки)
    by_month = defaultdict(Counter)
    for r in crow:
        if r['adjudication_date']:
            by_month[r['adjudication_date'][:7]][r['group_code']] += 1
    blk['charts']['timeline'] = [{'month': m, **{g: by_month[m].get(g, 0) for g in groups}, 'n': sum(by_month[m].values())}
                                 for m in sorted(by_month)]
    return blk


def contradiction_component(search, ids: list[int], *, model=None, tau: float | None = None, min_completeness: float = 0.6,
                            max_cases: int = 400, seed: int = 22) -> dict:
    """Частка пар дуже схожих рішень (S ≥ τ) з протилежними групами результатів — у межах однієї категорії й норми."""
    from .similarity import SimilarityModel
    model = model or SimilarityModel(onto=search.onto, idf=search.idf())
    tau = model.thresholds['very'] if tau is None else tau
    rng = random.Random(seed)
    ids = list(ids)
    sampled = len(ids) > max_cases
    if sampled:
        ids = rng.sample(ids, max_cases)
    vecs = search.vectors(ids)
    vs = [v for v in vecs.values() if v.has_text and v.outcome_group not in ('unknown', 'interim', '')]
    pairs = opp = 0
    examples = []
    groups = defaultdict(list)
    for v in vs:
        groups[(v.category, (v.primary or ('', '', ''))[:2])].append(v)
    for (_cat, _norm), g in groups.items():
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                r = model.compare(g[i], g[j])
                if r.S < tau or r.completeness < min_completeness:
                    continue
                pairs += 1
                pair = (g[i].outcome_group, g[j].outcome_group)
                if pair in OPPOSITE or pair[::-1] in OPPOSITE:
                    opp += 1
                    if len(examples) < 20:
                        examples.append({'a': g[i].id, 'b': g[j].id, 'S': r.S, 'a_group': pair[0], 'b_group': pair[1]})
    out = {'tau': tau, 'min_completeness': min_completeness, 'pairs_similar': pairs, 'pairs_opposite': opp,
           'sampled': sampled, 'n_cases': len(vs), 'examples': examples,
           'formula': 'C = кількість пар (S ≥ τ) з протилежними результатами / кількість пар (S ≥ τ)'}
    if pairs >= 10:
        out['share'] = round(opp / pairs, 4)
        out['ci95'] = [round(x, 4) for x in wilson(opp, pairs)]
    else:
        out['share'] = None
        out['status'] = f'недостатньо пар дуже схожих рішень ({pairs} < 10)'
    return out


def dependencies(db, ids: list[int], *, min_n: int = 5, top: int = 40) -> dict:
    """Граф юридичних залежностей (дані): ребра «положення зі статусом → група результату» з умовною часткою, ДІ Вілсона
    і підйомом (lift) відносно базової частки в тому самому блоці «категорія × інстанція». Це асоціації, а не причинність;
    великі підйоми стають гіпотезами для перевірки."""
    if not ids:
        return {'nodes': [], 'edges': [], 'hypotheses': []}
    rows = load_sample(db, ids=ids)
    known = {r['id']: r for r in _known(rows)}
    states: dict[int, list[tuple[str, str, str]]] = defaultdict(list)
    with db.read() as c:
        for i in range(0, len(ids), 800):
            part = ids[i:i + 800]
            for r in c.execute(f'SELECT decision_id, proposition, label, status FROM fact_states WHERE decision_id IN '
                               f'({",".join("?" * len(part))})', part):
                if r[0] in known:
                    states[r[0]].append((r[1], r[2], r[3]))
    base: dict[tuple, Counter] = defaultdict(Counter)
    for r in known.values():
        base[(r['category'], r.get('instance') or 'unknown')][r['group_code']] += 1
    cnt: dict[tuple, Counter] = defaultdict(Counter)
    labels = {}
    for did, sts in states.items():
        r = known[did]
        blk = (r['category'], r.get('instance') or 'unknown')
        for prop, label, status in sts:
            cnt[(blk, prop, status)][r['group_code']] += 1
            labels[prop] = label
    edges, hyps = [], []
    for (blk, prop, status), cc in cnt.items():
        n = sum(cc.values())
        if n < min_n:
            continue
        tot = sum(base[blk].values())
        for g, k in cc.items():
            p0 = base[blk][g] / tot if tot else None
            lo, hi = wilson(k, n)
            lift = round((k / n) / p0, 3) if p0 else None
            edges.append({'block': f'{blk[0]}/{blk[1]}', 'proposition': prop, 'label': labels[prop], 'status': status, 'group': g,
                          'k': k, 'n': n, 'share': round(k / n, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'base_share': round(p0, 4)
                          if p0 is not None else None, 'lift': lift})
            if p0 is not None and n >= 10 and (lo > p0 or hi < p0) and lift and (lift >= 1.5 or lift <= 0.67):
                hyps.append({'text': f'У блоці {blk[0]}/{blk[1]}: коли «{labels[prop]}» має статус {status}, частка результату «{g}» — '
                                     f'{k / n:.0%} (n={n}, ДІ {lo:.0%}–{hi:.0%}) проти базової {p0:.0%}.',
                             'status': 'гіпотеза — потребує перевірки (асоціація, не причинність)'})
    edges.sort(key=lambda e: (-e['n'], -(abs((e['lift'] or 1) - 1))))
    nodes = sorted({('prop', e['proposition'], e['label']) for e in edges} | {('outcome', e['group'], e['group']) for e in edges})
    return {'nodes': [{'kind': k, 'id': i, 'label': lab} for k, i, lab in nodes], 'edges': edges[:top], 'hypotheses': hyps[:20],
            'min_n': min_n, 'note': 'асоціації «стан положення → результат»; не доводять причинного зв’язку'}
