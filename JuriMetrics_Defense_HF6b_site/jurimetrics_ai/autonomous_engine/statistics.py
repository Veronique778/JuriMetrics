"""Юриметрія лише на реальних записах: розподіли, динаміка, суди, докази, групи схожих рішень.

Правила: кожна таблиця/графік має n і перелік джерел; ДЕМО ніколи не змішується з реальними
даними; частки подаються з 95% довірчим інтервалом Вілсона; при n < min_n — лише кількості й
попередження; статистичні тести (точний тест Фішера, поправка Голма) — описові, без причинних висновків.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .outcomes import OUTCOME_LABELS
from .ontology import Ontology
from .profile import CaseProfile

FAVOURABLE = ('closed', 'acquittal', 'released', 'returned', 'overturned', 'remanded')
MIN_N = 10
MIN_ESTIMATE = 3          # v20.4: менше 3 рішень з відомим результатом — «Недостатньо даних» замість частки
INSUFFICIENT_UK = 'Недостатньо даних'


def share_text(row: dict) -> str:
    """Частка для показу: «Недостатньо даних» замість некоректних 0% / 100% на порожніх або крихітних знаменниках."""
    if row.get('insufficient') or not row.get('n'):
        return INSUFFICIENT_UK + (f' (n={row.get("n", 0)})' if row.get('n') else '')
    return f'{row.get("share", 0.0):.0%}'


def share_line(row: dict) -> str:
    """Рядок «мітка: k з n (частка; 95% ДІ)» або «мітка: недостатньо даних»."""
    if row.get('insufficient') or not row.get('n'):
        return f'{row.get("label", "")}: {row.get("k", 0)} з {row.get("n", 0)} — {INSUFFICIENT_UK.lower()} для оцінки частки'
    extra = f'; p(Голм)={row["p_holm"]}' if 'p_holm' in row else ''
    return (f'{row.get("label", "")}: {row["k"]} з {row["n"]} ({row["share"]:.0%}; 95% ДІ {row["ci_low"]:.0%}–'
            f'{row["ci_high"]:.0%}{extra})')


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _lchoose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Двосторонній точний тест Фішера для таблиці [[a,b],[c,d]]."""
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    if n == 0 or r1 == 0 or r2 == 0 or c1 == 0 or c1 == n:
        return 1.0
    def logp(x):
        return _lchoose(r1, x) + _lchoose(r2, c1 - x) - _lchoose(n, c1)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    p_obs = logp(a)
    total = 0.0
    for x in range(lo, hi + 1):
        lp = logp(x)
        if lp <= p_obs + 1e-7:
            total += math.exp(lp)
    return min(1.0, total)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


@dataclass
class Section:
    key: str
    title: str
    n: int
    rows: list[dict] = field(default_factory=list)
    chart: dict | None = None
    sources: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    missing: dict = field(default_factory=dict)      # v20.4: відсутні дані (напр., результат не визначено) — поза знаменником

    def to_dict(self) -> dict:
        return {'key': self.key, 'title': self.title, 'n': self.n, 'rows': self.rows, 'chart': self.chart,
                'sources': self.sources[:500], 'sources_total': len(self.sources), 'notes': self.notes, 'missing': self.missing}


@dataclass
class StatsReport:
    n: int
    sections: list[Section]
    data_status: dict
    excluded_demo: int
    warnings: list[str]
    scope: str

    def section(self, key: str) -> Section | None:
        return next((s for s in self.sections if s.key == key), None)

    missing: dict = field(default_factory=dict)
    insufficient: bool = False

    def to_dict(self) -> dict:
        return {'n': self.n, 'sections': [s.to_dict() for s in self.sections], 'data_status': self.data_status,
                'excluded_demo': self.excluded_demo, 'warnings': self.warnings, 'scope': self.scope, 'missing': self.missing,
                'insufficient': self.insufficient}


def _src(row: dict) -> dict:
    return {'case_id': row.get('id'), 'case_number': row.get('case_number', ''), 'url': row.get('source_url', ''),
            'verification': row.get('verification', '')}


def _pct_row(label: str, k: int, n: int, **extra) -> dict:
    lo, hi = wilson(k, n)
    insufficient = n < MIN_ESTIMATE
    row = {'label': label, 'k': k, 'n': n, 'share': round(k / n, 4) if n else 0.0, 'ci_low': round(lo, 4), 'ci_high': round(hi, 4),
           'insufficient': insufficient, **extra}
    row['display'] = share_text(row)
    return row


def _known(records):
    """Рішення з відомим результатом. «Результат не визначено» — відсутні дані, а не окремий (несприятливий) результат."""
    return [(r, p) for r, p in records if p.outcome_obj.stat_group != 'unknown']


def build_statistics(records: list[tuple[dict, CaseProfile]], *, scope: str = '', onto: Ontology | None = None,
                     min_n: int = MIN_N, allow_demo: bool = False) -> StatsReport:
    onto = onto or Ontology.default()
    demo = [r for r, _ in records if r.get('is_demo') or r.get('verification') == 'demo']
    if not allow_demo:
        records = [(r, p) for r, p in records if not (r.get('is_demo') or r.get('verification') == 'demo')]
    n = len(records)
    warnings: list[str] = []
    if allow_demo and demo:
        warnings.append('ДЕМО-РЕЖИМ: статистика побудована на синтетичних прикладах і не описує реальну практику.')
    if n == 0:
        return StatsReport(0, [], {}, len(demo), ['Немає реальних записів для статистики. Імпортуйте рішення з офіційних джерел.'] + warnings, scope, {}, True)
    status = Counter(r.get('verification', 'unverified') for r, _ in records)
    low_conf = sum(1 for _, p in records if p.outcome_obj.confidence == 'low')
    if n < min_n:
        warnings.append(f'Вибірка мала (n={n} < {min_n}): показано кількості, частки та інтервали мають лише ілюстративне значення.')
    if status.get('unverified', 0) > n / 2:
        warnings.append(f'Більшість записів ({status.get("unverified", 0)} з {n}) не звірено з першоджерелом.')
    if low_conf:
        warnings.append(f'У {low_conf} записах результат визначено з низькою впевненістю (резолютивну частину не знайдено).')
    sections: list[Section] = []
    known = _known(records)
    n_known = len(known)
    unknown_recs = [r for r, p in records if p.outcome_obj.stat_group == 'unknown']
    missing = {'outcome_unknown': len(unknown_recs)}
    if unknown_recs:
        warnings.append(f'У {len(unknown_recs)} з {n} рішень результат не визначено — це відсутні дані: вони НЕ входять до '
                        'знаменників часток і не рахуються як несприятливі.')
    insufficient = n_known < MIN_ESTIMATE
    if insufficient:
        warnings.append(f'{INSUFFICIENT_UK}: лише {n_known} рішень з відомим результатом — частки не оцінюються.')
    # 1. розподіл результатів (знаменник — рішення з відомим результатом)
    groups = Counter(p.outcome_obj.stat_group for _, p in known)
    sec = Section('outcomes', 'Розподіл результатів', n_known, sources=[_src(r) for r, _ in known])
    for g, k in groups.most_common():
        members = [_src(r) for r, p in known if p.outcome_obj.stat_group == g][:300]
        sec.rows.append(_pct_row(OUTCOME_LABELS.get(g, g), k, n_known, code=g, cases=members))
    if unknown_recs:
        sec.missing = {'label': 'Результат не визначено', 'k': len(unknown_recs), 'cases': [_src(r) for r in unknown_recs][:300]}
        sec.notes.append(f'Результат не визначено: {len(unknown_recs)} — окремий облік відсутніх даних, поза знаменником (n={n_known}).')
    sec.chart = {'type': 'bar', 'labels': [r['label'] for r in sec.rows], 'values': [r['k'] for r in sec.rows],
                 'ci': [(r['ci_low'], r['ci_high']) for r in sec.rows], 'n': n_known}
    sections.append(sec)
    # 2. динаміка за роками
    by_year: dict[str, list] = defaultdict(list)
    for r, p in records:
        y = (r.get('decision_date') or '')[:4]
        by_year[y or 'невідомо'].append((r, p))
    sec = Section('dynamics', 'Динаміка за роками (частка сприятливих для особи результатів)', n_known)
    for y in sorted(by_year):
        items = by_year[y]
        kn = _known(items)
        k = sum(1 for _, p in kn if p.outcome_obj.stat_group in FAVOURABLE)
        sec.rows.append(_pct_row(y, k, len(kn), total=len(items), outcome_unknown=len(items) - len(kn)))
        sec.sources += [_src(r) for r, _ in items]
    sec.chart = {'type': 'line', 'labels': [r['label'] for r in sec.rows], 'values': [r['share'] for r in sec.rows],
                 'counts': [r['n'] for r in sec.rows], 'n': n}
    sec.notes.append('«Сприятливі» = провадження закрито, виправдано, звільнено, повернуто, рішення скасовано / направлено на новий розгляд.')
    sections.append(sec)
    # 3. суди
    by_court: dict[str, list] = defaultdict(list)
    for r, p in records:
        by_court[r.get('court') or 'суд не вказано'].append((r, p))
    total_fav = sum(1 for _, p in known if p.outcome_obj.stat_group in FAVOURABLE)
    sec = Section('courts', 'Порівняння судів (суди з n ≥ %d)' % min_n, n_known)
    pv, rows = [], []
    for court, items_all in sorted(by_court.items(), key=lambda kv: -len(kv[1])):
        items = _known(items_all)
        k = sum(1 for _, p in items if p.outcome_obj.stat_group in FAVOURABLE)
        row = _pct_row(court, k, len(items), outcome_unknown=len(items_all) - len(items))
        if len(items) >= min_n and n_known - len(items) >= min_n:
            p = fisher_exact(k, len(items) - k, total_fav - k, (n_known - len(items)) - (total_fav - k))
            row['p_value'] = round(p, 5)
            pv.append(p)
        rows.append(row)
        sec.sources += [_src(r) for r, _ in items_all]
    tested = [r for r in rows if 'p_value' in r]
    for r, adj in zip(tested, holm([r['p_value'] for r in tested])):
        r['p_holm'] = round(adj, 5)
        r['significant'] = adj < 0.05
    sec.rows = rows[:40]
    if not tested:
        sec.notes.append(f'Жоден суд не має n ≥ {min_n} — статистичне порівняння судів неможливе.')
    sec.notes.append('Різниця між судами може пояснюватися різним складом справ (case mix), а не підходом суддів.')
    sec.chart = {'type': 'bar', 'labels': [r['label'][:40] for r in rows[:12]], 'values': [r['share'] for r in rows[:12]],
                 'counts': [r['n'] for r in rows[:12]], 'n': n}
    sections.append(sec)
    # 4. норми та інстанції
    by_norm = Counter(((p.primary_norm or {}).get('code') or '', (p.primary_norm or {}).get('article') or '', (p.primary_norm or {}).get('part') or '')
                      for _, p in records)
    sec = Section('norms', 'Розподіл за статтями і частинами', n, sources=[_src(r) for r, _ in records])
    for (code, art, part), k in by_norm.most_common(30):
        label = ((f'ч. {part} ' if part else '') + (f'ст. {art} {code}' if art else 'норму не визначено')).strip()
        sec.rows.append(_pct_row(label, k, n))
    sections.append(sec)
    inst = Counter((r.get('instance') or p.instance or 'невідомо', p.outcome_obj.stat_group) for r, p in known)
    sec = Section('instances', 'Інстанції та результати', n_known, sources=[_src(r) for r, _ in records])
    inst_tot = Counter(r.get('instance') or p.instance or 'невідомо' for r, p in known)
    names = {'first': 'перша', 'appeal': 'апеляційна', 'cassation': 'касаційна'}
    for (i, g), k in sorted(inst.items(), key=lambda kv: (kv[0][0], -kv[1])):
        sec.rows.append(_pct_row(f'{names.get(i, i)}: {OUTCOME_LABELS.get(g, g)}', k, inst_tot[i]))
    sections.append(sec)
    # 5. докази та процесуальні порушення
    sec = Section('evidence', 'Частота доказів і процесуальних обставин та результати', n)
    concept_counts: dict[str, Counter] = defaultdict(Counter)
    for _, p in records:
        for cid, pol in p.concept_vector().items():
            if onto.role(cid) in ('evidence', 'procedure', 'argument'):
                concept_counts[cid][pol] += 1
    for cid, cnt in sorted(concept_counts.items(), key=lambda kv: -sum(kv[1].values()))[:25]:
        pres = [p for _, p in records if p.concept_vector().get(cid) == 1]
        absn = [p for _, p in records if p.concept_vector().get(cid) == -1]
        pres_k = [p for p in pres if p.outcome_obj.stat_group != 'unknown']
        absn_k = [p for p in absn if p.outcome_obj.stat_group != 'unknown']
        kp = sum(1 for p in pres_k if p.outcome_obj.stat_group in FAVOURABLE)
        ka = sum(1 for p in absn_k if p.outcome_obj.stat_group in FAVOURABLE)
        row = {'label': onto.label(cid), 'concept': cid, 'present': len(pres), 'absent': len(absn),
               'not_mentioned': n - len(pres) - len(absn),
               'not_examined': sum(1 for p in pres if (p.concepts.get(cid) or {}).get('qualifier') == 'not_examined'),
               'inadmissible': sum(1 for p in pres if (p.concepts.get(cid) or {}).get('qualifier') == 'inadmissible'),
               'fav_if_present': _pct_row('є', kp, len(pres_k)) if pres_k else None,
               'fav_if_absent': _pct_row('відсутнє', ka, len(absn_k)) if absn_k else None}
        if len(pres_k) >= 5 and len(absn_k) >= 5:
            row['p_value'] = round(fisher_exact(kp, len(pres_k) - kp, ka, len(absn_k) - ka), 5)
        sec.rows.append(row)
    sec.sources = [_src(r) for r, _ in records]
    sec.notes.append('«Не згадано» ≠ «відсутнє»: якщо доказ не згаданий у тексті, він не рахується відсутнім.')
    sec.notes.append('Зв’язок доказу з результатом — описовий, не причинний.')
    sections.append(sec)
    # 6. групи схожих рішень (за ключовими поняттями)
    informative = [cid for cid, cnt in sorted(concept_counts.items(), key=lambda kv: -sum(kv[1].values()))
                   if onto.weight(cid) >= 0.7][:6]
    sigs: dict[tuple, list] = defaultdict(list)
    for r, p in records:
        cv = p.concept_vector()
        sig = tuple((c, cv.get(c, 0)) for c in informative)
        sigs[sig].append((r, p))
    sec = Section('groups', 'Групи схожих рішень (однаковий набір ключових обставин)', n)
    div = Section('divergences', 'Схожі за ознаками справи з різними результатами (для експертної перевірки)', n)
    for sig, items in sorted(sigs.items(), key=lambda kv: -len(kv[1]))[:15]:
        desc = '; '.join(f'{onto.label(c).lower()}: {"є" if v == 1 else ("відсутнє" if v == -1 else "не згадано")}' for c, v in sig) or 'без ключових ознак'
        outs = Counter(p.outcome_obj.stat_group for _, p in items)
        sec.rows.append({'label': desc, 'n': len(items), 'outcomes': {OUTCOME_LABELS.get(k, k): v for k, v in outs.items()},
                         'cases': [r.get('case_number') or r.get('id') for r, _ in items[:20]]})
        sec.sources += [_src(r) for r, _ in items]
        if len(outs) > 1 and len(items) >= 2:
            by = defaultdict(list)
            for r, p in items:
                by[p.outcome_obj.stat_group].append(r)
            keys = list(by)
            div.rows.append({'label': desc, 'n': len(items), 'groups': {OUTCOME_LABELS.get(k, k): [x.get('case_number') or x.get('id') for x in v][:10]
                                                                        for k, v in by.items()},
                             'pair': [by[keys[0]][0].get('id'), by[keys[1]][0].get('id')]})
            div.sources += [_src(r) for r, _ in items]
    sec.notes.append('Групування за наявністю/відсутністю ключових обставин; «не згадано» — окреме значення.')
    div.notes.append('Різні результати у схожих за ознаками справах НЕ означають непослідовності практики: потрібне порівняння '
                     'повних текстів (докази, процедура, мотивування, редакція закону). Використайте «Порівняти» для пари.')
    sections.append(sec)
    sections.append(div)
    return StatsReport(n, sections, dict(status), len(demo), warnings, scope, missing, insufficient)


# ───────────────────────────── v20.3: додаткові статистичні процедури ─────────────────────────────
def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Поправка Бенджаміні — Хохберга (контроль частки хибних відкриттів, FDR). Повертає q-значення."""
    m = len(pvals)
    if not m:
        return []
    order = sorted(range(m), key=lambda i: pvals[i], reverse=True)
    adj = [0.0] * m
    running = 1.0
    for pos, i in enumerate(order):
        rank = m - pos
        running = min(running, pvals[i] * m / rank)
        adj[i] = min(1.0, running)
    return adj


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X ≤ k), X ~ Bin(n, p) — сума в логарифмічній шкалі (стабільно до n ~ 10⁵)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [_lchoose(n, x) + x * lp + (n - x) * lq for x in range(0, k + 1)]
    mx = max(terms)
    return min(1.0, math.exp(mx) * sum(math.exp(t - mx) for t in terms))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Точний (консервативний) інтервал Клоппера — Пірсона — для малих вибірок."""
    if n <= 0:
        return 0.0, 0.0
    lower = 0.0 if k == 0 else _cp_lower(k, n, alpha)
    upper = 1.0 if k == n else _cp_upper(k, n, alpha)
    return lower, upper


def _cp_lower(k: int, n: int, alpha: float) -> float:
    # найменше p, для якого P(X ≥ k | p) ≥ α/2 ; P(X ≥ k) зростає з p
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 - _binom_cdf(k - 1, n, mid) >= alpha / 2:
            hi = mid
        else:
            lo = mid
    return hi


def _cp_upper(k: int, n: int, alpha: float) -> float:
    # найбільше p, для якого P(X ≤ k | p) ≥ α/2 ; P(X ≤ k) спадає з p
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) >= alpha / 2:
            lo = mid
        else:
            hi = mid
    return lo


def _chi2_sf_1df(x: float) -> float:
    """P(χ²₁ > x) = erfc(√(x/2))."""
    if x <= 0:
        return 1.0
    return math.erfc(math.sqrt(x / 2))


def cochran_mantel_haenszel(tables: list[tuple[int, int, int, int]], *, correction: bool = True) -> dict:
    """Тест Кокрана — Мантеля — Хенцеля для стратифікованих таблиць 2×2 [[a,b],[c,d]] (контроль змішувального
    чинника — року, інстанції, редакції). Повертає статистику χ²(1), p і спільне відношення шансів MH."""
    num = var = 0.0
    or_num = or_den = 0.0
    used = 0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        if not r1 or not r2 or not c1 or not c2:
            continue
        used += 1
        num += a - r1 * c1 / n
        var += r1 * r2 * c1 * c2 / (n * n * (n - 1))
        or_num += a * d / n
        or_den += b * c / n
    if not used or var <= 0:
        return {'strata_used': used, 'chi2': None, 'p_value': None, 'or_mh': None,
                'note': 'Немає страт з обома групами й обома результатами — тест не застосовний.'}
    stat = (abs(num) - (0.5 if correction else 0.0)) ** 2 / var
    return {'strata_used': used, 'chi2': round(max(0.0, stat), 4), 'p_value': round(_chi2_sf_1df(max(0.0, stat)), 6),
            'or_mh': round(or_num / or_den, 4) if or_den else None}
