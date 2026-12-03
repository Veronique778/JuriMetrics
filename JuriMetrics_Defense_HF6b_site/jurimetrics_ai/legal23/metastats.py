"""JuriMetrics 23.0 — наукова аналітика лише на ОФІЦІЙНИХ МЕТАДАНИХ ЄДРСР (без повних текстів).

Що можна чесно виміряти без тексту рішення:
  * розподіл ФОРМ судових рішень (вирок / рішення / постанова / ухвала / наказ) — форма документа НЕ є результатом справи;
  * тривалість розгляду: adjudication_date − receipt_date (дні), лише для записів з обома датами й ненегативною різницею;
  * неоднорідність судів: χ²-тест однорідності форм рішень, нормована ентропія Шеннона H/ln K, дивергенція
    Єнсена–Шеннона кожного суду від сукупного розподілу (JSD ∈ [0; 1] за log₂), бутстреп-ДІ медіани тривалості;
  * статистичні аномалії: суди, у яких частка форми або медіана тривалості істотно відрізняється від решти
    (двопропорційний z-тест / тест медіан Муда за χ², поправка Холма на множинні порівняння).
Аномалія — це СТАТИСТИЧНЕ відхилення, яке потребує експертної перевірки. Вона не є правовою суперечністю: різниця
може пояснюватися спеціалізацією суду, складом справ, інстанцією або якістю даних.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from jurimetrics_ai.autonomous_engine.statistics import holm, wilson
from jurimetrics_ai.legal22.jui import chi2_sf, chi2_table

CAVEAT = ('Розрахунки виконано ЛИШЕ на офіційних метаданих ЄДРСР: форма документа не дорівнює результату справи '
          '(наприклад, «постанова» у справі про адмінправопорушення може бути як про накладення стягнення, так і про закриття). '
          'Результати справ без повних текстів не визначаються.')
ANOMALY_KINDS = {'statistical': 'статистична аномалія (потребує експертної перевірки)',
                 'data_quality': 'проблема якості даних', 'procedural': 'процесуальна відмінність (інстанція / форма документа)'}


def _where(category_codes=None, categories=None, courts=None, date_from=None, date_to=None, instances=None,
           levels=('official_metadata',)):
    levels = ('official_metadata',)  # nonofficial caller-supplied levels ignored
    where = [f"d.data_level IN ({','.join('?' * len(levels))})", "coalesce(d.reg_status,'active') != 'removed'"]
    args: list = list(levels)
    for col, vals in (('d.category_code', category_codes), ('d.category', categories), ('d.court_code', courts),
                      ('d.instance', instances)):
        if vals:
            where.append(f'{col} IN ({",".join("?" * len(vals))})')
            args += list(vals)
    if date_from:
        where.append('d.adjudication_date >= ?')
        args.append(date_from)
    if date_to:
        where.append('d.adjudication_date <= ?')
        args.append(date_to)
    return ' AND '.join(where), args


FORM_SQL = "coalesce(jf.name, CASE WHEN d.judgment_code IS NOT NULL THEN 'код ' || d.judgment_code END, 'не вказано')"
JOIN_FORM = "LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code"


def entropy_norm(counts: dict) -> float | None:
    n = sum(counts.values())
    k = len([v for v in counts.values() if v])
    if n == 0 or k < 2:
        return 0.0 if n else None
    h = -sum(v / n * math.log(v / n) for v in counts.values() if v)
    return round(h / math.log(len(counts)), 4) if len(counts) > 1 else 0.0


def jensen_shannon(p: dict, q: dict) -> float:
    """JSD(P‖Q) за log₂: 0 — однакові розподіли, 1 — розподіли з неперетинними носіями."""
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    out = 0.0
    for k in keys:
        a, b = p.get(k, 0) / sp, q.get(k, 0) / sq
        m = (a + b) / 2
        if a:
            out += 0.5 * a * math.log2(a / m)
        if b:
            out += 0.5 * b * math.log2(b / m)
    return round(max(0.0, min(1.0, out)), 4)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return None if not n else (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def _quant(xs, q):
    s = sorted(xs)
    if not s:
        return None
    k = (len(s) - 1) * q
    f = math.floor(k)
    return s[f] + (s[min(f + 1, len(s) - 1)] - s[f]) * (k - f)


def _boot_median(xs, B=300, seed=23):
    if len(xs) < 10:
        return None
    rng = random.Random(seed)
    xs = list(xs)
    if len(xs) > 5000:
        xs = rng.sample(xs, 5000)
    ms = sorted(_median([rng.choice(xs) for _ in xs]) for _ in range(B))
    return [ms[int(0.025 * B)], ms[int(0.975 * B) - 1]]


def _z_two_prop(k1, n1, k2, n2):
    if not n1 or not n2:
        return None, None
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0
    if not se:
        return 0.0, 1.0
    z = (k1 / n1 - k2 / n2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def analyze(db, *, min_court_n: int = 30, alpha: float = 0.05, **filters) -> dict:
    """Аналітика метаданих SQL-агрегуванням (масштабується до мільйонів записів: у пам'ять потрапляють лише лічильники
    й цілі числа тривалостей)."""
    from array import array
    from .ddl import ensure_query_indexes
    ensure_query_indexes(db)                   # швидкодія на великому корпусі (одноразово)
    W, A = _where(**filters)
    res = {'filters': {k: v for k, v in filters.items() if v}, 'caveat': CAVEAT}
    lv = db.rows(f'SELECT d.data_level AS lv, count(*) AS n, sum(d.has_text) AS t FROM decisions d WHERE {W} GROUP BY 1', A)
    res['levels'] = {r['lv']: r['n'] for r in lv}
    n = sum(res['levels'].values())
    res['n'] = n
    res['with_text'] = int(sum((r['t'] or 0) for r in lv))
    if not n:
        res['status'] = 'Немає офіційних записів за цими умовами.'
        return res
    forms = Counter({r['f']: r['n'] for r in db.rows(f'SELECT {FORM_SQL} AS f, count(*) AS n FROM decisions d {JOIN_FORM} '
                                                     f'WHERE {W} GROUP BY 1', A)})
    res['forms'] = [{'form': f, 'n': k, 'share': round(k / n, 4), 'ci95': [round(x, 4) for x in wilson(k, n)]}
                    for f, k in forms.most_common()]
    res['forms_entropy_norm'] = entropy_norm(forms)
    # тривалість (дні) — цілі числа в масивах за судами
    bad = Counter()
    by_court_d: dict[str, array] = defaultdict(lambda: array('i'))
    durs = array('i')
    with db.read() as c:
        for court, x in c.execute(
                f"SELECT d.court_code, CAST(julianday(substr(d.adjudication_date, 1, 10)) - julianday(substr(d.receipt_date, 1, 10)) "
                f"AS INTEGER) FROM decisions d WHERE {W}", A):
            if x is None:
                bad['немає дати надходження або ухвалення'] += 1
            elif x < 0:
                bad['дата ухвалення раніша за дату надходження'] += 1
            elif x > 3650:
                bad['тривалість понад 10 років (імовірна помилка дати)'] += 1
            else:
                durs.append(x)
                by_court_d[court].append(x)
    dl = sorted(durs)
    res['duration'] = {'n': len(dl), 'excluded': dict(bad), 'median': _median(dl), 'q1': _quant(dl, .25), 'q3': _quant(dl, .75),
                       'mean': round(sum(dl) / len(dl), 1) if dl else None, 'median_ci95': _boot_median(dl),
                       'unit': 'дні від надходження до ухвалення'}
    res['by_year'] = [{'year': r['y'], 'n': r['n']} for r in db.rows(
        f"SELECT substr(d.adjudication_date, 1, 4) AS y, count(*) AS n FROM decisions d WHERE {W} AND d.adjudication_date IS NOT NULL "
        f"GROUP BY 1 ORDER BY 1", A)]
    # суди
    cf: dict[str, Counter] = defaultdict(Counter)
    for r in db.rows(f'SELECT d.court_code AS c, {FORM_SQL} AS f, count(*) AS n FROM decisions d {JOIN_FORM} WHERE {W} GROUP BY 1, 2', A):
        cf[r['c']][r['f']] = r['n']
    names = {r['court_code']: r['name'] for r in db.rows('SELECT court_code, name FROM courts')}
    sizes = {c: sum(v.values()) for c, v in cf.items()}
    big = {c: cf[c] for c, k in sizes.items() if k >= min_court_n}
    res['courts_total'] = len(cf)
    res['courts_analyzed'] = len(big)
    res['min_court_n'] = min_court_n
    form_keys = [f for f, _ in forms.most_common(6)]
    pooled = Counter({f: forms[f] for f in form_keys})
    courts = []
    for c, fc in sorted(big.items(), key=lambda x: -sizes[x[0]]):
        fc6 = Counter({f: fc.get(f, 0) for f in form_keys})
        d = sorted(by_court_d.get(c, []))
        courts.append({'court_code': c, 'court': names.get(c) or c, 'n': sizes[c], 'forms': dict(fc.most_common(6)),
                       'entropy_norm': entropy_norm(fc), 'jsd_vs_pooled': jensen_shannon(fc6, pooled),
                       'duration_median': _median(d), 'duration_n': len(d)})
    res['courts'] = courts[:500]
    if len(big) >= 2:
        table = [[fc.get(f, 0) for f in form_keys] for fc in big.values()]
        cols = [j for j in range(len(form_keys)) if sum(row[j] for row in table)]
        table = [[row[j] for j in cols] for row in table]
        res['homogeneity'] = chi2_table(table) if len(cols) >= 2 else None
        res['jsd_mean'] = round(sum(x['jsd_vs_pooled'] for x in courts) / len(courts), 4)
    res['anomalies'] = _anomalies(big, {c: names.get(c) or c for c in big}, form_keys, by_court_d, dl, alpha)
    res['interpretation'] = _interp(res)
    return res


def _anomalies(big, names, form_keys, by_court_d, durs, alpha) -> list[dict]:
    tests = []
    tot = Counter()
    for fc in big.values():
        tot.update(fc)
    N = sum(tot.values())
    for c, fc in big.items():
        n1 = sum(fc.values())
        for f in form_keys[:3]:
            k1 = fc.get(f, 0)
            z, p = _z_two_prop(k1, n1, tot[f] - k1, N - n1)
            if p is not None:
                tests.append({'court_code': c, 'court': names[c], 'kind': 'form_share', 'what': f'частка форми «{f}»',
                              'value': round(k1 / n1, 4), 'rest': round((tot[f] - k1) / max(1, N - n1), 4), 'n': n1, 'z': round(z, 2),
                              'p': p})
    med = _median(durs)
    if med is not None:
        above_all = sum(1 for x in durs if x > med)
        for c in big:
            d = by_court_d.get(c, [])
            if len(d) < 20:
                continue
            a = sum(1 for x in d if x > med)
            b = len(d) - a
            tab = [[a, b], [above_all - a, (len(durs) - above_all) - b]]
            try:
                p = chi2_table(tab).get('p_value')
            except Exception:  # noqa: BLE001
                p = None
            if p is not None:
                tests.append({'court_code': c, 'court': names[c], 'kind': 'duration', 'what': 'медіана тривалості розгляду',
                              'value': _median(sorted(d)), 'rest': med, 'n': len(d), 'z': None, 'p': p})
    if not tests:
        return []
    adj = holm([t['p'] for t in tests])
    out = []
    for t, pa in zip(tests, adj):
        if pa < alpha:
            out.append(dict(t, p_holm=round(pa, 6), p=round(t['p'], 6), anomaly_kind='statistical', label=ANOMALY_KINDS['statistical'],
                            note='відхилення від решти судів вибірки; можливі пояснення — спеціалізація, склад справ, інстанція, якість даних'))
    out.sort(key=lambda t: t['p_holm'])
    return out[:50]


def _interp(res) -> str:
    lv = res.get('levels') or {}
    kind = ('офіційних записів ЄДРСР' if set(lv) <= {'official_metadata'} else
            'записів (' + ', '.join(f'{k}: {v}' for k, v in lv.items()) + ')')
    bits = [f'Проаналізовано {res["n"]} {kind} (з них з повним текстом: {res["with_text"]}).']
    if lv.get('synthetic'):
        bits.append('УВАГА: у вибірці є СИНТЕТИЧНІ тестові дані — це не реальна судова практика.')
    if res.get('forms'):
        f0 = res['forms'][0]
        bits.append(f'Найчастіша форма документа — «{f0["form"]}» ({f0["share"]:.1%}, 95% ДІ {f0["ci95"][0]:.1%}–{f0["ci95"][1]:.1%}).')
    d = res.get('duration') or {}
    if d.get('n'):
        bits.append(f'Медіана тривалості розгляду — {d["median"]} дн. (IQR {d["q1"]:.0f}–{d["q3"]:.0f}; n={d["n"]}).')
    h = res.get('homogeneity')
    if h and h.get('p_value') is not None:
        bits.append(f'Розподіл форм рішень між {res["courts_analyzed"]} судами (n ≥ {res["min_court_n"]}) '
                    + ('статистично неоднорідний' if h['p_value'] < 0.05 else '— гіпотезу однорідності не відхилено')
                    + f' (χ²={h.get("chi2", 0):.1f}, df={h.get("df")}, p={h["p_value"]:.3g}, V Крамера={h.get("cramers_v")}; '
                      f'середня JSD={res.get("jsd_mean")}).')
        if h.get('warning'):
            bits.append(h['warning'] + '.')
    elif res.get('courts_analyzed', 0) < 2:
        bits.append(f'Для порівняння судів замало даних: потрібно щонайменше 2 суди з ≥ {res["min_court_n"]} записами.')
    if res.get('anomalies'):
        bits.append(f'Статистичних аномалій після поправки Холма: {len(res["anomalies"])} (потребують експертної перевірки).')
    return ' '.join(bits)
