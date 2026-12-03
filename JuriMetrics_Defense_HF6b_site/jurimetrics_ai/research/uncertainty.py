"""Математична модель правової невизначеності (v21.0): ТРИ окремі аспекти, без довільного зведення в один індекс.

Позначення: Y — результат розгляду (лише ВІДОМІ результати; «не визначено» до розподілів не входить),
X — набір юридично значущих ознак, за якими справи вважаються зіставними (страта), G — група порівняння (суд, період…).

A. НЕОДНОРІДНІСТЬ результатів серед зіставних справ
   H(Y)   = −Σ_y p(y)·log₂ p(y)                      (ентропія Шеннона, біти)
   H(Y|X) = Σ_x p(x)·H(Y|X=x),  p(x) = n_x / N_cov    (умовна ентропія; лише страти з n_x ≥ m)
   I(Y;X) = H(Y) − H(Y|X)                            (наскільки зафіксовані ознаки «пояснюють» розподіл)
   Оцінка «plug-in» зміщена донизу на малих n, тому поруч наводиться поправка Міллера–Медоу:
   Ĥ_MM = Ĥ + (K̂ − 1)/(2·n·ln 2), K̂ — кількість спостережених категорій.
   Нормування H/log₂K лише для порівняння наборів з різною кількістю категорій.

B. НЕПОВНОТА інформації про справи (характеристика ДАНИХ, а не судів)
   u_out  — частка справ із невідомим результатом (інтервал Вілсона);
   u_feat — середня частка ключових ознак, які в тексті не визначені (невідомо ≠ відсутнє);
   u_text — частка справ без повного тексту.

C. НЕСТАБІЛЬНІСТЬ статистичного висновку через малий обсяг вибірки
   бутстреп-розподіл Ĥ(Y|X) (перевибірка справ усередині страт, фіксоване зерно), 95 % перцентильний інтервал,
   його ширина; інтервали Вілсона для часток; ознака «нестабільно», якщо ширина > порогу або N_cov < мінімуму;
   аналіз чутливості — як змінюється H(Y|X), якщо прибрати кожну ознаку X по черзі або змінити поріг m.

Коли H(Y|X) змістовна: (1) результати однієї інстанції й однієї норми; (2) X — юридично значущі ознаки;
(3) у стратах достатньо справ (n_x ≥ m); (4) невідомі результати виключено й їхню частку показано.
Висока ентропія НЕ означає автоматично порушення принципу правової визначеності: розбіжність можуть пояснювати
ознаки, яких немає в X (неспостережені обставини), якість даних або помилки розпізнавання. Кореляція ≠ причина.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

UQ_VERSION = 'uq-21.0.1'
LN2 = math.log(2)


class Cancelled(RuntimeError):
    """Тривалу операцію скасовано користувачем (частковий результат не повертається)."""


def _check(cancel, i: int) -> None:
    if cancel is not None and i % 50 == 0 and cancel():
        raise Cancelled('Операцію скасовано користувачем.')


def entropy_bits(counts) -> float:
    n = sum(counts.values()) if isinstance(counts, dict) else sum(counts)
    vals = counts.values() if isinstance(counts, dict) else counts
    if n <= 0:
        return 0.0
    return -sum((v / n) * math.log2(v / n) for v in vals if v > 0)


def miller_madow(counts) -> float:
    n = sum(counts.values())
    k = sum(1 for v in counts.values() if v > 0)
    if n <= 0:
        return 0.0
    return entropy_bits(counts) + (k - 1) / (2 * n * LN2)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float('nan')
    pos = (len(xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def conditional_entropy(items: list[tuple], *, min_n: int = 5) -> dict:
    """items: [(x, y)] з відомими y. Повертає H(Y), H(Y|X), I(Y;X), покриття і страти."""
    by = defaultdict(Counter)
    for x, y in items:
        by[x][y] += 1
    strata, covered = [], Counter()
    for x, c in by.items():
        n = sum(c.values())
        strata.append({'x': x, 'n': n, 'counts': dict(c), 'H': entropy_bits(c), 'H_mm': miller_madow(c), 'used': n >= min_n})
        if n >= min_n:
            covered.update(c)
    n_cov = sum(s['n'] for s in strata if s['used'])
    marg = Counter(y for _, y in items)
    hyx = sum(s['n'] / n_cov * s['H'] for s in strata if s['used']) if n_cov else None
    hyx_mm = sum(s['n'] / n_cov * s['H_mm'] for s in strata if s['used']) if n_cov else None
    hy_cov = entropy_bits(covered) if n_cov else None
    k = sum(1 for v in marg.values() if v > 0)
    return {'N': len(items), 'N_covered': n_cov, 'coverage': (n_cov / len(items)) if items else None,
            'H_Y': entropy_bits(marg) if items else None, 'H_Y_covered': hy_cov, 'H_Y_given_X': hyx,
            'H_Y_given_X_mm': hyx_mm, 'I_Y_X': (hy_cov - hyx) if (hyx is not None and hy_cov is not None) else None,
            'K': k, 'H_max': math.log2(k) if k > 1 else 0.0,
            'H_Y_given_X_norm': (hyx / math.log2(k)) if (hyx is not None and k > 1) else None,
            'strata': sorted(strata, key=lambda s: (-s['n'], str(s['x']))), 'min_n': min_n,
            'strata_used': sum(1 for s in strata if s['used']), 'strata_total': len(strata)}


def bootstrap_conditional_entropy(items: list[tuple], *, min_n: int = 5, B: int = 1000, seed: int = 21, cancel=None) -> dict:
    """Стратифікований бутстреп: перевибірка справ усередині кожної страти (склад страт фіксований)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for x, y in items:
        by[x].append(y)
    used = {x: ys for x, ys in by.items() if len(ys) >= min_n}
    n_cov = sum(len(v) for v in used.values())
    if not n_cov:
        return {'B': 0, 'ci95': None, 'width': None, 'se': None}
    vals = []
    for it in range(B):
        _check(cancel, it)
        h = 0.0
        for ys in used.values():
            sample = [ys[rng.randrange(len(ys))] for _ in ys]
            h += len(ys) / n_cov * entropy_bits(Counter(sample))
        vals.append(h)
    lo, hi = _percentile(vals, 0.025), _percentile(vals, 0.975)
    mean = sum(vals) / len(vals)
    se = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1))
    return {'B': B, 'seed': seed, 'ci95': [lo, hi], 'width': hi - lo, 'se': se}


def incompleteness(cases: list[dict], features: list[str]) -> dict:
    """cases: [{'outcome', 'concepts': {c: ±1}, 'text_len'}]. Аспект B — лише про дані."""
    n = len(cases)
    if not n:
        return {'n': 0}
    unk_out = sum(1 for c in cases if (c.get('outcome') or 'unknown') == 'unknown')
    no_text = sum(1 for c in cases if int(c.get('text_len') or 0) < 600)
    per_feat = {}
    shares = []
    for f in features:
        miss = sum(1 for c in cases if f not in (c.get('concepts') or {}))
        per_feat[f] = {'unknown': miss, 'share': miss / n}
    for c in cases:
        if features:
            shares.append(sum(1 for f in features if f not in (c.get('concepts') or {})) / len(features))
    return {'n': n, 'u_out': unk_out / n, 'u_out_ci95': wilson(unk_out, n), 'unknown_outcomes': unk_out,
            'u_text': no_text / n, 'no_full_text': no_text,
            'u_feat': (sum(shares) / len(shares)) if shares else None, 'features': per_feat}


def stratum_key(concepts: dict, features: list[str], *, unknown_as_category: bool = True):
    vals = []
    for f in features:
        v = concepts.get(f)
        if v is None:
            if not unknown_as_category:
                return None
            vals.append('?')
        else:
            vals.append('+' if v > 0 else '−')
    return tuple(vals)


def stratum_label(key, features: list[str], onto=None) -> str:
    if key is None:
        return '—'
    parts = []
    for f, v in zip(features, key):
        lab = onto.label(f) if onto is not None else f
        parts.append(f'{lab}: ' + {'+': 'так', '−': 'ні', '?': 'невідомо'}[v])
    return '; '.join(parts) or 'усі справи'


def analyze(cases: list[dict], features: list[str], *, min_n: int = 5, B: int = 1000, seed: int = 21,
            unknown_as_category: bool = True, unstable_width: float = 0.35, onto=None, cancel=None) -> dict:
    """Повний аналіз A/B/C для набору зіставних справ. Жодного зведеного «індексу» — три окремі блоки."""
    known = []
    dropped_unknown_x = 0
    for c in cases:
        y = c.get('outcome') or 'unknown'
        if y == 'unknown':
            continue
        key = stratum_key(c.get('concepts') or {}, features, unknown_as_category=unknown_as_category)
        if key is None:
            dropped_unknown_x += 1
            continue
        known.append((key, y))
    A = conditional_entropy(known, min_n=min_n)
    for s in A['strata']:
        s['label'] = stratum_label(s['x'], features, onto)
        s['x'] = list(s['x'])
    A['dropped_unknown_features'] = dropped_unknown_x
    C = bootstrap_conditional_entropy(known, min_n=min_n, B=B, seed=seed, cancel=cancel)
    flags = []
    if A['N_covered'] < 2 * min_n:
        flags.append(f'Замало справ у стратах з n ≥ {min_n}: {A["N_covered"]}.')
    if C.get('width') is not None and C['width'] > unstable_width:
        flags.append(f'Широкий 95 % інтервал H(Y|X): {C["width"]:.2f} біт > {unstable_width}.')
    if A['coverage'] is not None and A['coverage'] < 0.5:
        flags.append(f'Страти з достатнім n покривають лише {A["coverage"]:.0%} справ із відомим результатом.')
    C['unstable'] = bool(flags)
    C['flags'] = flags
    sens = sensitivity(known_cases=cases, features=features, min_n=min_n, unknown_as_category=unknown_as_category)
    meaningful, why = meaningfulness(cases, A, min_n=min_n)
    return {'version': UQ_VERSION, 'features': list(features), 'min_n': min_n,
            'A_heterogeneity': A, 'B_incompleteness': incompleteness(cases, features),
            'C_instability': C, 'sensitivity': sens, 'meaningful': meaningful, 'meaningful_reasons': why,
            'interpretation_limits': INTERPRETATION_LIMITS}


INTERPRETATION_LIMITS = [
    'Висока умовна ентропія означає, що результати різняться серед справ, схожих ЛИШЕ за врахованими ознаками X; '
    'її можуть пояснювати неврахані обставини, якість даних або помилки розпізнавання.',
    'Ентропія не є мірою законності чи справедливості й сама не доводить порушення принципу правової визначеності.',
    'Показники описують вибірку; узагальнення на всю практику коректне лише для репрезентативної вибірки.',
    'Кореляція ознак із результатом не означає причинного зв\'язку.',
    'Три аспекти (A — неоднорідність, B — неповнота даних, C — статистична нестабільність) навмисно не зводяться в один '
    'індекс: обґрунтованих ваг для такого зведення немає.',
]


def meaningfulness(cases: list[dict], A: dict, *, min_n: int) -> tuple[bool, list[str]]:
    why = []
    norms = {(c.get('code'), c.get('article'), c.get('part')) for c in cases}
    insts = {c.get('instance') or '' for c in cases}
    if len(norms) > 1:
        why.append(f'У вибірці кілька норм ({len(norms)}) — розподіл результатів незіставний.')
    if len(insts - {''}) > 1:
        why.append('У вибірці змішано інстанції — результати перших і переглядових інстанцій мають різну природу.')
    if A['N_covered'] < 2 * min_n:
        why.append('Недостатньо справ у стратах для оцінки.')
    if A['K'] < 2:
        why.append('Спостережено лише одну категорію результату — неоднорідність не оцінюється (H = 0 тривіально).')
    return (not why), why


def sensitivity(*, known_cases: list[dict], features: list[str], min_n: int, unknown_as_category: bool) -> list[dict]:
    """Як змінюється H(Y|X), якщо прибрати одну ознаку або змінити мінімальний розмір страти."""
    def hyx(feats, m):
        items = []
        for c in known_cases:
            y = c.get('outcome') or 'unknown'
            if y == 'unknown':
                continue
            key = stratum_key(c.get('concepts') or {}, feats, unknown_as_category=unknown_as_category)
            if key is not None:
                items.append((key, y))
        r = conditional_entropy(items, min_n=m)
        return r['H_Y_given_X'], r['N_covered']
    out = []
    base, nb = hyx(features, min_n)
    out.append({'variant': 'базова специфікація', 'H_Y_given_X': base, 'N_covered': nb})
    for f in features:
        rest = [x for x in features if x != f]
        h, n = hyx(rest, min_n)
        out.append({'variant': f'без ознаки «{f}»', 'H_Y_given_X': h, 'N_covered': n})
    for m in sorted({max(2, min_n - 2), min_n + 5}):
        h, n = hyx(features, m)
        out.append({'variant': f'мінімум справ у страті m = {m}', 'H_Y_given_X': h, 'N_covered': n})
    return out


# ───────────────────────────── перевірка гіпотез ─────────────────────────────
def g_statistic(table: dict) -> float:
    """G² = 2·Σ O·ln(O/E) для таблиці {group: Counter(y)}."""
    groups = [g for g, c in table.items() if sum(c.values())]
    ys = sorted({y for c in table.values() for y in c})
    n = sum(sum(table[g].values()) for g in groups)
    if n == 0 or len(groups) < 2 or len(ys) < 2:
        return 0.0
    row = {g: sum(table[g].values()) for g in groups}
    col = {y: sum(table[g].get(y, 0) for g in groups) for y in ys}
    g2 = 0.0
    for g in groups:
        for y in ys:
            o = table[g].get(y, 0)
            if o:
                e = row[g] * col[y] / n
                g2 += o * math.log(o / e)
    return 2 * g2


def stratified_permutation_test(rows: list[tuple], *, B: int = 2000, seed: int = 21, min_group: int = 3, cancel=None) -> dict:
    """rows: [(stratum, group, y)]. H0: у межах кожної страти результат не залежить від групи.
    Статистика T = Σ_страти G² (= 2·N·I(Y;G|X) у натах). Мітки груп переставляються ЛИШЕ всередині страти, тож
    склад страт (і ознаки X) зафіксовано — це контроль зафіксованих факторів, а не неспостережених."""
    by = defaultdict(list)
    for s, g, y in rows:
        by[s].append((g, y))
    usable = {}
    skipped = []
    for s, lst in by.items():
        cnt = Counter(g for g, _ in lst)
        keep = [(g, y) for g, y in lst if cnt[g] >= min_group]
        groups = {g for g, _ in keep}
        ys = {y for _, y in keep}
        if len(groups) >= 2 and len(ys) >= 1:
            usable[s] = keep
        else:
            skipped.append({'stratum': list(s) if isinstance(s, tuple) else s, 'n': len(lst),
                            'reason': 'менше двох груп із достатньою кількістю справ' if len(groups) < 2 else 'одна категорія'})

    def stat(data):
        t = 0.0
        for lst in data.values():
            tab = defaultdict(Counter)
            for g, y in lst:
                tab[g][y] += 1
            t += g_statistic(tab)
        return t
    n_used = sum(len(v) for v in usable.values())
    if not usable:
        return {'testable': False, 'reason': 'Немає страт, у яких є щонайменше дві групи по ' + str(min_group) + '+ справ.',
                'skipped': skipped, 'n_used': 0}
    t_obs = stat(usable)
    rng = random.Random(seed)
    ge = 0
    for it in range(B):
        _check(cancel, it)
        perm = {}
        for s, lst in usable.items():
            gs = [g for g, _ in lst]
            rng.shuffle(gs)
            perm[s] = [(gs[i], lst[i][1]) for i in range(len(lst))]
        if stat(perm) >= t_obs - 1e-12:
            ge += 1
    p = (ge + 1) / (B + 1)
    cmi_bits = t_obs / (2 * n_used) / LN2 if n_used else 0.0
    return {'testable': True, 'T_G2': t_obs, 'p_value': p, 'B': B, 'seed': seed, 'n_used': n_used,
            'strata_used': len(usable), 'skipped': skipped, 'I_Y_G_given_X_bits': cmi_bits,
            'method': 'стратифікований перестановочний тест (статистика Σ G²), мітки груп переставляються в межах страт'}


def standardized_rates(rows: list[tuple], positive: str, *, B: int = 1000, seed: int = 21, min_group: int = 3,
                       cancel=None) -> list[dict]:
    """Пряма стандартизація: частка результату ``positive`` для кожної групи, перерахована на спільний розподіл страт
    (лише страти, де група має ≥ min_group справ). Інтервал — скоригований Вальда (Агресті–Коул у кожній страті:
    p̃ = (k+2)/(n+4)), щоб уникнути вироджених інтервалів [1; 1] за малих n і крайніх часток.
    ``B``/``seed`` збережено для сумісності параметрів (інтервал аналітичний і детермінований)."""
    by = defaultdict(lambda: defaultdict(list))
    for s, g, y in rows:
        by[g][s].append(1 if y == positive else 0)
    strata_n = Counter(s for s, _, _ in rows)
    out = []
    for i, (g, cells) in enumerate(by.items()):
        _check(cancel, i * 50)
        ok = {s: v for s, v in cells.items() if len(v) >= min_group}
        raw_k = sum(sum(v) for v in cells.values())
        raw_n = sum(len(v) for v in cells.values())
        if not ok:
            out.append({'group': g, 'n': raw_n, 'rate': None, 'note': f'немає страт із ≥ {min_group} справами'})
            continue
        wsum = sum(strata_n[s] for s in ok)
        r = sum(strata_n[s] / wsum * (sum(v) / len(v)) for s, v in ok.items())
        r_adj = sum(strata_n[s] / wsum * ((sum(v) + 2) / (len(v) + 4)) for s, v in ok.items())
        var = sum((strata_n[s] / wsum) ** 2 * ((sum(v) + 2) / (len(v) + 4)) * (1 - (sum(v) + 2) / (len(v) + 4)) / (len(v) + 4)
                  for s, v in ok.items())
        half = 1.96 * math.sqrt(var)
        out.append({'group': g, 'n': raw_n, 'n_in_strata': sum(len(v) for v in ok.values()), 'strata': len(ok),
                    'rate': r, 'ci95': [max(0.0, r_adj - half), min(1.0, r_adj + half)], 'ci_method': 'Agresti–Coull (стратифікований)',
                    'raw_rate': raw_k / raw_n if raw_n else None, 'raw_ci95': wilson(raw_k, raw_n)})
    return sorted(out, key=lambda d: (d['rate'] is None, -(d['rate'] or 0)))


def imbalance(cases: list[dict], group_key: str, factors: dict) -> list[dict]:
    """Можливі фактори змішування: наскільки розподіл фактора відрізняється між групами.
    factors: {назва: функція(case) → значення}. Міра — максимальна різниця часток (бінарні) або повна варіація."""
    groups = defaultdict(list)
    for c in cases:
        groups[c.get(group_key) or '—'].append(c)
    out = []
    for name, fn in factors.items():
        dists = {}
        for g, lst in groups.items():
            cnt = Counter(fn(c) for c in lst)
            n = sum(cnt.values())
            dists[g] = {k: v / n for k, v in cnt.items()} if n else {}
        keys = {k for d in dists.values() for k in d}
        tv = 0.0
        gl = [g for g in dists if dists[g]]
        for i in range(len(gl)):
            for j in range(i + 1, len(gl)):
                a, b = dists[gl[i]], dists[gl[j]]
                tv = max(tv, 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys))
        out.append({'factor': name, 'max_total_variation': tv, 'flag': tv >= 0.2,
                    'distributions': {g: {str(k): round(v, 3) for k, v in d.items()} for g, d in dists.items()}})
    return sorted(out, key=lambda d: -d['max_total_variation'])
