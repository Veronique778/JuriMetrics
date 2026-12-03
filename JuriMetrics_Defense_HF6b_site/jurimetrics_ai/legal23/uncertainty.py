"""JuriMetrics 23.0 — пояснюваний індекс правової невизначеності (над JUI v22): формула, змінні, шкала, чутливість,
поведінка на малих вибірках і контрольні тести.

Формула (див. legal22/jui.py): JUI = Σ wᵢ·Xᵢ / Σ wᵢ по доступних компонентах X ∈ {H_MM, Ṽ, C}, де
  H_MM — нормована ентропія результатів із поправкою Міллера — Медова (0 — усі рішення з однаковим результатом, 1 — рівномірно);
  Ṽ    — V Крамера з поправкою Бергсми для таблиці «суд × результат» (0 — суди не відрізняються, 1 — повна залежність від суду);
  C    — частка пар дуже схожих рішень із протилежними результатами (0 — суперечностей немає).
Шкала: < 0,25 — низька неоднорідність; 0,25–0,5 — помірна; ≥ 0,5 — висока. U (неповнота даних) — окремо, не додається.
Чутливість: JUI перераховується за альтернативними профілями ваг і з виключенням кожного компонента; діапазон
значень показує, наскільки висновок залежить від вибору агрегування (широкий діапазон = висновок нестійкий).
Малі вибірки: H оцінюється на підвибірках різного розміру (повторне випадкове вибирання без повернення); видно зміщення
вниз і розкид — тому за n < 30 компонент не обчислюється.
Контрольні тести — математичні перевірки на штучних розподілах (не реальні дані): однаковий результат → H = 0;
рівномірний → H ≈ 1; суди з однаковими розподілами → Ṽ ≈ 0; протилежні → Ṽ ≈ 1; перестановочний тест не знаходить
різниці між випадково перемішаними судами.
"""
from __future__ import annotations

import math
import random
from collections import Counter

from jurimetrics_ai.legal22.jui import chi2_table, entropy, entropy_mm

PROFILES = {'рівні ваги': {'H': 1, 'V': 1, 'C': 1}, 'акцент на ентропії': {'H': 2, 'V': 1, 'C': 1},
            'акцент на судах': {'H': 1, 'V': 2, 'C': 1}, 'акцент на суперечностях': {'H': 1, 'V': 1, 'C': 2}}
SCALE = [(0.25, 'низька неоднорідність'), (0.5, 'помірна неоднорідність'), (1.01, 'висока неоднорідність')]
VARIABLES = {'H': 'нормована ентропія результатів (поправка Міллера — Медова)', 'V': 'V Крамера (поправка Бергсми): суд × результат',
             'C': 'частка схожих пар із протилежними результатами'}


def band(x: float | None) -> str:
    if x is None:
        return 'не обчислено'
    return next(lbl for lim, lbl in SCALE if x < lim)


def components_of(jui: dict) -> dict:
    comp = jui.get('components') or {}
    out = {}
    e = comp.get('entropy') or {}
    if e.get('H_mm') is not None:
        out['H'] = e['H_mm']
    c = comp.get('courts') or {}
    if c.get('cramers_v_corrected') is not None:
        out['V'] = c['cramers_v_corrected']
    p = comp.get('contradictions') or {}
    if p.get('share') is not None:
        out['C'] = p['share']
    return out


def aggregate(comp: dict, weights: dict) -> float | None:
    used = {k: v for k, v in comp.items() if weights.get(k)}
    if not used:
        return None
    return round(sum(weights[k] * v for k, v in used.items()) / sum(weights[k] for k in used), 4)


def sensitivity(comp: dict) -> dict:
    rows = [{'profile': name, 'value': aggregate(comp, w), 'band': band(aggregate(comp, w))} for name, w in PROFILES.items()]
    for k in comp:
        if len(comp) > 1:
            w = {x: (0 if x == k else 1) for x in ('H', 'V', 'C')}
            v = aggregate(comp, w)
            rows.append({'profile': f'без компонента {k}', 'value': v, 'band': band(v)})
    vals = [r['value'] for r in rows if r['value'] is not None]
    rng = [min(vals), max(vals)] if vals else None
    stable = bool(vals) and len({r['band'] for r in rows if r['value'] is not None}) == 1
    return {'rows': rows, 'range': rng, 'stable_band': stable,
            'conclusion': ('висновок про рівень неоднорідності не залежить від вибору ваг' if stable else
                           'рівень неоднорідності залежить від агрегування — інтерпретуйте компоненти окремо')}


def small_sample_curve(labels: list[str], K: int, sizes=(10, 20, 30, 50, 100, 200), reps: int = 200, seed: int = 23) -> list[dict]:
    rng = random.Random(seed)
    n = len(labels)
    full = entropy(Counter(labels), K) if n else None
    out = []
    for s in sizes:
        if s >= n:
            break
        hs = [entropy(Counter(rng.sample(labels, s)), K) for _ in range(reps)]
        hm = [entropy_mm(Counter(rng.sample(labels, s)), K) for _ in range(reps)]
        m = sum(hs) / reps
        out.append({'n': s, 'H_mean': round(m, 4), 'H_sd': round(math.sqrt(sum((h - m) ** 2 for h in hs) / reps), 4),
                    'H_mm_mean': round(sum(hm) / reps, 4), 'bias_vs_full': round(m - full, 4) if full is not None else None})
    return out


def permutation_test(courts: list[str], outcomes: list[str], B: int = 500, seed: int = 23) -> dict:
    groups = sorted(set(outcomes))
    cs = sorted(set(courts))
    if len(cs) < 2 or len(groups) < 2:
        return {'p': None, 'note': 'потрібно ≥ 2 суди і ≥ 2 результати'}

    def stat(cl):
        t = [[0] * len(groups) for _ in cs]
        ci = {c: i for i, c in enumerate(cs)}
        gi = {g: j for j, g in enumerate(groups)}
        for c, o in zip(cl, outcomes):
            t[ci[c]][gi[o]] += 1
        return chi2_table(t).get('chi2') or 0.0
    obs = stat(courts)
    rng = random.Random(seed)
    cl = list(courts)
    ge = 0
    for _ in range(B):
        rng.shuffle(cl)
        ge += stat(cl) >= obs - 1e-12
    return {'chi2_observed': round(obs, 4), 'p': round((ge + 1) / (B + 1), 4), 'B': B,
            'note': 'перестановочний тест: суди перемішуються випадково, розподіл χ² будується емпірично (не потребує умови e ≥ 5)'}


def control_tests() -> list[dict]:
    """Математичні контрольні перевірки на ШТУЧНИХ розподілах (не реальні дані)."""
    res = []

    def check(name, ok, detail):
        res.append({'test': name, 'status': 'PASS' if ok else 'FAIL', 'detail': detail, 'data': 'штучний контрольний розподіл'})
    h0 = entropy(Counter({'a': 100}), 3)
    check('однаковий результат → H = 0', abs(h0) < 1e-9, f'H={h0}')
    h1 = entropy(Counter({'a': 100, 'b': 100, 'c': 100}), 3)
    check('рівномірний розподіл → H = 1', abs(h1 - 1) < 1e-9, f'H={h1:.4f}')
    t = chi2_table([[50, 50], [50, 50], [50, 50]])
    check('однакові суди → Ṽ ≈ 0, p > 0,05', (t['cramers_v_corrected'] or 0) < 0.05 and t['p_value'] > 0.05,
          f'Ṽ={t["cramers_v_corrected"]}, p={t["p_value"]}')
    t = chi2_table([[100, 0], [0, 100]])
    check('протилежні суди → Ṽ ≈ 1, p < 0,001', (t['cramers_v_corrected'] or 0) > 0.95 and t['p_value'] < 0.001,
          f'Ṽ={t["cramers_v_corrected"]}, p={t["p_value"]}')
    rng = random.Random(5)
    outs = [rng.choice('ab') for _ in range(300)]
    courts = [rng.choice(['c1', 'c2', 'c3']) for _ in range(300)]
    pt = permutation_test(courts, outs, B=300)
    check('випадкові суди → перестановочний тест не відхиляє H₀ (p > 0,01)', (pt['p'] or 0) > 0.01, f'p={pt["p"]}')
    curve = small_sample_curve(['a'] * 50 + ['b'] * 50, 2, sizes=(10, 30, 80), reps=300)
    check('мала вибірка → H зміщена вниз (n=10 < n=80)', curve[0]['H_mean'] < curve[-1]['H_mean'],
          '; '.join(f'n={c["n"]}: {c["H_mean"]}' for c in curve))
    return res


def explain(jui: dict, *, labels: list[str] | None = None, K: int | None = None) -> dict:
    comp = components_of(jui)
    val = aggregate(comp, PROFILES['рівні ваги'])
    out = {'formula': 'JUI = Σ wᵢ·Xᵢ / Σ wᵢ, X ∈ {H_MM, Ṽ, C} (доступні компоненти), рівні ваги за замовчуванням',
           'variables': {k: {'label': VARIABLES[k], 'value': v} for k, v in comp.items()},
           'missing_components': [VARIABLES[k] for k in ('H', 'V', 'C') if k not in comp],
           'value': val, 'band': band(val), 'scale': [{'below': lim, 'label': lbl} for lim, lbl in SCALE],
           'sensitivity': sensitivity(comp) if comp else None,
           'incompleteness': (jui.get('components') or {}).get('incompleteness'),
           'status': 'експериментальний показник: потребує валідації на експертно розмічених реальних даних'}
    if labels and K:
        out['small_sample'] = small_sample_curve(labels, K)
    return out
