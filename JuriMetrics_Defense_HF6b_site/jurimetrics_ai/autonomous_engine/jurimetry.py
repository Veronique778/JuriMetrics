"""Юриметричні індикатори J*, H, D, A (v20.3): визначення, вибірка, умови, обмеження, внесок кожної справи,
бутстреп-інтервали, аналіз чутливості й відтворюваність.

Принципи (див. docs/V20_3_METHODOLOGY_UK.md):
  * індикатор обчислюється лише для ЯВНО визначеної вибірки (когорти) і лише якщо виконано умови застосування;
    інакше повертається None з поясненням, а не «декоративне» число;
  * результат справи НЕ використовується у функції схожості — його порівнюють лише після відбору зіставних пар;
  * схожість має юридичну основу: та сама норма (кодекс + стаття, частина — якщо відома в обох) і збіг
    розпізнаних ознак (фактів, доказів, процесуальних обставин) з урахуванням заперечень;
  * пари справ не є незалежними спостереженнями, тому інтервали для D/A/J* будуються бутстрепом за справами,
    а не біноміальною формулою;
  * ваги J* (0.50/0.35/0.15) — конвенція методики, а не оцінені параметри; тому завжди показується чутливість;
  * розбіжність результатів у схожих справах — це КАНДИДАТ для експертної перевірки, а не доказ незаконності
    чи корупції: різні результати можуть пояснюватися доказами, процедурою, редакцією закону, якістю даних.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

ALGORITHM_VERSION = '20.3-1'
DEFAULT_TAU1 = 0.65          # поріг «зіставної» пари
DEFAULT_TAU2 = 0.85          # поріг «дуже схожої» пари
DEFAULT_WEIGHTS = (0.50, 0.35, 0.15)
MIN_LABELLED = 10            # мінімум рішень із визначеним результатом
MIN_PAIRS = 10               # мінімум зіставних пар із визначеними результатами
MIN_CONCEPTS = 2             # мінімум розпізнаних ознак у профілі для оцінки схожості
DEFAULT_SEED = 20251030
FIRST_INSTANCE = {'closed', 'guilty', 'acquittal', 'released', 'returned'}
REVIEW = {'upheld', 'overturned', 'remanded'}
VERIFIED = {'source_checked', 'expert_verified'}
FULL_TEXT_MIN = 600
MAX_CASES = 1500             # більші когорти — детермінована випадкова підвибірка (seed), про що повідомляється
BOOT_BUDGET = 30_000_000     # обмеження обчислень бутстрепу (кількість реплік × кількість пар)
_STOP = frozenset('і й та в у з із до по на за для не від про що як або а це при чи також суд суду рішення року справі справу '
                  'особа особи особу постанова постанови ухвала вирок'.split())

INDICATORS = {
    'H': {
        'name': 'Нормована ентропія результатів (рівномірність Пієлу)',
        'formula': 'H = −Σᵢ pᵢ·ln pᵢ / ln k,  pᵢ = nᵢ/n — частка категорії результату i, k — кількість спостережених '
                   'категорій; при k = 1 H = 0 (розсіювання немає).',
        'sample': 'Усі рішення когорти з визначеним результатом (група результату ≠ «не визначено»), без ДЕМО.',
        'interpretation': '0 — усі рішення мають однаковий тип результату; 1 — рішення рівномірно розподілені між '
                          'спостереженими категоріями. Описує неоднорідність ВИБІРКИ, а не якість правосуддя.',
        'conditions': f'n ≥ {MIN_LABELLED}; категорії результатів однієї інстанції (перша інстанція і перегляд не змішуються).',
        'limitations': ['Залежить від кількості спостережених категорій k: одна рідкісна категорія змінює нормування.',
                        'Не враховує схожість справ: неоднакові результати в різних фактичних ситуаціях — норма.',
                        'Залежить від точності автоматичного визначення результату.'],
    },
    'D': {
        'name': 'Частка розбіжних результатів серед зіставних пар',
        'formula': 'D = N_розб(s ≥ τ₁) / N(s ≥ τ₁), де N — кількість пар справ із визначеними результатами, '
                   's — юридична схожість пари, τ₁ = 0.65; пара «розбіжна», якщо групи результатів різні.',
        'sample': 'Пари рішень когорти, обидва з визначеним результатом і з достатнім профілем (≥ 2 розпізнані ознаки), '
                  'з тією самою нормою (кодекс, стаття; частина — якщо відома в обох).',
        'interpretation': 'Частка зіставних пар, у яких суди дійшли різних типів результату. Високе D — сигнал для '
                          'експертного вивчення, а не висновок про непослідовність.',
        'conditions': f'n ≥ {MIN_LABELLED} рішень з визначеним результатом і N(s ≥ τ₁) ≥ {MIN_PAIRS}.',
        'limitations': ['Пари не незалежні (кожна справа входить у багато пар) — інтервал лише бутстреп за справами.',
                        'Схожість за розпізнаними ознаками не охоплює все, що суд оцінював (якість доказів, процедуру).',
                        'Чутливий до порогу τ₁ — див. аналіз чутливості.'],
    },
    'A': {
        'name': 'Частка розбіжностей серед дуже схожих пар (відносно всіх зіставних)',
        'formula': 'A = N_розб(s ≥ τ₂) / N(s ≥ τ₁), τ₂ = 0.85 > τ₁; отже 0 ≤ A ≤ D. '
                   'Додатково показується умовна частка A|τ₂ = N_розб(s ≥ τ₂) / N(s ≥ τ₂).',
        'sample': 'Ті самі пари, що й для D.',
        'interpretation': 'Яка частина зіставних пар — це «майже однакові» справи з різним результатом.',
        'conditions': f'ті самі, що для D; A|τ₂ показується лише при N(s ≥ τ₂) ≥ {MIN_PAIRS}.',
        'limitations': ['Дуже схожих пар зазвичай мало — широкий інтервал.', 'Чутливий до τ₂.'],
    },
    'J': {
        'name': 'J* — інтегральний експериментальний індикатор розсіювання',
        'formula': 'J* = 100 · (w_H·H + w_D·D + w_A·A), w = (0.50, 0.35, 0.15).',
        'sample': 'Та сама когорта, що й для H, D, A.',
        'interpretation': '0 — у когорті немає розсіювання результатів; більші значення — більше розсіювання з '
                          'урахуванням схожості справ. Це дослідницька евристика, НЕ валідована оцінка правової '
                          'невизначеності, ризику корупції чи незаконності.',
        'conditions': f'n ≥ {MIN_LABELLED} і N(s ≥ τ₁) ≥ {MIN_PAIRS}.',
        'limitations': ['Ваги — конвенція методики, не оцінені емпірично; дивіться діапазон J* за альтернативних ваг.',
                        'Порівнювати J* різних когорт коректно лише за однакових τ, ваг і методу схожості.',
                        'Не має еталонного значення, з яким можна порівняти «норму».'],
    },
}


# ───────────────────────────── схожість із юридичною основою ─────────────────────────────
def _stems(text: str) -> frozenset:
    parts = re.findall(r'(?u)[а-яіїєґa-z0-9]{3,}', (text or '').casefold().replace('ё', 'е').replace('’', "'"))
    return frozenset(p[:6] for p in parts if p not in _STOP)


@dataclass
class CaseVec:
    id: int
    case_number: str
    court: str
    date: str
    code: str
    article: str
    part: str
    instance: str
    outcome: str                 # група результату ('unknown' — не визначено)
    concepts: dict               # concept -> +1/−1
    stems: frozenset
    verification: str
    text_len: int
    is_demo: bool = False
    content: str = ''            # відбиток вмісту (для відтворюваності)

    @property
    def labelled(self) -> bool:
        return bool(self.outcome) and self.outcome != 'unknown'


def norm_gate(a: CaseVec, b: CaseVec) -> str:
    """'' — норма та сама; інакше — причина незіставності."""
    if not a.article or not b.article:
        return 'norm_unknown'
    if a.article != b.article:
        return 'different_article'
    if a.code and b.code and a.code != b.code:
        return 'different_code'
    if a.part and b.part and a.part != b.part:
        return 'different_part'
    return ''


def concept_similarity(va: dict, vb: dict) -> float | None:
    """Знаковий коефіцієнт Жаккара: збіги з однаковою полярністю / усі ознаки, відомі хоч в одній справі.
    Ознака, яка в одній справі ствердна, а в іншій заперечена, — розбіжність (збільшує знаменник)."""
    if len(va) < MIN_CONCEPTS or len(vb) < MIN_CONCEPTS:
        return None
    keys = set(va) | set(vb)
    agree = sum(1 for k in keys if va.get(k) is not None and va.get(k) == vb.get(k))
    return agree / len(keys) if keys else None


def text_similarity(sa: frozenset, sb: frozenset) -> float | None:
    if not sa or not sb:
        return None
    return len(sa & sb) / len(sa | sb)


def similarity(a: CaseVec, b: CaseVec, method: str = 'concepts') -> tuple[float | None, str]:
    gate = norm_gate(a, b)
    if gate:
        return 0.0, gate
    s = concept_similarity(a.concepts, b.concepts) if method == 'concepts' else text_similarity(a.stems, b.stems)
    if s is None:
        return None, 'insufficient_profile'
    return round(s, 6), ''


# ───────────────────────────── матриця пар ─────────────────────────────
@dataclass
class PairSet:
    n_cases: int
    method: str
    edges: list                  # (i, j, s, discordant) — лише пари з s ≥ min_tau та визначеними результатами
    gates: Counter
    insufficient: int
    total_pairs: int

    def counts(self, tau1: float, tau2: float, weights=None):
        n1 = d1 = n2 = d2 = 0
        for i, j, s, disc in self.edges:
            w = 1 if weights is None else weights[i] * weights[j]
            if not w or s < tau1:
                continue
            n1 += w
            d1 += w * disc
            if s >= tau2:
                n2 += w
                d2 += w * disc
        return n1, d1, n2, d2


def build_pairs(cases: list[CaseVec], *, method: str = 'concepts', min_tau: float = 0.5) -> PairSet:
    """Усі пари справ із визначеними результатами (детерміновано, без обрізання вибірки)."""
    lab = [k for k, c in enumerate(cases) if c.labelled]
    edges, gates, insufficient = [], Counter(), 0
    total = len(lab) * (len(lab) - 1) // 2
    for x, i in enumerate(lab):
        a = cases[i]
        for j in lab[x + 1:]:
            b = cases[j]
            s, why = similarity(a, b, method)
            if why:
                if why == 'insufficient_profile':
                    insufficient += 1
                else:
                    gates[why] += 1
                continue
            if s >= min_tau:
                edges.append((i, j, s, int(a.outcome != b.outcome)))
    return PairSet(len(cases), method, edges, gates, insufficient, total)


# ───────────────────────────── індикатори ─────────────────────────────
def entropy(counts: dict) -> tuple[float | None, float | None, int]:
    """(H нормована, H у натах, k). При k = 1 — 0.0; при n = 0 — None."""
    n = sum(counts.values())
    pos = [v for v in counts.values() if v > 0]
    k = len(pos)
    if n <= 0:
        return None, None, 0
    if k == 1:
        return 0.0, 0.0, 1
    raw = -sum((v / n) * math.log(v / n) for v in pos)
    return raw / math.log(k), raw, k


def _combine(h, d, a, weights):
    if h is None or d is None or a is None:
        return None
    return 100.0 * (weights[0] * h + weights[1] * d + weights[2] * a)


def indicators(cases: list[CaseVec], pairs: PairSet, *, tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2, weights=DEFAULT_WEIGHTS,
               mult: list[int] | None = None) -> dict:
    """H, D, A, A|τ₂, J* (+ умови). ``mult`` — кратності справ (для бутстрепу); None — кожна справа один раз."""
    cnt = Counter()
    for k, c in enumerate(cases):
        if c.labelled:
            cnt[c.outcome] += 1 if mult is None else mult[k]
    n_lab = sum(cnt.values())
    h, h_raw, k_cat = entropy(cnt)
    n1, d1, n2, d2 = pairs.counts(tau1, tau2, mult)
    d = d1 / n1 if n1 else None
    a = d2 / n1 if n1 else None
    a_cond = d2 / n2 if n2 >= MIN_PAIRS and n_lab >= MIN_LABELLED else None
    ok_h = n_lab >= MIN_LABELLED
    ok_p = ok_h and n1 >= MIN_PAIRS          # пари з кількох справ не є надійною основою: потрібні обидві умови
    out = {'n_labelled': n_lab, 'categories': dict(cnt), 'k': k_cat,
           'H': h if ok_h else None, 'H_raw_nats': h_raw if ok_h else None,
           'pairs_comparable': n1, 'pairs_discordant': d1, 'pairs_strong': n2, 'pairs_strong_discordant': d2,
           'D': d if ok_p else None, 'A': a if ok_p else None, 'A_conditional': a_cond,
           'J': _combine(h if ok_h else None, d if ok_p else None, a if ok_p else None, weights) if (ok_h and ok_p) else None,
           'conditions': {'n_labelled>=%d' % MIN_LABELLED: ok_h, 'pairs>=%d' % MIN_PAIRS: ok_p}}
    return out


def why_undefined(res: dict) -> list[str]:
    out = []
    if res['n_labelled'] < MIN_LABELLED:
        out.append(f'Рішень із визначеним результатом {res["n_labelled"]} < {MIN_LABELLED}: H і J* не обчислюються.')
    if res['pairs_comparable'] < MIN_PAIRS:
        out.append(f'Зіставних пар (s ≥ τ₁) з визначеними результатами {res["pairs_comparable"]} < {MIN_PAIRS}: D, A і J* '
                   'не обчислюються.')
    return out


# ───────────────────────────── внесок справ, бутстреп, чутливість ─────────────────────────────
def contributions(cases: list[CaseVec], pairs: PairSet, base: dict, *, tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2,
                  weights=DEFAULT_WEIGHTS, limit: int | None = None) -> list[dict]:
    """Вилучення по одній справі (leave-one-out): ΔJ = J*(усі) − J*(без справи); + розбіжні пари зі справою.
    Обчислюється аналітично за лічильниками пар кожної справи — O(пар + n), без повторного перебору."""
    p1, q1, p2, q2 = Counter(), Counter(), Counter(), Counter()
    for i, j, s, disc in pairs.edges:
        if s < tau1:
            continue
        for x in (i, j):
            p1[x] += 1
            q1[x] += disc
            if s >= tau2:
                p2[x] += 1
                q2[x] += disc
    n1, d1, n2, d2 = pairs.counts(tau1, tau2)
    cats = Counter(c.outcome for c in cases if c.labelled)
    n_lab = sum(cats.values())
    out = []
    for k, c in enumerate(cases):
        if not c.labelled:
            continue
        cc = cats.copy()
        cc[c.outcome] -= 1
        h, _, _ = entropy(+cc)
        ok_h = n_lab - 1 >= MIN_LABELLED
        h = h if ok_h else None
        m1 = n1 - p1[k]
        d = (d1 - q1[k]) / m1 if ok_h and m1 >= MIN_PAIRS else None
        a = (d2 - q2[k]) / m1 if ok_h and m1 >= MIN_PAIRS else None
        j_ = _combine(h, d, a, weights)
        dj = (base['J'] - j_) if base['J'] is not None and j_ is not None else None
        out.append({'case_id': c.id, 'case_number': c.case_number, 'court': c.court, 'date': c.date, 'outcome': c.outcome,
                    'pairs': p1[k], 'discordant_pairs': q1[k],
                    'delta_J': None if dj is None else round(dj, 4),
                    'delta_D': None if base['D'] is None or d is None else round(base['D'] - d, 5),
                    'delta_H': None if base['H'] is None or h is None else round(base['H'] - h, 5)})
    out.sort(key=lambda x: (-(abs(x['delta_J']) if x['delta_J'] is not None else -1), -x['discordant_pairs'], x['case_id']))
    return out[:limit] if limit else out


def bootstrap(cases: list[CaseVec], pairs: PairSet, *, tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2, weights=DEFAULT_WEIGHTS,
              n_boot: int = 1000, seed: int = DEFAULT_SEED, level: float = 0.95) -> dict:
    """Бутстреп за справами (кластерний): справи вибираються з поверненням; пари між копіями тієї самої справи
    не враховуються (кратності множаться лише для різних справ). Перцентильні інтервали."""
    rng = random.Random(seed)
    n = len(cases)
    vals = {'H': [], 'D': [], 'A': [], 'J': []}
    defined = 0
    for _ in range(n_boot):
        mult = [0] * n
        for idx in rng.choices(range(n), k=n):
            mult[idx] += 1
        r = indicators(cases, pairs, tau1=tau1, tau2=tau2, weights=weights, mult=mult)
        if r['J'] is not None:
            defined += 1
        for key in vals:
            if r[key] is not None:
                vals[key].append(r[key])
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    ci = {}
    for key, xs in vals.items():
        if len(xs) >= max(20, n_boot // 5):
            xs.sort()
            ci[key] = (round(_quantile(xs, lo_q), 5), round(_quantile(xs, hi_q), 5))
        else:
            ci[key] = None
    return {'method': 'кластерний бутстреп за справами, перцентильний інтервал', 'n_boot': n_boot, 'seed': seed,
            'level': level, 'ci': ci, 'share_defined': round(defined / n_boot, 4) if n_boot else 0.0}


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float('nan')
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


ALT_WEIGHTS = {'рівні (1/3)': (1 / 3, 1 / 3, 1 / 3), '0.60/0.30/0.10': (0.60, 0.30, 0.10), '0.40/0.40/0.20': (0.40, 0.40, 0.20),
               'лише D': (0.0, 1.0, 0.0)}
TAU1_GRID = (0.55, 0.60, 0.65, 0.70, 0.75)
TAU2_GRID = (0.80, 0.85, 0.90)


def sensitivity(cases: list[CaseVec], *, pairs_by_method: dict, tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2,
                weights=DEFAULT_WEIGHTS) -> dict:
    rows = []
    base_pairs = pairs_by_method['concepts']
    for t1 in TAU1_GRID:
        for t2 in TAU2_GRID:
            if t2 <= t1:
                continue
            r = indicators(cases, base_pairs, tau1=t1, tau2=t2, weights=weights)
            rows.append({'factor': 'пороги', 'variant': f'τ₁={t1:.2f}, τ₂={t2:.2f}', 'J': _r(r['J']), 'D': _r(r['D']),
                         'A': _r(r['A']), 'pairs': r['pairs_comparable']})
    for name, w in ALT_WEIGHTS.items():
        r = indicators(cases, base_pairs, tau1=tau1, tau2=tau2, weights=w)
        rows.append({'factor': 'ваги', 'variant': name, 'J': _r(r['J']), 'D': _r(r['D']), 'A': _r(r['A']),
                     'pairs': r['pairs_comparable']})
    if 'text' in pairs_by_method:
        r = indicators(cases, pairs_by_method['text'], tau1=tau1, tau2=tau2, weights=weights)
        rows.append({'factor': 'метод схожості', 'variant': 'текстова (Жаккар основ слів) — інша шкала', 'J': _r(r['J']),
                     'D': _r(r['D']), 'A': _r(r['A']), 'pairs': r['pairs_comparable']})
    for name, keep in (('лише звірені з першоджерелом', lambda c: c.verification in VERIFIED),
                       ('лише повні тексти', lambda c: c.text_len >= FULL_TEXT_MIN)):
        sub = [c for c in cases if keep(c)]
        if len(sub) == len(cases):
            rows.append({'factor': 'дані', 'variant': name + ' (= уся когорта)', 'J': None, 'D': None, 'A': None, 'pairs': None})
            continue
        sp = build_pairs(sub, method='concepts', min_tau=min(TAU1_GRID))
        r = indicators(sub, sp, tau1=tau1, tau2=tau2, weights=weights)
        rows.append({'factor': 'дані', 'variant': f'{name} (n={len(sub)})', 'J': _r(r['J']), 'D': _r(r['D']), 'A': _r(r['A']),
                     'pairs': r['pairs_comparable']})
    js = [x['J'] for x in rows if x['J'] is not None and x['factor'] in ('пороги', 'ваги')]
    rng_ = (min(js), max(js)) if js else None
    verdict = ('недостатньо даних для аналізу чутливості' if not rng_ else
               'стабільний (розмах J* ≤ 10 пунктів)' if rng_[1] - rng_[0] <= 10 else
               'чутливий до параметрів (розмах J* > 10 пунктів) — інтерпретуйте обережно')
    return {'rows': rows, 'J_range': rng_, 'verdict': verdict}


def _r(x, nd=4):
    return None if x is None else round(x, nd)


# ───────────────────────────── попередження про зміщення вибірки ─────────────────────────────
def sampling_warnings(cases: list[CaseVec], *, excluded_unknown: int = 0, excluded_demo: int = 0) -> list[str]:
    out = []
    n = len(cases)
    if not n:
        return ['Когорта порожня.']
    lab = [c for c in cases if c.labelled]
    if n < 30:
        out.append(f'Мала когорта (n = {n}): інтервали широкі, висновки нестійкі.')
    unk = n - len(lab)
    if unk / n > 0.2:
        out.append(f'Результат не визначено у {unk} з {n} рішень ({unk / n:.0%}) — вони не входять в індикатори; '
                   'якщо визначення результату систематично не вдається для певного типу справ, можливе зміщення.')
    courts = Counter(c.court for c in cases if c.court)
    if courts and courts.most_common(1)[0][1] / n > 0.6 and len(courts) > 1:
        c, k = courts.most_common(1)[0]
        out.append(f'Понад 60% когорти — один суд («{c}», {k} з {n}): когорта не репрезентує практику загалом.')
    years = Counter((c.date or '')[:4] for c in cases if c.date)
    if years and years.most_common(1)[0][1] / n > 0.6 and len(years) > 1:
        y, k = years.most_common(1)[0]
        out.append(f'Понад 60% рішень за один рік ({y}): часова динаміка не оцінюється.')
    ver = sum(1 for c in cases if c.verification in VERIFIED)
    if ver / n < 0.1:
        out.append(f'Звірено з першоджерелом лише {ver} з {n} рішень: метадані й результати визначено автоматично.')
    short = sum(1 for c in cases if c.text_len < FULL_TEXT_MIN)
    if short:
        out.append(f'{short} рішень без повного тексту (метадані/короткий опис): профіль ознак неповний.')
    inst = {('first' if c.outcome in FIRST_INSTANCE else 'review' if c.outcome in REVIEW else 'other') for c in lab}
    if {'first', 'review'} <= inst:
        out.append('Когорта змішує результати першої інстанції і перегляду (апеляції/касації): категорії результатів '
                   'непорівнянні. Оберіть одну інстанцію в конструкторі когорт.')
    no_code = sum(1 for c in cases if c.article and not c.code)
    if no_code:
        out.append(f'У {no_code} рішень кодекс норми не визначено — зіставність за нормою неповна.')
    if excluded_demo:
        out.append(f'Виключено {excluded_demo} ДЕМО-записів (синтетичні дані не змішуються з реальними).')
    return out


# ───────────────────────────── збір когорти і повний звіт ─────────────────────────────
def case_vectors(engine, case_ids: list[int], *, demo: bool = False) -> list[CaseVec]:
    corpus = engine.corpus(demo)
    rows = corpus.rows(case_ids)
    cmap = corpus.concept_map(case_ids)
    out = []
    for cid in case_ids:
        r = rows.get(cid)
        if r is None:
            continue
        prof = r.get('profile')
        fact = (getattr(prof, 'fact_text', '') or '') if prof is not None else ''
        content = '|'.join(str(x) for x in (r.get('text_sha', ''), r.get('outcome_group', ''), r.get('primary_code', ''),
                                             r.get('primary_article', ''), r.get('primary_part', ''),
                                             json.dumps(cmap.get(cid, {}), sort_keys=True)))
        out.append(CaseVec(id=cid, case_number=r.get('case_number') or '', court=r.get('court') or '',
                           date=r.get('decision_date') or '', code=r.get('primary_code') or '',
                           article=r.get('primary_article') or '', part=r.get('primary_part') or '',
                           instance=r.get('instance') or '', outcome=r.get('outcome_group') or 'unknown',
                           concepts=dict(cmap.get(cid, {})), stems=_stems(fact or (r.get('text') or '')[:6000]),
                           verification=r.get('verification') or 'unverified', text_len=int(r.get('text_len') or 0),
                           is_demo=bool(r.get('is_demo')), content=hashlib.sha256(content.encode()).hexdigest()[:16]))
    return out


def fingerprint(cases: list[CaseVec]) -> str:
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda x: x.id):
        h.update(f'{c.id}:{c.content};'.encode())
    return h.hexdigest()


@dataclass
class JurimetryReport:
    scope: str
    n: int
    params: dict
    result: dict
    undefined_reasons: list
    ci: dict | None
    sensitivity: dict | None
    contributions: list
    warnings: list
    pairs_info: dict
    fingerprint: str
    case_ids: list
    definitions: dict = field(default_factory=lambda: INDICATORS)
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def reproducibility(self) -> dict:
        """Пакет відтворюваності: параметри, seed, відбиток даних, ідентифікатори справ, результати."""
        return {'software': {'app': 'JuriMetrics 21.0', 'module': 'jurimetrics_ai.autonomous_engine.jurimetry',
                             'algorithm_version': ALGORITHM_VERSION},
                'scope': self.scope, 'params': self.params, 'case_ids': self.case_ids, 'data_fingerprint': self.fingerprint,
                'result': {k: self.result.get(k) for k in ('n_labelled', 'H', 'D', 'A', 'A_conditional', 'J',
                                                           'pairs_comparable', 'pairs_discordant', 'pairs_strong')},
                'ci': self.ci, 'contributions_top': self.contributions[:50]}


def analyze(engine, case_ids: list[int], *, demo: bool = False, scope: str = '', tau1=DEFAULT_TAU1, tau2=DEFAULT_TAU2,
            weights=DEFAULT_WEIGHTS, n_boot: int = 1000, seed: int = DEFAULT_SEED, with_sensitivity: bool = True,
            with_contributions: bool = True, method: str = 'concepts') -> JurimetryReport:
    all_cases = case_vectors(engine, case_ids, demo=demo)
    excluded_demo = 0
    if not demo:
        excluded_demo = sum(1 for c in all_cases if c.is_demo)
        all_cases = [c for c in all_cases if not c.is_demo]
    cases = sorted(all_cases, key=lambda c: c.id)
    sub_note = ''
    if len(cases) > MAX_CASES:
        full_n = len(cases)
        cases = sorted(random.Random(seed).sample(cases, MAX_CASES), key=lambda c: c.id)
        sub_note = (f'Когорта містить {full_n} рішень; індикатори обчислено на детермінованій випадковій підвибірці '
                    f'{MAX_CASES} рішень (seed {seed}) — повний перебір пар для такої когорти завеликий для офлайн-обчислення.')
    pairs = build_pairs(cases, method=method, min_tau=min(TAU1_GRID + (tau1,)))
    if n_boot and pairs.edges:
        n_boot = min(n_boot, max(100, BOOT_BUDGET // len(pairs.edges)))
    base = indicators(cases, pairs, tau1=tau1, tau2=tau2, weights=weights)
    params = {'tau1': tau1, 'tau2': tau2, 'weights': list(weights), 'method': method, 'n_boot': n_boot, 'seed': seed,
              'min_labelled': MIN_LABELLED, 'min_pairs': MIN_PAIRS, 'min_concepts': MIN_CONCEPTS, 'demo': demo}
    ci = bootstrap(cases, pairs, tau1=tau1, tau2=tau2, weights=weights, n_boot=n_boot, seed=seed) if n_boot and base['J'] is not None else None
    sens = None
    if with_sensitivity and base['n_labelled'] >= MIN_LABELLED:
        alt = 'text' if method == 'concepts' else 'concepts'
        by_method = {method: pairs, alt: build_pairs(cases, method=alt, min_tau=min(TAU1_GRID))}
        if method != 'concepts':
            by_method = {'concepts': by_method['concepts'], 'text': pairs}
        sens = sensitivity(cases, pairs_by_method=by_method, tau1=tau1, tau2=tau2, weights=weights)
    contrib = contributions(cases, pairs, base, tau1=tau1, tau2=tau2, weights=weights) if with_contributions else []
    pinfo = {'total_labelled_pairs': pairs.total_pairs, 'not_comparable_by_norm': dict(pairs.gates),
             'insufficient_profile': pairs.insufficient, 'evaluated_min_tau': min(TAU1_GRID + (tau1,))}
    notes = ['Розбіжність результатів у схожих справах — кандидат для експертної перевірки, а не доказ незаконності чи корупції.',
             'Схожість не використовує результат справи; результати порівнюються лише після відбору зіставних пар.']
    if sub_note:
        notes.insert(0, sub_note)
    if pairs.insufficient:
        notes.append(f'{pairs.insufficient} пар не оцінено: у профілі однієї зі справ менше {MIN_CONCEPTS} розпізнаних ознак.')
    return JurimetryReport(scope=scope or f'{len(cases)} рішень', n=len(cases), params=params, result=base,
                           undefined_reasons=why_undefined(base), ci=ci, sensitivity=sens, contributions=contrib,
                           warnings=sampling_warnings(cases, excluded_demo=excluded_demo), pairs_info=pinfo,
                           fingerprint=fingerprint(cases), case_ids=[c.id for c in cases], notes=notes)


def verify_reproducibility(engine, package: dict, *, demo: bool = False) -> dict:
    """Повторне обчислення з пакета відтворюваності: чи збігаються дані і результати."""
    p = package.get('params') or {}
    rep = analyze(engine, list(package.get('case_ids') or []), demo=demo, scope=package.get('scope', ''),
                  tau1=p.get('tau1', DEFAULT_TAU1), tau2=p.get('tau2', DEFAULT_TAU2),
                  weights=tuple(p.get('weights') or DEFAULT_WEIGHTS), n_boot=p.get('n_boot', 0) or 0,
                  seed=p.get('seed', DEFAULT_SEED), with_sensitivity=False, with_contributions=False,
                  method=p.get('method', 'concepts'))
    same_data = rep.fingerprint == package.get('data_fingerprint')
    diffs = {}
    for k, v in (package.get('result') or {}).items():
        now = rep.result.get(k)
        if (v is None) != (now is None) or (v is not None and abs(float(v) - float(now)) > 1e-9):
            diffs[k] = {'було': v, 'зараз': now}
    if package.get('ci') and rep.ci:
        was = json.loads(json.dumps(package['ci'].get('ci')))
        now_ci = json.loads(json.dumps(rep.ci['ci']))
        if was != now_ci:
            diffs['ci'] = {'було': was, 'зараз': now_ci}
    return {'reproduced': same_data and not diffs, 'same_data': same_data, 'differences': diffs,
            'missing_cases': sorted(set(package.get('case_ids') or []) - set(rep.case_ids))}


__all__ = ['INDICATORS', 'analyze', 'verify_reproducibility', 'JurimetryReport', 'build_pairs', 'indicators', 'entropy',
           'bootstrap', 'contributions', 'sensitivity', 'similarity', 'norm_gate', 'concept_similarity', 'CaseVec',
           'sampling_warnings', 'case_vectors', 'fingerprint', 'ALGORITHM_VERSION']
