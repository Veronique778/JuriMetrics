"""JuriMetrics V27 · Математичне ядро правової невизначеності (JUI-27).

Чотири РІЗНІ величини, які не змішуються в одне середнє (у JUI v22 H, Ṽ і C усереднювалися, хоча мають різну природу і
різні шкали — див. audit_jui_v22):

  1. Невизначеність судової практики (алеаторна, U_P) — наскільки різні результати ухвалюють суди в однотипних справах.
     Y — група результату, p — розподіл результатів у блоці «категорія × інстанція (× норма)».
     Байєсова оцінка: p ~ Dirichlet(n + α) (α = 1/2 — апріорі Джеффріса); U_P = E[H(p)] / ln K, де
         E[H(p)] = ψ(A + 1) − Σₖ (aₖ / A) · ψ(aₖ + 1),   aₖ = nₖ + α,  A = Σ aₖ   (точна формула для Діріхле).
     Довірчий (апостеріорний) інтервал — вибірки з Діріхле; частотний — бутстреп; плюс Міллер — Медов для порівняння.
  2. Невизначеність через недостатність даних (епістемна щодо розподілу, U_D) — взаємна інформація між результатом
     наступної справи і невідомим p (BALD):  U_D = H(E[p]) − E[H(p)] ≥ 0;  зменшується ≈ (K − 1) / (2A).
     Тотожність:  H_pred = H(E[p]) = E[H(p)] + U_D  — ПРОГНОЗНА ентропія розкладається ТОЧНО на U_P і U_D.
     Ефективний розмір вибірки n_eff — з урахуванням кількох рішень однієї справи (кластери) і внутрішньокластерної кореляції.
  3. Невизначеність через невідомі обставини (U_F) — скільки невизначеності зникло б, якби обставину F було відомо:
         IG(F | відомі) = H(Y | відомі) − Σ_f P(f | відомі) · H(Y | відомі, F = f)  (= I(Y; F | відомі) ≥ 0).
     Ланцюгове правило: H(Y | відомі) = E_F[H(Y | відомі, F)] + I(Y; F | відомі) — теж точний розклад.
  4. Невизначеність прогнозу нейромережі (U_M) — інша випадкова величина (мітка, яку пропонує модель): прогнозна
     ентропія, max p, відступ, калібрування (ECE), за наявності — MC-dropout BALD. НЕ додається до U_P / U_D / U_F.

Розклад неоднорідності практики за чинниками (та сама шкала — біти, тому складання обґрунтоване ланцюговим правилом):
     H(Y) = I(Y; X) + H(Y | X),   частка, пояснена чинником X:  R_X = I(Y; X) / H(Y) ∈ [0, 1]
   X = суд (I(Y; Суд) — це зважена дивергенція Дженсена — Шеннона між розподілами судів), X = період (часова
   динаміка), X = обставина. Значущість — перестановочний тест (перемішування X), зсув оцінки MI — поправка
   Міллера — Медова й перестановочна нульова оцінка.

Статистична оцінка не є юридичним висновком і не доводить порушень. Мінімальні розміри: n < MIN_N — величина
не обчислюється («недостатньо даних»), а не прирівнюється до 0.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

VERSION = 'jui-27.0.0'
MIN_N = 30
ALPHA = 0.5


# ───────────────────────── спецфункції ─────────────────────────
def digamma(x):
    """ψ(x) для x > 0: рекурентне зсування до x ≥ 6 і асимптотичний ряд (похибка < 1e-12)."""
    x = np.asarray(x, dtype=np.float64)
    res = np.zeros_like(x)
    y = x.copy()
    while True:
        m = y < 6
        if not m.any():
            break
        res[m] -= 1.0 / y[m]
        y[m] += 1.0
    f = 1.0 / (y * y)
    res += np.log(y) - 0.5 / y - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f * (1 / 240 - f / 132))))
    return res


def _H(p) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# ───────────────────────── ентропія і Діріхле ─────────────────────────
def counts_vec(labels, groups) -> np.ndarray:
    c = Counter(labels)
    return np.array([c.get(g, 0) for g in groups], dtype=np.float64)


def entropy_plugin(n: np.ndarray) -> float:
    N = n.sum()
    return _H(n / N) if N else float('nan')


def entropy_mm(n: np.ndarray) -> float:
    N = n.sum()
    return entropy_plugin(n) + (np.count_nonzero(n) - 1) / (2 * N) if N else float('nan')


def expected_entropy_dirichlet(a: np.ndarray) -> float:
    A = a.sum()
    return float(digamma(A + 1) - (a / A * digamma(a + 1)).sum())


def dirichlet_block(n: np.ndarray, *, alpha: float = ALPHA, samples: int = 4000, seed: int = 27) -> dict:
    """U_P (алеаторна) і U_D (епістемна) для одного блоку; усе нормовано на ln K."""
    K = len(n)
    a = n + alpha
    lnK = math.log(K)
    EH = expected_entropy_dirichlet(a)
    Hpred = _H(a / a.sum())
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(a, size=samples)
    Hs = -(np.where(P > 0, P * np.log(np.clip(P, 1e-300, None)), 0)).sum(1) / lnK
    return {'K': K, 'n': int(n.sum()), 'alpha': alpha,
            'U_P': round(EH / lnK, 4), 'U_P_cri95': [round(float(np.quantile(Hs, .025)), 4), round(float(np.quantile(Hs, .975)), 4)],
            'U_D': round((Hpred - EH) / lnK, 5), 'H_pred': round(Hpred / lnK, 4),
            'U_D_nonnegative': bool(Hpred - EH >= -1e-12),
            'H_plugin': round(entropy_plugin(n) / lnK, 4), 'H_mm': round(float(min(1.0, entropy_mm(n) / lnK)), 4),
            'posterior_mean_p': [round(float(x), 4) for x in a / a.sum()],
            'formula': 'U_P = [ψ(A+1) − Σ aₖ/A·ψ(aₖ+1)] / ln K;  U_D = [H(a/A) − E H(p)] / ln K;  aₖ = nₖ + α'}


def bootstrap_entropy(labels, groups, *, B: int = 1000, seed: int = 27) -> list[float]:
    y = np.array([groups.index(v) for v in labels])
    K = len(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        s = np.bincount(y[rng.integers(0, len(y), len(y))], minlength=K)
        vals.append(_H(s / s.sum()) / math.log(K))
    return [round(float(np.quantile(vals, .025)), 4), round(float(np.quantile(vals, .975)), 4)]


def gini_simpson(n: np.ndarray) -> float:
    p = n / n.sum()
    return float(1 - (p * p).sum())


# ───────────────────────── інформація між результатом і чинником ─────────────────────────
def _codes(v):
    keys = {}
    return np.array([keys.setdefault(x, len(keys)) for x in v]), len(keys)


def mutual_information(y, x) -> dict:
    """I(Y;X), H(Y), H(Y|X) у натах; поправка Міллера — Медова для I (зсув ≈ (|Y|−1)(|X|−1)/2N)."""
    yc, ky = _codes(y)
    xc, kx = _codes(x)
    N = len(yc)
    T = np.zeros((kx, ky))
    np.add.at(T, (xc, yc), 1)
    py = T.sum(0) / N
    Hy = _H(py)
    Hyx = sum((T[i].sum() / N) * _H(T[i] / T[i].sum()) for i in range(kx) if T[i].sum())
    I = Hy - Hyx
    r = int(np.count_nonzero(T.sum(1)))
    c = int(np.count_nonzero(T.sum(0)))
    I_mm = I - (r - 1) * (c - 1) / (2 * N)
    return {'H_Y': Hy, 'H_Y_given_X': Hyx, 'I': I, 'I_mm': max(0.0, I_mm), 'levels_x': r, 'levels_y': c, 'n': N,
            'R': (I / Hy) if Hy > 0 else None, 'R_mm': (max(0.0, I_mm) / Hy) if Hy > 0 else None}


def permutation_mi(y, x, *, B: int = 500, seed: int = 27) -> dict:
    """p-значення перестановочного тесту для I(Y;X) і нульова оцінка зсуву E₀[I]."""
    base = mutual_information(y, x)['I']
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=object)
    null = np.array([mutual_information(y, x[rng.permutation(len(x))])['I'] for _ in range(B)])
    return {'I': base, 'null_mean': float(null.mean()), 'I_minus_null': max(0.0, base - float(null.mean())),
            'p_value': float((1 + (null >= base).sum()) / (B + 1)), 'B': B}


def factor_share(y, x, *, min_level_n: int = 10, B: int = 500, seed: int = 27) -> dict | None:
    """R_X = I(Y;X)/H(Y) — частка невизначеності практики, пояснена чинником X (рівні з n < min_level_n — в «інші»)."""
    cnt = Counter(x)
    xx = [v if cnt[v] >= min_level_n else '__інші__' for v in x]
    if len(set(xx)) < 2 or len(y) < MIN_N:
        return None
    mi = mutual_information(y, xx)
    pm = permutation_mi(y, xx, B=B, seed=seed)
    Hy = mi['H_Y']
    return {'H_Y_nats': round(Hy, 4), 'I_nats': round(mi['I'], 4), 'R': round(mi['R'], 4) if mi['R'] is not None else None,
            'R_debiased': round(pm['I_minus_null'] / Hy, 4) if Hy > 0 else None, 'R_mm': round(mi['R_mm'], 4) if mi['R_mm'] is not None else None,
            'p_value_permutation': round(pm['p_value'], 4), 'levels': mi['levels_x'], 'n': mi['n'], 'min_level_n': min_level_n,
            'note': 'I(Y;X) — зважена дивергенція Дженсена — Шеннона між розподілами результатів у рівнях X'}


# ───────────────────────── ефективний розмір вибірки ─────────────────────────
def n_eff(labels, clusters) -> dict:
    """Кілька рішень однієї справи не є незалежними. n_eff (Kish) з вагами 1/m_c і n_eff через ICC:
       deff = 1 + (m̄* − 1)·ρ,  ρ — внутрішньокластерна кореляція індикаторів результату (ANOVA-оцінка, усереднена по класах)."""
    by = defaultdict(list)
    for y, c in zip(labels, clusters):
        by[c].append(y)
    m = np.array([len(v) for v in by.values()], dtype=np.float64)
    N, C = m.sum(), len(m)
    w_sum, w2 = C, (1.0 / m).sum()
    kish = (w_sum ** 2) / w2 if w2 else 0.0
    groups = sorted(set(labels))
    rhos = []
    m0 = (N - (m * m).sum() / N) / (C - 1) if C > 1 else 1.0
    for g in groups:
        ind = {c: np.array([1.0 if v == g else 0.0 for v in vs]) for c, vs in by.items()}
        mean = sum(v.sum() for v in ind.values()) / N
        msb = sum(len(v) * (v.mean() - mean) ** 2 for v in ind.values()) / max(C - 1, 1)
        msw = sum(((v - v.mean()) ** 2).sum() for v in ind.values()) / max(N - C, 1)
        den = msb + (m0 - 1) * msw
        if den > 0:
            rhos.append((msb - msw) / den)
    multi = int((m >= 2).sum())
    estimable = multi >= 30
    rho = float(np.clip(np.mean(rhos), 0, 1)) if (rhos and estimable) else None
    m_star = (m * m).sum() / N
    deff = 1 + (m_star - 1) * (rho if rho is not None else 0.0)
    return {'n': int(N), 'clusters': C, 'clusters_with_several_decisions': multi, 'n_eff_kish': round(kish, 1),
            'icc': round(rho, 4) if rho is not None else None, 'design_effect': round(deff, 4), 'n_eff_icc': round(N / deff, 1),
            'mean_cluster_size': round(N / C, 3),
            'note': None if estimable else ('ICC не оцінюється: менше 30 справ з кількома рішеннями; n_eff ≈ n (майже-дублікати '
                                            'вже вилучено чистим поділом)')}


# ───────────────────────── часова динаміка ─────────────────────────
def mann_kendall(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return {'n': n, 'S': None, 'z': None, 'p_value': None}
    S = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, ties = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(t * (t - 1) * (2 * t + 5) for t in ties)) / 18
    z = (S - np.sign(S)) / math.sqrt(var) if var > 0 and S != 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {'n': n, 'S': int(S), 'z': round(float(z), 3), 'p_value': round(p, 4)}


def _period(d: str, period: str) -> str:
    if period == 'year':
        return d[:4]
    if period == 'month':
        return d[:7]
    return f'{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}'


def temporal(labels, dates, groups, *, period: str = 'month', min_n: int = MIN_N, alpha: float = ALPHA) -> dict:
    per = defaultdict(list)
    for y, d in zip(labels, dates):
        if d:
            per[_period(d, period)].append(y)
    rows = []
    for k in sorted(per):
        v = per[k]
        if len(v) >= min_n:
            b = dirichlet_block(counts_vec(v, groups), alpha=alpha, samples=1000)
            rows.append({'period': k, 'n': len(v), 'U_P': b['U_P'], 'U_P_cri95': b['U_P_cri95'],
                         'distribution': dict(zip(groups, [round(float(x), 4) for x in counts_vec(v, groups) / len(v)]))})
    pts = [(y, _period(d, period)) for y, d in zip(labels, dates) if d]
    share = factor_share([a for a, _ in pts], [b for _, b in pts], min_level_n=min_n) if pts else None
    return {'period': period, 'periods': rows, 'trend_mann_kendall_U_P': mann_kendall([r['U_P'] for r in rows]),
            'share_explained_by_time': share}


# ───────────────────────── невідомі обставини ─────────────────────────
def circumstance_gain(labels, facts: list[dict], groups, *, known: dict | None = None, min_n: int = MIN_N,
                      alpha: float = ALPHA) -> dict:
    """facts[i] — {обставина: значення} для рішення i (значення відомі з тексту; відсутній ключ = невідомо в тексті).
    known — обставини запиту користувача. Для кожної НЕвідомої обставини F: IG = H(Y|відомі) − E_f H(Y|відомі, F=f),
    оцінки на підвибірці рішень, що збігаються з відомими обставинами; ентропії — апостеріорні (Діріхле)."""
    known = known or {}
    idx = [i for i, f in enumerate(facts) if all(f.get(k) == v for k, v in known.items())]
    lnK = math.log(len(groups))
    if len(idx) < min_n:
        return {'n_matching': len(idx), 'status': f'недостатньо рішень з такими самими відомими обставинами ({len(idx)} < {min_n})'}
    base_n = counts_vec([labels[i] for i in idx], groups)
    H0 = expected_entropy_dirichlet(base_n + alpha)
    names = sorted({k for i in idx for k in facts[i]} - set(known))
    out = []
    for F in names:
        sub = [i for i in idx if F in facts[i]]
        if len(sub) < min_n:
            continue
        vals = Counter(facts[i][F] for i in sub)
        HF = 0.0
        ok = True
        detail = {}
        for v, cnt in vals.items():
            if cnt < 5:
                ok = False
                break
            nv = counts_vec([labels[i] for i in sub if facts[i][F] == v], groups)
            hv = expected_entropy_dirichlet(nv + alpha)
            HF += cnt / len(sub) * hv
            detail[str(v)] = {'n': cnt, 'U_P': round(hv / lnK, 4)}
        if not ok or len(vals) < 2:
            continue
        Hsub = expected_entropy_dirichlet(counts_vec([labels[i] for i in sub], groups) + alpha)
        out.append({'circumstance': F, 'n_known_in_texts': len(sub), 'coverage': round(len(sub) / len(idx), 4),
                    'IG': round(max(0.0, Hsub - HF) / lnK, 4), 'U_P_if_unknown': round(Hsub / lnK, 4), 'by_value': detail})
    out.sort(key=lambda r: -r['IG'])
    return {'n_matching': len(idx), 'U_P_given_known': round(H0 / lnK, 4), 'known': known, 'unknown_circumstances': out,
            'note': ('IG — очікуване зменшення невизначеності практики, якби обставину було відомо (I(Y;F|відомі)); асоціація, '
                     'не причинність; значення обставин — з текстів рішень (правила), не експертна розмітка')}


# ───────────────────────── невизначеність моделі ─────────────────────────
def model_uncertainty(P: np.ndarray, y: np.ndarray | None = None, *, bins: int = 15, mc: np.ndarray | None = None) -> dict:
    """P — (n × K) прогнозні ймовірності моделі; mc — (S × n × K) вибірки MC-dropout (необов'язково)."""
    K = P.shape[1]
    H = -(np.where(P > 0, P * np.log(np.clip(P, 1e-300, None)), 0)).sum(1) / math.log(K)
    srt = np.sort(P, 1)
    out = {'predictive_entropy_mean': round(float(H.mean()), 4), 'max_p_mean': round(float(srt[:, -1].mean()), 4),
           'margin_mean': round(float((srt[:, -1] - srt[:, -2]).mean()), 4)}
    if y is not None:
        conf, pred = P.max(1), P.argmax(1)
        ece = 0.0
        for b in range(bins):
            m = (conf > b / bins) & (conf <= (b + 1) / bins)
            if m.any():
                ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
        out.update({'accuracy': round(float((pred == y).mean()), 4), 'ece': round(float(ece), 4)})
    if mc is not None:
        Pm = mc.mean(0)
        Hm = -(np.where(Pm > 0, Pm * np.log(np.clip(Pm, 1e-300, None)), 0)).sum(1)
        EH = -(np.where(mc > 0, mc * np.log(np.clip(mc, 1e-300, None)), 0)).sum(2).mean(0)
        out['bald_epistemic_mean'] = round(float((Hm - EH).mean() / math.log(K)), 5)
    return out


# ───────────────────────── повний аналіз блоку ─────────────────────────
def analyze_block(rows: list[dict], groups: list[str], *, min_court_n: int = 10, alpha: float = ALPHA, B: int = 300,
                  seed: int = 27, period: str = 'month') -> dict:
    """rows: [{'y', 'court', 'date', 'case', 'facts': {}}] з ВІДОМИМ результатом. Усі чотири величини — окремо."""
    y = [r['y'] for r in rows]
    n = len(y)
    if n < MIN_N:
        return {'n': n, 'status': f'недостатньо даних (n={n} < {MIN_N}) — величини не обчислюються'}
    nv = counts_vec(y, groups)
    res = {'n': n, 'groups': groups, 'practice': dirichlet_block(nv, alpha=alpha, seed=seed)}
    res['practice']['bootstrap_ci95_H_plugin'] = bootstrap_entropy(y, groups, B=B, seed=seed)
    res['practice']['gini_simpson'] = round(gini_simpson(nv), 4)
    res['data_insufficiency'] = {'U_D': res['practice']['U_D'], 'cri95_width': round(res['practice']['U_P_cri95'][1] - res['practice']['U_P_cri95'][0], 4),
                                 **n_eff(y, [r.get('case') or i for i, r in enumerate(rows)])}
    res['between_courts'] = factor_share(y, [r.get('court') or '?' for r in rows], min_level_n=min_court_n, B=B, seed=seed)
    res['temporal'] = temporal(y, [r.get('date') for r in rows], groups, alpha=alpha, period=period)
    res['circumstances'] = circumstance_gain(y, [r.get('facts') or {} for r in rows], groups, alpha=alpha)
    return res


def sensitivity(rows: list[dict], groups: list[str], *, merge: dict | None = None) -> dict:
    """Як змінюються величини від параметрів: апріорі α, поріг суду, групування результатів, включення «невідомих»."""
    y = [r['y'] for r in rows]
    out = {'alpha': {}, 'min_court_n': {}, 'grouping': {}}
    for a in (0.0001, 0.5, 1.0):
        b = dirichlet_block(counts_vec(y, groups), alpha=a, samples=500)
        out['alpha'][str(a)] = {'U_P': b['U_P'], 'U_D': b['U_D']}
    for m in (5, 10, 20, 50):
        fs = factor_share(y, [r.get('court') or '?' for r in rows], min_level_n=m, B=100)
        out['min_court_n'][str(m)] = None if fs is None else {'R': fs['R'], 'R_debiased': fs['R_debiased'], 'levels': fs['levels']}
    if merge:
        y2 = [merge.get(v, v) for v in y]
        g2 = sorted(set(merge.get(g, g) for g in groups))
        b = dirichlet_block(counts_vec(y2, g2), samples=500)
        out['grouping'] = {'merged': merge, 'U_P': b['U_P'], 'K': len(g2)}
    return out


def audit_jui_v22(rows: list[dict], groups_module: list[str]) -> dict:
    """Аудит JUI v22 на реальних даних: залежність нормованої ентропії від K (таксономії груп) і Ṽ від порогу суду."""
    from jurimetrics_ai.legal22.jui import chi2_table, entropy_mm as e22
    y = [r['y'] for r in rows]
    c = Counter(y)
    present = sorted(c)
    res = {'H_mm_K_module': round(e22(c, max(2, len(groups_module))), 4), 'K_module': len(groups_module),
           'H_mm_K_present': round(e22(c, max(2, len(present))), 4), 'K_present': len(present)}
    vs = {}
    for m in (5, 10, 20, 50):
        by = defaultdict(Counter)
        for r in rows:
            by[r.get('court')][r['y']] += 1
        el = [v for v in by.values() if sum(v.values()) >= m]
        if len(el) >= 2:
            t = chi2_table([[v.get(g, 0) for g in present] for v in el])
            vs[str(m)] = {'V_corrected': t.get('cramers_v_corrected'), 'courts': len(el)}
    res['V_by_min_court_n'] = vs
    res['issues'] = [
        'JUI v22 = середнє(H_MM, Ṽ, C): компоненти мають різну природу (розсіяння результатів, залежність від суду, частка пар) '
        'і різні шкали — середнє не має імовірнісного тлумачення',
        f'H_MM нормується на ln K, де K — кількість груп МОДУЛЯ ({len(groups_module)}), а не наявних ({len(present)}): значення '
        'залежить від таксономії результатів',
        'Ṽ (Крамер) залежить від порогу n суду і кількості судів; C — від порогу схожості τ',
        'невідомі результати виключаються — якщо пропуски залежать від результату, оцінка зміщена (показується U окремо)',
        'бутстреп-ДІ ентропії на малих n зміщений униз; немає оцінки впливу повторних рішень однієї справи (n_eff)']
    return res
