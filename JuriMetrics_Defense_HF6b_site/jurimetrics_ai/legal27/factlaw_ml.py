"""V27 · JM-FactLaw ML — багатоміткова архітектура: статті (кілька на справу) і результат — ОКРЕМІ задачі, обидві з
обставин; підтримка виправдувальних / закритих справ; калібрування; утримання від прогнозу з гарантією покриття.

  • вхід — обставини (factlaw.facts_of) з передобробкою v263 (без формул кваліфікації і суцільних фраз-назв статей);
  • статті — множина статей КК / КУпАП із резолютивної частини (для обвинувальних — статті, за якими визнано винуватим;
    для інших — статті обвинувачення, названі в резолютивній частині), мультиміткова логістична регресія one-vs-rest;
  • результат — обвинувальний (1 стаття / кілька) / закрито / виправдано / звільнено / інше (factlaw_study.outcome_of);
  • калібрування — температура для результату й поріг-масштабування Платта для статей (на калібрувальній половині val);
  • утримання — split-conformal (Vovk; Angelopoulos & Bates 2021): множина прогнозів з гарантованим покриттям ≥ 1 − α
    на обмінюваних даних; якщо множина містить > 1 результату або порожня — модель УТРИМУЄТЬСЯ від прогнозу;
  • ризик-покриття: точність серед прогнозів, від яких модель не утрималася, за різних порогів.
Звітуються лише DEV-метрики (val). Тест старої вибірки не використовується; незалежний тест — лише за протоколом v263
на нових документах (масового отримання без дозволу немає).
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

OUTCOMES = ('conviction_single', 'conviction_multi', 'closed', 'acquittal', 'released', 'returned', 'other_or_unparsed')


def build(export_path: Path, manifest: dict, *, titles: dict, log=print) -> list[dict]:
    """Документи кримінальних / адмінправопорушень із поділу JM-Category (train / val). test — не використовується."""
    import re
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal26.factlaw_study import outcome_of
    from jurimetrics_ai.legal26.factlaw_v263 import stems_v263, title_phrases
    phrases = title_phrases(titles)
    split = {str(x['doc_id']): p for p in ('train', 'val', 'test') for x in manifest[p]}
    code_rx = re.compile(r'(КК|Кримінальн\w+\s+кодекс|КУпАП|Кодекс\w*\s+України\s+про\s+адміністративні)', re.I)
    out = []
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            sp = split.get(str(r['doc_id']))
            if sp not in ('train', 'val') or str(r.get('justice_kind')) not in ('2', '5'):
                continue
            t = r['text']
            fa = factlaw.facts_of(t)
            if not fa:
                continue
            st = stems_v263(fa, phrases)
            if len(st) < 15:
                continue
            lab = factlaw.label_of(t)
            if lab:
                arts = [f'{lab["code"]}:{a}' for a in lab['all']]
            else:
                ops = list(factlaw._OPERATIVE.finditer(t))
                op = (t[ops[-1].end():] if ops else t[-6000:])[:4000]
                arts = []
                for m in code_rx.finditer(op):
                    code = 'КК' if m.group(1).upper().startswith(('КК', 'КРИМ')) else 'КУпАП'
                    for a in factlaw._arts_in(op[max(0, m.start() - 160):m.start()]):
                        k = f'{code}:{a}'
                        if k not in arts:
                            arts.append(k)
            out.append({'doc_id': str(r['doc_id']), 'split': sp, 'stems': st, 'articles': arts[:6], 'outcome': outcome_of(t)})
    log(f'  FactLaw ML: {len(out)} документів (train/val), статті є в {sum(1 for d in out if d["articles"])}')
    return out


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class OvR:
    """One-vs-rest логістична регресія (L2, Adam, повний градієнт) — мультиміткова."""

    def __init__(self, l2=1e-4, lr=0.05, epochs=300):
        self.l2, self.lr, self.epochs = l2, lr, epochs

    def fit(self, X, Y):
        n, f = X.shape
        k = Y.shape[1]
        rng = np.random.default_rng(27)
        W = rng.normal(0, 0.01, (f, k)).astype(np.float32)
        b = np.zeros(k, np.float32)
        pos = Y.mean(0).clip(1e-3, 1 - 1e-3)
        b[:] = np.log(pos / (1 - pos))
        m = [np.zeros_like(W), np.zeros_like(b)]
        v = [np.zeros_like(W), np.zeros_like(b)]
        for t in range(1, self.epochs + 1):
            G = (_sig(X @ W + b) - Y) / n
            gW, gb = X.T @ G + self.l2 * W, G.sum(0)
            for i, (p, g) in enumerate(((W, gW), (b, gb))):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= self.lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        self.W, self.b = W, b
        return self

    def logits(self, X):
        return X @ self.W + self.b


def conformal_sets(P_cal, y_cal, P_eval, *, alpha: float = 0.1):
    """Split-conformal для класифікації: оцінка невідповідності s = 1 − p(правильного класу);
    q̂ = квантиль рівня ⌈(n+1)(1−α)⌉/n; множина = {k : 1 − p_k ≤ q̂}."""
    n = len(y_cal)
    s = 1 - P_cal[np.arange(n), y_cal]
    q = np.quantile(s, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method='higher')
    return [np.flatnonzero(1 - p <= q) for p in P_eval], float(q)


def run(docs: list[dict], out: Path, *, min_article_docs: int = 15, alpha: float = 0.1, log=print) -> dict:
    from jurimetrics_ai.legal26.deep import macro_f1
    from jurimetrics_ai.legal26.factlaw_experiments import SoftmaxLR, Tfidf
    tr = [d for d in docs if d['split'] == 'train']
    va = [d for d in docs if d['split'] == 'val']
    rng = np.random.default_rng(27)
    perm = rng.permutation(len(va))
    cal = [va[i] for i in perm[:len(va) // 2]]
    ev = [va[i] for i in perm[len(va) // 2:]]
    tf = Tfidf('word', n_max=2, max_features=12000).fit(tr)
    X = {k: tf.transform(v) for k, v in (('tr', tr), ('cal', cal), ('ev', ev))}
    # ── статті (мультиміткова) ──
    cnt = Counter(a for d in tr for a in d['articles'])
    arts = sorted(a for a, c in cnt.items() if c >= min_article_docs)
    ai = {a: i for i, a in enumerate(arts)}

    def Ymat(ds):
        Y = np.zeros((len(ds), len(arts)), np.float32)
        for i, d in enumerate(ds):
            for a in d['articles']:
                if a in ai:
                    Y[i, ai[a]] = 1
        return Y
    Yt, Yc, Ye = Ymat(tr), Ymat(cal), Ymat(ev)
    ovr = OvR().fit(X['tr'], Yt)
    # калібрування: спільна температура для логітів статей (мінімум BCE на cal)
    Zc, Ze = ovr.logits(X['cal']), ovr.logits(X['ev'])
    best = min((float(-(Yc * np.log(_sig(Zc / T) + 1e-9) + (1 - Yc) * np.log(1 - _sig(Zc / T) + 1e-9)).mean()), T)
               for T in (0.5, 0.75, 1, 1.5, 2, 3))
    Tart = best[1]
    thr_grid = np.linspace(0.1, 0.9, 17)
    f1s = []
    for th in thr_grid:
        Pc = _sig(Zc / Tart) >= th
        tp = (Pc & (Yc > 0)).sum()
        f1s.append(2 * tp / max(1, Pc.sum() + (Yc > 0).sum()))
    th = float(thr_grid[int(np.argmax(f1s))])
    Pe = _sig(Ze / Tart) >= th
    tp = (Pe & (Ye > 0)).sum()
    micro_f1 = 2 * tp / max(1, Pe.sum() + (Ye > 0).sum())
    per_f1 = []
    for j in range(len(arts)):
        if Ye[:, j].sum() == 0:
            continue
        t_ = (Pe[:, j] & (Ye[:, j] > 0)).sum()
        per_f1.append(2 * t_ / max(1, Pe[:, j].sum() + Ye[:, j].sum()))
    multi = Ye.sum(1) > 1
    res = {'docs': {'train': len(tr), 'cal': len(cal), 'eval': len(ev)}, 'articles': {
        'labels': len(arts), 'min_docs_per_article': min_article_docs, 'temperature': Tart, 'threshold_from_cal': th,
        'micro_f1': round(float(micro_f1), 4), 'macro_f1_present': round(float(np.mean(per_f1)), 4) if per_f1 else None,
        'subset_accuracy': round(float((Pe == (Ye > 0)).all(1).mean()), 4),
        'multi_article_docs_eval': int(multi.sum()),
        'recall_on_multi_article_docs': round(float(((Pe & (Ye > 0)).sum(1)[multi] / Ye.sum(1)[multi]).mean()), 4) if multi.any() else None}}
    # ── результат (окрема задача) ──
    oi = {o: i for i, o in enumerate(OUTCOMES)}
    yo = {k: np.array([oi[d['outcome']] for d in v]) for k, v in (('tr', tr), ('cal', cal), ('ev', ev))}
    lr = SoftmaxLR(l2=1e-4, class_weight=True).fit(X['tr'], yo['tr'], len(OUTCOMES), X['cal'], yo['cal'])

    def soft(Z, T):
        Z = Z / T
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)
    Zc, Ze = lr.scores(X['cal']), lr.scores(X['ev'])
    Tout = min(((-np.log(soft(Zc, T)[np.arange(len(cal)), yo['cal']] + 1e-12).mean()), T) for T in (0.5, 0.75, 1, 1.5, 2, 3, 4))[1]
    Pc, Pe = soft(Zc, Tout), soft(Ze, Tout)
    pred = Pe.argmax(1)
    from jurimetrics_ai.legal27.uncertainty_core import model_uncertainty
    mu = model_uncertainty(Pe, yo['ev'])
    sets, q = conformal_sets(Pc, yo['cal'], Pe, alpha=alpha)
    cover = float(np.mean([yo['ev'][i] in s for i, s in enumerate(sets)]))
    single = np.array([len(s) == 1 for s in sets])
    acq = yo['ev'] == oi['acquittal']
    res['outcome'] = {'classes': OUTCOMES, 'distribution_eval': dict(Counter(d['outcome'] for d in ev)), 'temperature': Tout,
                      'accuracy': round(float((pred == yo['ev']).mean()), 4), 'macro_f1': round(macro_f1(yo['ev'], pred, len(OUTCOMES)), 4),
                      'acquittal_recall': round(float((pred[acq] == oi['acquittal']).mean()), 4) if acq.any() else None,
                      'calibration': mu,
                      'conformal': {'alpha': alpha, 'q_hat': round(q, 4), 'coverage_eval': round(cover, 4),
                                    'guarantee': f'≥ {1 - alpha:.2f} (за обмінюваності)', 'mean_set_size': round(float(np.mean([len(s) for s in sets])), 3),
                                    'abstain_share': round(float(1 - single.mean()), 4),
                                    'accuracy_when_not_abstaining': round(float((pred[single] == yo['ev'][single]).mean()), 4) if single.any() else None},
                      'risk_coverage': [{'threshold': t, 'coverage': round(float((Pe.max(1) >= t).mean()), 4),
                                         'accuracy': round(float((pred[Pe.max(1) >= t] == yo['ev'][Pe.max(1) >= t]).mean()), 4)
                                         if (Pe.max(1) >= t).any() else None} for t in (0.3, 0.5, 0.7, 0.9)]}
    res['status'] = 'DEV-метрики (val). Тест — лише за протоколом v263 на нових документах; модель не активується.'
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'factlaw_ml.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    log(json.dumps({'articles': {k: res['articles'][k] for k in ('labels', 'micro_f1', 'macro_f1_present', 'subset_accuracy')},
                    'outcome': {k: res['outcome'][k] for k in ('accuracy', 'macro_f1', 'acquittal_recall')},
                    'conformal': res['outcome']['conformal']}, ensure_ascii=False))
    return res
