"""V26 P2: контрольовані експерименти JM-FactLaw («обставини → стаття») на ВИВАНТАЖЕНИХ підтверджених даних.

Протокол (щоб не «підганяти» модель під тест):
  * поділ train / val / test — РІВНО той, що в маніфесті навченої моделі (за справами, без витоку);
  * гіперпараметри й архітектура обираються ЛИШЕ за validation (macro-F1, далі accuracy);
  * тестова частина використовується ОДИН раз — для обраного кандидата й базового TF-IDF, тими самими процедурами
    (бутстреп 1000, різниця з TF-IDF-центроїдом) і тими самими критеріями factlaw.decide (пороги не змінюються);
  * вхід моделі — лише опис обставин, з тим самим маскуванням статей / кодексів / чисел (neural23.stems_of).
Лише numpy (те, що є на Windows-ноутбуці); сторонніх попередньо навчених ваг немає.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 2611


def load_export(path: Path) -> dict:
    from jurimetrics_ai.legal23 import neural23 as nn
    parts = {'train': [], 'val': [], 'test': []}
    other = Counter()
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r.get('split') in parts and r.get('status') == 'ok':
            r['stems'] = nn.stems_of(r['facts'])
            parts[r['split']].append(r)
        else:
            other[r.get('status')] += 1
    return {'parts': parts, 'not_in_manifest_by_status': dict(other)}


# ───────────────────────── ознаки ─────────────────────────
def _ngrams(stems, n_max):
    out = list(stems)
    for n in range(2, n_max + 1):
        out += [' '.join(stems[i:i + n]) for i in range(len(stems) - n + 1)]
    return out


def _chars(stems, lo=3, hi=5):
    s = ' ' + ' '.join(stems) + ' '
    return [s[i:i + n] for n in range(lo, hi + 1) for i in range(len(s) - n + 1)]


class Tfidf:
    def __init__(self, kind='word', n_max=2, max_features=20000, min_df=2, sublinear=True):
        self.kind, self.n_max, self.max_features, self.min_df, self.sublinear = kind, n_max, max_features, min_df, sublinear

    def _toks(self, d):
        return _ngrams(d['stems'], self.n_max) if self.kind == 'word' else _chars(d['stems'])

    def fit(self, docs):
        df = Counter()
        for d in docs:
            df.update(set(self._toks(d)))
        voc = [t for t, c in df.most_common() if c >= self.min_df][: self.max_features]
        self.vocab = {t: i for i, t in enumerate(voc)}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in voc], dtype=np.float32)
        return self

    def transform(self, docs):
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for t, c in Counter(self._toks(d)).items():
                j = self.vocab.get(t)
                if j is not None:
                    X[i, j] = (1 + math.log(c)) if self.sublinear else c
        X *= self.idf
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        return X


# ───────────────────────── моделі ─────────────────────────
def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class Centroid:
    name = 'TF-IDF центроїд (базовий, як у критерії)'

    def fit(self, X, y, k, **_):
        C = np.zeros((k, X.shape[1]), dtype=np.float32)
        for c in range(k):
            C[c] = X[y == c].sum(axis=0)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
        self.C = C
        return self

    def scores(self, X):
        return X @ self.C.T


class SoftmaxLR:
    """Багатокласова логістична регресія (L2), повний градієнт + Adam, рання зупинка за val-втратою."""

    def __init__(self, l2=1e-4, lr=0.05, epochs=400, class_weight=False, patience=30):
        self.l2, self.lr, self.epochs, self.cw, self.patience = l2, lr, epochs, class_weight, patience
        self.name = f'LR(l2={l2}{", зважена" if class_weight else ""})'

    def fit(self, X, y, k, Xv=None, yv=None):
        rng = np.random.default_rng(SEED)
        n, f = X.shape
        W = rng.normal(0, 0.01, (f, k)).astype(np.float32)
        b = np.zeros(k, dtype=np.float32)
        Y = np.eye(k, dtype=np.float32)[y]
        sw = np.ones(n, dtype=np.float32)
        if self.cw:
            cnt = np.bincount(y, minlength=k).astype(np.float32)
            sw = (n / (k * np.maximum(cnt, 1)))[y]
        m = [np.zeros_like(W), np.zeros_like(b)]
        v = [np.zeros_like(W), np.zeros_like(b)]
        best, best_loss, bad = (W.copy(), b.copy()), 1e9, 0
        for t in range(1, self.epochs + 1):
            P = _softmax(X @ W + b)
            G = (P - Y) * sw[:, None] / sw.sum()
            gW = X.T @ G + self.l2 * W
            gb = G.sum(axis=0)
            for i, (p, g) in enumerate(((W, gW), (b, gb))):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= self.lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            if Xv is not None and t % 5 == 0:
                Pv = _softmax(Xv @ W + b)
                loss = float(-np.log(np.maximum(Pv[np.arange(len(yv)), yv], 1e-12)).mean())
                if loss < best_loss - 1e-4:
                    best, best_loss, bad = (W.copy(), b.copy()), loss, 0
                else:
                    bad += 5
                    if bad >= self.patience:
                        break
        self.W, self.b = best if Xv is not None else (W, b)
        self.epochs_run = t
        return self

    def scores(self, X):
        return X @ self.W + self.b


class MLP:
    """Один прихований шар (ReLU) + dropout, Adam, рання зупинка за val-втратою."""

    def __init__(self, hidden=256, l2=1e-4, lr=0.003, epochs=300, dropout=0.3, class_weight=False, patience=25, batch=128):
        self.h, self.l2, self.lr, self.epochs, self.dp, self.cw, self.patience, self.batch = (hidden, l2, lr, epochs, dropout,
                                                                                               class_weight, patience, batch)
        self.name = f'MLP(h={hidden}, dropout={dropout}{", зважена" if class_weight else ""})'

    def fit(self, X, y, k, Xv=None, yv=None):
        rng = np.random.default_rng(SEED)
        n, f = X.shape
        P = [rng.normal(0, math.sqrt(2 / f), (f, self.h)).astype(np.float32), np.zeros(self.h, np.float32),
             rng.normal(0, math.sqrt(2 / self.h), (self.h, k)).astype(np.float32), np.zeros(k, np.float32)]
        M = [np.zeros_like(p) for p in P]
        V = [np.zeros_like(p) for p in P]
        cnt = np.bincount(y, minlength=k).astype(np.float32)
        cwv = (n / (k * np.maximum(cnt, 1))) if self.cw else np.ones(k, np.float32)
        best, best_loss, bad, t = [p.copy() for p in P], 1e9, 0, 0
        for ep in range(self.epochs):
            idx = rng.permutation(n)
            for s in range(0, n, self.batch):
                bi = idx[s:s + self.batch]
                xb, yb = X[bi], y[bi]
                H = np.maximum(xb @ P[0] + P[1], 0)
                mask = (rng.random(H.shape) > self.dp).astype(np.float32) / (1 - self.dp)
                Hd = H * mask
                Pr = _softmax(Hd @ P[2] + P[3])
                w = cwv[yb]
                G = Pr.copy()
                G[np.arange(len(yb)), yb] -= 1
                G *= (w / w.sum())[:, None]
                g2, g3 = Hd.T @ G + self.l2 * P[2], G.sum(0)
                dH = (G @ P[2].T) * mask * (H > 0)
                g0, g1 = xb.T @ dH + self.l2 * P[0], dH.sum(0)
                t += 1
                for i, g in enumerate((g0, g1, g2, g3)):
                    M[i] = 0.9 * M[i] + 0.1 * g
                    V[i] = 0.999 * V[i] + 0.001 * g * g
                    P[i] -= self.lr * (M[i] / (1 - 0.9 ** t)) / (np.sqrt(V[i] / (1 - 0.999 ** t)) + 1e-8)
            if Xv is not None:
                Pv = _softmax(np.maximum(Xv @ P[0] + P[1], 0) @ P[2] + P[3])
                loss = float(-np.log(np.maximum(Pv[np.arange(len(yv)), yv], 1e-12)).mean())
                if loss < best_loss - 1e-4:
                    best, best_loss, bad = [p.copy() for p in P], loss, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        self.P = best
        self.epochs_run = ep + 1
        return self

    def scores(self, X):
        return np.maximum(X @ self.P[0] + self.P[1], 0) @ self.P[2] + self.P[3]


# ───────────────────────── метрики (як neural23.evaluate) ─────────────────────────
def macro_f1(y, pred, k):
    f1s = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def ece(probs, y, bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    e = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def calibrate_T(scores, y):
    """Температура для калібрування (на validation)."""
    best = (1e9, 1.0)
    for T in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.3, 1.7, 2.5, 4.0):
        P = _softmax(scores / T)
        ll = float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())
        best = min(best, (ll, T))
    return best[1]


def full_eval(probs, y, k, base_pred, *, B=1000, seed=24):
    pred = probs.argmax(axis=1)
    corr = (pred == y).astype(float)
    cb = (base_pred == y).astype(float)
    rng = random.Random(seed)
    accs, diffs, f1s = [], [], []
    n = len(y)
    for _ in range(B):
        idx = np.array([rng.randrange(n) for _ in range(n)])
        accs.append(corr[idx].mean())
        diffs.append((corr[idx] - cb[idx]).mean())
        f1s.append(macro_f1(y[idx], pred[idx], k))

    def ci(v):
        s = sorted(v)
        return [round(s[int(0.025 * (len(s) - 1))], 4), round(s[int(0.975 * (len(s) - 1))], 4)]
    top3 = float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(n)]))
    return {'n': n, 'accuracy': round(float(corr.mean()), 4), 'accuracy_ci95': ci(accs), 'macro_f1': round(macro_f1(y, pred, k), 4),
            'macro_f1_ci95': ci(f1s), 'top3_accuracy': round(top3, 4), 'ece': round(ece(probs, y), 4),
            'tfidf_accuracy': round(float(cb.mean()), 4), 'diff_vs_tfidf': {'accuracy': round(float(corr.mean() - cb.mean()), 4),
                                                                            'ci95': ci(diffs)}}


# ───────────────────────── протокол ─────────────────────────
def run(export_path: Path, out: Path, *, log=print) -> dict:
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    t0 = time.time()
    data = load_export(export_path)
    P = data['parts']
    classes = sorted({d['label'] for d in P['train']})
    cidx = {c: i for i, c in enumerate(classes)}
    for part in P:
        P[part] = [d for d in P[part] if d['label'] in cidx]
    k = len(classes)
    y = {p: np.array([cidx[d['label']] for d in P[p]]) for p in P}
    res = {'protocol': __doc__.strip().splitlines()[2:8], 'sizes': {p: len(v) for p, v in P.items()}, 'classes': k,
           'not_in_manifest_by_status': data['not_in_manifest_by_status'], 'validation': [], 'seed': SEED}
    log('розміри', res['sizes'], 'класів', k)
    feats = {'word12': Tfidf('word', 2, 20000), 'word1': Tfidf('word', 1, 15000), 'char35': Tfidf('char', max_features=30000)}
    X = {}
    for name, tf in feats.items():
        tf.fit(P['train'])
        X[name] = {p: tf.transform(P[p]) for p in P}
        log('ознаки', name, X[name]['train'].shape)
    # базовий TF-IDF-центроїд ТОЧНО як у критерії (neural23.evaluate): уніграми основ, сублінійний TF, idf із train
    idf = nn._idf([d['stems'] for d in P['train']])
    cent = defaultdict(lambda: defaultdict(float))
    for d in P['train']:
        for t, x in nn._tfidf_vec(d['stems'], idf).items():
            cent[cidx[d['label']]][t] += x
    for c, v in cent.items():
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in v:
            v[t] /= nrm

    def base_pred(part):
        out_ = []
        for d in P[part]:
            q = nn._tfidf_vec(d['stems'], idf)
            sc = [sum(x * cent[c].get(t, 0.0) for t, x in q.items()) if c in cent else -1.0 for c in range(k)]
            out_.append(int(np.argmax(sc)))
        return np.array(out_)
    bp = {'val': base_pred('val')}
    res['validation'].append({'model': 'TF-IDF центроїд (критерій)', 'features': 'word1 (як у критерії)',
                              'val_accuracy': round(float((bp['val'] == y['val']).mean()), 4),
                              'val_macro_f1': round(macro_f1(y['val'], bp['val'], k), 4)})
    # поточна архітектура JM-FactLaw (хешовані n-грами → вкладення → softmax), той самий навчальний код
    split = {p: [{'label': d['label'], 'stems': d['stems'], 'group': d['case'], 'doc_id': d['doc_id']} for d in P[p]] for p in P}
    split['leakage'] = {'shared_cases': 0, 'identical_texts': 0}
    best_nn = None
    for lr in nn.TRAIN['lr_grid']:
        m_, ti = nn.train_model(split, classes, lr=lr, use_numpy=True)
        if best_nn is None or ti['best_val_loss'] < best_nn[1]['best_val_loss']:
            best_nn = (m_, ti)
    jm = best_nn[0]
    cand = {}

    def jm_scores(part):
        return np.log(np.maximum(np.array([jm.proba(nn.features_from_stems(d['stems'], jm.buckets)) for d in P[part]]), 1e-12))
    cand['JM-FactLaw (поточна архітектура)'] = ('hash', jm_scores, None)
    grid = [('LR', 'word12', SoftmaxLR(l2=1e-4)), ('LR', 'word12', SoftmaxLR(l2=1e-3)), ('LR', 'word12', SoftmaxLR(l2=1e-4, class_weight=True)),
            ('LR', 'word1', SoftmaxLR(l2=1e-4)), ('LR', 'char35', SoftmaxLR(l2=1e-4)), ('LR', 'char35', SoftmaxLR(l2=1e-4, class_weight=True)),
            ('MLP', 'word12', MLP(256, dropout=0.3)), ('MLP', 'word12', MLP(256, dropout=0.5, class_weight=True)),
            ('MLP', 'char35', MLP(256, dropout=0.3))]
    for fam, fname, m in grid:
        m.fit(X[fname]['train'], y['train'], k, X[fname]['val'], y['val'])
        cand[f'{m.name} · {fname}'] = (fname, (lambda part, m=m, fname=fname: m.scores(X[fname][part])), m)
    # оцінка всіх кандидатів на VALIDATION
    val_probs = {}
    for name, (fname, sc, m) in cand.items():
        s_val = sc('val')
        T = calibrate_T(s_val, y['val'])
        pv = _softmax(s_val / T)
        val_probs[name] = (pv, T)
        pred = pv.argmax(1)
        res['validation'].append({'model': name, 'features': fname, 'temperature': T,
                                  'val_accuracy': round(float((pred == y['val']).mean()), 4),
                                  'val_macro_f1': round(macro_f1(y['val'], pred, k), 4), 'val_ece': round(ece(pv, y['val']), 4),
                                  'epochs': getattr(m, 'epochs_run', None)})
        log('val', res['validation'][-1])
    # гібрид: середнє ймовірностей двох найкращих за val РІЗНИХ сімейств ознак
    ranked = sorted((r for r in res['validation'] if r['model'] in cand), key=lambda r: (-r['val_macro_f1'], -r['val_accuracy']))
    top2 = []
    for r in ranked:
        if all(r['features'] != x['features'] for x in top2):
            top2.append(r)
        if len(top2) == 2:
            break
    if len(top2) == 2:
        hv = (val_probs[top2[0]['model']][0] + val_probs[top2[1]['model']][0]) / 2
        hname = f'Гібрид: {top2[0]["model"]} + {top2[1]["model"]}'
        res['validation'].append({'model': hname, 'features': 'ансамбль', 'val_accuracy': round(float((hv.argmax(1) == y['val']).mean()), 4),
                                  'val_macro_f1': round(macro_f1(y['val'], hv.argmax(1), k), 4), 'val_ece': round(ece(hv, y['val']), 4)})
        log('val', res['validation'][-1])
    # ВИБІР лише за validation
    pool = [r for r in res['validation'] if r['model'] != 'TF-IDF центроїд (критерій)']
    chosen = max(pool, key=lambda r: (r['val_macro_f1'], r['val_accuracy']))
    res['chosen_on_validation'] = chosen
    log('обрано за validation:', chosen['model'])

    # ОДНОРАЗОВА оцінка на тесті: обраний кандидат + поточна архітектура (для порівняння) + базовий центроїд
    def test_probs(name):
        if name.startswith('Гібрид'):
            a, b = top2[0]['model'], top2[1]['model']
            return (_softmax(cand[a][1]('test') / val_probs[a][1]) + _softmax(cand[b][1]('test') / val_probs[b][1])) / 2
        return _softmax(cand[name][1]('test') / val_probs[name][1])
    bp['test'] = base_pred('test')
    res['test_once'] = {}
    for name in dict.fromkeys([chosen['model'], 'JM-FactLaw (поточна архітектура)']):
        ev = full_eval(test_probs(name), y['test'], k, bp['test'])
        dec_reasons = []
        crit = factlaw.CRITERIA
        if ev['macro_f1'] < crit['min_macro_f1']:
            dec_reasons.append(f'macro-F1 {ev["macro_f1"]} < {crit["min_macro_f1"]}')
        if ev['ece'] > crit['max_ece']:
            dec_reasons.append(f'ECE {ev["ece"]} > {crit["max_ece"]}')
        if ev['diff_vs_tfidf']['ci95'][0] < -crit['noninferiority_margin']:
            dec_reasons.append(f'гірша за TF-IDF: нижня межа ДІ різниці {ev["diff_vs_tfidf"]["ci95"][0]:+.3f}')
        if ev['n'] < crit['min_test']:
            dec_reasons.append(f'тест {ev["n"]} < {crit["min_test"]}')
        ev['criteria_passed'] = not dec_reasons
        ev['reasons'] = dec_reasons
        res['test_once'][name] = ev
        log('ТЕСТ (одноразово)', name, json.dumps(ev, ensure_ascii=False))
    res['seconds'] = round(time.time() - t0, 1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'factlaw_experiments.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return res


if __name__ == '__main__':  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    run(Path(sys.argv[1]), Path(sys.argv[2]))
