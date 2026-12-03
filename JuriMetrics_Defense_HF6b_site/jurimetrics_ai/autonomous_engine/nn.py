"""JM-PairNet — власна нейромережа для оцінки порівнянності пари справ (написана з нуля, чистий Python).

Архітектура (без жодних попередньо навчених ваг):
  1) сіамська текстова вежа: хешовані n-грами стемів фактичної частини → таблиця вкладень E[H×d]
     → середнє → tanh → h (d вимірів), однакова для обох справ;
  2) подання пари: [|hA−hB|, hA⊙hB];
  3) структуровані ознаки пари (збіг понять за ролями зі статусом, норма, вид провадження, інстанція,
     текстова близькість, семантика RI, різниця дат). РЕЗУЛЬТАТ СПРАВИ НЕ Є ОЗНАКОЮ (outcome-blind);
  4) MLP: [ознаки ‖ пара] → прихований шар (ReLU) → sigmoid = імовірність «порівнянні».
Навчання: бінарна крос-ентропія (м'яка мітка 0.5 для «частково»), Adam, L2, рання зупинка.
Перевірка градієнтів: gradient_check() (використовується в тестах).
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass

from .ontology import Ontology
from .profile import CaseProfile
from .text import bucket, content_stems

H_BUCKETS = 4096
EMB_DIM = 12
HIDDEN = 24
ROLES = ('fact', 'evidence', 'procedure', 'argument')


# ───────────────────────────── ознаки ─────────────────────────────
def text_features(text: str, max_tokens: int = 3000) -> list[int]:
    """Хешовані уніграми та біграми стемів (індекси кошиків)."""
    toks = content_stems(text[:40000])[:max_tokens]
    feats = [bucket('u:' + t, H_BUCKETS) for t in toks]
    feats += [bucket('b:' + a + '_' + b, H_BUCKETS) for a, b in zip(toks, toks[1:])]
    return feats


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def structured_features(pa: CaseProfile, pb: CaseProfile, onto: Ontology, sem: float | None = None) -> list[float]:
    va, vb = pa.concept_vector(), pb.concept_vector()
    out: list[float] = []
    for role in ROLES:
        ca = {c: p for c, p in va.items() if onto.role(c) == role}
        cb = {c: p for c, p in vb.items() if onto.role(c) == role}
        keys = set(ca) | set(cb)
        same = sum(1 for k in keys if k in ca and k in cb and ca[k] == cb[k])
        diff = sum(1 for k in keys if k in ca and k in cb and ca[k] != cb[k])
        only = sum(1 for k in keys if (k in ca) != (k in cb))
        tot = max(1, len(keys))
        out += [same / tot, diff / tot, only / tot]
    opposed = sum(1 for c, p in va.items() if p == 1 for o in (onto.get(c).opposes if onto.get(c) else []) if vb.get(o) == 1)
    out.append(min(1.0, opposed / 2))
    na, nb = pa.primary_norm or {}, pb.primary_norm or {}
    art_same = 1.0 if na.get('article') and na.get('article') == nb.get('article') else 0.0
    art_unknown = 1.0 if not na.get('article') or not nb.get('article') else 0.0
    part_same = 1.0 if art_same and na.get('part') and na.get('part') == nb.get('part') else 0.0
    part_diff = 1.0 if art_same and na.get('part') and nb.get('part') and na.get('part') != nb.get('part') else 0.0
    out += [art_same, art_unknown, part_same, part_diff]
    out.append(1.0 if pa.proceeding and pa.proceeding == pb.proceeding else 0.0)
    out.append(1.0 if pa.instance and pa.instance == pb.instance else 0.0)
    ta, tb = Counter(content_stems(pa.fact_text[:30000])), Counter(content_stems(pb.fact_text[:30000]))
    out.append(_cos(ta, tb))
    sa, sb = set(ta), set(tb)
    out.append(len(sa & sb) / len(sa | sb) if sa | sb else 0.0)
    out.append(sem if sem is not None else 0.0)
    out.append(0.0 if sem is not None else 1.0)
    ya = (pa.event_dates or [pa.decision_date or ''])[0][:4]
    yb = (pb.event_dates or [pb.decision_date or ''])[0][:4]
    out.append(min(1.0, abs(int(ya) - int(yb)) / 10) if ya.isdigit() and yb.isdigit() else 0.5)
    la, lb = len(pa.fact_text or ''), len(pb.fact_text or '')
    out.append(min(la, lb) / max(la, lb) if max(la, lb) else 0.0)
    return out


N_STRUCT = len(ROLES) * 3 + 1 + 4 + 2 + 2 + 2 + 2


@dataclass
class PairSample:
    struct: list[float]
    ta: list[int]
    tb: list[int]
    y: float = 0.0
    group: str = ''
    key: str = ''


def make_sample(pa: CaseProfile, pb: CaseProfile, onto: Ontology, y: float = 0.0, *, sem=None, group='', key='') -> PairSample:
    return PairSample(structured_features(pa, pb, onto, sem), text_features(pa.fact_text), text_features(pb.fact_text), y, group, key)


def query_pair_features(qp: CaseProfile, dp: CaseProfile, onto: Ontology) -> PairSample:
    return make_sample(qp, dp, onto)


# ───────────────────────────── мережа ─────────────────────────────
class PairNet:
    def __init__(self, n_struct: int = N_STRUCT, emb_dim: int = EMB_DIM, hidden: int = HIDDEN, seed: int = 13):
        rnd = random.Random(seed)
        self.n_struct, self.d, self.h = n_struct, emb_dim, hidden
        self.E = [[rnd.gauss(0, 0.1) for _ in range(emb_dim)] for _ in range(H_BUCKETS)]
        n_in = n_struct + 2 * emb_dim
        lim1 = math.sqrt(6 / (n_in + hidden))
        self.W1 = [[rnd.uniform(-lim1, lim1) for _ in range(n_in)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        lim2 = math.sqrt(6 / (hidden + 1))
        self.W2 = [rnd.uniform(-lim2, lim2) for _ in range(hidden)]
        self.b2 = 0.0
        self.meta: dict = {}

    # --- прямий прохід -----------------------------------------------------------------------------
    def _tower(self, feats: list[int]):
        d = self.d
        if not feats:
            return [0.0] * d, [0.0] * d, feats
        acc = [0.0] * d
        for f in feats:
            row = self.E[f]
            for k in range(d):
                acc[k] += row[k]
        inv = 1.0 / len(feats)
        pre = [x * inv for x in acc]
        return [math.tanh(x) for x in pre], pre, feats

    def forward(self, s: PairSample):
        ha, _, _ = self._tower(s.ta)
        hb, _, _ = self._tower(s.tb)
        diff = [abs(a - b) for a, b in zip(ha, hb)]
        prod = [a * b for a, b in zip(ha, hb)]
        x = list(s.struct) + diff + prod
        z1 = [sum(w * xi for w, xi in zip(row, x)) + b for row, b in zip(self.W1, self.b1)]
        a1 = [z if z > 0 else 0.0 for z in z1]
        z2 = sum(w * a for w, a in zip(self.W2, a1)) + self.b2
        p = 1.0 / (1.0 + math.exp(-z2)) if z2 > -60 else 0.0
        return p, (ha, hb, x, z1, a1)

    def predict(self, s: PairSample) -> float:
        return self.forward(s)[0]

    # --- зворотний прохід --------------------------------------------------------------------------
    def loss_and_grads(self, s: PairSample):
        p, (ha, hb, x, z1, a1) = self.forward(s)
        eps = 1e-9
        loss = -(s.y * math.log(p + eps) + (1 - s.y) * math.log(1 - p + eps))
        dz2 = p - s.y
        gW2 = [dz2 * a for a in a1]
        gb2 = dz2
        da1 = [dz2 * w for w in self.W2]
        dz1 = [g if z > 0 else 0.0 for g, z in zip(da1, z1)]
        gW1 = [[g * xi for xi in x] for g in dz1]
        gb1 = dz1
        n_in = len(x)
        dx = [sum(dz1[j] * self.W1[j][i] for j in range(self.h)) for i in range(n_in)]
        d = self.d
        ddiff = dx[self.n_struct:self.n_struct + d]
        dprod = dx[self.n_struct + d:]
        dha = [0.0] * d
        dhb = [0.0] * d
        for k in range(d):
            sgn = 1.0 if ha[k] - hb[k] >= 0 else -1.0
            dha[k] += ddiff[k] * sgn + dprod[k] * hb[k]
            dhb[k] += -ddiff[k] * sgn + dprod[k] * ha[k]
        gE: dict[int, list[float]] = {}
        for feats, h, dh in ((s.ta, ha, dha), (s.tb, hb, dhb)):
            if not feats:
                continue
            dpre = [dh[k] * (1 - h[k] * h[k]) / len(feats) for k in range(d)]
            for f in feats:
                g = gE.setdefault(f, [0.0] * d)
                for k in range(d):
                    g[k] += dpre[k]
        return loss, {'W1': gW1, 'b1': gb1, 'W2': gW2, 'b2': gb2, 'E': gE}

    # --- навчання ------------------------------------------------------------------------------------
    def fit(self, train: list[PairSample], val: list[PairSample], *, epochs: int = 40, lr: float = 0.01, l2: float = 1e-4,
            batch: int = 16, patience: int = 6, seed: int = 7, progress=None) -> dict:
        rnd = random.Random(seed)
        st = {'mW1': [[0.0] * len(r) for r in self.W1], 'vW1': [[0.0] * len(r) for r in self.W1],
              'mb1': [0.0] * self.h, 'vb1': [0.0] * self.h, 'mW2': [0.0] * self.h, 'vW2': [0.0] * self.h,
              'mb2': 0.0, 'vb2': 0.0, 'mE': {}, 'vE': {}}
        b1, b2, eps = 0.9, 0.999, 1e-8
        t = 0
        best = (float('inf'), None)
        history = []
        bad = 0
        data = list(train)
        for ep in range(epochs):
            rnd.shuffle(data)
            tot = 0.0
            for i in range(0, len(data), batch):
                chunk = data[i:i + batch]
                acc = None
                for s in chunk:
                    loss, g = self.loss_and_grads(s)
                    tot += loss
                    if acc is None:
                        acc = g
                    else:
                        for r in range(self.h):
                            row, grow = acc['W1'][r], g['W1'][r]
                            for c in range(len(row)):
                                row[c] += grow[c]
                            acc['b1'][r] += g['b1'][r]
                            acc['W2'][r] += g['W2'][r]
                        acc['b2'] += g['b2']
                        for f, v in g['E'].items():
                            a = acc['E'].setdefault(f, [0.0] * self.d)
                            for k in range(self.d):
                                a[k] += v[k]
                m = len(chunk)
                t += 1
                corr1, corr2 = 1 - b1 ** t, 1 - b2 ** t
                for r in range(self.h):
                    for c in range(len(self.W1[r])):
                        g = acc['W1'][r][c] / m + l2 * self.W1[r][c]
                        st['mW1'][r][c] = b1 * st['mW1'][r][c] + (1 - b1) * g
                        st['vW1'][r][c] = b2 * st['vW1'][r][c] + (1 - b2) * g * g
                        self.W1[r][c] -= lr * (st['mW1'][r][c] / corr1) / (math.sqrt(st['vW1'][r][c] / corr2) + eps)
                    g = acc['b1'][r] / m
                    st['mb1'][r] = b1 * st['mb1'][r] + (1 - b1) * g
                    st['vb1'][r] = b2 * st['vb1'][r] + (1 - b2) * g * g
                    self.b1[r] -= lr * (st['mb1'][r] / corr1) / (math.sqrt(st['vb1'][r] / corr2) + eps)
                    g = acc['W2'][r] / m + l2 * self.W2[r]
                    st['mW2'][r] = b1 * st['mW2'][r] + (1 - b1) * g
                    st['vW2'][r] = b2 * st['vW2'][r] + (1 - b2) * g * g
                    self.W2[r] -= lr * (st['mW2'][r] / corr1) / (math.sqrt(st['vW2'][r] / corr2) + eps)
                g = acc['b2'] / m
                st['mb2'] = b1 * st['mb2'] + (1 - b1) * g
                st['vb2'] = b2 * st['vb2'] + (1 - b2) * g * g
                self.b2 -= lr * (st['mb2'] / corr1) / (math.sqrt(st['vb2'] / corr2) + eps)
                for f, gv in acc['E'].items():
                    mE = st['mE'].setdefault(f, [0.0] * self.d)
                    vE = st['vE'].setdefault(f, [0.0] * self.d)
                    row = self.E[f]
                    for k in range(self.d):
                        g = gv[k] / m + l2 * row[k]
                        mE[k] = b1 * mE[k] + (1 - b1) * g
                        vE[k] = b2 * vE[k] + (1 - b2) * g * g
                        row[k] -= lr * (mE[k] / corr1) / (math.sqrt(vE[k] / corr2) + eps)
            val_loss = self.mean_loss(val) if val else tot / max(1, len(data))
            history.append({'epoch': ep + 1, 'train_loss': round(tot / max(1, len(data)), 5), 'val_loss': round(val_loss, 5)})
            if progress:
                progress(f'Епоха {ep + 1}: train {tot / max(1, len(data)):.4f}, val {val_loss:.4f}')
            if val_loss < best[0] - 1e-5:
                best = (val_loss, self.to_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best[1] is not None:
            self.load_dict(best[1])
        return {'history': history, 'best_val_loss': round(best[0], 5), 'epochs_run': len(history)}

    def mean_loss(self, data: list[PairSample]) -> float:
        if not data:
            return 0.0
        eps = 1e-9
        tot = 0.0
        for s in data:
            p = self.predict(s)
            tot += -(s.y * math.log(p + eps) + (1 - s.y) * math.log(1 - p + eps))
        return tot / len(data)

    # --- збереження ----------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        used = {i: row for i, row in enumerate(self.E) if any(abs(v) > 1e-12 for v in row)}
        return {'arch': 'JM-PairNet', 'n_struct': self.n_struct, 'd': self.d, 'h': self.h, 'H': H_BUCKETS,
                'E': {str(i): [round(v, 6) for v in row] for i, row in used.items()},
                'W1': [[round(v, 6) for v in r] for r in self.W1], 'b1': [round(v, 6) for v in self.b1],
                'W2': [round(v, 6) for v in self.W2], 'b2': round(self.b2, 6), 'meta': self.meta}

    def load_dict(self, d: dict) -> None:
        self.n_struct, self.d, self.h = d['n_struct'], d['d'], d['h']
        self.E = [[0.0] * self.d for _ in range(d.get('H', H_BUCKETS))]
        for i, row in d['E'].items():
            self.E[int(i)] = list(row)
        self.W1 = [list(r) for r in d['W1']]
        self.b1 = list(d['b1'])
        self.W2 = list(d['W2'])
        self.b2 = float(d['b2'])
        self.meta = dict(d.get('meta', {}))

    @classmethod
    def from_dict(cls, d: dict) -> 'PairNet':
        net = cls(d['n_struct'], d['d'], d['h'])
        net.load_dict(d)
        return net


def gradient_check(seed: int = 3, tol: float = 1e-4) -> dict:
    """Порівняння аналітичних і чисельних градієнтів на малій мережі (тест коректності backprop)."""
    rnd = random.Random(seed)
    net = PairNet(n_struct=5, emb_dim=3, hidden=4, seed=seed)
    s = PairSample([rnd.random() for _ in range(5)], [rnd.randrange(H_BUCKETS) for _ in range(6)],
                   [rnd.randrange(H_BUCKETS) for _ in range(4)], 1.0)
    _, g = net.loss_and_grads(s)
    worst = 0.0
    h = 1e-6

    def num(get, setv):
        orig = get()
        setv(orig + h)
        lp, _ = net.loss_and_grads(s)
        setv(orig - h)
        lm, _ = net.loss_and_grads(s)
        setv(orig)
        return (lp - lm) / (2 * h)

    for r in range(net.h):
        for c in range(len(net.W1[r])):
            n = num(lambda: net.W1[r][c], lambda v: net.W1[r].__setitem__(c, v))
            worst = max(worst, abs(n - g['W1'][r][c]) / max(1e-8, abs(n) + abs(g['W1'][r][c])))
        n = num(lambda: net.W2[r], lambda v: net.W2.__setitem__(r, v))
        worst = max(worst, abs(n - g['W2'][r]) / max(1e-8, abs(n) + abs(g['W2'][r])))
    f = s.ta[0]
    for k in range(net.d):
        n = num(lambda: net.E[f][k], lambda v: net.E[f].__setitem__(k, v))
        a = g['E'][f][k]
        worst = max(worst, abs(n - a) / max(1e-8, abs(n) + abs(a)))
    return {'max_relative_error': worst, 'ok': worst < tol}


def to_json(net: PairNet) -> str:
    return json.dumps(net.to_dict())
