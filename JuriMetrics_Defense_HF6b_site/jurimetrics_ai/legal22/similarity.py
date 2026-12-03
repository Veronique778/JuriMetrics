"""JuriMetrics 22.0 — юридичний коефіцієнт схожості S (експериментальна, калібрована метрика).

    S = wN·N + wF·F + wE·E + wP·P + wC·C + wR·R + wT·T − π,      стартові ваги (гіпотеза, НЕ доведена модель):
    wN=0.15, wF=0.25, wE=0.20, wP=0.15, wC=0.10, wR=0.10, wT=0.05

  N — відповідність правових норм; F — схожість юридично значущих фактів (за СТАТУСАМИ доведеності, а не словами);
  E — відповідність доказової ситуації (п'ять станів доказу); P — процесуальна схожість; C — контекст справи;
  R — схожість юридичного обґрунтування (TF-IDF основ слів мотивувальної частини, косинус; НЕ нейромережа);
  T — часова й нормативна сумісність (та сама редакція норми, якщо межі редакцій відомі; інакше — близькість дат).

Правила суворості:
  * невідомий компонент = 0 (не «однаковий»); окремо показується повнота (частка ваги відомих компонентів);
  * у F/E положення, яке в одній справі є, а в іншій (з повним текстом) не згадане, — це розбіжність, а не збіг;
  * штраф π за суттєві суперечності: однакове положення має протилежні статуси (встановлено ↔ не встановлено /
    заперечується; підтверджено ↔ спірне) — особливо для ознак складу основної норми;
  * результат справи (outcome) у S НЕ входить — інакше аналіз «результатів схожих справ» був би замкненим колом;
  * S — показник алгоритмічної схожості за визначеною формулою, а не ймовірність судового результату.
Ваги й пороги калібруються на експертних парах (very / moderate / weak / incompatible) — ``calibrate``.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date

from jurimetrics_ai.autonomous_engine import ontology_data

DEFAULT_WEIGHTS = {'N': 0.15, 'F': 0.25, 'E': 0.20, 'P': 0.15, 'C': 0.10, 'R': 0.10, 'T': 0.05}
DEFAULT_THRESHOLDS = {'very': 0.70, 'moderate': 0.50, 'weak': 0.30}   # стартові (до калібрування)
COMPONENT_UK = {'N': 'правові норми', 'F': 'юридично значущі факти', 'E': 'доказова ситуація', 'P': 'процесуальна схожість',
                'C': 'контекст справи', 'R': 'юридичне обґрунтування', 'T': 'часова й нормативна сумісність'}
LABELS = ('very', 'moderate', 'weak', 'incompatible')
LABEL_UK = {'very': 'дуже схожі', 'moderate': 'помірно схожі', 'weak': 'слабко схожі', 'incompatible': 'юридично несумісні'}
LABEL_ORD = {'very': 3, 'moderate': 2, 'weak': 1, 'incompatible': 0}
SIM_VERSION = 'S-22.0.1'

POS = {'ESTABLISHED_BY_COURT', 'SUPPORTED', 'ALLEGED'}
NEG = {'NOT_ESTABLISHED', 'DENIED'}
COURT_LEVEL = {'ESTABLISHED_BY_COURT', 'NOT_ESTABLISHED'}
EVIDENCE_SIM = {
    frozenset(['present', 'examined']): 0.7, frozenset(['present', 'mentioned']): 0.6, frozenset(['examined', 'mentioned']): 0.5,
    frozenset(['present', 'not_examined']): 0.4, frozenset(['examined', 'not_examined']): 0.1,
    frozenset(['present', 'rejected']): 0.2, frozenset(['examined', 'rejected']): 0.1, frozenset(['not_examined', 'rejected']): 0.3,
    frozenset(['mentioned', 'not_examined']): 0.3, frozenset(['mentioned', 'rejected']): 0.2,
}


@dataclass
class CaseVec:
    id: int
    doc_id: str = ''
    category: str = ''
    category_code: str = ''
    instance: str = ''
    judgment_code: str = ''
    region: str = ''
    court_id: int | None = None
    date: str = ''
    has_text: bool = False
    text_level: str = 'none'
    data_level: str = ''
    verification: str = ''
    norms: dict = field(default_factory=dict)        # (code, article, part) -> role
    states: dict = field(default_factory=dict)       # proposition -> status
    findings: dict = field(default_factory=dict)     # proposition -> court_finding
    evidence: dict = field(default_factory=dict)     # evidence_type -> state
    parties: set = field(default_factory=set)
    reasoning: dict = field(default_factory=dict)    # stem -> tf
    outcome: str = 'unknown'
    outcome_group: str = 'unknown'
    confidence: float = 0.0

    @property
    def primary(self):
        for k, role in self.norms.items():
            if role == 'primary':
                return k
        return None


@dataclass
class SimResult:
    a: int
    b: int
    S: float = 0.0
    S_known: float = 0.0
    components: dict = field(default_factory=dict)       # X -> value | None (невідомо)
    contributions: dict = field(default_factory=dict)
    completeness: float = 0.0
    penalty: float = 0.0
    contradictions: list = field(default_factory=list)
    factual: float | None = None
    evidential: float | None = None
    reliability: float = 0.0
    band: str = ''
    explanation: list = field(default_factory=list)
    filters_passed: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _key_props(primary) -> set:
    if not primary:
        return set()
    return set(ontology_data.NORM_CONCEPT_HINTS.get((primary[0], primary[1]), []))


def _weight(onto, prop: str) -> float:
    if onto is None:
        return 0.6
    return onto.weight(prop)


class SimilarityModel:
    def __init__(self, weights: dict | None = None, thresholds: dict | None = None, *, onto=None, penalty_scale: float = 1.0,
                 edition_boundaries: dict | None = None, version: str = SIM_VERSION, idf: dict | None = None):
        self.w = dict(DEFAULT_WEIGHTS if weights is None else weights)
        s = sum(self.w.values()) or 1.0
        self.w = {k: v / s for k, v in self.w.items()}
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
        self.onto = onto
        self.penalty_scale = penalty_scale
        self.edition_boundaries = edition_boundaries or {}   # (code, article) -> [дата межі, …]
        self.version = version
        self.idf = idf or {}

    # ── компоненти ──
    def comp_N(self, a: CaseVec, b: CaseVec):
        if not a.norms or not b.norms:
            return None, 'норми не виявлено в одній зі справ'
        pa, pb = a.primary, b.primary
        if pa and pb:
            if pa[:2] == pb[:2]:
                core = 1.0 if (pa[2] == pb[2] or not pa[2] or not pb[2]) else 0.45
                note = 'однакова основна норма' + ('' if core == 1.0 else ' (різні частини статті)')
                if (not pa[2] or not pb[2]) and pa[2] != pb[2]:
                    core, note = 0.75, 'однакова стаття, частина в одній зі справ невідома'
            elif pa[1] == pb[1] and (not pa[0] or not pb[0]):
                core, note = 0.6, 'однаковий номер статті, кодекс в одній зі справ невідомий'
            else:
                core, note = 0.0, 'різні основні норми'
        else:
            core, note = 0.3, 'основну норму не визначено'
        sa = {k[:2] for k in a.norms}
        sb = {k[:2] for k in b.norms}
        jac = len(sa & sb) / len(sa | sb) if sa | sb else 0.0
        return round(0.8 * core + 0.2 * jac, 4), note + f'; спільні норми (Жаккар) {jac:.2f}'

    def _prop_pairs(self, a: CaseVec, b: CaseVec, props_filter=None):
        props = set(a.states) | set(b.states)
        if props_filter:
            props = {p for p in props if props_filter(p)}
        return props

    def comp_F(self, a: CaseVec, b: CaseVec):
        props = self._prop_pairs(a, b, lambda p: not p.startswith(('pr_', 'ev_')))
        return self._status_sim(a, b, props, 'фактів')

    def _status_sim(self, a, b, props, what):
        if not props:
            return None, f'юридично значущих {what} не виявлено', []
        if not (a.has_text and b.has_text):
            return None, 'немає повного тексту — порівняння за змістом неможливе', []
        num = den = 0.0
        contra = []
        for p in props:
            w = _weight(self.onto, p)
            sa, sb = a.states.get(p), b.states.get(p)
            den += w
            if sa is None or sb is None or sa == 'UNKNOWN' or sb == 'UNKNOWN':
                continue          # в одній справі положення не згадано / невідоме → розбіжність (0), не збіг
            if sa == sb:
                s = 1.0
            elif (sa in POS and sb in POS) or (sa in NEG and sb in NEG):
                s = 0.7
            elif 'DISPUTED' in (sa, sb):
                s = 0.35
                other = sb if sa == 'DISPUTED' else sa
                if other in COURT_LEVEL:
                    contra.append((p, sa, sb, 'moderate'))
            else:      # POS vs NEG
                s = 0.0
                contra.append((p, sa, sb, 'strong' if (sa in COURT_LEVEL or sb in COURT_LEVEL or {sa, sb} & {'SUPPORTED'})
                               else 'moderate'))
            num += w * s
        return (round(num / den, 4) if den else None), f'порівняно {len(props)} положень за статусами доведеності', contra

    def comp_E(self, a: CaseVec, b: CaseVec):
        types = set(a.evidence) | set(b.evidence)
        if not types:
            return None, 'докази не виявлено в жодній справі'
        if not (a.has_text and b.has_text):
            return None, 'немає повного тексту'
        num = 0.0
        for t in types:
            sa, sb = a.evidence.get(t), b.evidence.get(t)
            if sa is None or sb is None:
                continue
            num += 1.0 if sa == sb else EVIDENCE_SIM.get(frozenset([sa, sb]), 0.0)
        return round(num / len(types), 4), f'порівняно {len(types)} видів доказів (стан: є / досліджено / не досліджено / відхилено)'

    def comp_P(self, a: CaseVec, b: CaseVec):
        parts, notes = [], []
        if a.instance and b.instance:
            parts.append((0.4, 1.0 if a.instance == b.instance else 0.0))
        if a.judgment_code and b.judgment_code:
            parts.append((0.2, 1.0 if a.judgment_code == b.judgment_code else 0.0))
        props = self._prop_pairs(a, b, lambda p: p.startswith('pr_'))
        if props and a.has_text and b.has_text:
            v, _n, _c = self._status_sim(a, b, props, 'процесуальних обставин')
            if v is not None:
                parts.append((0.4, v))
        if not parts:
            return None, 'процесуальні ознаки невідомі'
        wsum = sum(w for w, _ in parts)
        return round(sum(w * v for w, v in parts) / wsum, 4), 'інстанція, форма рішення, процесуальні обставини'

    def comp_C(self, a: CaseVec, b: CaseVec):
        parts = []
        if a.category and b.category:
            parts.append((0.3, 1.0 if a.category == b.category else 0.0))
        if a.category_code and b.category_code:
            parts.append((0.3, 1.0 if a.category_code == b.category_code else 0.0))
        if a.region and b.region:
            parts.append((0.1, 1.0 if a.region == b.region else 0.0))
        if a.parties and b.parties:
            parts.append((0.3, len(a.parties & b.parties) / len(a.parties | b.parties)))
        if not parts:
            return None, 'контекст невідомий'
        wsum = sum(w for w, _ in parts)
        return round(sum(w * v for w, v in parts) / wsum, 4), 'вид судочинства, категорія справи, регіон, склад учасників'

    def comp_R(self, a: CaseVec, b: CaseVec):
        if not a.reasoning or not b.reasoning:
            return None, 'мотивувальну частину не виявлено'
        idf = self.idf

        def vec(tf):
            return {t: (1 + math.log(c)) * idf.get(t, 1.0) for t, c in tf.items()}
        va, vb = vec(a.reasoning), vec(b.reasoning)
        dot = sum(v * vb.get(t, 0.0) for t, v in va.items())
        na = math.sqrt(sum(v * v for v in va.values()))
        nb = math.sqrt(sum(v * v for v in vb.values()))
        return (round(dot / (na * nb), 4) if na and nb else 0.0), 'TF-IDF основ слів мотивувальної частини (косинус)'

    def comp_T(self, a: CaseVec, b: CaseVec):
        if not a.date or not b.date:
            return None, 'дата рішення невідома'
        try:
            da, db = date.fromisoformat(a.date[:10]), date.fromisoformat(b.date[:10])
        except ValueError:
            return None, 'некоректна дата'
        pa = a.primary or b.primary
        bounds = self.edition_boundaries.get(pa[:2]) if pa else None
        if bounds:
            ea = sum(1 for x in bounds if da >= x)
            eb = sum(1 for x in bounds if db >= x)
            return (1.0 if ea == eb else 0.0), ('та сама редакція норми' if ea == eb else 'різні редакції норми')
        years = abs((da - db).days) / 365.25
        return round(math.exp(-years / 3.0), 4), f'різниця в часі {years:.1f} р.; межі редакцій норми не задано — лише близькість дат'

    # ── загальна оцінка ──
    def compare(self, a: CaseVec, b: CaseVec) -> SimResult:
        r = SimResult(a.id, b.id)
        comps = {}
        notes = {}
        contra = []
        comps['N'], notes['N'] = self.comp_N(a, b)
        f, notes['F'], cf = self.comp_F(a, b)
        comps['F'] = f
        contra += cf
        comps['E'], notes['E'] = self.comp_E(a, b)
        comps['P'], notes['P'] = self.comp_P(a, b)
        comps['C'], notes['C'] = self.comp_C(a, b)
        comps['R'], notes['R'] = self.comp_R(a, b)
        comps['T'], notes['T'] = self.comp_T(a, b)
        # докази з протилежними станами для ключових положень: «відмова заперечується» vs «відмова на відео»
        known_w = sum(self.w[k] for k, v in comps.items() if v is not None)
        r.components = comps
        r.contributions = {k: round(self.w[k] * v, 4) for k, v in comps.items() if v is not None}
        raw = sum(r.contributions.values())
        key = _key_props(a.primary) | _key_props(b.primary)
        pen = 0.0
        for p, sa, sb, strength in contra:
            base = 0.25 if strength == 'strong' else 0.12
            if p in key:
                base *= 1.6
            elif _weight(self.onto, p) < 0.6:
                base *= 0.5
            pen += base
            r.contradictions.append({'proposition': p, 'label': self.onto.label(p) if self.onto else p, 'a': sa, 'b': sb,
                                     'strength': strength, 'key_element': p in key})
        r.penalty = round(min(0.6, pen * self.penalty_scale), 4)
        r.S = round(max(0.0, raw - r.penalty), 4)
        r.S_known = round(max(0.0, raw / known_w - r.penalty), 4) if known_w else 0.0
        r.completeness = round(known_w, 4)
        r.factual, r.evidential = comps['F'], comps['E']
        rel_text = {'official_text': 1.0, 'user_text': 0.8, 'manual': 0.8, 'legacy': 0.7, 'synthetic': 0.5, 'none': 0.3}
        rel_ver = {'expert_confirmed': 1.0, 'expert_corrected': 1.0, 'auto': 0.75, 'unverified': 0.6}
        r.reliability = round(min(rel_text.get(a.text_level, 0.5), rel_text.get(b.text_level, 0.5)) *
                              min(rel_ver.get(a.verification, 0.6), rel_ver.get(b.verification, 0.6)) * (0.5 + 0.5 * known_w), 3)
        r.band = self.band(r.S)
        r.explanation = [f'{k} ({COMPONENT_UK[k]}): ' + ('невідомо — 0 (не вважається збігом)' if v is None else
                                                          f'{v:.2f} × вага {self.w[k]:.2f} = {self.w[k] * v:.3f}') + f' · {notes[k]}'
                         for k, v in comps.items()]
        if r.penalty:
            r.explanation.append(f'Штраф за суперечності: −{r.penalty:.3f} (' + '; '.join(
                f'{c["label"]}: {c["a"]} ↔ {c["b"]}' for c in r.contradictions) + ')')
        r.explanation.append(f'S = {raw:.3f} − {r.penalty:.3f} = {r.S:.3f}; повнота даних {known_w:.0%}; '
                             f'S на відомих компонентах {r.S_known:.3f}')
        return r

    def band(self, s: float) -> str:
        t = self.thresholds
        if s >= t['very']:
            return 'very'
        if s >= t['moderate']:
            return 'moderate'
        if s >= t['weak']:
            return 'weak'
        return 'incompatible'

    def to_params(self) -> dict:
        return {'weights': self.w, 'thresholds': self.thresholds, 'penalty_scale': self.penalty_scale, 'version': self.version}

    @classmethod
    def from_params(cls, p: dict, **kw) -> 'SimilarityModel':
        return cls(p.get('weights'), p.get('thresholds'), penalty_scale=float(p.get('penalty_scale', 1.0)),
                   version=p.get('version', SIM_VERSION), **kw)


# ───────────────────────────── завантаження векторів ─────────────────────────────
def load_vectors(db, ids: list[int]) -> dict[int, CaseVec]:
    out: dict[int, CaseVec] = {}
    if not ids:
        return out
    with db.read() as c:
        for i in range(0, len(ids), 800):
            part = ids[i:i + 800]
            q = ','.join('?' * len(part))
            for r in c.execute(f'SELECT d.id, d.doc_id, d.category, d.category_code, d.instance, d.judgment_code, d.court_id, '
                               f'd.adjudication_date, d.has_text, d.text_level, d.data_level, d.verification, ct.region_code, '
                               f'o.code AS ocode, o.group_code FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
                               f'LEFT JOIN outcomes o ON o.decision_id=d.id WHERE d.id IN ({q})', part):
                out[r['id']] = CaseVec(r['id'], r['doc_id'], r['category'] or '', r['category_code'] or '', r['instance'] or '',
                                       r['judgment_code'] or '', r['region_code'] or '', r['court_id'], r['adjudication_date'] or '',
                                       bool(r['has_text']), r['text_level'] or 'none', r['data_level'] or '',
                                       r['verification'] or '', outcome=r['ocode'] or 'unknown',
                                       outcome_group=r['group_code'] or 'unknown')
            for r in c.execute(f'SELECT dn.decision_id, n.code, n.article, n.part, dn.role FROM decision_norms dn JOIN legal_norms n '
                               f'ON n.id=dn.norm_id WHERE dn.decision_id IN ({q})', part):
                out[r[0]].norms[(r[1], r[2], r[3])] = r[4]
            for r in c.execute(f'SELECT decision_id, proposition, status, court_finding FROM fact_states WHERE decision_id IN ({q})',
                               part):
                out[r[0]].states[r[1]] = r[2]
                out[r[0]].findings[r[1]] = r[3]
            for r in c.execute(f'SELECT decision_id, evidence_type, state FROM evidence_items WHERE decision_id IN ({q})', part):
                out[r[0]].evidence[r[1]] = r[2]
            for r in c.execute(f'SELECT decision_id, role FROM parties WHERE decision_id IN ({q})', part):
                out[r[0]].parties.add(r[1])
            for r in c.execute(f"SELECT decision_id, vector FROM embeddings WHERE model='tf-reasoning' AND decision_id IN ({q})", part):
                try:
                    out[r[0]].reasoning = json.loads(zlib.decompress(r[1]).decode('utf-8'))
                except (zlib.error, ValueError):
                    pass
    return out


def reasoning_tf(stems: list[str], top: int = 120) -> dict:
    return dict(Counter(stems).most_common(top))


def compute_idf(db) -> dict:
    """IDF основ слів мотивувальних частин за всім корпусом (для R)."""
    df: Counter = Counter()
    n = 0
    with db.read() as c:
        for r in c.execute("SELECT vector FROM embeddings WHERE model='tf-reasoning'"):
            try:
                df.update(json.loads(zlib.decompress(r[0]).decode('utf-8')).keys())
                n += 1
            except (zlib.error, ValueError):
                continue
    return {t: math.log((1 + n) / (1 + k)) + 1.0 for t, k in df.items()}


# ───────────────────────────── калібрування ─────────────────────────────
def _spearman(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return round(cov / (sx * sy), 4) if sx and sy else None


def concordance(scores: list[float], labels: list[int]) -> float | None:
    """Частка правильно впорядкованих пар з різними мітками (AUC-подібна міра для порядкової шкали)."""
    good = tot = 0.0
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            if labels[i] == labels[j]:
                continue
            tot += 1
            hi, lo = (i, j) if labels[i] > labels[j] else (j, i)
            if scores[hi] > scores[lo]:
                good += 1
            elif scores[hi] == scores[lo]:
                good += 0.5
    return round(good / tot, 4) if tot else None


def split_by_decision(pairs: list[tuple], test_share: float = 0.3, seed: int = 22):
    """Розбиття без витоку: рішення належить або train, або test (за детермінованим хешем); пари «навпіл» — виключаються."""
    def side(did):
        h = int(hashlib.sha256(f'{seed}:{did}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return 'test' if h < test_share else 'train'
    train, test, mixed = [], [], 0
    for p in pairs:
        sa, sb = side(p[0]), side(p[1])
        if sa == sb == 'train':
            train.append(p)
        elif sa == sb == 'test':
            test.append(p)
        else:
            mixed += 1
    return train, test, mixed


def fit_thresholds(scores: list[float], labels: list[int]) -> dict:
    """Пороги між класами, що максимізують точність віднесення до смуг (перебір по фактичних значеннях)."""
    if not scores:
        return dict(DEFAULT_THRESHOLDS)
    cand = sorted(set(round(s, 3) for s in scores)) + [1.01]
    best = None
    for t_weak in cand:
        for t_mod in [c for c in cand if c >= t_weak]:
            for t_very in [c for c in cand if c >= t_mod]:
                acc = sum(1 for s, lab in zip(scores, labels)
                          if (3 if s >= t_very else 2 if s >= t_mod else 1 if s >= t_weak else 0) == lab)
                if best is None or acc > best[0]:
                    best = (acc, t_weak, t_mod, t_very)
        if len(cand) > 60:
            break   # обмеження перебору для великих наборів (далі — грубша сітка)
    if len(cand) > 60:
        grid = [i / 50 for i in range(51)]
        best = None
        for t_weak in grid:
            for t_mod in [g for g in grid if g >= t_weak]:
                for t_very in [g for g in grid if g >= t_mod]:
                    acc = sum(1 for s, lab in zip(scores, labels)
                              if (3 if s >= t_very else 2 if s >= t_mod else 1 if s >= t_weak else 0) == lab)
                    if best is None or acc > best[0]:
                        best = (acc, t_weak, t_mod, t_very)
    return {'weak': best[1], 'moderate': best[2], 'very': best[3]}


def evaluate_pairs(model: SimilarityModel, comps_list: list[tuple[SimResult, int]]) -> dict:
    scores, labels = [], []
    for res, lab in comps_list:
        scores.append(res.S)
        labels.append(lab)
    bands = [LABEL_ORD[model.band(s)] for s in scores]
    conf = [[0] * 4 for _ in range(4)]
    for t, p in zip(labels, bands):
        conf[3 - t][3 - p] += 1
    incompatible = [s for s, lab in zip(scores, labels) if lab == 0]
    relevant = [s for s, lab in zip(scores, labels) if lab >= 2]
    rejection = None
    if incompatible:
        rejection = round(sum(1 for s in incompatible if s < model.thresholds['weak']) / len(incompatible), 4)
    return {'n': len(scores), 'spearman': _spearman(scores, labels), 'concordance': concordance(scores, labels),
            'band_accuracy': round(sum(1 for t, p in zip(labels, bands) if t == p) / len(labels), 4) if labels else None,
            'confusion': {'labels': list(LABELS), 'matrix': conf},
            'rejection_quality': rejection, 'n_incompatible': len(incompatible), 'n_relevant': len(relevant),
            'mean_S_by_label': {LABELS[3 - k]: (round(sum(s for s, lab in zip(scores, labels) if lab == k) /
                                                       max(1, sum(1 for lab in labels if lab == k)), 4))
                                for k in range(4)}}


def calibrate(vectors: dict[int, CaseVec], pairs: list[tuple[int, int, str]], *, onto=None, base: SimilarityModel | None = None,
              seed: int = 22, test_share: float = 0.3, iterations: int = 400, edition_boundaries=None, idf=None) -> dict:
    """Налаштування ваг (НЕ навчання нейромережі): випадковий пошук + покоординатне уточнення на симплексі ваг,
    ціль — узгодженість порядку (concordance) S з експертними мітками на train; пороги — максимізація точності смуг.
    Оцінювання — на test без спільних рішень із train (контроль витоку)."""
    pairs = [(a, b, lab) for a, b, lab in pairs if a in vectors and b in vectors and lab in LABEL_ORD]
    train, test, mixed = split_by_decision(pairs, test_share, seed)
    base = base or SimilarityModel(onto=onto, edition_boundaries=edition_boundaries, idf=idf)
    out = {'method': 'weight tuning (random search + coordinate refinement) — не нейромережа', 'seed': seed,
           'n_pairs': len(pairs), 'n_train': len(train), 'n_test': len(test), 'excluded_mixed_pairs': mixed,
           'start_weights': dict(base.w)}
    if len(train) < 12 or len({lab for *_x, lab in train}) < 2:
        out['status'] = 'insufficient'
        out['note'] = 'Недостатньо розмічених пар для калібрування (потрібно ≥12 пар у train і ≥2 різні мітки).'
        return out
    comp_cache = {}
    for a, b, _lab in pairs:
        comp_cache[(a, b)] = base.compare(vectors[a], vectors[b])

    def score(w, scale, items):
        m = SimilarityModel(w, onto=onto, penalty_scale=scale, edition_boundaries=edition_boundaries, idf=idf)
        s, labs = [], []
        for a, b, lab in items:
            r = comp_cache[(a, b)]
            raw = sum(m.w[k] * v for k, v in r.components.items() if v is not None)
            s.append(max(0.0, raw - min(0.6, r.penalty / max(base.penalty_scale, 1e-9) * scale)))
            labs.append(LABEL_ORD[lab])
        return s, labs

    def objective(w, scale):
        s, labs = score(w, scale, train)
        return concordance(s, labs) or 0.0

    rng = random.Random(seed)
    best_w, best_scale = dict(base.w), base.penalty_scale
    best = objective(best_w, best_scale)
    start_obj = best
    keys = list(DEFAULT_WEIGHTS)
    for _ in range(iterations):
        raw = {k: max(0.0, best_w[k] + rng.gauss(0, 0.06)) for k in keys}
        tot = sum(raw.values()) or 1.0
        cand = {k: v / tot for k, v in raw.items()}
        scale = max(0.0, min(3.0, best_scale + rng.gauss(0, 0.2)))
        val = objective(cand, scale)
        if val > best + 1e-9:
            best, best_w, best_scale = val, cand, scale
    s_train, l_train = score(best_w, best_scale, train)
    thresholds = fit_thresholds(s_train, l_train)
    model = SimilarityModel(best_w, thresholds, onto=onto, penalty_scale=best_scale, edition_boundaries=edition_boundaries, idf=idf)
    start_model = SimilarityModel(base.w, base.thresholds, onto=onto, penalty_scale=base.penalty_scale,
                                  edition_boundaries=edition_boundaries, idf=idf)

    def results(m, items):
        return [(m.compare(vectors[a], vectors[b]), LABEL_ORD[lab]) for a, b, lab in items]
    out.update({'status': 'ok', 'weights': {k: round(v, 4) for k, v in best_w.items()}, 'penalty_scale': round(best_scale, 3),
                'thresholds': thresholds, 'train_concordance_start': start_obj, 'train_concordance': best,
                'train': evaluate_pairs(model, results(model, train)),
                'test': evaluate_pairs(model, results(model, test)) if test else None,
                'test_start_model': evaluate_pairs(start_model, results(start_model, test)) if test else None})
    out['params'] = model.to_params()
    return out


# ───────────────────────────── метрики пошуку ─────────────────────────────
def retrieval_metrics(model: SimilarityModel, vectors: dict[int, CaseVec], pairs: list[tuple[int, int, str]], *,
                      ks=(5, 10)) -> dict:
    """P@K, Recall@K, nDCG@K і якість відхилення — за розміченими парами (оцінюються лише розмічені кандидати;
    нерозмічені пари не вважаються ні релевантними, ні нерелевантними)."""
    by_q: dict[int, list[tuple[int, str]]] = {}
    for a, b, lab in pairs:
        if a in vectors and b in vectors:
            by_q.setdefault(a, []).append((b, lab))
    rows = []
    for q, items in by_q.items():
        ranked = sorted(items, key=lambda it: -model.compare(vectors[q], vectors[it[0]]).S)
        rel = [1 if lab in ('very', 'moderate') else 0 for _b, lab in ranked]
        gains = [LABEL_ORD[lab] for _b, lab in ranked]
        n_rel = sum(rel)
        row = {'query': q, 'n_judged': len(ranked), 'n_relevant': n_rel}
        for k in ks:
            row[f'P@{k}'] = round(sum(rel[:k]) / min(k, len(rel)), 4) if rel else None
            row[f'Recall@{k}'] = round(sum(rel[:k]) / n_rel, 4) if n_rel else None
            dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))
            ideal = sorted(gains, reverse=True)
            idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
            row[f'nDCG@{k}'] = round(dcg / idcg, 4) if idcg else None
        inc_pos = [i for i, (_b, lab) in enumerate(ranked) if lab == 'incompatible']
        rel_pos = [i for i, r in enumerate(rel) if r]
        if inc_pos and rel_pos:
            row['rejection'] = round(sum(1 for i in inc_pos if i > max(rel_pos)) / len(inc_pos), 4)
        rows.append(row)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None
    summary = {'queries': len(rows), **{f'{m}@{k}': mean(f'{m}@{k}') for k in ks for m in ('P', 'Recall', 'nDCG')},
               'rejection_quality': mean('rejection')}
    return {'summary': summary, 'per_query': rows}
