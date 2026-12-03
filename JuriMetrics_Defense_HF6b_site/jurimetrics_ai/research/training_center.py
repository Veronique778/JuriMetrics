"""AI Training & Evaluation Center (v21.0): експертна розмітка кількома особами, погодження, активне навчання,
незалежне оцінювання з повним набором метрик і порівняння моделей на ОДНІЙ тестовій вибірці.

Принципи:
  * модель НІКОЛИ не навчається на власних неперевірених відповідях: у навчання йдуть лише людські мітки
    (погоджені арбітром або однакові в усіх експертів);
  * мітки окремих експертів зберігаються окремо (rx_labels); підсумкова мітка — у rx_adjudications і лише вона
    синхронізується в ae_annotations (від імені службового користувача CONSENSUS_UID) для конвеєра навчання v20.x;
  * спліти train / validation / test — за групами справ (той самий номер справи та майже дублікати тексту — в одній
    частині), з прямою перевіркою витоку;
  * відсотки точності не показуються, якщо їх не обчислено на реальній тестовій вибірці."""
from __future__ import annotations

import json
import math
import time
import tracemalloc
from collections import Counter, defaultdict
from datetime import datetime

TC_VERSION = 'tc-21.0.1'
CONSENSUS_UID = 2100          # службовий «користувач» підсумкових (погоджених) міток в ae_annotations
LABEL_UK = {0: 'незіставні', 1: 'частково зіставні', 2: 'зіставні'}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


# ───────────────────────────── метрики ─────────────────────────────
def confusion(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': prec, 'recall': rec, 'f1': f1,
            'accuracy': (tp + tn) / len(y_true) if y_true else None}


def ranking_at_k(y_true: list[int], scores: list[float], ks=(5, 10, 20)) -> dict:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    pos = sum(y_true)
    out = {}
    for k in ks:
        top = order[:k]
        hit = sum(y_true[i] for i in top)
        out[f'P@{k}'] = hit / min(k, len(order)) if order else None
        out[f'R@{k}'] = hit / pos if pos else None
        dcg = sum(y_true[i] / math.log2(r + 2) for r, i in enumerate(top))
        idcg = sum(1 / math.log2(r + 2) for r in range(min(k, pos)))
        out[f'nDCG@{k}'] = dcg / idcg if idcg else None
    return out


def calibration(y_true: list[int], probs: list[float], bins: int = 10) -> dict:
    """Аналіз калібрування (лише якщо оцінки трактуються як імовірності): діаграма надійності, ECE, Brier."""
    n = len(y_true)
    if not n:
        return {'n': 0}
    table = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            table.append({'bin': [lo, hi], 'n': 0})
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(y_true[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(acc - conf)
        table.append({'bin': [lo, hi], 'n': len(idx), 'mean_predicted': conf, 'observed_rate': acc})
    brier = sum((p - y) ** 2 for p, y in zip(probs, y_true)) / n
    return {'n': n, 'bins': table, 'ece': ece, 'brier': brier}


def full_metrics(y_true: list[int], scores: list[float], *, threshold: float = 0.5, ks=(5, 10, 20),
                 probabilistic: bool = True) -> dict:
    pred = [1 if s >= threshold else 0 for s in scores]
    out = {'n': len(y_true), 'positives': sum(y_true), 'threshold': threshold, 'confusion': confusion(y_true, pred)}
    out.update(ranking_at_k(y_true, scores, ks))
    if probabilistic:
        out['calibration'] = calibration(y_true, [min(1.0, max(0.0, s)) for s in scores])
    return out


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] / n * cb[c] / n for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# ───────────────────────────── центр ─────────────────────────────
class TrainingCenter:
    def __init__(self, engine):
        self.engine = engine
        self.storage = engine.storage
        self.onto = engine.onto

    # --- розмітка ---
    def label(self, annotator: str, case_a: int, case_b: int, comparable: int, *, same=(), different=(),
              evidence_ok: bool | None = None, ai_error: str = '', explanation: str = '') -> None:
        if comparable not in (0, 1, 2):
            raise ValueError('Мітка зіставності: 0 — незіставні, 1 — частково, 2 — зіставні.')
        if not annotator.strip():
            raise ValueError('Вкажіть ім\'я / код експерта.')
        a, b = _key(int(case_a), int(case_b))
        if a == b:
            raise ValueError('Пара має складатися з двох різних справ.')
        with self.storage.tx() as db:
            db.execute('INSERT INTO rx_labels(annotator,case_a,case_b,comparable,same_json,diff_json,evidence_ok,ai_error,'
                       'explanation,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(annotator,case_a,case_b) '
                       'DO UPDATE SET comparable=excluded.comparable, same_json=excluded.same_json, diff_json=excluded.diff_json, '
                       'evidence_ok=excluded.evidence_ok, ai_error=excluded.ai_error, explanation=excluded.explanation, '
                       'updated_at=excluded.updated_at',
                       (annotator.strip(), a, b, comparable, json.dumps(list(same), ensure_ascii=False),
                        json.dumps(list(different), ensure_ascii=False), None if evidence_ok is None else int(evidence_ok),
                        ai_error, explanation, now(), now()))

    def labels(self) -> list[dict]:
        out = []
        for r in self.storage.read().execute('SELECT * FROM rx_labels ORDER BY case_a, case_b, annotator'):
            d = dict(r)
            d['same'], d['different'] = json.loads(d.pop('same_json')), json.loads(d.pop('diff_json'))
            out.append(d)
        return out

    def agreement(self) -> dict:
        """Згода між експертами (Коен κ для кожної пари експертів зі спільними парами) і перелік розбіжностей."""
        by = defaultdict(dict)
        for l in self.labels():
            by[(l['case_a'], l['case_b'])][l['annotator']] = l['comparable']
        annot = sorted({a for d in by.values() for a in d})
        kappas = []
        for i in range(len(annot)):
            for j in range(i + 1, len(annot)):
                x, y = annot[i], annot[j]
                common = [p for p, d in by.items() if x in d and y in d]
                if common:
                    a = [by[p][x] for p in common]
                    b = [by[p][y] for p in common]
                    kappas.append({'annotators': [x, y], 'pairs': len(common), 'kappa': cohen_kappa(a, b),
                                   'percent_agreement': sum(1 for u, v in zip(a, b) if u == v) / len(a)})
        adj = self.adjudications()
        disagreements = [{'case_a': p[0], 'case_b': p[1], 'labels': d, 'adjudicated': p in adj}
                         for p, d in by.items() if len(set(d.values())) > 1]
        multi = sum(1 for d in by.values() if len(d) >= 2)
        return {'pairs_labelled': len(by), 'pairs_multi': multi, 'annotators': annot, 'kappa': kappas,
                'disagreements': disagreements, 'open_disagreements': sum(1 for d in disagreements if not d['adjudicated'])}

    def adjudicate(self, case_a: int, case_b: int, comparable: int, *, adjudicator: str, note: str = '') -> None:
        a, b = _key(case_a, case_b)
        with self.storage.tx() as db:
            db.execute('INSERT INTO rx_adjudications(case_a,case_b,comparable,adjudicator,note,created_at) VALUES(?,?,?,?,?,?) '
                       'ON CONFLICT(case_a,case_b) DO UPDATE SET comparable=excluded.comparable, adjudicator=excluded.adjudicator, '
                       'note=excluded.note, created_at=excluded.created_at', (a, b, comparable, adjudicator, note, now()))

    def adjudications(self) -> dict:
        return {(r['case_a'], r['case_b']): dict(r) for r in self.storage.read().execute('SELECT * FROM rx_adjudications')}

    def gold(self, *, require_two: bool = False) -> list[dict]:
        """Підсумкові людські мітки: арбітраж > одностайність ≥ 2 експертів > один експерт (якщо require_two=False)."""
        by = defaultdict(dict)
        for l in self.labels():
            by[(l['case_a'], l['case_b'])][l['annotator']] = l['comparable']
        adj = self.adjudications()
        out = []
        for p in sorted(set(by) | set(adj)):
            if p in adj:
                out.append({'a': p[0], 'b': p[1], 'y': adj[p]['comparable'], 'basis': 'арбітраж'})
                continue
            vals = set(by[p].values())
            if len(vals) == 1 and (len(by[p]) >= 2 or not require_two):
                out.append({'a': p[0], 'b': p[1], 'y': vals.pop(), 'basis': 'одностайно' if len(by[p]) >= 2 else 'один експерт'})
        return out

    def sync_to_training(self, *, require_two: bool = False) -> dict:
        """Записує ЛИШЕ підсумкові людські мітки в ae_annotations (службовий користувач) для навчання JM-PairNet."""
        gold = self.gold(require_two=require_two)
        for g in gold:
            self.storage.upsert_annotation(CONSENSUS_UID, g['a'], g['b'], comparability=int(g['y']),
                                           note=f'v21 підсумкова мітка ({g["basis"]})')
        return {'synced': len(gold), 'by_basis': dict(Counter(g['basis'] for g in gold))}

    # --- активне навчання ---
    def suggestions(self, case_ids: list[int], *, n: int = 20, model_scorer=None) -> list[dict]:
        """Найінформативніші пари для ручної перевірки (а не випадкові): неоднозначні (оцінка біля 0.5), розбіжність
        експертів, суперечливі факти, ймовірні помилки розпізнавання, рідкісні ознаки, низька впевненість результату."""
        from jurimetrics_ai.autonomous_engine import jurimetry as J  # noqa: F401

        from .lab import vectors
        if len(case_ids) > 3000:
            raise ValueError(f'Для пропозиції пар оберіть набір до 3000 рішень (зараз {len(case_ids)}): пошук пар має складність n².')
        vecs = vectors(self.engine, list(case_ids))
        labelled = {(l['case_a'], l['case_b']) for l in self.labels()}
        rows = self.storage.get_cases([v.id for v in vecs], with_text=False)
        freq = Counter(c for v in vecs for c in v.concepts)
        conflict_cases = set()
        for cid, r in rows.items():
            try:
                pj = json.loads(r.get('profile_json') or '{}')
            except ValueError:
                pj = {}
            if any('суперечлив' in (w or '') for w in pj.get('warnings', [])):
                conflict_cases.add(cid)
        ag = self.agreement()
        out = [{'a': d['case_a'], 'b': d['case_b'], 'priority': 1.0, 'reasons': ['розбіжність між експертами']}
               for d in ag['disagreements'] if not d['adjudicated']]
        seen = {(o['a'], o['b']) for o in out}
        pairs = J.build_pairs(vecs, min_tau=0.3)
        for i, j, s, d in pairs.edges:
            a, b = vecs[i], vecs[j]
            key = _key(a.id, b.id)
            if key in labelled or key in seen:
                continue
            reasons, pr = [], 0.0
            score = model_scorer(a.id, b.id) if model_scorer else s
            amb = 1 - abs(score - 0.5) * 2
            if amb > 0.6:
                reasons.append(f'неоднозначна оцінка ({score:.2f})')
                pr += 0.5 * amb
            if d and s >= 0.7:
                reasons.append('схожі обставини, різні результати')
                pr += 0.3
            if a.id in conflict_cases or b.id in conflict_cases:
                reasons.append('суперечливі факти в тексті')
                pr += 0.3
            rare = [c for c in set(a.concepts) | set(b.concepts) if freq[c] <= max(1, len(vecs) // 50)]
            if rare:
                reasons.append('рідкісна ознака: ' + ', '.join(self.onto.label(c) for c in rare[:2]))
                pr += 0.2
            low = [x for x in (a.id, b.id) if (rows.get(x) or {}).get('outcome_confidence') == 'low']
            if low:
                reasons.append('низька впевненість розпізнавання результату')
                pr += 0.15
            if reasons:
                out.append({'a': key[0], 'b': key[1], 'priority': round(pr, 3), 'reasons': reasons, 'similarity': round(s, 3)})
        out.sort(key=lambda x: (-x['priority'], x['a'], x['b']))
        return out[:n]

    # --- оцінювання ---
    def evaluate_model(self, scorer, pairs: list[dict], *, name: str, threshold: float = 0.5, positive_min: int = 2) -> dict:
        """scorer(a, b) → [0, 1]. pairs — підсумкові людські мітки ТЕСТОВОЇ частини. Позитив: y ≥ positive_min."""
        if not pairs:
            return {'name': name, 'n': 0, 'note': 'Немає тестових пар з людськими мітками — метрики не обчислюються.'}
        tracemalloc.start()
        t0 = time.perf_counter()
        scores = [float(scorer(p['a'], p['b'])) for p in pairs]
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        y = [1 if p['y'] >= positive_min else 0 for p in pairs]
        m = full_metrics(y, scores, threshold=threshold)
        m.update({'name': name, 'seconds': dt, 'pairs_per_second': len(pairs) / dt if dt else None,
                  'peak_python_mb': peak / 1024 / 1024})
        if len(set(y)) < 2:
            m['warning'] = 'У тестовій частині лише один клас — частина метрик не має змісту.'
        return m

    def split(self, gold: list[dict], *, seed: int = 13, ratios=(0.6, 0.2, 0.2)) -> dict:
        """Поділ за кластерами справ (номер справи + майже дублікати тексту) — пари не «перетікають» між частинами."""
        from jurimetrics_ai.autonomous_engine.evaluation import group_split, leakage_check
        ids = sorted({x for g in gold for x in (g['a'], g['b'])})
        rows = self.storage.get_cases(ids, with_text=True)
        docs = [{'id': i, 'text': (rows.get(i) or {}).get('text', ''), 'case_number': (rows.get(i) or {}).get('case_number', '')}
                for i in ids if i in rows]
        sp = group_split(docs, ratios=ratios, seed=seed)
        where = {i: part for part, lst in sp['split'].items() for i in lst}
        parts = {'train': [], 'val': [], 'test': []}
        dropped = 0
        for g in gold:
            pa, pb = where.get(g['a']), where.get(g['b'])
            if pa is not None and pa == pb:
                parts[pa].append(g)
            else:
                dropped += 1
        leak = leakage_check(docs, sp) if len(docs) <= 3000 else {'checked': False}
        return {'parts': parts, 'dropped_cross': dropped, 'leakage': leak, 'sizes': {k: len(v) for k, v in parts.items()},
                'seed': seed}

    def compare_models(self, scorers: dict, *, seed: int = 13) -> dict:
        """Поточна / попередня модель / базовий метод — на ОДНАКОВІЙ тестовій частині підсумкових людських міток."""
        gold = self.gold()
        sp = self.split(gold, seed=seed)
        test = sp['parts']['test']
        return {'split': {k: v for k, v in sp.items() if k != 'parts'}, 'test_pairs': len(test),
                'models': {name: self.evaluate_model(fn, test, name=name) for name, fn in scorers.items()},
                'version': TC_VERSION}

    def scorers(self) -> dict:
        """Наявні оцінювачі: активна і попередня моделі JM-PairNet (якщо є) та базова схожість ознак."""
        from jurimetrics_ai.autonomous_engine import jurimetry as J
        from jurimetrics_ai.autonomous_engine.nn import PairNet, make_sample
        from jurimetrics_ai.autonomous_engine.profile import CaseProfile
        cache = {}

        def prof(cid):
            if cid not in cache:
                r = self.storage.get_case(cid, with_text=False) or {}
                cache[cid] = CaseProfile.from_json(r.get('profile_json') or '{}')
            return cache[cid]

        from .lab import vectors

        def base(a, b):
            va, vb = vectors(self.engine, [a, b])
            s, _ = J.similarity(va, vb)
            return s or 0.0
        out = {'базова схожість ознак': base}
        models = [m for m in self.storage.models() if m.get('name') == 'JM-PairNet']
        for label, m in (('JM-PairNet (поточна)', models[0] if models else None),
                         ('JM-PairNet (попередня)', models[1] if len(models) > 1 else None)):
            if m is None:
                continue
            w = self.storage.model_weights(m['id'])
            if not w:
                continue
            net = PairNet.from_dict(w)
            out[f'{label} v{m["version"]}'] = (lambda nn_: lambda a, b: nn_.predict(make_sample(prof(a), prof(b), self.onto)))(net)
        return out
