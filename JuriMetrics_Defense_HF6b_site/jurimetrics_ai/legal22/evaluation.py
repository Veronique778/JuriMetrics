"""JuriMetrics 22.0 — розмітка, версіонування датасетів, оцінювання й версії моделей.

Термінологія (без підміни понять):
  * ІНДЕКСАЦІЯ — побудова FTS5 / TF-IDF; нічого не «навчає»;
  * ЗМІНА ПРАВИЛ — нова версія коду класифікаторів (CAT_VERSION / ENGINE_VERSION); оцінюється на розмітці, але не навчається;
  * НАЛАШТУВАННЯ ВАГ — калібрування 7 ваг і порогів метрики S на експертних парах (similarity.calibrate);
  * НАВЧАННЯ ПАРАМЕТРІВ МОДЕЛІ — у v22 не виконується (окрім успадкованої малої мережі JM-PairNet v20).
Відтворюваність: фіксоване зерно, SHA-256 знімка розмітки, розбиття train/test за справою (номер справи / рішення) — без
витоку однієї справи в обидві частини.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from . import categories as cats
from .schema import now
from .similarity import LABEL_ORD, LABELS, SimilarityModel, calibrate, load_vectors, retrieval_metrics

STATUSES7 = ('ALLEGED', 'DENIED', 'DISPUTED', 'SUPPORTED', 'ESTABLISHED_BY_COURT', 'NOT_ESTABLISHED', 'UNKNOWN')


def add_pair(db, owner_id: int, a: int, b: int, label: str, *, note: str = '', synthetic: bool = False) -> None:
    if label not in LABEL_ORD:
        raise ValueError(f'мітка має бути одна з {LABELS}')
    a, b = sorted((int(a), int(b)))
    with db.write() as c:
        c.execute('INSERT INTO similarity_pairs(owner_id, a_id, b_id, label, note, synthetic, created_at) VALUES(?,?,?,?,?,?,?) '
                  'ON CONFLICT(owner_id, a_id, b_id) DO UPDATE SET label=excluded.label, note=excluded.note, created_at=excluded.created_at',
                  (owner_id, a, b, label, note, int(synthetic), now()))


def pairs(db, owner_id: int) -> list[tuple[int, int, str]]:
    return [(r['a_id'], r['b_id'], r['label']) for r in db.rows(
        "SELECT sp.a_id, sp.b_id, sp.label FROM similarity_pairs sp "
        "JOIN decisions a ON a.id=sp.a_id AND a.data_level='official_metadata' "
        "JOIN decisions b ON b.id=sp.b_id AND b.data_level='official_metadata' "
        "WHERE sp.owner_id=? AND sp.synthetic=0 ORDER BY sp.id", (owner_id,))]


def label_fact(db, owner_id: int, decision_id: int, proposition: str, status: str, note: str = '') -> None:
    if status not in STATUSES7:
        raise ValueError(status)
    with db.write() as c:
        c.execute('INSERT INTO expert_labels(owner_id, kind, decision_id, target, value, note, created_at) VALUES(?,?,?,?,?,?,?) '
                  'ON CONFLICT(owner_id, kind, decision_id, target) DO UPDATE SET value=excluded.value, note=excluded.note',
                  (owner_id, 'fact_status', decision_id, proposition, status, note, now()))
        c.execute("UPDATE fact_states SET status=?, verified='expert_corrected' WHERE decision_id=? AND proposition=? AND status != ?",
                  (status, decision_id, proposition, status))
        c.execute("UPDATE fact_states SET verified='expert_confirmed' WHERE decision_id=? AND proposition=? AND status = ? "
                  "AND verified='auto'", (decision_id, proposition, status))
        c.execute('INSERT INTO verification_records(decision_id, target, field, new_value, verdict, user_id, note, created_at) '
                  'VALUES(?,?,?,?,?,?,?,?)', (decision_id, 'fact_states', proposition, status, 'expert_label', owner_id, note, now()))


def snapshot(db, owner_id: int, kind: str, name: str = '') -> dict:
    """Версія датасету: SHA-256 відсортованого вмісту розмітки + маніфест (для відтворюваності)."""
    if kind == 'pairs':
        rows = [dict(a_id=a,b_id=b,label=label) for a,b,label in pairs(db, owner_id)]
    else:
        rows = db.rows('SELECT decision_id, target, value FROM expert_labels WHERE owner_id=? AND kind=? ORDER BY decision_id, target',
                       (owner_id, kind))
    blob = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode('utf-8')
    sha = hashlib.sha256(blob).hexdigest()
    with db.write() as c:
        prev = c.execute('SELECT id FROM dataset_versions WHERE owner_id=? AND kind=? AND sha256=?', (owner_id, kind, sha)).fetchone()
        if prev:
            return {'id': prev[0], 'sha256': sha, 'n': len(rows), 'new': False}
        vid = c.execute('INSERT INTO dataset_versions(owner_id, name, kind, sha256, n, manifest, created_at) VALUES(?,?,?,?,?,?,?)',
                        (owner_id, name or f'{kind} {now()}', kind, sha, len(rows), blob.decode('utf-8'), now())).lastrowid
    return {'id': vid, 'sha256': sha, 'n': len(rows), 'new': True}


def case_group_split(db, ids: list[int], test_share: float = 0.3, seed: int = 22) -> tuple[set, set]:
    """Розбиття за СПРАВОЮ: усі рішення однієї справи (номер справи) — в одній частині (контроль витоку)."""
    key = {}
    for r in db.rows(f'SELECT id, coalesce(case_id, -id) AS g FROM decisions WHERE id IN ({",".join("?" * len(ids))})', ids) if ids else []:
        key[r['id']] = r['g']
    train, test = set(), set()
    for did in ids:
        h = int(hashlib.sha256(f'{seed}:{key.get(did, did)}'.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        (test if h < test_share else train).add(did)
    return train, test


def evaluate_outcomes(db, owner_id: int) -> dict:
    """Оцінка ПРАВИЛ класифікації результату (auto_code) на експертній розмітці — матриця помилок за категоріями."""
    rows = db.rows("SELECT e.decision_id, e.value AS gold, o.auto_code AS pred, d.category FROM expert_labels e JOIN outcomes o ON "
                   "o.decision_id=e.decision_id JOIN decisions d ON d.id=e.decision_id WHERE e.owner_id=? AND e.kind='outcome'",
                   (owner_id,))
    out = {'n': len(rows), 'rules_version': cats.CAT_VERSION, 'note': 'оцінювання правил, а не навчання', 'per_category': {}}
    by = {}
    for r in rows:
        by.setdefault(r['category'] or '—', []).append(r)
    for cat, rs in by.items():
        out['per_category'][cat] = confusion([r['gold'] for r in rs], [r['pred'] or 'unknown' for r in rs])
    if rows:
        out['overall'] = confusion([r['gold'] for r in rows], [r['pred'] or 'unknown' for r in rows])
    return out


def evaluate_facts(db, owner_id: int) -> dict:
    # оцінюється АВТОМАТИЧНЕ значення (auto_status), а не стан після виправлення експертом
    rows = db.rows("SELECT e.value AS gold, coalesce(a.auto_status, a.status, 'UNKNOWN') AS pred FROM expert_labels e LEFT JOIN "
                   "fact_states a ON a.decision_id=e.decision_id AND a.proposition=e.target "
                   "WHERE e.owner_id=? AND e.kind='fact_status'", (owner_id,))
    return {'n': len(rows), **(confusion([r['gold'] for r in rows], [r['pred'] for r in rows]) if rows else {})}


def confusion(gold: list[str], pred: list[str]) -> dict:
    labels = sorted(set(gold) | set(pred))
    idx = {k: i for i, k in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    per = {}
    f1s = []
    for k in labels:
        i = idx[k]
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(len(labels))) - tp
        fn = sum(m[i]) - tp
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if (prec is not None and rec is not None) else None)
        per[k] = {'precision': round(prec, 4) if prec is not None else None, 'recall': round(rec, 4) if rec is not None else None,
                  'f1': round(f1, 4) if f1 is not None else None, 'support': sum(m[i])}
        if sum(m[i]):
            f1s.append(f1 or 0.0)
    n = len(gold)
    return {'labels': labels, 'matrix': m, 'accuracy': round(sum(m[i][i] for i in range(len(labels))) / n, 4) if n else None,
            'macro_f1': round(sum(f1s) / len(f1s), 4) if f1s else None, 'per_class': per,
            'coverage': round(sum(1 for p in pred if p != 'unknown') / n, 4) if n else None}


def run_calibration(db, search, owner_id: int, *, seed: int = 22, test_share: float = 0.3, note: str = '') -> dict:
    prs = pairs(db, owner_id)
    ids = sorted({x for a, b, _ in prs for x in (a, b)})
    vecs = load_vectors(db, ids)
    ds = snapshot(db, owner_id, 'pairs')
    res = calibrate(vecs, prs, onto=search.onto, seed=seed, test_share=test_share, idf=search.idf())
    res['dataset_version'] = ds
    synth = db.scalar('SELECT count(*) FROM similarity_pairs WHERE owner_id=? AND synthetic=1', (owner_id,)) or 0
    res['synthetic_pairs'] = synth
    if synth:
        res['warning'] = f'{synth} з {len(prs)} пар позначено як синтетичні — метрики стосуються контрольних даних, а не реальної практики.'
    if res.get('status') == 'ok':
        model = SimilarityModel.from_params(res['params'], onto=search.onto, idf=search.idf())
        res['retrieval_test'] = retrieval_metrics(model, vecs, [p for p in prs if p in _test_pairs(res, prs, seed, test_share)])['summary']
        with db.write() as c:
            n_prev = c.execute("SELECT count(*) FROM model_versions WHERE owner_id=? AND kind='similarity_weights'", (owner_id,)).fetchone()[0]
            vid = c.execute('INSERT INTO model_versions(owner_id, kind, version, params, metrics, dataset_version, method, active, created_at, '
                            'note) VALUES(?,?,?,?,?,?,?,?,?,?)',
                            (owner_id, 'similarity_weights', f'S-cal-{n_prev + 1}', json.dumps(res['params']),
                             json.dumps({k: res.get(k) for k in ('train', 'test', 'test_start_model', 'retrieval_test')}, ensure_ascii=False),
                             ds['id'], res['method'], 0, now(), note)).lastrowid
        res['model_version_id'] = vid
    return res


def _test_pairs(res, prs, seed, test_share):
    from .similarity import split_by_decision
    _train, test, _mixed = split_by_decision(prs, test_share, seed)
    return set(test)


def model_versions(db, owner_id: int, kind: str = 'similarity_weights') -> list[dict]:
    return db.rows('SELECT id, version, params, metrics, dataset_version, method, active, created_at, note FROM model_versions '
                   'WHERE owner_id=? AND kind=? ORDER BY id', (owner_id, kind))


def activate(db, owner_id: int, version_id: int | None, kind: str = 'similarity_weights') -> None:
    """Активувати версію (або None — повернутися до стартових ваг). Відкат = активація попередньої версії."""
    with db.write() as c:
        c.execute('UPDATE model_versions SET active=0 WHERE owner_id=? AND kind=?', (owner_id, kind))
        if version_id is not None:
            if c.execute('UPDATE model_versions SET active=1 WHERE id=? AND owner_id=? AND kind=?', (version_id, owner_id, kind)).rowcount != 1:
                raise KeyError(version_id)
        db.audit('model_activate', user_id=owner_id, details={'kind': kind, 'version_id': version_id}, c=c)


def active_model(db, search, owner_id: int) -> SimilarityModel:
    # Historical weights might have been fitted on synthetic or unverified pairs.
    # Do not activate legacy models without a trusted-source manifest.
    rows = []
    if rows:
        return SimilarityModel.from_params(json.loads(rows[0]['params']), onto=search.onto, idf=search.idf())
    return SimilarityModel(onto=search.onto, idf=search.idf())


def compare_versions(db, owner_id: int) -> list[dict]:
    out = []
    for v in model_versions(db, owner_id):
        m = json.loads(v['metrics'] or '{}')
        t = m.get('test') or {}
        out.append({'id': v['id'], 'version': v['version'], 'active': bool(v['active']), 'created_at': v['created_at'],
                    'dataset_version': v['dataset_version'], 'test_concordance': t.get('concordance'),
                    'test_spearman': t.get('spearman'), 'test_band_accuracy': t.get('band_accuracy'),
                    'rejection_quality': t.get('rejection_quality'),
                    'retrieval': m.get('retrieval_test')})
    return out


def label_counts(db, owner_id: int) -> dict:
    return {'pairs': dict(Counter(r[2] for r in pairs(db, owner_id))),
            'outcome_labels': db.scalar("SELECT count(*) FROM expert_labels WHERE owner_id=? AND kind='outcome'", (owner_id,)),
            'fact_labels': db.scalar("SELECT count(*) FROM expert_labels WHERE owner_id=? AND kind='fact_status'", (owner_id,))}


__all__ = ['add_pair', 'pairs', 'label_fact', 'snapshot', 'case_group_split', 'evaluate_outcomes', 'evaluate_facts', 'confusion',
           'run_calibration', 'model_versions', 'activate', 'active_model', 'compare_versions',
           'label_counts', 'load_vectors', 'retrieval_metrics']
