"""V27 · Інфраструктура масштабування корпусу до 10 000 / 25 000 / 50 000 / 100 000 повнотекстових документів
підтвердженого походження. ЦІЛЬОВІ обсяги, а не фактичні результати. Масове отримання НЕ запускається без дозволу.

Етапи (кожен ідемпотентний, журнал <профіль>/corpus_scale/journal.jsonl — відновлення після переривання):
  1. plan — квоти збалансованої вибірки з ОФІЦІЙНИХ метаданих (вид судочинства × форма рішення × рік × регіон суду),
     пропорційно-обмежене розподілення (жоден шар > max_share), детерміноване зерно; лише підрахунок.
  2. fetch — ЛИШЕ legal23.fulltext.run_queue (doc_url офіційних відкритих даних, послідовно, пауза ≥ 2 с, ≤ 500 за етап,
     зупинка на першій відмові 403 / 429 / CAPTCHA, без обходів). Потребує ЯВНОЇ згоди на конкретний етап і дати
     перевірки умов доступу; інакше відмова.
  3. verify — оригінальні байти → SHA-256 → збіг тексту, реквізити (суд, номер справи, дата) з метаданими —
     legal24.provenance / recovery.offline_reverify; непідтверджені — у КАРАНТИН (не видаляються, не використовуються).
  4. dedup — MinHash / LSH (Jaccard ≥ 0.8) інкрементально: сигнатури нових документів додаються до індексу.
  5. qc — довжина, частка кирилиці, наявність резолютивної частини, покриття класифікатора результату.
  6. index — інкрементальне оновлення пошукового індексу JM-Semantic (лише для активної підтвердженої моделі).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TARGETS = (10_000, 25_000, 50_000, 100_000)
STAGE_SIZE = 500
_CYR = re.compile(r'[а-яіїєґ]', re.I)


def root(profile) -> Path:
    p = Path(profile) / 'corpus_scale'
    p.mkdir(parents=True, exist_ok=True)
    return p


def journal(profile, event: str, **kw) -> None:
    with open(root(profile) / 'journal.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps({'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'event': event, **kw}, ensure_ascii=False) + '\n')


def done_events(profile) -> list[dict]:
    p = root(profile) / 'journal.jsonl'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.is_file() else []


# ───────────────────────── 1. план ─────────────────────────
def strata(con: sqlite3.Connection) -> list[dict]:
    """Шари кандидатів без тексту з офіційних метаданих."""
    q = ("SELECT d.justice_kind_code jk, d.judgment_code jc, substr(d.adjudication_date,1,4) y, substr(coalesce(d.court_code,''),1,2) reg, "
         "count(*) n FROM decisions d WHERE d.data_level='official_metadata' AND d.has_text=0 AND d.doc_url IS NOT NULL AND "
         "d.doc_url != '' AND coalesce(d.reg_status,'active') != 'removed' GROUP BY 1,2,3,4")
    return [dict(zip(('justice_kind', 'judgment', 'year', 'region', 'n'), r)) for r in con.execute(q)]


def allocate(strata_rows: list[dict], total: int, *, max_share: float = 0.15, min_per: int = 0) -> list[dict]:
    """Пропорційне розподілення з обмеженням частки шару (max_share) і стелею = наявна кількість кандидатів.
    Надлишок від обмежених шарів перерозподіляється між рештою (ітеративно)."""
    rows = [dict(r, quota=0) for r in strata_rows if r['n'] > 0]
    cap_share = max(1, int(max_share * total))
    left = total
    active = list(range(len(rows)))
    for _ in range(50):
        if left <= 0 or not active:
            break
        N = sum(rows[i]['n'] - rows[i]['quota'] for i in active)
        if N <= 0:
            break
        add = {i: (rows[i]['n'] - rows[i]['quota']) / N * left for i in active}
        new_active = []
        used = 0
        for i in active:
            lim = min(rows[i]['n'], cap_share)
            q = min(lim, rows[i]['quota'] + int(math.floor(add[i])))
            used += q - rows[i]['quota']
            rows[i]['quota'] = q
            if q < lim:
                new_active.append(i)
        left -= used
        if used == 0:
            for i in sorted(new_active, key=lambda i: -(rows[i]['n'] - rows[i]['quota']))[:left]:
                rows[i]['quota'] += 1
            left = total - sum(r['quota'] for r in rows)
            break
        active = new_active
    return [r for r in rows if r['quota'] > 0]


def plan(profile, db_path: Path, *, current_verified: int, targets=TARGETS, yield_rate: float | None = None) -> dict:
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    st = strata(con)
    cand = sum(r['n'] for r in st)
    out = {'current_verified_fulltexts': current_verified, 'candidates_without_text': cand, 'strata': len(st), 'targets': []}
    for T in targets:
        need = max(0, T - current_verified)
        fetch = math.ceil(need / yield_rate) if yield_rate else need
        al = allocate(st, min(fetch, cand))
        by_jk = Counter()
        for r in al:
            by_jk[str(r['justice_kind'])] += r['quota']
        out['targets'].append({'target_verified': T, 'need_new_verified': need, 'observed_verify_yield': yield_rate,
                               'texts_to_request': fetch, 'feasible_from_metadata': fetch <= cand,
                               'stages_of_500': math.ceil(fetch / STAGE_SIZE), 'by_justice_kind': dict(by_jk),
                               'strata_used': len(al),
                               'min_days_at_2s_pause': round(fetch * 2.0 / 86400, 1)})
    out['status'] = 'ПЛАН — цільові обсяги, нічого не завантажено'
    (root(profile) / 'plan.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    journal(profile, 'plan', candidates=cand)
    return out


# ───────────────────────── 2. дозвіл на етап ─────────────────────────
def authorize(profile, stage: int, *, consent_stage: int | None, terms_checked_on: str | None) -> dict:
    """Етап отримання дозволено лише з явною згодою на ЦЕЙ етап і датою перевірки умов доступу (≤ 30 днів)."""
    if consent_stage != stage:
        return {'allowed': False, 'reason': f'немає явної згоди на етап {stage} (--consent-stage {stage})'}
    try:
        d = time.mktime(time.strptime(terms_checked_on or '', '%Y-%m-%d'))
    except ValueError:
        return {'allowed': False, 'reason': 'не вказано дату перевірки умов доступу (--terms-checked РРРР-ММ-ДД)'}
    if time.time() - d > 30 * 86400:
        return {'allowed': False, 'reason': 'умови доступу перевірено понад 30 днів тому — перевірте знову'}
    journal(profile, 'authorized', stage=stage, terms_checked_on=terms_checked_on)
    return {'allowed': True, 'stage': stage, 'max_docs': STAGE_SIZE}


# ───────────────────────── 3. карантин ─────────────────────────
def quarantine_db(profile) -> sqlite3.Connection:
    con = sqlite3.connect(root(profile) / 'quarantine.sqlite3')
    con.execute('CREATE TABLE IF NOT EXISTS quarantine(doc_id TEXT PRIMARY KEY, reason TEXT NOT NULL, raw_sha256 TEXT, '
                'text_sha256 TEXT, stage INTEGER, at TEXT NOT NULL)')
    return con


def quarantine(profile, doc_id: str, reason: str, *, raw: bytes | None = None, text: str | None = None, stage: int | None = None):
    con = quarantine_db(profile)
    con.execute('INSERT OR REPLACE INTO quarantine VALUES(?,?,?,?,?,?)',
                (str(doc_id), reason, hashlib.sha256(raw).hexdigest() if raw else None,
                 hashlib.sha256(text.encode('utf-8')).hexdigest() if text else None, stage, time.strftime('%Y-%m-%dT%H:%M:%S')))
    con.commit()


def quarantine_report(profile) -> dict:
    con = quarantine_db(profile)
    rows = con.execute('SELECT reason, count(*) FROM quarantine GROUP BY 1').fetchall()
    return {'total': sum(n for _, n in rows), 'by_reason': dict(rows)}


# ───────────────────────── 4. інкрементальна дедуплікація ─────────────────────────
class MinHashIndex:
    """MinHash (64 перестановки, 16 смуг × 4) на 5-грамах основ; сигнатури зберігаються — нові документи порівнюються
    лише з кандидатами з тих самих кошиків (інкрементально, без перерахунку всього корпусу)."""

    def __init__(self, path: Path, perms: int = 64, bands: int = 16, threshold: float = 0.8):
        self.path, self.perms, self.bands, self.thr = Path(path), perms, bands, threshold
        rng = np.random.RandomState(26)
        self.a = rng.randint(1, 1 << 30, size=perms).astype(np.uint64)
        self.b = rng.randint(0, 1 << 30, size=perms).astype(np.uint64)
        self.con = sqlite3.connect(self.path)
        self.con.execute('CREATE TABLE IF NOT EXISTS sig(doc_id TEXT PRIMARY KEY, sig BLOB NOT NULL, sh BLOB NOT NULL)')
        self.con.execute('CREATE TABLE IF NOT EXISTS band(b INTEGER, key BLOB, doc_id TEXT)')
        self.con.execute('CREATE INDEX IF NOT EXISTS band_ix ON band(b, key)')

    @staticmethod
    def shingles(stems, n=5, limit=600):
        return {' '.join(stems[i:i + n]) for i in range(0, max(0, min(len(stems), limit) - n + 1))}

    def signature(self, sh: set) -> np.ndarray:
        if not sh:
            return np.zeros(self.perms, dtype=np.uint64)
        h = np.array([int.from_bytes(hashlib.blake2b(x.encode('utf-8'), digest_size=7).digest(), 'big') for x in sh], dtype=np.uint64)
        return ((np.outer(h, self.a) + self.b) % np.uint64((1 << 61) - 1)).min(axis=0)

    def add(self, doc_id: str, stems: list[str]) -> list[tuple[str, float]]:
        """Додати документ; повертає майже-дублікати серед уже проіндексованих (Jaccard ≥ threshold)."""
        if self.con.execute('SELECT 1 FROM sig WHERE doc_id=?', (doc_id,)).fetchone():
            return []
        sh = self.shingles(stems)
        sig = self.signature(sh)
        rows = self.perms // self.bands
        cand = set()
        for bnd in range(self.bands):
            key = sig[bnd * rows:(bnd + 1) * rows].tobytes()
            cand |= {r[0] for r in self.con.execute('SELECT doc_id FROM band WHERE b=? AND key=?', (bnd, key))}
            self.con.execute('INSERT INTO band VALUES(?,?,?)', (bnd, key, doc_id))
        dups = []
        for c in cand:
            row = self.con.execute('SELECT sh FROM sig WHERE doc_id=?', (c,)).fetchone()
            other = set(json.loads(row[0])) if row else set()
            j = len(sh & other) / max(1, len(sh | other))
            if j >= self.thr:
                dups.append((c, round(j, 3)))
        self.con.execute('INSERT INTO sig VALUES(?,?,?)', (doc_id, sig.tobytes(), json.dumps(sorted(sh), ensure_ascii=False)))
        self.con.commit()
        return dups


# ───────────────────────── 5. контроль якості ─────────────────────────
def qc(text: str) -> dict:
    from jurimetrics_ai.autonomous_engine.sections import segment
    t = text or ''
    letters = sum(ch.isalpha() for ch in t)
    seg = segment(t)
    res = {'chars': len(t), 'cyrillic_share': round(len(_CYR.findall(t)) / max(1, letters), 3),
           'dispositive_found': bool(seg.dispositive_found)}
    res['ok'] = res['chars'] >= 800 and res['cyrillic_share'] >= 0.8 and res['dispositive_found']
    res['problems'] = [p for p, bad in (('закороткий текст', res['chars'] < 800), ('мала частка кирилиці', res['cyrillic_share'] < 0.8),
                                        ('немає резолютивної частини', not res['dispositive_found'])) if bad]
    return res


def ingest_verified(profile, docs, *, index: MinHashIndex, stage: int | None = None) -> dict:
    """Пакет уже ПІДТВЕРДЖЕНИХ документів (doc_id, text, stems, verified: bool, reason): карантин / дублікати / QC.
    Повторний виклик з тими самими doc_id нічого не дублює (ідемпотентно)."""
    from jurimetrics_ai.legal23 import neural23 as nn
    st = Counter()
    accepted = []
    for d in docs:
        if not d.get('verified'):
            quarantine(profile, d['doc_id'], d.get('reason') or 'походження не підтверджено', text=d.get('text'), stage=stage)
            st['quarantine_provenance'] += 1
            continue
        q = qc(d['text'])
        if not q['ok']:
            quarantine(profile, d['doc_id'], 'QC: ' + ', '.join(q['problems']), text=d['text'], stage=stage)
            st['quarantine_qc'] += 1
            continue
        dups = index.add(d['doc_id'], d.get('stems') or nn.stems_of(d['text']))
        if dups:
            st['near_duplicates'] += 1
            journal(profile, 'near_duplicate', doc_id=d['doc_id'], of=dups[:3])
        st['accepted'] += 1
        accepted.append(d['doc_id'])
    journal(profile, 'ingest', stage=stage, **dict(st))
    return {'stats': dict(st), 'accepted': accepted, 'quarantine': quarantine_report(profile)}
