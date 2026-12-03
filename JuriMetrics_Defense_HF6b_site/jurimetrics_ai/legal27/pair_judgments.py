"""V27 · інструмент експертної оцінки пар «запит — рішення» для JM-Retrieval.

Навіщо: релевантність у retrieval_study визначено ПРАВИЛАМИ (норма / результат / категорія). Щоб перевірити, чи
ранжування збігається з думкою юриста, потрібні експертні оцінки пар. Цей модуль:

1. будує пул пар методом pooling (як у TREC): top-k кожного методу для кожного запиту, без дублікатів, у випадковому
   порядку й без назви методу — експерт не знає, який метод запропонував рішення;
2. зберігає оцінки 0–3 локально (SQLite у профілі). Експерт ідентифікується лише псевдонімом (SHA-256 від введеного
   імені + сіль профілю); участь добровільна, оцінку можна пропустити;
3. рахує узгодженість експертів (зважена каппа Коена, квадратичні ваги) і nDCG@k кожного методу за ЕКСПЕРТНИМИ
   оцінками (неоцінені пари не вважаються нерелевантними — рахуються окремо як «покриття оцінками»).

Шкала: 3 — та сама правова ситуація (можна спиратися); 2 — схожа, суттєві відмінності; 1 — лише та сама галузь;
0 — нерелевантне. Жодних згенерованих оцінок: якщо оцінок немає, метрики не обчислюються.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import sqlite3
import time
from pathlib import Path

SCALE = {3: 'та сама правова ситуація', 2: 'схожа, суттєві відмінності', 1: 'лише та сама галузь', 0: 'нерелевантне'}


def build_pool(rankings: dict, k: int = 10, *, seed: int = 27, max_queries: int | None = None) -> list[dict]:
    """rankings = {метод: {query_id: [doc_id у порядку ранжування]}} → пари для оцінки (без назв методів)."""
    rng = random.Random(seed)
    qids = sorted({q for r in rankings.values() for q in r}, key=str)
    rng.shuffle(qids)
    if max_queries:
        qids = qids[:max_queries]
    pool = []
    for q in qids:
        cands = []
        for m in sorted(rankings):
            for d in (rankings[m].get(q) or [])[:k]:
                if str(d) != str(q) and str(d) not in cands:
                    cands.append(str(d))
        rng.shuffle(cands)
        pool += [{'query': str(q), 'doc': d} for d in cands]
    return pool


def _db(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.executescript("""CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS pool(id INTEGER PRIMARY KEY, query TEXT NOT NULL, doc TEXT NOT NULL, UNIQUE(query, doc));
        CREATE TABLE IF NOT EXISTS judgments(annotator TEXT NOT NULL, query TEXT NOT NULL, doc TEXT NOT NULL,
            grade INTEGER NOT NULL CHECK(grade BETWEEN 0 AND 3), note TEXT NOT NULL DEFAULT '', at TEXT NOT NULL,
            PRIMARY KEY(annotator, query, doc));""")
    if not c.execute("SELECT v FROM meta WHERE k='salt'").fetchone():
        c.execute("INSERT INTO meta VALUES('salt', ?)", (secrets.token_hex(16),))
        c.commit()
    return c


def pseudonym(db_path: Path, name: str) -> str:
    """Псевдонім експерта: ім'я не зберігається, лише SHA-256(сіль профілю + ім'я)[:12]."""
    with _db(db_path) as c:
        salt = c.execute("SELECT v FROM meta WHERE k='salt'").fetchone()[0]
    return hashlib.sha256((salt + name.strip().lower()).encode('utf-8')).hexdigest()[:12]


def load_pool(db_path: Path, pool: list[dict]) -> int:
    with _db(db_path) as c:
        before = c.execute('SELECT count(*) FROM pool').fetchone()[0]
        c.executemany('INSERT OR IGNORE INTO pool(query, doc) VALUES(?, ?)', [(p['query'], p['doc']) for p in pool])
        return c.execute('SELECT count(*) FROM pool').fetchone()[0] - before


def next_pairs(db_path: Path, annotator: str, n: int = 20) -> list[dict]:
    with _db(db_path) as c:
        rows = c.execute('SELECT query, doc FROM pool p WHERE NOT EXISTS (SELECT 1 FROM judgments j WHERE j.annotator=? '
                         'AND j.query=p.query AND j.doc=p.doc) ORDER BY id LIMIT ?', (annotator, n)).fetchall()
    return [{'query': q, 'doc': d} for q, d in rows]


def record(db_path: Path, annotator: str, query: str, doc: str, grade: int, note: str = '') -> None:
    if int(grade) not in SCALE:
        raise ValueError('оцінка має бути 0, 1, 2 або 3')
    with _db(db_path) as c:
        c.execute('INSERT INTO judgments VALUES(?,?,?,?,?,?) ON CONFLICT(annotator, query, doc) DO UPDATE SET '
                  'grade=excluded.grade, note=excluded.note, at=excluded.at',
                  (annotator, str(query), str(doc), int(grade), note[:2000], time.strftime('%Y-%m-%dT%H:%M:%S')))


def judgments(db_path: Path) -> list[tuple]:
    with _db(db_path) as c:
        return c.execute('SELECT annotator, query, doc, grade FROM judgments').fetchall()


def weighted_kappa(a: list[int], b: list[int], k: int = 4) -> float | None:
    """Зважена (квадратично) каппа Коена для двох експертів на однакових парах."""
    n = len(a)
    if n < 2 or n != len(b):
        return None
    O = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x][y] += 1
    ra = [sum(O[i]) for i in range(k)]
    rb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]
            den += w * ra[i] * rb[j] / n
    return None if den == 0 else round(1 - num / den, 4)


def agreement(db_path: Path) -> dict:
    by = {}
    for ann, q, d, g in judgments(db_path):
        by.setdefault(ann, {})[(q, d)] = g
    anns = sorted(by)
    pairs = []
    for i in range(len(anns)):
        for j in range(i + 1, len(anns)):
            common = sorted(set(by[anns[i]]) & set(by[anns[j]]))
            pairs.append({'a': anns[i], 'b': anns[j], 'common_pairs': len(common),
                          'weighted_kappa': weighted_kappa([by[anns[i]][p] for p in common], [by[anns[j]][p] for p in common])})
    return {'annotators': len(anns), 'judged_pairs': sum(len(v) for v in by.values()), 'pairwise': pairs}


def evaluate(db_path: Path, rankings: dict, k: int = 10) -> dict:
    """nDCG@k кожного методу за ЕКСПЕРТНИМИ оцінками (середнє експертів на пару). Ідеальне ранжування будується з усіх
    оцінених пар запиту. Неоцінені пари не зараховуються як нерелевантні: їхня частка в top-k — «покриття»."""
    acc = {}
    for _a, q, d, g in judgments(db_path):
        acc.setdefault((q, d), []).append(g)
    grade = {p: sum(v) / len(v) for p, v in acc.items()}
    by_q = {}
    for (q, d), g in grade.items():
        by_q.setdefault(q, {})[d] = g
    if not by_q:
        return {'status': 'немає експертних оцінок — метрики не обчислюються'}
    out = {}
    for m, r in rankings.items():
        nd, cov = [], []
        for q, rel in by_q.items():
            ranked = [str(d) for d in (r.get(q) or r.get(str(q)) or []) if str(d) != q][:k]
            if not ranked:
                continue
            dcg = sum((2 ** rel[d] - 1) / math.log2(i + 2) for i, d in enumerate(ranked) if d in rel)
            ideal = sorted(rel.values(), reverse=True)[:k]
            idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
            nd.append(dcg / idcg if idcg > 0 else 0.0)
            cov.append(sum(d in rel for d in ranked) / len(ranked))
        out[m] = {'queries': len(nd), f'nDCG@{k}_expert': round(sum(nd) / len(nd), 4) if nd else None,
                  'judged_share_in_topk': round(sum(cov) / len(cov), 4) if cov else None}
    return {'queries_with_judgments': len(by_q), 'methods': out, 'agreement': agreement(db_path),
            'note': 'оцінки експертів (псевдоніми); неоцінені пари не прирівнюються до нерелевантних'}


def save_rankings(path: Path, rankings: dict) -> None:
    Path(path).write_text(json.dumps(rankings, ensure_ascii=False), encoding='utf-8')
