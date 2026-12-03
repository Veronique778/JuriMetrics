"""V27 · експертна оцінка пар «запит — рішення» (термінал; без нових вкладок у програмі).

  pool      --rankings rankings_test_top10.json --db pairs.sqlite3 [--k 5] [--queries 60]
  judge     --db pairs.sqlite3 --export verified_corpus_v261.jsonl.gz [--n 20]
  evaluate  --db pairs.sqlite3 --rankings rankings_test_top10.json --out pair_eval.json

Участь добровільна. Ім'я експерта не зберігається — лише псевдонім. Усе лежить локально в профілі.
Фрагменти рішень показуються з повних текстів підтвердженого походження (експорт), без назви методу ранжування.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jurimetrics_ai.legal27 import pair_judgments as PJ  # noqa: E402


def _texts(export: Path, ids: set) -> dict:
    out = {}
    with gzip.open(export, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if str(r.get('doc_id')) in ids:
                out[str(r['doc_id'])] = r
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pool', 'judge', 'evaluate'])
    ap.add_argument('--db', type=Path, required=True)
    ap.add_argument('--rankings', type=Path)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--queries', type=int, default=60)
    ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == 'pool':
        rk = json.loads(a.rankings.read_text(encoding='utf-8'))
        pool = PJ.build_pool(rk, k=a.k, max_queries=a.queries)
        print(json.dumps({'pairs_in_pool': len(pool), 'added': PJ.load_pool(a.db, pool), 'methods_pooled': sorted(rk)},
                         ensure_ascii=False))
        return 0
    if a.cmd == 'judge':
        print('Оцінка пар — добровільна. Введіть ім\'я або псевдонім (зберігається лише його хеш).')
        ann = PJ.pseudonym(a.db, input('Експерт: ') or 'anonymous')
        pairs = PJ.next_pairs(a.db, ann, a.n)
        if not pairs:
            print('Неоцінених пар немає.')
            return 0
        tx = _texts(a.export, {p['query'] for p in pairs} | {p['doc'] for p in pairs})
        print('Шкала: ' + '; '.join(f'{k} — {v}' for k, v in sorted(PJ.SCALE.items(), reverse=True)) + '; s — пропустити; q — вийти')
        done = 0
        for p in pairs:
            q, d = tx.get(p['query']), tx.get(p['doc'])
            if not q or not d:
                continue
            print('\n' + '=' * 100 + f'\nЗАПИТ (рішення {p["query"]}, {q.get("court")}, {q.get("date")}):\n{q["text"][:1500]}')
            print('-' * 100 + f'\nКАНДИДАТ (рішення {p["doc"]}, {d.get("court")}, {d.get("date")}):\n{d["text"][:1500]}')
            g = input('Оцінка [0-3 / s / q]: ').strip().lower()
            if g == 'q':
                break
            if g in {'0', '1', '2', '3'}:
                PJ.record(a.db, ann, p['query'], p['doc'], int(g), input('Коментар (необов\'язково): ')[:2000])
                done += 1
        print(f'Збережено оцінок: {done}')
        return 0
    rk = json.loads(a.rankings.read_text(encoding='utf-8'))
    res = PJ.evaluate(a.db, rk, k=10)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res.get('methods') else 20


if __name__ == '__main__':
    sys.exit(main())
