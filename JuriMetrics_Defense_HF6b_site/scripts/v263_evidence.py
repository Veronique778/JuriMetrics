"""V26.3 · Пакет доказів: перелік усіх результатів запуску з SHA-256, журнали, коди виходу, невирішені проблеми.
Контрольні точки (*.pt) і великі масиви в архів не кладуться — лише їхні SHA-256 у переліку (файли лишаються на диску).

  python scripts/v263_evidence.py --run <тека v263> [--tests <tests_results_v263.txt>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

BIG = 50 * 1024 * 1024
SKIP_EXT = {'.pt', '.pkl'}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def collect(run: Path, tests: Path | None) -> dict:
    files = []
    for p in sorted(run.rglob('*')):
        if p.is_file() and 'evidence_v263' not in p.parts:
            files.append({'path': p.relative_to(run).as_posix(), 'bytes': p.stat().st_size, 'sha256': _sha(p),
                          'in_zip': p.suffix.lower() not in SKIP_EXT and p.stat().st_size <= BIG})
    ec = (run / 'exit_codes.txt').read_text(encoding='utf-8', errors='replace') if (run / 'exit_codes.txt').is_file() else ''
    res = {'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'run': str(run), 'exit_codes': ec.split(), 'files': files}
    unresolved = []
    for name, rel, key in (('JM-Semantic', 'semantic/semantic_study.json', 'decision'),):
        p = run / rel
        if p.is_file():
            d = json.loads(p.read_text(encoding='utf-8')).get(key) or {}
            if not d.get('activate'):
                unresolved.append(f'{name}: критерії активації не виконано — {d.get("reason")}')
        else:
            unresolved.append(f'{name}: дослідження не виконано')
    a = run / 'audit' / 'synthetic_audit.json'
    if a.is_file():
        s = json.loads(a.read_text(encoding='utf-8')).get('summary') or {}
        if s.get('failed') or s.get('not_run'):
            unresolved.append(f'аудит синтетики: не пройдено {s.get("failed")}, не виконано {s.get("not_run")}')
    res['unresolved'] = unresolved
    out = run / 'evidence_v263'
    out.mkdir(exist_ok=True)
    (out / 'EVIDENCE_INDEX.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    L = ['# JuriMetrics V26.3 — пакет доказів', '', f'Створено: {res["created_at"]}', '', f'Коди виходу: {" ".join(res["exit_codes"])}', '',
         '## Невирішені проблеми', ''] + [f'- {u}' for u in unresolved or ['—']] + ['', '## Файли (SHA-256)', '']
    L += [f'- `{f["path"]}` · {f["bytes"]} Б · {f["sha256"][:16]}…' + ('' if f['in_zip'] else ' (не в архіві: контрольна точка / великий файл)')
          for f in files]
    (out / 'EVIDENCE_INDEX.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    with zipfile.ZipFile(run / 'evidence_v263.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f['in_zip']:
                z.write(run / f['path'], f['path'])
        z.write(out / 'EVIDENCE_INDEX.json', 'EVIDENCE_INDEX.json')
        z.write(out / 'EVIDENCE_INDEX.md', 'EVIDENCE_INDEX.md')
        if tests and tests.is_file():
            z.write(tests, 'tests_results_v263.txt')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--tests', type=Path)
    a = ap.parse_args(argv)
    r = collect(a.run, a.tests)
    print(f'файлів: {len(r["files"])}; невирішених проблем: {len(r["unresolved"])} → {a.run / "evidence_v263.zip"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
