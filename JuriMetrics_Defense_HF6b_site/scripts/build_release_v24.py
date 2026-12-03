"""Збирання JuriMetrics V24 Violet Flow.

    py -3.13 scripts/build_release_v24.py <тека_виводу>              → РЕЛІЗ (без tests_*, tests_common, conftest, фікстур; перевіряється check_release_clean)
    py -3.13 scripts/build_release_v24.py <тека_виводу> --with-tests → РОЗРОБКА (повний код + тести; НЕ для користувачів)
Результат: ZIP (UTF-8 назви) + маніфест SHA-256 + .sha256. Робочі бази, журнали, профілі, кеші не входять.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_release_v23 as B23  # noqa: E402
import check_release_clean as CRC  # noqa: E402

VERSION = '27.0.1'
TEST_DIRS = re.compile(r'^(tests_[^/]+|tests|conftest\.py|pytest\.ini)(/|$)')


def included(rel: str, with_tests: bool) -> bool:
    if not B23.included(rel):
        return False
    if not with_tests and (TEST_DIRS.match(rel) or '/tests/' in rel or rel.startswith('apps/') and '/tests' in rel):
        return False
    if not with_tests and (re.search(r'(synthetic_fixtures|synthetic_pairs|fixture_db|demo_man|legal_ai_seed)', rel) or rel in CRC.SYNTHETIC_GENERATORS):
        return False
    if not with_tests and rel.startswith('reports_final/'):
        return False                                 # звіти й журнали тестів — у DEV-пакеті
    return not rel.startswith(('setup_results/', 'audit_out/', 'v241_run/', 'v25_diagnostics/', 'v251_run/', 'v251_fulltext/'))


def main(out_dir: str, with_tests: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    top = f'JuriMetrics_V27_0_1_HF6{"_DEV_WITH_TESTS" if with_tests else ""}'
    name = top + '.zip'
    files = sorted(p for p in ROOT.rglob('*') if p.is_file())
    chosen = [(p, str(p.relative_to(ROOT)).replace('\\', '/')) for p in files]
    chosen = [(p, r) for p, r in chosen if included(r, with_tests) and not r.startswith('RELEASE_MANIFEST_')]
    mf = {'version': VERSION, 'kind': 'dev' if with_tests else 'release', 'built_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
          'files': {r: hashlib.sha256(p.read_bytes()).hexdigest() for p, r in chosen}}
    target = out / name
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, r in chosen:
            z.write(p, f'{top}/{r}')
        z.writestr(f'{top}/RELEASE_MANIFEST_V24_SHA256.json', json.dumps(mf, ensure_ascii=False, indent=1))
    res = {'zip': str(target), 'files': len(chosen), 'bytes': target.stat().st_size, 'kind': mf['kind']}
    if not with_tests:
        viol = CRC.scan_zip(target) if hasattr(CRC, 'scan_zip') else None
        res['release_clean_violations'] = viol
        if viol:
            target.unlink()
            raise SystemExit(f'РЕЛІЗ ВІДХИЛЕНО: знайдено фікстури/тести: {viol[:5]}')
    (out / (name + '.sha256')).write_text(f'{hashlib.sha256(target.read_bytes()).hexdigest()}  {name}\n', encoding='utf-8')
    return res


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    print(json.dumps(main(args[0] if args else str(ROOT.parent), '--with-tests' in sys.argv), ensure_ascii=False, indent=1))
