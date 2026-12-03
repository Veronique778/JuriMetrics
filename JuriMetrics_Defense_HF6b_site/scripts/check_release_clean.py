#!/usr/bin/env python3
"""V24: перевірка, що релізне дерево/ZIP/збірка не містить тестових фікстур і генераторів синтетики.

Використання: python scripts/check_release_clean.py <тека або .zip>   (код виходу 1 — є порушення)"""
from __future__ import annotations
import re, sys, zipfile
from pathlib import Path

FORBIDDEN_PATH = re.compile(r'(^|/)(tests_[^/]*|tests|conftest\.py|synthetic_fixtures\.py|synthetic_pairs\.py|fixture_db\.py|demo_man|legal_ai_seed)(/|$)')
# Захисний код, що ВПІЗНАЄ маркер і відмовляється імпортувати такі архіви (не дані):
# V24.1: генератори синтетичних справ, демо-дані й застарілі «навчання на штучних даних» — лише у DEV-пакеті
SYNTHETIC_GENERATORS = (
    'jurimetrics_ai/demo.py', 'jurimetrics_ai/autonomous_engine/demo.py',
    'scripts/semantic_demo_v10.py', 'scripts/demo_v12.py', 'scripts/train_adversarial_demo_v10_3.py',
    'scripts/train_language_curriculum_v14.py', 'scripts/audit_seed_v10_2.py',
    'apps/decisions/demo_v17.py', 'apps/decisions/management/commands/seed_narrative_demo.py',
    'apps/legal_ai/management/commands/seed_legal_ai.py',
)
GUARD_FILES = ('jurimetrics_ai/legal22/opendata.py', 'jurimetrics_ai/legal22/integration.py')
FORBIDDEN_TEXT = re.compile(r'SYNTHETIC_TEST_DATA|990000\d{3}\b')


def names(src: Path):
    if src.is_file() and src.suffix == '.zip':
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                yield n, (lambda n=n: z.read(n))
    else:
        for p in src.rglob('*'):
            if p.is_file() and '.git' not in p.parts:
                yield p.relative_to(src).as_posix(), (lambda p=p: p.read_bytes())


def scan(src: Path) -> list:
    bad = []
    for n, rd in names(src):
        rel = n.split('/', 1)[1] if src.suffix == '.zip' and '/' in n else n
        if FORBIDDEN_PATH.search(rel) or rel in SYNTHETIC_GENERATORS:
            bad.append(('path', rel)); continue
        if rel.endswith(('.py', '.json', '.csv', '.sqlite3', '.db')) and not rel.startswith(('docs/', 'scripts/check_release_clean')) and rel not in GUARD_FILES:
            try:
                if FORBIDDEN_TEXT.search(rd().decode('utf-8', 'ignore')):
                    bad.append(('content', rel))
            except Exception:  # noqa: BLE001
                pass
    return bad


scan_zip = scan


def main(argv) -> int:
    src = Path(argv[1] if len(argv) > 1 else '.')
    bad = scan(src)
    for kind, n in bad[:50]:
        print(f'ЗАБОРОНЕНО [{kind}]: {n}')
    print(f'Перевірено: {src}; порушень: {len(bad)}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
