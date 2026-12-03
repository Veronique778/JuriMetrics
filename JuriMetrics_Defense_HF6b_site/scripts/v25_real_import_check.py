"""Відтворювана перевірка JuriSync на СПРАВЖНЬОМУ офіційному архіві ЄДРСР (для аудитора).

    py -3.13 scripts/v25_real_import_check.py --archive <zip> --manifest <zip>.provenance.json --profile <нова тека> [--kinds 5,2]

1) прийняття архіву лише за збігом SHA-256 і розміру з маніфестом початкового завантаження (URL — ресурс офіційного набору);
2) імпорт через JuriSync (потоково, транзакційно, з відновленням); 3) повторна синхронізація того самого знімка —
очікується 0 нових / 0 змінених; 4) журнал sync_runs і стан JuriData. Профіль має бути НОВОЮ текою (робоча база не чіпається).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.pop('JM_TEST_FIXTURES', None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--profile', required=True)
    ap.add_argument('--kinds', default='5')
    a = ap.parse_args()
    from jurimetrics_ai.juridata import JuriData
    from jurimetrics_ai.jurisync.sync import JuriSync, adopt_transferred_archive
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    prof = Path(a.profile)
    if (prof / 'corpus_v22.sqlite3').exists():
        sys.exit('Вкажіть НОВУ теку профілю: скрипт не працює з робочою базою.')
    work = prof / 'downloads' / 'edrsr'
    work.mkdir(parents=True, exist_ok=True)
    arc = work / Path(a.archive).name
    if not arc.exists():
        shutil.copy2(a.archive, arc)
    print('1) adopt:', adopt_transferred_archive(arc, a.manifest), flush=True)
    js = JuriSync(LegalCorpus22(prof))
    kinds = a.kinds.split(',')
    for i in (1, 2):
        t = time.time()
        r = js.sync(archive=arc, filters={'justice_kinds': kinds}).to_dict()
        ir = r['import_result']
        print(f'{i + 1}) sync #{i}:', r['status'], {k: ir.get(k) for k in ('rows_done', 'inserted', 'updated', 'duplicates', 'removed')},
              f'{time.time() - t:.0f} s', flush=True)
    print('4) journal:', json.dumps(js.history(), ensure_ascii=False, default=str)[:1500])
    print('   JuriData.status:', json.dumps(JuriData(js.corpus).status(), ensure_ascii=False, default=str)[:800])


if __name__ == '__main__':
    main()
