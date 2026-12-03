"""JuriMetrics 22.1 — інтеграційна перевірка на СПРАВЖНЬОМУ офіційному архіві ЄДРСР (15 кроків, PASS/FAIL з фактичними значеннями).

    py -3.13 scripts/real_data_integration_v22_1.py --zip "C:\\Users\\...\\edrsr_data_2026.zip" --kind admin_offence
    py -3.13 scripts/real_data_integration_v22_1.py --download dsa_2026 --kind admin_offence      (мережа: лише офіційні хости)
    необов'язково: --years 2026  --texts "тека з повними текстами, названими за ID документа"  --out тека_звіту

Звіт: <out>/INTEGRATION_REAL_EDRSR_V22_1.md і .json. Робоча база створюється в <out>/profile (ваш профіль не змінюється).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', help='локальна копія edrsr_data_<рік>.zip')
    ap.add_argument('--download', default='', help='dsa_2026 | dsa_2025 | datagov — завантажити поточний архів (мережа)')
    ap.add_argument('--kind', default='', help='фільтр виду судочинства: admin_offence | criminal | civil | administrative | commercial')
    ap.add_argument('--years', default='', help='роки через кому')
    ap.add_argument('--texts', default='', help='тека / ZIP з повними текстами (назва файлу = ID документа)')
    ap.add_argument('--out', default=str(Path.cwd() / 'jm_integration_v22_1'))
    a = ap.parse_args(argv)
    if not a.zip and not a.download:
        ap.error('потрібен --zip або --download')
    from jurimetrics_ai.legal22.integration import run, to_markdown

    def progress(info):
        if isinstance(info, dict) and info.get('stage') in ('metadata', 'download', 'pipeline'):
            print('  …', {k: v for k, v in info.items() if k != 'member'}, flush=True)
    years = [y.strip() for y in a.years.split(',') if y.strip()]
    rep = run(a.zip, a.out, download_key=a.download, kind=a.kind, years=years or None, texts_dir=a.texts or None, progress=progress)
    out = Path(a.out)
    (out / 'INTEGRATION_REAL_EDRSR_V22_1.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    (out / 'INTEGRATION_REAL_EDRSR_V22_1.md').write_text(to_markdown(rep), encoding='utf-8')
    for s in rep['steps']:
        print(f'{s["n"]:>2}. {s["status"]:<4} {s["name"]}: {s["actual"]}')
    print('Підсумок:', rep['summary'], '· звіт:', out / 'INTEGRATION_REAL_EDRSR_V22_1.md')
    return 0 if rep['summary']['FAIL'] == 0 and rep['summary']['executed'] == 15 else 1


if __name__ == '__main__':
    raise SystemExit(main())
