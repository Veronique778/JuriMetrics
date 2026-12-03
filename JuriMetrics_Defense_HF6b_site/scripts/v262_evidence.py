"""JuriMetrics V26.2 P7 — пакет доказів результатів (лише читання; нічого не змінює й не видаляє).

  python scripts/v262_evidence.py --profile <профіль> --run <тека прогону V26.2> [--tests tests_results_v262.txt]

Збирає окремими розділами: метадані моделей, маніфести, контрольні суми (переобчислені зараз), журнали навчання,
результати незалежної перевірки, порівняння навчених і ненавчених моделей (абляція), GUI inference, дослідження
JM-FactLaw і протокол, JM-Language, стан моделей, перелік тестів (пройдені / невдалі / пропущені) і фактичні невирішені
проблеми. Результат — <run>/evidence_v262/ + evidence_v262.zip + EVIDENCE_INDEX.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNRESOLVED = [
    'JM-FactLaw: критерій не меншої ефективності відносно TF-IDF не доведено (нижня межа ДІ −0.021 при межі −0.02, тест 285). '
    'Потрібен незалежний тест ≥ 706 документів (потужність 0.8 за істинної різниці +0.01) — більший корпус вироків / постанов.',
    'JM-FactLaw: у 13 % входів є всі слова назви цільової статті (напр. «домашнє насильство»); точність на них 1.00 проти 0.81 '
    'без них — частина успіху спирається на юридичні формулювання в описі обставин.',
    'JM-FactLaw застосовна лише до обвинувальних рішень з однією статтею; на виправдувальних / закритих справах модель однаково '
    'пропонує статтю (55 % впевнених прогнозів на виправдувальних) — результати не поширюються на інші типи справ.',
    'Семантичний пошук L4 у режимі verified-only вимкнено: єдина модель з L4 (стара JM-Neural) має 213 непідтверджених документів; '
    'чистої моделі пошуку ще немає.',
    'JM-Language: голови намірів / сутностей / заперечень / ролей не навчено — немає перевіреної експертної розмітки '
    '(«Немає даних»); ці можливості виконує система правил.',
    'JM-Language: енкодер навчено самокеровано на ≈ 18,5 млн токенів — це компактна модель юридичної мови, а не генеративний ШІ.',
    'BiLSTM і Transformer у V26.1 були недонавчені (2 і 5 епох через ліміт часу) — висновок про ці архітектури остаточний НЕ є.',
    'Окремих правил МАН щодо досліджень за участю людей не знайдено; до збору даних потрібне схвалення IRB за правилами ISEF.',
]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _copy(src: Path, dst: Path, index: list, section: str):
    if not src or not Path(src).is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    index.append({'section': section, 'file': dst.name, 'path': str(dst), 'bytes': dst.stat().st_size, 'sha256': _sha(dst)})


def collect(profile: Path, run: Path, tests: Path | None) -> dict:
    ev = run / 'evidence_v262'
    if ev.exists():
        ev = run / ('evidence_v262_' + time.strftime('%H%M%S'))
    ev.mkdir(parents=True)
    idx: list = []
    models = profile / 'models'
    # 1. метадані, маніфести, контрольні суми моделей
    sums = {}
    for kind_dir in sorted(p for p in models.iterdir() if p.is_dir()) if models.is_dir() else []:
        act = kind_dir / 'active.json'
        active = json.loads(act.read_text(encoding='utf-8')).get('model_id') if act.is_file() else None
        for f in ('active.json', 'verification.json', 'candidates.json', 'active_history.jsonl'):
            _copy(kind_dir / f, ev / '1_models' / kind_dir.name / f, idx, 'моделі: реєстр')
        for md in sorted(p for p in kind_dir.iterdir() if p.is_dir()):
            if md.name != active and not (md / 'SHA256SUMS.json').is_file() and md.name < '20261126':
                continue
            for f in sorted(md.iterdir()):
                if f.is_file():
                    sums[f'{kind_dir.name}/{md.name}/{f.name}'] = _sha(f)
            for f in ('meta.json', 'config.json', 'SHA256SUMS.json'):
                _copy(md / f, ev / '1_models' / kind_dir.name / md.name / f, idx, 'моделі: метадані')
            _copy(md / 'dataset_manifest.json', ev / '2_manifests' / kind_dir.name / f'{md.name}_dataset_manifest.json', idx, 'маніфести')
    (ev / '3_checksums_now.json').write_text(json.dumps(sums, ensure_ascii=False, indent=1), encoding='utf-8')
    idx.append({'section': 'контрольні суми (переобчислено під час збирання)', 'path': str(ev / '3_checksums_now.json')})
    # 2. журнали навчання й результати
    for src, sec in ((profile / 'v26_run' / 'v261' / 'experiments', '4_training_logs'),):
        if src.is_dir():
            for f in sorted(src.glob('*.json')) + sorted(src.glob('*.csv')) + sorted(src.glob('*.md')):
                _copy(f, ev / sec / f.name, idx, 'журнали навчання й експериментів V26.1')
            for m in sorted(src.rglob('metrics.jsonl')):
                _copy(m, ev / sec / 'checkpoints' / f'{m.parent.name}_metrics.jsonl', idx, 'метрики епох')
    for name, sec in (('promote', '5_independent_verification'), ('verify', '5_independent_verification'),
                      ('gui', '7_gui_inference'), ('ablation', '6_trained_vs_untrained'), ('factlaw', '8_factlaw_study'),
                      ('language', '9_jm_language'), ('states', '10_states')):
        d = run / name
        if d.is_dir():
            for f in sorted(d.rglob('*')):
                if f.is_file() and f.suffix in ('.json', '.md', '.jsonl', '.txt', '.csv', '.sha256') and f.stat().st_size < 50_000_000:
                    _copy(f, ev / sec / f.relative_to(d), idx, sec)
        elif (run / f'{name}.json').is_file():
            _copy(run / f'{name}.json', ev / sec / f'{name}.json', idx, sec)
    v261v = profile / 'v26_run' / 'v261' / 'verify' / 'report.json'
    _copy(v261v, ev / '5_independent_verification' / 'v261_verify_report.json', idx, 'незалежна перевірка V26.1')
    lat = profile / 'v26_run' / 'LATEST.txt'
    if lat.is_file():
        aud = Path(lat.read_text(encoding='utf-8').strip())
        for f in ('report.json', 'report.md'):
            _copy(aud / f, ev / '5_independent_verification' / f'audit_{f}', idx, 'аудит')
    if tests and Path(tests).is_file():
        _copy(Path(tests), ev / '11_tests' / Path(tests).name, idx, 'тести')
    (ev / '12_unresolved_problems.md').write_text('# Фактичні невирішені проблеми (V26.2)\n\n' + '\n'.join(f'- {u}' for u in UNRESOLVED) + '\n',
                                                  encoding='utf-8')
    lines = ['# Пакет доказів JuriMetrics V26.2', '', f'Зібрано: {time.strftime("%Y-%m-%d %H:%M:%S")} · профіль: {profile}', '',
             '| Розділ | Файл | Байт | SHA-256 |', '|---|---|---|---|']
    for i in idx:
        if 'bytes' in i:
            lines.append(f'| {i["section"]} | {Path(i["path"]).relative_to(ev)} | {i["bytes"]} | `{i["sha256"][:16]}…` |')
    (ev / 'EVIDENCE_INDEX.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    z = run / f'{ev.name}.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(ev.rglob('*')):
            if f.is_file():
                zf.write(f, f.relative_to(ev))
    return {'dir': str(ev), 'zip': str(z), 'zip_sha256': _sha(z), 'files': len([i for i in idx if 'bytes' in i])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--tests', type=Path)
    a = ap.parse_args(argv)
    r = collect(a.profile, a.run, a.tests)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
