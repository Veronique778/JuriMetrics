"""V27.0.1-hf2 · допоміжні команди безпечного SELFTEST і підсумок PASS / FAIL / NOT_RUN.

  python v2701_selftest_eval.py new-run --root <профіль>/v2701_selftest --out <файл зі шляхом>
      окрема тека для КОЖНОГО запуску (run_<час>_<випадкове>) + run_meta.json; оцінювач читає лише її.
  python v2701_selftest_eval.py snapshot --profile <реальний профіль> --out <файл.json>
      SHA-256 усіх файлів станів моделей (active.json, verification.json, active_history.jsonl, meta.json,
      SHA256SUMS.json) — для доказу, що SELFTEST нічого не змінив у реальному профілі.
  python v2701_selftest_eval.py set-active --profile <ІЗОЛЬОВАНА копія> --kind deep_category --model <id>
      лише для копії: зробити активною іншу модель (сценарій «активна інша модель»). Для реального профілю — відмова.
  python v2701_selftest_eval.py evaluate --dir <тека результатів> --real <реальний профіль> [--iso-root <тека копій>]
      → selftest_result.json / .md; код 0 — усі ОБОВ'ЯЗКОВІ кроки PASS; 1 — обов'язковий крок FAIL;
        2 — FAIL немає, але обов'язковий крок NOT_RUN (перевірка неповна).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

STATE_FILES = ('active.json', 'verification.json', 'active_history.jsonl', 'meta.json', 'SHA256SUMS.json')

# крок → (очікуваний код, обов'язковий?, опис)
EXPECT = {
    'A_no_python': (20, True, 'BAT A без Python програми → код 20'),
    'A_clean': (0, True, 'BAT A у чистому профілі → 0 (кроки з даними — 20)'),
    'B_clean': (0, True, 'BAT B у чистому профілі → 0'),
    'benchmark': (0, True, 'benchmark() на Windows (dtype)'),
    'estimate': (0, True, 'estimate на копії токенів V26.2'),
    'check_active_real': (0, True, '«вже активна» — ЛИШЕ читання реального профілю'),
    'promote_iso_already_active': (0, True, 'promote --confirm на ІЗОЛЬОВАНІЙ копії, модель уже активна → 0'),
    'check_active_iso_other': (31, True, 'копія, активна ІНША модель → check-active дає 31'),
    'promote_iso_other_active': (None, True, 'копія, активна інша модель: promote --confirm НЕ активує (код ≠ 0) і active.json не змінено'),
    'pip_vendor': (0, False, 'pytest / Django з вкладених колес у тимчасову теку (не у venv програми)'),
    'subset': (0, True, 'ізольована копія підтвердженого корпусу'),
    'claim_answered': (0, True, 'змістовний PDF-звіт answered (незмінена заява про аліменти): десктоп + Django, однаковий звіт, '
                                '≥ 2 релевантні джерела з різних справ (без рішення-джерела заяви), звірка кожної цитати'),
    'claims_additional': (None, False, 'додаткові знеособлені заяви інших типів (розірвання шлюбу, позика, адміністративний '
                                       'позов) — ті самі правила'),
    'audit_iso': (None, False, 'аудит вибірки на копії (створює запис перевірки в КОПІЇ)'),
    'gui_weights_iso': (0, True, 'A7: GUI використовує навчені ваги (V27, копія)'),
    'authenticity_iso': (None, True, 'процес аудиту автентичності V27 на копії завершився і записав JSON ЦЬОГО запуску'),
    'A4_v27_iso': (None, True, 'A4 (V27, копія): немає підготовлених відповідей — статус з JSON цього запуску'),
    'A7_v27_iso': (None, True, 'A7 (V27, копія): GUI використовує навчені ваги — статус з JSON цього запуску'),
    'primary_evidence_real': (0, True, 'A2/A3/A4/A7 V26.2 з первинних артефактів (лише читання)'),
    'tests_v27': (0, True, 'tests_v27 на Windows'),
}


def snapshot(profile: Path) -> dict:
    out = {}
    root = Path(profile) / 'models'
    if root.is_dir():
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name in STATE_FILES:
                out[str(p.relative_to(profile)).replace('\\', '/')] = hashlib.sha256(p.read_bytes()).hexdigest()
    db = Path(profile) / 'corpus_v22.sqlite3'           # 7 ГБ — не хешуємо повністю: розмір і час зміни основного файлу
    if db.is_file():
        st = db.stat()
        out['corpus_v22.sqlite3#size_mtime'] = f'{st.st_size}:{int(st.st_mtime)}'
    return out


def set_active(profile: Path, kind_dir: str, model_id: str, real: Path | None) -> int:
    profile = Path(profile).resolve()
    if real and profile == Path(real).resolve():
        print('відмова: set-active дозволено лише для ізольованої копії')
        return 1
    if not (profile / 'iso_copy.marker').is_file():
        print('відмова: тека не позначена як ізольована копія (iso_copy.marker)')
        return 1
    d = profile / 'models' / kind_dir
    meta = d / model_id / 'meta.json'
    if not meta.is_file():
        print(f'моделі {model_id} у копії немає')
        return 20
    txt = meta.read_text(encoding='utf-8')
    (d / 'active.json').write_text(json.dumps({'model_id': model_id, 'meta_sha256': hashlib.sha256(txt.encode('utf-8')).hexdigest(),
                                               'activated_at': 'selftest-isolated-copy'}), encoding='utf-8')
    print(f'копія: активна {model_id}')
    return 0


def _codes(d: Path) -> dict:
    out = {}
    p = d / 'selftest_codes.txt'
    if p.is_file():
        for ln in p.read_text(encoding='utf-8', errors='replace').splitlines():
            if '=' in ln:
                k, v = ln.split('=', 1)
                out[k.strip()] = v.strip()
    return out


def _json_of(p: Path):
    """Перший JSON-об'єкт у виводі кроку (перед ним можуть бути рядки журналу)."""
    try:
        t = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    dec = json.JSONDecoder()
    i = t.find('{')
    while i != -1:
        try:
            return dec.raw_decode(t, i)[0]
        except ValueError:
            i = t.find('{', i + 1)
    return None


JSON_STEPS = ('claim_answered', 'authenticity_iso')


def new_run(root: Path, out: Path | None = None) -> Path:
    """Окрема тека для КОЖНОГО запуску: <root>/run_YYYYmmdd_HHMMSS_<hex>. Оцінювач читає лише її."""
    import os
    import time
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rid = time.strftime('run_%Y%m%d_%H%M%S_') + os.urandom(3).hex()
    d = root / rid
    d.mkdir()
    (d / 'run_meta.json').write_text(json.dumps({'run_id': rid, 'started': time.time(),
                                                 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S')}), encoding='utf-8')
    if out:
        Path(out).write_text(str(d), encoding='ascii', newline='')
    return d


def _started(d: Path) -> float | None:
    try:
        return float(json.loads((d / 'run_meta.json').read_text(encoding='utf-8'))['started'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _json_step(r: dict, path: Path, started: float | None, *, ok_codes: tuple) -> dict | None:
    """Статус кроку з власним JSON. JSON враховується ЛИШЕ якщо (1) процес завершився штатно (код з ok_codes) і
    (2) файл записано цим запуском (час зміни ≥ початку запуску з run_meta.json). Інакше — FAIL (або NOT_RUN, якщо
    крок не виконувався), а старий JSON ігнорується й позначається як ignored_stale_json."""
    v = r.get('code')
    stale = path.is_file() and (started is None or path.stat().st_mtime < started - 2)
    if v is None or str(v).startswith('NOT_RUN'):
        r['status'] = 'NOT_RUN'
        r.setdefault('reason', str(v)[8:].strip('_ ') if v else 'крок не виконувався')
        return None
    try:
        c = int(v)
    except ValueError:
        c = None
    if c not in ok_codes:
        r.update(status='FAIL', reason=f'процес кроку завершився з кодом {v} (збій); JSON не використовується'
                                       + (' — наявний JSON НЕ з цього запуску' if stale else ''))
        if stale:
            r['ignored_stale_json'] = str(path)
        return None
    if started is None:
        r.update(status='FAIL', reason='немає run_meta.json — неможливо довести, що JSON із цього запуску')
        return None
    if not path.is_file() or stale:
        r.update(status='FAIL', reason=f'процес завершився (код {c}), але JSON цього запуску немає'
                                       + (' (наявний файл старший за запуск — ігноровано)' if stale else ''))
        if stale:
            r['ignored_stale_json'] = str(path)
        return None
    try:
        j = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        r.update(status='FAIL', reason=f'JSON не читається: {e}')
        return None
    if not isinstance(j, dict):
        r.update(status='FAIL', reason='JSON має неочікуваний формат')
        return None
    r['status'] = 'PASS'                      # процес завершився штатно і записав JSON цього запуску; зміст — окремо
    r['json'] = str(path)
    return j


def evaluate(d: Path, real: Path | None, iso_root: Path | None = None) -> dict:
    codes = _codes(d)
    res = {}
    for step, (exp, mandatory, desc) in EXPECT.items():
        v = codes.get(step)
        r = {'description': desc, 'mandatory': mandatory, 'code': v, 'expected': exp}
        if step in ('A4_v27_iso', 'A7_v27_iso', 'claims_additional'):
            r['status'] = 'NOT_RUN'            # похідні кроки: статус і причину визначає JSON кроку-джерела нижче
            r.pop('code', None)
        elif v is None or v.startswith('NOT_RUN'):
            r['status'] = 'NOT_RUN'
            r['reason'] = v[8:].strip('_ ') if v else 'крок не виконувався'
        else:
            try:
                c = int(v)
            except ValueError:
                c = None
            if step == 'promote_iso_other_active':
                ok = c not in (None, 0)
            elif step == 'audit_iso':
                ok = c in (0, 10)
            elif step in JSON_STEPS or step in ('A4_v27_iso', 'A7_v27_iso', 'claims_additional'):
                res[step] = r                         # статус визначає _json_step нижче (код процесу + JSON ЦЬОГО запуску)
                continue
            elif step == 'tests_v27' and c == 20:
                r['status'], r['reason'] = 'NOT_RUN', 'передумову не виконано (код 20) — див. журнал кроку'
                res[step] = r
                continue
            else:
                ok = c == exp
            r['status'] = 'PASS' if ok else 'FAIL'
        res[step] = r
    # benchmark: справді int64-шлях і ненульова швидкість
    bj = d / '4_benchmark.json'
    if res['benchmark']['status'] == 'PASS':
        try:
            b = json.loads(bj.read_text(encoding='utf-8'))
            res['benchmark']['detail'] = b
            if not (b.get('benchmark') or {}).get('tokens_per_s'):
                res['benchmark']['status'] = 'FAIL'
        except (OSError, ValueError):
            res['benchmark']['status'] = 'FAIL'
            res['benchmark']['reason'] = 'немає 4_benchmark.json'
    # копія: active.json не змінився після promote (уже активна) і після promote за активної іншої моделі
    for step, before, after in (('promote_iso_already_active', 'iso1_before.json', 'iso1_after.json'),
                                ('promote_iso_other_active', 'iso2_before.json', 'iso2_after.json')):
        if res[step]['status'] == 'PASS':
            try:
                same = json.loads((d / before).read_text(encoding='utf-8')) == json.loads((d / after).read_text(encoding='utf-8'))
            except (OSError, ValueError):
                same = False
            if not same:
                res[step].update(status='FAIL', reason='active.json копії змінено')
    # зміст відповідей (а не лише коди): «вже активна» справді розпізнано; за іншої активної — НЕ «вже активна» і НЕ підвищено
    for step, fn, need in (('check_active_real', '6_check_active_real.json', lambda j: j.get('state') == 'active' and j.get('read_only')),
                           ('promote_iso_already_active', '7_promote_iso_already_active.json', lambda j: j.get('already_active') is True),
                           ('check_active_iso_other', '8_check_active_iso_other.json', lambda j: j.get('state') == 'other_active'),
                           ('promote_iso_other_active', '8_promote_iso_other_active.json',
                            lambda j: not j.get('already_active') and not j.get('promoted'))):
        if res[step]['status'] == 'PASS':
            j = _json_of(d / fn)
            if j is None or not need(j):
                res[step].update(status='FAIL', reason=f'зміст {fn} не відповідає очікуваному', output=j)
    # РЕАЛЬНИЙ профіль не змінено
    ro = {'description': 'реальний профіль не змінено (SHA-256 файлів станів моделей, розмір і час зміни бази — до і після)', 'mandatory': True}
    try:
        b0 = json.loads((d / 'real_before.json').read_text(encoding='utf-8'))
        b1 = snapshot(real) if real else json.loads((d / 'real_after.json').read_text(encoding='utf-8'))
        diff = sorted(k for k in set(b0) | set(b1) if b0.get(k) != b1.get(k))
        ro.update(status='PASS' if not diff and b0 else ('FAIL' if diff else 'NOT_RUN'), files=len(b0), changed=diff)
        if not b0:
            ro['reason'] = 'у реальному профілі немає файлів станів моделей'
    except (OSError, ValueError):
        ro.update(status='NOT_RUN', reason='немає знімка до запуску')
    res['real_profile_unchanged'] = ro
    # кроки з власним JSON: статус = код процесу + JSON, записаний САМЕ ЦИМ запуском (не попереднім)
    started = _started(d)
    cj = _json_step(res['claim_answered'], d / 'claim_answered' / 'claim_answered_check.json', started, ok_codes=(0, 32, 20))
    if cj is not None:
        res['claim_answered']['detail'] = {k: cj.get(k) for k in ('overall', 'pass', 'fail', 'not_run', 'verified_docs_in_copy',
                                                                  'reason', 'checks')}
        ov = cj.get('overall')
        res['claim_answered']['status'] = ov if ov in ('PASS', 'FAIL', 'NOT_RUN') else 'FAIL'
        if ov == 'NOT_RUN':
            res['claim_answered']['reason'] = cj.get('reason') or ', '.join(cj.get('not_run') or [])
        elif ov == 'FAIL':
            res['claim_answered']['reason'] = 'не пройдено: ' + ', '.join(cj.get('fail') or [])
        if ov == 'PASS' and str(res['claim_answered']['code']) != '0':
            res['claim_answered'].update(status='FAIL', reason=f'JSON каже PASS, але код процесу {res["claim_answered"]["code"]}')
        if ov == 'PASS':
            res['claim_answered'].pop('reason', None)
        ad = cj.get('additional_overall')
        ra = res['claims_additional']
        if ad in ('PASS', 'FAIL', 'NOT_RUN'):
            ra['status'] = ad
            ra['detail'] = {n: {'overall': v.get('overall'), 'fail': v.get('fail'), 'not_run': v.get('not_run')}
                            for n, v in (cj.get('additional_claims') or {}).items()}
            if ad != 'PASS':
                ra['reason'] = '; '.join(f'{n}: {v.get("overall")} {v.get("fail") or v.get("not_run") or ""}'
                                         for n, v in (cj.get('additional_claims') or {}).items() if v.get('overall') != 'PASS')
        else:
            ra['reason'] = 'додаткові заяви не перевірялись у цьому запуску'
    else:
        res['claims_additional'].update(status=res['claim_answered']['status'] if res['claim_answered']['status'] != 'PASS'
                                        else 'NOT_RUN', reason='немає JSON змістовного тесту цього запуску')
    aj = _json_step(res['authenticity_iso'], d / 'authenticity_iso' / 'authenticity_audit.json', started, ok_codes=(0, 32, 20))
    for key, cid in (('A4_v27_iso', 'A4_no_hidden_answers'), ('A7_v27_iso', 'A7_gui_uses_trained_weights')):
        r = res[key]
        if aj is None:                                # процес упав / не виконувався / JSON не з цього запуску
            r['status'] = 'NOT_RUN' if res['authenticity_iso']['status'] == 'NOT_RUN' else 'FAIL'
            r['reason'] = f'статусу {cid} немає: ' + str(res['authenticity_iso'].get('reason'))
            continue
        try:
            c = (aj.get('checks') or {}).get(cid) or {}
            st = c.get('status')
        except AttributeError as e:
            r.update(status='FAIL', reason=f'authenticity_audit.json не розібрано: {e}')
            continue
        r['status'] = st if st in ('PASS', 'FAIL', 'NOT_RUN') else 'FAIL'
        r['detail'] = c
        r['json_at'] = aj.get('at')
        r.pop('reason', None)
        if key == 'A7_v27_iso' and st == 'PASS':
            src = c.get('source')        # доказ A7 — лише gui_weights.json з ТЕКИ ЦЬОГО ЗАПУСКУ, записаний після його старту
            ok_src = False
            try:
                sp = Path(src)
                sp.resolve().relative_to(Path(d).resolve())
                ok_src = sp.is_file() and (started is not None and sp.stat().st_mtime >= started - 2)
            except (TypeError, ValueError, OSError):
                ok_src = False
            if not ok_src:
                r.update(status='FAIL', reason=f'доказ A7 не з поточного запуску: {src}')
            elif str(res['gui_weights_iso'].get('code')) != '0':
                r.update(status='FAIL', reason=f'крок A7 (gui_weights) цього запуску завершився з кодом {res["gui_weights_iso"].get("code")}')
        if st != 'PASS':
            r['reason'] = c.get('note') or c.get('reason') or f'{cid}: {st}'
    summary = {s: [k for k, v in res.items() if v['status'] == s] for s in ('PASS', 'FAIL', 'NOT_RUN')}
    failed_mandatory = [k for k in summary['FAIL'] if res[k]['mandatory']]
    not_run_mandatory = [k for k in summary['NOT_RUN'] if res[k]['mandatory']]
    code = 1 if failed_mandatory else (2 if not_run_mandatory else 0)
    try:
        run = json.loads((d / 'run_meta.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        run = None
    return {'run': run, 'run_dir': str(d), 'steps': res, 'summary': summary, 'failed_mandatory': failed_mandatory,
            'not_run_mandatory': not_run_mandatory, 'exit_code': code}


def to_md(r: dict) -> str:
    L = ['# JuriMetrics V27.0.1-hf6 · SELFTEST (Windows)', '',
         f'Запуск: `{(r.get("run") or {}).get("run_id")}` (тека {r.get("run_dir")}) — оцінено ЛИШЕ артефакти цього запуску.', '',
         f'**Код завершення: {r["exit_code"]}** (0 — усі обов\'язкові кроки PASS; 1 — обов\'язковий крок FAIL; '
         f'2 — FAIL немає, але обов\'язковий крок NOT_RUN)', '']
    for s in ('PASS', 'FAIL', 'NOT_RUN'):
        L += [f'## {s}', '']
        for k in r['summary'][s]:
            v = r['steps'][k]
            L.append(f'- `{k}`{" (обов\'язковий)" if v.get("mandatory") else ""}: {v.get("description")}'
                     + (f' — код {v["code"]}' if v.get('code') is not None else '')
                     + (f', очікувано {v.get("expected")}' if v.get('expected') is not None else '')
                     + (f' · {v.get("reason")}' if v.get('reason') else ''))
        if not r['summary'][s]:
            L.append('- —')
        L.append('')
    return '\n'.join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['new-run', 'snapshot', 'set-active', 'evaluate'])
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--kind', default='jm_deep26_category')
    ap.add_argument('--model')
    ap.add_argument('--real', type=Path)
    ap.add_argument('--dir', type=Path)
    ap.add_argument('--iso-root', type=Path)
    ap.add_argument('--root', type=Path)
    a = ap.parse_args(argv)
    if a.cmd == 'new-run':
        d = new_run(a.root, a.out)
        print(d)
        return 0
    if a.cmd == 'snapshot':
        s = snapshot(a.profile)
        a.out.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'{len(s)} файлів станів моделей')
        return 0
    if a.cmd == 'set-active':
        kd = {'deep_category': 'jm_deep26_category'}.get(a.kind, a.kind)
        return set_active(a.profile, kd, a.model, a.real)
    r = evaluate(a.dir, a.real, a.iso_root)
    (a.dir / 'selftest_result.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    (a.dir / 'selftest_result.md').write_text(to_md(r), encoding='utf-8')
    print(to_md(r))
    return r['exit_code']


if __name__ == '__main__':
    sys.exit(main())
