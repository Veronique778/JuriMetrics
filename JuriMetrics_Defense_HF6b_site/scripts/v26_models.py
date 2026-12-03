"""JuriMetrics V26 — моделі: збереження, аудит навчальних вибірок, вивантаження даних для експериментів, підвищення кандидата.

  audit     — (база лише ЧИТАЄТЬСЯ) 1) версійний архів активних моделей (models_archive, SHA-256);
              2) завантаження моделей у НОВОМУ процесі (як після перезапуску) + класифікація реальних відкладених документів;
              3) незалежна перевірка вибірок обох моделей: поділ, справи, дублікати, мітки, витік, походження КОЖНОГО
                 документа маніфесту (зокрема свіжа переперевірка реквізитів з оригінальних байтів);
              4) пояснення відбору (скільки кандидатів, чому виключено); 5) вивантаження даних JM-FactLaw для експериментів.
  promote   — зробити кандидата активним (лише з --confirm; SHA ваг, сувора перевірка вибірки, архівація, атомарний
              active.json, перевірка завантаження й автоматичний відкат).
  rollback  — повернути попередню активну модель (лише з --confirm).
  status    — стан моделей.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.pop('JM_TEST_FIXTURES', None)

from jurimetrics_ai.legal24 import realcheck as RC  # noqa: E402


def load_check(profile: Path, n: int = 60) -> dict:
    """Запускається в окремому процесі: стан моделей після «перезапуску» і класифікація відкладених тестових документів."""
    from jurimetrics_ai.legal23 import factlaw, neural23
    from jurimetrics_ai.legal24.model_state import all_states
    from jurimetrics_ai.legal24.provenance import verified_texts
    st = all_states(profile)
    db = RC.RODB(profile / 'corpus_v22.sqlite3')
    out = {'states': st}
    from jurimetrics_ai.legal26.deep_kinds import KINDS as _DK
    for kind, mod in (('neural', neural23), ('factlaw', factlaw), *_DK.items()):
        if kind not in st:
            continue
        if st[kind]['state'] != 'active':
            out[kind] = {'skipped': f'модель не активна: {st[kind].get("label")}'}
            continue
        man = RC._manifest(mod, profile, st[kind]['model_id']) or {}
        hit = tot = 0
        lat = []
        for it in RC._test_items(man):
            if tot >= n:
                break
            did = db.scalar('SELECT id FROM decisions WHERE doc_id=?', (str(it['doc_id']),))
            t = verified_texts(db, [did]).get(did) if did else None
            if not t:
                continue
            t0 = time.perf_counter()
            if kind == 'factlaw':
                pr = mod.predict(profile, factlaw.facts_of(t)) or {}
            else:
                pr = mod.predict(profile, t, allow_unverified=True) or {}
            lat.append((time.perf_counter() - t0) * 1000)
            c = (pr.get('candidates') or [{}])[0]
            if kind == 'factlaw' or 'article' in c:
                got = f'{c.get("code")}:{c.get("article")}'
            else:
                got = c.get('category_code')
            hit += got == it.get('label')
            tot += 1
        out[kind] = {'documents': tot, 'top1_on_these': round(hit / tot, 4) if tot else None,
                     'latency_ms_mean': round(sum(lat) / len(lat), 2) if lat else None,
                     'note': 'відкладені тестові документи з маніфесту; тексти — лише підтвердженого походження'}
    return out


def explain_selection(profile: Path, kind: str, model_id: str | None) -> dict:
    """Чому з кандидатів залишилося N документів (з meta.json моделі — ті самі лічильники, що рахував build_dataset)."""
    from jurimetrics_ai.legal24.model_state import _module
    mod = _module(kind)                       # V27: і глибокі моделі (deep_category / deep_norm)
    root = mod.models_root(profile)
    model_id = model_id or (sorted(d.name for d in root.iterdir() if d.is_dir())[-1] if root.is_dir() else None)
    if not model_id or not (root / model_id / 'meta.json').is_file():
        return {}
    meta = json.loads((root / model_id / 'meta.json').read_text(encoding='utf-8'))
    d = meta.get('data') or {}
    if kind not in ('neural', 'factlaw'):
        return {'model_id': model_id, 'final_docs': d.get('n_docs'), 'classes': len(meta.get('classes') or []),
                'note': 'вибірку глибокої моделі сформовано з експорту підтверджених текстів (V26.1); лічильники — у meta.json'}
    if kind == 'neural':
        small = d.get('excluded_small_classes') or {}
        return {'model_id': model_id, 'final_docs': d.get('n_docs'), 'classes': d.get('classes'),
                'procedural_excluded': d.get('procedural_excluded'), 'small_classes_excluded_docs': sum(small.values()),
                'small_classes_excluded': len(small), 'no_verified_text_or_too_short': d.get('too_short_or_missing'),
                'duplicates_removed': d.get('duplicates_removed'),
                'chain': 'кандидати з текстом → − процесуальні → − класи < 20 → (≈ «тексти → ознаки») → − без підтвердженого '
                         'тексту / закороткі → − дублікати → − класи, що після цього стали < 20 → фінал'}
    s = d.get('stats') or {}
    return {'model_id': model_id, 'final_docs': d.get('n_docs'), 'articles': d.get('classes'), 'stats': s,
            'small_articles_excluded': len(d.get('small_classes') or {}), 'small_articles_docs': sum((d.get('small_classes') or {}).values()),
            'chain': 'вироки й постанови з текстом → − без підтвердженого походження → − без обвинувальної мітки (закрито, '
                     'виправдано, не розпізнано) → − кілька статей → − закороткий опис обставин → − дублікати → − статті < 12'}


def export_factlaw(profile: Path, out: Path) -> dict:
    """Вивантаження для експериментів JM-FactLaw: ЛИШЕ тексти підтвердженого походження (кримінальні й адмінправопорушення).
    Поля: doc_id, справа, категорія, мітка (стаття з резолютивної частини або причина відсутності), опис обставин (вхід
    моделі), фрагмент резолютивної частини (для перевірки якості міток), поділ із маніфесту поточної моделі."""
    import re
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.provenance import verified_texts, where_clause
    db = RC.RODB(profile / 'corpus_v22.sqlite3')
    root = factlaw.models_root(profile)
    latest = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / 'dataset_manifest.json').is_file())[-1:] if root.is_dir() else []
    split = {}
    if latest:
        man = json.loads((root / latest[0] / 'dataset_manifest.json').read_text(encoding='utf-8'))
        for part in ('train', 'val', 'test'):
            for it in man.get(part) or []:
                split[str(it['doc_id'])] = part
    rows = db.rows("SELECT DISTINCT d.id, d.doc_id, d.cause_num, d.category_code, d.justice_kind_code, d.judgment_code FROM "
                   "source_documents s JOIN decisions d ON d.id=s.decision_id WHERE " + where_clause(db)
                   + " AND d.justice_kind_code IN ('2','5')")
    meta = {r['id']: r for r in rows}
    path = out / 'factlaw_export.jsonl'
    cnt = collections.Counter()
    with path.open('w', encoding='utf-8') as f:
        ids = list(meta)
        for i in range(0, len(ids), 300):
            for did, t in verified_texts(db, ids[i:i + 300]).items():
                r = meta[did]
                lab = factlaw.label_of(t)
                facts = factlaw.facts_of(t)
                ops = list(factlaw._OPERATIVE.finditer(t))
                oper = t[ops[-1].start():ops[-1].start() + 1500] if ops else ''
                st = nn.stems_of(facts)
                reason = ('ok' if lab and not lab['multi'] and len(st) >= 15 else
                          'no_conviction_label' if not lab else 'multi_article' if lab['multi'] else 'facts_too_short')
                cnt[reason] += 1
                f.write(json.dumps({'doc_id': r['doc_id'], 'case': nn._norm_case(r['cause_num'], r['doc_id']),
                                    'category': r['category_code'], 'justice_kind': r['justice_kind_code'],
                                    'judgment': r['judgment_code'], 'label': lab['label'] if lab else None,
                                    'multi': bool(lab and lab['multi']), 'status': reason, 'facts': facts,
                                    'operative': re.sub(r'\s+', ' ', oper), 'split': split.get(str(r['doc_id']))},
                                   ensure_ascii=False) + '\n')
    return {'file': str(path), 'documents': sum(cnt.values()), 'by_status': dict(cnt), 'manifest_model': latest[0] if latest else None,
            'mb': round(path.stat().st_size / 1e6, 1)}


def export_corpus(profile: Path, out: Path) -> dict:
    """V26.1 P0/P2: вивантаження ЧИСТОГО корпусу для навчання й експериментів — ЛИШЕ документи, що ЗАРАЗ проходять правило
    походження (legal24.provenance, з умовою origin = doc_url). Повний текст + метадані + приналежність до поділів поточних
    моделей (для історичного порівняння). Файл стиснено (gzip); SHA-256 файлу — у звіті (відтворюваність)."""
    import gzip
    import hashlib
    from jurimetrics_ai.legal23 import factlaw, neural23 as nn
    from jurimetrics_ai.legal24.model_registry import active_id
    from jurimetrics_ai.legal24.provenance import verified_texts, where_clause
    db = RC.RODB(profile / 'corpus_v22.sqlite3')
    splits = {}
    for kind, mod in (('neural', nn), ('factlaw', factlaw)):
        root = mod.models_root(profile)
        mids = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / 'dataset_manifest.json').is_file()) if root.is_dir() else []
        for mid in {m for m in (active_id(profile, kind), mids[-1] if mids else None) if m}:
            man = RC._manifest(mod, profile, mid) or {}
            for part in ('train', 'val', 'test'):
                for it in man.get(part) or []:
                    splits.setdefault(str(it['doc_id']), {})[f'{kind}:{mid}'] = part
    rows = db.rows("SELECT DISTINCT d.id, d.doc_id, d.cause_num, d.category_code, d.justice_kind_code, d.judgment_code, "
                   "d.court_code, d.adjudication_date, d.text_sha256, jf.name AS form FROM source_documents s "
                   "JOIN decisions d ON d.id=s.decision_id LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' "
                   "AND jf.code=d.judgment_code WHERE " + where_clause(db))
    meta = {r['id']: r for r in rows}
    # V26.1: збережене правило походження — необхідна, але НЕ достатня умова. Кожен документ додатково проходить свіжу
    # офлайн-переперевірку (оригінальні байти, RTF, реквізити ↔ метадані); у корпус іде ЛИШЕ результат 'verified'.
    from jurimetrics_ai.legal24.recovery import offline_reverify
    fresh = offline_reverify(profile / 'corpus_v22.sqlite3', out / 'export_recheck', recheck_all=True, only_ids=set(meta))
    per = fresh.get('per_doc') or {}
    excluded = collections.Counter(v[1] for k, v in per.items() if v[1] != 'verified')
    excluded['no_fresh_result'] = sum(1 for k in meta if k not in per)
    bad_ids = {k for k in meta if k not in per or per[k][1] != 'verified'}
    (out / 'export_excluded_fresh_recheck.tsv').write_text(
        'decision_id\tdoc_id\treason\n' + ''.join(f'{k}\t{meta[k]["doc_id"]}\t{per[k][1] if k in per else "no_fresh_result"}\n'
                                                for k in sorted(bad_ids)), encoding='utf-8')
    meta = {k: v for k, v in meta.items() if k not in bad_ids}
    path = out / 'verified_corpus_v261.jsonl.gz'
    n = 0
    cats = collections.Counter()
    import io as _io
    content_h = hashlib.sha256()
    # V26.2: детермінований gzip (mtime=0, без імені файлу) — однаковий вміст дає однаковий SHA-256 файлу
    with open(path, 'wb') as _raw, gzip.GzipFile(filename='', mode='wb', fileobj=_raw, mtime=0, compresslevel=6) as _gz, \
            _io.TextIOWrapper(_gz, encoding='utf-8') as f:
        ids = sorted(meta)
        for i in range(0, len(ids), 300):
            got = verified_texts(db, ids[i:i + 300])
            for did in ids[i:i + 300]:
                t = got.get(did)
                if not t:
                    continue
                r = meta[did]
                n += 1
                cats[str(r['category_code'])] += 1
                _line = (json.dumps({'id': r['id'], 'doc_id': r['doc_id'], 'case': nn._norm_case(r['cause_num'], r['doc_id']),
                                    'category': r['category_code'], 'justice_kind': r['justice_kind_code'],
                                    'judgment': r['judgment_code'], 'form': r['form'],
                                    'final_form': bool(not r['form'] or nn.is_final_form(r['form'])), 'court': r['court_code'],
                                    'date': r['adjudication_date'], 'text_sha256': r['text_sha256'],
                                    'splits_current': splits.get(str(r['doc_id'])), 'text': t}, ensure_ascii=False) + '\n')
                content_h.update(_line.encode('utf-8'))
                f.write(_line)
    names = nn.category_names(db, sorted(cats))
    (out / 'categories_v261.json').write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding='utf-8')
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_docs = len(splits)
    in_export = sum(1 for r in meta.values() if str(r['doc_id']) in splits)
    return {'file': str(path), 'documents': n, 'sha256': h, 'content_sha256': content_h.hexdigest(),
            'mb': round(path.stat().st_size / 1e6, 1),
            'passed_stored_rule': len(rows), 'excluded_by_fresh_recheck': {k: v for k, v in excluded.items() if v},
            'categories': len(cats), 'docs_of_current_manifests': manifest_docs,
            'manifest_docs_still_verified': in_export, 'manifest_docs_not_verified_now': manifest_docs - in_export}


def torch_check() -> dict:
    """P2: сумісність PyTorch (версія Python, ОС, CPU / GPU) — без завантаження будь-яких ваг."""
    import platform
    res = {'python': sys.version.split()[0], 'os': platform.platform(), 'machine': platform.machine()}
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return dict(res, torch=None, ok=False, error=f'{type(e).__name__}: {e}')
    res.update(torch=torch.__version__, cuda=torch.cuda.is_available(), threads=torch.get_num_threads())
    if torch.cuda.is_available():
        res['gpu'] = torch.cuda.get_device_name(0)
    try:
        torch.manual_seed(0)
        x = torch.randn(64, 32)
        lin = torch.nn.Linear(32, 4)
        loss = torch.nn.functional.cross_entropy(lin(x), torch.zeros(64, dtype=torch.long))
        loss.backward()
        res['autograd_ok'] = bool(torch.isfinite(loss).item() and lin.weight.grad is not None)
    except Exception as e:  # noqa: BLE001
        res['autograd_ok'] = False
        res['error'] = f'{type(e).__name__}: {e}'
    return dict(res, ok=bool(res.get('autograd_ok')))


CRITICAL_KINDS = ('archive', 'load', 'integrity', 'provenance', 'leakage', 'labels', 'export')


def classify_training_check(vt: dict, fresh_bad: int) -> list[str]:
    """Які КРИТИЧНІ перевірки впали за результатом realcheck.verify_training + свіжої переперевірки реквізитів."""
    failed = []
    if not all((vt.get('files') or {}).values()) or vt.get('weights_sha256_ok') is False:
        failed.append('integrity')
    pv = vt.get('provenance') or {}
    if pv.get('missing_in_db') or pv.get('not_verified_now') or pv.get('text_changed_since_training') or fresh_bad:
        failed.append('provenance')
    ll = vt.get('labels_and_leakage') or {}
    if vt.get('leakage_between_splits') is False or ll.get('article_refs_in_model_input') or ll.get('code_names_in_model_input') \
            or ll.get('operative_part_in_input'):
        failed.append('leakage')
    if ll.get('invalid_labels'):
        failed.append('labels')
    if vt.get('ok') is False and not failed:
        failed.append('integrity')          # невідома проблема verify_training — не можна вважати пройденою
    return failed


def audit(profile: Path) -> int:
    """Аудит НЕ повертає «diagnostics_ok», якщо впала будь-яка перевірка походження, цілісності, витоку, міток,
    архівації або завантаження моделі: тоді статус — error, а у звіті — перелік ``critical_failures``."""
    from jurimetrics_ai.legal24.model_registry import active_id, archive_model, check_files, record_verification
    from jurimetrics_ai.legal24.recovery import offline_reverify
    out = profile / 'v26_run' / time.strftime('%Y%m%d_%H%M%S')
    rep = RC.Report(out, 'JuriMetrics V26.1 — збереження й аудит моделей')
    (profile / 'v26_run').mkdir(parents=True, exist_ok=True)
    (profile / 'v26_run' / 'LATEST.txt').write_text(str(out), encoding='utf-8')
    db_path = profile / 'corpus_v22.sqlite3'

    def body() -> int:
        crit: list[str] = []
        tech: list[str] = []
        from jurimetrics_ai.legal23 import factlaw as _fl
        from jurimetrics_ai.legal23 import neural23 as _nn
        from jurimetrics_ai.legal26.deep_kinds import KINDS as _DK
        mods = {'neural': _nn, 'factlaw': _fl, **_DK}       # V27: глибокі моделі теж отримують запис перевірки
        audited = {}
        for k, m in mods.items():
            root = m.models_root(profile)
            latest = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / 'dataset_manifest.json').is_file()) \
                if root.is_dir() else []
            act = active_id(profile, k)
            targets = []
            for mid, what in ((act, 'активна'), (latest[-1] if latest else None, 'остання навчена')):
                if mid and mid not in [t[0] for t in targets]:
                    targets.append((mid, what))
            audited[k] = targets
            for mid, what in targets:
                a = archive_model(profile, k, mid)
                ok = bool(a.get('ok'))
                if not ok:
                    crit.append(f'archive:{k}:{mid}')
                rep.step(f'P0. Версійний архів моделі {k} ({what})', 'ok' if ok else 'fail',
                         **{x: a.get(x) for x in ('model_id', 'path', 'files', 'already_archived', 'reason')})
                fc = check_files(profile, k, mid)
                if not fc.get('ok'):
                    crit.append(f'integrity:{k}:{mid}')
                rep.step(f'P1. Цілісність файлів {k} {mid} (SHA-256 ваг ↔ meta, політика джерел)',
                         'ok' if fc.get('ok') else 'fail', problems=fc.get('problems'), weights_sha256=fc.get('weights_sha256'))
        try:
            r = subprocess.run([sys.executable, str(Path(__file__)), 'load-check', '--profile', str(profile), '--out', str(out)],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=1800)
            lc = json.loads((out / 'load_check.json').read_text(encoding='utf-8'))
            bad = []
            if r.returncode != 0:
                bad.append(f'процес перевірки завершився з кодом {r.returncode}')
                tech.append('load_check_process')
            for k in mods:
                if active_id(profile, k):
                    if lc['states'][k]['state'] != 'active':
                        bad.append(f'{k}: активна модель не завантажилась ({lc["states"][k].get("reason")})')
                    elif not (lc.get(k) or {}).get('documents'):
                        bad.append(f'{k}: жодного відкладеного документа не класифіковано')
            if bad:
                crit.append('load')
            rep.step('P0/P5. Завантаження моделей після перезапуску (окремий процес) і класифікація відкладених документів',
                     'fail' if bad else 'ok', states={k: v.get('state') for k, v in lc['states'].items()},
                     neural=lc.get('neural'), factlaw=lc.get('factlaw'), rc=r.returncode, problems=bad,
                     stderr_tail=(r.stderr or '')[-1500:] if bad else None)
        except Exception as e:  # noqa: BLE001
            rep.step('P0/P5. Завантаження моделей після перезапуску', 'fail', error=f'{type(e).__name__}: {e}')
            crit.append('load')
            tech.append('load_check_exception')
        db = RC.RODB(db_path)
        for kind, mod in mods.items():
            if not audited[kind]:
                rep.step(f'P1. Аудит вибірки {kind}', 'skip', reason='моделі з маніфестом немає')
                continue
            for mid, what in audited[kind]:
                man = RC._manifest(mod, profile, mid) or {}
                items = [i for p in ('train', 'val', 'test') for i in man.get(p) or []]
                vt = RC.verify_training(profile, db, kind, mid, sample_leak=max(len(items), 1))
                ids = set()
                for j in range(0, len(items), 500):
                    part = [str(i['doc_id']) for i in items[j:j + 500]]
                    ids |= {r['id'] for r in db.rows(f"SELECT id FROM decisions WHERE doc_id IN ({','.join('?' * len(part))})", part)}
                fresh = offline_reverify(db_path, out / f'recheck_{kind}_{mid}', recheck_all=True, only_ids=ids)
                per = fresh.get('per_doc') or {}
                outcomes = collections.Counter(v[1] for v in per.values())
                bad = sorted({v[0] for v in per.values() if v[1] != 'verified'}
                             | set(map(str, (vt.get('provenance') or {}).get('not_verified_ids') or [])))
                (out / f'manifest_{kind}_{mid}_not_confirmed_now.txt').write_text('\n'.join(map(str, bad)), encoding='utf-8')
                dist = {p: dict(collections.Counter(i['label'] for i in man.get(p) or []).most_common()) for p in ('train', 'val', 'test')}
                (out / f'class_distribution_{kind}_{mid}.json').write_text(json.dumps(dist, ensure_ascii=False, indent=1), encoding='utf-8')
                failed = classify_training_check(vt, len(bad))
                crit += [f'{f}:{kind}:{mid}' for f in failed]
                rec = record_verification(profile, kind, mid, {
                    'fully_verified': not failed, 'failed_checks': failed, 'not_confirmed_docs': len(bad),
                    'report': str(out / 'report.md')})
                rep.step(f'P1. Аудит вибірки {kind} ({what}: {mid})', 'fail' if failed else 'ok',
                         failed_checks=failed, verification=rec, split=vt.get('split_counts'),
                         leakage_free=vt.get('leakage_between_splits'), provenance=vt.get('provenance'),
                         labels_and_leakage=vt.get('labels_and_leakage'), fresh_recheck=dict(outcomes),
                         not_confirmed_now=len(bad), problems=vt.get('problems'), metrics=vt.get('metrics'),
                         selection=explain_selection(profile, kind, mid))
        try:
            ex = export_factlaw(profile, out)
            rep.step('P2. Вивантаження даних JM-FactLaw для експериментів (лише підтверджені тексти)', 'ok', **ex)
        except Exception as e:  # noqa: BLE001
            rep.step('P2. Вивантаження даних JM-FactLaw', 'fail', error=f'{type(e).__name__}: {e}')
            crit.append('export')
            tech.append('export')
        tech += [c for c in crit if c.startswith('archive:')]
        # V27.0.1: технічна помилка (виняток, збій процесу, неможливість архівації) — код 1; знахідки щодо даних
        # (вибірку не підтверджено, витік, цілісність, модель не класифікує) — «моделі відхилено» (31), не збій програми
        status = RC.ERROR if tech else (RC.REJECTED if crit else RC.DIAG_OK)
        rep.step('Підсумок аудиту', 'fail' if crit else 'ok', critical_failures=crit, technical_errors=tech,
                 note=('технічна помилка аудиту' if tech else
                       'аудит відхилив модель(і): навчальну вибірку / цілісність / завантаження не підтверджено' if crit else
                       'усі критичні перевірки пройдено'))
        rep.finish(status)
        return RC.EXIT[status]

    code = rep.guard(body)
    print('\nЗвіт:', out / 'report.md')
    return code


def experiments(a) -> int:
    """P0/P2/P3: чисте навчання кандидатів і порівняння архітектур (див. legal26.clean_experiments)."""
    from jurimetrics_ai.legal26 import clean_experiments as CE
    out = a.out or (a.profile / 'v26_run' / ('experiments_' + time.strftime('%Y%m%d_%H%M%S')))
    rep = RC.Report(out, 'JuriMetrics V26.1 — чисте навчання й порівняння архітектур')

    def body() -> int:
        if not a.export or not Path(a.export).is_file():
            rep.step('Вхідні дані', 'fail', reason='немає файлу --export (спершу: v26_models.py export)')
            rep.finish(RC.ERROR)
            return RC.EXIT[RC.ERROR]
        tc = torch_check()
        rep.step('PyTorch', 'ok' if tc.get('ok') else 'fail', **tc)
        tasks = ['category', 'norm'] if a.task == 'both' else [a.task]
        any_pass, errors = False, []
        for t in tasks:
            try:
                r = CE.run(Path(a.export), out, t, profile=a.profile, grid=CE.default_grid(a.quick), epochs=a.epochs,
                           time_budget_s=a.time_budget or None, log=lambda *x: print(*x, flush=True), resume=not a.no_resume)
                if r.get('insufficient'):
                    rep.step(f'Завдання {t}: недостатньо даних', 'fail', sizes=r['sizes'], classes=r['classes'],
                             selection_chain=r['selection_chain'], decision=r['decision'])
                    continue
                ev = r['test'][r['selection']['chosen']]
                rep.step(f'Завдання {t}: обрано за validation — {r["selection"]["chosen"]}',
                         'ok' if r['decision']['activate'] else 'fail', sizes=r['sizes'], classes=r['classes'],
                         selection_chain=r['selection_chain'], split=r['split'], input_leakage=r['input_leakage'],
                         validation=[{k: v for k, v in x.items() if k != 'history'} for x in r['validation']],
                         test={m: {k: e.get(k) for k in ('n', 'accuracy', 'accuracy_ci95', 'macro_f1', 'macro_f1_ci95',
                                                          'top3_accuracy', 'ece', 'diff_vs_tfidf')} for m, e in r['test'].items()},
                         chosen_test=ev, decision=r['decision'], historical_test=r.get('historical_test'),
                         active_model_on_new_test=r.get('active_model_on_new_test'), candidate=r.get('candidate'),
                         seconds=r['seconds'])
                any_pass |= bool(r['decision']['activate'])
            except Exception as e:  # noqa: BLE001
                import traceback
                errors.append(t)
                rep.step(f'Завдання {t}', 'fail', error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-3000:])
        st = RC.ERROR if errors else (RC.TRAINED if any_pass else RC.INSUFFICIENT)
        rep.finish(st, note='кандидати НЕ активовано автоматично; підвищення — v26_models.py promote <kind> <id> --confirm')
        return RC.EXIT[st]
    code = rep.guard(body)
    print('\nЗвіт:', out / 'report.md')
    return code


def verify_candidates(profile: Path, out: Path | None) -> int:
    """Незалежна перевірка ВСІХ кандидатів JM-Deep: цілісність, кожен документ маніфесту, мітки, витік, завантаження й
    inference у НОВОМУ процесі (як після перезапуску)."""
    from jurimetrics_ai.legal24.model_registry import check_files
    from jurimetrics_ai.legal26.deep_kinds import KINDS
    out = out or (profile / 'v26_run' / ('verify_' + time.strftime('%Y%m%d_%H%M%S')))
    rep = RC.Report(out, 'JuriMetrics V26.1 — незалежна перевірка кандидатів')

    def body() -> int:
        db = RC.RODB(profile / 'corpus_v22.sqlite3')
        bad = []
        for kind, K in KINDS.items():
            root = K.models_root(profile)
            for d in sorted(x for x in root.iterdir() if x.is_dir()) if root.is_dir() else []:
                fc = check_files(profile, kind, d.name)
                man = RC._manifest(K, profile, d.name) or {}
                n = sum(len(man.get(p) or []) for p in ('train', 'val', 'test'))
                vt = RC.verify_training(profile, db, kind, d.name, sample_leak=max(n, 1))
                from jurimetrics_ai.legal24.recovery import offline_reverify
                items = [i for p in ('train', 'val', 'test') for i in man.get(p) or []]
                ids = set()
                for j in range(0, len(items), 500):
                    part = [str(i['doc_id']) for i in items[j:j + 500]]
                    ids |= {r['id'] for r in db.rows(f"SELECT id FROM decisions WHERE doc_id IN ({','.join('?' * len(part))})", part)}
                fr = offline_reverify(profile / 'corpus_v22.sqlite3', out / f'recheck_{d.name}', recheck_all=True, only_ids=ids) if ids else {}
                fresh_bad = sum(1 for v in (fr.get('per_doc') or {}).values() if v[1] != 'verified') + max(0, len(items) - len(ids))
                failed = classify_training_check(vt, fresh_bad) + ([] if fc.get('ok') else ['integrity'])
                r = subprocess.run([sys.executable, '-c',
                                    'import sys,json;sys.path.insert(0,sys.argv[1]);'
                                    'from jurimetrics_ai.legal26.deep_kinds import KINDS, Loaded;import pathlib;'
                                    'd=pathlib.Path(sys.argv[2]);m=Loaded(d,json.loads((d/"meta.json").read_text(encoding="utf-8")));'
                                    'from jurimetrics_ai.legal23 import neural23 as nn;'
                                    'p=m.proba(nn.stems_of(sys.argv[3]));print(json.dumps({"k":len(p),"sum":float(p.sum())}))',
                                    str(ROOT), str(d), 'водій керував транспортним засобом у стані алкогольного сп\'яніння, '
                                    'відмовився від огляду, працівники поліції склали протокол про порушення правил'],
                                   capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600)
                try:
                    li = json.loads(r.stdout.strip().splitlines()[-1])
                    load_ok = li['k'] > 1 and abs(li['sum'] - 1) < 1e-3
                except Exception:  # noqa: BLE001
                    li, load_ok = {'stderr': (r.stderr or '')[-1500:]}, False
                if not load_ok:
                    failed.append('load')
                failed = sorted(set(failed))
                bad += [f'{x}:{kind}:{d.name}' for x in failed]
                rep.step(f'Кандидат {kind} {d.name}', 'fail' if failed else 'ok', failed_checks=failed, fresh_recheck_not_verified=fresh_bad,
                         integrity=fc.get('problems'), provenance=vt.get('provenance'), labels_and_leakage=vt.get('labels_and_leakage'),
                         split=vt.get('split_counts'), new_process_inference=li)
        # V27.0.1: відхилений кандидат (витік, походження, цілісність, завантаження) — результат перевірки, а не
        # технічна помилка програми; технічна помилка — лише виняток (rep.guard → 1)
        st = RC.REJECTED if bad else RC.DIAG_OK
        rep.finish(st, critical_failures=bad, rejected_candidates=sorted({b.split(':', 1)[1] for b in bad}))
        return RC.EXIT[st]
    code = rep.guard(body)
    print('\nЗвіт:', out / 'report.md')
    return code


def check_active(profile: Path, kind: str, model_id: str) -> int:
    """V27.0.1-hf1: перевірка «модель уже активна» ЛИШЕ ЧИТАННЯМ (нічого не записує, не архівує, не підвищує).
    Коди: 0 — саме ця модель активна і її файли цілі; 31 — активна ІНША модель або жодної; 32 — модель активна, але
    перевірку цілісності не пройдено; 20 — моделі / профілю немає."""
    from jurimetrics_ai.legal24.model_registry import active_id, check_files, verification_of
    if not kind or not model_id:
        print(json.dumps({'error': 'потрібні kind і model_id'}, ensure_ascii=False))
        return 20
    cur = active_id(profile, kind)
    out = {'kind': kind, 'model_id': model_id, 'active_model_id': cur, 'read_only': True}
    if cur is None:
        out.update(state='none_active', reason='активної моделі цього типу немає')
        code = 31
    elif cur != model_id:
        out.update(state='other_active', reason=f'активна інша модель: {cur}')
        code = 31
    else:
        fc = check_files(profile, kind, model_id)
        v = verification_of(profile, kind, model_id)
        out.update(integrity={k: fc.get(k) for k in ('ok', 'problems', 'weights_sha256')},
                   verification='not_audited' if not v else ('fully_verified' if v.get('fully_verified') else 'not_fully_verified'))
        out['state'] = 'active' if fc.get('ok') else 'active_integrity_failed'
        code = 0 if fc.get('ok') else 32
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['audit', 'load-check', 'promote', 'rollback', 'status', 'export', 'torch-check', 'experiments', 'verify-candidates',
                                    'ablation', 'factlaw-study', 'check-active'])
    ap.add_argument('kind', nargs='?', choices=['neural', 'factlaw', 'deep_category', 'deep_norm', 'semantic'])
    ap.add_argument('model_id', nargs='?')
    ap.add_argument('--profile', type=Path, default=Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--confirm', action='store_true')
    ap.add_argument('--export', type=Path, help='verified_corpus_v261.jsonl.gz (команда export)')
    ap.add_argument('--task', choices=['category', 'norm', 'both'], default='both')
    ap.add_argument('--quick', action='store_true', help='менша сітка (MLP, TextCNN) — для слабкого CPU')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--time-budget', type=int, default=0, help='секунд АКТИВНОГО навчання на конфігурацію (0 — окремі бюджети '
                                                              'архітектур, legal26.clean_experiments.ARCH_BUDGET_S)')
    ap.add_argument('--no-resume', action='store_true', help='не продовжувати з контрольних точок')
    ap.add_argument('--candidate', type=Path, help='тека кандидата (ablation / factlaw-study)')
    a = ap.parse_args(argv)
    if a.cmd == 'audit':
        return audit(a.profile)
    if a.cmd == 'load-check':
        res = load_check(a.profile)
        (a.out or Path('.')).mkdir(parents=True, exist_ok=True)
        ((a.out or Path('.')) / 'load_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        return 0
    if a.cmd in ('export', 'torch-check'):
        out = a.out or (a.profile / 'v26_run' / ('export_' + time.strftime('%Y%m%d_%H%M%S')))
        out.mkdir(parents=True, exist_ok=True)
        res = export_corpus(a.profile, out) if a.cmd == 'export' else torch_check()
        (out / f'{a.cmd}.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        return 0 if (a.cmd == 'export' or res.get('ok')) else 1
    if a.cmd == 'experiments':
        return experiments(a)
    if a.cmd in ('ablation', 'factlaw-study'):
        out = a.out or (a.profile / 'v26_run' / (a.cmd + '_' + time.strftime('%Y%m%d_%H%M%S')))
        if a.cmd == 'ablation':
            from jurimetrics_ai.legal26 import ablation
            r = ablation.run(a.candidate, a.export, out, profile=a.profile, log=lambda *x: print(*x, flush=True))
            for row in r['rows']:
                print(f'  {row["model"][:70]:70s} acc {row["accuracy"]} {row["accuracy_ci95"]}')
            return 0
        from jurimetrics_ai.legal26 import factlaw_run
        cats = None
        cp = Path(a.export).with_name('categories_v261.json')
        if cp.is_file():
            cats = json.loads(cp.read_text(encoding='utf-8'))
        r = factlaw_run.run(a.export, out, candidate_dir=a.candidate, categories=cats, log=lambda *x: print(*x, flush=True))
        return 0
    if a.cmd == 'check-active':
        return check_active(a.profile, a.kind, a.model_id)
    if a.cmd == 'verify-candidates':
        return verify_candidates(a.profile, a.out)
    if a.cmd == 'status':
        from jurimetrics_ai.legal24.model_state import all_states
        print(json.dumps(all_states(a.profile), ensure_ascii=False, indent=1))
        return 0
    from jurimetrics_ai.legal24.model_registry import promote, rollback
    if a.cmd == 'rollback':
        r = rollback(a.profile, a.kind, confirm=a.confirm)
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
        return 0 if r.get('rolled_back') else 1
    dbp = a.profile / 'corpus_v22.sqlite3'
    r = promote(a.profile, a.kind, a.model_id, RC.RODB(dbp) if dbp.is_file() else None, confirm=a.confirm)
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    if r.get('promoted') or r.get('already_active'):
        return 0                                   # V27.0.1: «вже активна» — успішний повторний виклик
    if r.get('precondition_not_met'):
        return RC.EXIT[RC.INSUFFICIENT]            # 20: немає бази корпусу — перевірку вибірки виконати неможливо
    return RC.EXIT[RC.REJECTED]                    # кандидата не підвищено (перевірки не пройдено) — це не збій програми


if __name__ == '__main__':
    sys.exit(main())
