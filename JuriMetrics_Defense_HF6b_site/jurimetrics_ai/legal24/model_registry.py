"""V26 / V26.1: збереження досягнутого результату — версійний архів моделей, закріплення активної моделі, перевірка
завантаження «після перезапуску», підвищення кандидата ЛИШЕ явною командою, відкат.

* archive_model — копія теки моделі (ваги, meta.json, dataset_manifest.json) + active.json + config.json (критерії,
  параметри навчання, версія коду) у <профіль>/models_archive/<kind>/<model_id>/ з SHA256SUMS.json; копія звіряється.
* keep_active — нове навчання НЕ замінює активну модель: якщо active.json змінився, попередній вміст відновлюється
  (атомарно), а нова модель позначається кандидатом (candidates.json).
* promote — кандидат стає активним лише явною командою (confirm=True), після:
    1) фактичної перевірки SHA-256 ваг (weights.bin ↔ meta.json) і SHA-256 маніфесту;
    2) рішення критеріїв (meta: status / capabilities / source_policy, без синтетики);
    3) суворої незалежної перевірки навчальної вибірки (realcheck.verify_training: КОЖЕН документ маніфесту, витік
       перевіряється на всіх документах, а не на вибірці);
    4) успішної архівації поточної активної моделі ТА кандидата (якщо архівація не вдалася — підвищення заборонене);
  active.json записується атомарно (tmp + os.replace), попередній вміст зберігається в active_history.jsonl; після
  запису модель завантажується заново (model_state) — якщо стан не «active», виконується автоматичний відкат.
* rollback — повернення попередньої активної моделі (з active_history.jsonl), з тією самою перевіркою завантаження.
* record_verification / verification_of — результат аудиту вибірки для моделі (verification.json поруч із теками
  моделей; meta.json НЕ змінюється, тож meta_sha256 у active.json лишається чинним).
Нічого не видаляє.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path


class RegistryError(RuntimeError):
    pass


KINDS = ('neural', 'factlaw', 'deep_category', 'deep_norm', 'semantic')


def _mod(kind: str):
    from jurimetrics_ai.legal23 import factlaw, neural23
    if kind not in KINDS:
        raise RegistryError(f'невідомий тип моделі: {kind}')
    if kind.startswith('deep_'):
        from jurimetrics_ai.legal26.deep_kinds import KINDS as DK
        return DK[kind]
    if kind == 'semantic':
        from jurimetrics_ai.legal26 import semantic
        return semantic
    return neural23 if kind == 'neural' else factlaw


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(p: Path, data: bytes) -> None:
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, p)


def _atomic_write_json(p: Path, obj) -> None:
    _atomic_write_bytes(p, json.dumps(obj, ensure_ascii=False, indent=1, default=str).encode('utf-8'))


def _clear_cache(mod) -> None:
    cache = getattr(mod, '_CACHE', None)
    if isinstance(cache, dict):
        cache.clear()


def active_id(profile, kind: str) -> str | None:
    p = _mod(kind).models_root(profile) / 'active.json'
    try:
        return json.loads(p.read_text(encoding='utf-8')).get('model_id')
    except (OSError, ValueError):
        return None


def check_files(profile, kind: str, model_id: str) -> dict:
    """Фактична цілісність кандидата: файли на місці, SHA-256 ваг і маніфесту збігаються з meta.json."""
    mod = _mod(kind)
    from jurimetrics_ai.legal23.neural23 import _safe_child
    d = _safe_child(mod.models_root(profile), str(model_id or ''))
    res = {'model_id': model_id, 'problems': []}
    if d is None or not d.is_dir():
        res['problems'].append('теки моделі немає або неприпустима назва')
        return dict(res, ok=False)
    for n in ('meta.json', 'weights.bin', 'dataset_manifest.json'):
        if not (d / n).is_file():
            res['problems'].append(f'бракує {n}')
    if res['problems']:
        return dict(res, ok=False)
    try:
        meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    except ValueError as e:
        res['problems'].append(f'meta.json не читається: {e}')
        return dict(res, ok=False)
    w = _sha(d / 'weights.bin')
    res['weights_sha256'] = w
    if not meta.get('weights_sha256') or w != meta.get('weights_sha256'):
        res['problems'].append('SHA-256 ваг не збігається з meta.json')
    man_meta = meta.get('dataset_manifest') or {}
    if isinstance(man_meta, dict) and man_meta.get('sha256'):
        mtxt = (d / 'dataset_manifest.json').read_text(encoding='utf-8')
        if hashlib.sha256(mtxt.encode('utf-8')).hexdigest() != man_meta['sha256']:
            res['problems'].append('SHA-256 маніфесту не збігається з meta.json')
    sums_p = d / 'SHA256SUMS.json'
    if sums_p.is_file():
        try:
            sums = json.loads(sums_p.read_text(encoding='utf-8'))
            bad = [n for n, h in sums.items() if not (d / n).is_file() or _sha(d / n) != h]
        except ValueError:
            bad = ['SHA256SUMS.json']
        if bad:
            res['problems'].append('SHA-256 файлів моделі не збігається: ' + ', '.join(bad))
    if meta.get('pretrained_weights'):
        res['problems'].append('модель використовує сторонні попередньо навчені ваги — заборонено')
    pol_ok = (meta.get('source_policy') == 'official_fulltext_verified_v1' and not meta.get('synthetic_data')
              and not (meta.get('data') or {}).get('synthetic_docs'))
    if not pol_ok:
        res['problems'].append('meta не відповідає політиці «лише офіційні повні тексти без синтетики»')
    res['meta'] = meta
    return dict(res, ok=not res['problems'])


def archive_model(profile, kind: str, model_id: str | None = None) -> dict:
    """Версійний архів моделі. Ідемпотентно: якщо архів з тими самими SHA-256 уже є — не копіює вдруге.
    Будь-яка помилка копіювання повертає ok=False (а не виняток), щоб виклик міг заборонити подальші дії."""
    mod = _mod(kind)
    root = mod.models_root(profile)
    model_id = model_id or active_id(profile, kind)
    if not model_id or not (root / model_id).is_dir():
        return {'ok': False, 'kind': kind, 'model_id': model_id, 'reason': 'моделі немає'}
    src = root / model_id
    dst = Path(profile) / 'models_archive' / mod.DIR_NAME / model_id
    try:
        files = sorted(p for p in src.iterdir() if p.is_file())
        sums = {p.name: _sha(p) for p in files}
        # власні файли архіву не перезаписують однойменні файли моделі (у JM-Deep є config.json / SHA256SUMS.json)
        sums_name = 'archive_SHA256SUMS.json' if 'SHA256SUMS.json' in sums else 'SHA256SUMS.json'
        cfg_name = 'archive_config.json' if 'config.json' in sums else 'config.json'
        old = dst / sums_name
        if old.is_file():
            try:
                prev = json.loads(old.read_text(encoding='utf-8'))
                if prev.get('files') == sums and prev.get('verified_copy') and all(
                        (dst / n).is_file() and _sha(dst / n) == s for n, s in sums.items()):
                    return {'ok': True, 'kind': kind, 'model_id': model_id, 'path': str(dst), 'files': len(sums),
                            'already_archived': True, 'sha256': sums}
            except ValueError:
                pass
            dst = dst.with_name(f'{model_id}__{time.strftime("%Y%m%d_%H%M%S")}')
        dst.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copy2(p, dst / p.name)
        act = root / 'active.json'
        if act.is_file():
            shutil.copy2(act, dst / 'active.json.at_archive')
        cfg = {'kind': kind, 'model_id': model_id, 'archived_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
               'was_active': active_id(profile, kind) == model_id, 'code_version': getattr(mod, 'VERSION', None),
               'criteria': getattr(mod, 'CRITERIA', None), 'train_params': getattr(mod, 'TRAIN', None)}
        (dst / cfg_name).write_text(json.dumps(cfg, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        check = {p.name: _sha(dst / p.name) for p in files}
        ok = check == sums
        (dst / sums_name).write_text(json.dumps({'files': sums, 'verified_copy': ok}, ensure_ascii=False, indent=1),
                                             encoding='utf-8')
    except OSError as e:
        return {'ok': False, 'kind': kind, 'model_id': model_id, 'path': str(dst), 'reason': f'архівація не вдалася: {e}'}
    return {'ok': ok, 'kind': kind, 'model_id': model_id, 'path': str(dst), 'files': len(sums), 'sha256': sums,
            **({} if ok else {'reason': 'копія в архіві не збігається з оригіналом (SHA-256)'})}


def _record_candidate(root: Path, new_id: str, note: str) -> None:
    cf = root / 'candidates.json'
    try:
        cur = json.loads(cf.read_text(encoding='utf-8')) if cf.is_file() else []
    except ValueError:
        cur = []
    cur.append({'model_id': new_id, 'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'note': note})
    _atomic_write_json(cf, cur)


@contextmanager
def keep_active(profile, kinds=('neural', 'factlaw')):
    """Під час навчання активна модель не змінюється: після виходу active.json повертається до попереднього стану
    (атомарно), а нова модель, що пройшла б критерії, записується як кандидат. ``state['candidates']`` — що було б
    активовано."""
    snap = {}
    for k in kinds:
        p = _mod(k).models_root(profile) / 'active.json'
        snap[k] = p.read_bytes() if p.is_file() else None
    state = {'candidates': {}}
    try:
        yield state
    finally:
        for k in kinds:
            mod = _mod(k)
            root = mod.models_root(profile)
            p = root / 'active.json'
            now_b = p.read_bytes() if p.is_file() else None
            if now_b != snap[k]:
                try:
                    new_id = json.loads(now_b.decode('utf-8')).get('model_id') if now_b else None
                except ValueError:
                    new_id = None
                if snap[k] is None:
                    p.unlink(missing_ok=True)
                else:
                    _atomic_write_bytes(p, snap[k])
                _clear_cache(mod)
                if new_id:
                    state['candidates'][k] = new_id
                    _record_candidate(root, new_id, 'пройшла критерії, але активна модель закріплена; підвищення — '
                                                    'лише командою promote')


def _history(root: Path) -> list[dict]:
    p = root / 'active_history.jsonl'
    out = []
    if p.is_file():
        for line in p.read_text(encoding='utf-8').splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def _push_history(root: Path, entry: dict) -> None:
    p = root / 'active_history.jsonl'
    with open(p, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        f.flush()


def _activate_checked(profile, kind: str, new_bytes: bytes | None, prev_bytes: bytes | None, expect_id: str | None) -> dict:
    """Атомарно записати active.json і переконатися, що модель реально завантажується (model_state == active).
    Якщо ні — повернути попередній вміст (відкат)."""
    from jurimetrics_ai.legal24.model_state import model_state
    mod = _mod(kind)
    p = mod.models_root(profile) / 'active.json'
    if new_bytes is None:
        p.unlink(missing_ok=True)
    else:
        _atomic_write_bytes(p, new_bytes)
    _clear_cache(mod)
    st = model_state(profile, kind)
    if st.get('state') == 'active' and (expect_id is None or st.get('model_id') == expect_id):
        return {'ok': True, 'state': st}
    if prev_bytes is None:
        p.unlink(missing_ok=True)
    else:
        _atomic_write_bytes(p, prev_bytes)
    _clear_cache(mod)
    return {'ok': False, 'state': st, 'rolled_back': True, 'state_after_rollback': model_state(profile, kind).get('state')}


def fresh_recheck_manifest(profile, db, man: dict) -> dict:
    """V26.2: КОЖЕН документ маніфесту — свіжа офлайн-переперевірка (оригінальні байти, RTF, реквізити ↔ метадані).
    База лише читається."""
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    from jurimetrics_ai.legal24.recovery import offline_reverify
    items = [i for p in ('train', 'val', 'test') for i in man.get(p) or []]
    dbp = Path(profile) / 'corpus_v22.sqlite3'
    if not items:
        return {'ok': True, 'checked': 0, 'verified': 0, 'not_verified': 0}
    if not dbp.is_file():
        if fixtures_allowed():
            return {'ok': True, 'skipped': True, 'reason': 'тестова фікстура без файлу бази', 'checked': 0}
        return {'ok': False, 'reason': f'немає бази {dbp}', 'checked': 0}
    ids = set()
    for j in range(0, len(items), 500):
        part = [str(i['doc_id']) for i in items[j:j + 500]]
        ids |= {r['id'] for r in db.rows(f"SELECT id FROM decisions WHERE doc_id IN ({','.join('?' * len(part))})", part)}
    out = Path(profile) / 'v26_run' / ('promote_recheck_' + time.strftime('%Y%m%d_%H%M%S'))
    fr = offline_reverify(dbp, out, recheck_all=True, only_ids=ids)
    per = fr.get('per_doc') or {}
    good = sum(1 for v in per.values() if v[1] == 'verified')
    bad = len(items) - good
    return {'ok': bad == 0, 'checked': len(items), 'verified': good, 'not_verified': bad,
            'reason': None if bad == 0 else f'{bad} із {len(items)} документів не підтверджено зараз (див. {out})'}


def promote(profile, kind: str, model_id: str, db, *, confirm: bool = False) -> dict:
    """Зробити кандидата активним: лише за ``confirm=True`` (явна команда користувача). Див. опис модуля."""
    from jurimetrics_ai.legal24 import realcheck as RC
    mod = _mod(kind)
    root = mod.models_root(profile)
    res = {'kind': kind, 'model_id': model_id, 'promoted': False}
    fc = check_files(profile, kind, model_id)
    res['integrity'] = {k: fc.get(k) for k in ('ok', 'problems', 'weights_sha256')}
    if not fc.get('ok'):
        return dict(res, reason='перевірка цілісності не пройдена: ' + '; '.join(fc['problems']))
    meta = fc['meta']
    caps = meta.get('capabilities') or {}
    passed = meta.get('status') == 'active' and bool(caps.get('classify') or caps.get('search') or
                                                       (meta.get('decision') or {}).get('activate') or kind == 'factlaw')
    if not passed:
        return dict(res, reason='модель не пройшла критерії активації (meta) — підвищення неможливе')
    cur = active_id(profile, kind)
    if cur == model_id:
        # V27.0.1: повторний виклик для вже активної моделі — успіх без змін (ідемпотентність), а не помилка.
        # Цілісність файлів перевірено вище; запис перевірки вибірки показується як є (його створює аудит).
        v = verification_of(profile, kind, model_id)
        return dict(res, already_active=True, ok=True, reason='модель уже активна — змін не потрібно',
                    verification='not_audited' if not v else ('fully_verified' if v.get('fully_verified') else 'not_fully_verified'))
    if db is None:                     # V27.0.1-hf1: без бази корпусу перевірити вибірку неможливо — не підвищуємо
        return dict(res, precondition_not_met=True,
                    reason='немає бази корпусу (corpus_v22.sqlite3) — сувору перевірку навчальної вибірки виконати неможливо; '
                           'модель НЕ підвищено')
    man = json.loads((root / model_id / 'dataset_manifest.json').read_text(encoding='utf-8'))
    n_items = sum(len(man.get(p) or []) for p in ('train', 'val', 'test'))
    vt = RC.verify_training(profile, db, kind, model_id, sample_leak=max(n_items, 1))
    res['training_check'] = {k: vt.get(k) for k in ('ok', 'problems', 'provenance', 'labels_and_leakage', 'weights_sha256_ok')}
    if not vt.get('ok'):
        return dict(res, reason='сувора перевірка навчальної вибірки не пройдена: ' + '; '.join(vt.get('problems') or []))
    fr = fresh_recheck_manifest(profile, db, man)
    res['fresh_recheck'] = {k: fr.get(k) for k in ('checked', 'verified', 'not_verified', 'skipped', 'reason')}
    if not fr.get('ok'):
        return dict(res, reason='свіжа офлайн-переперевірка документів маніфесту не пройдена: ' + str(fr.get('reason')))
    if not confirm:
        return dict(res, reason='потрібне явне підтвердження (--confirm)', ready=True)
    if cur:
        a_prev = archive_model(profile, kind, cur)
        res['archived_previous'] = a_prev
        if not a_prev.get('ok'):
            return dict(res, reason='архівація поточної активної моделі не вдалася — підвищення заборонене: '
                                    + str(a_prev.get('reason')))
    a_new = archive_model(profile, kind, model_id)
    res['archived_candidate'] = a_new
    if not a_new.get('ok'):
        return dict(res, reason='архівація кандидата не вдалася — підвищення заборонене: ' + str(a_new.get('reason')))
    # повторна перевірка SHA безпосередньо перед записом (файли могли змінитися під час перевірок)
    fc2 = check_files(profile, kind, model_id)
    if not fc2.get('ok') or fc2.get('weights_sha256') != fc.get('weights_sha256'):
        return dict(res, reason='файли кандидата змінилися під час перевірки — підвищення скасовано')
    act = root / 'active.json'
    prev_bytes = act.read_bytes() if act.is_file() else None
    mtxt = (root / model_id / 'meta.json').read_text(encoding='utf-8')
    new = {'model_id': model_id, 'meta_sha256': hashlib.sha256(mtxt.encode('utf-8')).hexdigest(),
           'activated_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'promoted_from_candidate': True, 'previous': cur,
           'weights_sha256': fc2.get('weights_sha256')}
    _push_history(root, {'at': new['activated_at'], 'action': 'promote', 'from': cur, 'to': model_id,
                         'previous_active_json': prev_bytes.decode('utf-8') if prev_bytes else None})
    # V27: verified-only вимагає ПОЗИТИВНОГО запису перевірки — фіксуємо результат щойно пройдених перевірок
    record_verification(profile, kind, model_id, {
        'fully_verified': True, 'failed_checks': [], 'not_confirmed_docs': 0, 'source': 'promote (усі перевірки пройдено)',
        'fresh_recheck': res.get('fresh_recheck'), 'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    chk = _activate_checked(profile, kind, json.dumps(new, ensure_ascii=False, indent=1).encode('utf-8'), prev_bytes, model_id)
    if not chk['ok']:
        _push_history(root, {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'action': 'auto_rollback', 'from': model_id, 'to': cur})
        return dict(res, reason='після запису active.json модель не завантажилась (' + str(chk['state'].get('reason'))
                                + ') — виконано відкат до попередньої', rolled_back=True,
                    state_after_rollback=chk.get('state_after_rollback'))
    return dict(res, promoted=True, previous=cur, state=chk['state'].get('state'))


def rollback(profile, kind: str, *, confirm: bool = False) -> dict:
    """Повернути попередню активну модель (останній запис promote у active_history.jsonl)."""
    mod = _mod(kind)
    root = mod.models_root(profile)
    hist = [h for h in _history(root) if h.get('action') == 'promote']
    res = {'kind': kind, 'rolled_back': False}
    if not hist:
        return dict(res, reason='історії підвищень немає — відкочувати нічого')
    last = hist[-1]
    if active_id(profile, kind) != last.get('to'):
        return dict(res, reason=f'поточна активна модель ({active_id(profile, kind)}) не та, що була підвищена останньою '
                                f'({last.get("to")}) — автоматичний відкат небезпечний')
    if not confirm:
        return dict(res, reason='потрібне явне підтвердження (--confirm)', target=last.get('from'))
    act = root / 'active.json'
    cur_bytes = act.read_bytes() if act.is_file() else None
    prev = last.get('previous_active_json')
    chk = _activate_checked(profile, kind, prev.encode('utf-8') if prev else None, cur_bytes,
                            last.get('from') if prev else None) if prev else {'ok': True, 'state': {}}
    if prev is None:
        act.unlink(missing_ok=True)
        _clear_cache(mod)
    if not chk['ok']:
        return dict(res, reason='попередня модель не завантажується — відкат скасовано, активна лишилася без змін',
                    state=chk['state'])
    _push_history(root, {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'action': 'rollback', 'from': last.get('to'),
                         'to': last.get('from')})
    return dict(res, rolled_back=True, active=last.get('from'))


def record_verification(profile, kind: str, model_id: str, result: dict) -> dict:
    """Записати результат аудиту вибірки. ``fully_verified`` = True лише якщо жодна критична перевірка не впала."""
    root = _mod(kind).models_root(profile)
    p = root / 'verification.json'
    try:
        cur = json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
    except ValueError:
        cur = {}
    entry = {'model_id': model_id, 'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
             'fully_verified': bool(result.get('fully_verified')), 'failed_checks': result.get('failed_checks') or [],
             'not_confirmed_docs': result.get('not_confirmed_docs'), 'report': result.get('report')}
    cur[model_id] = entry
    _atomic_write_json(p, cur)
    return entry


def verification_of(profile, kind: str, model_id: str | None) -> dict | None:
    if not model_id:
        return None
    p = _mod(kind).models_root(profile) / 'verification.json'
    try:
        return (json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}).get(model_id)
    except (OSError, ValueError):
        return None
