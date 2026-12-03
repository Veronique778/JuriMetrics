"""V24.1: точний стан моделі ШІ. «AI active» показується лише якщо ваги завантажено І пробний inference фактично виконано.

Стани:  not_trained — жодної навченої версії;   missing — active.json посилається на відсутню теку / ваги;
        rejected — версії є, але жодна не пройшла критерії (або створена до політики «лише офіційні повні тексти»);
        corrupted — meta.json змінено після активації, хеш ваг не збігається, ваги не завантажуються;
        active — модель завантажено й тестовий виклик повернув коректний розподіл імовірностей.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

LABELS = {'not_trained': 'модель не навчена', 'missing': 'модель відсутня', 'rejected': 'модель не пройшла критерії',
          'corrupted': 'модель пошкоджена', 'active': 'модель активна — inference виконано'}
_PROBE = 'водій відмовився від проходження огляду на стан сп\'яніння, складено протокол'


def _module(kind: str):
    from jurimetrics_ai.legal23 import factlaw, neural23
    if kind.startswith('deep_'):
        from jurimetrics_ai.legal26.deep_kinds import KINDS
        return KINDS[kind]
    if kind == 'semantic':
        from jurimetrics_ai.legal26 import semantic
        return semantic
    return {'neural': neural23, 'factlaw': factlaw}[kind]


def model_state(profile_dir, kind: str) -> dict:
    mod = _module(kind)
    root = mod.models_root(profile_dir) if profile_dir else None
    versions = [d for d in root.iterdir() if d.is_dir()] if root and root.is_dir() else []
    act = root / 'active.json' if root else None
    out = {'kind': kind, 'versions': len(versions)}
    if not act or not act.is_file():
        st = 'rejected' if versions else 'not_trained'
        return dict(out, state=st, label=LABELS[st], reason=('навчені версії не пройшли критерії увімкнення' if versions
                                                            else 'навчання не виконувалось'))
    try:
        a = json.loads(act.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        return dict(out, state='corrupted', label=LABELS['corrupted'], reason=f'active.json не читається: {e}')
    from jurimetrics_ai.legal23.neural23 import _safe_child
    d = _safe_child(root, str(a.get('model_id', '')))
    if d is None or not (d / 'meta.json').is_file() or not (d / 'weights.bin').is_file():
        return dict(out, state='missing', label=LABELS['missing'], reason=f'немає файлів моделі {a.get("model_id")}')
    mtxt = (d / 'meta.json').read_text(encoding='utf-8')
    if hashlib.sha256(mtxt.encode('utf-8')).hexdigest() != a.get('meta_sha256'):
        return dict(out, state='corrupted', label=LABELS['corrupted'], reason='meta.json змінено після увімкнення')
    meta = json.loads(mtxt)
    if hashlib.sha256((d / 'weights.bin').read_bytes()).hexdigest() != meta.get('weights_sha256'):
        return dict(out, state='corrupted', label=LABELS['corrupted'], reason='SHA-256 ваг не збігається')
    import inspect as _insp
    _kw = {'allow_unverified': True} if 'allow_unverified' in _insp.signature(mod.status).parameters else {}
    st = mod.status(profile_dir, **_kw)      # стан самої моделі; заборону verified-only показано окремо нижче
    if not (st.get('active') or st.get('classify_active')):
        return dict(out, state='rejected', label=LABELS['rejected'], model_id=meta.get('model_id'),
                    reason=st.get('note') or 'не відповідає політиці (немає source_policy / синтетика / статус не active)')
    try:
        mod._CACHE.clear()
        t = time.perf_counter()
        r = mod.predict(profile_dir, _PROBE, **_kw)
        ms = round((time.perf_counter() - t) * 1000, 1)
    except Exception as e:  # noqa: BLE001
        return dict(out, state='corrupted', label=LABELS['corrupted'], reason=f'inference завершився помилкою: {e}')
    cands = (r or {}).get('candidates') or []
    ok = bool(cands) and all(math.isfinite(float(c.get('p', 0))) for c in cands)
    if not ok:
        return dict(out, state='corrupted', label=LABELS['corrupted'], reason='тестовий inference не повернув імовірностей')
    ver = None
    try:
        from jurimetrics_ai.legal24.model_registry import verification_of
        ver = verification_of(profile_dir, kind, meta.get('model_id'))
    except Exception:  # noqa: BLE001
        ver = None
    vstate = 'not_audited' if not ver else ('fully_verified' if ver.get('fully_verified') else 'not_fully_verified')
    label = LABELS['active'] + {
        'fully_verified': '',
        'not_fully_verified': '; навчальна вибірка НЕ повністю підтверджена аудитом — у режимі verified-only НЕ '
                              'використовується (збережено для порівняння)',
        # V27: без позитивного запису перевірки модель у режимі verified-only не використовується
        'not_audited': '; аудиту навчальної вибірки ще не було — у режимі verified-only НЕ використовується до аудиту '
                       '(v26_models.py audit)'}[vstate]
    return dict(out, state='active', label=label, model_id=meta.get('model_id'), probe_ms=ms,
                weights_sha256=meta.get('weights_sha256'),
                n_docs=(meta.get('data') or {}).get('n_docs'), classes=len(meta.get('classes') or []),
                verification=vstate, verification_details=ver, used_in_verified_only=vstate == 'fully_verified')


def all_states(profile_dir) -> dict:
    return {k: model_state(profile_dir, k) for k in ('neural', 'factlaw', 'deep_category', 'deep_norm', 'semantic')}
