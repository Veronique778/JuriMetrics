"""Opt-in online refresh of *official metadata*, not a live full-text EDRSR API.

The official DSA dataset is republished daily.  No background process starts
from this module; the desktop app explicitly enables and schedules it.

A durable state file prevents downloading a ~300 MB archive on every startup.
All trusted importing remains in the existing provenance-aware connector.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .connector import discover, download, import_official, resolve_filters, source
from .provenance import is_official_archive_url

CHECK_INTERVAL_S = 6 * 3600         # check passport at most every six hours automatically
REVALIDATE_S = 21 * 3600           # also recheck contents if the URL did not change
FAIL_RETRY_S = 3600
STALE_AFTER_S = 48 * 3600          # DSA republishes daily; two days without confirmation = data may be outdated
STATE_FILE = 'online_edrsr_2026_state.json'


def _iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _state_path(download_dir):
    return Path(download_dir) / STATE_FILE


def read_state(download_dir) -> dict:
    try:
        data = json.loads(_state_path(download_dir).read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _save(download_dir, state: dict):
    p = _state_path(download_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def _signature(filters, keep_raw):
    return json.dumps({'filters': filters or {}, 'keep_raw': bool(keep_raw)}, sort_keys=True, ensure_ascii=False)


def _parse_ts(value):
    try:
        d = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.astimezone()


def freshness(*stamps, now: datetime | None = None) -> dict:
    """Newest of the given ISO timestamps (import or confirmation that the official archive is unchanged).

    Фінальний аудит 2026-11-09 (D3): вік офіційних даних показується явно, щоб застарілі дані не виглядали актуальними."""
    parsed = [d for d in (_parse_ts(x) for x in stamps if x) if d is not None]
    if not parsed:
        return {'known': False, 'stale': True, 'text': '', 'age_days': None}
    newest = max(parsed)
    cur = now or datetime.now(timezone.utc)
    age = max(0.0, (cur - newest).total_seconds())
    return {'known': True, 'stale': age > STALE_AFTER_S, 'text': newest.strftime('%Y-%m-%d %H:%M'),
            'age_days': round(age / 86400, 1), 'at': newest.isoformat(timespec='seconds')}


def status_text(state: dict, *, now: datetime | None = None) -> str:
    """Status line for the sources page. Never hides the date of the last successful update behind an error."""
    if not state:
        return 'Онлайн-перевірок ще не було; офіційні дані ще не оновлювались онлайн.'
    fr = freshness(state.get('last_import_at'), state.get('last_confirmed_at'), now=now)
    parts = ['Остання перевірка: ' + str(state.get('last_check_at') or '—'),
             'останній успішний імпорт: ' + str(state.get('last_import_at') or 'ще не було')]
    if fr['known']:
        parts.append('дані підтверджено актуальними станом на ' + fr['text'])
    if state.get('last_error'):
        parts.append('помилка останньої перевірки: ' + str(state['last_error']))
    out = '; '.join(parts) + '.'
    if fr['known'] and fr['stale']:
        out += (f' Увага: офіційні метадані могли застаріти — понад {fr["age_days"]:g} дн. без успішного оновлення; '
                'рішення, опубліковані пізніше, у базі відсутні.')
    elif not fr['known']:
        out += ' Офіційні дані онлайн ще не імпортовано.'
    return out


def _mark_confirmed(corpus, state: dict, url: str):
    state['last_confirmed_at'] = _iso()
    try:
        from .diagnostics import _meta_set
        _meta_set(corpus.db, 'official_last_confirmed', {'at': state['last_confirmed_at'], 'source_url': url})
    except Exception:  # noqa: BLE001 — службова позначка не повинна зривати синхронізацію
        pass


def check_due(state: dict, *, at: float | None = None) -> bool:
    """A failed source may be retried hourly; successful checks at most every 6h."""
    now = time.time() if at is None else float(at)
    last = float(state.get('last_attempt_epoch') or 0)
    gap = FAIL_RETRY_S if state.get('last_error') else CHECK_INTERVAL_S
    return not last or now - last >= gap


def sync_daily(corpus, download_dir, *, source_key='dsa_2026', filters=None, keep_raw=False,
               force_check=False, opener=None, progress=None, cancel=None, clock=None) -> dict:
    """Check DSA's current link and import only new/old-enough archive content.

    The result never claims a real-time stream or full texts. A source outage
    preserves existing documents, reports an error, and is retried later.
    """
    if source_key != 'dsa_2026':
        return {'ok': False, 'status': 'error', 'error': 'Підтримується лише відкритий набір ДСА за 2026 рік.'}
    download_dir = Path(download_dir)
    state = read_state(download_dir)
    current = time.time() if clock is None else float(clock())
    if not force_check and not check_due(state, at=current):
        return {'ok': True, 'status': 'not_due', 'state': state}
    if cancel and cancel():
        return {'ok': False, 'status': 'cancelled', 'error': 'Синхронізацію скасовано.'}

    def fail(stage, message):
        state.update(last_attempt_epoch=current, last_check_at=_iso(), last_error=str(message))
        _save(download_dir, state)
        return {'ok': False, 'status': 'error', 'stage': stage, 'error': str(message), 'state': state,
                'source_page': source(source_key)['page']}

    try:
        discovery = discover(source_key, opener=opener)
        archives = [r for r in discovery.get('resources', [])
                    if r.get('kind') == 'archive' and (r.get('year') == 2026 or r.get('name', '').endswith('2026.zip'))]
        if not discovery.get('ok') or not archives:
            return fail('discover', discovery.get('error') or 'Не знайдено офіційний архів за 2026 рік.')
        url = archives[0]['url']
        if not is_official_archive_url(url):
            return fail('discover', 'Паспорт ДСА повернув адресу, яка не пройшла перевірку офіційного джерела.')
        signature = _signature(filters, keep_raw)
        last_import = float(state.get('last_import_epoch') or 0)
        same = url == state.get('last_url') and signature == state.get('last_signature')
        # The DSA link normally changes with the daily publication. If it doesn't,
        # re-download once per ~day to detect changed bytes at an unchanged URL.
        if same and current - last_import < REVALIDATE_S:
            state.update(last_attempt_epoch=current, last_check_at=_iso(), last_error='', status='up_to_date')
            _mark_confirmed(corpus, state, url)
            _save(download_dir, state)
            return {'ok': True, 'status': 'up_to_date', 'source_url': url, 'state': state,
                    'note': 'Нової публікації не виявлено; база залишена без змін.'}
        if progress:
            progress({'stage': 'online_discover', 'url': url})
        if cancel and cancel():
            return {'ok': False, 'status': 'cancelled', 'error': 'Синхронізацію скасовано.'}
        fetched = download(url, download_dir, opener=opener, progress=progress, cancel=cancel)
        if not fetched.get('ok'):
            return fail('download', fetched.get('error') or 'Не вдалося завантажити архів.')
        if cancel and cancel():
            return {'ok': False, 'status': 'cancelled', 'archive': fetched['path']}
        if fetched['sha256'] == state.get('last_sha256') and signature == state.get('last_signature'):
            state.update(last_attempt_epoch=current, last_check_at=_iso(), last_error='', status='up_to_date',
                         last_import_epoch=current, last_url=url)
            _mark_confirmed(corpus, state, url)
            _save(download_dir, state)
            return {'ok': True, 'status': 'up_to_date', 'source_url': url, 'state': state,
                    'note': 'Вміст офіційного архіву не змінився (SHA-256 збігається).'}
        resolved_filters = resolve_filters(fetched['path'], filters)
        result = import_official(corpus, fetched['path'], filters=resolved_filters, source_url=url,
                                 keep_raw=keep_raw, progress=progress, cancel=cancel)
        if not result.get('ok') or result.get('data_level') != 'official_metadata':
            return fail('import', result.get('error') or 'Імпорт не завершено або походження не підтверджене.')
        state.update(last_attempt_epoch=current, last_check_at=_iso(), last_error='', status='updated',
                     last_url=url, last_sha256=fetched['sha256'], last_import_epoch=current,
                     last_import_at=_iso(), last_signature=signature,
                     added=result.get('counts', {}).get('added', 0), updated=result.get('counts', {}).get('updated', 0))
        _mark_confirmed(corpus, state, url)
        _save(download_dir, state)
        result.update(ok=True, status='updated', stage='complete', state=state, archive_sha256=fetched['sha256'],
                      source_url=url, source_page=source(source_key)['page'])
        return result
    except Exception as exc:  # noqa: BLE001
        # Фінальний аудит 2026-11-09 (D2): раніше перехоплювались лише OSError/ValueError. IncompleteRead, sqlite3.Error,
        # BadZipFile тощо виходили назовні без запису стану, check_due() лишався True, і 15-хвилинний таймер GUI
        # знову й знову запускав завантаження великого архіву. Тепер будь-яка помилка фіксується й діє пауза FAIL_RETRY_S.
        return fail('sync', f'{type(exc).__name__}: {exc}')
