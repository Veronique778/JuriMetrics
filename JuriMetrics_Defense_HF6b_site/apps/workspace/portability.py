"""Private per-account history import, compatible with export_history format.

This is *not* automatic synchronization between Windows and Android.
No trust in exported user IDs, computed fingerprints, dates or display titles.
"""
from __future__ import annotations

import hashlib
import json

from django.db import transaction

from .models import SavedActivity
from .services import ALLOWED_FIELDS, MAX_ITEMS_PER_USER, sanitize_params

MAX_UPLOAD_BYTES = 512 * 1024
MAX_IMPORT_ROWS = 250


class ImportValidationError(ValueError):
    pass


def prepare_history_import(payload: bytes) -> list[dict]:
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ImportValidationError('JSON більший за 512 КБ.')
    try:
        source = json.loads(payload.decode('utf-8-sig'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImportValidationError('Файл має бути коректним UTF-8 JSON.') from exc
    if not isinstance(source, dict) or source.get('format') != 'jurimetrics-personal-history-1':
        raise ImportValidationError('Невідомий формат історії.')
    items = source.get('items')
    if not isinstance(items, list) or len(items) > MAX_IMPORT_ROWS:
        raise ImportValidationError(f'За один раз можна імпортувати до {MAX_IMPORT_ROWS} записів.')
    prepared = {}
    for row in items:
        if not isinstance(row, dict):
            raise ImportValidationError('Некоректний запис історії.')
        kind = row.get('kind')
        raw = row.get('parameters')
        if kind not in ALLOWED_FIELDS or not isinstance(raw, dict) or len(raw) > 30:
            raise ImportValidationError('Невідома категорія або структура параметрів.')
        if any(not isinstance(k, str) or not isinstance(v, (str, int, float, bool)) for k, v in raw.items()):
            raise ImportValidationError('Непідтримуваний тип параметра.')
        params = sanitize_params(kind, raw)
        if not params:
            raise ImportValidationError('Порожні параметри запиту.')
        query = next((params.get(k) for k in ('q', 'narrative', 'text', 'article', 'case_number', 'cohort') if params.get(k)), 'Дослідження')
        title = ' '.join(query.split())[:160]
        key = hashlib.sha256(json.dumps(params, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
        count = row.get('result_count')
        if count is not None and (type(count) is not int or not 0 <= count <= 1_000_000):
            raise ImportValidationError('Некоректна кількість результатів.')
        if not isinstance(row.get('favorite', False), bool):
            raise ImportValidationError('Некоректне значення обраного.')
        prepared[(kind, key)] = {
            'kind': kind, 'fingerprint': key, 'title': title,
            'query': query[:5000], 'parameters': params,
            'result_count': count, 'favorite': row.get('favorite', False),
        }
    return list(prepared.values())


def import_history_for_user(user, prepared: list[dict]) -> tuple[int, int]:
    """Atomic, idempotent and scoped to the logged-in user.

    Reject capacity overflow instead of silently deleting existing history.
    """
    with transaction.atomic():
        existing = set(SavedActivity.objects.filter(user=user).values_list('kind', 'fingerprint'))
        unseen = [p for p in prepared if (p['kind'], p['fingerprint']) not in existing]
        current = SavedActivity.objects.filter(user=user).count()
        if current + len(unseen) > MAX_ITEMS_PER_USER:
            raise ImportValidationError('Недостатньо місця в історії. Експортуйте або очистіть непотрібні записи перед імпортом.')
        for p in prepared:
            SavedActivity.objects.get_or_create(
                user=user, kind=p['kind'], fingerprint=p['fingerprint'], defaults={
                    'title': p['title'], 'query': p['query'],
                    'parameters': p['parameters'], 'result_count': p['result_count'],
                    'favorite': p['favorite'],
                },
            )
        return len(unseen), len(prepared) - len(unseen)
