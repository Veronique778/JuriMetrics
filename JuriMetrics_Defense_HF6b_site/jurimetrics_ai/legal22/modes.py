"""JuriMetrics 22.0 — режими роботи й чесний стан модулів.

  Lightweight — CPU, базовий локальний аналіз: правила + онтологія + FTS5/BM25 + TF-IDF + статистика (завжди доступний).
  Advanced    — додатково локальна семантична модель (multilingual embeddings), ЯКЩО її реально встановлено разом із
                файлами моделі. Без неї режим недоступний і програма прямо про це повідомляє (без підміни назвою).
  Research    — повний аналіз із поясненнями: суперечливі пари, JUI, бутстреп-інтервали, пояснення кожного компонента S.

Перевірка встановлених пакетів — через importlib.util.find_spec (без імпорту важких бібліотек). Жодних мережевих звернень.
"""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

MODES = {'lightweight': 'Lightweight — базовий локальний аналіз (CPU)', 'advanced': 'Advanced — локальна семантична модель',
         'research': 'Research — повний аналіз із поясненнями'}


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def modules_status(profile_dir=None) -> list[dict]:
    from .schema import fts5_available
    models_dir = Path(profile_dir) / 'models' if profile_dir else None
    local_models = []
    if models_dir and models_dir.is_dir():
        local_models = [p.name for p in models_dir.iterdir() if p.is_dir() and any(p.glob('*.onnx')) or (p / 'config.json').is_file()]
    st = [
        {'key': 'rules', 'name': 'Правиловий рушій тверджень (Legal Fact Understanding Engine)', 'kind': 'правила + онтологія',
         'active': True, 'note': 'не нейромережа; евристична впевненість правил'},
        {'key': 'categories', 'name': 'Модульні класифікатори категорій (5 видів судочинства)', 'kind': 'правила', 'active': True},
        {'key': 'fts5', 'name': 'Повнотекстовий індекс SQLite FTS5 (BM25)', 'kind': 'information retrieval',
         'active': fts5_available(), 'note': f'SQLite {sqlite3.sqlite_version}'},
        {'key': 'tfidf', 'name': 'TF-IDF мотивувальних частин (компонент R)', 'kind': 'статистичний IR', 'active': True,
         'note': 'не нейромережа'},
        {'key': 'stats', 'name': 'Статистичний модуль (χ², V Крамера, Вілсон, бутстреп, Холм)', 'kind': 'статистика', 'active': True},
        {'key': 'openpyxl', 'name': 'Експорт Excel (openpyxl)', 'kind': 'експорт', 'active': _has('openpyxl'),
         'note': '' if _has('openpyxl') else 'не встановлено — доступний CSV'},
        {'key': 'pyarrow', 'name': 'Експорт Parquet (pyarrow)', 'kind': 'експорт', 'active': _has('pyarrow'),
         'note': '' if _has('pyarrow') else 'не встановлено (необов’язково)'},
        {'key': 'pypdf', 'name': 'Читання PDF (pypdf)', 'kind': 'імпорт', 'active': _has('pypdf')},
        {'key': 'docx', 'name': 'Читання DOCX (python-docx / вбудований розбір)', 'kind': 'імпорт', 'active': True},
        {'key': 'numpy', 'name': 'NumPy', 'kind': 'обчислення', 'active': _has('numpy'), 'note': 'не обов’язковий'},
        {'key': 'embeddings', 'name': 'Локальна семантична модель (sentence-transformers / ONNX)', 'kind': 'нейромережа (стороння, локальна)',
         'active': (_has('sentence_transformers') or _has('onnxruntime')) and bool(local_models),
         'note': ('моделі: ' + ', '.join(local_models)) if local_models else
         'не встановлено: потрібні пакет sentence-transformers або onnxruntime ТА файли моделі в профілі (models/). Режим Advanced '
         'недоступний — використовується Lightweight.'},
        {'key': 'ocr', 'name': 'OCR сканованих PDF (Tesseract)', 'kind': 'імпорт', 'active': _has('pytesseract'),
         'note': '' if _has('pytesseract') else 'не встановлено'},
    ]
    try:      # v23.1: власна нейромережа, навчена на реальних рішеннях ЄДРСР з офіційними категоріями
        from jurimetrics_ai.legal23.neural23 import status as _neural_status
        ns = _neural_status(profile_dir)
        st.append({'key': 'jm_neural', 'name': 'Власна нейромережа JM-Neural (навчена на реальних рішеннях ЄДРСР)',
                   'kind': 'нейромережа (власна, з нуля)', 'active': bool(ns.get('active')), 'note': ns.get('note', '')})
    except Exception as exc:  # noqa: BLE001
        st.append({'key': 'jm_neural', 'name': 'Власна нейромережа JM-Neural', 'kind': 'нейромережа (власна, з нуля)',
                   'active': False, 'note': f'стан невідомий: {exc}'})
    try:      # V26.2: чиста модель категорії (гібрид LR ⊕ TextCNN), підвищена лише командою promote після перевірок
        from ..legal26.deep_kinds import KINDS as _DK
        ds = _DK['deep_category'].status(profile_dir)
        st.append({'key': 'jm_deep_category', 'name': 'JM-Category (чиста): категорія справи за текстом — LR ⊕ TextCNN',
                   'kind': 'нейромережа + статистична модель (власні, з нуля)', 'active': bool(ds.get('active')),
                   'note': ds.get('note', '')})
    except Exception as exc:  # noqa: BLE001
        st.append({'key': 'jm_deep_category', 'name': 'JM-Category (чиста)', 'kind': 'нейромережа + статистична модель',
                   'active': False, 'note': f'стан невідомий: {exc}'})
    try:
        from ..legal23.factlaw import status as _fls
        fs = _fls(profile_dir)
        st.append({'key': 'jm_factlaw', 'name': 'Нейромережа JM-FactLaw: обставини → стаття (навчена на реальних вироках і постановах)',
                   'kind': 'нейромережа (власна, з нуля)', 'active': bool(fs.get('active')), 'note': fs.get('note', '')})
    except Exception as exc:  # noqa: BLE001
        st.append({'key': 'jm_factlaw', 'name': 'Нейромережа JM-FactLaw', 'kind': 'нейромережа (власна, з нуля)', 'active': False,
                   'note': f'стан невідомий: {exc}'})
    return st


def available_modes(profile_dir=None) -> dict:
    st = {m['key']: m for m in modules_status(profile_dir)}
    adv = st['embeddings']['active']
    return {'lightweight': {'available': True, 'label': MODES['lightweight']},
            'advanced': {'available': adv, 'label': MODES['advanced'],
                         'reason': '' if adv else st['embeddings']['note']},
            'research': {'available': True, 'label': MODES['research'],
                         'note': 'повільніший: суперечливі пари, бутстреп, пояснення всіх компонентів'}}


def resolve_mode(requested: str, profile_dir=None) -> tuple[str, str]:
    av = available_modes(profile_dir)
    if requested in av and av[requested]['available']:
        return requested, ''
    return 'lightweight', f'Режим «{requested}» недоступний: {av.get(requested, {}).get("reason", "невідомий режим")}'


def environment() -> dict:
    return {'python': sys.version.split()[0], 'platform': sys.platform, 'sqlite': sqlite3.sqlite_version}
