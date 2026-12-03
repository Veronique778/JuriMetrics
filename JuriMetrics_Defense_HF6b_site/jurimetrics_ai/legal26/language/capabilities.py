"""JM-Language: єдиний інтерфейс мовних можливостей з ЧЕСНИМ типом кожної.

Можливість → чим виконується зараз → що потрібно, щоб її виконувала навчена модель.
  токенізація UK/RU          — власний BPE, навчений на корпусі (статистичний, без розмітки)
  контекстні представлення   — JM-Encoder, самокероване навчання (MLM) на офіційних текстах — якщо модель навчено
  намір                      — система правил (парсер запиту analyst22); голова енкодера — після експертної розмітки
  юридичні сутності          — система правил (дати, суми, статті, кодекси, учасники, суди)
  заперечення                — система правил (cognitive.negations)
  ролі учасників             — система правил (словник процесуальних ролей + frames)
  часові / причинні зв'язки  — система правил (маркери «після», «внаслідок», дати)
  зв'язок повідомлень діалогу — система правил (JM-Memory: уточнення попереднього запиту)
  відсутня інформація        — система правил (склад: frames.missing + обов'язкові дані для наміру)
  уточнювальні запитання     — шаблони з відсутньої інформації (не генеративна модель)
Голови енкодера для намірів / сутностей / заперечень / ролей НЕ навчаються, доки немає перевіреної експертної розмітки
(legal26.annotation.READINESS); метрик для них — «Немає даних». Псевдорозмітка не видається за експертну.
"""
from __future__ import annotations

import re
from pathlib import Path

RULES, STAT, NEURAL, NONE = 'система правил', 'статистичний алгоритм (навчений без розмітки)', 'нейромережа (самокерована)', 'немає'

_DATE = re.compile(r'\b(\d{1,2})[./](\d{1,2})[./](\d{2,4})\b|\b\d{1,2}\s+(?:січня|лютого|березня|квітня|травня|червня|липня|'
                   r'серпня|вересня|жовтня|листопада|грудня)(?:\s+\d{4})?(?:\s*р(?:оку|\.)?)?', re.I)
_MONEY = re.compile(r'\b\d[\d\s]*(?:[.,]\d+)?\s*(?:грн|гривень|гривні|грн\.|USD|доларів|євро|EUR)\b', re.I)
_ART = re.compile(r'\b(?:ч\.\s*\d+\s*)?ст(?:атт\w*|\.)\s*\d{1,3}(?:-\d{1,2})?\s*(?:КК|КУпАП|ЦК|ЦПК|КПК|КЗпП|СК|КАС|ГК)?(?:\s*України)?', re.I)
_CODE = re.compile(r'\b(?:КК|КУпАП|ЦК|ЦПК|КПК|КЗпП|СК|КАС|ГК|ЖК|ЗК|ПК)(?:\s*України)?\b')
_COURT = re.compile(r'\b[А-ЯІЇЄҐ][\w\'’-]+\s+(?:районний|міськрайонний|міський|окружний|апеляційний|господарський)\s+суд\w*', re.U)
_ROLE = re.compile(r'\b(потерпіл\w+|обвинувачен\w+|підозрюван\w+|свід\w+|позивач\w*|відповідач\w*|роботодав\w+|працівни\w+|'
                   r'орендодав\w+|орендар\w*|продав\w+|покуп\w+|позичальни\w+|кредитор\w*|боржни\w+|спадкоєм\w+|водій\w*|'
                   r'поліцейськ\w+|працівни\w+\s+поліції|сусід\w*|дружин\w+|чолов\w+|дитин\w+|батьк\w+|матір\w*|банк\w*)', re.I)
_TEMPORAL = re.compile(r'\b(після\s+того\s+як|після|до\s+того\s+як|перед\s+тим\s+як|потім|згодом|одразу|наступного\s+дня|'
                       r'через\s+\d+\s+(?:днів|дні|місяц\w+|рок\w+)|протягом|у\s+\d{4}\s+році|минулого\s+(?:тижня|місяця|року))\b', re.I)
_CAUSAL = re.compile(r'\b(внаслідок|через\s+що|через\s+те\s+що|тому\s+що|оскільки|що\s+призвело\s+до|у\s+результаті|в\s+результаті|'
                     r'спричинив\w*|завда\w+\s+шкод\w+)\b', re.I)
REQUIRED = {   # для якого наміру які дані зазвичай потрібні (довідник системи правил)
    'qualify': ['що саме сталося (дії)', 'наслідки / шкода', 'форма вини'],
    'outcome': ['вид справи', 'вимоги сторони', 'наявні докази'],
    'procedure': ['стадія справи', 'документи, що вже є'],
    'deadline': ['дата події / рішення', 'вид рішення'],
}


def entities(text: str) -> dict:
    t = text or ''
    return {'dates': [m.group(0) for m in _DATE.finditer(t)][:10], 'money': [m.group(0).strip() for m in _MONEY.finditer(t)][:10],
            'article_refs': [m.group(0).strip() for m in _ART.finditer(t)][:10],
            'codes': sorted({m.group(0) for m in _CODE.finditer(t)}), 'courts': [m.group(0) for m in _COURT.finditer(t)][:5]}


def roles(text: str) -> list[str]:
    out = []
    for m in _ROLE.finditer(text or ''):
        w = m.group(1).lower()
        if w not in out:
            out.append(w)
    return out[:12]


def relations(text: str) -> dict:
    t = text or ''
    return {'temporal_markers': [m.group(0) for m in _TEMPORAL.finditer(t)][:10],
            'causal_markers': [m.group(0) for m in _CAUSAL.finditer(t)][:10]}


def missing_and_questions(text: str, intent: str | None) -> dict:
    from jurimetrics_ai.legal23 import frames
    f = frames.analyze(text)
    miss = list(f.missing) if f else []
    ent = entities(text)
    key = {'qualification': 'qualify', 'qualify': 'qualify', 'outcome': 'outcome', 'search': 'qualify'}.get(intent or '', None)
    for req in REQUIRED.get(key or '', []):
        if req.startswith('дата') and ent['dates']:
            continue
        if req not in miss and len(miss) < 8:
            miss.append(req)
    qs = [f'Уточніть, будь ласка: {m}?' for m in miss[:5]]
    return {'missing': miss, 'clarifying_questions': qs}


def encoder_status(profile_dir) -> dict:
    p = Path(profile_dir or '.') / 'models' / 'jm_language26'
    enc = p / 'encoder.pt'
    if not enc.is_file():
        return {'trained': False, 'note': 'енкодер JM-Language ще не навчено / не встановлено в профіль'}
    ev = p / 'evaluation.json'
    return {'trained': True, 'path': str(enc), 'evaluation': (ev.read_text(encoding='utf-8')[:2000] if ev.is_file() else None)}


def analyze(text: str, *, intent: str | None = None, previous: str | None = None, profile_dir=None) -> dict:
    """Повний мовний розбір запиту з типом виконавця кожної можливості."""
    from jurimetrics_ai.legal26.cognitive import negations
    from jurimetrics_ai.research.context import _looks_like_refinement
    enc = encoder_status(profile_dir)
    caps = {
        'tokenization': {'by': STAT if enc['trained'] else RULES,
                         'note': 'BPE JM-Language' if enc['trained'] else 'поділ на основи слів (стемер JuriMetrics)'},
        'contextual_representation': {'by': NEURAL if enc['trained'] else NONE, 'note': enc['note'] if not enc['trained'] else 'JM-Encoder (MLM)'},
        'intent': {'by': RULES, 'value': intent, 'trained_head': 'немає даних (потрібна експертна розмітка)'},
        'legal_entities': {'by': RULES, 'value': entities(text)},
        'negations': {'by': RULES, 'value': negations(text)},
        'participant_roles': {'by': RULES, 'value': roles(text)},
        'temporal_causal': {'by': RULES, 'value': relations(text)},
        'dialogue_link': {'by': RULES, 'value': {'refinement_of_previous': bool(previous) and _looks_like_refinement(text)}},
    }
    mq = missing_and_questions(text, intent)
    caps['missing_information'] = {'by': RULES, 'value': mq['missing']}
    caps['clarifying_questions'] = {'by': RULES + ' (шаблони)', 'value': mq['clarifying_questions']}
    return {'capabilities': caps, 'encoder': enc,
            'note': 'Навчені голови намірів / сутностей / ролей з\'являться лише після експертної розмітки реальних запитів.'}
