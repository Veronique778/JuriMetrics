"""V26.3 · Контекст багатокрокового діалогу (JM-Dialogue) — система правил, локально, лише в пам'яті процесу.

Що робить: зберігає кілька останніх кроків сесії (запит, витягнуті сутності, ролі, заперечення, намір); визначає, чи новий
запит — уточнення попереднього («а якщо…», «а коли він…», короткий запит із займенником без нових сутностей),
виправлення («не X, а Y»), чи нова тема; будує ЕФЕКТИВНИЙ запит (накопичені факти + нове повідомлення), щоб пошук і
перевірка складу працювали з усім описом, а не з останньою реплікою. Показує, що саме взято з попередніх кроків.

Чого НЕ робить: не «розуміє» діалог як навчена модель (немає розмічених реальних діалогів — див. legal26.annotation),
нічого не зберігає на диск і не передає за межі комп'ютера.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict

MAX_TURNS = 8
MAX_SESSIONS = 50
_REFINE = re.compile(r"^\s*(а\s+якщо|а\s+коли|а\s+що\s+як|а\s+як|якщо\s+ж|а\s+чи|а\s+він|а\s+вона|а\s+вони|до\s+того\s+ж|"
                     r"ще\s+|також\s+|крім\s+того|уточню|уточнення|і\s+ще|а\s+в\s+разі|як\s+я\s+(?:писав|писала|казав|казала|зазначав|зазначала)|"
                     r"у\s+(?:першому|другому|третьому|попередньому)\s+повідомленні|насправді)", re.I | re.U)
_PRON = re.compile(r"\b(він|вона|вони|його|її|їх|йому|їй|цей|ця|це|той|та|там|тоді|цьому|такому)\b", re.I | re.U)
_CORR = re.compile(r"\bне\s+([\w'’ -]{2,40}?)\s*,\s*а\s+([\w'’ -]{2,40})", re.I | re.U)
_NEW_TOPIC = re.compile(r"^\s*(нове\s+питання|інше\s+питання|інша\s+ситуація|забудь|почнемо\s+спочатку)", re.I | re.U)
_SESS: 'OrderedDict[int, dict]' = OrderedDict()


def _facts(text: str) -> dict:
    from jurimetrics_ai.legal26.cognitive import negations
    from jurimetrics_ai.legal26.language.capabilities import entities, roles
    e = entities(text)
    return {'entities': e, 'roles': roles(text), 'negations': negations(text)}


def _n_entities(f: dict) -> int:
    return sum(len(v) for v in (f.get('entities') or {}).values() if isinstance(v, list)) + len(f.get('roles') or [])


def classify(text: str, prev: dict | None) -> str:
    if not prev:
        return 'first'
    if _NEW_TOPIC.search(text):
        return 'new_topic'
    if _CORR.search(text):
        return 'correction'
    words = len(text.split())
    if _REFINE.search(text):
        return 'refinement'
    if words <= 12 and _PRON.search(text) and _n_entities(_facts(text)) <= 1:
        return 'refinement'
    return 'new_topic'


def turn(owner_id: int, text: str) -> dict:
    """Додати репліку до сесії й повернути ефективний запит з трасою (що взято з попередніх кроків і чому)."""
    s = _SESS.get(owner_id)
    prev = s['turns'][-1] if s and s['turns'] else None
    kind = classify(text, prev)
    f = _facts(text)
    if kind in ('first', 'new_topic') or s is None:
        s = {'started': time.strftime('%H:%M:%S'), 'turns': [], 'base': text}
        effective = text
        carried = []
    else:
        base = s['base']
        if kind == 'correction':
            m = _CORR.search(text)
            wrong, right = m.group(1).strip(), m.group(2).strip()
            if re.search(re.escape(wrong), base, re.I):
                base = re.sub(re.escape(wrong), right, base, count=1, flags=re.I)
                carried = [f'виправлено «{wrong}» → «{right}» у попередньому описі']
            else:
                base = base + ' ' + text
                carried = [f'«{wrong}» у попередньому описі не знайдено — додано як нову інформацію']
        else:
            base = base + ' ' + text
            carried = ['попередній опис: ' + s['base'][:160] + ('…' if len(s['base']) > 160 else '')]
        s['base'] = base
        effective = base
    s['turns'].append({'text': text, 'kind': kind, 'facts': f, 'at': time.strftime('%H:%M:%S')})
    s['turns'] = s['turns'][-MAX_TURNS:]
    _SESS[owner_id] = s
    _SESS.move_to_end(owner_id)
    while len(_SESS) > MAX_SESSIONS:
        _SESS.popitem(last=False)
    acc = _facts(effective)
    return {'kind': kind, 'effective_question': effective, 'carried_over': carried, 'turns_in_session': len(s['turns']),
            'accumulated_facts': acc, 'type': 'система правил (контекст сесії, локально в пам\'яті)'}


def reset(owner_id: int) -> None:
    _SESS.pop(owner_id, None)


def state(owner_id: int) -> dict | None:
    s = _SESS.get(owner_id)
    return None if s is None else {'turns': [dict(t, facts=None) for t in s['turns']], 'base': s['base']}
