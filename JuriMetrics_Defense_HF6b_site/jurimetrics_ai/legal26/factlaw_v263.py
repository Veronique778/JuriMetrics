"""V26.3 · JM-FactLaw: усунення витоку правових норм, план розширення корпусу, протокол нової незалежної перевірки.

Витік (V26.2, реальні дані): у 13,5 % описів обставин є всі слова назви цільової статті (точність на них 1.00 проти 0.81).
Передобробка v263 = v262 (розділення злитих «381КПК», маскування номерів, статей, назв кодексів) + дві нові операції,
що НЕ залежать від цільової мітки (інакше сама передобробка видавала б відповідь):
  1. вилучення речень-кваліфікацій («тобто…», «своїми діями вчинив…», «кваліфікуються за…», «передбачене статтею…»,
     «склад кримінального правопорушення…») — це юридична оцінка, а не обставини;
  2. вилучення СУЦІЛЬНИХ фраз-назв УСІХ статей простору міток (КК, КУпАП) — послідовність ≥ 2 основ, що дослівно
     збігається з назвою будь-якої статті. Окремі слова фактів («керував», «автомобілем») лишаються.
Перевірка: частки документів із (а) усіма словами назви цільової статті, (б) суцільною фразою-назвою, (в) формулою
кваліфікації — до і після v263, на всіх документах вибірки.

Корпус: лише дозволений шлях (legal23.fulltext.make_sample + run_queue: тексти з doc_url офіційних відкритих даних,
послідовно, пауза, ≤ 500 за раз, зупинка на першій відмові 403 / 429 / CAPTCHA, без повторів і обходів). Цей модуль
лише ПЛАНУЄ (підрахунок кандидатів у метаданих, очікуваний вихід, етапи); отримання — тільки окремою командою користувача
з явною згодою на КОЖЕН етап і підтвердженням, що умови доступу перевірено.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

PREP_VERSION = 'v263'
_QUALIF = re.compile(r'[^.;\n]*\b(тобто|своїми\s+(?:умисними\s+)?діями|кваліфіку\w*|передбачен\w*\s+(?:ч\w*\s+)?(?:статт|ст\.)|'
                     r'склад\w*\s+(?:кримінального|адміністративного)\s+правопорушен\w*|вчинив\w*\s+(?:кримінальне|адміністративне)\s+'
                     r'правопорушен\w*\s*,?\s*передбачен\w*|відповідальність\s+за\s+як\w+\s+передбачен\w*)[^.;\n]*[.;]?', re.I | re.U)
STAGE_SIZE = 500


def title_phrases(titles: dict) -> list[tuple]:
    """Основи назв статей (лише змістові, ≥ 2) — для вилучення суцільних фраз; незалежно від цільової мітки."""
    from jurimetrics_ai.legal23 import neural23 as nn
    out = set()
    for t in titles.values():
        st = tuple(s for s in nn.stems_of(t) if len(s) > 2)
        if len(st) >= 2:
            out.add(st)
    return sorted(out, key=len, reverse=True)


def _remove_phrases(stems: list[str], phrases: list[tuple]) -> tuple[list[str], int]:
    if not phrases:
        return stems, 0
    by_first = {}
    for p in phrases:
        by_first.setdefault(p[0], []).append(p)
    out, i, removed = [], 0, 0
    while i < len(stems):
        hit = None
        for p in by_first.get(stems[i], ()):
            if tuple(stems[i:i + len(p)]) == p:
                hit = p
                break
        if hit:
            i += len(hit)
            removed += 1
        else:
            out.append(stems[i])
            i += 1
    return out, removed


def prep_v263(text: str) -> str:
    from jurimetrics_ai.legal26.factlaw_study import prep_v262
    return prep_v262(_QUALIF.sub(' ', text or ''))


def stems_v263(text: str, phrases: list[tuple]) -> list[str]:
    from jurimetrics_ai.autonomous_engine.text import content_stems
    from jurimetrics_ai.legal23 import neural23 as nn
    st = content_stems(prep_v263(text), keep_numbers=False)[:nn.MAX_STEMS]
    return _remove_phrases(st, phrases)[0]


def leakage_compare(records, *, titles: dict) -> dict:
    """До (production / v262) і після (v263) на ВСІХ документах вибірки JM-FactLaw."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.factlaw_study import stems_v262
    phrases = title_phrases(titles)
    c = Counter()
    ex = {}
    for r in records:
        if str(r.get('justice_kind')) not in ('2', '5'):
            continue
        lab = factlaw.label_of(r['text'])
        if not lab or lab['multi']:
            continue
        inp = factlaw.facts_of(r['text'])
        if not inp:
            continue
        title = titles.get(lab['label'])
        ts = tuple(s for s in nn.stems_of(title) if len(s) > 2) if title else ()
        variants = {'production': nn.stems_of(inp), 'v262': stems_v262(inp), 'v263': stems_v263(inp, phrases)}
        if len(variants['production']) < 15:
            continue
        c['docs'] += 1
        c['qualification_formula_in_input'] += bool(_QUALIF.search(inp))
        for name, st in variants.items():
            c[f'{name}:stems_total'] += len(st)
            if len(st) < 15:
                c[f'{name}:too_short_after_prep'] += 1
            if len(ts) >= 2:
                s = set(st)
                allw = set(ts) <= s
                phrase = any(tuple(st[i:i + len(ts)]) == ts for i in range(max(0, len(st) - len(ts) + 1)))
                c[f'{name}:target_title_all_words'] += allw
                c[f'{name}:target_title_phrase'] += phrase
                if allw and name == 'v263' and len(ex.setdefault('v263_all_words', [])) < 10:
                    ex['v263_all_words'].append(str(r['doc_id']))
    n = max(c['docs'], 1)
    rates = {k: round(v / n, 4) for k, v in c.items() if not k.endswith('stems_total') and k != 'docs'}
    return {'docs': c['docs'], 'counts': dict(c), 'rates': rates, 'examples_doc_ids': ex, 'title_phrases': len(phrases),
            'note': ('«усі слова назви» після v263 можуть лишатися, коли обставини описано тими самими словами не суцільною '
                     'фразою (напр. «керував … у стані сп\'яніння») — це факти, а не кваліфікація; така підмножина звітується '
                     'окремо як вторинна кінцева точка протоколу')}


def corpus_plan(db, *, test_n: int, train_growth: int = 1500, history: dict | None = None) -> dict:
    """Скільки рішень потрібно отримати й скільки кандидатів є в офіційних метаданих (без тексту). Лише підрахунок."""
    w = ("d.data_level='official_metadata' AND d.has_text=0 AND d.doc_url IS NOT NULL AND d.doc_url != '' "
         "AND coalesce(d.reg_status,'active') != 'removed' AND d.justice_kind IN ('2','5')")
    total = int(db.scalar(f'SELECT count(*) FROM decisions d WHERE {w}') or 0)
    by_form = {str(r['j']): r['n'] for r in db.rows(f'SELECT d.judgment_code j, count(*) n FROM decisions d WHERE {w} GROUP BY 1')}
    by_year = {str(r['y']): r['n'] for r in db.rows(f"SELECT substr(d.adjudication_date,1,4) y, count(*) n FROM decisions d WHERE {w} GROUP BY 1 ORDER BY 1")}
    # фактичний вихід за попередніми отриманнями: частка документів кримінальних / адмінправопорушень з повним текстом
    # підтвердженого походження, що стали придатними для FactLaw (одна стаття обвинувального рішення, достатній опис)
    h = history or {}
    yld = (h.get('usable') / h['verified_criminal_admin']) if h.get('verified_criminal_admin') else None
    link_ok = h.get('link_verified_rate')
    need = test_n + train_growth
    to_fetch = math.ceil(need / (yld * (link_ok or 1.0))) if yld else None
    return {'need_usable_docs': need, 'of_which_new_independent_test': test_n, 'train_growth': train_growth,
            'observed_yield_usable_per_verified': round(yld, 4) if yld else None, 'observed_link_verified_rate': link_ok,
            'estimated_texts_to_fetch': to_fetch, 'stages_of_500': math.ceil(to_fetch / STAGE_SIZE) if to_fetch else None,
            'candidates_in_metadata_without_text': total, 'candidates_by_judgment_code': by_form, 'candidates_by_year': by_year,
            'enough_candidates': (to_fetch is not None and total >= to_fetch),
            'access_rule': ('лише legal23.fulltext.run_queue: doc_url з офіційних метаданих, послідовно, пауза ≥ 2 с, ≤ 500 за етап, '
                            'зупинка на першій відмові (403 / 429 / CAPTCHA), без повторів, проксі й обходів'),
            'requires': ['перевірені користувачем актуальні умови використання відкритих даних (дата перевірки)',
                         'окрема явна згода на кожен етап (номер етапу)'],
            'status': 'ПЛАН — нічого не завантажено'}


def protocol_v263(out: Path, *, test_n: int, power: dict | None, leakage: dict | None, plan: dict | None,
                  corpus_sha256: str | None, frozen_before: str) -> dict:
    """Протокол фіксується ДО отримання нових документів і до навчання. Тест — лише документи, отримані ПІСЛЯ
    фіксації (frozen_before), яких не було в жодному попередньому маніфесті."""
    from jurimetrics_ai.legal23 import factlaw
    p = {'name': 'JM-FactLaw V26.3 — протокол незалежної перевірки (не гірше TF-IDF)', 'version': 'v26.3-1',
         'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'frozen_before_new_data': frozen_before,
         'population': 'обвинувальні вироки / постанови з ОДНІЄЮ статтею КК або КУпАП (не узагальнюється на інші)',
         'input': f'обставини facts_of(text), передобробка {PREP_VERSION}: v262 + вилучення речень-кваліфікацій + вилучення '
                  'суцільних фраз-назв усіх статей простору міток (незалежно від цільової мітки)',
         'data': {'source': 'ЄДРСР, лише повні тексти підтвердженого походження + свіжа офлайн-переперевірка',
                  'corpus_sha256_at_registration': corpus_sha256,
                  'acquisition': (plan or {}).get('access_rule')},
         'test': {'n_min': test_n, 'rule': 'лише документи, вперше отримані після frozen_before; жоден не входив до train / val / '
                                           'test будь-якої попередньої моделі (V23–V26.2) чи історичних 224',
                  'split_unit': 'справа ∪ майже-дублікати (MinHash, Jaccard ≥ 0.8) — по всьому корпусу, включно зі старими'},
         'train_val': 'усі старі придатні документи + нові поза тестом; val 15 % (справа ∪ майже-дублікати)',
         'models': ['TF-IDF-центроїд (базовий)', 'LR word 1–2', 'LR char 3–5', 'TextCNN', 'BiLSTM', 'Transformer',
                    'JM-Encoder (донавчений; якщо доступний)', 'гібрид (вага за validation)'],
         'budgets': 'окремий бюджет на архітектуру; контрольні точки щоепохи; недонавчені позначаються і не вважаються неефективними',
         'selection': 'лише macro-F1 на validation; selection.json пишеться до обчислення тесту; фінальні тестові результати НЕ '
                      'використовуються для вибору архітектури',
         'primary_endpoint': 'точність на незалежному тесті; парна бутстреп-різниця з TF-IDF-центроїдом',
         'decision': {'criteria': factlaw.CRITERIA, 'non_inferiority_margin': 0.02,
                      'rule': 'нижня межа 95 % ДІ різниці > −0.02 ТА усі інші критерії factlaw.decide; межа не знижується'},
         'secondary_endpoints': ['різниця на підмножині тесту без усіх слів назви цільової статті',
                                 'macro-F1, ECE, top-3', 'частка впевнених прогнозів на виправдувальних / закритих (опис)'],
         'test_once': 'тест обчислюється один раз (v26_run/test_registry.json); повтор — лише з новим протоколом і новими документами',
         'power_basis': power, 'leakage_baseline': (leakage or {}).get('rates'), 'corpus_plan': plan,
         'not_generalized_to': ['виправдувальні вироки', 'закриті провадження', 'звільнення від відповідальності',
                                'кілька статей', 'цивільні / господарські / адміністративні (КАС) справи']}
    txt = json.dumps(p, ensure_ascii=False, indent=1, sort_keys=True, default=str)
    sha = hashlib.sha256(txt.encode('utf-8')).hexdigest()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'factlaw_protocol_v263.json').write_text(txt, encoding='utf-8')
    (out / 'factlaw_protocol_v263.sha256').write_text(sha + '  factlaw_protocol_v263.json\n', encoding='utf-8')
    return {'path': str(out / 'factlaw_protocol_v263.json'), 'sha256': sha}
