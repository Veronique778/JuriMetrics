"""V26.3 · Доказове формування відповіді — ЛИШЕ з підтверджених джерел.

Це НЕ генеративна мовна модель і не видається за неї. Відповідь складається з трьох типів тверджень, кожне з явною
позначкою й джерелом:
  • «цитата» — дослівний фрагмент повного тексту рішення ЄДРСР підтвердженого походження; зберігаються doc_id,
    посилання, SHA-256 тексту, зміщення [start, end); перевірка: text[start:end] == цитата і SHA тексту збігається;
  • «математичний результат» — число з обчисленого поля (JUI, частки, n) з назвою поля-джерела; перевірка: число
    дослівно присутнє в обчисленому значенні;
  • «гіпотеза моделі» — лише від моделі, допустимої в режимі verified-only (ідентифікатор, перевірка), з імовірністю.
Речення-зв'язки — фіксовані шаблони без фактичного змісту. Твердження без джерела не потрапляє у відповідь; якщо
підтверджених джерел недостатньо — чесна відмова з переліком того, чого бракує.

Відбір цитат — математичний (BM25 на рівні речень мотивувальної / резолютивної частини), без навчання.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

QUOTE, MATH, MODEL, LINK = 'цитата з рішення', 'математичний результат', 'гіпотеза навченої моделі', 'шаблон-зв\'язка'
MAX_QUOTE_CHARS = 420
_SENT = re.compile(r'[^.!?;\n]{25,}[.!?;]?', re.U)
_MOTIVE = re.compile(r'(встановив|встановила|установив|мотивувальна|суд\s+вважає|суд\s+дійшов\s+висновку|оцінивши|'
                     r'постановив|ухвалив|вирішив|ухвалила|постановила|вирішила)', re.I)
_NUM = re.compile(r'\d+(?:[.,]\d+)?')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sentences(text: str, *, from_motive: bool = True):
    """Речення з позиціями; за замовчуванням — починаючи з мотивувальної частини (шапку пропущено)."""
    start = 0
    if from_motive:
        m = _MOTIVE.search(text or '', 200)
        start = m.start() if m else 0
    out = []
    for m in _SENT.finditer(text or '', start):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e - s >= 25:
            out.append((s, min(e, s + MAX_QUOTE_CHARS)))
    return out


def _stems(text):
    from jurimetrics_ai.legal23 import neural23 as nn
    return nn.stems_of(text)


def focus_ok(sentence_stems, focus: dict | None) -> bool:
    """V27.0.1-hf2 (документ): речення доречне, якщо містить основу ПРЕДМЕТА заяви (≥ 1), а коли предмет загальний
    («зобов'язання вчинити дії») — щонайменше 2 основи з ВИМОГ. Основи порівнюються за префіксом 5 символів."""
    if not focus:
        return True
    have = {x[:5] for x in sentence_stems}
    subj, req = set(focus.get('subject') or ()), set(focus.get('requests') or ())
    if subj:
        return bool(have & subj)
    return len(have & req) >= min(2, len(req)) if req else True


def sentence_facts(text: str) -> set:
    """Обставини, які онтологія розпізнає в самому реченні (правила; ті самі, що для запиту)."""
    from jurimetrics_ai.legal27.reasoning import query_facts
    try:
        return set(query_facts(text)['yes'])
    except Exception:  # noqa: BLE001
        return set()


def select_quotes(question: str, docs: list[dict], *, per_doc: int = 2, max_quotes: int = 6, min_score: float = 1.5,
                  focus: dict | None = None, fact_gate: set | None = None, gate_log: dict | None = None) -> list[dict]:
    """fact_gate (V27.0.1-hf3, текстовий чат): якщо в запиті розпізнано обставини, уривок допускається лише тоді, коли
    в ньому самому розпізнано хоча б одну з них. Інакше лексичний збіг («автомобіль», «зупинився», «з огляду на») пропускав
    речення про інше діяння — напр. уривок про крадіжку у відповіді на запит про сп'яніння за кермом."""
    """docs: [{decision_id, doc_id, url, text, text_sha256, verified}] — лише verified=True беруться до уваги.
    Оцінка речення — BM25 за основами слів запиту (idf по реченнях усіх наданих документів)."""
    q = Counter(_stems(question))
    if not q:
        return []
    cand = []
    for d in docs:
        if not d.get('verified') or not d.get('text'):
            continue
        if d.get('text_sha256') and _sha(d['text']) != d['text_sha256']:
            continue
        for s, e in sentences(d['text']):
            st = _stems(d['text'][s:e])
            if focus_ok(st, focus):
                cand.append((d, s, e, st))
    if not cand:
        return []
    N = len(cand)
    df = Counter()
    for *_, st in cand:
        df.update(set(st))
    avg = sum(len(st) for *_, st in cand) / N
    scored = []
    for d, s, e, st in cand:
        tf = Counter(st)
        sc = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                sc += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(st) / max(avg, 1)))
        if sc >= min_score:
            scored.append((sc, d, s, e))
    scored.sort(key=lambda x: -x[0])
    out, per, seen = [], Counter(), set()
    seen_text = set()
    gate = set(fact_gate or ())
    checked = rejected = 0
    for sc, d, s, e in scored:
        if per[d['doc_id']] >= per_doc or (d['doc_id'], d['text'][s:e]) in seen:
            continue                      # однакове речення, що повторюється в рішенні, — один уривок
        norm = re.sub(r'\W+', ' ', d['text'][s:e].lower()).strip()
        if norm in seen_text:
            continue                      # V27.0.1-hf6: те саме речення з ІНШОГО рішення (шаблонна правова позиція) — один раз
        if fact_gate:
            if checked >= 200:            # межа перевірок на відповідь (швидкодія); далі уривків не додаємо
                break
            checked += 1
            if not (sentence_facts(d['text'][s:e]) & gate):
                rejected += 1
                continue
        seen.add((d['doc_id'], d['text'][s:e]))
        seen_text.add(norm)
        per[d['doc_id']] += 1
        out.append({'type': QUOTE, 'text': d['text'][s:e], 'start': s, 'end': e, 'score': round(sc, 3),
                    'decision_id': d.get('decision_id'), 'doc_id': d['doc_id'], 'url': d.get('url'),
                    'text_sha256': d.get('text_sha256') or _sha(d['text'])})
        if len(out) >= max_quotes:
            break
    if gate_log is not None and fact_gate:
        gate_log.update(kind='обставини запиту', facts=sorted(fact_gate), checked=checked, rejected=rejected)
    return out


def compose(question: str, docs: list[dict], *, computed: dict | None = None, model_hypotheses: list[dict] | None = None,
            min_sources: int = 2, focus: dict | None = None, fact_gate: set | None = None) -> dict:
    """Скласти відповідь. computed — {назва_поля: значення} з математичних модулів (JUI, n, частки...).
    model_hypotheses — [{'text', 'model_id', 'p', 'verified_only': bool}] (недопустимі в verified-only відкидаються)."""
    gate_log = {}
    quotes = select_quotes(question, docs, focus=focus, fact_gate=fact_gate, gate_log=gate_log)
    srcs = sorted({q['doc_id'] for q in quotes})
    statements = []
    if len(srcs) < min_sources:
        missing = []
        n_ver = sum(1 for d in docs if d.get('verified'))
        if n_ver < min_sources:
            missing.append(f'знайдено лише {n_ver} рішень з повним текстом підтвердженого походження (потрібно ≥ {min_sources})')
        else:
            missing.append('у знайдених рішеннях немає речень, що досить збігаються з описом (опишіть обставини детальніше)')
        return {'refused': True, 'statements': [], 'sources': srcs,
                'reason': 'недостатньо підтверджених джерел для обґрунтованої відповіді', 'missing': missing,
                'generative_model': False, 'quote_gate': gate_log or None}
    statements.append({'type': LINK, 'text': f'Знайдено {len(srcs)} рішень з повним текстом підтвердженого походження, '
                                             f'де є фрагменти, близькі до опису. Дослівні фрагменти:'})
    statements += quotes
    for name, val in (computed or {}).items():
        if val is None:
            continue
        statements.append({'type': MATH, 'text': f'{name} = {val}', 'field': name, 'value': val})
    for h in model_hypotheses or []:
        if h.get('verified_only') and h.get('model_id'):
            statements.append({'type': MODEL, 'text': h['text'], 'model_id': h['model_id'], 'p': h.get('p')})
    statements.append({'type': LINK, 'text': 'Це добірка судової практики, а не юридична консультація; '
                                             'для оцінки конкретної ситуації зверніться до юриста.'})
    return {'refused': False, 'statements': statements, 'sources': srcs, 'generative_model': False,
            'quote_gate': gate_log or None}


def verify(answer: dict, docs: list[dict], *, computed: dict | None = None, allowed_models: set | None = None) -> dict:
    """Незалежна перевірка КОЖНОГО твердження перед показом. Невдалі твердження видаляються; якщо після цього джерел
    менше двох — відповідь перетворюється на відмову."""
    by_id = {d['doc_id']: d for d in docs if d.get('verified')}
    ok, problems = [], []
    for s in answer.get('statements') or []:
        t = s['type']
        if t == QUOTE:
            d = by_id.get(s.get('doc_id'))
            good = (d is not None and d['text'][s['start']:s['end']] == s['text'] and _sha(d['text']) == s['text_sha256'])
            (ok if good else problems).append(s if good else f'цитата не підтверджена: {s.get("doc_id")}')
        elif t == MATH:
            v = (computed or {}).get(s.get('field'))
            good = v is not None and str(v) == str(s.get('value')) and all(n in str(v) for n in _NUM.findall(s['text'].split('=', 1)[-1]))
            (ok if good else problems).append(s if good else f'число без обчисленого джерела: {s.get("field")}')
        elif t == MODEL:
            good = allowed_models is not None and s.get('model_id') in allowed_models
            (ok if good else problems).append(s if good else f'модель не допущена: {s.get("model_id")}')
        elif t == LINK:
            good = not _NUM.findall(s['text'].replace(str(len(answer.get('sources') or [])), ''))
            (ok if good else problems).append(s if good else 'шаблон містить неперевірене число')
        else:
            problems.append(f'невідомий тип твердження: {t}')
    srcs = sorted({s['doc_id'] for s in ok if isinstance(s, dict) and s['type'] == QUOTE})
    if not answer.get('refused') and len(srcs) < 2:
        return {'refused': True, 'statements': [], 'sources': srcs, 'problems': problems, 'verified': True,
                'reason': 'після перевірки лишилося менше двох підтверджених джерел — відповідь не надається',
                'generative_model': False}
    return dict(answer, statements=ok, sources=srcs, problems=problems, verified=True)
