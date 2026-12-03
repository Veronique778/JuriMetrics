"""V27.0.1 · PDF позовної заяви → звіт. ОДИН сервіс для десктопа (Tk) і вебу (Django).

Що робить:
1. Читає PDF з ТЕКСТОВИМ ШАРОМ у пам'яті (pypdf). Скан без текстового шару, пошкоджений, зашифрований або завеликий
   файл — чесна відмова з причиною; OCR у демонстраційному релізі не виконується.
2. Виділяє структуру заяви ПРАВИЛАМИ: предмет («про …»), обставини, прохальну частину («ПРОШУ»), додатки. Персональні
   дані сторін не відображаються — лише факт, що сторону зазначено.
3. Передає обставини й вимоги в той самий конвеєр V27, що й чат «Основа» (analyst23.ask → cognitive.run): факти
   (онтологія — правила), правові гіпотези (JM-Reasoning: правила + наївний Байєс на підтверджених рішеннях),
   перевірені джерела (дослівні цитати з повних текстів підтвердженого походження, зміщення + SHA-256), причина
   відмови, якщо доказів бракує.

Без запису сирого документа: байти й текст живуть лише в пам'яті цього виклику; аналіз виконується в режимі
ephemeral (без analyst_history / research_results), контекст діалогу тимчасового власника стирається; у звіт
потрапляє SHA-256 файлу, а не його текст. Нічого не додається до корпусу чи навчальних вибірок.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time

VERSION = 'claim-report-27.0.1-hf6'
MAX_BYTES = 15 * 1024 * 1024
MAX_PAGES = 100
MIN_TEXT_CHARS = 300          # менше — вважаємо, що текстового шару немає
MAX_ANALYSIS_CHARS = 8000     # обсяг обставин + вимог, що передається в конвеєр

ERRORS = {
    'too_large': 'Файл завеликий: {mb:.1f} МБ (дозволено до {lim} МБ). Завантажте лише позовну заяву без додатків.',
    'empty_file': 'Порожній файл.',
    'not_pdf': 'Це не PDF-файл (немає підпису %PDF). Завантажте позовну заяву у форматі PDF.',
    'corrupted': 'PDF пошкоджений або обрізаний — його не вдалося прочитати повністю ({detail}). Збережіть файл ще раз '
                 'з програми, у якій його створено, і завантажте знову.',
    'encrypted': 'PDF захищений паролем — текст недоступний. Зніміть захист і завантажте знову.',
    'too_many_pages': 'Забагато сторінок: {pages} (дозволено до {lim}). Завантажте лише позовну заяву без додатків.',
    'scan_no_text_layer': 'У PDF немає текстового шару (це скан або зображення): розпізнано {chars} символів на {pages} '
                          'стор. Розпізнавання тексту (OCR) у демонстраційному релізі не виконується — завантажте PDF, '
                          'збережений з текстового редактора, або PDF з текстовим шаром.',
    'reader_missing': 'Не встановлено бібліотеку читання PDF (pypdf). Запустіть встановлення залежностей програми.',
}


class ClaimInputError(Exception):
    def __init__(self, code: str, **kw):
        self.code = code
        self.message = ERRORS[code].format(**kw)
        super().__init__(self.message)


# ───────────────────────── читання PDF ─────────────────────────
def read_pdf(data: bytes) -> dict:
    if not data:
        raise ClaimInputError('empty_file')
    if len(data) > MAX_BYTES:
        raise ClaimInputError('too_large', mb=len(data) / 1048576, lim=MAX_BYTES // 1048576)
    if not data[:1024].lstrip().startswith(b'%PDF-'):
        raise ClaimInputError('not_pdf')
    if b'%%EOF' not in data[-2048:]:
        raise ClaimInputError('corrupted', detail='немає маркера кінця файлу %%EOF')
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except Exception:  # noqa: BLE001
        raise ClaimInputError('reader_missing') from None
    import logging
    notes: list[str] = []

    class _Cap(logging.Handler):              # попередження pypdf про відновлену структуру файлу
        def emit(self, rec):
            if rec.levelno >= logging.WARNING and len(notes) < 20:
                notes.append(rec.getMessage()[:160])
    lg, cap = logging.getLogger('pypdf'), _Cap()
    lg.addHandler(cap)
    try:
        r = PdfReader(io.BytesIO(data), strict=False)
        if r.is_encrypted:
            try:
                ok = r.decrypt('')
            except Exception:  # noqa: BLE001
                ok = 0
            if not ok:
                raise ClaimInputError('encrypted')
        n = len(r.pages)
        if n > MAX_PAGES:
            raise ClaimInputError('too_many_pages', pages=n, lim=MAX_PAGES)
        parts, empty_pages, image_pages = [], 0, 0
        for p in r.pages:
            t = p.extract_text() or ''
            if len(t.strip()) < 20:
                empty_pages += 1
                try:
                    image_pages += 1 if len(p.images) else 0
                except Exception:  # noqa: BLE001
                    pass
            parts.append(t)
    except ClaimInputError:
        raise
    except (PdfReadError, Exception) as e:  # noqa: BLE001 — будь-яка помилка розбору = пошкоджений файл
        raise ClaimInputError('corrupted', detail=type(e).__name__) from None
    finally:
        lg.removeHandler(cap)
    text = normalize('\n'.join(parts))
    if len(text) < MIN_TEXT_CHARS:
        raise ClaimInputError('scan_no_text_layer', chars=len(text), pages=n)
    return {'text': text, 'pages': n, 'pages_without_text': empty_pages, 'pages_with_images_only': image_pages,
            'chars': len(text), 'structure_repaired': bool(notes), 'reader_warnings': len(notes)}


def normalize(t: str) -> str:
    t = t.replace('­', '').replace('​', '').replace('\r', '\n')
    t = re.sub(r'(\w)-\n(\w)', r'\1\2', t)             # перенесення слів
    t = re.sub(r'[ \t ]+', ' ', t)
    t = re.sub(r'\n\s*\n+', '\n\n', t)
    return t.strip()


# ───────────────────────── структура заяви (ПРАВИЛА) ─────────────────────────
_SPACED = re.compile(r'П\s*О\s*З\s*О\s*В\s*Н\s*А\s+З\s*А\s*Я\s*В\s*А|'
                     r'А\s*Д\s*М\s*І\s*Н\s*І\s*С\s*Т\s*Р\s*А\s*Т\s*И\s*В\s*Н\s*И\s*Й\s+П\s*О\s*З\s*О\s*В', re.I)
_PROSHU = re.compile(r'(?:^|\n)\s*(?:П\s*Р\s*О\s*Ш\s*У|прошу\s+суд)\b[^\n]*', re.I)
_ATTACH = re.compile(r'(?:^|\n)\s*Д\s*о\s*д\s*а\s*т\s*(?:о?к|ки)\b', re.I)
_ROLE = {'позивач': re.compile(r'(?:^|\n)\s*Позивач(?:ка)?\s*[:\-–]', re.I),
         'відповідач': re.compile(r'(?:^|\n)\s*Відповідач(?:ка)?\s*[:\-–]', re.I),
         'третя особа': re.compile(r'(?:^|\n)\s*Трет\w+\s+особ\w+', re.I),
         'представник': re.compile(r'(?:^|\n)\s*Представник\w*\s*[:\-–]', re.I)}


def structure(text: str) -> dict:
    m = _SPACED.search(text)
    head_end = m.end() if m else 0
    subj = None
    sm = re.search(r'\bпро\s+([^\n]{5,220})', text[head_end:head_end + 1500], re.I) if m else None
    if sm:
        subj = re.sub(r'\s+', ' ', sm.group(1)).strip(' .,')
    body_start = head_end + (sm.end() if sm else 0)
    pm = _PROSHU.search(text, body_start)
    am = _ATTACH.search(text, pm.end() if pm else body_start)
    circ = text[body_start:pm.start() if pm else (am.start() if am else len(text))].strip()
    req = text[pm.end():am.start() if am else len(text)].strip() if pm else ''
    requests = [re.sub(r'^\s*(?:\d+[.)]|[-–•])\s*', '', re.sub(r'\s+', ' ', x)).strip(' ;.')
                for x in re.split(r'\n\s*(?=(?:\d+[.)]|[-–•])\s)|;\s*\n', req) if len(x.strip()) > 8]
    attachments = 0
    if am:
        attachments = len([x for x in re.split(r'\n\s*\d+[.)]', text[am.end():]) if len(x.strip()) > 3])
    sums = re.findall(r'\d[\d\s]{0,12}(?:[.,]\d{1,2})?\s*(?:грн|гривень)', text)
    return {'is_claim': bool(m), 'subject': subj, 'roles_present': sorted(k for k, rx in _ROLE.items() if rx.search(text)),
            'circumstances': circ, 'requests': requests[:12], 'attachments_listed': attachments,
            'money_amounts_found': len(sums),
            'method': 'ПРАВИЛА: заголовок «ПОЗОВНА ЗАЯВА», «про …», «ПРОШУ», «Додатки»; не навчена модель'}


# ───────────────────────── аналіз ─────────────────────────
def _owner() -> int:
    return -(int.from_bytes(os.urandom(4), 'big') + 1)       # тимчасовий власник: не перетинається з користувачами


def _forget(corpus, owner: int) -> None:
    """Стерти все, що конвеєр тримає в пам'яті для тимчасового власника."""
    try:
        from jurimetrics_ai.legal26 import cognitive as cg
        cg._SESS.pop(owner, None)
    except Exception:  # noqa: BLE001
        pass
    for mod in ('jurimetrics_ai.legal26.dialogue', 'jurimetrics_ai.legal27.dialogue_v2'):
        try:
            __import__(mod, fromlist=['reset']).reset(owner)
        except Exception:  # noqa: BLE001
            pass
    try:
        corpus.analyst.contexts.pop(owner, None)
    except Exception:  # noqa: BLE001
        pass


_FOCUS_STOP = ('особа ОСОБА_1 ОСОБА_2 ОСОБА_3 інформація ІНФОРМАЦІЯ_1 номер НОМЕР_1 адреса позивач позивачка відповідач '
               'відповідача прошу стягнути стягнення стягувати зобов`язати зобов\'язати зобов`язання визнати визнання '
               'розмір розмірі вимоги України закону частки всіх видів менше сума шляхом щодо також період періоду '
               'вчинити дії між')


_PARTY_LINE = re.compile(r'^\s*(?:позивач\w*|відповідач\w*|трет\w+\s+особ\w*|до)\s*:?\s+(.+)$', re.I | re.M)


def focus_keys(st: dict, text: str | None = None) -> dict:
    """Основи (префікс 5 символів) предмета й вимог заяви — для відбору ДОРЕЧНИХ уривків (без тексту обставин).
    Основи з рядків сторін («Відповідач: військова частина НОМЕР_1», «до … суду») не є предметом спору й вилучаються:
    інакше будь-яке речення про ту саму сторону вважалося б доречним."""
    if st.get('focus'):
        return st['focus']
    from jurimetrics_ai.legal23 import neural23 as nn
    stop = {x[:5] for x in nn.stems_of(_FOCUS_STOP)}
    if text:
        stop |= {x[:5] for m in _PARTY_LINE.finditer(text) for x in nn.stems_of(m.group(1))}

    def keys(t):
        return sorted({x[:5] for x in nn.stems_of(t or '') if len(x) >= 4 and not x.isdigit() and x[:5] not in stop})
    return {'subject': keys(st.get('subject') or ''), 'requests': keys(' '.join(st.get('requests') or []))}


def procedure_of(st: dict, text: str) -> tuple[str | None, str]:
    """Вид судочинства з ТИПУ документа (правила, не модель): адміністративний / господарський позов — за явними ознаками;
    інша позовна заява — цивільне судочинство. Визначає, з якої категорії шукати практику і які норми сумісні."""
    low = (text or '').casefold()
    if re.search(r'адміністративн\w*\s+позов|кодекс\w*\s+адміністративного\s+судочинства|\bкас\s+україни|'
                 r'окружн\w+\s+адміністративн\w+\s+суд', low):
        return 'administrative', 'ознаки адміністративного позову (КАС / адміністративний суд)'
    if re.search(r'господарськ\w+\s+суд|господарського\s+процесуального|\bгпк\s+україни', low):
        return 'commercial', 'ознаки господарського позову (ГПК / господарський суд)'
    if st.get('is_claim'):
        return 'civil', 'позовна заява без ознак адміністративного / господарського судочинства → цивільне судочинство'
    return None, 'тип документа не визначено — вид судочинства не застосовано'


def _period(sp) -> tuple | None:
    """Явний період пошуку: (from, to) у форматі РРРР-ММ-ДД або роки. Береться ЛИШЕ з параметра, не з тексту документа."""
    if not sp:
        return None
    a, b = (list(sp) + ['', ''])[:2]
    a, b = str(a or '').strip(), str(b or '').strip()
    if re.fullmatch(r'\d{4}', a):
        a = f'{a}-01-01'
    if re.fullmatch(r'\d{4}', b):
        b = f'{b}-12-31'
    for x in (a, b):
        if x and not re.fullmatch(r'\d{4}-\d{2}-\d{2}', x):
            raise ValueError('період пошуку: очікується РРРР або РРРР-ММ-ДД')
    return (a, b) if (a or b) else None


def analyze_pdf(corpus, data: bytes, *, filename: str | None = None, search_period=None) -> dict:
    """Головний вхід для десктопа й вебу. Повертає звіт-словник; ніколи не кидає виняток назовні."""
    t0 = time.perf_counter()
    rep = {'version': VERSION, 'status': None, 'input': {'bytes': len(data or b''), 'sha256': hashlib.sha256(data or b'').hexdigest(),
                                                          'filename_extension': (os.path.splitext(filename or '')[1].lower() or None)},
           'raw_document_persisted': False, 'generative_model_used': False}
    try:
        pdf = read_pdf(data)
    except ClaimInputError as e:
        rep.update(status='rejected_input', error={'code': e.code, 'message': e.message})
        rep['timing'] = {'total_ms': round((time.perf_counter() - t0) * 1000, 1)}
        return rep
    rep['input'].update(pages=pdf['pages'], chars=pdf['chars'], pages_without_text=pdf['pages_without_text'], text_layer=True,
                        structure_repaired=pdf['structure_repaired'])
    st = structure(pdf['text'])
    q = ' '.join(x for x in (('Позовна заява про ' + st['subject']) if st['subject'] else '', st['circumstances'],
                             ('Позивач просить: ' + '; '.join(st['requests'])) if st['requests'] else '') if x)
    if len(q) < 80:
        q = pdf['text']
    q = re.sub(r'\s+', ' ', q)[:MAX_ANALYSIS_CHARS]
    rep['claim'] = {k: v for k, v in st.items() if k != 'circumstances'}
    rep['claim']['circumstances_chars'] = len(st['circumstances'])
    rep['claim']['analysed_chars'] = len(q)
    warnings = []
    if pdf['structure_repaired']:
        warnings.append(f'структура PDF пошкоджена ({pdf["reader_warnings"]} попереджень читача); текст відновлено — '
                        'перевірте, чи розпізнано всі сторінки')
    if pdf['pages_without_text']:
        warnings.append(f'сторінок без текстового шару: {pdf["pages_without_text"]} з {pdf["pages"]} — їх зміст не враховано')
    if not st['is_claim']:
        warnings.append('заголовка «ПОЗОВНА ЗАЯВА» не знайдено — документ проаналізовано як опис обставин')
    if not st['requests']:
        warnings.append('прохальну частину («ПРОШУ») не знайдено')
    procedure, procedure_basis = procedure_of(st, pdf['text'])
    rep['claim']['procedure'] = procedure
    rep['claim']['procedure_basis'] = procedure_basis
    try:
        period = _period(search_period)
    except ValueError as e:
        rep.update(status='rejected_input', error={'code': 'bad_period', 'message': str(e)})
        return rep
    if callable(corpus) and not hasattr(corpus, 'db'):
        corpus = corpus()                     # веб: корпус відкривається лише для файлу, що пройшов перевірку
    owner = _owner()
    try:
        from jurimetrics_ai.legal23.analyst23 import ask
        from jurimetrics_ai.legal26 import cognitive
        t1 = time.perf_counter()
        res = ask(corpus, q, owner_id=owner, mode='lightweight', ephemeral=True, document=True,
                  search_period=period, procedure=procedure)
        res['quote_focus'] = rep['claim']['focus'] = focus_keys(st, pdf['text'])   # уривки — про предмет / вимоги заяви
        cg = cognitive.run(corpus, q, res, owner_id=owner)
        rep['timing'] = {'pipeline_ms': round((time.perf_counter() - t1) * 1000, 1)}
    except Exception as e:  # noqa: BLE001 — технічна помилка конвеєра: без тексту документа в повідомленні
        rep.update(status='error', error={'code': 'pipeline_error', 'message': f'технічна помилка аналізу: {type(e).__name__}'})
        rep['timing'] = {'total_ms': round((time.perf_counter() - t0) * 1000, 1)}
        return rep
    finally:
        _forget(corpus, owner)
    rep.update(_assemble(res, cg))
    _enrich_sources(corpus, rep)
    rep['search_trace'] = search_trace(res, cg, rep)
    rep['warnings'] = warnings
    rep['status'] = 'refused' if rep['refusal'] else 'answered'
    rep.setdefault('timing', {})['total_ms'] = round((time.perf_counter() - t0) * 1000, 1)
    return rep


def _assemble(res: dict, cg: dict) -> dict:
    rs = cg.get('reasoning') or {}
    facts = rs.get('facts') or {}
    if not facts:
        try:
            from jurimetrics_ai.legal27.reasoning import query_facts
            qf = query_facts(res.get('question') or '')
            facts = {'established_by_user': qf['yes'], 'denied_by_user': qf['no'], 'kind': 'ПРАВИЛА'}
        except Exception:  # noqa: BLE001
            facts = {}
    out_f = [{'fact': k, 'label': v, 'value': 'зазначено в заяві'} for k, v in (facts.get('established_by_user') or {}).items()]
    out_f += [{'fact': k, 'label': v, 'value': 'заперечено в заяві'} for k, v in (facts.get('denied_by_user') or {}).items()]
    hyps = []
    for h in rs.get('hypotheses') or []:
        els = h.get('elements') or []
        hyps.append({'norm': h.get('norm'), 'title': h.get('title'), 'source': 'JM-Reasoning',
                     'type': 'статистика (наївний Байєс на підтверджених рішеннях) + правила',
                     'p_association': h.get('p_association'),
                     'p_meaning': 'асоціація норми з обставинами в корпусі рішень, НЕ ймовірність виграти справу',
                     'argumentation': (h.get('argumentation') or {}).get('status'),
                     'argumentation_meaning': (h.get('argumentation') or {}).get('meaning'),
                     'elements_present': sum(1 for e in els if e.get('status') == 'є в описі'),
                     'elements_missing': [e['element'] for e in els if e.get('status') == 'не встановлено'][:8],
                     'supporting': [d['doc_id'] for d in h.get('supporting_decisions') or []],
                     'contrary': [d['doc_id'] for d in h.get('contrary_decisions') or []]})
    lg = res.get('legal') or {}
    for x in (lg.get('named') or [])[:5]:
        hyps.append({'norm': f'ст. {x.get("article")} {x.get("act") or ""}'.strip(), 'title': x.get('title'),
                     'source': 'норма, названа в заяві', 'type': 'ПРАВИЛА (розпізнано посилання в тексті)'})
    for x in (((lg.get('hypotheses') or {}).get('candidates')) or [])[:3]:
        hyps.append({'norm': f'ст. {x.get("article")} {x.get("act") or ""}'.strip(), 'title': x.get('title'),
                     'source': 'система правил JM-Legal', 'type': 'ПРАВИЛА (склад + словник ситуацій)',
                     'missing': (x.get('missing') or [])[:6]})
    excluded = list(rs.get('excluded_other_procedure') or [])
    excluded += [dict(x, source='система правил JM-Legal') for x in ((lg.get('hypotheses') or {}).get('excluded_other_procedure') or [])]
    if res.get('auto_norm_rejected'):
        a = res['auto_norm_rejected']
        excluded.append({'norm': f'ст. {a.get("article")} {a.get("act")}', 'source': 'автоматична норма-фільтр',
                         'reason': a.get('reason')})
    ea = cg.get('evidence_answer') or {}
    from jurimetrics_ai.legal26.evidence_answer import QUOTE
    quotes = [{'doc_id': s['doc_id'], 'url': s.get('url'), 'quote': s['text'], 'start': s['start'], 'end': s['end'],
               'text_sha256': s['text_sha256']} for s in ea.get('statements') or [] if s.get('type') == QUOTE]
    gate = cg.get('evidence_gate') or {}
    refusal = None
    if ea.get('refused') or gate.get('refuse') or not quotes:
        refusal = {'reason': ea.get('reason') or ('перевірка доказів не допустила жодного юридичного висновку'
                                                   if gate.get('refuse') else 'немає перевірених цитат'),
                   'missing': ea.get('missing') or [],
                   'withheld_conclusions': [{'claim': c.get('claim'), 'basis': c.get('basis')}
                                            for c in gate.get('conclusions') or [] if c.get('decision') == 'withheld'][:8]}
    tr = cg.get('trace') or {}
    unc = cg.get('uncertainty') or {}
    return {'facts': out_f, 'facts_kind': facts.get('kind') or 'ПРАВИЛА',
            'unknown_facts_to_clarify': (rs.get('unknown_facts_to_clarify') or [])[:8],
            'clarify_filter': rs.get('clarify_filter'),
            'hypotheses': hyps, 'excluded_hypotheses': excluded, 'sources': quotes, 'refusal': refusal,
            'search': {'exact': (res.get('sample') or {}).get('n'),
                       'cited_with_verified_fulltext': gate.get('cited_with_verified_fulltext')},
            'uncertainty': _unc(unc),
            'trace': {'trained_components': tr.get('trained_components'), 'rule_or_math_components': tr.get('rule_or_math_components'),
                      'models_active': tr.get('models_active'), 'generative_model_used': False},
            'pipeline_version': cg.get('version')}


def _enrich_sources(corpus, rep: dict) -> None:
    """Реквізити процитованих рішень (номер справи, вид судочинства, суд, дата) — з метаданих ЄДРСР у корпусі."""
    ids = sorted({str(x['doc_id']) for x in rep.get('sources') or []})
    if not ids:
        return
    try:
        meta = {str(r['doc_id']): r for r in corpus.db.rows(
            f"SELECT d.doc_id, d.cause_num, d.category, d.adjudication_date, c.name AS court FROM decisions d "
            f"LEFT JOIN courts c ON c.id=d.court_id WHERE d.doc_id IN ({','.join('?' * len(ids))})", ids)}
    except Exception:  # noqa: BLE001
        return
    for x in rep['sources']:
        m = meta.get(str(x['doc_id']))
        if m:
            x.update(case=m['cause_num'], category=m['category'], court=m['court'], date=(m['adjudication_date'] or '')[:10])


def search_trace(res: dict, cg: dict, rep: dict) -> dict:
    """V27.0.1-hf2: траса пошуку для документа — застосовані фільтри й кількість кандидатів на кожному етапі.
    БЕЗ тексту документа: лише структуровані фільтри, назви етапів і числа (терміни пошуку не записуються)."""
    pr = res.get('parsed') or {}
    f = pr.get('filters') or {}
    dates = pr.get('dates') or {}
    applied = {k: f.get(k) for k in ('categories', 'category_codes', 'norm', 'date_from', 'date_to', 'instances', 'court_ids',
                                     'outcomes', 'levels') if f.get(k)}
    funnel = [{'stage': x.get('key'), 'n': x.get('n')} for x in ((res.get('funnel') or {}).get('stages') or [])]
    tiers = res.get('tiers') or {}
    ea = cg.get('evidence_answer') or {}
    gate = cg.get('evidence_gate') or {}
    return {
        'document_mode': bool(pr.get('document')), 'procedure': pr.get('procedure'),
        'applied_filters': applied,
        'date_filter': {'applied': bool(f.get('date_from') or f.get('date_to')), 'source': dates.get('period_source'),
                        'event_years_in_document_not_used_as_filter': dates.get('event_years') or []},
        'auto_norm_filter': (res.get('auto_norm') or {}).get('query_suffix', '').strip(' ()') or None,
        'auto_norm_rejected': bool(res.get('auto_norm_rejected')),
        'conditions': [{'prop': c.get('prop'), 'want': c.get('want'), 'mode': c.get('mode')} for c in pr.get('conditions') or []],
        'funnel': funnel,
        'tiers': {'exact': tiers.get('n_exact'), 'potential': tiers.get('n_potential'), 'incompatible': tiers.get('n_incompatible')},
        'evidence': {'candidates_shown_hits': len(res.get('hits') or []), 'candidates_shown_potential': len(res.get('unverified') or []),
                     'cited_with_verified_fulltext': gate.get('cited_with_verified_fulltext'),
                     'docs_considered_for_quotes': ea.get('docs_considered'),
                     'quotes_after_verification': len(rep.get('sources') or []),
                     'distinct_source_decisions': len({x['doc_id'] for x in rep.get('sources') or []}),
                     'removed_by_verification': len(ea.get('problems') or []),
                     'refused': bool(rep.get('refusal'))},
        'raw_text_recorded': False}


def _unc(unc: dict) -> dict | None:
    if not unc:
        return None
    smp = {k: v for k, v in (unc.get('sample') or {}).items() if k != 'doc_ids'}
    out = {'sample': smp or None}
    scope = unc.get('scope') or {}
    out['scope'] = scope or None
    if unc.get('summary') and scope and not scope.get('specific', True):
        # V27.0.1-hf3: вибірку визначено лише видом судочинства — показник НЕ для предмета заяви: оцінку заяви відкладено,
        # загальний показник виду судочинства показується окремо з явною позначкою
        out.update(n_known=None, U_P=None,
                   note='оцінку для цієї заяви відкладено до уточнення вибірки: ' + scope.get('label', ''),
                   general_indicator=dict(unc['summary'], label=scope.get('label'), n_category=scope.get('n_category')))
    elif unc.get('summary'):
        out.update(unc['summary'])
    else:                                     # за недостатніх даних — відсутність оцінки, а не нуль
        out.update(n_known=unc.get('n_known'), U_P=None, note='оцінки немає: відомих результатів менше 30')
    sens = unc.get('sensitivity_with_potential_matches')
    if sens:
        out['sensitivity_with_potential_matches'] = {'n_added': sens.get('n_potential_verified_added'),
                                                      'values': sens.get('values'), 'note': sens.get('note')}
    return out


def report_filename(rep: dict) -> str:
    """Назва файлу звіту — без даних документа: дата аналізу й перші 8 символів SHA-256 файлу."""
    sha = ((rep.get('input') or {}).get('sha256') or '')[:8] or 'report'
    return f'JuriMetrics_звіт_PDF_{time.strftime("%Y%m%d")}_{sha}.html'


def render_text(rep: dict) -> str:
    """Готовий звіт як простий текст — ті самі розділи, що на екрані десктопа й у вебі."""
    out = [f'JuriMetrics · {TITLE_REPORT}', f'версія звіту: {rep.get("version")}; статус: {rep.get("status")}', '']
    for title, lines in view_sections(rep):
        out.append(title)
        out += [f'  • {ln}' for ln in lines]
        out.append('')
    out.append(DISCLAIMER_REPORT)
    return '\n'.join(out) + '\n'


def render_html(rep: dict) -> str:
    """Готовий звіт як самодостатній HTML (без скриптів і зовнішніх ресурсів) — для перегляду й друку на показі."""
    from html import escape
    st = {'answered': 'є перевірені джерела', 'refused': 'висновку немає — див. причину'}.get(rep.get('status'), rep.get('status'))
    style = """
        :root{color-scheme:light}
        *{box-sizing:border-box}
        body{margin:0;background:#f3ede2;color:#1f2a44;font:15px/1.57 "Segoe UI",Arial,sans-serif}
        .report{width:min(100% - 32px,900px);margin:32px auto 48px;background:#fffdf8;border:1px solid #ded3c4;border-radius:9px;overflow:hidden}
        .report-header{padding:clamp(24px,5.8vw,54px);background:#1f2a44;color:#fff8eb;border-top:4px solid #c6a75e}
        h1,h2{font-family:Georgia,"Times New Roman",serif}
        h1{margin:0;font-size:clamp(27px,4.5vw,43px);line-height:1.15;letter-spacing:-.035em}
        .report-header p{margin:13px 0 0;color:#e8dcc8;font-size:13px}
        .report-section{padding:18px 0;border-bottom:1px solid #ded3c4;margin:0}
        h2{margin:0 0 8px;font-size:21px;line-height:1.35;break-after:avoid}
        .report-content{padding:9px clamp(20px,5.8vw,54px) 28px}
        ul{margin:0;padding-inline-start:18px}
        li{margin:4px 0;overflow-wrap:anywhere;break-inside:avoid}
        li::marker{color:#8a6828}
        .report-footer{margin:19px 0 0;color:#515a6a;font-size:13px}
        @media print{
            @page{margin:14mm}
            body{background:#fff;color:#111;font-size:10pt}
            .report{width:auto;margin:0;border:0;border-radius:0;overflow:visible}
            .report-header{padding:8pt 0 12pt;background:#fff;color:#1f2a44;border-top:2pt solid #8a6828}
            .report-header p,.report-footer{color:#444;font-size:8.5pt}
            h1{font-size:24pt}
            h2{font-size:14pt}
            .report-content{padding:0}
            .report-section{padding:8pt 0}
        }
    """
    parts = ['<!DOCTYPE html><html lang="uk"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f'<title>JuriMetrics · {escape(TITLE_REPORT)}</title>',
             f'<style>{style}</style></head><body><main class="report"><header class="report-header">',
             f'<h1>JuriMetrics · {escape(TITLE_REPORT)}</h1>',
             f'<p>Версія звіту {escape(str(rep.get("version")))} · статус: {escape(str(st))} · '
             f'сформовано {escape(time.strftime("%d.%m.%Y %H:%M"))}</p></header><div class="report-content">']
    for title, lines in view_sections(rep):
        items = ''.join(f'<li>{escape(str(line))}</li>' for line in lines)
        parts.append(f'<section class="report-section"><h2>{escape(title)}</h2><ul>{items}</ul></section>')
    parts.append(f'<p class="report-footer">{escape(DISCLAIMER_REPORT)}</p></div></main></body></html>')
    return ''.join(parts)


def report_data_uri(rep: dict) -> str:
    """Веб: посилання «Завантажити звіт» без збереження на сервері — звіт вбудовано в саму сторінку відповіді."""
    import base64
    return 'data:text/html;charset=utf-8;base64,' + base64.b64encode(render_html(rep).encode('utf-8')).decode('ascii')


TITLE_REPORT = 'Аналіз позовної заяви (PDF)'
DISCLAIMER_REPORT = ('Звіт сформовано автоматично з повних текстів рішень ЄДРСР підтвердженого походження; цитати дослівні й '
                     'звірені (позиція + SHA-256). Це добірка судової практики, а не юридична консультація. Сам PDF не '
                     'зберігався: у звіті лише витягнуті поля й SHA-256 файлу.')


def canonical(rep: dict) -> str:
    """Порівнюваний вигляд звіту (без часу виконання) — для перевірки однаковості вебу й десктопа."""
    r = {k: v for k, v in rep.items() if k != 'timing'}
    return json.dumps(r, ensure_ascii=False, sort_keys=True, default=str)


def _clarify_line(x) -> str | None:
    """«Що варто уточнити»: назва обставини людською мовою й очікуване зменшення невизначеності; обставини, що нічого
    не змінюють (очікуване зменшення < 0,001), не показуються (раніше — сирі словники з нульовим ефектом)."""
    if not isinstance(x, dict):
        return str(x)
    gain = x.get('expected_entropy_reduction')
    if gain is not None and gain < 0.001:
        return None
    lbl = x.get('label')
    if not lbl:
        try:
            from jurimetrics_ai.legal27.reasoning import fact_label
            lbl = fact_label(x.get('fact'))
        except Exception:  # noqa: BLE001
            lbl = None
    lbl = lbl or str(x.get('fact'))
    sup = (f'; трапляється в {x["subject_support"]} з {x["subject_n"]} знайдених рішень за предметом'
           if x.get('subject_n') else '')
    return f'{lbl}' + (f' — очікуване зменшення невизначеності {gain:.3f}' if gain is not None else '') + sup


def jui_lines(un: dict, *, of: str = 'цієї заяви') -> list[str]:
    """V27.0.1-hf4: ОДНАКОВИЙ текст блоку JUI для PDF-звіту й десктопного текстового аналітика (вхід — результат _unc).
    of — «цієї заяви» (PDF) або «цього запиту» (текстовий аналітик)."""
    sm = un.get('sample') or {}
    ln = [(f'вибірка: усі точні збіги з підтвердженим походженням — {sm.get("n_verified")}; відомий результат — '
           f'{sm.get("n_known")}, невідомий — {sm.get("n_unknown")}, конфлікт мітки — {sm.get("n_label_conflicts_excluded")} '
           f'(невідомі + конфлікти: {(sm.get("unknown_share") or 0):.0%}); потенційні збіги поза оцінкою: '
           f'{sm.get("potential_matches_excluded") or 0}') if sm else 'вибірки немає']
    if un.get('U_P') is not None and un.get('U_P_cri95'):
        ln.append(f'U_P = {un["U_P"]} [{un["U_P_cri95"][0]}; {un["U_P_cri95"][1]}], U_D = {un.get("U_D")}, n = {un.get("n_known")}, '
                  f'n_eff = {un.get("n_eff_kish")}, K = {un.get("K")}, межі Манскі {un.get("manski_H")}')
        if un.get('single_known_class'):
            ln.append('відомий лише один результат: K взято з таксономії категорії; межі Манскі показують, наскільки '
                      'невідомі результати можуть змінити оцінку')
    elif un.get('note'):
        ln.append(un['note'].replace('цієї заяви', of))
    gi = un.get('general_indicator')
    if gi and gi.get('U_P_cri95'):
        ln.append(f'загальний показник виду судочинства (НЕ для {of}): U_P = {gi["U_P"]} '
                  f'[{gi["U_P_cri95"][0]}; {gi["U_P_cri95"][1]}], n = {gi.get("n_known")}, K = {gi.get("K")} — {gi.get("label")}')
    if un.get('sensitivity_with_potential_matches'):
        sv = un['sensitivity_with_potential_matches']
        v = sv.get('values') or {}
        ln.append(f'чутливість (+{sv.get("n_added")} потенційних збігів, НЕ основний результат): U_P = {v.get("U_P")}')
    return ln


def view_sections(rep: dict) -> list[tuple[str, list[str]]]:
    """Однаковий текстовий вигляд для обох інтерфейсів: [(заголовок, [рядки])]."""
    out = []
    if rep.get('status') == 'rejected_input':
        return [('Файл не прийнято', [rep['error']['message']])]
    if rep.get('status') == 'error':
        return [('Помилка', [rep['error']['message']])]
    inp = rep.get('input') or {}
    c = rep.get('claim') or {}
    out.append(('Документ', [f'сторінок: {inp.get("pages")}, символів тексту: {inp.get("chars")} (текстовий шар є)',
                             f'SHA-256 файлу: {inp.get("sha256")}',
                             'Сирий документ НЕ збережено: ні в історії, ні в журналах, ні в корпусі.',
                             f'предмет: {c.get("subject") or "не визначено"}',
                             'сторони: ' + (', '.join(c.get('roles_present') or []) or 'не позначено') + ' (персональні дані не показуються)',
                             f'вимог у прохальній частині: {len(c.get("requests") or [])}; додатків: {c.get("attachments_listed")}']
                + [f'увага: {w}' for w in rep.get('warnings') or []]))
    out.append(('Витягнуті факти (' + str(rep.get('facts_kind')) + ')',
                [f'{f["label"]} — {f["value"]}' for f in rep.get('facts') or []] or ['фактів, відомих онтології, не розпізнано']))
    hl = []
    for h in rep.get('hypotheses') or []:
        line = f'{h["norm"]}' + (f' «{h["title"]}»' if h.get('title') else '') + f' — {h["source"]} [{h["type"]}]'
        if h.get('p_association') is not None:
            line += f'; асоціація {h["p_association"]:.0%} (не ймовірність виграти справу)'
        if h.get('argumentation'):
            line += f'; аргументація: {h["argumentation"]}'
        if h.get('elements_missing'):
            line += '; бракує в описі: ' + '; '.join(h['elements_missing'][:3])
        hl.append(line)
    out.append(('Правові гіпотези (не висновок)', hl or ['гіпотез немає']))
    if rep.get('excluded_hypotheses'):
        out.append(('Гіпотези інших видів судочинства — НЕ застосовано',
                    [f'{x.get("norm")} — {x.get("reason")}' for x in rep['excluded_hypotheses'][:10]]))
    if rep.get('unknown_facts_to_clarify'):
        cl = [_clarify_line(x) for x in rep['unknown_facts_to_clarify']]
        cl = [x for x in cl if x]
        if cl:
            out.append(('Що варто уточнити', cl))
    out.append(('Перевірені джерела (дослівні цитати)',
                [f'ЄДРСР {s["doc_id"]}' + (f', справа № {s["case"]}' if s.get('case') else '')
                 + f' [{s["start"]}–{s["end"]}, SHA-256 {s["text_sha256"][:12]}…]: «{s["quote"][:300]}»'
                 for s in rep.get('sources') or []] or ['немає']))
    if rep.get('refusal'):
        r = rep['refusal']
        out.append(('Висновку немає — причина', [r['reason']] + [f'бракує: {m}' for m in r.get('missing') or []]
                    + [f'утримано: {w["claim"]} — {w["basis"]}' for w in r.get('withheld_conclusions') or []]))
    un = rep.get('uncertainty') or {}
    if un:
        out.append(('Невизначеність практики (JUI-27)', jui_lines(un)))
    st_ = rep.get('search_trace') or {}
    if st_:
        df = st_.get('date_filter') or {}
        out.append(('Траса пошуку (без тексту документа)', [
            f'вид судочинства: {st_.get("procedure") or "не визначено"}; фільтри: '
            + (', '.join(f'{k}={v}' for k, v in (st_.get('applied_filters') or {}).items() if k != 'levels') or 'лише рівень даних'),
            'фільтр дати: ' + ('застосовано (' + str(df.get('source')) + ')' if df.get('applied') else 'не застосовано')
            + (f'; роки подій у документі (не фільтр): {", ".join(map(str, df.get("event_years_in_document_not_used_as_filter")))}'
               if df.get('event_years_in_document_not_used_as_filter') else ''),
            'етапи: ' + ' → '.join(f'{x["stage"]} {x["n"]}' for x in st_.get('funnel') or []),
            'докази: ' + ', '.join(f'{k} {v}' for k, v in (st_.get('evidence') or {}).items())]))
    tr = rep.get('trace') or {}
    out.append(('Траса', [f'навчені компоненти: {", ".join(tr.get("trained_components") or []) or "немає"}',
                          f'правила / математика: {", ".join(tr.get("rule_or_math_components") or [])}',
                          'генеративна модель: не використовується']))
    return out
