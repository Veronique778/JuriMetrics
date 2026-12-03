"""JuriMetrics 23.0 — AI-аналітик v23: надбудова над аналітиком v22 (пошук L1–L6, стани фактів, статистика з ДІ).

Що додає v23 до кожної відповіді:
  1. Основа даних — окремі лічильники (офіційні метадані / доступні повні тексти / оброблені / з результатом / вибірка /
     архів legacy) і явна позначка, чи спирається відповідь лише на метадані.
  2. Правова частина — посилання на БУДЬ-ЯКУ статтю будь-якого акта (універсальний парсер), текст статті з
     імпортованої нормативної бази й застосовність редакції; гіпотези кваліфікації, якщо норму не названо;
     ознаки, яких бракує в описі (з диспозиції статті).
  3. П'ять рівнів результатів: VERIFIED / EXTRACTED / POTENTIAL / INSUFFICIENT DATA / LEGALLY INCOMPATIBLE.
  4. Відбір рішень за будь-якою статтею: з текстом — за посиланнями в тексті, без тексту — за офіційною категорією
     справи, зіставленою з назвою статті (такі рішення — лише потенційно релевантні).
  5. Аналітика метаданих (форми документів, тривалість, неоднорідність судів), якщо повних текстів немає.
  6. Для кримінальних описів — ознаки кваліфікації (форма вини, мотив, ролі, наслідки, кваліфікуючі, ст. 66/67 КК).
"""
from __future__ import annotations

import re

from jurimetrics_ai.autonomous_engine.text import content_stems

TIERS5 = [('VERIFIED', 'перевірено експертом'),
          ('EXTRACTED', 'витягнуто автоматично з повного тексту'),
          ('POTENTIAL', 'потенційно релевантне (частина умов не перевірена)'),
          ('INSUFFICIENT_DATA', 'недостатньо даних (лише метадані, без тексту)'),
          ('LEGALLY_INCOMPATIBLE', 'юридично несумісне')]
_OLD_CODES = {'8073-10', '2341-14', '435-15', '1618-15', '4651-17', '2747-15', '1798-12', '2947-14', '322-08', '2755-17'}


def tier5(hit: dict, verified_links: set | None = None) -> str:
    if hit.get('tier') == 'incompatible':
        return 'LEGALLY_INCOMPATIBLE'
    if (hit.get('text_level') or 'none') == 'none':
        return 'INSUFFICIENT_DATA'
    if hit.get('tier') == 'exact':
        # VERIFIED — лише якщо результат / факти перевірив експерт; перевірена прив'язка тексту підтверджує ідентичність
        # документа, але не правильність автоматично витягнутих фактів
        if str(hit.get('outcome_verified') or '').startswith('expert'):
            return 'VERIFIED'
        return 'EXTRACTED'
    return 'POTENTIAL'


def decisions_for_ref(db, nreg: str, article: str, part: str = '', *, levels=('official_metadata',), limit: int = 5000) -> dict:
    """Рішення за будь-якою статтею: (а) з текстом — посилання в тексті; (б) без тексту — офіційна категорія ↔ назва статті."""
    from .lawbase import CODE_ABBREVIATIONS
    lv = ','.join('?' * len(levels))
    q = (f'SELECT DISTINCT d.id FROM decision_legal_references x JOIN legal_references r ON r.id=x.reference_id '
         f'JOIN decisions d ON d.id=x.decision_id WHERE r.act_key=? AND r.article=? AND d.has_text=1 AND d.data_level IN ({lv})')
    args = [nreg, article, *levels]
    if part:
        q += " AND (r.part=? OR r.part='')"
        args.append(part)
    count_q = q.replace('SELECT DISTINCT d.id', 'SELECT count(DISTINCT d.id)', 1)
    # The ID list is bounded for responsiveness, but the displayed number of
    # matching court decisions must be the FULL count (not the list length).
    confirmed_count = int(db.scalar(count_q, args) or 0)
    text_ids = [r['id'] for r in db.rows(q + ' LIMIT ?', args + [max(0, limit)])]
    primary = int(db.scalar(count_q + " AND x.role='primary'", args) or 0)
    code = CODE_ABBREVIATIONS.get(nreg, (nreg,))[0]
    cats = db.rows('SELECT category_code, category_name, method, confirmed FROM norm_category_map WHERE norm_code=? AND article=? '
                   'AND confirmed >= 0', (code, article))
    meta_n = 0
    if cats:
        cc = [c['category_code'] for c in cats]
        meta_n = int(db.scalar(f'SELECT count(*) FROM decisions WHERE has_text=0 AND data_level IN ({lv}) AND category_code IN '
                               f'({",".join("?" * len(cc))})', [*levels, *cc]) or 0)
    return {'text_confirmed': confirmed_count, 'text_primary': primary, 'text_ids': text_ids, 'text_ids_limited': confirmed_count > len(text_ids), 'metadata_potential': meta_n,
            'categories': cats,
            'explain': ('з текстом — норму названо в тексті рішення (цитата збережена); без тексту — офіційна категорія справи '
                        'відповідає назві статті: такі рішення лише ПОТЕНЦІЙНО релевантні (частину статті й факти не перевірено)')}


def missing_elements(db, nreg: str, article: str, description: str, limit: int = 8) -> list[str]:
    """Слова диспозиції статті (перша частина), яких немає в описі, — як підказка «що уточнити», а не як вимога."""
    from .lawbase import find_article
    a = find_article(db, nreg, article)
    if not a or not a.get('provisions'):
        return []
    disp = next((p['text'] for p in a['provisions'] if p['text']), '') or ''
    disp = re.split(r"\b(?:тягне|тягнуть|карається|караються)\b", disp)[0]
    have = set(content_stems(description)) | set(content_stems(' '.join(_expand(description))))
    out = []
    for w in re.findall(r"[А-ЯІЇЄҐа-яіїєґ'’ʼ-]{5,}", disp):
        st = content_stems(w)
        if st and st[0] not in have and w.casefold() not in out and w.casefold() not in _STOP_MISSING:
            out.append(w.casefold())
        if len(out) >= limit:
            break
    return out


_STOP_MISSING = {'іншого', 'інших', 'іншої', 'такій', 'такого', 'випадків', 'встановлених', 'відповідно', 'передбачених',
                 'зазначених', 'вчинення', 'вчинене', 'особою', 'особами', 'якщо', 'також', 'кодексом', 'законом', 'статтею',
                 'частиною', 'порядку', 'зобов\'язаний', 'зобов’язаний', 'право', 'права', 'обов\'язків'}


def _expand(text):
    from .qualify import expand_query
    return expand_query(text)


def legal_block(corpus, question: str, *, on_date: str | None = None, levels=('official_metadata',)) -> dict:
    from .lawbase import coverage, find_article
    from .qualify import DISCLAIMER, hypotheses
    from .refs import ReferenceParser
    db = corpus.db
    cov = coverage(db)
    parser = ReferenceParser.from_db(db)
    refs = [r for r in parser.parse(question)]
    named = []
    for r in refs:
        item = {'label': r.label, 'raw': r.raw, 'nreg': r.act_key, 'article': r.article, 'part': r.part, 'resolution': r.resolution,
                'raw_act': r.raw_act}
        if r.act_key:
            a = find_article(db, r.act_key, r.article, on_date=on_date)
            if a:
                v = a.get('version') or {}
                part_text = ''
                for p in a.get('provisions') or []:
                    if (r.part and p['part'] == r.part) or (not r.part and p['text']):
                        part_text = p['text']
                        break
                item.update(title=a['title'], act_title=a['act_title'], applicability=a['applicability'], applicability_note=a['note'],
                            text=(part_text or (v.get('text') or ''))[:1500], edition=v.get('edition_date'),
                            excluded=v.get('status') == 'excluded')
            else:
                item['note'] = ('статті немає в імпортованій нормативній базі' if cov['articles'] else
                                'нормативну базу не імпортовано — текст статті недоступний')
            item['decisions'] = decisions_for_ref(db, r.act_key, r.article, r.part, levels=levels)
        else:
            item['note'] = ('акт не визначено: ' + (r.raw_act or 'кодекс / закон не названо')) if r.resolution != 'context' else \
                'посилання «цього Кодексу» без контексту'
        named.append(item)
    hyp = None
    substantive_named = [x for x in named if x.get('nreg') and x['nreg'] not in {'4651-17', '1618-15', '1798-12', '2747-15'}]
    unresolved_named = [x for x in named if not x.get('nreg') and x.get('article') and x.get('raw_act')
                        and x.get('resolution') != 'context']
    if not substantive_named and unresolved_named:
        # Аудит 2026-11-09: користувач НАЗВАВ статтю конкретного акта, але акт не знайдено в нормативній базі. Раніше тоді
        # пропонувалися «гіпотези кваліфікації» з інших кодексів (напр. на «ст. 16 Закону про захист прав споживачів» —
        # статті КУпАП про повноваження органів), що підміняло названу норму нерелевантними.
        hyp = {'candidates': [], 'status': ('названо ' + ', '.join(x['label'] for x in unresolved_named[:3]) +
                                            ', але цей акт не знайдено в імпортованій нормативній базі — гіпотези з інших актів '
                                            'не пропонуються. Імпортуйте пакет законів («Нормативна база») або уточніть назву акта.')}
    elif not substantive_named and len((question or '').strip()) >= 4:
        hyp = hypotheses(db, question, limit=5, profile_dir=getattr(corpus, 'profile_dir', None))
        for h in hyp.get('candidates', [])[:3]:
            h['decisions'] = decisions_for_ref(db, h['nreg'], h['article'], levels=levels)
            h['missing'] = missing_elements(db, h['nreg'], h['article'], question)
    elif substantive_named:
        x = substantive_named[0]
        x['missing'] = missing_elements(db, x['nreg'], x['article'], question)
    crim = None
    acts = {x.get('nreg') for x in named} | {h['nreg'] for h in (hyp or {}).get('candidates', [])[:2]}
    if '2341-14' in acts or re.search(r"злочин|кримінальн|вирок|обвинувач|підозр", question, re.I):
        from .criminal import extract
        crim = extract(question)
    return {'coverage': cov, 'named': named, 'hypotheses': hyp, 'criminal': crim, 'disclaimer': DISCLAIMER,
            'note': '' if cov['articles'] else 'Нормативну базу не імпортовано («Нормативна база» → «Імпортувати вбудований знімок»).'}


def _count_sample_fulltexts(db, ids) -> int:
    """Count every unique sample ID; SQLite variable limits differ across installs.

    Earlier builds counted only the first 900 IDs, which understated evidence
    coverage for large research samples (and could falsely mark it metadata-only).
    """
    unique_ids = list(dict.fromkeys(x for x in ids if x is not None))
    total = 0
    for start in range(0, len(unique_ids), 800):
        chunk = unique_ids[start:start + 800]
        marks = ','.join('?' for _ in chunk)
        total += int(db.scalar(f'SELECT count(*) FROM decisions WHERE has_text=1 AND id IN ({marks})', chunk) or 0)
    return total


AUTO_MIN_SITUATION = 2.0      # мінімальна вага типової ситуації, щоб автоматично застосувати статтю до пошуку
AUTO_MIN_NEURAL_P = 0.6       # мінімальна імовірність нейромережі JM-Neural для того самого


# V27.0.1-hf2: які норми сумісні з видом судочинства документа. Позов (цивільний / господарський) не може ґрунтуватися на
# КК / КПК / КУпАП; адміністративний позов може оскаржувати постанову за КУпАП, але не кримінальну кваліфікацію.
_INCOMPATIBLE = {'civil': {'criminal', 'admin_offence'}, 'commercial': {'criminal', 'admin_offence'},
                 'administrative': {'criminal'}}


def procedure_compatible(procedure: str | None, norm_category: str | None) -> bool:
    if not procedure or not norm_category:
        return True
    return norm_category not in _INCOMPATIBLE.get(procedure, set())


def _code_of(x: dict) -> str:
    """Кодекс гіпотези: act_short («КК», «СК») або скорочення з назви акта."""
    a = (x.get('act_short') or '').strip()
    if a:
        return a
    import re as _re
    m = _re.search(r'\b(КУпАП|КПК|КК|ЦПК|ЦК|СК|ЖК|ЗК|КЗпП|ГПК|ГК|КАС|ПК|МК)\b', str(x.get('act') or ''))
    return m.group(1) if m else ''


def _filter_legal_by_procedure(legal: dict, procedure: str) -> None:
    """V27.0.1-hf2: гіпотези JM-Legal іншого виду судочинства для документа (напр. ст. 185 КК для позову про аліменти)
    не показуються як гіпотези — вони переносяться до excluded_other_procedure з причиною (не приховуються)."""
    from jurimetrics_ai.legal22.categories import from_norm_code
    hyp = (legal or {}).get('hypotheses') or {}
    keep, out = [], []
    for c in hyp.get('candidates') or []:
        cat = from_norm_code(_code_of(c))
        if procedure_compatible(procedure, cat):
            keep.append(c)
        else:
            out.append({'norm': f'ст. {c.get("article")} {c.get("act") or _code_of(c)}'.strip(), 'norm_category': cat,
                        'basis': c.get('basis'), 'reason': f'інший вид судочинства ({cat}) для документа виду «{procedure}»'})
    if out:
        hyp['candidates'] = keep
        hyp['excluded_other_procedure'] = out


AUTO_RELAX_MIN = 2        # V27.0.1-hf6: мінімум точних збігів, за якого автоматична стаття лишається фільтром пошуку


def auto_norm(corpus, question: str) -> dict | None:
    """v23.1: якщо статтю в запиті НЕ названо, а опис однозначно відповідає типовій ситуації (або нейромережа JM-Neural
    впевнена), стаття-гіпотеза застосовується до пошуку й статистики — з явною позначкою у відповіді."""
    from ..legal22.norms_map import norms_in
    from .qualify import hypotheses
    from .refs import ReferenceParser
    from .situations import QUERY_FORM
    q = (question or '').strip()
    if len(q) < 4 or norms_in(q):
        return None
    try:
        if any(r.article for r in ReferenceParser.from_db(corpus.db).parse(q)):
            return None
        hyp = hypotheses(corpus.db, q, limit=3, profile_dir=getattr(corpus, 'profile_dir', None))
    except Exception:  # noqa: BLE001 — без нормативної бази автоматичної статті немає
        return None
    c = (hyp.get('candidates') or [None])[0]
    if not c or c.get('act_short') not in QUERY_FORM:
        return None
    strong = bool(c.get('situation')) and c['score'] >= AUTO_MIN_SITUATION
    if not (strong or c.get('neural_p', 0) >= AUTO_MIN_NEURAL_P):
        return None
    return {'nreg': c['nreg'], 'article': c['article'], 'act': c['act'], 'act_short': c['act_short'], 'title': c['title'],
            'basis': c['basis'], 'alternatives': [f'ст. {x["article"]} {x["act"]}' for x in (hyp.get('candidates') or [])[1:3]],
            'query_suffix': f' (ст. {c["article"]} {QUERY_FORM[c["act_short"]]})'}


def _category_hypothesis(profile, question: str) -> dict | None:
    """V26.1: гіпотеза категорії від НАВЧЕНОЇ моделі. Якщо чистий кандидат JM-Deep (категорія) явно підвищено командою
    promote — використовується він; інакше — активна JM-Neural. Результат позначає модель і статус аудиту її вибірки."""
    from jurimetrics_ai.legal24.model_registry import verification_of
    out, kind = None, 'neural'
    try:
        from jurimetrics_ai.legal26.deep_kinds import KINDS
        out = KINDS['deep_category'].predict(profile, question)
        if out is not None:
            kind = 'deep_category'
            out['model_name'] = 'JM-Deep (категорія) — ' + str(out.get('model') or '')
    except Exception:  # noqa: BLE001 — без torch / без підвищеного кандидата працює JM-Neural
        out = None
    if out is None:
        from .neural23 import predict as _neural_predict
        out = _neural_predict(profile, question)
        if out is not None:
            out['model_name'] = 'JM-Neural'
        else:
            from .neural23 import status as _nst
            st = _nst(profile)
            if st.get('verified_only_blocked'):
                return {'model_name': 'JM-Neural', 'model_id': st.get('model_id'), 'candidates': [], 'blocked': True,
                        'status': st.get('note'), 'kind': 'neural', 'verification': 'not_fully_verified'}
    if out and out.get('model_id'):
        v = verification_of(profile, kind, out['model_id'])
        out['verification'] = ('not_audited' if not v else 'fully_verified' if v.get('fully_verified') else 'not_fully_verified')
        out['kind'] = kind
    return out


def ask(corpus, question: str, *, owner_id: int, mode: str = 'lightweight', official_only: bool = True,
        ephemeral: bool = False, document: bool = False, search_period: tuple | None = None,
        procedure: str | None = None) -> dict:
    """document/search_period/procedure (V27.0.1-hf2) — аналіз завантаженого документа: роки в тексті є датами подій,
    період пошуку задається лише явно; вид судочинства — з типу документа; норми інших видів судочинства не стають
    автоматичним фільтром пошуку (див. legal22.analyst.date_scope і legal27.claim_report)."""
    from .metastats import analyze as meta_analyze
    from .sources import counters
    from .ddl import ensure_query_indexes
    idx = ensure_query_indexes(corpus.db)      # одноразово: покривний індекс + статистика планувальника (швидкодія)
    # V26.3: контекст багатокрокового діалогу — уточнення / виправлення аналізуються разом з попереднім описом
    original_question, dlg = question, None
    try:
        from jurimetrics_ai.legal26 import dialogue as _dlg
        from jurimetrics_ai.legal22.analyst import is_smalltalk as _small
    except Exception:  # noqa: BLE001
        _dlg, _small = None, None
    try:
        if _dlg is not None and not ephemeral and not (_small and _small(question)):
            dlg = _dlg.turn(owner_id, question)
            if dlg['kind'] in ('refinement', 'correction'):
                question = dlg['effective_question']
    except Exception:  # noqa: BLE001 — контекст не зриває відповідь
        dlg = None
    auto = None
    try:
        auto = auto_norm(corpus, question)
    except Exception:  # noqa: BLE001
        auto = None
    auto_rejected = None
    if auto and document and procedure:
        from jurimetrics_ai.legal22.categories import from_norm_code
        cat = from_norm_code(auto.get('act_short') or '')
        if cat and not procedure_compatible(procedure, cat):
            auto_rejected = dict(auto, reason=f'норма іншого виду судочинства ({cat}) для документа виду «{procedure}» — '
                                              'не застосовано як фільтр')
            auto = None
    official_only = True  # caller/query cannot override verified-source mode
    res = corpus.analyst.ask(question + (auto['query_suffix'] if auto else ''), owner_id=owner_id, mode=mode,
                             official_only=True, ephemeral=ephemeral, document=document, search_period=search_period,
                             procedure=procedure)
    if auto and not document:
        # V27.0.1-hf6: автоматична (НЕ названа користувачем) стаття — гіпотеза системи правил. Якщо як жорсткий фільтр
        # («категорія + основна норма») вона лишає < 2 рішень, пошук повторюється БЕЗ неї; це видно в трасі й у відповіді.
        # Раніше «звільнив працівника… не виплатив зарплату» → ст. 116 КЗпП як основна норма → 0 рішень → відмова, хоча
        # рішення про невиплату зарплати (ст. 41 КУпАП) і про залиття квартири в корпусі є.
        def _n(r):
            t = r.get('tiers') or {}
            return int(t.get('n_exact') or 0), int(t.get('n_potential') or 0)
        n_with = _n(res)
        if n_with[0] < AUTO_RELAX_MIN:
            alt = corpus.analyst.ask(question, owner_id=owner_id, mode=mode, official_only=True, ephemeral=ephemeral,
                                     document=document, search_period=search_period, procedure=procedure)
            n_wo = _n(alt)
            if not alt.get('smalltalk') and sum(n_wo) > sum(n_with):
                info = {'norm': f'ст. {auto["article"]} {auto["act"]}', 'title': auto.get('title'), 'basis': auto.get('basis'),
                        'exact_with_filter': n_with[0], 'potential_with_filter': n_with[1],
                        'exact_without_filter': n_wo[0], 'potential_without_filter': n_wo[1],
                        'reason': f'як фільтр пошуку стаття лишала {n_with[0]} точних збігів (потрібно ≥ {AUTO_RELAX_MIN}) — '
                                  'пошук повторено без автоматичної статті'}
                res, auto = alt, None
                res['auto_norm_relaxed'] = info
    if auto_rejected:
        res['auto_norm_rejected'] = auto_rejected
    res['question'] = original_question
    if dlg is not None:
        res['dialogue'] = dlg
        if question != original_question:
            res['effective_question'] = question
    if res.get('smalltalk'):
        return res                       # привітання / порожній запит — миттєва відповідь без аналізу бази
    if auto:
        res['auto_norm'] = auto
    db = corpus.db
    try:
        flt = res['parsed']['filters']
        levels = ('official_metadata',)
        res['legal'] = legal_block(corpus, question, levels=levels)
        if document and procedure:
            _filter_legal_by_procedure(res['legal'], procedure)
    except Exception as exc:  # noqa: BLE001 — правова частина не повинна зривати основну відповідь
        res['legal'] = {'error': f'{type(exc).__name__}: {exc}', 'named': [], 'hypotheses': None}
    # v23.1: гіпотеза офіційної категорії від власної нейромережі JM-Neural (лише якщо її увімкнено критеріями)
    try:
        res['neural'] = _category_hypothesis(corpus.profile_dir, question)
    except Exception as exc:  # noqa: BLE001 — збій моделі не зриває відповідь
        res['neural'] = {'error': f'{type(exc).__name__}: {exc}', 'candidates': []}
    # Avoid an unused full-table scan of verified links on every AI question.
    groups = {k: [] for k, _ in TIERS5}
    seen_decisions = set()
    for h in (res.get('hits') or []) + (res.get('unverified') or []) + (res.get('related') or []):
        t = tier5(h)
        h['tier5'] = t
        # One decision can surface in several result lists; count its evidence
        # tier only once rather than inflating totals shown to a researcher.
        decision_id = h.get('id') or h.get('decision_id')
        if decision_id is not None:
            key = str(decision_id)
            if key in seen_decisions:
                continue
            seen_decisions.add(key)
        groups[t].append(h)
    shown = {k: len(v) for k, v in groups.items()}
    totals = (res.get('tiers') or {}).get('tier5_totals')
    if isinstance(totals, dict):
        # Аудит 2026-11-09: раніше «Рівні результатів» дорівнювали кількості ПОКАЗАНИХ рядків (до 30 у групі), тож на
        # великій базі заключення занижувало кількість знайдених рішень рівно до ліміту відображення.
        counts = {k: int(totals.get(k, 0)) for k, _ in TIERS5}
    else:
        counts = shown
    coverage = (res.get('funnel') or {}).get('coverage') or res.get('coverage') or {}
    res['tiers5'] = {'counts': counts, 'shown': shown, 'labels': dict(TIERS5),
                     'truncated': any(counts[k] > shown[k] for k in counts), 'coverage': coverage}
    n_sample = res.get('sample', {}).get('n')
    c = counters(corpus, sample_n=n_sample)
    ids = res.get('sample', {}).get('ids') or []
    # кількість з текстом — за ВСІМА точними збігами (ID у відповіді зберігаються лише до 5000)
    with_text = res.get('sample', {}).get('n_with_text')
    if with_text is None:
        with_text = _count_sample_fulltexts(db, ids)
    metadata_only = c['available_fulltext'] == 0 or (not with_text and not groups['EXTRACTED'] and not groups['VERIFIED'])
    res['data_basis'] = dict(c, metadata_only=metadata_only, sample_with_text=with_text,
                             note=('Повних текстів у вибірці немає: відповідь спирається ЛИШЕ на офіційні метадані. Результати справ, '
                                   'факти й докази без текстів не визначаються; імпортуйте повні тексти («Повні тексти»).'
                                   if metadata_only else 'Висновки щодо фактів і результатів — лише з оброблених повних текстів.'))
    # фінальний аудит 2026-11-09 (D3): дата офіційного зрізу й попередження про можливу застарілість
    try:
        from ..legal22.diagnostics import _meta_get
        from ..legal22.online_update import freshness
        res['data_basis']['official_as_of'] = freshness((_meta_get(db, 'official_last_sync') or {}).get('at'),
                                                        (_meta_get(db, 'official_last_confirmed') or {}).get('at'))
    except Exception as exc:  # noqa: BLE001
        res['data_basis']['official_as_of'] = {'known': False, 'stale': True, 'text': '', 'error': str(exc)}
    # аналітика метаданих — для статті (названої або першої гіпотези) через категорію справи
    target = None
    lg = res['legal']
    named = [x for x in lg.get('named') or [] if x.get('decisions') and x['decisions'].get('categories')]
    if named:
        target = named[0]
    elif (lg.get('hypotheses') or {}).get('candidates'):
        h0 = lg['hypotheses']['candidates'][0]
        if h0.get('decisions', {}).get('categories'):
            target = h0
    if metadata_only and target:
        codes = [x['category_code'] for x in target['decisions']['categories']]
        try:
            ms = meta_analyze(db, category_codes=codes, levels=('official_metadata',) if official_only else
                              ('official_metadata', 'manual'), min_court_n=30)
            # фінальний аудит 2026-11-09 (D4): label уже містить «ст. N …» — раніше виходило «ст. 130 ст. 130 КУпАП»
            title = (f'ст. {target["article"]} {target["act"]}' if target.get('act') else
                     (target.get('label') or f'ст. {target["article"]}')).strip()
            res['metadata_analytics'] = dict(ms, target=title,
                                             category_codes=codes)
        except Exception as exc:  # noqa: BLE001
            res['metadata_analytics'] = {'error': str(exc)}
    res['conclusion'] = conclusion23(res) + '\n\n' + (res.get('conclusion') or '')
    res['query_indexes'] = idx
    # V26.1 P4: Cognitive AI Engine — траса конвеєра з явним типом кожного модуля (навчена модель / алгоритм / правила)
    try:
        from jurimetrics_ai.legal26.cognitive import run as _cognitive
        res['cognitive'] = _cognitive(corpus, question, res, owner_id=owner_id)
    except Exception as exc:  # noqa: BLE001 — траса не зриває відповідь
        res['cognitive'] = {'error': f'{type(exc).__name__}: {exc}', 'stages': []}
    return res


def conclusion23(res: dict) -> str:
    out = []
    cov = (res.get('tiers5') or {}).get('coverage') or {}
    if cov.get('limited'):
        # доопрацювання 2026-11-09: обмеження вибірки показується ПЕРШИМ і не може бути прихованим
        out.append('**Обмеження вибірки.** ' + cov.get('message', ''))
    b = res.get('data_basis') or {}
    out.append(f'**Основа даних.** Офіційних метаданих ЄДРСР: {b.get("official_metadata", 0)}; доступних повних текстів: '
               f'{b.get("available_fulltext", 0)}; оброблених: {b.get("processed_texts", 0)}; з визначеним результатом: '
               f'{b.get("with_outcome", 0)}; архів legacy (не в розрахунках): {b.get("legacy_archive_records") or 0}'
               + (f'; тексти в карантині (реквізити суперечать метаданим, не використовуються до ручної перевірки): '
                  f'{b["quarantined_texts"]}' if b.get('quarantined_texts') else '') + f'. {b.get("note", "")}')
    fr = b.get('official_as_of') or {}
    if b.get('official_metadata'):
        if fr.get('known'):
            line = (f'**Актуальність.** Офіційні метадані ЄДРСР станом на {fr["text"]} (останній імпорт або підтвердження, '
                    'що архів ДСА не змінився).')
            if fr.get('stale'):
                line += (f' Увага: дані могли застаріти — понад {fr["age_days"]:g} дн. без оновлення; рішень, опублікованих '
                         'пізніше, у базі немає, тож кількості й частки можуть відрізнятися від поточного реєстру.')
        else:
            line = '**Актуальність.** Дату офіційного зрізу не зафіксовано — актуальність даних невідома.'
        out.append(line)
    rl = res.get('auto_norm_relaxed')
    if rl:
        out.append(f'**Автоматичну статтю НЕ застосовано як фільтр:** {rl["norm"]} «{rl.get("title") or ""}» ({rl.get("basis")}) '
                   f'лишала {rl["exact_with_filter"]} точних збігів, тому пошук виконано без неї '
                   f'(точних збігів: {rl["exact_without_filter"]}, потенційно релевантних: {rl["potential_without_filter"]}). '
                   'Якщо кваліфікація відома — назвіть статтю в запиті.')
    an = res.get('auto_norm')
    if an:
        out.append(f'**Статтю визначено автоматично (гіпотеза, не висновок):** ст. {an["article"]} {an["act"]} «{an["title"]}» — '
                   f'{an["basis"]}. Пошук рішень і статистику виконано за цією статтею'
                   + (f' (інші можливі: {", ".join(an["alternatives"])})' if an.get('alternatives') else '') +
                   '. Якщо кваліфікація інша — назвіть статтю в запиті (наприклад, «ст. 186 КК»).')
    lg = res.get('legal') or {}
    for x in (lg.get('named') or [])[:3]:
        line = f'**Норма з опису:** {x["label"]}'
        if x.get('title') or x.get('text'):
            line += (f' — «{x["title"]}»' if x.get('title') else f' — «{x["text"][:220]}…»') + \
                f'; редакція: {x.get("applicability_note", "")}'
        elif x.get('note'):
            line += f' — {x["note"]}'
        d = x.get('decisions') or {}
        if d:
            line += (f'. У базі: з текстом, де норму названо, — {d["text_confirmed"]}; без тексту, за категорією справи '
                     f'(потенційно), — {d["metadata_potential"]}.')
        if x.get('missing'):
            line += ' Ознаки диспозиції, яких немає в описі: ' + ', '.join(x['missing']) + '.'
        out.append(line)
    hyp = lg.get('hypotheses') or {}
    fr = hyp.get('frame') or {}
    if fr.get('legal_text'):
        line = '**Юридичне формулювання:** ' + fr['legal_text']
        el = fr.get('elements') or {}
        if el:
            line += ' Елементи складу — ' + '; '.join(f'{k.lower()}: {v}' for k, v in el.items()) + '.'
        if fr.get('missing'):
            line += ' Потрібно уточнити: ' + '; '.join(fr['missing']) + '.'
        out.append(line)
    if hyp.get('candidates'):
        bits = []
        for h in hyp['candidates'][:3]:
            why = h.get('why') or (h['basis'] if h.get('situation') else 'збіг термінів: ' + ', '.join(h['matched'][:5]))
            s = f'ст. {h["article"]} {h["act"]} «{h["title"]}» ({why})'
            if h.get('missing'):
                s += f'; уточніть: {", ".join(h["missing"][:5])}'
            bits.append(s)
        out.append('**Гіпотези кваліфікації (не висновок):** ' + '; '.join(bits) + '. ' + hyp.get('disclaimer', ''))
        fl = hyp.get('factlaw') or {}
        if fl.get('top'):
            out.append(f'**Нейромережа JM-FactLaw** (навчена на {fl.get("n_docs") or "?"} реальних вироках і постановах): '
                       + ', '.join(f'ст. {x["article"]} {x["code"]} ({x["p"]:.0%})' for x in fl['top']) + '. ' + (fl.get('disclaimer') or ''))
    elif hyp.get('status'):
        out.append('**Кваліфікація.** ' + hyp['status'])
    nn_ = res.get('neural') or {}
    if nn_.get('candidates'):
        ev = nn_.get('evaluation') or {}
        ci = ev.get('accuracy_ci95') or [0, 0]
        bits = [f'«{x["name"] or x["category_code"]}» (код {x["category_code"]}; імовірність {x["p"]:.0%})' for x in nn_['candidates']]
        out.append('**Нейромережа JM-Neural (гіпотеза, не висновок):** найближчі офіційні категорії справ ЄДРСР за описом — '
                   + '; '.join(bits) + f'. Модель навчено на {nn_.get("n_docs")} реальних рішеннях; точність на відкладеній '
                   f'тестовій вибірці {ev.get("accuracy", 0):.0%} (95 % ДІ {ci[0]:.0%}–{ci[1]:.0%}, n = {ev.get("n_test")}). '
                   + nn_.get('disclaimer', ''))
    cr = lg.get('criminal') or {}
    if cr.get('features'):
        out.append('**Ознаки з опису:** ' + '; '.join(f'{cr["groups"][g]}: ' + ', '.join(x['label'] + (' (заперечено)' if x['negated'] else '')
                                                         for x in v) for g, v in cr['features'].items()) + '. ' + cr.get('note', ''))
    t5 = res.get('tiers5') or {}
    t = t5.get('counts') or {}
    if t:
        scope = ('у проаналізованій підвибірці — див. «Обмеження вибірки»' if cov.get('limited') else 'усього знайдено')
        line = f'**Рівні результатів ({scope}):** ' + '; '.join(f'{lbl}: {t.get(k, 0)}' for k, lbl in TIERS5) + '.'
        if t5.get('truncated'):
            sh = t5.get('shown') or {}
            line += (' У списках показано лише перші рядки кожної групи (' +
                     ', '.join(f'{k}: {sh.get(k, 0)}' for k, _ in TIERS5 if sh.get(k, 0) < t.get(k, 0)) + ').')
        out.append(line)
    ma = res.get('metadata_analytics')
    if ma and not ma.get('error'):
        out.append(f'**Аналітика метаданих ({ma.get("target")}).** ' + ma.get('interpretation', '') + ' ' + ma.get('caveat', ''))
    return '\n\n'.join(out)
