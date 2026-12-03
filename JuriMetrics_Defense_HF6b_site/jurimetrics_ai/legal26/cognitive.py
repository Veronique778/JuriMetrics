"""V26.1 P4: Cognitive AI Engine — єдиний конвеєр аналізу запиту з ЯВНИМ типом кожного модуля.

  запит → намір → контекст → факти (+ заперечення) → правові гіпотези → пошук реальних рішень → порівняння →
  математичний аналіз → перевірка тверджень → відповідь

Чесні позначки типів (MODULES): «навчена модель» — лише там, де справді працює модель з вагами, навченими на реальних
рішеннях і ввімкненими критеріями; «математичний алгоритм» — формули / статистика без навчання; «система правил» —
регулярні вирази, словники, шаблони. Відповідь складається ШАБЛОНАМИ з обчислених результатів — це не генеративна мовна
модель і не видається за неї. Мовного модуля, навченого на реальних запитах людей, немає, доки немає експертної розмітки
(legal26.annotation) — тоді й метрик «Немає даних».

Конвеєр не дублює важких обчислень: використовує результат analyst23.ask (той самий шлях, що в інтерфейсі) і додає
кроки, яких там не було: заперечення, контекст сесії, перевірку кожного процитованого рішення й кожного твердження.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict

ENGINE_VERSION = 'cognitive-27.0.0'
TRAINED, MATH, RULES = 'навчена модель', 'математичний алгоритм', 'система правил'
NEURAL_STAT = 'нейромережа + статистична модель (навчені)'
MODULES = OrderedDict([
    ('JM-Language', 'намір і нормалізація запиту (виправлення розкладки / помилок, фільтри)'),
    ('JM-Memory', 'контекст сесії: уточнення попереднього запиту (локально, у пам\'яті процесу)'),
    ('JM-FactExtractor', 'склад: діяння, потерпілий, засіб, вина, тяжкість; заперечення'),
    ('JM-Neural', 'офіційна категорія справи за текстом'),
    ('JM-FactLaw', 'стаття за описом обставин'),
    ('JM-Retrieval', 'пошук реальних рішень ЄДРСР'),
    ('JM-Reasoning', 'ознаки складу, яких бракує; уточнення'),
    ('JUI', 'математичне ядро: ентропія, χ², V Крамера, суперечливі позиції'),
    ('JM-Verifier', 'перевірка процитованих рішень і тверджень відповіді'),
    ('JM-Dialogue', 'контекст багатокрокового діалогу: уточнення / виправлення / нова тема (локально)'),
    ('JM-Semantic', 'L4: чиста модель представлень (лише підтверджені документи; вмикається тільки після критеріїв)'),
    ('JM-Evidence', 'перевірка доказів перед кожним висновком і складання відповіді з дослівних цитат'),
])
_NEG = re.compile(r"\b(не|ні|без|жодн\w*|ніколи|відмовив\w*|відмовил\w*|заперечу\w*|не\s+було)\s+([\w'’-]+(?:\s+[\w'’-]+)?)", re.I | re.U)
_SESS: 'OrderedDict[int, dict]' = OrderedDict()
_SESS_MAX = 50


def negations(text: str) -> list[str]:
    """Заперечення, що змінюють склад («не бив», «без дозволу», «відмовився від огляду»)."""
    out = []
    for m in _NEG.finditer(text or ''):
        s = ' '.join(m.group(0).split())
        if s.lower() not in {x.lower() for x in out}:
            out.append(s)
    return out[:12]


def _stage(stages, name, module, typ, fn):
    t0 = time.perf_counter()
    try:
        st, summary, details = fn()
    except Exception as e:  # noqa: BLE001 — збій одного модуля не зриває відповідь, але видно, що він не відпрацював
        st, summary, details = 'error', f'{type(e).__name__}: {e}', {}
    stages.append({'stage': name, 'module': module, 'type': typ, 'status': st, 'summary': summary, 'details': details,
                   'ms': round((time.perf_counter() - t0) * 1000, 1)})
    return details


def _memory(owner_id, question, res):
    from jurimetrics_ai.research.context import _looks_like_refinement
    prev = _SESS.get(owner_id)
    refine = bool(prev) and _looks_like_refinement(question)
    hyp = ((res.get('legal') or {}).get('hypotheses') or {}).get('candidates') or []
    _SESS[owner_id] = {'question': question, 'at': time.strftime('%H:%M:%S'),
                       'top_hypothesis': (f'ст. {hyp[0]["article"]} {hyp[0].get("act", "")}' if hyp else None)}
    _SESS.move_to_end(owner_id)
    while len(_SESS) > _SESS_MAX:
        _SESS.popitem(last=False)
    if not prev:
        return 'ok', 'перший запит сесії', {'refinement': False}
    return 'ok', ('схоже на уточнення попереднього запиту' if refine else 'новий запит (не уточнення)'), \
        {'refinement': refine, 'previous_question': prev['question'][:200], 'previous_top_hypothesis': prev.get('top_hypothesis')}


def _model_hypotheses(profile, question, res):
    """Навчені моделі: активні JM-Neural / JM-FactLaw і (якщо підвищено) кандидати JM-Deep. Без активної моделі —
    чесно «не активна», а гіпотези статей позначено як систему правил (словник ситуацій + склад)."""
    from jurimetrics_ai.legal24.model_state import model_state
    out = {}
    for kind in ('neural', 'factlaw', 'deep_category', 'deep_norm', 'semantic'):
        try:
            st = model_state(profile, kind)
        except Exception as e:  # noqa: BLE001
            st = {'state': 'error', 'reason': str(e)}
        out[kind] = {'state': st.get('state'), 'model_id': st.get('model_id'), 'verification': st.get('verification'),
                     'label': st.get('label')}
    return out


def _verify(corpus, res, hypotheses_by_model) -> dict:
    """Кожне процитоване рішення: є в базі, офіційні метадані, числовий ID, посилання; окремо — повний текст
    підтвердженого походження. Кожне твердження відповіді: звідки воно (обчислене поле), без вигаданих чисел."""
    from jurimetrics_ai.legal24.provenance import verified_texts
    db = corpus.db
    cited = []
    for key in ('hits', 'unverified'):
        for h in (res.get(key) or [])[:30]:
            did = h.get('id') or h.get('decision_id')
            if did is not None:
                cited.append((int(did), key))
    ids = sorted({d for d, _ in cited})
    rows = {}
    for i in range(0, len(ids), 400):
        part = ids[i:i + 400]
        for r in db.rows(f"SELECT id, doc_id, doc_url, data_level FROM decisions WHERE id IN ({','.join('?' * len(part))})", part):
            rows[r['id']] = r
    ver = set()
    for i in range(0, len(ids), 400):
        ver |= set(verified_texts(db, ids[i:i + 400]))
    bad = [d for d in ids if d not in rows or rows[d]['data_level'] != 'official_metadata' or not str(rows[d]['doc_id'] or '').isdigit()
           or not rows[d]['doc_url']]
    claims = []
    good_ids = [d for d in ids if d not in bad]
    srcs = [{'decision_id': d, 'doc_id': rows[d]['doc_id'], 'url': rows[d]['doc_url'], 'verified_fulltext': d in ver}
            for d in good_ids[:10]]
    t5 = (res.get('tiers5') or {}).get('counts') or {}
    if t5:
        claims.append({'claim': f'знайдено рішень за рівнями: {t5}', 'kind': 'пошук у базі', 'by': MATH,
                       'source': 'analyst22.search (підрахунок у базі)', 'sources': srcs, 'ok': True})
    ma = res.get('metadata_analytics') or {}
    if ma and not ma.get('error'):
        claims.append({'claim': f'аналітика метаданих для {ma.get("target")}', 'kind': 'математичний результат', 'by': MATH,
                       'source': 'metastats.analyze (обчислено з офіційних метаданих)', 'ok': True})
    j = res.get('jui') or {}
    if j and not j.get('error') and j.get('jui') is not None:
        claims.append({'claim': f'JUI = {j.get("jui")} (n = {j.get("n")})', 'kind': 'математичний результат', 'by': MATH,
                       'source': 'legal22.jui (ентропія, χ², V Крамера)', 'ok': True})
    nr = res.get('neural') or {}
    if nr.get('candidates'):
        allowed = nr.get('verification') != 'not_fully_verified' and not nr.get('blocked')
        claims.append({'claim': f'гіпотеза категорії: {nr["candidates"][0].get("name") or nr["candidates"][0].get("category_code")}',
                       'kind': 'гіпотеза навченої моделі', 'by': NEURAL_STAT if nr.get('kind') == 'deep_category' else TRAINED,
                       'source': f'модель {nr.get("model_id")} (verified-only: {"так" if allowed else "НІ"})',
                       'ok': bool(nr.get('model_id')) and allowed})
    for x in (((res.get('legal') or {}).get('hypotheses') or {}).get('candidates') or [])[:3]:
        claims.append({'claim': f'правова гіпотеза: ст. {x.get("article")} {x.get("act", "")}', 'kind': 'гіпотеза системи правил',
                       'by': RULES, 'source': x.get('basis') or 'склад + словник ситуацій', 'ok': True})
    db_ = res.get('data_basis') or {}
    if db_.get('metadata_only'):
        txt = (res.get('conclusion') or '').lower()
        bad_outcome = bool(re.search(r'суд\s+(?:задовольн|відмов)\w*\s+у\s+\d+\s*%', txt))
        claims.append({'claim': 'відповідь не стверджує результатів справ без повних текстів', 'source': 'data_basis.metadata_only',
                       'ok': not bad_outcome})
    return {'cited_decisions': len(ids), 'cited_ok': len(ids) - len(bad), 'cited_problems': bad[:20],
            'cited_with_verified_fulltext': len(ver), 'claims': claims, 'sources_sample': srcs,
            'unsupported_claims': [c['claim'] for c in claims if not (c.get('sources') or c.get('source'))],
            'all_ok': not bad and all(c['ok'] for c in claims)}


def _l4_engine(profile) -> str | None:
    """Який рушій L4 реально увімкнено (у verified-only стара JM-Neural заблокована)."""
    try:
        from jurimetrics_ai.legal26.semantic import status as _ss
        st = _ss(profile)
        if st.get('search_active'):
            return f'JM-Semantic {st.get("model_id")} (навчена модель представлень)'
    except Exception:  # noqa: BLE001
        pass
    try:
        from jurimetrics_ai.legal23.neural23 import status as _nst
        if _nst(profile).get('search_active'):
            return 'JM-Neural (навчені вкладення)'
    except Exception:  # noqa: BLE001
        pass
    return None


def _cited_docs(corpus, res, *, limit: int = 10) -> list[dict]:
    """Повні тексти підтвердженого походження для процитованих рішень (для цитат і перевірки)."""
    import hashlib
    from jurimetrics_ai.legal24.provenance import verified_texts
    ids = []
    for key in ('hits', 'unverified'):
        for h in (res.get(key) or [])[:30]:
            did = h.get('id') or h.get('decision_id')
            if did is not None and int(did) not in ids:
                ids.append(int(did))
    ids = ids[:30]
    if not ids:
        return []
    texts = verified_texts(corpus.db, ids)
    rows = {r['id']: r for r in corpus.db.rows(
        f"SELECT id, doc_id, doc_url FROM decisions WHERE id IN ({','.join('?' * len(ids))})", ids)}
    out = []
    for did in ids:
        if did in texts and did in rows:
            t = texts[did]
            out.append({'decision_id': did, 'doc_id': str(rows[did]['doc_id']), 'url': rows[did]['doc_url'], 'text': t,
                        'text_sha256': hashlib.sha256(t.encode('utf-8')).hexdigest(), 'verified': True})
        if len(out) >= limit:
            break
    return out


def evidence_gate(res: dict, ver: dict) -> dict:
    """Перед КОЖНИМ юридичним висновком: є підстава? Гіпотеза норми / категорії допускається лише якщо є хоча б одне
    процитоване рішення з повним текстом підтвердженого походження, а модель (якщо це модель) допустима у verified-only.
    Математичні результати допускаються з позначкою джерела. Інакше висновок УТРИМУЄТЬСЯ (не показується як висновок)."""
    n_full = int(ver.get('cited_with_verified_fulltext') or 0)
    out = []
    for c in ver.get('claims') or []:
        kind = c.get('kind') or ''
        legal = kind.startswith('гіпотеза') or kind.startswith('правова')
        if not c.get('ok'):
            dec, why = 'withheld', 'не пройшло перевірку JM-Verifier'
        elif legal and n_full == 0:
            dec, why = 'withheld', 'немає жодного процитованого рішення з повним текстом підтвердженого походження'
        elif not (c.get('source') or c.get('sources')):
            dec, why = 'withheld', 'немає джерела'
        else:
            dec, why = 'allowed', ('математичний результат: ' + str(c.get('source'))) if c.get('by') == MATH else str(c.get('source'))
        out.append({'claim': c.get('claim'), 'kind': kind, 'by': c.get('by'), 'decision': dec, 'basis': why})
    allowed = [x for x in out if x['decision'] == 'allowed']
    return {'conclusions': out, 'allowed': len(allowed), 'withheld': len(out) - len(allowed),
            'refuse': not any(x['kind'].startswith(('гіпотеза', 'правова', 'пошук')) for x in allowed),
            'cited_with_verified_fulltext': n_full}


def _gate_stage(corpus, res, ver):
    g = evidence_gate(res, ver)
    return (('ok' if not g['refuse'] else 'refused'),
            f'висновків допущено: {g["allowed"]}, утримано: {g["withheld"]}' +
            ('; ДЛЯ ВИСНОВКУ НЕДОСТАТНЬО ПІДТВЕРДЖЕНИХ ДАНИХ' if g['refuse'] else ''), g)


def _answer_stage(corpus, question, res, gate):
    from jurimetrics_ai.legal26 import evidence_answer as EA
    docs = _cited_docs(corpus, res)
    j = res.get('jui') or {}
    computed = {}
    if j and not j.get('error') and j.get('jui') is not None:
        computed['JUI (невизначеність практики)'] = j.get('jui')
        computed['n (рішень у вибірці JUI)'] = j.get('n')
    nr = res.get('neural') or {}
    hyps, allowed = [], set()
    if nr.get('candidates') and nr.get('model_id') and not nr.get('blocked') and nr.get('verification') != 'not_fully_verified':
        c0 = nr['candidates'][0]
        hyps.append({'text': f'гіпотеза категорії ({nr.get("model_id")}): {c0.get("name") or c0.get("category_code")} — '
                             f'{c0.get("p", 0):.0%}', 'model_id': nr['model_id'], 'p': c0.get('p'), 'verified_only': True})
        allowed.add(nr['model_id'])
    gate_facts = None
    if not (res.get('parsed') or {}).get('document'):      # текстовий чат: уривок має містити обставину запиту
        try:
            from jurimetrics_ai.legal27.reasoning import QUERY_NO, query_facts
            # V27.0.1-hf6: тема запиту — усі розпізнані обставини, крім заперечених. У питальному реченні («…залито
            # квартиру, хто відшкодовує?», «що буде, якщо керував п'яним?») обставини мають статус UNKNOWN, і раніше
            # фільтр цитат не вмикався зовсім — проходили уривки лише за збігом слів.
            qf = query_facts(question)
            gate_facts = set(qf['yes']) | {k for k, (st, _) in qf['all'].items() if st not in QUERY_NO}
            gate_facts = gate_facts or None
        except Exception:  # noqa: BLE001
            gate_facts = None
    a = EA.compose(question, docs, computed=computed, model_hypotheses=hyps, focus=res.get('quote_focus'), fact_gate=gate_facts)
    if gate.get('refuse') and not a.get('refused'):
        a = {'refused': True, 'statements': [], 'sources': a.get('sources'), 'generative_model': False,
             'reason': 'перевірка доказів не допустила жодного юридичного висновку', 'missing': []}
    v = EA.verify(a, docs, computed=computed, allowed_models=allowed)
    if v.get('refused'):
        return 'refused', 'чесна відмова: ' + str(v.get('reason')), dict(v, docs_considered=len(docs))
    return 'ok', f'тверджень: {len(v["statements"])}, джерел: {len(v["sources"])}, відкинуто перевіркою: {len(v.get("problems") or [])}', \
        dict(v, docs_considered=len(docs))


def run(corpus, question: str, res: dict, *, owner_id: int = 0) -> dict:
    """Побудувати трасу конвеєра для вже обчисленої відповіді analyst23.ask (і додати відсутні кроки)."""
    from jurimetrics_ai.legal23 import frames
    profile = getattr(corpus, 'profile_dir', None)
    stages: list[dict] = []
    p = res.get('parsed') or {}
    prev_q = (_SESS.get(owner_id) or {}).get('question')

    def language():
        from jurimetrics_ai.legal26.language.capabilities import analyze as _lang
        la = _lang(question, intent=p.get('intent'), previous=prev_q, profile_dir=profile)
        c = la['capabilities']
        return ('ok', f'намір: {p.get("intent") or "аналіз судової практики"}'
                + (f'; виправлено: {len(p.get("fixes") or [])}' if p.get('fixes') else '')
                + f'; ролі: {", ".join(c["participant_roles"]["value"][:4]) or "—"}'
                + f'; часові / причинні маркери: {len(c["temporal_causal"]["value"]["temporal_markers"])}/'
                  f'{len(c["temporal_causal"]["value"]["causal_markers"])}',
                {'intent': p.get('intent'), 'fixes': p.get('fixes'), 'filters': p.get('filters'), 'jm_language': la,
                 'trained_language_model': 'голови намірів / сутностей не навчено — немає експертної розмітки; метрик «Немає даних»'})
    _stage(stages, '1. Намір і мова', 'JM-Language', RULES, language)
    if res.get('dialogue'):
        dl = res['dialogue']
        _stage(stages, '2. Контекст діалогу', 'JM-Dialogue', RULES,
               lambda: ('ok', {'first': 'перший запит сесії', 'new_topic': 'нова тема (попередній контекст не застосовано)',
                               'refinement': 'уточнення попереднього запиту — аналізується накопичений опис',
                               'correction': 'виправлення попереднього опису'}.get(dl.get('kind'), dl.get('kind')),
                        {k: dl.get(k) for k in ('kind', 'effective_question', 'carried_over', 'turns_in_session')}))
        _memory(owner_id, question, res)
    else:
        _stage(stages, '2. Контекст', 'JM-Memory', RULES, lambda: _memory(owner_id, question, res))

    def facts():
        f = frames.analyze(question)
        neg = negations(question)
        crim = (res.get('legal') or {}).get('criminal')
        det = {'negations': neg}
        if f:
            det.update(action=f.action, victim=f.victim_label or f.victim, means=f.means, guilt=f.guilt, severity=f.severity,
                       aggravating=f.aggravating, missing=f.missing)
        if crim:
            det['criminal'] = crim
        return ('ok' if (f or neg or crim) else 'skipped',
                (f'склад: {f.action} / {f.victim_label or f.victim}' if f else 'склад не розпізнано') + (f'; заперечень: {len(neg)}' if neg else ''),
                det)
    _stage(stages, '3. Факти', 'JM-FactExtractor', RULES, facts)
    models = _model_hypotheses(profile, question, res)

    nr0 = res.get('neural') or {}
    cat_clean = nr0.get('kind') == 'deep_category'

    def neural():
        nr = res.get('neural') or {}
        if nr.get('blocked'):
            return 'unavailable', str(nr.get('status')), {'model_id': nr.get('model_id'), 'verified_only_blocked': True}
        if not nr.get('model_id'):
            return 'unavailable', 'навченої моделі категорії, допустимої в режимі verified-only, немає', models.get('deep_category')
        c = nr.get('candidates') or []
        return ('ok' if c else 'skipped', ('; '.join(f'{x.get("name") or x["category_code"]} ({x["p"]:.0%})' for x in c[:3]) or
                                           nr.get('status') or 'гіпотези немає') + f' — модель {nr.get("model_id")}',
                {'model_id': nr.get('model_id'), 'model': nr.get('model_name'), 'kind': nr.get('kind'),
                 'verification': nr.get('verification'), 'candidates': c[:3]})
    _stage(stages, '4a. Гіпотези: категорія', 'JM-Category (чиста)' if cat_clean else 'JM-Neural',
           NEURAL_STAT if cat_clean else TRAINED, neural)

    def norms():
        hyp = ((res.get('legal') or {}).get('hypotheses') or {})
        c = hyp.get('candidates') or []
        fl, dn = models['factlaw'], models['deep_norm']
        if dn['state'] == 'active':
            from jurimetrics_ai.legal26.deep_kinds import KINDS
            from jurimetrics_ai.legal23 import factlaw
            pr = KINDS['deep_norm'].predict(profile, factlaw.facts_of(question) or question) or {}
            return 'ok', 'JM-Deep (норма): ' + '; '.join(f'ст. {x["article"]} {x["code"]} ({x["p"]:.0%})' for x in pr.get('candidates', [])[:3]), \
                dict(dn, candidates=pr.get('candidates'), rule_candidates=[f'ст. {x["article"]} {x.get("act", "")}' for x in c[:3]])
        from_model = [x for x in c if 'JM-FactLaw' in (x.get('basis') or '')]
        if fl['state'] == 'active':
            return 'ok', '; '.join(f'ст. {x["article"]} {x.get("act", "")}' for x in c[:3]) or 'гіпотез немає', \
                dict(fl, from_model=len(from_model))
        return ('ok' if c else 'skipped',
                'JM-FactLaw не активна — статті запропоновано СИСТЕМОЮ ПРАВИЛ (склад + словник ситуацій + збіг термінів): '
                + ('; '.join(f'ст. {x["article"]} {x.get("act", "")}' for x in c[:3]) or 'гіпотез немає'),
                dict(fl, effective_type=RULES, basis=[x.get('basis') for x in c[:3]]))
    norm_type = TRAINED if (models['factlaw']['state'] == 'active' or models['deep_norm']['state'] == 'active') else RULES
    _stage(stages, '4b. Гіпотези: норма', 'JM-FactLaw', norm_type, norms)

    def retrieval():
        t5 = (res.get('tiers5') or {}).get('counts') or {}
        n = (res.get('sample') or {}).get('n')
        l4 = _l4_engine(profile)
        return ('ok', f'точних збігів: {n if n is not None else "—"}; рівні: {t5}',
                {'exact': n, 'tiers': t5, 'semantic_L4': l4 or 'не увімкнено (чистої моделі представлень, що пройшла критерії, немає)',
                 'method': 'фільтри метаданих + BM25' + (f' + (L4) {l4}' if l4 else '')})
    _l4 = bool(_l4_engine(profile))
    _stage(stages, '5. Пошук реальних рішень', 'JM-Retrieval', MATH + (' + ' + TRAINED if _l4 else ''), retrieval)

    def compare():
        sim = res.get('similar') or []
        fp = res.get('facts') or {}
        return ('ok' if (sim or fp) else 'skipped', f'схожих рішень: {len(sim) if isinstance(sim, list) else "—"}',
                {'similar': len(sim) if isinstance(sim, list) else None,
                 'fact_profile_keys': list(fp)[:10] if isinstance(fp, dict) else None})
    _stage(stages, '6. Порівняння з практикою', 'JM-Retrieval', MATH, compare)

    try:
        from jurimetrics_ai.legal27 import dialogue_v2 as _dv2
        # стан діалогу оновлюється ОРИГІНАЛЬНИМ повідомленням (не накопиченим описом) — інакше виправлення не видно
        res['dialogue_v2'] = _dv2.update(owner_id, res.get('question') or question)
        _facts_state = _dv2.facts_sets(owner_id)
    except Exception as e:  # noqa: BLE001 — стан діалогу не зриває відповідь
        res['dialogue_v2'], _facts_state = {'error': str(e)}, None

    def reasoning():
        lg = res.get('legal') or {}
        miss = []
        for x in (lg.get('named') or []) + (((lg.get('hypotheses') or {}).get('candidates')) or [])[:3]:
            miss += [m for m in x.get('missing') or [] if m not in miss]
        from jurimetrics_ai.legal27 import core as _core
        st, summ, det = _core.reasoning_stage(corpus, question, res, facts=_facts_state)
        det = dict(det, clarifications_needed_rules=miss[:12])
        if st != 'ok':
            return ('ok' if miss else st), (f'ознак складу, яких немає в описі: {len(miss)}; ' + summ), det
        return st, summ, det
    rs = _stage(stages, '7. Правові гіпотези й аргументація', 'JM-Reasoning',
                RULES + ' + статистика (наївний Байєс на підтверджених рішеннях) + граф аргументації', reasoning)
    try:
        att = _dv2.attach_reasoning(owner_id, rs if isinstance(rs, dict) else None)
        if att and isinstance(res.get('dialogue_v2'), dict):
            res['dialogue_v2'].update(att)
    except Exception:  # noqa: BLE001
        pass

    def math():
        j = res.get('jui') or {}
        ma = res.get('metadata_analytics') or {}
        if j and not j.get('error'):
            return 'ok', 'JUI обчислено (ентропія, χ², V Крамера, суперечливі позиції)', {
                k: j.get(k) for k in ('jui', 'n', 'n_known', 'components', 'warning_mixed') if k in j}
        if ma and not ma.get('error'):
            return 'ok', f'аналітика метаданих: {ma.get("target")}', {'target': ma.get('target')}
        return 'skipped', 'недостатньо даних для статистики (n < 30 або немає вибірки)', {}
    _stage(stages, '8. Математичний аналіз', 'JUI', MATH, math)

    def jui27():
        from jurimetrics_ai.legal27.core import uncertainty_stage
        return uncertainty_stage(corpus, res)
    unc = _stage(stages, '8b. Невизначеність (JUI-27: практика / дані / обставини окремо)', 'JUI-27', MATH, jui27)
    ver = _stage(stages, '9. Перевірка тверджень', 'JM-Verifier', RULES + ' + перевірка в базі',
                 lambda: (lambda v: ('ok' if v['all_ok'] else 'fail',
                                     f'процитовано рішень: {v["cited_decisions"]}, підтверджено в базі: {v["cited_ok"]}, '
                                     f'з повним текстом підтвердженого походження: {v["cited_with_verified_fulltext"]}', v))(
                     _verify(corpus, res, models)))
    gate = _stage(stages, '10. Перевірка доказів перед висновками', 'JM-Evidence', RULES + ' + ' + MATH,
                  lambda: _gate_stage(corpus, res, ver if isinstance(ver, dict) else {}))
    ans = _stage(stages, '11. Відповідь з дослівних цитат', 'JM-Evidence', MATH + ' (BM25 речень) + шаблони-зв\'язки',
                 lambda: _answer_stage(corpus, question, res, gate if isinstance(gate, dict) else {}))
    types = {}
    for s in stages:
        types.setdefault(s['module'], s['type'])
    from jurimetrics_ai.legal27.core import trace as _trace
    return {'version': ENGINE_VERSION, 'stages': stages, 'module_types': types, 'models': models,
            'reasoning': rs if isinstance(rs, dict) else None, 'uncertainty': unc if isinstance(unc, dict) else None,
            'dialogue_v2': res.get('dialogue_v2'),
            'trace': _trace(stages, models, res, gate if isinstance(gate, dict) else None, ans if isinstance(ans, dict) else None),
            'verifier_ok': bool(ver.get('all_ok')) if isinstance(ver, dict) else False,
            'evidence_gate': gate if isinstance(gate, dict) else None,
            'evidence_answer': ans if isinstance(ans, dict) else None,
            'dialogue': res.get('dialogue'),
            'generative_model': False,
            'note': ('Тип кожного модуля показано явно. «Навчена модель» — лише модулі з вагами, навченими на реальних рішеннях '
                     'і ввімкненими критеріями; решта — математичні алгоритми або системи правил.')}
