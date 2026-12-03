"""V27 · Єдине інтелектуальне ядро: етапи JM-Reasoning і JUI-27 у конвеєрі Cognitive Engine + повна траса.

Запит → мовний аналіз → контекст (JM-Dialogue V2) → юридичні факти → правові гіпотези (JM-Reasoning) → пошук →
порівняння рішень (суперечливі позиції) → невизначеність (JUI-27, чотири величини окремо) → перевірка доказів →
відповідь (дослівні цитати або чесна відмова).

Траса відповідає на запитання: яка модель викликана, які ваги завантажено (SHA-256), які документи використано, які
алгоритми виконано, звідки кожен висновок, чому відмова, які компоненти навчені, а які — правила / статистика.
Дані для JM-Reasoning і JUI-27 беруться лише з рішень з повним текстом ПІДТВЕРДЖЕНОГО походження в базі користувача
(provenance.VERIFIED_TEXT_WHERE); результати, норми й обставини — з результатів конвеєра legal22 у базі (правила).
"""
from __future__ import annotations

import time
from collections import defaultdict

_NB: dict = {}


def _rows_db(db, ids: list[int] | None = None, *, limit: int = 200000) -> list[dict]:
    """Рішення з повним текстом підтвердженого походження: інстанція, суд, дата, справа, основна норма, результат,
    стани обставин — у форматі, спільному з legal27.jui_study (analysis_v27)."""
    # V27.0.1-hf2: той самий предикат походження, що й у пошуку / доказах (legal24.provenance.where_clause, з урахуванням
    # таблиць конкретної бази). Раніше тут стояв «сирий» VERIFIED_TEXT_WHERE: точні збіги пошуку й цитати бралися з
    # одного визначення «підтверджено», а вибірка JUI — з іншого, тож за розбіжності вибірка JUI була порожньою.
    from jurimetrics_ai.legal24.provenance import where_clause
    q = (f"SELECT d.id, d.doc_id, d.instance, d.category, d.adjudication_date date, d.cause_num 'case', ct.name court, o.group_code og "
         f"FROM decisions d JOIN source_documents s ON s.decision_id=d.id LEFT JOIN courts ct ON ct.id=d.court_id "
         f"LEFT JOIN outcomes o ON o.decision_id=d.id WHERE {where_clause(db)}")
    args: list = []
    if ids is not None:
        if not ids:
            return []
        q += f" AND d.id IN ({','.join('?' * len(ids))})"
        args = list(ids)
    base = {r['id']: dict(r) for r in db.rows(q + f' LIMIT {int(limit)}', args)}
    if not base:
        return []
    keys = list(base)
    norms, states = defaultdict(list), defaultdict(dict)
    for i in range(0, len(keys), 800):
        part = keys[i:i + 800]
        ph = ','.join('?' * len(part))
        for r in db.rows(f"SELECT dn.decision_id, n.code, n.article, n.part, dn.role FROM decision_norms dn JOIN legal_norms n "
                         f"ON n.id=dn.norm_id WHERE dn.decision_id IN ({ph})", part):
            norms[r['decision_id']].append([r['code'], r['article'], r['part'], r['role']])
        for r in db.rows(f"SELECT decision_id, proposition, status FROM fact_states WHERE decision_id IN ({ph})", part):
            states[r['decision_id']][r['proposition']] = r['status']
    out = []
    for did, r in base.items():
        out.append({'id': did, 'doc_id': str(r['doc_id']), 'instance': r['instance'], 'category': r['category'], 'date': r['date'], 'case': r['case'],
                    'court': r['court'], 'outcome_group': r['og'], 'norms': norms.get(did, []), 'states': states.get(did, {})})
    return out


def norm_model(db):
    """Наївний Байєс P(норма | обставини), порахований на ВСІХ підтверджених рішеннях бази (кеш за кількістю)."""
    from jurimetrics_ai.legal27.reasoning import NormModel
    n = db.scalar("SELECT count(*) FROM decisions WHERE has_text=1") or 0
    key = (id(db), n)
    if key in _NB:
        return _NB[key]
    rows = _rows_db(db)
    m = NormModel().fit(rows) if rows else None
    if m is not None and not m.norms:
        m = None
    _NB.clear()
    _NB[key] = m
    return m


def hit_ids(res: dict, limit: int = 60) -> list[int]:
    out = []
    for key in ('hits', 'unverified'):
        for h in (res.get(key) or [])[:limit]:
            d = h.get('id') or h.get('decision_id')
            if d is not None and int(d) not in out:
                out.append(int(d))
    return out[:limit]


def reasoning_stage(corpus, question: str, res: dict, facts: tuple | None = None):
    from jurimetrics_ai.legal27 import reasoning as R
    db = corpus.db
    m = norm_model(db)
    procedure0 = ((res.get('parsed') or {}).get('procedure') or None)
    if procedure0:
        rows = _rows_db(db, hit_ids(res))
    else:
        # V27.0.1-hf6: текстовий чат — гіпотези норм лише з ТОЧНИХ збігів пошуку; «потенційно релевантні» рішення (збіг слів
        # без збігу категорії / норми) давали для залиття квартири гіпотези 173-2 КУпАП, 194 КК
        exact = [int(h.get('id') or h.get('decision_id')) for h in (res.get('hits') or [])[:60] if (h.get('id') or h.get('decision_id'))]
        rows = _rows_db(db, exact)
    if m is None:
        return 'unavailable', ('недостатньо підтверджених рішень з визначеною основною нормою для статистичної моделі '
                               '(потрібно ≥ 20 на норму)'), {'retrieved_verified': len(rows)}
    by = {r['doc_id']: r for r in rows}
    procedure = ((res.get('parsed') or {}).get('procedure') or None)
    if not rows and not procedure:
        # V27.0.1-hf6: текстовий чат без жодного знайденого рішення з аналізом — раніше кандидатами ставали найчастіші
        # норми ВСІЄЇ моделі (130 КУпАП, 173-2 КУпАП…) навіть для трудового спору чи залиття квартири
        return 'skipped', ('немає точних збігів пошуку з аналізом обставин — гіпотези норм з усієї моделі чи з потенційно '
                           'релевантних рішень не пропонуються'), {
            'retrieved_verified': 0, 'hypotheses': [], 'unknown_facts_to_clarify': []}
    cands, excluded = None, []
    if procedure:
        # V27.0.1-hf2: документ певного виду судочинства (позовна заява → цивільне). Раніше, коли пошук нічого не
        # знаходив, кандидати бралися з УСІЄЇ моделі (найчастіші норми корпусу — КУпАП / КК), і цивільний позов
        # отримував гіпотези «130 КУпАП» тощо. Тепер — лише сумісні норми; несумісні показуються окремо з причиною.
        from collections import Counter
        from jurimetrics_ai.legal22.categories import from_norm_code
        from jurimetrics_ai.legal23.analyst23 import procedure_compatible
        from jurimetrics_ai.legal27.jui_study import primary_norm
        rn = Counter(primary_norm(r) for r in rows if primary_norm(r))
        pool = [n for n, _ in rn.most_common(12)] or list(m.norms)
        for n in pool:
            cat = from_norm_code(str(n).split()[-1]) if n else ''
            if procedure_compatible(procedure, cat):
                cands = (cands or []) + [n]
            else:
                excluded.append({'norm': n, 'norm_category': cat, 'reason': f'інший вид судочинства ({cat}) для документа '
                                                                               f'виду «{procedure}»'})
        cands = (cands or [])[:6]
        if not cands:
            return 'skipped', 'немає сумісних норм серед знайдених рішень і моделі', {
                'retrieved_verified': len(rows), 'hypotheses': [], 'excluded_other_procedure': excluded[:12]}
    a = R.analyze(question, model=m, analysis_by_id=by, retrieved_ids=list(by), facts_override=facts, candidates=cands,
                  subject_strict=bool((res.get('parsed') or {}).get('document')))
    if excluded:
        a['excluded_other_procedure'] = excluded[:12]
    hs = a['hypotheses']
    summ = '; '.join(f'{h["norm"]} (асоціація {h["p_association"]:.0%}, аргументація: {h["argumentation"]["status"]})' for h in hs[:3])
    return ('ok' if hs else 'skipped', summ or 'гіпотез немає', a)


def jui_sample_ids(res: dict) -> dict:
    """V27.0.1-hf1: вибірка JUI визначається ПОВНИМ набором точних збігів пошуку (res['sample']['ids'], до 5000),
    а НЕ кількістю рішень, показаних на екрані (раніше — перші 30 «hits» + потенційні збіги, без позначки).
    Потенційні збіги (рівень «потенційно релевантні») до основної оцінки НЕ входять — лише окремий аналіз чутливості."""
    smp = res.get('sample') or {}
    exact = [int(x) for x in smp.get('ids') or []]
    if not exact:                                   # старі відповіді без sample.ids — відкат на показані точні збіги
        exact = [int(h.get('id') or h.get('decision_id')) for h in res.get('hits') or [] if (h.get('id') or h.get('decision_id'))]
    potential = []
    for h in res.get('unverified') or []:
        d = h.get('id') or h.get('decision_id')
        if d is not None and int(d) not in exact and int(d) not in potential:
            potential.append(int(d))
    return {'exact_ids': exact, 'potential_ids': potential, 'n_exact_search': smp.get('n', len(exact)),
            'exact_ids_truncated': bool(smp.get('ids_truncated')),
            'n_potential_search': (res.get('search') or {}).get('n_unverified', len(potential))}


def jui_sample(rows: list[dict], *, sel: dict | None = None) -> dict:
    """ЯВНО визначена вибірка для JUI: рішення з повним текстом підтвердженого походження (VERIFIED_TEXT_WHERE) серед
    ТОЧНИХ збігів пошуку. Облік конфліктних міток — той самий, що в дослідницькому звіті (jui_study.sample_accounting)."""
    import hashlib
    from jurimetrics_ai.legal27.jui_study import sample_accounting
    known, unknown, conflict, acc = sample_accounting(rows)
    ids = sorted(f'{r["doc_id"]}' for r in rows)
    sel = sel or {}
    out = {'definition': ('ТОЧНІ збіги пошуку за запитом (усі, а не лише показані на екрані) з повним текстом '
                          'ПІДТВЕРДЖЕНОГО походження (отримано за doc_url ЄДРСР, SHA-256 збігається, не в карантині, '
                          'не синтетика); результат визначено правилами з резолютивної частини. Потенційні збіги — '
                          'поза основною оцінкою'),
           'n_verified': len(rows), **acc,
           'n_exact_search': sel.get('n_exact_search'), 'exact_ids_truncated_at_5000': sel.get('exact_ids_truncated'),
           'n_exact_without_verified_text': (len(sel.get('exact_ids') or []) - len(rows)) if sel else None,
           'potential_matches_excluded': sel.get('n_potential_search'),
           'doc_ids_sha256': hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest(), 'doc_ids': ids[:2000]}
    return dict(out, _known=known, _unknown=unknown, _conflict=conflict)


def _jui_block(rows: list[dict], sel: dict | None):
    import numpy as np
    from jurimetrics_ai.legal27 import uncertainty_core as U
    from jurimetrics_ai.legal27.jui_study import facts_of, manski_bounds, outcome_space
    smp = jui_sample(rows, sel=sel)
    known = smp.pop('_known')
    smp.pop('_unknown'), smp.pop('_conflict')
    if len(known) < U.MIN_N:
        return 'skipped', (f'вибірка: {smp["n_verified"]} підтверджених рішень, відомий результат — {len(known)} (< {U.MIN_N}), '
                           f'невідомі + конфлікти — {smp["unknown_share"] or 0:.0%}; оцінки немає (не нуль)'), \
            {'sample': smp, 'n_known': len(known), 'estimate': None}
    groups, k_source = outcome_space(known, sorted({r.get('category') for r in rows if r.get('category')}))
    blk = U.analyze_block([{'y': r['outcome_group'], 'court': r['court'], 'date': r['date'], 'case': r['case'], 'facts': facts_of(r)}
                           for r in known], groups, B=200)
    nv = np.array(U.counts_vec([r['outcome_group'] for r in known], groups))
    blk['sample'] = smp
    blk['K'], blk['K_source'] = len(groups), k_source
    blk['manski'] = manski_bounds(nv, smp['n_unknown_for_bounds'])
    p, di = blk['practice'], blk['data_insufficiency']
    blk['summary'] = {'n_known': len(known), 'n_eff_kish': di.get('n_eff_kish'), 'n_eff_icc': di.get('n_eff_icc'),
                      'unknown_share': smp['unknown_share'], 'U_P': p['U_P'], 'U_P_cri95': p['U_P_cri95'], 'U_D': p['U_D'],
                      'K': len(groups), 'K_source': k_source, 'manski_H': [blk['manski']['H_min'], blk['manski']['H_max']],
                      'single_known_class': len({r['outcome_group'] for r in known}) == 1}
    return 'ok', (f'n={len(known)} (n_eff {di.get("n_eff_kish")}), невідомі + конфлікти {smp["unknown_share"]:.0%}; K={len(groups)}; '
                  f'U_P (практика) {p["U_P"]} [{p["U_P_cri95"][0]}; {p["U_P_cri95"][1]}]; U_D (дані) {p["U_D"]}; межі Манскі '
                  f'[{blk["manski"]["H_min"]}; {blk["manski"]["H_max"]}]'), blk


_CAT_UK = {'civil': 'цивільного', 'criminal': 'кримінального', 'admin_offence': 'адмінправопорушень',
           'administrative': 'адміністративного', 'commercial': 'господарського'}


def sample_scope(res: dict) -> dict:
    """V27.0.1-hf3: чим САМЕ визначено вибірку JUI. Якщо пошук звузив корпус лише до виду судочинства (норми, періоду,
    обставин чи тексту, які відсіяли б рішення, немає — точних збігів стільки ж, скільки рішень цієї категорії), показник
    описує ВЕСЬ вид судочинства, а не предмет запиту (напр. «розірвання шлюбу» → усі цивільні справи)."""
    pr = res.get('parsed') or {}
    f = pr.get('filters') or {}
    st = {x.get('key'): x.get('n') for x in ((res.get('funnel') or {}).get('stages') or [])}
    final_n = st.get('final', (res.get('sample') or {}).get('n'))
    base_key = 'norm' if 'norm' in st else ('category' if 'category' in st else 'available')
    base_n = st.get(base_key)
    by = []
    if f.get('norm'):
        by.append('норма')
    if f.get('category_codes'):
        by.append('категорія ЄДРСР')
    if f.get('date_from') or f.get('date_to'):
        by.append('період')
    if f.get('instances'):
        by.append('інстанція')
    if isinstance(final_n, int) and isinstance(base_n, int) and base_n >= 0 and final_n < base_n:
        by.append('обставини / текст запиту')
    cats = list(f.get('categories') or [])
    out = {'narrowed_by': by, 'categories': cats, 'n_category': base_n, 'n_final': final_n}
    if by:
        out.update(kind='specific', specific=True, label='вибірку звужено до предмета запиту: ' + ', '.join(by))
    elif cats:
        out.update(kind='category_only', specific=False,
                   label=f'вибірку визначено ЛИШЕ видом судочинства — загальний показник '
                         f'{", ".join(_CAT_UK.get(c, c) for c in cats)} судочинства, не специфічний для предмета запиту')
    else:
        out.update(kind='whole_corpus', specific=False, label='вибірку не звужено — показник усього корпусу, не для запиту')
    return out


def uncertainty_stage(corpus, res: dict):
    """JUI-27 на явно визначеній вибірці (усі точні збіги, підтверджене походження): n, n_eff, частка невідомих, K,
    межі Манскі — завжди разом з величинами. Потенційні збіги — окремим аналізом чутливості з явною позначкою."""
    sel = jui_sample_ids(res)
    rows = _rows_db(corpus.db, sel['exact_ids'][:5000])
    st, summ, blk = _jui_block(rows, sel)
    scope = sample_scope(res)
    blk['scope'] = scope
    if not scope['specific'] and st == 'ok':
        st = 'deferred'
        summ = ('оцінку для запиту ВІДКЛАДЕНО до уточнення вибірки (' + scope['label'] + '); загальний показник: ' + summ)
    if sel['potential_ids']:
        prow = _rows_db(corpus.db, sel['potential_ids'][:2000])
        if prow:
            st2, summ2, blk2 = _jui_block(rows + prow, sel)
            blk['sensitivity_with_potential_matches'] = {
                'note': 'ПОТЕНЦІЙНІ збіги (не пройшли юридичну перевірку L5) додано до точних — лише для оцінки чутливості, '
                        'не основний результат', 'n_potential_verified_added': len(prow), 'status': st2, 'summary': summ2,
                'values': blk2.get('summary')}
    return st, summ, blk


def trace(stages: list[dict], models: dict, res: dict, gate: dict | None, ans: dict | None) -> dict:
    used_models = []
    for kind, st in (models or {}).items():
        if isinstance(st, dict) and st.get('state') == 'active':
            used_models.append({'kind': kind, 'model_id': st.get('model_id'), 'weights_sha256': st.get('weights_sha256'),
                                'verification': st.get('verification')})
    nr = res.get('neural') or {}
    called = []
    if nr.get('model_id') and not nr.get('blocked'):
        called.append({'model_id': nr.get('model_id'), 'kind': nr.get('kind'), 'called_for': 'гіпотеза категорії'})
    docs = sorted({str(s.get('doc_id')) for s in ((ans or {}).get('statements') or []) if s.get('doc_id')})
    refusal = None
    if ans and ans.get('refused'):
        refusal = {'reason': ans.get('reason'), 'missing': ans.get('missing'), 'problems': ans.get('problems')}
    return {'at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'stages': [{'stage': s['stage'], 'module': s['module'], 'type': s['type'], 'status': s['status'], 'ms': s.get('ms')}
                       for s in stages],
            'trained_components': sorted({s['module'] for s in stages if 'навчен' in s['type'].lower() and s['status'] == 'ok'}),
            'rule_or_math_components': sorted({s['module'] for s in stages if 'навчен' not in s['type'].lower()}),
            'models_active': used_models, 'models_called': called, 'documents_quoted': docs,
            'documents_cited': [h.get('id') for h in (res.get('hits') or [])[:30]],
            'conclusions': [{'claim': c.get('claim'), 'decision': c.get('decision'), 'basis': c.get('basis')}
                            for c in ((gate or {}).get('conclusions') or [])],
            'refusal': refusal, 'generative_model_used': False}
