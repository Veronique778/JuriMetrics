"""Contradiction Intelligence 2.0 (v21.0): багатоступеневий аналіз ПОТЕНЦІЙНИХ суперечностей між двома рішеннями.

Для кожної пари — окремий звіт із восьми перевірок:
  1. зіставність застосованих норм;   2. редакція законодавства;     3. істотні факти;
  4. докази (статуси);                5. процесуальний контекст;     6. інстанція;
  7. чи результати справді різні;     8. чи є можливе обґрунтоване пояснення розбіжності.
Підсумкова категорія (одна з):
  * not_comparable        — юридично незіставні справи (різні норми / інстанції / редакції / суперечні істотні факти);
  * incomplete            — неповні дані (результат невідомий або більшість істотних ознак не визначено);
  * same_outcome          — результати однакові (розбіжності немає);
  * explained_difference  — результати підтверджено різні, але знайдено відмінності, які можуть їх пояснювати;
  * potential_contradiction — результати різні, справи зіставні за всіма перевіреними вимірами, пояснення не знайдено.
Жодна категорія НЕ є висновком про корупцію, неправомірність чи упередженість суду; «потенційна суперечність» —
кандидат для експертної перевірки повних текстів."""
from __future__ import annotations

from jurimetrics_ai.autonomous_engine import jurimetry as J
from jurimetrics_ai.autonomous_engine.legal_facts import FALSE, TRUE, FactSheet
from jurimetrics_ai.autonomous_engine.profile import CaseProfile

from .lab import edition_of, vectors

C2_VERSION = 'c2-21.0.1'
CATEGORY_UK = {'not_comparable': 'юридично незіставні справи', 'incomplete': 'неповні дані',
               'same_outcome': 'результати однакові', 'explained_difference': 'підтверджена відмінність результатів '
               '(є можливе пояснення)', 'potential_contradiction': 'потенційна суперечність (потрібна експертна перевірка)'}
STATUS_UK = {'pass': 'так', 'fail': 'ні', 'unknown': 'невідомо', 'warn': 'частково'}
DISCLAIMER = ('Звіт — допоміжний аналіз для експерта. Категорія «потенційна суперечність» не означає незаконності, '
              'корупції чи упередженості суду: розбіжність можуть пояснювати обставини, не відображені в тексті.')


class ContradictionAnalyzer:
    def __init__(self, engine, *, edition_boundaries: list[str] | None = None, min_essential_coverage: float = 0.5):
        self.engine = engine
        self.onto = engine.onto
        self.boundaries = list(edition_boundaries or [])
        self.min_cov = min_essential_coverage

    def _load(self, ids):
        corpus = self.engine.corpus(False)
        rows = corpus.rows(list(ids))
        out = {}
        for cid, r in rows.items():
            prof = r.get('profile') or CaseProfile()
            data = prof.facts if isinstance(prof.facts, dict) else {}
            sheet = FactSheet.from_compact(data, self.onto) if data.get('claims') is not None else None
            out[cid] = (r, prof, sheet)
        return out

    def _states(self, prof, sheet) -> dict:
        """{поняття: (значення, роль, джерело)} — лише встановлене текстом (не твердження сторони)."""
        out = {}
        for c, st in (prof.concepts or {}).items():
            co = self.onto.get(c)
            role = co.role if co else 'fact'
            out[c] = (st.get('polarity', 0) if isinstance(st, dict) else 0, role,
                      st.get('source', '') if isinstance(st, dict) else '')
        ev = {}
        if sheet is not None:
            for c in sheet.evidence_concepts():
                s = sheet.evidence_state(c)
                ev[c] = s['state']
        return {'concepts': out, 'evidence': ev}

    def analyze_pair(self, a_id: int, b_id: int, _cache=None, _sim=None, _states=None) -> dict:
        data = _cache if _cache is not None else self._load([a_id, b_id])
        if a_id not in data or b_id not in data:
            raise KeyError('Одну зі справ не знайдено.')
        (ra, pa, sa), (rb, pb, sb) = data[a_id], data[b_id]
        if _states is not None:
            for cid, (_, prof, sheet) in ((a_id, data[a_id]), (b_id, data[b_id])):
                if cid not in _states:
                    _states[cid] = self._states(prof, sheet)
            xa, xb = _states[a_id], _states[b_id]
        else:
            xa, xb = self._states(pa, sa), self._states(pb, sb)
        checks, pros, cons, explanations = [], [], [], []

        def add(n, title, status, detail):
            checks.append({'n': n, 'title': title, 'status': status, 'status_uk': STATUS_UK[status], 'detail': detail})
        # 1. норми
        na = (ra.get('primary_code') or '', ra.get('primary_article') or '', ra.get('primary_part') or '')
        nb = (rb.get('primary_code') or '', rb.get('primary_article') or '', rb.get('primary_part') or '')
        if not na[1] or not nb[1]:
            add(1, 'Зіставність норм', 'unknown', 'Основну норму однієї зі справ не визначено.')
        elif na[1] != nb[1] or (na[0] and nb[0] and na[0] != nb[0]):
            add(1, 'Зіставність норм', 'fail', f'Різні норми: {_norm(na)} і {_norm(nb)}.')
            cons.append('застосовано різні норми')
        elif na[2] and nb[2] and na[2] != nb[2]:
            add(1, 'Зіставність норм', 'fail', f'Різні частини статті: {_norm(na)} і {_norm(nb)} (різні склад / санкція).')
            cons.append('різні частини статті')
        else:
            add(1, 'Зіставність норм', 'pass', f'Та сама норма: {_norm(na)}.' + ('' if na[2] and nb[2] else ' Частину в одній зі справ не вказано.'))
            pros.append('та сама норма')
        # 2. редакція
        da, db = ra.get('decision_date') or '', rb.get('decision_date') or ''
        if self.boundaries:
            ea, eb = edition_of(da, self.boundaries), edition_of(db, self.boundaries)
            if 'невідома' in ea or 'невідома' in eb:
                add(2, 'Редакція законодавства', 'unknown', 'Дату однієї зі справ не визначено.')
            elif ea != eb:
                add(2, 'Редакція законодавства', 'fail', f'Різні редакції: {ea} і {eb}.')
                cons.append('різні редакції норми')
                explanations.append('рішення ухвалено за різних редакцій норми')
            else:
                add(2, 'Редакція законодавства', 'pass', f'Одна редакція: {ea}.')
                pros.append('одна редакція норми')
        else:
            add(2, 'Редакція законодавства', 'unknown', f'Межі редакцій не задано (дати рішень: {da or "?"} і {db or "?"}). '
                                                         'Задайте дати змін норми в лабораторії.')
        # 3. істотні факти
        fa = {c: v for c, (v, role, _) in xa['concepts'].items() if role == 'fact' and v}
        fb = {c: v for c, (v, role, _) in xb['concepts'].items() if role == 'fact' and v}
        union = set(fa) | set(fb)
        both = set(fa) & set(fb)
        conflict = [c for c in both if fa[c] != fb[c]]
        same = [c for c in both if fa[c] == fb[c]]
        cov = len(both) / len(union) if union else 0.0
        if not union:
            add(3, 'Істотні факти', 'unknown', 'Фактичних ознак не розпізнано в жодній справі.')
        elif conflict:
            add(3, 'Істотні факти', 'fail', 'Протилежні факти: ' + ', '.join(self.onto.label(c) for c in conflict) + '.')
            cons.append('протилежні істотні факти')
            explanations.append('різні фактичні обставини: ' + ', '.join(self.onto.label(c) for c in conflict))
        elif cov < self.min_cov:
            add(3, 'Істотні факти', 'unknown', f'Спільно визначено лише {len(both)} з {len(union)} фактичних ознак '
                                               f'({cov:.0%}); решта — невідомо в одній зі справ.')
        else:
            add(3, 'Істотні факти', 'pass', 'Збігаються: ' + ', '.join(self.onto.label(c) for c in same) + '.')
            pros.append(f'збігаються істотні факти ({len(same)})')
        # 4. докази
        ea_, eb_ = xa['evidence'], xb['evidence']
        ev_union = set(ea_) | set(eb_)
        ev_diff = [(c, ea_.get(c, 'not_mentioned'), eb_.get(c, 'not_mentioned')) for c in sorted(ev_union)
                   if ea_.get(c, 'not_mentioned') != eb_.get(c, 'not_mentioned')]
        determined = [c for c in ev_union if ea_.get(c, 'not_mentioned') not in ('not_mentioned', 'mentioned') and
                      eb_.get(c, 'not_mentioned') not in ('not_mentioned', 'mentioned')]
        ev_compl = len(determined) / len(ev_union) if ev_union else None
        if not ev_union:
            add(4, 'Докази', 'unknown', 'Доказів не розпізнано.')
        elif ev_diff:
            real = [(c, x, y) for c, x, y in ev_diff if 'not_mentioned' not in (x, y)]
            detail = '; '.join(f'{self.onto.label(c)}: {_ev(x)} / {_ev(y)}' for c, x, y in ev_diff[:8])
            add(4, 'Докази', 'fail' if real else 'warn', 'Відмінності: ' + detail + '.')
            if real:
                cons.append('різний доказовий стан')
                explanations.append('різний стан доказів: ' + ', '.join(self.onto.label(c) for c, _, _ in real))
        else:
            add(4, 'Докази', 'pass', 'Стан розпізнаних доказів однаковий.')
            pros.append('однаковий стан доказів')
        # 5. процесуальний контекст
        pa_ = {c: v for c, (v, role, _) in xa['concepts'].items() if role == 'procedure' and v}
        pb_ = {c: v for c, (v, role, _) in xb['concepts'].items() if role == 'procedure' and v}
        pconf = [c for c in set(pa_) & set(pb_) if pa_[c] != pb_[c]]
        only = sorted(set(pa_) ^ set(pb_))
        proc_a, proc_b = ra.get('proceeding') or '', rb.get('proceeding') or ''
        if proc_a and proc_b and proc_a != proc_b:
            add(5, 'Процесуальний контекст', 'fail', f'Різні види провадження: {proc_a} / {proc_b}.')
            cons.append('різні види провадження')
        elif pconf:
            add(5, 'Процесуальний контекст', 'fail', 'Протилежні процесуальні обставини: ' +
                ', '.join(self.onto.label(c) for c in pconf) + '.')
            cons.append('різні процесуальні обставини')
            explanations.append('різні процесуальні обставини: ' + ', '.join(self.onto.label(c) for c in pconf))
        elif only:
            add(5, 'Процесуальний контекст', 'warn', 'Згадано лише в одній зі справ: ' +
                ', '.join(self.onto.label(c) for c in only[:6]) + '.')
        else:
            add(5, 'Процесуальний контекст', 'pass', 'Відмінностей не виявлено.')
            pros.append('однаковий процесуальний контекст')
        # 6. інстанція
        ia, ib = ra.get('instance') or '', rb.get('instance') or ''
        if not ia or not ib:
            add(6, 'Інстанція', 'unknown', 'Інстанцію однієї зі справ не визначено.')
        elif ia != ib:
            add(6, 'Інстанція', 'fail', f'Різні інстанції: {ia} / {ib}.')
            cons.append('різні інстанції')
        else:
            add(6, 'Інстанція', 'pass', f'Одна інстанція: {ia}.')
            pros.append('одна інстанція')
        # 7. результати
        oa, ob = ra.get('outcome_group') or 'unknown', rb.get('outcome_group') or 'unknown'
        ca, cb = ra.get('outcome_confidence') or 'low', rb.get('outcome_confidence') or 'low'
        if 'unknown' in (oa, ob):
            add(7, 'Результати різні?', 'unknown', 'Результат щонайменше однієї справи не визначено.')
        elif oa == ob:
            add(7, 'Результати різні?', 'fail', f'Результати однакові: {oa}.')
        else:
            add(7, 'Результати різні?', 'pass' if 'low' not in (ca, cb) else 'warn',
                f'Різні результати: {oa} / {ob} (упевненість розпізнавання: {ca} / {cb}).')
        ga, gb = ra.get('outcome_ground') or '', rb.get('outcome_ground') or ''
        # підстава пояснює розбіжність лише тоді, коли вона не зводиться до самого спірного висновку: строки чи малозначність
        # можуть пояснити закриття за тих самих фактів; «відсутність складу» чи «недоведеність» — це і є оцінка, що різниться
        indep = {'limitation': 'закінчення строків', 'minor': 'малозначність'}
        for g in {ga, gb} & set(indep):
            if oa != ob:
                explanations.append(f'підстава результату незалежна від оцінки фактів: {indep[g]}')
        # 8. пояснення
        if explanations:
            add(8, 'Можливе пояснення розбіжності', 'pass', '; '.join(explanations) + '.')
        else:
            add(8, 'Можливе пояснення розбіжності', 'fail', 'У розпізнаних даних пояснення не знайдено (це не означає, що '
                                                             'його немає в повних текстах).')
        text_ok = min(int(ra.get('text_len') or 0), int(rb.get('text_len') or 0)) >= 600
        completeness = {'essential_fact_coverage': round(cov, 3), 'evidence_determined_share': None if ev_compl is None else
                        round(ev_compl, 3), 'full_texts': text_ok,
                        'verification': [ra.get('verification', ''), rb.get('verification', '')]}
        st = {c['n']: c['status'] for c in checks}
        if st[1] == 'fail' or st[6] == 'fail' or st[2] == 'fail' or st[3] == 'fail' or st[5] == 'fail' and proc_a != proc_b:
            cat = 'not_comparable'
        elif st[7] == 'unknown' or st[3] == 'unknown' or not text_ok:
            cat = 'incomplete'
        elif st[7] == 'fail':
            cat = 'same_outcome'
        elif explanations:
            cat = 'explained_difference'
        else:
            cat = 'potential_contradiction'
        sim = _sim
        if sim is None:
            try:
                va, vb = vectors(self.engine, [a_id, b_id])
                sim, _ = J.similarity(va, vb)
            except ValueError:
                pass
        return {'a': _brief(ra), 'b': _brief(rb), 'checks': checks, 'category': cat, 'category_uk': CATEGORY_UK[cat],
                'pros': pros, 'cons': cons, 'explanations': explanations, 'completeness': completeness,
                'similarity': sim, 'version': C2_VERSION, 'disclaimer': DISCLAIMER}

    MAX_CASES = 3000

    def scan(self, case_ids: list[int], *, min_similarity: float = 0.6, limit_reports: int = 200) -> dict:
        """Пари з різними відомими результатами і схожістю ознак ≥ порогу → звіт для кожної (лічильники — для всіх).
        Попарний аналіз має складність n²; для наборів > MAX_CASES — чітка відмова (без прихованої вибірки)."""
        if len(case_ids) > self.MAX_CASES:
            raise ValueError(f'Набір містить {len(case_ids)} рішень; попарний аналіз ({len(case_ids) ** 2 // 2:,} пар) для нього '
                             f'надто тривалий. Звузьте когорту до {self.MAX_CASES} рішень (норма, період, суд, критерії).')
        vecs = vectors(self.engine, list(case_ids))
        pairs = J.build_pairs(vecs, min_tau=min_similarity)
        disc = sorted([e for e in pairs.edges if e[3]], key=lambda e: -e[2])
        cache = self._load([v.id for v in vecs])
        reports = []
        cats = {}
        states: dict = {}
        for i, j, s, _ in disc:
            rep = self.analyze_pair(vecs[i].id, vecs[j].id, _cache=cache, _sim=s, _states=states)
            cats[rep['category']] = cats.get(rep['category'], 0) + 1
            if len(reports) < limit_reports:
                reports.append(rep)
        order = ['potential_contradiction', 'explained_difference', 'incomplete', 'not_comparable', 'same_outcome']
        reports.sort(key=lambda r: (order.index(r['category']), -(r['similarity'] or 0)))
        return {'n_cases': len(vecs), 'pairs_total': pairs.total_pairs, 'pairs_similar': len(pairs.edges),
                'pairs_discordant': len(disc), 'categories': cats, 'reports': reports,
                'reports_shown': len(reports), 'min_similarity': min_similarity, 'gates': dict(pairs.gates),
                'insufficient_profiles': pairs.insufficient, 'version': C2_VERSION, 'disclaimer': DISCLAIMER}


def _norm(n) -> str:
    code, art, part = n
    return (f'ч. {part} ' if part else '') + f'ст. {art} {code}'.strip()


def _ev(s: str) -> str:
    return {'present': 'наявний', 'examined': 'досліджено', 'not_examined': 'не досліджено', 'rejected': 'відхилено',
            'absent': 'відсутній', 'mentioned': 'згадано', 'not_mentioned': 'не згадано'}.get(s, s)


def _brief(r: dict) -> dict:
    return {k: r.get(k, '') for k in ('id', 'case_number', 'court', 'decision_date', 'instance', 'primary_code', 'primary_article',
                                      'primary_part', 'outcome_group', 'outcome_ground', 'verification', 'is_demo')}


_ = (TRUE, FALSE)
