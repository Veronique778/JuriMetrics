"""JuriMetrics 22.1 — дослідницький пошук L1–L6 з діагностикою кожного етапу («Діагностика пошуку»).

  L1  юридична категорія (вид судочинства) — SQL;
  L2  норма: нормалізація запису + ДВА способи перевірки (текст рішення АБО офіційна категорія ЄДРСР для рішень без
      тексту, див. norms_map.py) — замість фільтра v22.0.2, який мовчки відкидав усі записи без обробленого тексту;
  L3  повнотекстовий пошук FTS5 / BM25 серед рішень, що пройшли L1–L2;
  L4  семантична схожість — ЛИШЕ якщо локальну модель реально встановлено; інакше етап позначено як пропущений;
  L5  юридична перевірка кожного кандидата: факти (статуси доведеності), позиції сторін, докази, норма (частина статті),
      висновки суду і результат — без вигадування висновків суду;
  L6  повторне ранжування з поясненням схожості й відмінностей.

Результати поділено на ТОЧНІ збіги, ПОТЕНЦІЙНО релевантні та ЮРИДИЧНО НЕСУМІСНІ. Статистика обчислюється лише на точних
збігах із відомим (визначеним) результатом; альтернативи показуються, але до статистики не входять.
Оцінка L6 — міра релевантності, а не ймовірність результату.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter

from jurimetrics_ai.autonomous_engine.statistics import wilson

from . import categories as cats
from .assertions import ACTOR_LABEL, ACTOR_ROLE, ADMITTING_ROLES, STATUS_UK
from .jui import chi2_table, entropy_mm
from .norms_map import canonical, label as norm_label, mapped_category_codes
from .search import Condition, Filters, build_where

GRADE_VALUE = {'match': 1.0, 'weak': 0.75, 'unknown': 0.0, 'difference': 0.25, 'conflict': 0.0}
GRADE_UK = {'match': 'збігається', 'weak': 'збігається частково', 'unknown': 'невідомо', 'difference': 'відрізняється',
            'conflict': 'суперечить'}
WEIGHTS = {'N': 0.15, 'F': 0.30, 'E': 0.25, 'P': 0.15, 'R': 0.15}
SEM_WEIGHT = 0.15     # v23.1: частка семантичної схожості JM-Neural в оцінці релевантності (лише якщо модель увімкнено)
TIER_UK = {'exact': 'точний збіг', 'potential': 'потенційно релевантне', 'incompatible': 'юридично несумісне'}
EV_STATE_UK = {'examined': 'досліджено судом', 'present': 'є в матеріалах', 'mentioned': 'згадано', 'not_examined': 'не досліджено',
               'rejected': 'відхилено судом', 'absent': 'відсутній', 'conflict': 'суперечливі дані'}
_POS_WANTS = {'pos', 'established', 'claimed'}
_NEG_WANTS = {'neg', 'not_established', 'contested', 'unproven'}


# Доопрацювання 2026-11-09: рівномірна детермінована підвибірка (мультиплікативне хешування ID, 32 біти) — відтворювана
# й не прив'язана до дати, на відміну від колишнього «ORDER BY дата DESC LIMIT 20000».
SAMPLE_ORDER = '((d.id * 2654435761) % 4294967296), d.id'
SELECTION_UK = {'all': 'усі кандидати', 'sample': 'детермінована рівномірна підвибірка за ID (не лише найновіші)',
                'relevance': 'найрелевантніші за BM25 / ознаками'}


def _in(ids) -> str:
    return ','.join('?' * len(ids))


# Швидкодія 10.11.2026: «+d.adjudication_date» у вибірках НЕОБРОБЛЕНИХ текстів (збігів мало) не дає плануванню йти
# індексом дат через увесь корпус (0,7 с на 1,5 млн записів → 0,00 с); для метаданих (збігів багато) порядок за індексом лишається.


def _count(db, where: str, args) -> int:
    return int(db.scalar(f'SELECT count(*) FROM decisions d WHERE {where}', list(args)) or 0)


def _jl(v) -> list:
    try:
        x = json.loads(v or '[]')
        return x if isinstance(x, list) else []
    except (TypeError, ValueError):
        return []


# ───────────────────────────── порівняння ─────────────────────────────
def compare_fact(cond: Condition, status: str | None) -> str:
    if status is None or status in ('UNKNOWN', 'NOT_MENTIONED'):
        return 'unknown'
    if status in cond.allowed():
        return 'weak' if cond.want == 'pos' and status in ('SUPPORTED', 'ALLEGED') else 'match'
    if (cond.want in _POS_WANTS and status == 'NOT_ESTABLISHED') or (cond.want in _NEG_WANTS and status == 'ESTABLISHED_BY_COURT'):
        return 'conflict'
    return 'difference'


def compare_evidence(want: str, state: str | None, generic: bool = False) -> str:
    if not state:
        return 'unknown'
    table = {
        'ev_exists': {'examined': 'match', 'present': 'weak', 'mentioned': 'weak', 'not_examined': 'difference',
                      'rejected': 'conflict', 'absent': 'conflict'},
        # «є в матеріалах» / «згадано» не каже, чи дослідив суд доказ → для умов про дослідження це НЕВІДОМО
        'ev_examined': {'examined': 'match', 'present': 'unknown', 'mentioned': 'unknown', 'not_examined': 'difference',
                        'rejected': 'conflict', 'absent': 'conflict'},
        'ev_not_examined': {'not_examined': 'match', 'present': 'unknown', 'mentioned': 'unknown', 'examined': 'difference',
                            'rejected': 'difference', 'absent': 'conflict'},
        'ev_rejected': {'rejected': 'match', 'examined': 'difference', 'present': 'unknown', 'mentioned': 'unknown',
                        'not_examined': 'difference', 'absent': 'conflict'},
        'ev_absent': {'absent': 'match', 'mentioned': 'unknown', 'present': 'conflict', 'examined': 'conflict',
                      'not_examined': 'conflict', 'rejected': 'difference'},
    }
    g = table.get(want, {}).get(state, 'unknown')
    if generic and g == 'match':
        g = 'weak'                       # у рішенні загальна згадка («відеозапис») замість конкретного виду доказу
    return g


# ───────────────────────────── опис користувача ─────────────────────────────
def describe(corpus, text: str) -> dict:
    """Структурний аналіз ОПИСУ користувача (окремо від знайдених рішень): твердження → джерело → докази → заперечення →
    оцінка суду (у описі її немає — UNKNOWN). Показується навіть тоді, коли пошук нічого не знайшов."""
    from jurimetrics_ai.autonomous_engine.text import clean_text

    from .norms_map import norms_in
    eng = corpus.engine
    onto = eng.onto
    fa = eng.analyze(text, kind='query')
    ev = corpus.pipeline._evidence(clean_text(text))
    ev_map = {e['evidence_type']: e for e in ev}
    facts = []
    for prop, st in fa.states.items():
        if onto.role(prop) not in ('fact', 'procedure', 'argument'):
            continue
        xs = [a for a in fa.assertions if a.proposition == prop]
        linked = sorted({e for a in xs for e in a.evidence})
        facts.append({
            'prop': prop, 'label': st.label, 'status': st.status, 'status_uk': STATUS_UK.get(st.status, st.status),
            'court_finding': 'UNKNOWN', 'court_note': 'в описі немає висновку суду — «встановлено судом» не визначається',
            'positive_sources': [ACTOR_LABEL.get(s, s) for s in st.positive_sources],
            'negative_sources': [ACTOR_LABEL.get(s, s) for s in st.negative_sources],
            'positive_keys': list(st.positive_sources), 'negative_keys': list(st.negative_sources),
            'admitted_by': [ACTOR_LABEL.get(s, s) for s in st.admitted_by], 'admitted_keys': list(st.admitted_by),
            'denied_by_party': [ACTOR_LABEL.get(s, s) for s in st.negative_sources if ACTOR_ROLE.get(s) in ADMITTING_ROLES],
            'supporting_evidence': [onto.label(e) for e in linked], 'evidence_keys': linked,
            'explanation': st.explanation,
            'assertions': [{'quote': a.quote, 'source': a.source_label or ACTOR_LABEL.get(a.source, a.source), 'kind': a.kind,
                            'polarity': a.polarity, 'modality': a.modality, 'status': a.proof_status,
                            'evidence': [onto.label(e) for e in a.evidence], 'via': a.via} for a in xs]})
    for e in ev:
        e['state_uk'] = EV_STATE_UK.get(e['state'], e['state'])
        e['linked_facts'] = [f['label'] for f in facts if e['evidence_type'] in f['evidence_keys']]
        e['basis'] = 'за описом користувача (не перевірено судом)'
    norms = [{'code': n.code or '', 'article': n.article, 'part': n.part or '', 'label': norm_label(n.code or '', n.article, n.part or '')}
             for n in norms_in(text)]
    contradictions = []
    for f in facts:
        if f['status'] == 'DISPUTED':
            contradictions.append(f'«{f["label"]}»: стверджує {", ".join(f["positive_sources"])}, заперечує '
                                  f'{", ".join(f["negative_sources"])} — факт спірний, висновку суду в описі немає.')
        elif f['status'] == 'UNKNOWN' and f['positive_sources'] and f['negative_sources']:
            contradictions.append(f'«{f["label"]}»: одне джерело і стверджує, і заперечує — уточніть опис.')
    for e in ev:
        if e['state'] == 'absent':
            for f in facts:
                if e['evidence_type'] in f['evidence_keys']:
                    contradictions.append(f'«{e["label"]}» одночасно вказано як відсутній і як підтвердження факту «{f["label"]}».')
    missing = []
    if facts:
        missing.append('Висновок суду щодо фактів в описі відсутній: статус «встановлено судом» невідомий (UNKNOWN).')
    for e in ev:
        if e['state'] in ('present', 'mentioned'):
            missing.append(f'Не зазначено, чи досліджував суд доказ «{e["label"]}» і чи визнав його допустимим.')
    if not norms:
        missing.append('Норму закону в описі не вказано — відбір за нормою неможливий.')
    return {'facts': facts, 'evidence': ev, 'norms': norms, 'contradictions': contradictions, 'missing': missing,
            'no_contradictions': not contradictions, 'engine': fa.to_dict().get('engine')}


def profile_from_description(desc: dict, conditions: list[Condition]) -> dict:
    facts = {f['prop']: f for f in desc.get('facts', [])}
    key_ev = sorted({e for f in desc.get('facts', []) for e in f.get('evidence_keys', [])})
    return {'facts': facts, 'key_evidence': key_ev, 'conditions': conditions}


# ───────────────────────────── основний пошук ─────────────────────────────
class ResearchSearch:
    def __init__(self, corpus):
        self.corpus = corpus
        self.db = corpus.db
        self.onto = corpus.engine.onto

    def run(self, *, text: str, filters: Filters, conditions: list[Condition], profile: dict | None = None, limit: int = 30,
            cand_limit: int = 20000, meta_show: int = 30, mode: str = 'lightweight') -> dict:
        t0 = time.perf_counter()
        db = self.db
        f = copy.deepcopy(filters)
        self._cohort_by_category = bool(f.categories)
        stages, lost = [], []

        def stage(key, label, n, note=''):
            prev = stages[-1]['n'] if stages else None
            stages.append({'key': key, 'label': label, 'n': int(n), 'note': note})
            if prev is not None and n < prev:
                lost.append({'stage': label, 'from': prev, 'to': int(n), 'lost': prev - int(n), 'reason': note})

        total = int(db.scalar('SELECT count(*) FROM decisions') or 0)
        real = int(db.scalar("SELECT count(*) FROM decisions WHERE data_level='official_metadata'") or 0)
        stages.append({'key': 'total', 'label': 'Усього рішень у базі', 'n': total, 'note': ''})
        base = copy.deepcopy(f)
        base.categories, base.category_codes, base.norm = [], [], ''
        wb, ab = build_where(base)
        available = _count(db, wb, ab)
        stage('available', 'Доступні для дослідження (рівень даних, акаунт, період, суд)', available,
              f'неофіційних і неперевірених записів: {total - real} — вони виключені' if (total - real) else
              'фільтр рівня даних / акаунта / періоду')
        # V25: раніше тут стояло 'synthetic': 0 — пояснення «усі записи синтетичні» ніколи не показувалось
        synthetic = int(db.scalar("SELECT count(*) FROM decisions WHERE data_level='synthetic'") or 0)
        info = {'real': real, 'synthetic': synthetic, 'excluded_unverified': total - real,
                'with_text': _count(db, wb + ' AND d.has_text=1', ab),
                'indexed': _count(db, wb + " AND d.has_text=1 AND d.pipeline_state='done'", ab),
                'pending_text': _count(db, wb + " AND d.has_text=1 AND d.pipeline_state!='done'", ab),
                'with_norms': _count(db, wb + ' AND EXISTS(SELECT 1 FROM decision_norms dn WHERE dn.decision_id=d.id)', ab),
                'with_outcome': _count(db, wb + " AND EXISTS(SELECT 1 FROM outcomes o WHERE o.decision_id=d.id AND o.code NOT IN "
                                               "('unknown','interim'))", ab)}
        # L1 — категорія
        wc, ac = wb, list(ab)
        if f.categories and not f.cross_category:
            cf = copy.deepcopy(base)
            cf.categories = list(f.categories)
            wc, ac = build_where(cf)
            no_cat = _count(db, wb + ' AND d.category IS NULL', ab)
            stage('category', 'L1 · вид судочинства: ' + ', '.join(cats.get(k).title if cats.get(k) else k for k in f.categories),
                  _count(db, wc, ac), (f'інший вид судочинства; категорію не визначено для {no_cat} записів' if no_cat else
                                       'інший вид судочинства'))
        # L2 — норма
        code, art, part = canonical(f.norm) if f.norm else ('', '', '')
        norm_info = {'requested': norm_label(code, art, part) if art else '', 'code': code, 'article': art, 'part': part}
        text_ids: list[int] = []
        meta_ids: list[int] = []
        pending_ids: list[int] = []
        n_meta = n_pending = 0
        if art:
            sub = 'SELECT dn.decision_id FROM decision_norms dn JOIN legal_norms n ON n.id=dn.norm_id WHERE n.article=?'
            sargs = [art]
            if code:
                sub += ' AND n.code=?'
                sargs.append(code)
            prim_sql = f'{wc} AND d.id IN ({sub} AND dn.role=\'primary\')'
            any_sql = f'{wc} AND d.id IN ({sub})'
            n_text = _count(db, prim_sql, ac + sargs)
            n_text_any = _count(db, any_sql, ac + sargs)
            mapped = mapped_category_codes(db, code, art)
            codes = sorted({m['category_code'] for m in mapped})
            norm_info['category_map'] = mapped
            if codes:
                msql = f"{wc} AND d.has_text=0 AND d.category_code IN ({_in(codes)})"
                psql = f"{wc} AND d.has_text=1 AND d.pipeline_state!='done' AND d.category_code IN ({_in(codes)})"
                n_meta = _count(db, msql, ac + codes)
                n_pending = _count(db, psql, ac + codes)
                meta_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {msql} ORDER BY d.adjudication_date DESC '
                                                   f'LIMIT {int(meta_show)}', ac + codes)]
                pending_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {psql} ORDER BY +d.adjudication_date DESC '
                                                      f'LIMIT {int(meta_show)}', ac + codes)]
            norm_info.update({'text_primary': n_text, 'text_any': n_text_any, 'metadata_by_category': n_meta,
                              'pending_text_by_category': n_pending, 'category_codes': codes})
            cat_meta_total = _count(db, wc + ' AND d.has_text=0', ac)
            note = []
            if n_text_any > n_text:
                note.append(f'{n_text_any - n_text} рішень згадують норму, але вона не є основною')
            if cat_meta_total and not codes:
                note.append(f'{cat_meta_total} рішень без тексту: у довіднику категорій ЄДРСР не знайдено категорії, що відповідає '
                            f'статті {art} {code}, тому норму для них перевірити неможливо')
            elif cat_meta_total - n_meta > 0:
                note.append(f'{cat_meta_total - n_meta} рішень без тексту мають іншу категорію справи')
            pend_unmapped = _count(db, wc + " AND d.has_text=1 AND d.pipeline_state!='done'", ac) - n_pending
            if pend_unmapped > 0:
                note.append(f'{pend_unmapped} рішень із текстом ще не оброблено (норма невідома до обробки)')
            stage('norm', f'L2 · норма {norm_info["requested"]}: текст {n_text} + категорія ЄДРСР (без тексту) {n_meta} + '
                          f'необроблені тексти {n_pending}', n_text + n_meta + n_pending, '; '.join(note) or 'інша норма')
            # Доопрацювання 2026-11-09: межа аналізу не прихована. Якщо кандидатів більше за межу, аналізується
            # ДЕТЕРМІНОВАНА рівномірна підвибірка (а не лише найновіші рішення), і це явно позначається.
            total_text_cands = n_text
            order = SAMPLE_ORDER if n_text > cand_limit else 'd.adjudication_date DESC'
            text_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {prim_sql} ORDER BY {order} '
                                               f'LIMIT {int(cand_limit)}', ac + sargs)]
            selection = (SELECTION_UK['sample'] if n_text > cand_limit else SELECTION_UK['all'])
            w_final, a_final = f'({prim_sql}) OR ({wc} AND d.has_text=0 AND d.category_code IN ({_in(codes) or "NULL"}))', \
                ac + sargs + ac + codes
        else:
            w_final, a_final = wc, ac
        # L3 — FTS / BM25
        terms = self.corpus.search.expand_terms(text, [c.prop for c in conditions]) if text else []
        bm = self.corpus.search.fts(terms, f'({w_final})', a_final, limit=cand_limit) if terms else {}
        if not art:
            # без норми: кандидати — текстові збіги + рішення з потрібними ознаками + обмежений резерв за датою
            cand = list(bm)
            cond_c = self.corpus.search._condition_candidates(wc, ac, conditions, cand_limit) if conditions else []
            cand += cond_c
            done_sql = f"{wc} AND d.has_text=1 AND d.pipeline_state='done'"
            if not bm and not conditions:
                # Доопрацювання 2026-11-09: без текстових збігів і умов кандидати — УСІ оброблені тексти фільтра (раніше:
                # тексти серед 20 000 найновіших записів, включно з метаданими, тобто прихована межа). Понад межу —
                # детермінована рівномірна підвибірка; «лише метадані» й «необроблені» рахуються точно, а не з обрізаного списку.
                n_all = _count(db, done_sql, ac)
                text_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {done_sql} ORDER BY '
                                                   f'{SAMPLE_ORDER if n_all > cand_limit else "d.adjudication_date DESC"} '
                                                   f'LIMIT {int(cand_limit)}', ac)]
                msql = f'{wc} AND d.has_text=0'
                psql = f"{wc} AND d.has_text=1 AND d.pipeline_state!='done'"
                n_meta, n_pending = _count(db, msql, ac), _count(db, psql, ac)
                meta_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {msql} ORDER BY d.adjudication_date DESC '
                                                   f'LIMIT {int(meta_show)}', ac)]
                pending_ids = [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {psql} ORDER BY +d.adjudication_date DESC '
                                                      f'LIMIT {int(meta_show)}', ac)]
                total_text_cands = n_all
                selection = SELECTION_UK['sample'] if n_all > cand_limit else SELECTION_UK['all']
            else:
                cand += [r['id'] for r in db.rows(f'SELECT d.id FROM decisions d WHERE {wc} ORDER BY d.adjudication_date DESC '
                                               f'LIMIT {min(cand_limit, 250)}', ac)]
                truncated_sources = len(dict.fromkeys(cand)) > cand_limit or len(bm) >= cand_limit or len(cond_c) >= cand_limit
                cand = list(dict.fromkeys(cand))[:cand_limit]
                text_ids = [i for i in cand if i]
                ids_text_flag = {r['id']: (r['has_text'], r['pipeline_state']) for r in self._rows_chunked(
                    'SELECT id, has_text, pipeline_state FROM decisions WHERE id IN ({q})', text_ids)}
                meta_ids = [i for i in text_ids if ids_text_flag.get(i, (0, ''))[0] == 0][:meta_show]
                pending_ids = [i for i in text_ids if ids_text_flag.get(i, (0, ''))[0] == 1 and ids_text_flag[i][1] != 'done'][:meta_show]
                # точні кількості, а не розмір резерву «250 найновіших» (раніше саме він показувався як «лише метадані»)
                n_meta = _count(db, f'{wc} AND d.has_text=0', ac)
                n_pending = _count(db, f"{wc} AND d.has_text=1 AND d.pipeline_state!='done'", ac)
                text_ids = [i for i in text_ids if ids_text_flag.get(i, (0, ''))[0] == 1 and ids_text_flag[i][1] == 'done']
                if truncated_sources:
                    # точна кількість кандидатів із обробленим текстом (FTS ∪ ознаки), без межі
                    parts, pargs = [], []
                    mexpr = self.corpus.search.match_expr(terms) if terms else ''
                    if mexpr and db.fts:
                        parts.append('SELECT f.rowid FROM decisions_fts f WHERE decisions_fts MATCH ?')
                        pargs.append(mexpr)
                    if conditions:
                        props = sorted({x.prop for x in conditions})
                        parts.append(f'SELECT decision_id FROM fact_states WHERE proposition IN ({_in(props)})')
                        parts.append(f'SELECT decision_id FROM evidence_items WHERE evidence_type IN ({_in(props)})')
                        pargs += props + props
                    matched = _count(db, f'{done_sql} AND d.id IN ({" UNION ".join(parts)})', ac + pargs) if parts else 0
                    hits = set(bm) | set(cond_c)
                    extra = sum(1 for i in text_ids if i not in hits)
                    total_text_cands = max(len(text_ids), matched + extra)
                    selection = SELECTION_UK['relevance']
                else:
                    total_text_cands = len(text_ids)
                    selection = SELECTION_UK['all']
        coverage = {'total_candidates': int(total_text_cands), 'analyzed': len(text_ids), 'limit': int(cand_limit),
                    'metadata_only': int(n_meta), 'unprocessed_texts': int(n_pending),
                    'limited': int(total_text_cands) > len(text_ids), 'selection': selection,
                    'analyzed_ids_sha': hashlib.sha256(json.dumps(sorted(text_ids)).encode()).hexdigest()[:16]}
        coverage['message'] = (
            f'Проаналізовано {coverage["analyzed"]} з {coverage["total_candidates"]} рішень-кандидатів із обробленим повним текстом '
            f'(межа аналізу {coverage["limit"]}; відбір: {selection}). Точні збіги, рівні доказовості й статистика стосуються лише '
            f'проаналізованої підвибірки — це НЕ статистика всього корпусу.' if coverage['limited'] else
            f'Проаналізовано всіх {coverage["total_candidates"]} рішень-кандидатів із обробленим повним текстом (без обмеження вибірки).')
        n_bm_text = sum(1 for i in text_ids if i in bm)
        stages.append({'key': 'text_candidates', 'label': 'L3 · текстові кандидати (FTS5/BM25) серед рішень із обробленим текстом',
                       'n': n_bm_text, 'note': f'пошукових основ: {len(terms)}; рішень із обробленим текстом після L1–L2: {len(text_ids)}'})
        sem = self._semantic_status(mode)
        sem_scores: dict = {}
        if sem['active']:
            # v23.1: власна нейромережа JM-Neural (увімкнена лише після проходження критеріїв на реальних даних)
            try:
                if sem.get('engine') == 'jm_semantic26':
                    # V26.3: чиста модель представлень JM-Semantic (навчена лише на підтверджених документах)
                    from jurimetrics_ai.legal26.semantic import scores_for
                    sem_scores, sem['note'] = scores_for(self.corpus.profile_dir, text, text_ids)
                else:
                    from jurimetrics_ai.legal23.neural23 import semantic_scores
                    sem_scores, sem['note'] = semantic_scores(self.corpus, text, text_ids)
            except Exception as exc:  # noqa: BLE001 — збій моделі не зриває пошук
                sem_scores, sem = {}, {'active': False, 'note': f'етап пропущено: помилка нейромережі ({type(exc).__name__}: {exc})'}
        stages.append({'key': 'semantic', 'label': 'L4 · семантична схожість', 'n': -1 if not sem['active'] else len(sem_scores),
                       'note': sem['note']})
        # L5 — юридична перевірка
        data = self._load(text_ids, profile, conditions)
        verified = [self._verify(did, data, profile, conditions, bm, norm_info) for did in text_ids]
        if sem_scores and sem.get('engine') == 'jm_semantic26':
            # V26.3: JM-Semantic — той самий спосіб поєднання, що оцінювався (RRF рангів: лексичний + семантичний, вага з
            # meta.json, обрана за валідацією); змінює лише ПОРЯДОК, не рівень доказовості
            w = float(sem.get('hybrid_weight') or 0.5)
            lex = sorted((v for v in verified), key=lambda v: -v['score'])
            sem_rank = {i: r for r, i in enumerate(sorted(sem_scores, key=lambda i: -sem_scores[i]))}
            for r, v in enumerate(lex):
                m = sem_scores.get(v['id'])
                if m is None:
                    continue
                v['components']['M'] = m
                v['semantic'] = m
                v['score_lexical'] = v['score']
                # RRF (k = 60), нормовано до 0…1: 1 — перший і за лексичним, і за семантичним рангом
                v['score'] = round((1.0 / (61 + r) + w / (61 + sem_rank[v['id']])) * 61 / (1 + w), 6)
                v.setdefault('similar', []).append(f'семантична схожість (JM-Semantic, навчена модель): {m:.2f}')
        elif sem_scores:
            # нейромережа змінює лише ПОРЯДОК у межах рівнів (оцінка релевантності), але не рівень доказовості
            for v in verified:
                m = sem_scores.get(v['id'])
                if m is not None:
                    v['components']['M'] = m
                    v['semantic'] = m
                    v['score'] = round((1 - SEM_WEIGHT) * v['score'] + SEM_WEIGHT * m, 4)
                    v.setdefault('similar', []).append(f'семантична схожість ({sem.get("label") or "нейромережа JM-Neural"}): {m:.2f}')
        for did in pending_ids:
            verified.append(self._unverifiable(did, 'текст є, але ще не оброблений — факти й норму не перевірено', 'category'))
        for did in meta_ids:
            verified.append(self._unverifiable(did, 'лише офіційні метадані (повного тексту немає) — норму визначено за категорією '
                                                    'справи ЄДРСР; факти, докази й результат перевірити неможливо', 'category'))
        exact = [v for v in verified if v['tier'] == 'exact']
        incompatible = [v for v in verified if v['tier'] == 'incompatible']
        potential = [v for v in verified if v['tier'] == 'potential']
        n_potential_total = len(potential) + max(0, n_meta - len(meta_ids)) + max(0, n_pending - len(pending_ids))
        reasons = Counter(r for v in incompatible for r in v['incompatible_reasons'])
        stages.append({'key': 'verified', 'label': 'L5 · юридична перевірка', 'n': len(exact),
                       'note': f'точні збіги: {len(exact)}; потенційно релевантні: {n_potential_total}; юридично несумісні: '
                               f'{len(incompatible)}' + (f'. {coverage["message"]}' if coverage['limited'] else '')})
        # L6 — ранжування
        for group in (exact, potential, incompatible):
            group.sort(key=lambda v: v['date'] or '', reverse=True)
            group.sort(key=lambda v: -v['score'])                      # стабільне сортування: за оцінкою, далі новіші
        stats_ids = [v['id'] for v in exact if v['outcome_code'] not in ('unknown', 'interim', '')]
        stages.append({'key': 'final', 'label': 'Підсумок: точні збіги / з визначеним результатом (для статистики)',
                       'n': len(exact), 'note': f'до статистики — {len(stats_ids)} точних збігів із визначеним результатом'})
        if incompatible:
            lost.append({'stage': 'L5 · юридична перевірка', 'from': len(verified), 'to': len(verified) - len(incompatible),
                         'lost': len(incompatible), 'reason': '; '.join(f'{k} — {v}' for k, v in reasons.most_common(6))})
        funnel = {'stages': stages, 'lost': lost, 'info': info, 'norm': norm_info, 'semantic': sem, 'terms': terms[:48],
                  'seconds': round(time.perf_counter() - t0, 3), 'coverage': coverage}
        funnel['diagnosis'] = diagnose(funnel)
        if coverage['limited']:
            funnel['diagnosis'] = [coverage['message']] + list(funnel['diagnosis'] or [])
        # Аудит 2026-11-09: повні підсумки п'яти рівнів доказовості рахуються за ВСІМ списком L5 (+ не показані
        # метадані / необроблені тексти), а не за першими ``limit`` рядками, що йдуть у таблиці інтерфейсу.
        from jurimetrics_ai.legal23.analyst23 import tier5 as _tier5
        tier5_totals = Counter(_tier5(v) for v in exact + potential + incompatible)
        tier5_totals['POTENTIAL'] += max(0, n_pending - len(pending_ids))
        tier5_totals['INSUFFICIENT_DATA'] += max(0, n_meta - len(meta_ids))
        return {'exact': exact[:limit], 'potential': potential[:limit], 'incompatible': incompatible[:limit],
                'tier5_totals': dict(tier5_totals),
                'n_exact': len(exact), 'n_potential': n_potential_total, 'n_incompatible': len(incompatible),
                'exact_ids': [v['id'] for v in exact], 'stats_ids': stats_ids, 'funnel': funnel,
                'coverage': coverage, 'n_exact_with_text': sum(1 for v in exact if (v.get('text_level') or 'none') != 'none'),
                'stats': self.statistics(exact, coverage=coverage), 'seconds': round(time.perf_counter() - t0, 3)}

    # ── допоміжне ──
    def _rows_chunked(self, sql: str, ids, extra=()):
        out = []
        ids = list(ids)
        for i in range(0, len(ids), 800):
            part = ids[i:i + 800]
            out += self.db.rows(sql.format(q=_in(part)), (*part, *extra))
        return out

    def _semantic_status(self, mode: str) -> dict:
        try:
            from jurimetrics_ai.legal26.semantic import status as _sem_status
            ss = _sem_status(self.corpus.profile_dir)
            if ss.get('search_active'):
                return {'active': True, 'model': ss.get('model_id'), 'engine': 'jm_semantic26', 'label': 'JM-Semantic',
                        'hybrid_weight': ((ss.get('meta') or {}).get('hybrid') or {}).get('weight'), 'note': ss.get('note', '')}
        except Exception:  # noqa: BLE001
            pass
        try:
            from jurimetrics_ai.legal23.neural23 import status as _neural_status
            ns = _neural_status(self.corpus.profile_dir)
            if ns.get('search_active'):
                return {'active': True, 'model': ns.get('model_id'), 'note': 'нейромережа JM-Neural: ' + ns.get('note', '')}
        except Exception:  # noqa: BLE001
            pass
        from .modes import modules_status
        st = {m['key']: m for m in modules_status(self.corpus.profile_dir)}['embeddings']
        if not st['active']:
            return {'active': False, 'note': 'етап пропущено: локальну семантичну модель не встановлено (' + st['note'] +
                    '). Ранжування — BM25 + юридична перевірка; схожість за змістом нейромережею НЕ обчислювалася.'}
        return {'active': False, 'note': 'модель знайдено, але в цій версії вона не використовується для пошуку (не імітується)'}

    def _load(self, ids, profile, conditions) -> dict:
        d: dict = {'meta': {}, 'facts': {}, 'ev': {}, 'out': {}, 'norms': {}}
        if not ids:
            return d
        for r in self._rows_chunked(
                'SELECT d.id, d.doc_id, d.adjudication_date, d.category, d.cause_num, d.data_level, d.text_level, d.instance, '
                'd.has_text, d.category_code, ct.name AS court, jf.name AS form FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
                "LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code WHERE d.id IN ({q})", ids):
            d['meta'][r['id']] = dict(r)
        props = set()
        for c in conditions:
            if not c.want.startswith('ev_'):
                props.add(c.prop)
        props |= set((profile or {}).get('facts', {}))
        props |= {'guilt_admitted'}
        if props:
            pl = sorted(props)
            for r in self._rows_chunked('SELECT decision_id, proposition, status, positive_sources, negative_sources, court_finding '
                                        'FROM fact_states WHERE decision_id IN ({q}) AND proposition IN (' + _in(pl) + ')', ids, pl):
                d['facts'].setdefault(r['decision_id'], {})[r['proposition']] = dict(r)
        for r in self._rows_chunked('SELECT decision_id, evidence_type, state, quote FROM evidence_items WHERE decision_id IN ({q})', ids):
            d['ev'].setdefault(r['decision_id'], {})[r['evidence_type']] = dict(r)
        for r in self._rows_chunked('SELECT decision_id, code, label, group_code, verified, quote, method FROM outcomes '
                                    'WHERE decision_id IN ({q})', ids):
            d['out'][r['decision_id']] = dict(r)
        for r in self._rows_chunked("SELECT dn.decision_id, n.code, n.article, n.part, dn.role, dn.quote FROM decision_norms dn "
                                    "JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id IN ({q}) AND dn.role='primary'", ids):
            d['norms'].setdefault(r['decision_id'], []).append(dict(r))
        return d

    def _ev_state(self, evs: dict, want_type: str) -> tuple[str | None, bool, str]:
        """Стан доказу в рішенні з урахуванням ієрархії (нагрудна камера ⊂ відеозапис): серед самого доказу і його
        конкретніших видів береться найінформативніший стан (як у пошуку v22.0); загальна згадка — лише якщо інших немає."""
        rank = {'rejected': 4, 'examined': 3, 'not_examined': 3, 'present': 2, 'absent': 2, 'mentioned': 1}
        best, generic = None, None
        for t, e in evs.items():
            if t == want_type or want_type in self.onto.ancestors(t):      # той самий або конкретніший доказ
                cand = (rank.get(e['state'], 0), e['state'], e.get('quote') or '')
                if best is None or cand[0] > best[0]:
                    best = cand
            elif t in self.onto.ancestors(want_type):                      # загальна згадка в рішенні
                cand = (rank.get(e['state'], 0), e['state'], e.get('quote') or '')
                if generic is None or cand[0] > generic[0]:
                    generic = cand
        if best:
            return best[1], False, best[2]
        if generic:
            return generic[1], True, generic[2]
        return None, False, ''

    def _verify(self, did: int, data: dict, profile: dict | None, conditions: list[Condition], bm: dict, norm_info: dict) -> dict:
        m = data['meta'].get(did, {})
        facts = data['facts'].get(did, {})
        evs = data['ev'].get(did, {})
        out = data['out'].get(did, {})
        dims = {'N': [], 'F': [], 'E': [], 'P': [], 'C': [], 'S': []}
        similar, different, incompat = [], [], []
        # N — норма (частина статті)
        if norm_info.get('article'):
            parts = {n['part'] for n in data['norms'].get(did, []) if n['article'] == norm_info['article']}
            want = norm_info.get('part') or ''
            if not want or want in parts:
                g = 'match'
                similar.append(f'основна норма — {norm_info["requested"]} (за текстом рішення)')
            elif parts == {''} or not parts:
                g = 'weak'
                different.append('частину статті в тексті рішення не визначено')
            else:
                g = 'conflict'
                p = ', '.join(sorted(x for x in parts if x))
                incompat.append(f'інша частина статті (ч. {p})')
            dims['N'].append(('норма', g))
        # F — факти
        fact_conds = [c for c in conditions if not c.want.startswith('ev_')]
        for c in fact_conds:
            st = facts.get(c.prop)
            s = st['status'] if st else ('NOT_MENTIONED' if m.get('has_text') else None)
            g = compare_fact(c, s)
            if c.mode == 'MUST_NOT':
                g = 'conflict' if (s and s in c.allowed()) else ('unknown' if g == 'unknown' else 'match')
            dims['F'].append((c.label or self.onto.label(c.prop), g, c.mode))
            lab = c.label or self.onto.label(c.prop)
            if g in ('match', 'weak'):
                similar.append(f'{lab}: {STATUS_UK.get(s, s)}')
            elif g == 'unknown':
                different.append(f'{lab}: у тексті рішення не згадано' if s == 'NOT_MENTIONED' else f'{lab}: невідомо')
            elif g == 'difference':
                different.append(f'{lab}: у справі — {STATUS_UK.get(s, s)}')
            else:
                incompat.append(f'{lab}: {STATUS_UK.get(s, s)}')
            if st and st.get('court_finding') and st['court_finding'] != 'UNKNOWN':
                dims['C'].append(f'{lab}: висновок суду — {st["court_finding"]}')
        # P — позиції сторін (визнання / заперечення особою)
        for prop, fd in ((profile or {}).get('facts') or {}).items():
            st = facts.get(prop)
            if not (fd.get('admitted_keys') or fd.get('denied_by_party')):
                continue
            dpos = [s for s in _jl(st['positive_sources']) if ACTOR_ROLE.get(s) in ADMITTING_ROLES] if st else []
            dneg = [s for s in _jl(st['negative_sources']) if ACTOR_ROLE.get(s) in ADMITTING_ROLES] if st else []
            ga = facts.get('guilt_admitted')
            admitted_guilt = bool(ga and ga['status'] in ('ESTABLISHED_BY_COURT', 'SUPPORTED', 'ALLEGED'))
            if fd.get('admitted_keys'):
                if dneg:
                    g = 'difference'
                    different.append(f'{fd["label"]}: у справі особа заперечувала ({", ".join(ACTOR_LABEL.get(x, x) for x in dneg)})')
                elif dpos or admitted_guilt:
                    g = 'match'
                    similar.append(f'{fd["label"]}: позиція особи збігається — у справі вона також це стверджувала'
                                   if dpos else 'особа визнала вину')
                else:
                    g = 'unknown'
            else:
                g = 'match' if dneg else ('difference' if dpos else 'unknown')
                if g == 'difference':
                    different.append(f'{fd["label"]}: у справі особа визнавала обставину, у вашому описі — заперечує')
            dims['P'].append(('позиція особи', g))
        # E — докази
        key_ev = set((profile or {}).get('key_evidence') or [])
        key_hits = []
        for c in [c for c in conditions if c.want.startswith('ev_')]:
            state, generic, quote = self._ev_state(evs, c.prop)
            g = compare_evidence(c.want, state, generic)
            lab = c.label or self.onto.label(c.prop)
            dims['E'].append((lab, g, c.mode))
            if c.prop in key_ev or any(c.prop in self.onto.ancestors(k) or k in self.onto.ancestors(c.prop) for k in key_ev):
                key_hits.append(g)
            if g in ('match', 'weak'):
                similar.append(f'{lab}: {EV_STATE_UK.get(state, state)}' + (' (загальна згадка)' if generic else ''))
            elif g == 'unknown':
                different.append(f'{lab}: у рішенні не згадано')
            elif g == 'difference':
                different.append(f'{lab}: {EV_STATE_UK.get(state, state)}')
            else:
                incompat.append(f'{lab}: {EV_STATE_UK.get(state, state)}')
        # S — процесуальна ситуація; C — результат (як є в рішенні, без домислів)
        dims['S'].append(f'інстанція: {m.get("instance") or "невідомо"}; форма: {m.get("form") or "невідомо"}')
        oc = out.get('code') or 'unknown'
        # рівні
        ok = ('match', 'weak')
        f_grades = [g for _l, g, _mode in dims['F']]
        e_grades = [g for _l, g, _mode in dims['E']]
        norm_ok = not norm_info.get('article') or any(g in ok for _l, g in dims['N'])
        if incompat or any(g == 'conflict' for _l, g in dims['N']) or \
                any(g in ('difference', 'conflict') for _l, g, mode in dims['F'] + dims['E'] if mode == 'MUST'):
            tier = 'incompatible'
        elif not conditions:
            # запит без умов щодо фактів: когорту визначає норма (підтверджена текстом) або вид судочинства
            tier = 'exact' if (norm_info.get('article') and any(g == 'match' for _l, g in dims['N'])) or \
                (not norm_info.get('article') and m.get('category') and self._cohort_by_category) else 'potential'
        elif (norm_ok and all(g in ok for g in f_grades) and all(g in ok for g in e_grades)
              and (f_grades or e_grades)
              and not any(g == 'difference' for _l, g in dims['P'])
              and (not key_ev or any(g in ok for g in key_hits))):
            tier = 'exact'
        else:
            tier = 'potential'
        # L6 — оцінка релевантності (НЕ ймовірність)
        def avg(xs):
            vals = [GRADE_VALUE[x] for x in xs]
            return sum(vals) / len(vals) if vals else 0.0
        comp = {'N': avg([g for _l, g in dims['N']]) if dims['N'] else 0.5,
                'F': avg([g for _l, g, _m in dims['F']]), 'E': avg([g for _l, g, _m in dims['E']]),
                'P': avg([g for _l, g in dims['P']]) if dims['P'] else 0.5, 'R': 0.0}
        maxbm = max(bm.values()) if bm else 0.0
        if maxbm > 0:
            comp['R'] = round(bm.get(did, 0.0) / maxbm, 4)
        score = round(sum(WEIGHTS[k] * v for k, v in comp.items()), 4)
        from .opendata import review_url
        return {'id': did, 'doc_id': m.get('doc_id', ''), 'court': m.get('court') or '', 'date': m.get('adjudication_date') or '',
                'cause_num': m.get('cause_num') or '', 'category': m.get('category') or '', 'instance': m.get('instance') or '',
                'form': m.get('form') or '', 'data_level': m.get('data_level') or '', 'text_level': m.get('text_level') or '',
                'url': review_url(m.get('doc_id', ''), m.get('data_level')) or '', 'tier': tier, 'tier_uk': TIER_UK[tier],
                'score': score, 'components': comp, 'bm25': round(bm.get(did, 0.0), 4),
                'outcome_code': oc, 'outcome_label': out.get('label') or 'не визначено', 'outcome_verified': out.get('verified') or '',
                'outcome_quote': (out.get('quote') or '')[:400], 'outcome_method': out.get('method') or '',
                'similar': similar, 'different': different, 'incompatible_reasons': incompat,
                'court_conclusions': dims['C'], 'procedure': dims['S'],
                'dims': {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in dims.items()},
                'basis': 'повний текст (оброблено)'}

    def _unverifiable(self, did: int, why: str, basis: str) -> dict:
        m = self.db.rows('SELECT d.id, d.doc_id, d.adjudication_date, d.category, d.cause_num, d.data_level, d.text_level, d.instance, '
                         'ct.name AS court, k.name AS cat_name FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
                         "LEFT JOIN dictionaries k ON k.kind='cause_categories' AND k.code=d.category_code WHERE d.id=?", (did,))
        m = m[0] if m else {}
        from .opendata import review_url
        return {'id': did, 'doc_id': m.get('doc_id', ''), 'court': m.get('court') or '', 'date': m.get('adjudication_date') or '',
                'cause_num': m.get('cause_num') or '', 'category': m.get('category') or '', 'instance': m.get('instance') or '',
                'form': '', 'data_level': m.get('data_level') or '', 'text_level': m.get('text_level') or '',
                'url': review_url(m.get('doc_id', ''), m.get('data_level')) or '', 'tier': 'potential', 'tier_uk': TIER_UK['potential'],
                'score': 0.0, 'components': {}, 'bm25': 0.0, 'outcome_code': 'unknown', 'outcome_label': 'невідомо (немає тексту)',
                'outcome_verified': '', 'outcome_quote': '', 'outcome_method': '', 'similar': [
                    f'категорія справи ЄДРСР: {m.get("cat_name") or "—"}'], 'different': [why], 'incompatible_reasons': [],
                'court_conclusions': [], 'procedure': [], 'dims': {}, 'basis': why}

    # ── статистика лише на точних збігах із визначеним результатом ──
    def statistics(self, exact: list[dict], coverage: dict | None = None) -> dict:
        n = len(exact)
        known = [v for v in exact if v['outcome_code'] not in ('unknown', 'interim', '')]
        limited = bool(coverage and coverage.get('limited'))
        out = {'n_exact': n, 'n_known': len(known), 'n_unknown': n - len(known),
               'scope': 'sample' if limited else 'all', 'coverage': coverage or {},
               'denominator': 'точні збіги з визначеним результатом' + (' у ПРОАНАЛІЗОВАНІЙ ПІДВИБІРЦІ' if limited else ''),
               'outcomes': [], 'by_year': {}, 'by_court': {},
               'verification': dict(Counter(('експертна перевірка' if (v['outcome_verified'] or '').startswith('expert')
                                             else 'автоматично (правила, з цитатою резолютивної частини)' if v['outcome_quote']
                                             else 'автоматично (без цитати)') for v in known))}
        if limited:
            out['scope_note'] = coverage['message']
        if not known:
            out['status'] = ('Статистику не обчислено: немає точних збігів із визначеним результатом. Відсотки на порожній вибірці '
                             'не показуються.' if n == 0 else
                             f'Статистику не обчислено: у {n} точних збігах результат не визначено.')
            if limited:
                out['status'] += ' ' + coverage['message']
            return out
        cnt = Counter((v['outcome_code'], v['outcome_label']) for v in known)
        for (code, lab), k in cnt.most_common():
            row = {'code': code, 'label': lab, 'k': k, 'n': len(known)}
            if len(known) >= 5:
                lo, hi = wilson(k, len(known))
                row.update({'share': round(k / len(known), 4), 'ci95': [round(lo, 4), round(hi, 4)]})
            out['outcomes'].append(row)
        if len(known) < 5:
            out['status'] = (f'Лише {len(known)} точних збігів із визначеним результатом — показано абсолютні числа; частки й довірчі '
                             f'інтервали не інтерпретуються.')
        for v in known:
            y = (v['date'] or '????')[:4]
            out['by_year'].setdefault(y, Counter())[v['outcome_label']] += 1
            out['by_court'].setdefault(v['court'] or 'суд не визначено', Counter())[v['outcome_label']] += 1
        out['by_year'] = {k: dict(v) for k, v in sorted(out['by_year'].items())}
        out['by_court'] = {k: dict(v) for k, v in sorted(out['by_court'].items(), key=lambda kv: -sum(kv[1].values()))}
        cat = known[0]['category']
        mod = cats.get(cat)
        K = max(2, len(mod.outcomes) if mod and mod.outcomes else len(cnt))
        h = entropy_mm({c: k for (c, _l), k in cnt.items()}, K)
        out['heterogeneity'] = {
            'entropy_mm_normalized': round(h, 4) if h is not None else None, 'K': K,
            'formula': 'H_MM = (−Σ pᵢ ln pᵢ + (m−1)/(2n)) / ln K — нормована ентропія Шеннона з поправкою Міллера–Медоу; 0 — однакові '
                       'результати, 1 — максимальна різноманітність',
            'interpretation': None if h is None else ('висока однорідність' if h < 0.3 else 'помірна неоднорідність' if h < 0.6
                                                      else 'висока неоднорідність')}
        courts = [c for c, d in out['by_court'].items() if sum(d.values()) >= 5]
        if len(courts) >= 2:
            labels = sorted({lab for (_c, lab) in cnt})
            table = [[out['by_court'][c].get(lab, 0) for lab in labels] for c in courts]
            out['heterogeneity']['courts'] = chi2_table(table)
            out['heterogeneity']['courts']['courts'] = courts
        else:
            out['heterogeneity']['courts'] = {'note': 'порівняння судів не виконується: потрібні ≥ 2 суди з ≥ 5 точними збігами кожен'}
        # відмінності між схожими справами з різними результатами
        pairs = []
        by_out: dict[str, list] = {}
        for v in known:
            by_out.setdefault(v['outcome_code'], []).append(v)
        codes = list(by_out)
        for i in range(len(codes)):
            for j in range(i + 1, len(codes)):
                a, b = by_out[codes[i]][0], by_out[codes[j]][0]
                pairs.append({'a': a['doc_id'], 'a_outcome': a['outcome_label'], 'b': b['doc_id'], 'b_outcome': b['outcome_label'],
                              'a_diff': a['different'][:4], 'b_diff': b['different'][:4],
                              'note': 'юридично схожі за перевіреними ознаками, але з різними результатами — порівняйте мотивування'})
        out['different_outcomes'] = pairs[:10]
        out['disclaimer'] = ('Частки описують знайдені точні збіги в цій базі, а не ймовірність результату вашої справи. '
                             'Схожість ≠ ймовірність.')
        if limited:
            out['disclaimer'] = coverage['message'] + ' ' + out['disclaimer']
            out['status'] = (out.get('status', '') + ' ' + coverage['message']).strip()
        return out


# ───────────────────────────── пояснення порожньої видачі ─────────────────────────────
def diagnose(funnel: dict) -> list[str]:
    st = {s['key']: s for s in funnel['stages']}
    info = funnel['info']
    out = []
    total = st['total']['n']
    if total == 0:
        return ['База корпусу v22 порожня: жодного рішення не імпортовано. Імпортуйте офіційний архів ЄДРСР або документи '
                '(«Джерела та база даних»). Пошук не може знайти те, чого немає в базі.']
    if st['available']['n'] == 0:
        if info['synthetic'] == total:
            out.append(f'У базі {total} рішень, але ВСІ вони синтетичні (контрольні дані) і виключені з досліджень реальної практики.')
        elif info.get('real', 0) == 0:
            out.append(f'У базі {total} рішень, але жодне не має підтверджених офіційних метаданих ЄДРСР (синтетичних: '
                       f'{info["synthetic"]}, ручних / неперевірених: {total - info["synthetic"]}) — вони виключені з досліджень.')
        else:
            out.append('Жодне рішення не відповідає фільтрам рівня даних / акаунта / періоду / суду.')
        return out
    prev = st['available']['n']
    for s in funnel['stages'][2:]:
        if s['n'] == -1:
            continue
        if s['key'] in ('category', 'norm') and s['n'] == 0 and prev > 0:
            out.append(f'Рішення зникають на етапі «{s["label"]}»: {prev} → 0. Причина: {s["note"] or "невідповідність фільтру"}.')
            break
        prev = s['n'] if s['key'] in ('category', 'norm') else prev
    nm = funnel.get('norm') or {}
    if nm.get('article') and not nm.get('category_codes') and info['with_text'] == 0:
        out.append('Повних текстів у базі немає, а офіційні метадані не містять норми закону; категорію справи не вдалося зіставити '
                   'зі статтею — тому норму неможливо перевірити. Додайте повні тексти або перевірте довідник категорій.')
    if info['pending_text']:
        out.append(f'{info["pending_text"]} рішень із текстом ще не оброблені (норми, факти й результати не визначені). '
                   'Запустіть «Перебудувати індекс».')
    if st.get('verified') and st['verified']['n'] == 0:
        n_text = nm.get('text_primary', 0) if nm.get('article') else len([1 for x in funnel['stages'] if x['key'] == 'text_candidates'])
        if nm.get('article') and nm.get('metadata_by_category') and not nm.get('text_primary'):
            out.append(f'Знайдено {nm["metadata_by_category"]} рішень лише за офіційними метаданими (категорія справи ЄДРСР відповідає '
                       f'статті {nm["article"]} {nm["code"]}). Повних текстів цих рішень у базі немає, тому факти, докази й результати '
                       f'неможливо перевірити — вони показані як потенційно релевантні й не входять до статистики. Для точних збігів '
                       f'додайте повні тексти (ручний імпорт або «Завантажити тексти» з офіційного сервера відкритих даних).')
        elif n_text:
            out.append('Рішення з текстом є, але жодне не пройшло юридичну перевірку як точний збіг — див. потенційно релевантні '
                       '(невідомі обставини) та несумісні (з причинами) нижче.')
    return out
