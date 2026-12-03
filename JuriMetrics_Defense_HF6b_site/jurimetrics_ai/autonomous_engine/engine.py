"""Єдиний шлях виконання автономного юридичного AI: запит → розуміння → пошук → порівняння →
аргументи → твердження з цитатами → статистика → відповідь (і запис в історію акаунта).

Усе локально. Жодних звернень до зовнішніх AI-сервісів. Необов'язкова локальна LLM (localhost)
може лише переформулювати вже обґрунтовану відповідь і вимкнена за замовчуванням.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

from . import ontology_data, outcomes as oc
from .comparison import CaseComparator, CaseView, CRITERIA, arguments_effect
from .corpus import Corpus, DbCorpus, MemoryCorpus
from .dates import Period
from .importer import LegalImporter
from .indexer import Indexer
from .ontology import Ontology
from .norms import NormRef
from .precedent import PrecedentIntelligence, validate
from .profile import CaseProfile
from .retrieval import HybridSearch
from .statistics import MIN_ESTIMATE, build_statistics, share_line, wilson
from .storage import Storage, VERIFICATION_UK
from .understanding import PromptUnderstanding, Understanding

ENGINE_VERSION = '21.0'
REGISTRY_HINT = ('Перевірте справу в Єдиному державному реєстрі судових рішень (reyestr.court.gov.ua) та імпортуйте '
                 'рішення у вкладці «Дані» — я не вигадую відсутні рішення.')


@dataclass
class AIResponse:
    prompt: str
    mode: str = 'real'
    understanding: dict = field(default_factory=dict)
    understood: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    lookup: dict | None = None
    search: dict | None = None
    comparisons: list[dict] = field(default_factory=list)
    comparison_table: dict | None = None
    arguments: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    stats: dict | None = None
    hit_stats: dict | None = None
    warnings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    text: str = ''
    timings: dict = field(default_factory=dict)
    session_id: int | None = None
    engine_version: str = ENGINE_VERSION
    anatomy: dict = field(default_factory=dict)              # v20.3: розбір опису (факти / докази / заперечення / невідоме)
    court_comparison: dict | None = None                     # v20.3: «порівняй рішення цих судів»
    query: dict | None = None                                # v20.4: формалізовані умови MUST / MUST_NOT / SHOULD / UNKNOWN
    sample: dict | None = None                               # v20.4: активна вибірка (спільна для пошуку, порівняння, статистики)
    unverified: list[dict] = field(default_factory=list)     # v20.4: кандидати без текстового підтвердження обов'язкових умов
    data_mode: str = 'real'                                  # v20.4: real | demo — дослідження реальної практики чи синтетика

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class AutonomousLegalAI:
    def __init__(self, db_path: str | Path, *, ontology_user_file: str | Path | None = None,
                 law_lookup: Callable | None = None):
        self.onto = Ontology.default()
        self.onto_errors: list[str] = []
        if ontology_user_file and Path(ontology_user_file).is_file():
            self.onto = Ontology(ontology_data.CONCEPTS)
            self.onto_errors = self.onto.extend_from_file(ontology_user_file)
        self.storage = Storage(db_path)
        self.indexer = Indexer(self.storage, self.onto)
        self.understander = PromptUnderstanding(self.onto)
        self.comparator = CaseComparator(self.onto, law_lookup)
        self.precedents = PrecedentIntelligence(self.onto)
        self._demo: MemoryCorpus | None = None
        self._ranker_cache: tuple[int, Callable] | None = None
        self._search_service = None

    @property
    def search_service(self):
        """Спільний SearchService (v20.2): один шлях доступу до корпусу для всіх розділів програми."""
        if self._search_service is None:
            from .search_service import SearchService
            self._search_service = SearchService(self)
        return self._search_service

    # --- корпуси -----------------------------------------------------------------------------------
    def corpus(self, demo: bool = False) -> Corpus:
        if demo:
            raise ValueError('ДЕМО-корпус вимкнено у JuriMetrics VERIFIED-ONLY.')
        return DbCorpus(self.storage, self.indexer)

    def importer(self, user_id: int = 0) -> LegalImporter:
        return LegalImporter(self.storage, self.indexer, user_id=user_id)

    def _ranker(self) -> tuple[Callable | None, str]:
        m = self.storage.active_model()
        if not m or not m.get('metrics', {}).get('ready'):
            return None, ''
        if self._ranker_cache and self._ranker_cache[0] == m['id']:
            return self._ranker_cache[1], f'{m["name"]} v{m["version"]}'
        from .nn import PairNet, query_pair_features
        weights = self.storage.model_weights(m['id'])
        net = PairNet.from_dict(weights)

        def rank(u: Understanding, hits):
            qv = CaseView.from_understanding(u)
            return [net.predict(query_pair_features(qv.profile, h.profile, self.onto)) for h in hits]

        self._ranker_cache = (m['id'], rank)
        return rank, f'{m["name"]} v{m["version"]}'

    # --- головний метод ----------------------------------------------------------------------------
    def ask(self, prompt: str, *, user_id: int = 0, session_id: int | None = None, demo: bool = False,
            limit: int = 10, include_incompatible: bool = False, save: bool = True,
            context_override: dict | None = None) -> AIResponse:
        """Відповідь на репліку. ``context_override`` — відредагований користувачем активний контекст справи
        (замість збереженого в діалозі)."""
        raise RuntimeError('Архівний AI v21 вимкнено: походження старого корпусу не підтверджено. Використовуйте AI-аналітик v23 (ЄДРСР).')
        t0 = time.time()
        resp = AIResponse(prompt=prompt, mode='demo' if demo else 'real')
        if context_override is not None:
            context = _restore_understanding(context_override) if context_override else None
        else:
            context = self._context(session_id, user_id) if session_id else None
        u = self.understander.analyze(prompt, context=context)
        u.dialog_turn = (context.dialog_turn if context else 0) + 1
        for it in u.items:
            it.turn = it.turn or u.dialog_turn
        merged_note = ''
        sheet = getattr(self.understander, '_last_sheet', None)
        ctx_query = None
        if context and (_is_followup(prompt) or _refers_back(prompt) or _is_condition_edit(prompt) or
                        not (u.items or u.norms or u.case_numbers or u.doc_ids)):
            u = _merge_context(u, context)
            # Питання мають відповідати повному, вже оновленому контексту.
            u.questions, u.not_mentioned = [], []
            self.understander._questions(u, None)
            merged_note = 'Збережено попередні обставини діалогу; нові ознаки та обмеження мають пріоритет.'
            from .query_logic import StructuredQuery
            ctx_query = StructuredQuery.from_dict(context.conditions) if context.conditions else None
        sq = self._formalize(u, ctx_query, sheet, context)
        return self._run(u, resp, user_id=user_id, session_id=session_id, demo=demo, limit=limit,
                         include_incompatible=include_incompatible, save=save, t0=t0, merged_note=merged_note,
                         prev_questions=set(context.questions) if context else set(), had_context=context is not None, sq=sq)

    def reanalyze(self, context: dict, *, user_id: int = 0, session_id: int | None = None, demo: bool = False,
                  limit: int = 10, include_incompatible: bool = False, save: bool = True,
                  note: str = 'Повторний аналіз зі зміненими обставинами справи') -> AIResponse:
        """Повторний аналіз після редагування активного контексту (без розбору нового тексту — нічого не вигадується)."""
        t0 = time.time()
        u = _restore_understanding(context)
        u.prompt = note
        u.dialog_turn = (u.dialog_turn or 0) + 1
        if not u.intents:
            u.intents = ['find']
        u.questions, u.not_mentioned = [], []
        self.understander._questions(u, None)
        resp = AIResponse(prompt=note, mode='demo' if demo else 'real')
        from .query_logic import conditions_from_items
        sq = conditions_from_items(u, self.onto)
        return self._run(u, resp, user_id=user_id, session_id=session_id, demo=demo, limit=limit,
                         include_incompatible=include_incompatible, save=save, t0=t0,
                         merged_note='Використано відредагований вами активний контекст справи.', prev_questions=set(),
                         had_context=True, sq=sq)

    def active_context(self, session_id: int | None, user_id: int) -> dict | None:
        """Поточний накопичений контекст діалогу (для перегляду й редагування в інтерфейсі)."""
        if not session_id:
            return None
        ctx = self._context(session_id, user_id)
        return ctx.to_dict() if ctx else None

    def _formalize(self, u: Understanding, ctx_query, sheet, context: Understanding | None):
        """v20.4: природномовний запит → структуровані умови (з урахуванням попередніх умов діалогу)."""
        from .query_logic import formalize
        ctx_ev = []
        if context is not None:
            ctx_ev = [i.concept for i in context.items if i.role == 'evidence']
            if ctx_query is not None:
                ctx_ev += [c.predicate.split('.')[0] for c in ctx_query.conditions if '.' in c.predicate]
        if sheet is not None and getattr(sheet, 'text_len', -1) != len(u.prompt or ''):
            sheet = None
        sq, _ = formalize(u, self.onto, context=ctx_query, context_evidence=ctx_ev or None, sheet=sheet)
        return sq

    # --- v20.4: доказовий відбір за обов'язковими умовами -------------------------------------------
    def _strict_search(self, u: Understanding, sq, corpus: Corpus, hs: HybridSearch, *, limit: int):
        """MUST / MUST_NOT перевіряються для КОЖНОГО кандидата (після фільтрів метаданих) ДО ранжування.

        Повертає (ActiveSample, SearchResult підтверджених, список неперевірених кандидатів).
        Підтверджено = усі обов'язкові умови мають дослівне підтвердження в тексті (норма — у метаданих або тексті).
        Невідома обов'язкова ознака → «неперевірений кандидат» (окремо, з попередженням), НЕ збіг і НЕ статистика.
        """
        from .legal_facts import FALSE, TRUE, sheet_for_profile
        from .query_logic import MUST, MUST_NOT, ActiveSample, check_quotes, evaluate, finalize_verification
        from .retrieval import SearchResult
        from .search_service import RestrictedCorpus
        norm = u.primary_norm
        kw = {}
        if norm and norm.article:
            kw['article'] = norm.article
            if norm.code:
                kw['code'] = norm.code
            if norm.part:
                kw['part'] = norm.part
        if u.period:
            kw['date_from'] = u.period.date_from.isoformat() if u.period.date_from else ''
            kw['date_to'] = u.period.date_to.isoformat() if u.period.date_to else ''
        if u.instances:
            kw['instances'] = u.instances
        if u.verified_only:
            kw['verified_only'] = True
        ids = corpus.filter_ids(**kw) if kw else corpus.filter_ids()
        size = corpus.size()
        scope_parts = []
        if norm and norm.article:
            scope_parts.append(norm.label())
        if u.period:
            scope_parts.append('період ' + u.period.label())
        if u.instances:
            scope_parts.append('інстанція: ' + ', '.join(u.instances))
        hard = [c for c in sq.conditions if c.modality in (MUST, MUST_NOT) and c.kind == 'fact']
        scope = ('Активна вибірка: ' + '; '.join(scope_parts + [('НЕ ' if c.modality == MUST_NOT else '') + c.label.replace(
            'виключити рішення, де ', '') for c in hard]))
        sample = ActiveSample(ActiveSample.make_id(sq, corpus.label, size, {k: str(v) for k, v in kw.items()}),
                              [c.to_dict() for c in sq.conditions], scope, corpus.label, corpus.is_demo, candidates=len(ids))
        # попередній відбір за індексом понять: обов'язкова ознака TRUE/FALSE можлива лише там, де поняття згадано
        need = sorted({c.predicate.split('.')[0] for c in hard if c.modality == MUST and c.expected in (TRUE, FALSE)})
        if need and ids:
            cmap = corpus.concept_map(ids)
            qmap = corpus.qualifier_map(ids) if hasattr(corpus, 'qualifier_map') else {}
            fam = {cid: {cid, *[d for d in self.onto.concepts if cid in self.onto.ancestors(d)]} for cid in need}
            pre = [i for i in ids if all(fam[cid] & (set(cmap.get(i, {})) | set(qmap.get(i, {}))) for cid in need)]
            dropped = len(ids) - len(pre)
            if dropped:
                sample.not_mentioned = dropped
                sample.notes.append(f'{dropped} рішень не згадують обов’язкову обставину взагалі — її неможливо підтвердити; '
                                    'це відсутні дані (не «відсутній доказ»), до вибірки й статистики вони не входять.')
            ids = pre
        cache = getattr(self, '_fact_cache', None)
        if cache is None:
            cache = self._fact_cache = {}
        verdicts: dict[int, dict] = {}
        for i in range(0, len(ids), 400):
            chunk = ids[i:i + 400]
            rows = corpus.rows(chunk)
            for cid in chunk:
                row = rows.get(cid)
                if row is None:
                    continue
                prof = row['profile']
                key = (corpus.is_demo, cid, int(row.get('text_len') or 0), getattr(prof, 'version', 0))
                sheet = cache.get(key)
                if sheet is None:
                    sheet = sheet_for_profile(prof, self.onto, text_provider=lambda c=cid: corpus.text(c))
                    if len(cache) > 20000:
                        cache.clear()
                    cache[key] = sheet
                nstatus, _ = HybridSearch._norm(norm, prof)  # noqa: SLF001
                ver = evaluate(sq, sheet, row, prof, norm_level=nstatus)
                verdicts[cid] = ver
                sample.evaluated += 1
                for rec in ver['conditions']:
                    if rec['modality'] in (MUST, MUST_NOT):
                        if rec['status'] == 'not_met':
                            sample.excluded_by[rec['id']] = sample.excluded_by.get(rec['id'], 0) + 1
                        elif rec['status'] == 'unknown':
                            sample.unknown_by[rec['id']] = sample.unknown_by.get(rec['id'], 0) + 1
        sample.unknown_by = {k: v for k, v in sample.unknown_by.items() if v}
        sample.confirmed_ids = sorted(c for c, v in verdicts.items() if v['status'] == 'confirmed')
        sample.unverified_ids = sorted(c for c, v in verdicts.items() if v['status'] == 'unverified')
        sample.excluded = sum(1 for v in verdicts.values() if v['status'] == 'excluded')
        # ранжування — ЛИШЕ серед підтверджених (висока схожість не замінює невиконану умову)
        if sample.confirmed_ids:
            res = hs.search(u, RestrictedCorpus(corpus, set(sample.confirmed_ids)), limit=limit, include_incompatible=True,
                            strict_override=True)
        else:
            res = SearchResult([], [], {}, 0, size, corpus.label, False, '', [], [])
        res.corpus_size = size
        res.candidates = len(ids)
        res.filtered_out = dict(res.filtered_out or {})
        res.filtered_out['metadata'] = size - sample.candidates
        res.filtered_out['conditions_not_met'] = sample.excluded
        res.filtered_out['conditions_unknown'] = len(sample.unverified_ids)
        res.notes.insert(0, sample.explanation())
        sample.shown_top_k = len(res.hits)
        unver_hits = []
        if sample.unverified_ids:
            ur = hs.search(u, RestrictedCorpus(corpus, set(sample.unverified_ids)), limit=min(10, limit), include_incompatible=True,
                           strict_override=True, explain_top=min(10, limit))
            unver_hits = ur.hits
        # цитати перевіряються з поточним текстом рішення (жодної неіснуючої цитати)
        from .norms import extract_norms
        from .text import clean_text as _clean
        for h in list(res.hits) + list(unver_hits):
            ver = verdicts.get(h.case_id)
            if ver is None:
                continue
            text = _clean(corpus.text(h.case_id) or '')
            nrec = next((r for r in ver['conditions'] if r['kind'] == 'norm'), None)
            if nrec is not None and text and norm:
                from .text import split_sentences as _ss
                for n_ in extract_norms(text[:200000]):
                    if n_.article == norm.article and (not norm.code or n_.code == norm.code) and (not norm.part or n_.part == norm.part):
                        a, b = next(((x, y) for x, y in _ss(text) if x <= n_.start < y), (n_.start, n_.end))
                        if b - a > 240:
                            a, b = max(a, n_.start - 100), min(b, n_.end + 100)
                        q = text[a:b].strip()
                        nrec.update({'quote': q, 'start': text.find(q, a), 'end': text.find(q, a) + len(q), 'evidence': 'text'})
                        nrec['note'] = 'норму знайдено в тексті рішення'
                        break
            check_quotes(ver, text)
            finalize_verification(ver)
            sample.verifications[h.case_id] = ver
        # рішення, що втратили підтвердження під час звірки цитат, не лишаються серед збігів
        lost = [h for h in res.hits if sample.verifications.get(h.case_id, {}).get('status') != 'confirmed']
        if lost:
            res.hits = [h for h in res.hits if h not in lost]
            sample.confirmed_ids = [c for c in sample.confirmed_ids if c not in {h.case_id for h in lost}]
            sample.unverified_ids = sorted(set(sample.unverified_ids) | {h.case_id for h in lost})
            unver_hits = list(lost) + list(unver_hits)
        unver = []
        from .query_logic import completeness_info, source_info
        for h in unver_hits[:10]:
            d = h.to_dict()
            d['provenance'] = {**source_info(dict(h.row, id=h.case_id), h.profile), 'completeness': completeness_info(h.row, h.profile)}
            d['verification'] = sample.verifications.get(h.case_id)
            d['warning'] = ('⚠ НЕПЕРЕВІРЕНИЙ КАНДИДАТ: немає текстового підтвердження обов’язкових умов — це НЕ підтверджений збіг; '
                            'перевірте рішення вручну.')
            unver.append(d)
        return sample, res, unver

    def _run(self, u: Understanding, resp: AIResponse, *, user_id: int, session_id: int | None, demo: bool, limit: int,
             include_incompatible: bool, save: bool, t0: float, merged_note: str, prev_questions: set,
             had_context: bool, sq=None) -> AIResponse:
        prompt = resp.prompt
        from .query_logic import StructuredQuery
        sq = sq if sq is not None else StructuredQuery()
        u.conditions = sq.to_dict()
        resp.query = {**sq.to_dict(), 'summary': sq.summary_lines()}
        resp.data_mode = 'demo' if demo else 'real'
        resp.understanding = u.to_dict()
        resp.understood = u.summary_lines(self.onto) + ([merged_note] if merged_note else [])
        if sq.conditions:
            resp.understood.append('Формалізовані умови пошуку: ' + ' | '.join(sq.summary_lines()))
        for n_ in sq.notes:
            resp.understood.append('Не є умовою: ' + n_)
        if sq.removed:
            resp.understood.append('Знято умови: ' + '; '.join(sq.removed) + '.')
        for w in getattr(sq, 'conflicts', []) or []:
            resp.warnings.append('Суперечливі умови: ' + w)
        resp.questions = [q for q in u.questions if q not in prev_questions]
        try:
            from .anatomy import analyze_prompt
            resp.anatomy = analyze_prompt(u, self.onto).to_dict()
        except Exception:  # noqa: BLE001 — розбір для показу не повинен ламати відповідь
            resp.anatomy = {}
        resp.timings['understanding'] = round(time.time() - t0, 3)
        if _refers_back(prompt) and not had_context and not (u.items or u.norms or u.case_numbers or u.doc_ids):
            resp.questions = ['Немає попередньої вибірки, на яку можна послатися («цих / ці»). Спершу знайдіть справи, '
                              'наприклад: «Знайди справи за ст. 130 КУпАП», — а потім попросіть порівняти суди.']
            resp.limitations.append('Запит посилається на попередні результати, але в цьому діалозі їх ще немає.')
            resp.text = self._compose(resp)
            return self._finish(resp, user_id, session_id, save, t0, u)
        simple = _simple_local_reply(prompt)
        if simple is not None:
            resp.text = simple
            return self._finish(resp, user_id, session_id, save, t0, u)
        corpus = self.corpus(demo)
        if demo:
            resp.warnings.append('ДЕМО-РЕЖИМ: синтетичні навчальні приклади, НЕ реальні судові рішення. Статистика і висновки ілюстративні.')
        if u.is_empty:
            resp.text = self._compose(resp)
            return self._finish(resp, user_id, session_id, save, t0, u)
        if corpus.size() == 0:
            resp.limitations.append('Локальна база рішень порожня. Імпортуйте рішення з офіційних джерел у вкладці «Дані» '
                                    '(наприклад, відкритий набір ЄДРСР з data.gov.ua) або увімкніть ДЕМО-режим для ознайомлення.')
            resp.text = self._compose(resp)
            return self._finish(resp, user_id, session_id, save, t0, u)
        # 1) пошук за номером / ID
        looked: list[dict] = []
        if 'lookup' in u.intents:
            resp.lookup = self._lookup(u, corpus)
            looked = resp.lookup.get('rows', [])
        # 2) гібридний пошук (v20.4: при обов'язкових умовах — спершу доказовий відбір, потім ранжування лише підтверджених)
        hits = []
        sample = None
        if 'find' in u.intents or ('compare' in u.intents and len(looked) < 2) or 'statistics' in u.intents or 'arguments' in u.intents:
            ranker, rname = (None, '') if demo else self._ranker()
            hs = HybridSearch(self.onto, ranker, rname)
            t1 = time.time()
            if sq.strict:
                sample, res, unver = self._strict_search(u, sq, corpus, hs, limit=u.limit or limit)
                resp.sample = sample.to_dict()
                resp.unverified = unver
                resp.timings['verification'] = round(time.time() - t1, 3)
            else:
                # v20.5: формалізовані умови — єдине джерело обов'язкових критеріїв; ознаки, умови яких знято в діалозі,
                # більше не фільтрують вибірку через старий механізм «лише ті, де …»
                res = hs.search(u, corpus, limit=u.limit or limit, include_incompatible=include_incompatible,
                                strict_override=bool(sq.conditions) or bool(sq.removed))
            resp.timings['search'] = round(time.time() - t1, 3)
            resp.search = res.to_dict()
            from .query_logic import completeness_info, source_info
            for hd, h in zip(resp.search['hits'], res.hits):
                # v20.5: реквізити й походження КОЖНОГО знайденого рішення (і в звичайному, і в суворому пошуку)
                hd['provenance'] = {**source_info(dict(h.row, id=h.case_id), h.profile),
                                    'completeness': completeness_info(h.row, h.profile)}
            if sample is not None:
                ver = sample.verifications
                for hd in resp.search['hits']:
                    hd['verification'] = ver.get(hd['case_id'])
                resp.search['sample_id'] = sample.sample_id
                resp.search['strict'] = True
                resp.search['corpus_size'] = corpus.size()
                resp.search['candidates'] = sample.candidates
            hits = res.hits
            if not hits:
                if sample is not None:
                    resp.limitations.append('Жодне рішення в доступній базі не має текстового підтвердження ВСІХ обов’язкових умов. '
                                            'Рішення без підтвердження не показано як збіги (див. «Неперевірені кандидати»). '
                                            'Це не означає, що таких рішень немає в ЄДРСР.')
                else:
                    resp.limitations.append('Порівнянних справ за вашим описом у доступній базі не знайдено. Це не означає, що їх немає '
                                            'в реєстрі: база містить лише імпортовані рішення.')
        # 3) порівняння
        t2 = time.time()
        if 'compare' in u.intents and len(looked) >= 2:
            views = [CaseView.from_row(r) for r in looked[:3]]
            for i in range(len(views)):
                for j in range(i + 1, len(views)):
                    resp.comparisons.append(self.comparator.compare(views[i], views[j]).to_dict())
        elif hits and (u.items or 'compare' in u.intents):
            qv = CaseView.from_understanding(u)
            views = [CaseView.from_row(dict(h.row, profile=h.profile)) for h in hits[:5]]
            comps = [self.comparator.compare(qv, v) for v in views]
            resp.comparisons = [c.to_dict() for c in comps]
            resp.comparison_table = _table(comps)
            # попарно між знайденими справами з різними результатами
            if 'compare' in u.intents and len(views) >= 2:
                for i in range(min(3, len(views))):
                    for j in range(i + 1, min(4, len(views))):
                        if views[i].profile.outcome_obj.stat_group != views[j].profile.outcome_obj.stat_group:
                            resp.comparisons.append(self.comparator.compare(views[i], views[j]).to_dict())
                            break
        resp.timings['comparison'] = round(time.time() - t2, 3)
        # 4) аргументи сторін
        if hits:
            resp.arguments = arguments_effect([(h.title, h.profile) for h in hits], self.onto)
        # 5) твердження з цитатами
        if hits or looked:
            resp.claims = self._claims(u, hits, looked, corpus)
        # 6) статистика
        # Розподіл результатів за статтею доступний одразу після опису справи,
        # навіть якщо користувач не знає слова «статистика». Підписуємо базову
        # популяцію явно — це НЕ частка серед тільки схожих справ.
        if ('statistics' in u.intents or u.result_type == 'chart' or
                (u.primary_norm and ('find' in u.intents or 'compare' in u.intents or bool(u.items)))):
            t3 = time.time()
            resp.stats = self._population_stats(u, corpus, sample=sample).to_dict()
            resp.timings['statistics'] = round(time.time() - t3, 3)
        if hits and u.stat_outcomes:
            known = [h for h in hits if h.profile.outcome_obj.stat_group != 'unknown']
            k = sum(1 for h in known if h.profile.outcome_obj.stat_group in u.stat_outcomes or h.profile.outcome_obj.code in u.stat_outcomes)
            lo, hi = wilson(k, len(known))
            resp.hit_stats = {'k': k, 'n': len(known), 'ci': [round(lo, 3), round(hi, 3)], 'missing': len(hits) - len(known),
                              'insufficient': len(known) < MIN_ESTIMATE,
                              'labels': [oc.OUTCOME_LABELS[o] for o in u.stat_outcomes]}
        # обмеження та попередження
        if not demo:
            unverified = sum(1 for h in hits if h.row.get('verification') in ('unverified', ''))
            if unverified:
                resp.warnings.append(f'{unverified} зі знайдених рішень не звірено з першоджерелом — перевірте за посиланнями.')
        pn = u.primary_norm
        if pn and pn.article and not pn.code and not demo:
            codes = [c for c, n_ in self.search_service._norm_breakdown(self.search_service.light_rows(False),  # noqa: SLF001
                                                                         NormRef(article=pn.article)).items() if c]
            if len(codes) > 1:
                q = (f'Ст. {pn.article} є в різних кодексах ({", ".join(codes)}). Який кодекс маєте на увазі? '
                     'Поки показую всі — результати можуть змішувати різні правопорушення.')
                if q not in prev_questions:
                    resp.questions.insert(0, q)
        if 'compare' in u.intents and _COURTS_RE.search(prompt or ''):
            try:
                resp.court_comparison = self._court_comparison(u, corpus, sample=sample)
            except Exception as exc:  # noqa: BLE001
                resp.limitations.append(f'Порівняння судів не виконано: {exc}')
        if hits and not corpus.semantic_ready():
            resp.limitations.append('Семантична модель ще не навчена (мало документів) — працюють лексичний і поняттєвий канали.')
        if not demo and not self.storage.active_model():
            resp.limitations.append('Навчена нейромережа JM-PairNet не активна (немає перевіреного корпусу розмічених пар) — '
                                    'ранжування виконано без неї. Це штатний режим.')
        resp.text = self._compose(resp)
        return self._finish(resp, user_id, session_id, save, t0, u)

    # --- частини ------------------------------------------------------------------------------------
    def _context(self, session_id: int, user_id: int) -> Understanding | None:
        try:
            msgs = self.storage.messages(session_id, user_id)
        except Exception:  # noqa: BLE001
            return None
        for m in reversed(msgs):
            data = (m.get('payload') or {}).get('understanding') or {}
            if m['role'] == 'assistant' and data.get('prompt'):
                # Важливо: беремо збережений СКЛАДЕНИЙ контекст, а не тільки текст
                # останньої репліки (інакше третій запит забуває перший).
                return _restore_understanding(data)
        return None

    def _lookup(self, u: Understanding, corpus: Corpus) -> dict:
        rows, found, missing = [], [], []
        for num in u.case_numbers:
            got = corpus.lookup_case_number(num)
            if got:
                for g in got:
                    g = _with_profile(g)
                    rows.append(g)
                    found.append({'query': num, 'case_id': g.get('id'), 'title': f'№ {g.get("case_number")}', 'court': g.get('court'),
                                  'date': g.get('decision_date'), 'url': g.get('source_url', ''),
                                  'outcome': g['profile'].outcome_obj.label, 'verification': g.get('verification', '')})
            else:
                missing.append(num)
        for d in u.doc_ids:
            g = corpus.lookup_doc_id(d)
            if g:
                g = _with_profile(g)
                rows.append(g)
                found.append({'query': d, 'case_id': g.get('id'), 'title': f'№ {g.get("case_number")}', 'court': g.get('court'),
                              'date': g.get('decision_date'), 'url': g.get('source_url', ''),
                              'outcome': g['profile'].outcome_obj.label, 'verification': g.get('verification', '')})
            else:
                missing.append(f'ID {d}')
        msg = ''
        if missing:
            msg = f'У локальній базі немає: {", ".join(missing)}. {REGISTRY_HINT}'
        return {'found': found, 'missing': missing, 'message': msg, 'rows': rows}

    def _claims(self, u: Understanding, hits, looked, corpus: Corpus) -> list[dict]:
        focus = {i.concept for i in u.items} or None
        items, texts = [], {}
        for h in hits[:8]:
            t = corpus.text(h.case_id)
            texts[h.case_id] = t
            items.append((dict(h.row, id=h.case_id), h.profile, t))
        for r in looked[:3]:
            cid = r.get('id')
            t = r.get('text') or corpus.text(cid)
            texts[cid] = t
            items.append((r, r['profile'], t))
        claims = []
        for row, prof, text in items:
            claims.extend(self.precedents.claims_for_case(row, prof, text, focus))
        for it in u.case_items():
            if it.status == 'negated' and it.role == 'evidence' and not self.onto.get(it.concept).parent:
                claims.extend(self.precedents.pattern_claims([(dict(h.row, id=h.case_id), h.profile, texts.get(h.case_id, ''))
                                                              for h in hits], it.concept, -1))
                break
        valid = validate(claims, texts)
        return [c.to_dict() for c in valid[:40]]

    def _population_filters(self, u: Understanding):
        from .search_service import SearchFilters
        f = SearchFilters()
        if u.primary_norm and u.primary_norm.article:
            f.norm = u.primary_norm.label()
        if u.period:
            f.date_from = u.period.date_from.isoformat() if u.period.date_from else ''
            f.date_to = u.period.date_to.isoformat() if u.period.date_to else ''
        if len(u.instances) == 1:
            f.instance = u.instances[0]
        return f

    def _population_ids(self, u: Understanding, corpus: Corpus, sample=None) -> tuple[list[int], str]:
        """Уся група (не лише топ схожих): норма + період + інстанція + жорсткі критерії «лише ті, де …».

        v20.4: якщо є обов'язкові умови — це АКТИВНА ВИБІРКА (рішення з підтвердженням усіх умов), та сама,
        що й для списку знайдених рішень і порівняння судів."""
        if sample is not None:
            return list(sample.confirmed_ids), sample.scope
        from .retrieval import strict_check, strict_requirements
        f = self._population_filters(u)
        svc = self.search_service
        ids = svc.filter_ids(f, demo=corpus.is_demo)
        if len(u.instances) > 1:
            rows = corpus.rows(ids)
            ids = [i for i in ids if i in rows and rows[i].get('instance') in u.instances]
        req = strict_requirements(u)
        crit = ''
        if req:
            cmap = corpus.concept_map(ids)
            ids = [i for i in ids if strict_check(self.onto, req, cmap.get(i, {})) == 'ok']
            crit = ', лише справи, де ' + ', '.join(f'{self.onto.label(c).lower()} — {"є" if p_ == 1 else "відсутнє"}'
                                                   for c, p_ in req.items())
        scope = 'Усі записи бази' + (f' за {f.norm_spec().label()}' if f.norm else '') + (
            f', період {u.period.label()}' if u.period else '') + (
            ', інстанція: ' + ', '.join(u.instances) if u.instances else '') + crit
        return ids, scope

    def _population_stats(self, u: Understanding, corpus: Corpus, sample=None):
        """Статистика групи через спільний SearchService — та сама вибірка, що й у «Статистичному центрі».

        v20.2: норма порівнюється з кодексом і частиною. v20.3: враховано жорсткі критерії «лише ті, де …».
        v20.4: при обов'язкових умовах — лише активна вибірка (усі умови підтверджено текстом).
        """
        f = self._population_filters(u)
        ids, scope = self._population_ids(u, corpus, sample=sample)
        if sample is not None and not ids:
            from .search_service import sample_summary
            empty = {'n': 0, 'case_ids': [], 'insufficient': True, 'missing': {}}
            return _DictStats({'n': 0, 'sections': [], 'data_status': {}, 'excluded_demo': 0, 'scope': scope, 'insufficient': True,
                               'summary': sample_summary(empty, [c['label'] for c in sample.criteria
                                                                 if c.get('modality') in ('MUST', 'MUST_NOT')],
                                                         demo=corpus.is_demo, sample_id=sample.sample_id),
                               'sample_id': sample.sample_id, 'case_ids': [],
                               'missing': {'unverified': len(sample.unverified_ids), 'excluded': sample.excluded},
                               'warnings': ['Недостатньо даних: жодне рішення не має текстового підтвердження всіх обов’язкових '
                                            f'умов (неперевірених кандидатів: {len(sample.unverified_ids)}). Частки не обчислюються.']})
        data = self.search_service.statistics(f, demo=corpus.is_demo, ids=ids[:50000], scope=scope)
        from .search_service import sample_summary
        if sample is not None:
            data['sample_id'] = sample.sample_id
            data['missing'] = {**(data.get('missing') or {}), 'unverified': len(sample.unverified_ids), 'excluded': sample.excluded}
            data['warnings'].insert(0, sample.explanation())
            filters = [c['label'] for c in sample.criteria if c.get('modality') in ('MUST', 'MUST_NOT')]
        else:
            filters = f.describe()
        data['summary'] = sample_summary(data, filters, demo=corpus.is_demo, sample_id=data.get('sample_id', ''))
        data['sample_id'] = data['summary']['sample_id']
        if len(ids) > 50000:
            data['warnings'].append(f'Статистику обмежено першими 50 000 з {len(ids)} рішень групи (обмеження пам\'яті).')
        return _DictStats(data)

    def _court_comparison(self, u: Understanding, corpus: Corpus, sample=None) -> dict:
        """Порівняння судів у межах поточної групи: частка сприятливих результатів, 95% ДІ Вілсона,
        точний тест Фішера «суд проти решти» з поправкою Голма. Лише опис — не доказ порушень."""
        from collections import Counter, defaultdict
        from .statistics import FAVOURABLE, MIN_N, fisher_exact, holm
        ids, scope = self._population_ids(u, corpus, sample=sample)
        rows = corpus.rows(ids)
        by_court: dict[str, list] = defaultdict(list)
        missing = 0
        for i, r in rows.items():
            g = r['profile'].outcome_obj.stat_group
            if g == 'unknown':
                missing += 1          # результат не визначено — не входить до знаменника (≠ «несприятливий»)
                continue
            by_court[r.get('court') or 'суд не вказано'].append((i, g, r.get('case_number')))
        n = sum(len(v) for v in by_court.values())
        fav_total = sum(1 for v in by_court.values() for _, g, _ in v if g in FAVOURABLE)
        out, tested = [], []
        for court, items in sorted(by_court.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            m = len(items)
            k = sum(1 for _, g, _ in items if g in FAVOURABLE)
            lo, hi = wilson(k, m)
            row = {'court': court, 'n': m, 'favourable': k, 'share': round(k / m, 4) if m else None, 'ci': [round(lo, 4), round(hi, 4)],
                   'insufficient': m < MIN_ESTIMATE,
                   'outcomes': {oc.OUTCOME_LABELS.get(g, g): c for g, c in Counter(g for _, g, _ in items).most_common()},
                   'cases': [{'case_id': i, 'case_number': num} for i, _, num in items][:200]}
            if m >= MIN_N and n - m >= MIN_N:
                row['p_value'] = round(fisher_exact(k, m - k, fav_total - k, (n - m) - (fav_total - k)), 5)
                tested.append(row)
            out.append(row)
        for row, adj in zip(tested, holm([r['p_value'] for r in tested])):
            row['p_holm'] = round(adj, 5)
            row['candidate'] = adj < 0.05
        notes = ['«Сприятливий» = провадження закрито, виправдано, звільнено, повернуто, скасовано / новий розгляд.',
                 'Розбіжності між судами — кандидати для експертної перевірки, а НЕ встановлені порушення: різниця може '
                 'пояснюватися складом справ, доказами, інстанцією, редакцією закону.']
        if not tested:
            notes.append(f'Для статистичної перевірки потрібно ≥ {MIN_N} рішень у суді й ≥ {MIN_N} в решті — показано лише описові частки.')
        if missing:
            notes.append(f'Рішень із невизначеним результатом: {missing} — не входять до знаменників (невідоме ≠ несприятливе).')
        if any(r['insufficient'] for r in out):
            notes.append(f'«Недостатньо даних» — у суді менше {MIN_ESTIMATE} рішень з відомим результатом; частку не оцінено.')
        return {'scope': scope, 'n': n, 'courts': len(by_court), 'rows': out, 'notes': notes, 'missing': missing,
                'sample_id': sample.sample_id if sample is not None else ''}

    def _finish(self, resp: AIResponse, user_id: int, session_id: int | None, save: bool, t0: float, u: Understanding) -> AIResponse:
        resp.timings['total'] = round(time.time() - t0, 3)
        if save and user_id is not None:
            try:
                if session_id is None:
                    session_id = self.storage.create_session(user_id, (resp.prompt or 'Запит')[:80])
                self.storage.add_message(session_id, user_id, 'user', resp.prompt, {'mode': resp.mode})
                payload = resp.to_dict()
                if payload.get('lookup'):
                    payload['lookup'] = {k: v for k, v in payload['lookup'].items() if k != 'rows'}
                self.storage.add_message(session_id, user_id, 'assistant', resp.text, payload)
                resp.session_id = session_id
            except PermissionError:
                resp.warnings.append('Не вдалося зберегти в історію: діалог належить іншому акаунту.')
        if resp.lookup:
            resp.lookup = {k: v for k, v in resp.lookup.items() if k != 'rows'}
        return resp

    # --- текст відповіді -----------------------------------------------------------------------------
    def _compose(self, r: AIResponse) -> str:
        out: list[str] = []
        if r.warnings:
            out += ['⚠ ' + w for w in r.warnings] + ['']
        out += ['■ Відповідь'] + _lead_answer(r)
        out += ['', '■ Що я зрозумів (деталі розпізнавання)']
        out += ['• ' + x for x in r.understood]
        if r.lookup:
            out += ['', '■ Пошук за номером / ID']
            for f in r.lookup['found']:
                out.append(f'• Знайдено {f["title"]} — {f.get("court") or "суд не вказано"}, {f.get("date") or "дата невідома"}; '
                           f'результат: {f["outcome"].lower()}; дані: {VERIFICATION_UK.get(f.get("verification"), f.get("verification"))}.'
                           + (f' Першоджерело: {f["url"]}' if f.get('url') else ' Посилання на першоджерело в даних відсутнє.'))
            if r.lookup.get('message'):
                out.append('• ' + r.lookup['message'])
        if r.query and r.query.get('conditions'):
            out += ['', '■ Умови запиту (формалізовано; MUST — обов’язково, MUST_NOT — заборонено, SHOULD — бажано, '
                        'UNKNOWN — стан не встановлено)']
            for c in r.query['conditions']:
                if c['origin'] == 'case' and c['modality'] == 'SHOULD':
                    continue
                src = f' ← «{c["quote"][:120]}»' if c.get('quote') else ''
                out.append(f'• [{c["id"]}] {c["modality"]}: {c["label"]}{src}' + (f' ({c["note"]})' if c.get('note') else ''))
        s = r.search
        if s and r.sample:
            sm = r.sample
            out += ['', f'■ Підтверджені збіги: показано {len(s["hits"])} з {sm["n"]} рішень активної вибірки {sm["sample_id"]} '
                        f'(корпус: {s["corpus_label"]}, {s["corpus_size"]} записів; після фільтрів метаданих — {sm["candidates"]})']
            out.append(sm['explanation'])
            for line in _breakdown(sm, r.query.get('conditions', []) if r.query else []):
                out.append('  ' + line)
            for h in s['hits']:
                out.append(f'{h["rank"]}. {h["title"]} — схожість {h["score"]:.2f} · ✔ усі обов’язкові умови підтверджено')
                out += ['    ' + line for line in _verification_lines(h.get('verification'))]
                out += ['    ' + line for line in h['explanation'][:4]]
            if r.unverified:
                out += ['', f'■ ⚠ Неперевірені кандидати ({sm["unverified"]}; показано {len(r.unverified)}) — НЕ підтверджені збіги, '
                            'не входять до статистики']
                for h in r.unverified:
                    out.append(f'• {h["title"]}: ' + ((h.get('verification') or {}).get('reason') or ''))
                    out += ['    ' + line for line in _verification_lines(h.get('verification'))]
        elif s:
            out += ['', f'■ Знайдені справи ({len(s["hits"])} з {s["candidates"]} кандидатів; корпус: {s["corpus_label"]}, {s["corpus_size"]} записів)']
            if s['filtered_out']:
                parts = []
                if s['filtered_out'].get('metadata'):
                    parts.append(f'за нормою/періодом/інстанцією — {s["filtered_out"]["metadata"]}')
                if s['filtered_out'].get('outcome'):
                    parts.append(f'за бажаним результатом — {s["filtered_out"]["outcome"]}')
                if parts:
                    out.append('Відфільтровано: ' + '; '.join(parts) + '.')
            if s['excluded']:
                out.append(f'Юридично непорівнянних справ відкинуто: {len(s["excluded"])} (причини — у вкладці «Відкинуті»).')
            for h in s['hits']:
                out.append(f'{h["rank"]}. {h["title"]} — схожість {h["score"]:.2f}')
                out += ['    ' + line for line in h['explanation']]
                if h['row'].get('source_url'):
                    out.append(f'    Першоджерело: {h["row"]["source_url"]}')
            out += ['  ' + n for n in s['notes']]
        if r.comparison_table:
            t = r.comparison_table
            out += ['', '■ Порівняння вашої справи зі знайденими (12 критеріїв — у таблиці)']
            for col in t['columns']:
                out.append(f'• {col["title"]}: рівень схожості — {col["level"]} ({col["similarity"]:.2f}); {col["comparability"]}.')
        pair = [c for c in r.comparisons if c['a_key'] != 'query']
        if pair:
            out += ['', '■ Порівняння справ між собою']
            for c in pair:
                out.append(f'• {c["a"]} ↔ {c["b"]}: схожість {c["level"]} ({c["similarity"]:.2f}), {c["comparability"]}.')
                if c['outcome_difference']:
                    out.append('  ' + c['outcome_difference'])
                if c['different_evidence']:
                    out.append('  Відмінні докази: ' + '; '.join(c['different_evidence'][:4]))
                if c['procedural_differences']:
                    out.append('  Процесуальні відмінності: ' + '; '.join(c['procedural_differences'][:4]))
                for p in c['possible_reasons']:
                    out.append('  Можлива причина: ' + p)
        if r.arguments:
            out += ['', '■ Аргументи захисту у знайдених справах (описово, не прогноз)']
            for a in r.arguments[:8]:
                out.append(f'• {a["label"]}: суд погодився — {len(a["accepted"])}, відхилив — {len(a["rejected"])}, '
                           f'не визначено — {len(a["unclear"])}; у справах зі сприятливим для особи результатом — {len(a["favourable_outcome"])}.'
                           + (f' Справи: {", ".join(a["accepted"][:3])}' if a['accepted'] else ''))
        if r.claims:
            out += ['', '■ Твердження з посиланням на конкретні рішення']
            for c in r.claims[:12]:
                refs = '; '.join(x['ref'] for x in c['citations'][:3])
                out.append(f'• {c["text"]} [{refs}]')
                out.append(f'    «{c["citations"][0]["quote"][:300]}»')
                if c.get('caveat'):
                    out.append('    ' + c['caveat'])
        if r.court_comparison:
            cc = r.court_comparison
            out += ['', f'■ Порівняння судів ({cc["scope"]}; n={cc["n"]}, судів: {cc["courts"]})']
            for row in cc['rows'][:12]:
                if row.get('insufficient') or row.get('share') is None:
                    out.append(f'• {row["court"]}: {row["favourable"]} з {row["n"]} сприятливих — недостатньо даних для оцінки частки')
                    continue
                out.append(f'• {row["court"]}: {row["favourable"]} з {row["n"]} сприятливих ({row["share"]:.0%}; 95% ДІ '
                           f'{row["ci"][0]:.0%}–{row["ci"][1]:.0%})' + (f'; p(Голм)={row["p_holm"]}' if 'p_holm' in row else ''))
            out += ['  ' + x for x in cc['notes']]
        if r.hit_stats:
            hs = r.hit_stats
            if hs.get('insufficient'):
                out += ['', f'■ Частка «{", ".join(hs["labels"]).lower()}» серед знайдених: недостатньо даних '
                            f'({hs["k"]} з {hs["n"]} з відомим результатом).']
            else:
                out += ['', f'■ Частка «{", ".join(hs["labels"]).lower()}» серед знайдених: {hs["k"]} з {hs["n"]} '
                            f'(95% ДІ {hs["ci"][0]:.0%}–{hs["ci"][1]:.0%}). Це опис вибірки, не прогноз.']
        if r.stats:
            st = r.stats
            out += ['', f'■ Юриметрія ({st["scope"]}; n={st["n"]})' + (f' · вибірка {st["sample_id"]}' if st.get('sample_id') else '')]
            from .search_service import summary_lines
            out += ['  ' + x for x in summary_lines(st.get('summary') or {})]
            out += ['⚠ ' + w for w in st['warnings']]
            sec = next((x for x in st['sections'] if x['key'] == 'outcomes'), None)
            if sec:
                for row in sec['rows']:
                    out.append('• ' + share_line(row))
        if r.questions:
            out += ['', '■ Що варто уточнити (необов’язково)'] + ['? ' + q for q in r.questions[:2]]
        if r.limitations:
            out += ['', '■ Обмеження'] + ['• ' + x for x in r.limitations]
        out += ['', 'Усі обчислення виконано локально, без звернень до зовнішніх AI-сервісів. Це аналітична довідка, а не юридична консультація.']
        return '\n'.join(out)

    # --- окремі операції для інтерфейсу -----------------------------------------------------------------
    def compare_ids(self, a_id: int, b_id: int, *, demo: bool = False) -> dict:
        corpus = self.corpus(demo)
        rows = corpus.rows([a_id, b_id])
        if a_id not in rows or b_id not in rows:
            raise ValueError('Одну зі справ не знайдено.')
        ra, rb = dict(rows[a_id], id=a_id), dict(rows[b_id], id=b_id)
        return self.comparator.compare(CaseView.from_row(ra), CaseView.from_row(rb)).to_dict()

    def statistics(self, *, article: str = '', demo: bool = False, filters=None) -> dict:
        """Статистика через спільний SearchService (та сама логіка вибірки, що й у всіх розділах)."""
        from .search_service import SearchFilters
        f = filters or SearchFilters(norm=article)
        return self.search_service.statistics(f, demo=demo)

    def case_details(self, case_id: int, *, demo: bool = False) -> dict | None:
        corpus = self.corpus(demo)
        rows = corpus.rows([case_id])
        if case_id not in rows:
            return None
        r = dict(rows[case_id], id=case_id)
        prof: CaseProfile = r.pop('profile')
        hist = [] if demo else self.storage.case_history(case_id)
        return {'row': r, 'profile': json.loads(prof.to_json()), 'text': corpus.text(case_id), 'history': hist}

    def maybe_train_semantic(self, progress=None) -> dict | None:
        n = self.storage.count_cases()
        if n >= 50 and (not self.indexer.ri or not self.indexer.ri.ready or n > 2 * (self.indexer.ri.docs_seen or 1)):
            return self.indexer.train_semantic(progress=progress)
        return None

    def diagnose(self) -> dict:
        import socket
        st = self.storage.summary()
        checks = {
            'engine_version': ENGINE_VERSION, 'ontology': self.onto.stats(), 'ontology_user_errors': self.onto_errors,
            'storage': st, 'semantic_model': bool(self.indexer.ri and self.indexer.ri.ready),
            'semantic_model_id': self.indexer.ri.model_id if self.indexer.ri else '',
            'active_nn_model': (self.storage.active_model() or {}).get('version', ''),
            'external_ai_apis': 'не використовуються (жодних ключів API, жодних звернень до хмарних AI)',
        }
        try:  # перевірка, що рушій працює без мережі: жодного з'єднання не створюється під час відповіді
            u = self.understander.analyze('Водій відмовився від огляду, відеозапису немає, ч. 1 ст. 130 КУпАП')
            checks['self_test_understanding'] = bool(u.items and u.primary_norm)
        except Exception as exc:  # noqa: BLE001
            checks['self_test_understanding'] = f'помилка: {exc}'
        checks['python_socket_available'] = hasattr(socket, 'socket')
        return checks


class _DictStats:
    """Обгортка готового словника статистики з методом to_dict() (сумісність із попереднім API)."""

    def __init__(self, data: dict):
        self.data = data

    def to_dict(self) -> dict:
        return self.data


def _with_profile(row: dict) -> dict:
    row = dict(row)
    if not isinstance(row.get('profile'), CaseProfile):
        row['profile'] = CaseProfile.from_json(row.get('profile_json') or '{}')
    return row


def _restore_understanding(data: dict) -> Understanding:
    """Відновлення попереднього розбору без повторного розпізнавання коротких follow-up реплік."""
    u = Understanding(prompt=data.get('prompt') or '', language=data.get('language') or 'uk')
    for key in ('intents', 'case_numbers', 'doc_ids', 'inferred_norms', 'desired_outcomes', 'desired_grounds',
                'instances', 'courts', 'regions', 'event_dates', 'focus', 'stat_outcomes', 'questions',
                'not_mentioned', 'contradictions'):
        setattr(u, key, list(data.get(key) or []))
    u.norms = [NormRef(**{k: v for k, v in n.items() if k in NormRef.__dataclass_fields__})
               for n in data.get('norms', []) if isinstance(n, dict)]
    n = data.get('primary_norm')
    if isinstance(n, dict):
        u.primary_norm = NormRef(**{k: v for k, v in n.items() if k in NormRef.__dataclass_fields__})
    u.items = [__restore_item(x) for x in data.get('items', []) if isinstance(x, dict)]
    p = data.get('period')
    if isinstance(p, dict):
        try:
            u.period = Period(date.fromisoformat(p['from']) if p.get('from') else None,
                              date.fromisoformat(p['to']) if p.get('to') else None,
                              p.get('text') or '', p.get('kind') or 'explicit')
        except (ValueError, TypeError):
            pass
    u.fact_text = data.get('fact_text') or ''
    u.criteria_text = data.get('criteria_text') or ''
    u.result_type = data.get('result_type') or 'list'
    u.limit = data.get('limit')
    u.verified_only = bool(data.get('verified_only', False))
    u.dialog_turn = int(data.get('dialog_turn') or 0)
    u.request_spans = [list(x) for x in (data.get('request_spans') or []) if isinstance(x, (list, tuple)) and len(x) == 2]
    u.conditions = dict(data.get('conditions') or {})
    u.claims = list(data.get('claims') or [])
    return u


def __restore_item(item: dict):
    from .understanding import Item
    return Item(**{k: v for k, v in item.items() if k in Item.__dataclass_fields__})


_FOLLOWUP = re.compile(r'^\s*(?:а\b|і\b|та\b|ну\b|тепер\b|тоді\b|лише\b|тільки\b|виключно\b|'
                       r'не\s+включа\w*|не\s+показу\w*|не\s+врахову\w*|виключи\w*|відкинь\w*|залиш\w*\s+лише|'
                       r'додай\s+умов\w*|ще\s+умов\w*|'
                       r'ще\b|за\s+\d{4}\b|без\b|з\s+відео\b|а\s+якщо\b|'
                       r'а\s+коли\b|скільки\s+з\s+них\b)', re.I)


def _is_followup(prompt: str) -> bool:
    return bool(len(prompt.strip()) <= 260 and _FOLLOWUP.search(prompt))


_BACKREF = re.compile(r"\b(?:цих|ці|них|їх|ними|цими|цим|тих|этих|эти|них|ними|these|those|them)\b", re.I)
_COURTS_RE = re.compile(r"\bсуд(?:и|ів|ами|ах|ам|ов|ы|ам)\b|\bcourts\b|\bсудов\w*\b", re.I)


_COND_EDIT = re.compile(r"\b(?:прибери|приберіть|зніми|зніміть|скасуй|скасуйте|не\s+враховуй|убери|уберите|отмени|remove)\b"
                        r"(?:\s+\S+){0,2}?\s+(?:умов\w*|критері\w*|обмеженн\w*|фільтр\w*|условие|condition)", re.I)


def _is_condition_edit(prompt: str) -> bool:
    """«Прибери умову про дослідження» — редагування умов поточного діалогу."""
    return bool(_COND_EDIT.search(prompt or ''))


def _refers_back(prompt: str) -> bool:
    """«Порівняй рішення цих судів» — посилання на попередню вибірку діалогу."""
    return bool(len((prompt or '').strip()) <= 260 and _BACKREF.search(prompt or ''))


def _merge_context(u: Understanding, ctx: Understanding) -> Understanding:
    # Нова деталь перезаписує попередній статус тієї самої ознаки, а не губиться.
    # Якщо людина уточнила «а з відеозаписом?», попереднє «відео немає»
    # не повинно одночасно залишатися позитивним і негативним критерієм.
    revised = {i.concept for i in u.items}
    items = {(i.concept, i.origin): i for i in ctx.items if i.concept not in revised}
    items.update({(i.concept, i.origin): i for i in u.items})
    has_new_case_fact = bool(u.case_items())
    u.items = list(items.values())
    if not u.norms:
        u.norms = list(ctx.norms)
        u.primary_norm = ctx.primary_norm
    if not u.inferred_norms and not u.norms:
        u.inferred_norms = list(ctx.inferred_norms)
    if not has_new_case_fact:
        u.fact_text = ctx.fact_text
    u.criteria_text = u.criteria_text or ctx.criteria_text
    if not u.desired_outcomes and not re.search(r'\b(?:всі|усі|всех|все|any)\b', u.prompt, re.I):
        u.desired_outcomes = list(ctx.desired_outcomes)
        u.desired_grounds = list(ctx.desired_grounds)
    if not u.period:
        u.period = ctx.period
    if not u.instances:
        u.instances = list(ctx.instances)
    if not u.courts:
        u.courts = list(ctx.courts)
    if not u.regions:
        u.regions = list(ctx.regions)
    if not u.limit:
        u.limit = ctx.limit
    if not u.verified_only:
        u.verified_only = ctx.verified_only
    if 'find' not in u.intents and not (u.case_numbers or u.doc_ids):
        u.intents.insert(0, 'find')
    return u


def _simple_local_reply(prompt: str) -> str | None:
    """Лише детерміновані команди програми, не удавана універсальна генеративна LLM."""
    value = re.sub(r'[!?.,\s]+$', '', prompt.casefold().strip())
    if re.fullmatch(r'(?:привіт|вітаю|добрий день|доброго дня|добрий вечір|hello|hi|привет|здравствуй)', value):
        return ('Вітаю! Я локальний аналітичний рушій JuriMetrics. Опишіть обставини справи '
                'або назвіть статтю: я спробую знайти подібні рішення в імпортованій базі, '
                'порівняти докази та показати статистику. Універсальною розмовною LLM я не є.')
    if value in ('що ти вмієш', 'що ти можеш', 'як користуватися', 'як почати', 'помощь', 'help', 'що робити'):
        return ('Я працюю з локально завантаженими судовими рішеннями: шукаю за змістом і нормою, '
                'порівнюю 12 ознак, будую діаграми результатів і показую джерела. '
                'Для старту імпортуйте CSV/JSON/TXT з рішеннями у вкладці «Мої дані». '
                'Якщо рішень немає, увімкніть ДЕМО-режим (це вигадані приклади). '
                'Можу обробляти уточнення у тому самому діалозі; не використовую хмарні AI API.')
    return None


def _lead_answer(r: AIResponse) -> list[str]:
    """Стисле, перевірюване резюме насамперед, перед великою технічною розшифровкою."""
    lines: list[str] = []
    if any('база рішень порожня' in x for x in r.limitations):
        return ['У локальній базі цього ШІ зараз немає судових рішень. Тому я можу розібрати '
                'опис, але НЕ можу перевірити аналогічні справи або побудувати фактичну статистику. '
                'Імпортуйте рішення у вкладці «Мої дані» або окремо увімкніть ДЕМО.']
    hits = (r.search or {}).get('hits', [])
    if r.search and r.sample:
        sm = r.sample
        if r.mode == 'demo':
            lines.append('ДЕМО: синтетичні приклади — перевірка логіки, НЕ доказ закономірностей реальної практики.')
        if hits:
            lines.append(f'Підтверджено {sm["n"]} рішень, у яких текстом рішення обґрунтовано ВСІ обов’язкові умови запиту '
                         f'(вибірка {sm["sample_id"]}); показано найкращі {len(hits)} за схожістю.')
            first = hits[0]
            lines.append(f'Найближчий підтверджений збіг: {first["title"]}; схожість {first["score"]:.2f}.')
        else:
            lines.append('Жодне рішення в доступному корпусі не має текстового підтвердження всіх обов’язкових умов. '
                         'Схожі, але не підтверджені рішення як збіги не показуються.')
        if sm.get('unverified'):
            lines.append(f'⚠ Ще {sm["unverified"]} кандидатів мають невідомий стан обов’язкової умови — їх показано окремо '
                         'як НЕПЕРЕВІРЕНІ (не збіги, не статистика).')
    elif r.search:
        if hits:
            label = 'ДЕМО-прикладів' if r.mode == 'demo' else 'справ'
            lines.append(f'Знайдено {len(hits)} {label} у доступному корпусі з {r.search["corpus_size"]} записів. '
                         'Це схожість за ознаками, а не передбачення рішення суду.')
            first = hits[0]
            lines.append(f'Найближчий результат: {first["title"]}; оцінка схожості {first["score"]:.2f}. '
                         + (f'Джерело: {first["row"]["source_url"]}' if first['row'].get('source_url') and r.mode != 'demo'
                            else 'Дивіться відомості й обмеження у вкладці «Справи».'))
        else:
            lines.append('У доступному корпусі порівнянних рішень за цим описом і фільтрами не знайдено. '
                         'Це не означає, що таких рішень немає в ЄДРСР.')
    elif r.lookup:
        lines.append(f'За номером/ID знайдено {len(r.lookup["found"])} записів; '
                     f'не знайдено {len(r.lookup["missing"])}.')
    if r.stats:
        st = r.stats
        if st.get('insufficient') or not st.get('n'):
            lines.append(f'Статистика: недостатньо даних ({st["scope"]}, n={st.get("n", 0)}).')
        elif st.get('sample_id'):
            lines.append(f'Статистика за тією самою вибіркою {st["sample_id"]}: n={st["n"]} (усі підтверджені рішення, '
                         'не лише показані в списку).')
        else:
            lines.append(f'Статистика: {st["scope"]}, n={st["n"]}. Це розподіл усіх доступних рішень у цій групі, '
                         'НЕ лише найбільш схожих; дивіться діаграму у вкладці «Статистика».')
    if not lines:
        lines.append('Розібрано опис і параметри запиту. Для змістовного висновку потрібні рішення, '
                     'які відповідають указаним ознакам.')
    return lines


def _verification_lines(ver: dict | None) -> list[str]:
    """Доказова перевірка одного рішення: виконані / не виконані / невідомі умови з дослівними фрагментами."""
    if not ver:
        return []
    mark = {'met': '✔', 'not_met': '✘', 'unknown': '?'}
    out = []
    for c in ver.get('conditions', []):
        if c['modality'] == 'SHOULD' and c.get('origin') == 'case':
            continue
        q = (f' — «{c["quote"][:280]}' + ('…»' if len(c['quote']) > 280 else '»')) if c.get('quote') else (' — метадані запису' if c.get('evidence') == 'metadata' else '')
        out.append(f'{mark.get(c["status"], "?")} [{c["id"]}] {c["modality"]} {c["label"]}: {c["status"]}{q}' +
                   (f' ({c["note"]})' if c.get('note') and c['status'] != 'met' else ''))
    comp = ver.get('completeness') or {}
    src = ver.get('source') or {}
    from .query_logic import provenance_lines
    out += provenance_lines(src)
    out.append(f'Повнота тексту: {comp.get("label", "?")} ({comp.get("text_len", 0)} символів)')
    out.append('Причина: ' + ver.get('reason', ''))
    return out


def _breakdown(sample: dict, conditions: list[dict]) -> list[str]:
    from .query_logic import condition_breakdown_lines
    return condition_breakdown_lines(sample, conditions)


def _table(comps) -> dict:
    cols = []
    for c in comps:
        cols.append({'title': c.b.title, 'case_id': c.b.key, 'level': c.level, 'similarity': round(c.similarity, 3),
                     'comparability': c.comparability})
    rows = []
    for key, title in CRITERIA:
        cells = []
        for c in comps:
            cr = next(x for x in c.criteria if x.key == key)
            cells.append({'verdict': cr.verdict, 'case': cr.b, 'query': cr.a, 'details': cr.details})
        rows.append({'key': key, 'title': title, 'cells': cells})
    return {'columns': cols, 'rows': rows}
