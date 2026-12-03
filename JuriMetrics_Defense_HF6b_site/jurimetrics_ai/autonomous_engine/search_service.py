"""Спільний пошуковий сервіс JuriMetrics v20.2 (SearchService).

Одна модель доступу до судових рішень для ВСІХ аналітичних розділів: класичного пошуку, ШІ-аналізу,
юриметрії, статистичного центру, порівняння, Contradiction Explorer, Dashboard, історії та збережених справ.
Джерело — індексований корпус автономного AI (``autonomous_ai.sqlite3``, таблиця ``ae_cases``) або
ДЕМО-пісочниця в пам'яті. Старі джерела (``native_records.sqlite3``, база Django) підключаються адаптером
``desktop_app.shared_corpus`` через безпечну ідемпотентну синхронізацію — без дублювання і подвійного підрахунку.

Принципи:
  * фільтри (норма, суд, інстанція, період, результат, докази) застосовуються до ВСЬОГО корпусу ДО ранжування;
  * точний збіг номера справи / ID документа завжди окремий перший результат;
  * норма порівнюється структуровано (кодекс, стаття, частина), невідоме — з позначкою рівня визначеності;
  * порожній результат завжди має конкретну причину; жодна справа і жодне посилання не вигадуються;
  * результат справи НЕ впливає на оцінку схожості (лише фільтр).
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

from .corpus import Corpus, DbCorpus, MemoryCorpus
from .norms import (NORM_LEVEL_UK, NormRef, NormSpec, match_norm, normalize_case_number, parse_case_number,
                    parse_norm)
from .outcomes import OUTCOME_LABELS
from .profile import PROFILE_VERSION
from .storage import VERIFICATION_UK
from .text import content_stems, fold_word, tokenize

SORTS = ('relevance', 'date_desc', 'date_asc', 'number', 'court')
SORT_UK = {'relevance': 'за релевантністю', 'date_desc': 'за датою (новіші)', 'date_asc': 'за датою (старіші)',
           'number': 'за номером справи', 'court': 'за судом'}
MODES = ('auto', 'number', 'number_partial', 'fulltext', 'semantic', 'filters')
MODE_UK = {'auto': 'Авто (номер або зміст)', 'number': 'Точний номер справи / ID документа',
           'number_partial': 'Частина номера', 'fulltext': 'Повнотекстовий (слова)',
           'semantic': 'Схожі обставини (семантичний)', 'filters': 'Лише фільтри'}
INSTANCE_UK = {'first': 'перша', 'appeal': 'апеляційна', 'cassation': 'касаційна', '': 'невідомо'}
FAVOURABLE = ('closed', 'acquittal', 'released', 'returned', 'overturned', 'remanded')
FULL_TEXT_MIN = 600
MAX_PAGE = 500

_DOC_ID_ONLY = re.compile(r'^\s*(?:id|ід|№|#)?\s*(\d{6,12})\s*$', re.I)
_NUMBERISH = re.compile(r'^[\s№#]*[\d/\-–—. ]{3,40}[\s.]*$')
_QUOTED = re.compile(r'[«"„“]([^«»"„“”]{3,200})[»"”]')


# ───────────────────────────── запит / відповідь ─────────────────────────────
@dataclass
class SearchFilters:
    norm: str = ''            # вільний запис норми: «ч. 1 ст. 130 КУпАП», «130», «286-1 КК»
    code: str = ''            # окреме поле кодексу (пріоритет над записом)
    article: str = ''
    part: str = ''
    strict_norm: bool = False  # лише точні збіги (без «кодекс/частина невідомі»)
    court: str = ''
    instance: str = ''        # first | appeal | cassation
    year: str = ''            # «2024» або «2022-2024»
    date_from: str = ''
    date_to: str = ''
    outcome: str = ''         # код групи результату (closed, guilty…), 'favourable' або вільний текст
    evidence: dict = field(default_factory=dict)  # поняття → asserted | negated | unknown | not_examined | inadmissible
    verified_only: bool = False
    full_text_only: bool = False

    def norm_spec(self) -> NormSpec:
        raw = ' '.join(x for x in (self.norm, self.article) if x and x.strip())
        return parse_norm(raw, code=self.code, part=self.part)

    def is_empty(self) -> bool:
        return not any((self.norm.strip(), self.code.strip(), self.article.strip(), self.part.strip(), self.court.strip(),
                        self.instance, self.year.strip(), self.date_from.strip(), self.date_to.strip(), self.outcome.strip(),
                        self.evidence, self.verified_only, self.full_text_only))

    def describe(self) -> list[str]:
        out = []
        spec = self.norm_spec()
        if not spec.empty:
            out.append('норма: ' + spec.label() + (' (лише точні збіги)' if self.strict_norm else ''))
        if self.court.strip():
            out.append(f'суд: «{self.court.strip()}»')
        if self.instance:
            out.append('інстанція: ' + INSTANCE_UK.get(self.instance, self.instance))
        if self.year.strip():
            out.append('рік: ' + self.year.strip())
        if self.date_from.strip() or self.date_to.strip():
            out.append(f'період: {self.date_from.strip() or "…"} — {self.date_to.strip() or "…"}')
        if self.outcome.strip():
            out.append('результат: ' + (OUTCOME_LABELS.get(self.outcome, 'сприятливий для особи')
                                         if self.outcome in OUTCOME_LABELS or self.outcome == 'favourable' else f'«{self.outcome}»'))
        for c, st in (self.evidence or {}).items():
            out.append(f'{c}: ' + {'asserted': 'є', 'negated': 'відсутнє', 'unknown': 'не згадано', 'not_examined': 'є, але не досліджено',
                                    'inadmissible': 'визнано недопустимим'}.get(st, st))
        if self.verified_only:
            out.append('лише звірені з першоджерелом')
        if self.full_text_only:
            out.append('лише з повним текстом')
        return out


@dataclass
class SearchQuery:
    text: str = ''
    mode: str = 'auto'
    filters: SearchFilters = field(default_factory=SearchFilters)
    sort: str = 'relevance'
    page: int = 1
    page_size: int = 50
    demo: bool = False
    include_incompatible: bool = False


@dataclass
class ResultItem:
    case_id: int
    case_number: str = ''
    doc_id: str = ''
    decision_date: str = ''
    court: str = ''
    instance: str = ''
    norm_label: str = ''
    norm_level: str = ''
    norm_note: str = ''
    outcome_group: str = 'unknown'
    outcome_label: str = ''
    outcome_confidence: str = ''
    score: float | None = None
    match: str = 'filter'            # exact_number | partial_number | text | filter
    reasons: list = field(default_factory=list)
    verification: str = 'unverified'
    verification_uk: str = ''
    completeness: str = 'metadata'   # full_text | short | metadata
    url: str = ''
    is_demo: bool = False
    compatible: bool = True

    @property
    def title(self) -> str:
        num = self.case_number or (f'ID {self.doc_id}' if self.doc_id else f'#{self.case_id}')
        return f'№ {num}'

    @property
    def completeness_uk(self) -> str:
        return {'full_text': 'повний текст', 'short': 'короткий опис', 'metadata': 'лише метадані'}.get(self.completeness, '')

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SearchPage:
    query: SearchQuery
    exact: list = field(default_factory=list)
    items: list = field(default_factory=list)
    total: int = 0
    page: int = 1
    pages: int = 1
    corpus_size: int = 0
    candidates: int = 0
    excluded: int = 0
    mode_used: str = 'filters'
    empty_code: str = ''
    empty_reason: str = ''
    notes: list = field(default_factory=list)
    corrections: list = field(default_factory=list)
    filters_applied: list = field(default_factory=list)
    norm_breakdown: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    all_ids: list = field(default_factory=list)   # повний впорядкований перелік (для статистики «за цим пошуком»)

    @property
    def found(self) -> int:
        return len(self.exact) + self.total


EMPTY_REASONS = {
    'empty_db': 'База рішень порожня. Імпортуйте рішення у вкладці «Мої дані» (або увімкніть ДЕМО для ознайомлення).',
    'not_indexed': 'Частина рішень ще не проіндексована. Відкрийте «Мої дані» → «Перебудувати індекс».',
    'no_norm': 'У базі немає рішень за вказаною нормою.',
    'filters_too_strict': 'Надто суворі фільтри: разом вони не дають жодного рішення.',
    'no_exact': 'Точного збігу номера справи / ID документа в локальній базі немає.',
    'semantic_insufficient': 'Недостатньо текстів для семантичного пошуку (потрібні повні тексти рішень, бажано ≥ 50).',
    'no_text_match': 'За цим описом у відібраних рішеннях немає збігів ні за словами, ні за юридичними поняттями.',
    'no_match': 'Немає рішень, що відповідають запиту.',
}


# ───────────────────────────── допоміжне ─────────────────────────────
def fold(text: str) -> str:
    return ' '.join(fold_word(t.text) for t in tokenize(text or '') if t.text.strip())


def _court_tokens(query: str) -> list[str]:
    toks = [t for t in fold(query).split() if len(t) >= 3 and t not in ('суд', 'суду', 'м', 'обл')]
    # «Шевченківського» ~ «Шевченківський»: порівнюємо основу
    return [t[:max(4, len(t) - 3)] if len(t) > 6 else t for t in toks]


def court_matches(court: str, query: str) -> bool:
    if not query.strip():
        return True
    words = fold(court).split()
    return all(any(w.startswith(t) or t in w for w in words) for t in _court_tokens(query)) if _court_tokens(query) else \
        fold(query) in fold(court)


def _year_range(value: str) -> tuple[str, str] | None:
    m = re.fullmatch(r'\s*((?:19|20)\d\d)\s*(?:[-–—…]+\s*((?:19|20)\d\d))?\s*', value or '')
    if not m:
        return None
    a = m.group(1)
    b = m.group(2) or a
    if b < a:
        a, b = b, a
    return f'{a}-01-01', f'{b}-12-31'


def _natural_key(num: str):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', num or '')]


def damerau(a: str, b: str, cap: int = 3) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


class RestrictedCorpus(Corpus):
    """Корпус, обмежений наперед відфільтрованими id: фільтри діють ДО ранжування, а не після обрізання."""

    def __init__(self, base: Corpus, allowed: set[int]):
        self.base = base
        self.allowed = set(allowed)
        self.is_demo = base.is_demo
        self.label = base.label

    def size(self):
        return len(self.allowed)

    def filter_ids(self, **kw):
        if not kw:
            return sorted(self.allowed)
        return [i for i in self.base.filter_ids(**kw) if i in self.allowed]

    def bm25(self, terms, *, restrict=None, max_terms=32):
        r = self.allowed if restrict is None else (set(restrict) & self.allowed)
        return self.base.bm25(terms, restrict=r, max_terms=max_terms)

    def rows(self, ids):
        return self.base.rows([i for i in ids if i in self.allowed])

    def concept_candidates(self, concept, polarity, limit=3000):
        return [i for i in self.base.concept_candidates(concept, polarity, limit * 4) if i in self.allowed][:limit]

    def semantic(self, terms, ids):
        return self.base.semantic(terms, [i for i in ids if i in self.allowed])

    def semantic_ready(self):
        return self.base.semantic_ready()

    def concept_map(self, ids):
        return self.base.concept_map(ids)

    def qualifier_map(self, ids):
        return self.base.qualifier_map(ids)

    def lookup_case_number(self, number):
        return [r for r in self.base.lookup_case_number(number) if r.get('id') in self.allowed]

    def lookup_doc_id(self, doc_id):
        r = self.base.lookup_doc_id(doc_id)
        return r if r and r.get('id') in self.allowed else None

    def text(self, case_id):
        return self.base.text(case_id)


# ───────────────────────────── сервіс ─────────────────────────────
class SearchService:
    """Єдиний інтерфейс пошуку, вибірок і статистики над корпусом автономного AI."""

    _LIGHT_COLS = ('id', 'doc_id', 'case_number', 'case_number_norm', 'court', 'decision_date', 'instance', 'primary_code',
                   'primary_article', 'primary_part', 'outcome_code', 'outcome_group', 'outcome_confidence', 'outcome_field',
                   'verification', 'text_len', 'fact_len', 'source_url', 'is_demo', 'profile_version', 'legacy_uid')

    def __init__(self, engine):
        import threading
        self.engine = engine
        self._light_cache: dict = {}
        self._lock = threading.RLock()

    # --- корпус і легкі метадані -------------------------------------------------------------------
    def corpus(self, demo: bool = False) -> Corpus:
        return self.engine.corpus(demo)

    def _version_key(self, corpus: Corpus):
        if isinstance(corpus, DbCorpus):
            row = corpus.storage.read().execute('SELECT COUNT(*), MAX(id), MAX(updated_at) FROM ae_cases').fetchone()
            return ('db', str(corpus.storage.path), tuple(row))
        return ('mem', id(corpus))

    def light_rows(self, demo: bool = False) -> list[dict]:
        corpus = self.corpus(demo)
        key = self._version_key(corpus)
        hit = self._light_cache.get(key)
        if hit is not None:
            return hit
        with self._lock:
            return self._light_rows_locked(corpus, key)

    def _light_rows_locked(self, corpus, key):
        hit = self._light_cache.get(key)
        if hit is not None:
            return hit
        if isinstance(corpus, DbCorpus):
            q = f'SELECT {", ".join(self._LIGHT_COLS)} FROM ae_cases WHERE is_demo=0 ORDER BY id'
            rows = [dict(r) for r in corpus.storage.read().execute(q)]
        else:
            rows = []
            for i, r in corpus._rows.items():  # noqa: SLF001 — пісочниця в пам'яті
                d = {k: r.get(k, '') for k in self._LIGHT_COLS}
                d['id'] = i
                d['case_number_norm'] = normalize_case_number(r.get('case_number') or '')
                d['fact_len'] = len(r['profile'].fact_text or '')
                d['profile_version'] = PROFILE_VERSION
                d['outcome_field'] = ''
                rows.append(d)
        self._light_cache = {key: rows}
        return rows

    def invalidate(self) -> None:
        self._light_cache = {}

    # --- фільтри ДО ранжування --------------------------------------------------------------------
    def _apply(self, rows: list[dict], f: SearchFilters, *, skip: str = '', demo: bool = False) -> tuple[list[dict], dict[int, object]]:
        spec = f.norm_spec()
        norm_info: dict[int, object] = {}
        yr = _year_range(f.year) if f.year.strip() else None
        d_from = (yr[0] if yr else '') or f.date_from.strip()
        d_to = (yr[1] if yr else '') or f.date_to.strip()
        if yr and f.date_from.strip():
            d_from = max(d_from, f.date_from.strip())
        if yr and f.date_to.strip():
            d_to = min(d_to, f.date_to.strip())
        out_txt = f.outcome.strip()
        out_fold = fold(out_txt) if out_txt and out_txt not in OUTCOME_LABELS and out_txt != 'favourable' else ''
        court_q = f.court.strip()
        res = []
        for r in rows:
            if skip != 'norm' and not spec.empty:
                m = match_norm(NormSpec(code=r['primary_code'] or '', article=r['primary_article'] or '',
                                        part=r['primary_part'] or ''), spec)
                if not m.ok or (f.strict_norm and m.level in ('code_unknown', 'part_unknown')):
                    continue
                norm_info[r['id']] = m
            if skip != 'court' and court_q and not court_matches(r['court'] or '', court_q):
                continue
            if skip != 'instance' and f.instance and (r['instance'] or '') != f.instance:
                continue
            if skip != 'date' and (d_from or d_to):
                d = r['decision_date'] or ''
                if not d or (d_from and d < d_from) or (d_to and d > d_to):
                    continue
            if skip != 'outcome' and out_txt:
                if out_txt == 'favourable':
                    if r['outcome_group'] not in FAVOURABLE:
                        continue
                elif out_txt in OUTCOME_LABELS:
                    if out_txt not in (r['outcome_group'], r['outcome_code']):
                        continue
                elif out_fold not in fold(OUTCOME_LABELS.get(r['outcome_group'], '') + ' ' + (r.get('outcome_field') or '')):
                    continue
            if skip != 'verified' and f.verified_only and r['verification'] not in ('source_checked', 'expert_verified'):
                continue
            if skip != 'full_text' and f.full_text_only and (r['text_len'] or 0) < FULL_TEXT_MIN:
                continue
            res.append(r)
        if skip != 'evidence' and f.evidence and res:
            corpus_ev = self._evidence_map([r['id'] for r in res], list(f.evidence), demo)
            res = [r for r in res if self._evidence_ok(corpus_ev.get(r['id'], {}), f.evidence)]
        return res, norm_info

    def _evidence_map(self, ids, concepts, demo):
        corpus = self.corpus(demo)
        cmap = corpus.concept_map(ids)
        qmap = corpus.qualifier_map(ids) if hasattr(corpus, 'qualifier_map') else {}
        return {i: {c: (cmap.get(i, {}).get(c, 0), qmap.get(i, {}).get(c, '')) for c in concepts} for i in ids}

    @staticmethod
    def _evidence_ok(have: dict, want: dict) -> bool:
        for c, st in want.items():
            pol, qual = have.get(c, (0, ''))
            if st in ('asserted', 'present') and pol != 1:
                return False
            if st in ('negated', 'absent') and pol != -1:
                return False
            if st in ('unknown', 'not_mentioned') and pol != 0:   # невідоме ≠ відсутнє
                return False
            if st in ('not_examined', 'inadmissible') and (pol != 1 or qual != st):
                return False
        return True

    def filter_ids(self, filters: SearchFilters | None = None, *, demo: bool = False) -> list[int]:
        rows, _ = self._apply(self.light_rows(demo), filters or SearchFilters(), demo=demo)
        return [r['id'] for r in rows]

    # --- основний пошук ---------------------------------------------------------------------------
    def search(self, q: SearchQuery) -> SearchPage:
        t0 = time.time()
        ctx: dict = {}
        page = SearchPage(query=q)
        corpus = self.corpus(q.demo)
        rows = self.light_rows(q.demo)
        page.corpus_size = len(rows)
        page.filters_applied = q.filters.describe()
        if not rows:
            page.empty_code, page.empty_reason = 'empty_db', EMPTY_REASONS['empty_db']
            return page
        stale = sum(1 for r in rows if (r['profile_version'] or 0) < PROFILE_VERSION or
                    ((r['text_len'] or 0) > 0 and not (r['fact_len'] or 0)))
        if stale:
            page.notes.append(f'{stale} рішень ще не переіндексовано під поточну версію — результати можуть бути неповні '
                              '(«Мої дані» → «Перебудувати індекс»).')
        text = (q.text or '').strip()[:60000]
        filters = q.filters
        # норма з тексту запиту — як фільтр, якщо поле норми порожнє
        text_norm = None
        if text and q.mode in ('auto', 'semantic', 'fulltext') and filters.norm_spec().empty:
            u0 = self.engine.understander.analyze(text[:4000])
            if u0.primary_norm and u0.primary_norm.article:
                text_norm = u0.primary_norm
                filters = SearchFilters(**{**asdict(filters), 'norm': text_norm.label()})
                page.notes.append(f'Норму взято з тексту запиту: {text_norm.label()}.')
                page.filters_applied = filters.describe()
        cand_rows, norm_info = self._apply(rows, filters, demo=q.demo)
        page.candidates = len(cand_rows)
        spec = filters.norm_spec()
        if not spec.empty:
            page.norm_breakdown = self._norm_breakdown(rows, spec)
            codes = {k for k in page.norm_breakdown if k}
            if not spec.code and len(codes) > 1:
                page.notes.append(f'Ст. {spec.article} є в кількох кодексах (' + ', '.join(
                    f'{k or "кодекс невідомий"} — {v}' for k, v in page.norm_breakdown.items()) + '). Уточніть кодекс.')
            unsure = sum(1 for m in norm_info.values() if m.level in ('code_unknown', 'part_unknown'))
            if unsure:
                page.notes.append(f'{unsure} рішень включено з неповною нормою (кодекс або частину в рішенні не визначено) — '
                                  'позначено у стовпці «Норма».')
        # ---- номер справи / ID документа
        mode = q.mode if q.mode in MODES else 'auto'
        numbers, doc_ids, rest = self._split_numbers(text) if text else ([], [], '')
        exact_ids: list[int] = []
        partial_ids: list[int] = []
        cand_by_id = {r['id']: r for r in cand_rows}
        if text and mode in ('auto', 'number', 'number_partial'):
            want_partial = mode == 'number_partial' or (mode == 'auto' and not numbers and not doc_ids and _NUMBERISH.match(text))
            if mode != 'number_partial':
                for n in numbers:
                    exact_ids += [r['id'] for r in cand_rows if r['case_number_norm'] == n]
                for d in doc_ids:
                    exact_ids += [r['id'] for r in cand_rows if (r['doc_id'] or '') == d]
                exact_ids = list(dict.fromkeys(exact_ids))
                missing_all = [x for x in numbers + doc_ids if not any(
                    r['case_number_norm'] == x or (r['doc_id'] or '') == x for r in cand_rows)]
                for x in missing_all:
                    if any(r['case_number_norm'] == x or (r['doc_id'] or '') == x for r in rows):
                        page.notes.append(f'Справу/документ {x} є в базі, але вона не відповідає вибраним фільтрам.')
            frag = normalize_case_number(text if mode == 'number_partial' or want_partial else '')
            frag_list = [frag] if frag and len(frag) >= 3 else []
            if mode in ('auto', 'number') and (numbers or doc_ids):
                frag_list += [x for x in numbers + doc_ids if len(x) >= 3]
            if frag_list:
                seen = set(exact_ids)
                for r in cand_rows:
                    if r['id'] in seen:
                        continue
                    hay = (r['case_number_norm'] or '') + ' ' + (r['doc_id'] or '')
                    if any(fr in hay for fr in frag_list):
                        partial_ids.append(r['id'])
            if mode in ('number', 'number_partial') or ((numbers or doc_ids or want_partial) and not rest.strip()):
                page.mode_used = 'number_partial' if (mode == 'number_partial' or want_partial) else 'number'
                page.exact = self._items(corpus, exact_ids, cand_by_id, norm_info, ctx, match='exact_number',
                                         reasons=['Точний збіг номера справи / ID документа'])
                ordered = self._sort_ids(partial_ids, cand_by_id, q.sort if q.sort != 'relevance' else 'number', {})
                self._paginate(page, corpus, ordered, cand_by_id, norm_info, {}, ctx, match='partial_number',
                               base_reason='Частковий збіг номера')
                if not page.exact and not page.total:
                    page.empty_code = 'no_exact'
                    page.empty_reason = EMPTY_REASONS['no_exact'] + (' ' + self._why_empty(rows, filters, q.demo) if not cand_rows else '')
                elif not page.exact and (numbers or doc_ids) and page.mode_used == 'number':
                    page.notes.insert(0, 'Точного збігу номера немає; нижче — часткові збіги.')
                page.timings['total'] = round(time.time() - t0, 3)
                return page
            text = rest if (numbers or doc_ids) else text
            page.exact = self._items(corpus, exact_ids, cand_by_id, norm_info, ctx, match='exact_number',
                                     reasons=['Точний збіг номера справи / ID документа'])
        # ---- лише фільтри
        if not text or mode == 'filters':
            page.mode_used = 'filters'
            ids = [r['id'] for r in cand_rows if r['id'] not in set(exact_ids)]
            ordered = self._sort_ids(ids, cand_by_id, q.sort if q.sort != 'relevance' else 'date_desc', {})
            self._paginate(page, corpus, ordered, cand_by_id, norm_info, {}, ctx, match='filter', base_reason='Відповідає фільтрам')
            if not page.total and not page.exact:
                page.empty_code, page.empty_reason = self._empty_for_filters(rows, filters, q.demo)
            page.timings['total'] = round(time.time() - t0, 3)
            return page
        if not cand_rows:
            page.mode_used = mode
            page.empty_code, page.empty_reason = self._empty_for_filters(rows, filters, q.demo)
            page.timings['total'] = round(time.time() - t0, 3)
            return page
        # ---- текст: повнотекстовий або гібридний (семантичний) пошук усередині відфільтрованих кандидатів
        allowed = {r['id'] for r in cand_rows} - set(exact_ids)
        restricted = RestrictedCorpus(corpus, allowed)
        rewrite, corrections = self._typo_rewrite(text, corpus)
        page.corrections = corrections
        scores: dict[int, float] = {}
        compat: dict[int, bool] = {}
        if mode == 'fulltext':
            page.mode_used = 'fulltext'
            terms = [rewrite.get(t, t) for t in content_stems(text)]
            lex, idf = restricted.bm25(terms, restrict=allowed)
            phrases = [fold(p) for p in _QUOTED.findall(text)]
            if phrases:
                keep = {}
                for cid in sorted(lex, key=lex.get, reverse=True)[:3000]:
                    body = fold(corpus.text(cid))
                    if all(p in body for p in phrases):
                        keep[cid] = lex[cid]
                lex = keep
                page.notes.append('Точні фрази в лапках: ' + '; '.join(f'«{p}»' for p in _QUOTED.findall(text)))
            top = max(lex.values(), default=1.0) or 1.0
            for cid, sc in lex.items():
                scores[cid] = sc / top
            ctx['lex'] = True
        else:
            page.mode_used = 'semantic'
            from .retrieval import HybridSearch
            u = self.engine.understander.analyze(text)
            if not filters.norm_spec().empty:
                sp = filters.norm_spec()
                u.primary_norm = NormRef(code=sp.code, article=sp.article, part=sp.part, point=sp.paragraph,
                                         text=sp.label())
            u.period, u.instances, u.verified_only = None, [], False   # уже застосовано фільтрами вище
            ranker, rname = (None, '') if q.demo else self.engine._ranker()  # noqa: SLF001
            hs = HybridSearch(self.engine.onto, ranker, rname)
            res = hs.search(u, restricted, limit=len(allowed) + 1, include_incompatible=True, term_rewrite=rewrite,
                            explain_top=0)
            hits = {h.case_id: h for h in res.hits}
            ctx.update(hs=hs, u=u, sem=res.semantic_used, hits=hits)
            dropped = 0
            for cid, h in hits.items():
                ch = h.channels
                relevant = ch.get('lexical', 0) > 0 or bool(h.agree) or (res.semantic_used and ch.get('semantic', 0) >= 0.55)
                if not relevant:
                    dropped += 1
                    continue
                if not h.compatible and not q.include_incompatible:
                    page.excluded += 1
                    continue
                scores[cid] = h.score
                compat[cid] = h.compatible
            if res.filtered_out.get('outcome'):
                page.notes.append(f'За бажаним результатом із тексту запиту відфільтровано: {res.filtered_out["outcome"]}.')
            if page.excluded:
                page.notes.append(f'{page.excluded} рішень відкинуто як юридично непорівнянні (інший ключовий факт або норма) — '
                                  'увімкніть «Показувати непорівнянні», щоб переглянути з поясненням.')
            if not res.semantic_used:
                page.notes.append('Семантичний канал вимкнено (модель ще не навчена на вашому корпусі) — працюють '
                                  'лексичний канал (BM25, словоформи) і юридичні поняття зі статусом «є / відсутнє».')
        ordered = self._sort_ids(list(scores), cand_by_id, q.sort, scores)
        self._paginate(page, corpus, ordered, cand_by_id, norm_info, scores, ctx, match='text', base_reason='', compat=compat)
        if not page.total and not page.exact:
            if page.excluded:
                page.empty_code, page.empty_reason = 'no_text_match', ('Усі текстово схожі рішення відкинуто як юридично '
                                                                       'непорівнянні. Увімкніть «Показувати непорівнянні».')
            else:
                with_text = sum(1 for r in cand_rows if (r['text_len'] or 0) >= FULL_TEXT_MIN)
                if mode == 'semantic' and not corpus.semantic_ready() and with_text < 50:
                    page.empty_code, page.empty_reason = 'semantic_insufficient', EMPTY_REASONS['semantic_insufficient']
                elif with_text == 0:
                    page.empty_code = 'no_text_match'
                    page.empty_reason = ('Серед відібраних рішень немає повних текстів — лише метадані; пошук за змістом '
                                         'неможливий. Імпортуйте повні тексти або шукайте за номером/фільтрами.')
                elif stale:
                    page.empty_code, page.empty_reason = 'not_indexed', EMPTY_REASONS['not_indexed']
                else:
                    page.empty_code, page.empty_reason = 'no_text_match', EMPTY_REASONS['no_text_match']
        page.timings['total'] = round(time.time() - t0, 3)
        return page

    # --- частини пошуку ---------------------------------------------------------------------------
    @staticmethod
    def _split_numbers(text: str) -> tuple[list[str], list[str], str]:
        numbers = parse_case_number(text)
        docs = []
        m = _DOC_ID_ONLY.match(text)
        if m:
            docs.append(m.group(1))
        for mm in re.finditer(r'reyestr\.court\.gov\.ua/Review/(\d{5,12})|(?:ЄДРСР|ID|doc[_ ]?id|ідентифікатор\w*)\s*[:#№]?\s*(\d{6,12})',
                              text, re.I):
            docs.append(mm.group(1) or mm.group(2))
        rest = text
        for raw in re.findall(r'(?<![\d/])\d{1,3}(?:-\d{1,4})?(?:/\d{1,7}){1,3}(?:-[а-яa-z]{1,3})?(?![\d/])', text, re.I):
            rest = rest.replace(raw, ' ')
        for d in docs:
            rest = rest.replace(d, ' ')
        rest = re.sub(r'(?i)\b(?:справа|справи|справу|дело|case|№|номер|id|ід|документ\w*|рішення)\b|[№#:]', ' ', rest)
        return numbers, list(dict.fromkeys(docs)), rest if re.search(r'[^\W\d_]{3,}', rest) else ''

    def _typo_rewrite(self, text: str, corpus: Corpus) -> tuple[dict[str, str], list[str]]:
        """Стійкість до описок у розумних межах: невідома в корпусі основа → найближча відома (відстань ≤ 1–2)."""
        stems = [(t.text, s) for t in tokenize(text) for s in content_stems(t.text)[:1]]
        if not stems:
            return {}, []
        vocab_df = self._df(corpus, [s for _, s in stems])
        rewrite, notes = {}, []
        for surface, s in stems:
            if len(s) < 4 or s[0].isdigit() or vocab_df.get(s, 0) > 0 or s in rewrite:
                continue
            try:
                if self.engine.onto.find(surface)[1]:
                    continue   # слово знає онтологія (поняття) — не «виправляємо»
            except Exception:  # noqa: BLE001
                pass
            best = None
            cap = 1 if len(s) <= 5 else 2
            for term, df in self._vocab_prefix(corpus, s[0]):
                if abs(len(term) - len(s)) > cap or term[0].isdigit():
                    continue
                d = damerau(s, term, cap)
                if d <= cap and (best is None or (d, -df) < (best[1], -best[2])):
                    best = (term, d, df)
            if best:
                rewrite[s] = best[0]
                notes.append(f'«{surface}» → основа «{best[0]}» (можлива описка)')
        return rewrite, notes[:8]

    @staticmethod
    def _df(corpus: Corpus, stems: list[str]) -> dict[str, int]:
        base = corpus.base if isinstance(corpus, RestrictedCorpus) else corpus
        if isinstance(base, DbCorpus):
            return base.storage.term_df(stems)
        if isinstance(base, MemoryCorpus):
            return {s: len(base._postings.get(s, [])) for s in stems}  # noqa: SLF001
        return {}

    @staticmethod
    def _vocab_prefix(corpus: Corpus, first: str):
        base = corpus.base if isinstance(corpus, RestrictedCorpus) else corpus
        if isinstance(base, DbCorpus):
            return base.storage.read().execute('SELECT term, df FROM ae_terms WHERE term >= ? AND term < ? AND df > 0 LIMIT 20000',
                                               (first, first + '\U0010ffff')).fetchall()
        if isinstance(base, MemoryCorpus):
            return [(t, len(p)) for t, p in base._postings.items() if t.startswith(first) and p]  # noqa: SLF001
        return []

    @staticmethod
    def _sort_ids(ids: list[int], by_id: dict, sort: str, scores: dict) -> list[int]:
        if sort == 'date_desc':
            return sorted(ids, key=lambda i: (by_id[i]['decision_date'] or '', i), reverse=True)
        if sort == 'date_asc':
            return sorted(ids, key=lambda i: (by_id[i]['decision_date'] or '9999', i))
        if sort == 'number':
            return sorted(ids, key=lambda i: (_natural_key(by_id[i]['case_number'] or by_id[i]['doc_id'] or ''), i))
        if sort == 'court':
            return sorted(ids, key=lambda i: (fold(by_id[i]['court'] or 'яяя'), by_id[i]['decision_date'] or '', i))
        return sorted(ids, key=lambda i: (-scores.get(i, 0.0), i))

    def _paginate(self, page: SearchPage, corpus, ordered, by_id, norm_info, scores, ctx, *, match, base_reason, compat=None):
        size = max(1, min(MAX_PAGE, int(page.query.page_size or 50)))
        page.total = len(ordered)
        page.all_ids = list(ordered)
        page.pages = max(1, math.ceil(page.total / size))
        page.page = max(1, min(int(page.query.page or 1), page.pages))
        chunk = ordered[(page.page - 1) * size: page.page * size]
        page.items = self._items(corpus, chunk, by_id, norm_info, ctx, match=match, scores=scores,
                                 reasons=[base_reason] if base_reason else [], compat=compat or {})

    def _items(self, corpus, ids, by_id, norm_info, ctx, *, match, scores=None, reasons=None, compat=None) -> list[ResultItem]:
        if not ids:
            return []
        rows = corpus.rows(ids)
        out = []
        for cid in ids:
            r = rows.get(cid)
            if r is None:
                continue
            prof = r['profile']
            pn = prof.primary_norm or {}
            nlabel = ((f'ч. {pn["part"]} ' if pn.get('part') else '') + f'ст. {pn["article"]} {pn.get("code") or ""}').strip() \
                if pn.get('article') else 'норму не визначено'
            m = norm_info.get(cid)
            level = m.level if m else ''
            note = NORM_LEVEL_UK.get(level, '') if m and level not in ('exact', 'no_filter') else ''
            if pn.get('article') and pn.get('code') and pn.get('explicit') is False:
                note = (note + '; ' if note else '') + 'кодекс визначено автоматично'
            o = prof.outcome_obj
            tl = int(r.get('text_len') or 0)
            item = ResultItem(
                case_id=cid, case_number=r.get('case_number') or '', doc_id=r.get('doc_id') or '',
                decision_date=r.get('decision_date') or '', court=r.get('court') or '', instance=r.get('instance') or '',
                norm_label=nlabel, norm_level=level, norm_note=note, outcome_group=o.stat_group,
                outcome_label=OUTCOME_LABELS.get(o.stat_group, o.label), outcome_confidence=o.confidence,
                score=(round(scores[cid], 4) if scores and cid in scores else None), match=match,
                reasons=list(reasons or []), verification=r.get('verification') or 'unverified',
                verification_uk=VERIFICATION_UK.get(r.get('verification'), r.get('verification') or ''),
                completeness='full_text' if tl >= FULL_TEXT_MIN else ('short' if tl > 0 else 'metadata'),
                url=r.get('source_url') or '', is_demo=bool(r.get('is_demo')),
                compatible=(compat or {}).get(cid, True))
            if m and m.level not in ('no_filter',) and m.reason and (match != 'text' or m.level != 'exact'):
                item.reasons.append('Норма: ' + m.reason)
            if match == 'text':
                item.reasons += self._text_reasons(cid, ctx)
            out.append(item)
        return out

    @staticmethod
    def _text_reasons(cid: int, ctx: dict) -> list[str]:
        hits = ctx.get('hits')
        if hits is not None and cid in hits and ctx.get('hs') is not None:
            h = hits[cid]
            hs = ctx['hs']
            try:
                h.terms = hs._shared_terms(getattr(hs, '_top_terms', []), h)  # noqa: SLF001
                return hs._explain(h, ctx['u'], ctx['sem'])  # noqa: SLF001
            except Exception:  # noqa: BLE001
                return []
        if ctx.get('lex'):
            return ['Повнотекстовий збіг (BM25 за основами слів)']
        return []

    # --- порожні результати ---------------------------------------------------------------------
    def _norm_breakdown(self, rows, spec: NormSpec) -> dict:
        only_art = NormSpec(article=spec.article)
        c = Counter((r['primary_code'] or '') for r in rows
                    if match_norm(NormSpec(code=r['primary_code'] or '', article=r['primary_article'] or '',
                                           part=r['primary_part'] or ''), only_art).ok)
        return dict(c.most_common())

    def _empty_for_filters(self, rows, f: SearchFilters, demo: bool = False) -> tuple[str, str]:
        spec = f.norm_spec()
        if not spec.empty:
            by_norm, _ = self._apply(rows, SearchFilters(norm=f.norm, code=f.code, article=f.article, part=f.part,
                                                         strict_norm=f.strict_norm), demo=demo)
            if not by_norm:
                hint = ''
                bd = self._norm_breakdown(rows, spec)
                if bd and spec.article:
                    hint = ' За ст. ' + spec.article + ' є: ' + ', '.join(f'{k or "кодекс невідомий"} — {v}' for k, v in bd.items()) + '.'
                return 'no_norm', f'У базі немає рішень за нормою {spec.label()}.' + hint
        return 'filters_too_strict', EMPTY_REASONS['filters_too_strict'] + ' ' + self._why_empty(rows, f, demo)

    def _why_empty(self, rows, f: SearchFilters, demo: bool = False) -> str:
        parts = []
        checks = [('norm', 'норма'), ('court', 'суд'), ('instance', 'інстанція'), ('date', 'рік/період'),
                  ('outcome', 'результат'), ('evidence', 'докази'), ('verified', 'лише звірені'), ('full_text', 'повний текст')]
        active = {'norm': not f.norm_spec().empty, 'court': bool(f.court.strip()), 'instance': bool(f.instance),
                  'date': bool(f.year.strip() or f.date_from.strip() or f.date_to.strip()), 'outcome': bool(f.outcome.strip()),
                  'evidence': bool(f.evidence), 'verified': f.verified_only, 'full_text': f.full_text_only}
        for key, label in checks:
            if not active[key]:
                continue
            without, _ = self._apply(rows, f, skip=key, demo=demo)
            parts.append(f'без фільтра «{label}» — {len(without)}')
        return ('Перевірка: ' + '; '.join(parts) + '. Послабте фільтр із найбільшим числом або скиньте фільтри.') if parts else ''

    # --- вибірки та статистика -------------------------------------------------------------------
    def cohort(self, filters: SearchFilters | None = None, *, demo: bool = False, ids: list[int] | None = None,
               light: bool = False):
        """Рядки (з профілем) явно визначеної вибірки — для статистики, графа, порівняння.
        light=True — профіль без дослівних фрагментів (лише для статистики, v21.0)."""
        corpus = self.corpus(demo)
        if ids is None:
            ids = self.filter_ids(filters, demo=demo)
        rows = corpus.rows(ids, light=True) if light and hasattr(corpus, 'storage') else corpus.rows(ids)
        return [(dict(rows[i], id=i), rows[i]['profile']) for i in ids if i in rows]

    def statistics(self, filters: SearchFilters | None = None, *, demo: bool = False, ids: list[int] | None = None,
                   scope: str = '') -> dict:
        from .statistics import build_statistics
        f = filters or SearchFilters()
        recs = self.cohort(f, demo=demo, ids=ids, light=True)
        label = scope or self.scope_label(f)
        rep = build_statistics(recs, scope=label, onto=self.engine.onto, allow_demo=demo).to_dict()
        spec = f.norm_spec()
        if not spec.empty and ids is None:
            infos = []
            for r, _ in recs:
                m = match_norm(NormSpec(code=r.get('primary_code') or '', article=r.get('primary_article') or '',
                                        part=r.get('primary_part') or ''), spec)
                infos.append(m.level)
            unsure = sum(1 for x in infos if x in ('code_unknown', 'part_unknown'))
            if unsure:
                rep['warnings'].append(f'{unsure} з {len(recs)} рішень мають неповну норму (кодекс/частину не визначено). '
                                       'Увімкніть «лише точні збіги», щоб виключити їх.')
            rep['norm_breakdown'] = self._norm_breakdown(self.light_rows(demo), spec)
        rep['filters'] = asdict(f)
        rep['case_ids'] = [r['id'] for r, _ in recs]
        rep['summary'] = sample_summary(rep, f.describe(), demo=demo)
        return rep

    @staticmethod
    def scope_label(f: SearchFilters) -> str:
        d = f.describe()
        return 'Вибірка: ' + ('; '.join(d) if d else 'усі рішення бази')

    def facets(self, *, demo: bool = False) -> dict:
        rows = self.light_rows(demo)
        return {'courts': [c for c, _ in Counter(r['court'] for r in rows if r['court']).most_common(400)],
                'years': sorted({(r['decision_date'] or '')[:4] for r in rows if r['decision_date']}, reverse=True),
                'outcomes': Counter(r['outcome_group'] for r in rows).most_common(),
                'codes': Counter(r['primary_code'] for r in rows if r['primary_code']).most_common(),
                'size': len(rows)}

    def index_health(self) -> dict:
        """Стан індексації та повноти записів (для «Мої дані» і пояснення порожніх результатів)."""
        rows = self.light_rows(False)
        return {
            'cases': len(rows),
            'outdated_profile': sum(1 for r in rows if (r['profile_version'] or 0) < PROFILE_VERSION),
            'text_not_indexed': sum(1 for r in rows if (r['text_len'] or 0) > 0 and not (r['fact_len'] or 0)),
            'metadata_only': sum(1 for r in rows if not (r['text_len'] or 0)),
            'short_text': sum(1 for r in rows if 0 < (r['text_len'] or 0) < FULL_TEXT_MIN),
            'full_text': sum(1 for r in rows if (r['text_len'] or 0) >= FULL_TEXT_MIN),
            'no_date': sum(1 for r in rows if not r['decision_date']),
            'no_court': sum(1 for r in rows if not r['court']),
            'no_norm': sum(1 for r in rows if not r['primary_article']),
            'norm_code_unknown': sum(1 for r in rows if r['primary_article'] and not r['primary_code']),
            'outcome_unknown': sum(1 for r in rows if (r['outcome_group'] or 'unknown') == 'unknown'),
            'no_source': sum(1 for r in rows if not r['source_url'] and not r['doc_id']),
            'legacy_copies': sum(1 for r in rows if r['legacy_uid']),
            'possible_duplicates': self._dup_groups(rows),
            'semantic_ready': self.engine.indexer.ri is not None and self.engine.indexer.ri.ready,
        }

    @staticmethod
    def _dup_groups(rows) -> int:
        c = Counter((r['case_number_norm'], r['decision_date'], fold(r['court'] or '')) for r in rows if r['case_number_norm'])
        return sum(1 for v in c.values() if v > 1)


__all__ = ['SearchService', 'SearchQuery', 'SearchFilters', 'SearchPage', 'ResultItem', 'RestrictedCorpus', 'SORTS',
           'SORT_UK', 'MODES', 'MODE_UK', 'EMPTY_REASONS', 'court_matches', 'damerau', 'INSTANCE_UK']


def sample_summary(rep: dict, filters: list[str], *, demo: bool = False, sample_id: str = '') -> dict:
    """v20.5: зведення вибірки для будь-якого розділу статистики: загальне n, невідомі результати, звірені рішення,
    застосовані фільтри, ідентифікатор вибірки, обмеження. Ідентифікатор групи (G-…) — детермінований хеш складу."""
    import hashlib
    ids = sorted(rep.get('case_ids') or [])
    sid = sample_id or rep.get('sample_id') or ('G-' + hashlib.sha1(','.join(map(str, ids)).encode()).hexdigest()[:10] if ids else '')
    status = rep.get('data_status') or {}
    unknown = (rep.get('missing') or {}).get('outcome_unknown', 0)
    n = rep.get('n', 0)
    limits = []
    if demo:
        limits.append('ДЕМО: синтетичні приклади — не опис реальної практики.')
    if rep.get('insufficient'):
        limits.append('Недостатньо даних для оцінки часток.')
    elif n < 10:
        limits.append(f'Мала вибірка (n={n}): частки й інтервали мають ілюстративне значення.')
    if unknown:
        limits.append(f'Результат не визначено у {unknown} рішеннях — вони поза знаменниками часток.')
    checked = status.get('source_checked', 0) + status.get('expert_verified', 0)
    if n and checked < n:
        limits.append(f'Звірено з першоджерелом лише {checked} з {n} рішень.')
    limits.append('Статистика описова: різниця між судами чи групами не є доказом порушень, упередженості чи корупції.')
    return {'sample_id': sid, 'n_total': n, 'n_known_outcome': max(0, n - unknown), 'n_unknown_outcome': unknown,
            'n_source_checked': checked, 'filters': filters or ['усі рішення бази'], 'limitations': limits}


def summary_lines(summary: dict) -> list[str]:
    if not summary:
        return []
    return [f'Вибірка {summary.get("sample_id") or "—"}: n = {summary.get("n_total", 0)}; з відомим результатом — '
            f'{summary.get("n_known_outcome", 0)}; результат невідомий — {summary.get("n_unknown_outcome", 0)}; '
            f'звірено з першоджерелом — {summary.get("n_source_checked", 0)}.',
            'Фільтри: ' + '; '.join(summary.get('filters') or []),
            *['Обмеження: ' + x for x in summary.get('limitations') or []]]
