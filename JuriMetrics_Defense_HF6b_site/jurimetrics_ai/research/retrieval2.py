"""Пошук v2 (v21.0): пояснюваний гібридний retrieval-конвеєр поверх наявних даних v20.x.

Етапи (усі локально, без зовнішніх моделей):
  1. точні структуровані фільтри (кодекс / стаття / частина / інстанція / період / ДЕМО) — ``Storage.case_ids``;
  2. обов'язкові умови (MUST / MUST_NOT над ознаками справи) — ДО ранжування; справи, де ознака невідома,
     не відкидаються мовчки, а потрапляють до окремого переліку «не перевірено»;
  3. лексичний пошук: SQLite FTS5 (bm25) над морфологічно нормалізованими основами слів; якщо FTS5 недоступний —
     наявний BM25 рушія v20.x (``DbCorpus.bm25``);
  4. семантична схожість: власна модель Random Indexing рушія (якщо навчена);
  5. схожість юридичних обставин: знаковий збіг ознак (ствердно / заперечено) і статусів доказів з вагами онтології;
  6. повторне ранжування = Σ wₖ·sₖ з явним внеском кожного фактора;
  7. пояснення: що збігається, що відрізняється, чого бракує, якими фрагментами підтверджено, наскільки повна справа.

ВАЖЛИВО: оцінка — це схожість обставин запиту і справи, а НЕ ймовірність правильності судового рішення.
Ліміти: кількість ПОКАЗАНИХ результатів обмежується лише для відображення; повний упорядкований перелік релевантних
(``all_ids``) і кількість справ після фільтрів повертаються завжди — статистика ніколи не рахується на «першій сторінці»."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime

from jurimetrics_ai.autonomous_engine.text import clean_text, content_stems

R2_VERSION = 'r2-21.0.1'
DEFAULT_WEIGHTS = {'lexical': 0.35, 'semantic': 0.15, 'facts': 0.5}
DISCLAIMER = ('Оцінка показує схожість обставин запиту й рішення за прозорими факторами; вона НЕ є ймовірністю '
              'правильності чи законності судового рішення.')


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


# ───────────────────────────── FTS5-індекс ─────────────────────────────
class FtsIndex:
    """Інкрементальний FTS5-індекс (rowid = id справи). Оновлюються лише нові / змінені / видалені справи."""

    def __init__(self, storage, mode: str):
        self.storage = storage
        self.mode = mode          # 'contentless' | 'content' | '' (недоступний)

    @property
    def available(self) -> bool:
        return bool(self.mode)

    def sync(self, *, batch: int = 500, progress=None) -> dict:
        if not self.available:
            return {'available': False, 'added': 0, 'updated': 0, 'removed': 0}
        st = self.storage
        db = st.read()
        state = {r[0]: r[1] for r in db.execute('SELECT case_id, text_sha FROM rx_fts_state')}
        cur = {r[0]: r[1] for r in db.execute('SELECT id, text_sha FROM ae_cases')}
        todo = [cid for cid, sha in cur.items() if state.get(cid) != sha]
        gone = [cid for cid in state if cid not in cur]
        added = updated = 0
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            rows = st.get_cases(chunk, with_text=True)
            with st.tx() as w:
                for cid in chunk:
                    r = rows.get(cid)
                    if r is None:
                        continue
                    if cid in state:
                        w.execute('DELETE FROM rx_fts WHERE rowid=?', (cid,))
                        updated += 1
                    else:
                        added += 1
                    w.execute('INSERT INTO rx_fts(rowid, stems) VALUES(?,?)', (cid, ' '.join(content_stems(r.get('text') or ''))))
                    w.execute('INSERT INTO rx_fts_state(case_id,text_sha,indexed_at) VALUES(?,?,?) ON CONFLICT(case_id) '
                              'DO UPDATE SET text_sha=excluded.text_sha, indexed_at=excluded.indexed_at',
                              (cid, r.get('text_sha') or '', now()))
            if progress:
                progress(f'Індекс FTS5: {min(i + batch, len(todo))}/{len(todo)}')
        if gone:
            with st.tx() as w:
                for cid in gone:
                    w.execute('DELETE FROM rx_fts WHERE rowid=?', (cid,))
                    w.execute('DELETE FROM rx_fts_state WHERE case_id=?', (cid,))
        return {'available': True, 'added': added, 'updated': updated, 'removed': len(gone), 'total': len(cur)}

    def search(self, stems: list[str]) -> dict[int, float]:
        """Усі збіги (без LIMIT) → {case_id: bm25 ≥ 0, більше = краще}."""
        terms = sorted({s for s in stems if s and s.isalnum()})[:64]
        if not terms or not self.available:
            return {}
        q = ' OR '.join(f'"{t}"' for t in terms)
        try:
            rows = self.storage.read().execute('SELECT rowid, bm25(rx_fts) FROM rx_fts WHERE rx_fts MATCH ?', (q,)).fetchall()
        except Exception:  # noqa: BLE001 — некоректний запит FTS → резервний BM25 вище за рівнем
            return {}
        return {int(r[0]): -float(r[1]) for r in rows}


# ───────────────────────────── результат ─────────────────────────────
@dataclass
class Hit:
    case_id: int
    score: float
    contributions: dict
    matched: list = field(default_factory=list)
    different: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    evidence_quotes: list = field(default_factory=list)
    completeness: dict = field(default_factory=dict)
    row: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class R2Result:
    query: dict
    hits: list = field(default_factory=list)          # показані (≤ limit)
    all_ids: list = field(default_factory=list)       # усі релевантні в порядку ранжування (без обрізання)
    unverified_ids: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    lexical_engine: str = ''
    semantic_used: bool = False
    timings: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    version: str = R2_VERSION
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class Retrieval2:
    def __init__(self, engine, fts: FtsIndex | None = None):
        self.engine = engine
        self.storage = engine.storage
        self.onto = engine.onto
        self.fts = fts

    # --- профіль запиту ------------------------------------------------------------------------
    def query_profile(self, text: str) -> dict[str, int]:
        """Ознаки запиту (поняття онтології з полярністю) — тим самим аналізатором, що й для рішень."""
        from jurimetrics_ai.autonomous_engine.profile import build_profile
        prof = build_profile({'text': text}, self.onto)
        return prof.concept_vector()

    def search(self, text: str = '', *, code: str = '', article: str = '', part: str = '', instances=(), date_from: str = '',
               date_to: str = '', include_demo: bool = False, must: dict | None = None, must_not: dict | None = None,
               query_concepts: dict | None = None, weights: dict | None = None, limit: int = 20,
               exclude_ids=()) -> R2Result:
        t0 = time.perf_counter()
        must, must_not = dict(must or {}), dict(must_not or {})
        res = R2Result(query={'text': text[:2000], 'code': code, 'article': article, 'part': part, 'instances': list(instances),
                              'date_from': date_from, 'date_to': date_to, 'must': must, 'must_not': must_not,
                              'include_demo': include_demo})
        ids = self.storage.case_ids(article=article, code=code, part=part, include_demo=include_demo, date_from=date_from,
                                    date_to=date_to, instances=instances)
        ex = set(exclude_ids)
        ids = [i for i in ids if i not in ex]
        res.counts['corpus'] = self.storage.count_cases(include_demo=include_demo)
        res.counts['after_filters'] = len(ids)
        t1 = time.perf_counter()
        cmap = self.storage.concept_map(ids) if ids else {}
        qmap = self.storage.qualifier_map(ids) if ids else {}
        passed, unknown = [], []
        for cid in ids:
            cv = cmap.get(cid, {})
            ok, unk = True, False
            for c, pol in must.items():
                v = cv.get(c)
                if v is None:
                    unk = True
                elif v != pol:
                    ok = False
            for c, pol in must_not.items():
                v = cv.get(c)
                if v is not None and v == pol:
                    ok = False
            if ok and unk:
                unknown.append(cid)
            elif ok:
                passed.append(cid)
        res.unverified_ids = unknown
        res.counts['must_passed'] = len(passed)
        res.counts['must_unknown'] = len(unknown)
        res.counts['must_failed'] = len(ids) - len(passed) - len(unknown)
        if must and unknown:
            res.notes.append(f'{len(unknown)} справ не перевірено: обов\'язкова ознака в тексті не визначена (невідомо ≠ відсутнє).')
        t2 = time.perf_counter()
        cand = set(passed)
        stems = content_stems(clean_text(text)) if text else []
        lex: dict[int, float] = {}
        if stems and cand:
            if self.fts is not None and self.fts.available:
                lex = {k: v for k, v in self.fts.search(stems).items() if k in cand}
                res.lexical_engine = 'SQLite FTS5 (bm25) над основами слів'
            else:
                lex, _ = self.engine.corpus(False).bm25(stems, restrict=cand)
                res.lexical_engine = 'BM25 рушія v20.x (резерв: FTS5 недоступний)'
        t3 = time.perf_counter()
        sem: dict[int, float] = {}
        corpus = self.engine.corpus(False)
        if stems and cand and corpus.semantic_ready():
            sem = {k: max(0.0, float(v)) for k, v in corpus.semantic(stems, list(cand)).items()}
            res.semantic_used = bool(sem)
        t4 = time.perf_counter()
        qc = dict(query_concepts) if query_concepts is not None else (self.query_profile(text) if text else {})
        qc.update(must)
        for c, pol in must_not.items():
            qc.setdefault(c, -pol)
        w = dict(weights or DEFAULT_WEIGHTS)
        if not res.semantic_used:
            moved = w.pop('semantic', 0.0)
            tot = w.get('lexical', 0) + w.get('facts', 0) or 1.0
            w = {'lexical': w.get('lexical', 0) + moved * w.get('lexical', 0) / tot,
                 'facts': w.get('facts', 0) + moved * w.get('facts', 0) / tot, 'semantic': 0.0}
            res.notes.append('Семантична модель не навчена — її вагу перерозподілено між лексичним фактором і обставинами.')
        if not stems:
            w = {'lexical': 0.0, 'semantic': 0.0, 'facts': 1.0}
        if not qc:
            w = {'lexical': (w.get('lexical', 0) + w.get('facts', 0)) or 1.0, 'semantic': w.get('semantic', 0), 'facts': 0.0}
            res.notes.append('У запиті не розпізнано юридичних обставин — ранжування лише за текстом.')
        res.weights = {k: round(v, 3) for k, v in w.items()}
        top_lex = max(lex.values(), default=0.0) or 1.0
        scored = []
        for cid in cand:
            fs, expl = self._fact_score(qc, cmap.get(cid, {}), qmap.get(cid, {}))
            s_lex = lex.get(cid, 0.0) / top_lex
            s_sem = sem.get(cid, 0.0)
            contrib = {'lexical': w.get('lexical', 0) * s_lex, 'semantic': w.get('semantic', 0) * s_sem,
                       'facts': w.get('facts', 0) * fs}
            total = sum(contrib.values())
            # релевантність: за розпізнаних обставин — збіг хоча б однієї з них; без обставин — помітний лексичний збіг
            if qc:
                relevant = bool(expl['matched']) and fs > 0
            elif stems:
                relevant = s_lex >= 0.05
            else:
                relevant = True
            if relevant:
                scored.append((total, cid, contrib, expl, {'lexical': s_lex, 'semantic': s_sem, 'facts': fs}))
        scored.sort(key=lambda x: (-x[0], x[1]))
        res.all_ids = [x[1] for x in scored]
        res.counts['relevant'] = len(scored)
        shown = scored[:max(0, int(limit))]
        res.counts['shown'] = len(shown)
        rows = self.storage.get_cases([x[1] for x in shown], with_text=False) if shown else {}
        for total, cid, contrib, expl, raw in shown:
            r = rows.get(cid, {})
            res.hits.append(Hit(case_id=cid, score=round(total, 4),
                                contributions={k: {'raw': round(raw[k], 4), 'weight': res.weights.get(k, 0),
                                                   'contribution': round(v, 4)} for k, v in contrib.items()},
                                matched=expl['matched'], different=expl['different'], missing=expl['missing'],
                                extra=expl['extra'][:12], evidence_quotes=self._quotes(r, expl['matched']),
                                completeness=self._completeness(r, cmap.get(cid, {})),
                                row={k: r.get(k, '') for k in ('case_number', 'court', 'decision_date', 'instance', 'primary_code',
                                                               'primary_article', 'primary_part', 'outcome_group', 'verification',
                                                               'is_demo', 'source_url', 'doc_id')}))
        t5 = time.perf_counter()
        res.timings = {'filters_s': round(t1 - t0, 4), 'must_s': round(t2 - t1, 4), 'lexical_s': round(t3 - t2, 4),
                       'semantic_s': round(t4 - t3, 4), 'rerank_explain_s': round(t5 - t4, 4), 'total_s': round(t5 - t0, 4)}
        return res

    def _fact_score(self, qc: dict, cv: dict, quals: dict) -> tuple[float, dict]:
        matched, different, missing = [], [], []
        num = den = 0.0
        for c, pol in qc.items():
            co = self.onto.get(c)
            wt = co.weight if co else 0.5
            lab = co.label if co else c
            v = cv.get(c)
            den += wt
            if v is None:
                missing.append({'concept': c, 'label': lab, 'query': pol, 'note': 'у рішенні не визначено (невідомо ≠ відсутнє)'})
            elif v == pol:
                num += wt
                matched.append({'concept': c, 'label': lab, 'value': pol, 'qualifier': quals.get(c, '')})
            else:
                num -= 0.5 * wt
                different.append({'concept': c, 'label': lab, 'query': pol, 'case': v, 'qualifier': quals.get(c, '')})
        extra = [{'concept': c, 'label': self.onto.label(c), 'value': v} for c, v in cv.items() if c not in qc]
        score = max(0.0, num / den) if den else 0.0
        return score, {'matched': matched, 'different': different, 'missing': missing, 'extra': extra}

    def _quotes(self, row: dict, matched: list) -> list:
        """Дослівні фрагменти рішення, що підтверджують збіги (твердження FactSheet із профілю v20.4+)."""
        if not matched or not row:
            return []
        from jurimetrics_ai.autonomous_engine.profile import CaseProfile
        try:
            prof = CaseProfile.from_json(row.get('profile_json') or '{}')
        except Exception:  # noqa: BLE001 — пошкоджений профіль: без цитат, але й без вигадок
            return []
        claims = (prof.facts or {}).get('claims') or []
        want = {m['concept'] for m in matched}
        out, seen = [], set()
        for c in claims:
            concept = c.get('c', '')
            if concept in want and concept not in seen and c.get('q') and c.get('v') in ('TRUE', 'FALSE'):
                seen.add(concept)
                out.append({'concept': concept, 'label': self.onto.label(concept), 'quote': c['q'][:240],
                            'start': c.get('s', 0), 'end': c.get('e', 0), 'context': c.get('ctx', '')})
        return out[:8]

    @staticmethod
    def _completeness(row: dict, cv: dict) -> dict:
        tl = int(row.get('text_len') or 0)
        items = {'full_text': tl >= 600, 'outcome_known': (row.get('outcome_group') or 'unknown') != 'unknown',
                 'norm_known': bool(row.get('primary_article')), 'date_known': bool(row.get('decision_date')),
                 'court_known': bool(row.get('court')), 'facts_recognised': len(cv) >= 3}
        return {'items': items, 'share': round(sum(items.values()) / len(items), 3), 'text_len': tl,
                'verification': row.get('verification', ''), 'is_demo': bool(row.get('is_demo'))}


# ───────────────────────────── порівняння старого й нового пошуку ─────────────────────────────
def compare_pipelines(engine, r2: Retrieval2, queries: list[dict], *, ks=(5, 10)) -> dict:
    """queries: [{'text', 'filters': {...}, 'relevant': set(case_id), 'grades': {id: grade}}]. Однаковий корпус і запити."""
    from jurimetrics_ai.autonomous_engine.evaluation import retrieval_metrics
    from jurimetrics_ai.autonomous_engine.search_service import SearchFilters, SearchQuery
    svc = engine.search_service
    agg = {'old': [], 'new': []}
    per = []
    for q in queries:
        f = q.get('filters', {})
        norm = ' '.join(x for x in (f'ч. {f["part"]}' if f.get('part') else '', f'ст. {f["article"]}' if f.get('article') else '',
                                    f.get('code', '')) if x)
        t = time.perf_counter()
        page = svc.search(SearchQuery(text=q['text'], filters=SearchFilters(norm=norm), page_size=50))
        t_old = time.perf_counter() - t
        old_rank = [str(i) for i in (page.all_ids or [h['id'] if isinstance(h, dict) else getattr(h, 'id', h)
                                                      for h in (page.exact + page.items)])]
        t = time.perf_counter()
        res = r2.search(q['text'], code=f.get('code', ''), article=f.get('article', ''), part=f.get('part', ''), limit=50)
        t_new = time.perf_counter() - t
        new_rank = [str(i) for i in res.all_ids]
        rel = {str(x) for x in q['relevant']}
        grades = {str(k): v for k, v in (q.get('grades') or {x: 1 for x in q['relevant']}).items()}
        mo = retrieval_metrics(old_rank, rel, grades, ks=ks)
        mn = retrieval_metrics(new_rank, rel, grades, ks=ks)
        mo['seconds'], mn['seconds'] = round(t_old, 4), round(t_new, 4)
        agg['old'].append(mo)
        agg['new'].append(mn)
        per.append({'query': q['text'][:120], 'n_relevant': len(rel), 'old': mo, 'new': mn,
                    'old_returned': len(old_rank), 'new_returned': len(new_rank)})

    def mean(lst, key):
        vals = [m[key] for m in lst if isinstance(m.get(key), (int, float)) and not (isinstance(m.get(key), float) and math.isnan(m[key]))]
        return round(sum(vals) / len(vals), 4) if vals else None
    keys = sorted({k for m in agg['old'] for k in m if isinstance(m[k], (int, float))})
    return {'queries': len(queries), 'per_query': per,
            'mean': {side: {k: mean(agg[side], k) for k in keys} for side in ('old', 'new')}}
