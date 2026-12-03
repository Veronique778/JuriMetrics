"""Абстракція корпусу для пошуку: база SQLite (реальні рішення) або пам'ять (ДЕМО-пісочниця).

ДЕМО-пісочниця ніколи не записується в базу і не потрапляє до статистики реальних справ.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .embedding import RandomIndexing
from .indexer import Indexer, fact_terms
from .profile import CaseProfile
from .storage import Storage

BM25_K1 = 1.2
BM25_B = 0.75


class Corpus:
    is_demo = False
    label = ''

    def size(self) -> int: ...
    def filter_ids(self, **kw) -> list[int]: ...
    def bm25(self, terms: list[str], *, restrict: set[int] | None = None, max_terms: int = 32) -> tuple[dict[int, float], dict[str, float]]: ...
    def rows(self, ids) -> dict[int, dict]: ...
    def concept_candidates(self, concept: str, polarity: int, limit: int = 3000) -> list[int]: ...
    def semantic(self, terms: list[str], ids: list[int]) -> dict[int, float]: ...
    def semantic_ready(self) -> bool: ...
    def concept_map(self, ids) -> dict[int, dict[str, int]]: ...
    def qualifier_map(self, ids) -> dict[int, dict[str, str]]: ...
    def lookup_case_number(self, number: str) -> list[dict]: ...
    def lookup_doc_id(self, doc_id: str) -> dict | None: ...
    def text(self, case_id: int) -> str: ...


def _bm25_score(tf: int, dl: int, avgdl: float, idf: float) -> float:
    denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * (dl / avgdl if avgdl else 1.0))
    return idf * tf * (BM25_K1 + 1) / denom if denom else 0.0


class DbCorpus(Corpus):
    label = 'локальна база рішень'

    def __init__(self, storage: Storage, indexer: Indexer):
        self.storage = storage
        self.indexer = indexer

    def size(self) -> int:
        return self.storage.count_cases()

    def filter_ids(self, **kw) -> list[int]:
        return self.storage.case_ids(**kw)

    def bm25(self, terms, *, restrict=None, max_terms=32):
        n, avgdl = self.storage.corpus_stats()
        if not n or not terms:
            return {}, {}
        qtf = Counter(terms)
        df = self.storage.term_df(qtf)
        idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items() if d > 0}
        chosen = sorted(idf, key=lambda t: -idf[t] * (1 + math.log(qtf[t])))[:max_terms]
        chosen = [t for t in chosen if df[t] <= max(50, 0.6 * n)]
        scores: dict[int, float] = defaultdict(float)
        postings = {t: self.storage.postings(t) for t in chosen}
        ids = {cid for plist in postings.values() for cid, _ in plist}
        if restrict is not None:
            ids &= restrict
        lengths = self.storage.doc_lengths(ids)
        for t, plist in postings.items():
            w = idf[t] * (1 + math.log(qtf[t]))
            for cid, tf in plist:
                if cid in lengths:
                    scores[cid] += _bm25_score(tf, lengths[cid], avgdl, w)
        return dict(scores), {t: idf[t] for t in chosen}

    def rows(self, ids, *, light: bool = False):
        """light=True (v21.0): без дослівних тверджень і фрагментів тексту в профілі (facts, fact_text, reasoning_text,
        party_text) — для статистики, де потрібні лише ознаки й результат; у 3–5 разів менше пам'яті та розбору JSON."""
        rows = self.storage.get_cases(ids, with_text=False, light_profile=light)
        for r in rows.values():
            r['profile'] = CaseProfile.from_json(r.pop('profile_json') or '{}')
        return rows

    def concept_candidates(self, concept, polarity, limit=3000):
        q = 'SELECT case_id FROM ae_case_concepts WHERE concept=? AND polarity=? LIMIT ?'
        return [r[0] for r in self.storage.read().execute(q, (concept, polarity, limit))]

    def semantic_ready(self) -> bool:
        return bool(self.indexer.ri and self.indexer.ri.ready)

    def semantic(self, terms, ids):
        ri = self.indexer.ri
        if not ri or not ri.ready or not terms:
            return {}
        q = ri.doc_vector(terms, self.indexer.idf(set(terms)))
        if q is None:
            return {}
        return ri.similarity_many(q, self.storage.get_vectors(ids, model=ri.model_id))

    def concept_map(self, ids):
        return self.storage.concept_map(ids)

    def qualifier_map(self, ids):
        return self.storage.qualifier_map(ids)

    def lookup_case_number(self, number):
        return self.storage.lookup_case_number(number)

    def lookup_doc_id(self, doc_id):
        return self.storage.lookup_doc_id(doc_id)

    def text(self, case_id):
        row = self.storage.get_case(case_id)
        return row['text'] if row else ''


class MemoryCorpus(Corpus):
    """Корпус у пам'яті (ДЕМО або тести). Записи: dict з полями ae_cases + 'text'."""

    def __init__(self, records: list[dict], indexer_like=None, *, is_demo: bool = True, label: str = 'ДЕМО-пісочниця'):
        from .indexer import Indexer  # noqa: F401
        from .ontology import Ontology
        from .profile import build_profile
        self.is_demo = is_demo
        self.label = label
        self._rows: dict[int, dict] = {}
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._len: dict[int, int] = {}
        self._concepts: dict[int, dict[str, int]] = {}
        self._terms: dict[int, list[str]] = {}
        onto = Ontology.default()
        for i, rec in enumerate(records, start=1):
            prof = build_profile(rec, onto)
            primary = prof.primary_norm or {}
            out = prof.outcome
            row = {
                'id': i, 'doc_id': rec.get('doc_id', ''), 'case_number': rec.get('case_number', ''), 'court': prof.court,
                'judge': prof.judge, 'decision_date': prof.decision_date, 'instance': prof.instance, 'proceeding': prof.proceeding,
                'primary_code': primary.get('code', ''), 'primary_article': primary.get('article', ''),
                'primary_part': primary.get('part', ''), 'outcome_code': out.get('code', 'unknown'),
                'outcome_group': out.get('effect') or out.get('code') or 'unknown', 'outcome_ground': out.get('ground', ''),
                'outcome_confidence': out.get('confidence', 'low'), 'source_url': rec.get('source_url', ''),
                'verification': 'demo' if is_demo else rec.get('verification', 'unverified'), 'is_demo': int(is_demo),
                'text_len': len(rec.get('text', '')), 'license': '', 'source_name': label, 'profile': prof,
                '_text': rec.get('text', ''),
            }
            self._rows[i] = row
            toks = fact_terms(prof.fact_text)
            self._terms[i] = toks
            self._len[i] = len(toks)
            for t, c in Counter(toks).items():
                self._postings[t].append((i, c))
            self._concepts[i] = prof.concept_vector()
        self._avgdl = (sum(self._len.values()) / len(self._len)) if self._len else 0.0
        self._ri = None
        if len(records) >= 50:
            ri = RandomIndexing()
            ri.train(self._terms.values())
            self._ri = ri if ri.ready else None

    def size(self):
        return len(self._rows)

    def filter_ids(self, *, article='', code='', part='', include_demo=True, verified_only=False, date_from='', date_to='',
                   instances=(), outcome_groups=(), limit=0):
        out = []
        for i, r in self._rows.items():
            if article and r['primary_article'] != article:
                continue
            if code and r['primary_code'] not in (code, ''):
                continue
            if part and r['primary_part'] not in (str(part), ''):
                continue
            if verified_only and r['verification'] not in ('source_checked', 'expert_verified'):
                continue
            if date_from and (not r['decision_date'] or r['decision_date'] < date_from):
                continue
            if date_to and (not r['decision_date'] or r['decision_date'] > date_to):
                continue
            if instances and r['instance'] not in instances:
                continue
            if outcome_groups and r['outcome_group'] not in outcome_groups:
                continue
            out.append(i)
        return out[:limit] if limit else out

    def bm25(self, terms, *, restrict=None, max_terms=32):
        n = len(self._rows)
        if not n or not terms:
            return {}, {}
        qtf = Counter(terms)
        idf = {t: math.log(1 + (n - len(self._postings[t]) + 0.5) / (len(self._postings[t]) + 0.5))
               for t in qtf if self._postings.get(t)}
        chosen = sorted(idf, key=lambda t: -idf[t])[:max_terms]
        scores: dict[int, float] = defaultdict(float)
        for t in chosen:
            w = idf[t] * (1 + math.log(qtf[t]))
            for cid, tf in self._postings[t]:
                if restrict is None or cid in restrict:
                    scores[cid] += _bm25_score(tf, self._len[cid], self._avgdl, w)
        return dict(scores), {t: idf[t] for t in chosen}

    def rows(self, ids):
        return {i: {k: v for k, v in self._rows[i].items() if k != '_text'} for i in ids if i in self._rows}

    def concept_candidates(self, concept, polarity, limit=3000):
        return [i for i, cv in self._concepts.items() if cv.get(concept) == polarity][:limit]

    def semantic_ready(self):
        return self._ri is not None

    def semantic(self, terms, ids):
        if not self._ri or not terms:
            return {}
        q = self._ri.doc_vector(terms)
        out = {}
        for i in ids:
            v = self._ri.doc_vector(self._terms.get(i, []))
            if v is not None and q is not None:
                out[i] = RandomIndexing.cosine(q, v)
        return out

    def concept_map(self, ids):
        return {i: dict(self._concepts.get(i, {})) for i in ids}

    def qualifier_map(self, ids):
        out = {}
        for i in ids:
            r = self._rows.get(i)
            if r is not None:
                q = {c: st.get('qualifier') for c, st in r['profile'].concepts.items() if st.get('qualifier')}
                if q:
                    out[i] = q
        return out

    def lookup_case_number(self, number):
        from .norms import normalize_case_number
        norm = normalize_case_number(number)
        return [dict(self.rows([i])[i], text=self._rows[i]['_text']) for i, r in self._rows.items()
                if normalize_case_number(r['case_number']) == norm]

    def lookup_doc_id(self, doc_id):
        for i, r in self._rows.items():
            if r['doc_id'] and r['doc_id'] == str(doc_id):
                return dict(self.rows([i])[i], text=r['_text'])
        return None

    def text(self, case_id):
        r = self._rows.get(case_id)
        return r['_text'] if r else ''
