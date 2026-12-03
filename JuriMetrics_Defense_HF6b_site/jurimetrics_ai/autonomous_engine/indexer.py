"""Індексація: профіль справи → поняття, BM25-постинги, семантичний вектор."""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Callable

from .embedding import RandomIndexing
from .ontology import Ontology
from .profile import PROFILE_VERSION, build_profile, fingerprint
from .storage import Storage
from .text import content_stems


def fact_terms(text: str) -> list[str]:
    return content_stems(text or '')


class Indexer:
    def __init__(self, storage: Storage, onto: Ontology | None = None):
        self.storage = storage
        self.onto = onto or Ontology.default()
        self.ri: RandomIndexing | None = None
        self.load_semantic()

    # --- семантична модель ------------------------------------------------------------------------
    def load_semantic(self) -> None:
        rows = self.storage.load_ri_terms()
        if rows:
            self.ri = RandomIndexing.from_rows(rows, model_id=self.storage.get_meta('ri_model_id'),
                                               docs_seen=int(self.storage.get_meta('ri_docs', '0') or 0))
        else:
            self.ri = None

    def idf(self, terms) -> dict[str, float]:
        n, _ = self.storage.corpus_stats()
        df = self.storage.term_df(terms)
        return {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()} if n else {}

    def train_semantic(self, *, max_docs: int = 4000, progress: Callable[[str], None] | None = None) -> dict:
        ids = self.storage.case_ids(limit=0)
        docs_ids = ids[-max_docs:]

        def docs():
            for row in self.storage.iter_cases(ids=docs_ids, with_text=False):
                prof = json.loads(row.get('profile_json') or '{}')
                yield fact_terms(prof.get('fact_text', ''))

        ri = RandomIndexing()
        stats = ri.train(docs(), max_docs=max_docs, progress=(lambda n: progress(f'Семантична модель: {n} док.')) if progress else None)
        if stats['docs'] < 50:
            return {**stats, 'ready': False, 'message': 'Замало документів із текстом (потрібно ≥ 50) — семантичний канал вимкнено.'}
        self.storage.save_ri_terms(ri.to_rows())
        self.storage.set_meta('ri_model_id', ri.model_id)
        self.storage.set_meta('ri_docs', str(stats['docs']))
        self.ri = ri
        self.rebuild_vectors(progress=progress)
        return {**stats, 'ready': True}

    def rebuild_vectors(self, progress: Callable[[str], None] | None = None) -> int:
        if not self.ri or not self.ri.ready:
            return 0
        done = 0
        batch: list[tuple[int, bytes]] = []
        all_terms_idf: dict[str, float] = {}
        for row in self.storage.iter_cases(with_text=False):
            prof = json.loads(row.get('profile_json') or '{}')
            toks = fact_terms(prof.get('fact_text', ''))
            missing = [t for t in set(toks) if t not in all_terms_idf]
            if missing:
                all_terms_idf.update(self.idf(missing))
            vec = self.ri.doc_vector(toks, all_terms_idf)
            if vec is not None:
                batch.append((row['id'], vec.tobytes()))
            if len(batch) >= 300:
                with self.storage.tx() as db:
                    for cid, blob in batch:
                        self.storage.set_vector(db, cid, self.ri.model_id, blob)
                done += len(batch)
                batch.clear()
                if progress:
                    progress(f'Вектори: {done}')
        if batch:
            with self.storage.tx() as db:
                for cid, blob in batch:
                    self.storage.set_vector(db, cid, self.ri.model_id, blob)
            done += len(batch)
        return done

    # --- одна справа ----------------------------------------------------------------------------------
    def profile_fields(self, record: dict):
        prof = build_profile(record, self.onto)
        primary = prof.primary_norm or {}
        out = prof.outcome
        fields = {
            'court': prof.court, 'judge': prof.judge, 'decision_date': prof.decision_date, 'instance': prof.instance,
            'proceeding': prof.proceeding, 'primary_code': primary.get('code', ''), 'primary_article': primary.get('article', ''),
            'primary_part': primary.get('part', ''), 'articles_json': json.dumps(
                [{k: n[k] for k in ('code', 'article', 'part', 'point')} for n in prof.norms], ensure_ascii=False),
            'outcome_code': out.get('code', 'unknown'), 'outcome_group': (out.get('effect') or out.get('code') or 'unknown'),
            'outcome_ground': out.get('ground', ''), 'outcome_confidence': out.get('confidence', 'low'),
            'profile_json': prof.to_json(), 'profile_version': PROFILE_VERSION,
        }
        return prof, fields

    def index_profile(self, db, case_id: int, prof) -> None:
        self.storage.set_concepts(db, case_id, prof.concepts)
        self.storage.set_qualifiers(db, case_id, {c: st.get('qualifier', '') for c, st in prof.concepts.items()})
        toks = fact_terms(prof.fact_text)
        self.storage.index_terms(db, case_id, Counter(toks), len(toks))
        if self.ri and self.ri.ready:
            vec = self.ri.doc_vector(toks, self.idf(set(toks)))
            if vec is not None:
                self.storage.set_vector(db, case_id, self.ri.model_id, vec.tobytes())

    def reindex_case(self, case_id: int) -> None:
        row = self.storage.get_case(case_id)
        if not row:
            return
        meta = json.loads(row.get('meta_json') or '{}')
        record = {**meta, 'text': row['text'], 'case_number': row['case_number'], 'doc_id': row['doc_id'], 'court': row['court'],
                  'judge': row['judge'], 'decision_date': row['decision_date'], 'outcome': row['outcome_field']}
        prof, fields = self.profile_fields(record)
        with self.storage.tx() as db:
            self.storage.update_case(db, case_id, fields)
            self.index_profile(db, case_id, prof)

    def reindex_all(self, progress: Callable[[str], None] | None = None, *, only_outdated: bool = False) -> int:
        n = 0
        for row in self.storage.iter_cases(with_text=False):
            if only_outdated and row['profile_version'] == PROFILE_VERSION:
                continue
            self.reindex_case(row['id'])
            n += 1
            if progress and n % 50 == 0:
                progress(f'Переіндексовано: {n}')
        return n


__all__ = ['Indexer', 'fact_terms', 'fingerprint']
