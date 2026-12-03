"""Language-agnostic Ukrainian-friendly n-gram vectors and optional local semantic embeddings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer

from .records import Case
from .factual_constraints import possible_fact_conflicts, evidence_flags

FEATURE_NAMES = ["facts_tfidf", "procedure_tfidf", "facts_length_ratio", "procedure_length_ratio",
                 "same_statute", "same_article", "same_part", "same_law_version",
                 "facts_present_both", "procedure_present_both", "semantic_facts",
                 "explicit_state_agreement", "explicit_state_contradiction",
                 "explicit_state_coverage"]


from .legal_compatibility import legal_gate


class FeatureEngine:
    def __init__(self, semantic_model: str | None = None):
        self.facts_vec = self._new_vectorizer()
        self.proc_vec = self._new_vectorizer()
        self.semantic_path = semantic_model
        self.semantic = None
        self._features: dict[str, np.ndarray] = {}
        self._proc_features: dict[str, np.ndarray] = {}
        self._semantic_features: dict[str, np.ndarray] = {}
        if semantic_model:
            # V26.3: застарілий шлях V10 (SentenceTransformers / E5) — явна відмова, не тиха заміна
            raise RuntimeError('сторонні попередньо навчені ваги заборонені політикою JuriMetrics V26 (лише моделі, навчені з нуля на підтверджених рішеннях)')

    @staticmethod
    def _new_vectorizer():
        return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1,
                               max_features=18_000, sublinear_tf=True, dtype=np.float32)

    def fit(self, cases: list[Case]):
        facts = [case.facts for case in cases if case.facts]
        procedures = [case.procedure for case in cases if case.procedure]
        if not facts:
            raise ValueError("No factual narratives available for fitting")
        self.facts_vec.fit(facts)
        # Empty procedure field is allowed; no procedure similarity then.
        self.proc_vec.fit(procedures if procedures else ["процедура невідома"])
        self.prepare(cases)
        return self

    def prepare(self, cases: list[Case]):
        if not cases:
            return
        facts_matrix = self.facts_vec.transform([c.facts or "" for c in cases])
        proc_matrix = self.proc_vec.transform([c.procedure or "" for c in cases])
        for i, case in enumerate(cases):
            self._features[case.case_id] = facts_matrix[i]
            self._proc_features[case.case_id] = proc_matrix[i]
        if self.semantic:
            out = self.semantic.encode(["passage: " + (c.facts or "")[:4000] for c in cases],
                                       normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
            for case, vector in zip(cases, out):
                self._semantic_features[case.case_id] = vector

    def vector(self, a: Case, b: Case) -> np.ndarray:
        if a.case_id not in self._features or b.case_id not in self._features:
            self.prepare([a, b])
        fact_cos = float(self._features[a.case_id].multiply(self._features[b.case_id]).sum())
        proc_cos = float(self._proc_features[a.case_id].multiply(self._proc_features[b.case_id]).sum())
        semantic_cos = float(np.dot(self._semantic_features[a.case_id], self._semantic_features[b.case_id])) if self.semantic else 0.
        a_states = evidence_flags(a.facts)
        b_states = evidence_flags(b.facts)
        both_known = sorted(set(a_states) & set(b_states))
        matches = sum(a_states[k] == b_states[k] for k in both_known)
        conflicts = len(both_known) - matches
        agreement = matches / len(both_known) if both_known else 0.0
        contradiction = conflicts / len(both_known) if both_known else 0.0
        coverage = len(both_known) / 3.0
        feat = [fact_cos, proc_cos,
                min(len(a.facts), len(b.facts)) / max(len(a.facts), len(b.facts), 1),
                min(len(a.procedure), len(b.procedure)) / max(len(a.procedure), len(b.procedure), 1),
                float(bool(a.statute) and a.statute == b.statute),
                float(bool(a.article) and a.article == b.article),
                float(bool(a.part) and a.part == b.part),
                float(bool(a.law_version) and a.law_version == b.law_version),
                float(bool(a.facts and b.facts)), float(bool(a.procedure and b.procedure)),
                max(-1., min(1., semantic_cos)), agreement, contradiction, coverage]
        return np.asarray(feat, dtype=np.float32)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, vec in (("facts", self.facts_vec), ("procedure", self.proc_vec)):
            with (folder / f"{name}_vocab.json").open("w", encoding="utf-8") as out:
                json.dump({str(k): int(v) for k, v in vec.vocabulary_.items()}, out, ensure_ascii=False)
            np.save(folder / f"{name}_idf.npy", vec.idf_, allow_pickle=False)

    @classmethod
    def load(cls, folder: Path, semantic_model: str | None = None):
        obj = cls(semantic_model)
        for name in ("facts", "procedure"):
            with (folder / f"{name}_vocab.json").open(encoding="utf-8") as src:
                vocab = json.load(src)
            if not isinstance(vocab, dict) or not vocab or len(vocab) > 20_000 or set(vocab.values()) != set(range(len(vocab))):
                raise ValueError("Invalid vector vocabulary")
            idf = np.load(folder / f"{name}_idf.npy", allow_pickle=False)
            if idf.ndim != 1 or idf.size != len(vocab) or not np.isfinite(idf).all():
                raise ValueError("Invalid idf weights")
            vec = cls._new_vectorizer()
            vec.vocabulary_ = vocab
            vec.fixed_vocabulary_ = True
            vec._tfidf = TfidfTransformer(norm="l2", use_idf=True, sublinear_tf=True)
            vec._tfidf.idf_ = idf
            if name == "facts":
                obj.facts_vec = vec
            else:
                obj.proc_vec = vec
        return obj
