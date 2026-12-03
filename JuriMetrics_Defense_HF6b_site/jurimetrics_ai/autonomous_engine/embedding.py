"""Власна семантична модель: Random Indexing (дистрибутивна семантика), навчається ЛОКАЛЬНО на ваших рішеннях.

Жодних попередньо навчених ваг: кожен термін отримує випадковий розріджений «індексний» вектор
(детермінований від хешу), а його смисловий вектор накопичується з індексних векторів сусідніх слів
у реальних текстах корпусу. Слова, що вживаються в схожих контекстах («відеофіксація» / «запис
камери»), отримують близькі вектори. Документ = зважена сума векторів його термінів.

Працює без numpy (повільніше); якщо numpy встановлено — використовується для прискорення.
"""
from __future__ import annotations

import hashlib
import math
from array import array
from collections import Counter
from typing import Callable, Iterable

try:  # необов'язкове прискорення
    import numpy as _np  # type: ignore
except Exception:  # noqa: BLE001
    _np = None

DIM = 192
NNZ = 4
WINDOW = 2
MIN_FREQ = 2
MAX_VOCAB = 60000


def _index_vector(term: str, dim: int = DIM, nnz: int = NNZ) -> list[tuple[int, int]]:
    h = hashlib.blake2b(term.encode('utf-8'), digest_size=32, person=b'jm-ri-v1').digest()
    out, used = [], set()
    i = 0
    while len(out) < nnz and i + 2 < len(h):
        pos = int.from_bytes(h[i:i + 2], 'big') % dim
        sign = 1 if h[i + 2] & 1 else -1
        i += 3
        if pos in used:
            continue
        used.add(pos)
        out.append((pos, sign))
    return out


class RandomIndexing:
    def __init__(self, dim: int = DIM, nnz: int = NNZ, window: int = WINDOW):
        self.dim, self.nnz, self.window = dim, nnz, window
        self.vectors: dict[str, array] = {}
        self.freq: dict[str, int] = {}
        self.docs_seen = 0
        self.model_id = ''
        self._idx_cache: dict[str, list[tuple[int, int]]] = {}

    @property
    def ready(self) -> bool:
        return bool(self.vectors) and self.docs_seen >= 50

    def _idx(self, term: str):
        v = self._idx_cache.get(term)
        if v is None:
            v = _index_vector(term, self.dim, self.nnz)
            if len(self._idx_cache) < 200000:
                self._idx_cache[term] = v
        return v

    # --- навчання ------------------------------------------------------------------------------
    def train(self, docs: Iterable[list[str]], *, max_docs: int = 4000, progress: Callable[[int], None] | None = None) -> dict:
        ctx: dict[str, list[float]] = {}
        freq: Counter = Counter()
        n_docs = 0
        weights = [0.0] + [1.0 / d for d in range(1, self.window + 1)]
        for tokens in docs:
            if n_docs >= max_docs:
                break
            if not tokens:
                continue
            n_docs += 1
            freq.update(tokens)
            L = len(tokens)
            for i, t in enumerate(tokens):
                vec = ctx.get(t)
                if vec is None:
                    vec = ctx[t] = [0.0] * self.dim
                lo, hi = max(0, i - self.window), min(L, i + self.window + 1)
                for j in range(lo, hi):
                    if j == i:
                        continue
                    w = weights[abs(i - j)]
                    for pos, sign in self._idx(tokens[j]):
                        vec[pos] += sign * w
            if progress and n_docs % 100 == 0:
                progress(n_docs)
        vocab = [t for t, c in freq.most_common(MAX_VOCAB) if c >= MIN_FREQ]
        self.vectors = {}
        for t in vocab:
            v = ctx[t]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            self.vectors[t] = array('f', (x / norm for x in v))
        self.freq = {t: freq[t] for t in vocab}
        self.docs_seen = n_docs
        self.model_id = f'ri-{self.dim}-{n_docs}-{len(vocab)}-' + hashlib.sha1(
            ''.join(vocab[:200]).encode('utf-8')).hexdigest()[:8]
        return {'docs': n_docs, 'vocab': len(vocab), 'dim': self.dim, 'model_id': self.model_id}

    # --- вектори документів --------------------------------------------------------------------
    def doc_vector(self, tokens: list[str], idf: dict[str, float] | None = None) -> array | None:
        counts = Counter(t for t in tokens if t in self.vectors)
        if not counts:
            return None
        if _np is not None:
            acc = _np.zeros(self.dim, dtype=_np.float32)
            for t, c in counts.items():
                w = (1.0 + math.log(c)) * (idf.get(t, 1.0) if idf else 1.0)
                acc += _np.frombuffer(self.vectors[t], dtype=_np.float32) * w
            n = float(_np.linalg.norm(acc)) or 1.0
            return array('f', (acc / n).tolist())
        acc = [0.0] * self.dim
        for t, c in counts.items():
            w = (1.0 + math.log(c)) * (idf.get(t, 1.0) if idf else 1.0)
            v = self.vectors[t]
            for k in range(self.dim):
                acc[k] += v[k] * w
        n = math.sqrt(sum(x * x for x in acc)) or 1.0
        return array('f', (x / n for x in acc))

    @staticmethod
    def cosine(a: array, b: array) -> float:
        if a is None or b is None:
            return 0.0
        if _np is not None:
            return float(_np.dot(_np.frombuffer(a, dtype=_np.float32), _np.frombuffer(b, dtype=_np.float32)))
        return sum(x * y for x, y in zip(a, b))

    def similarity_many(self, q: array, blobs: dict[int, bytes]) -> dict[int, float]:
        if q is None or not blobs:
            return {}
        if _np is not None:
            ids = list(blobs)
            mat = _np.frombuffer(b''.join(blobs[i] for i in ids), dtype=_np.float32).reshape(len(ids), -1)
            if mat.shape[1] != self.dim:
                return {}
            sims = mat @ _np.frombuffer(q, dtype=_np.float32)
            return {i: float(s) for i, s in zip(ids, sims)}
        out = {}
        qa = list(q)
        for cid, blob in blobs.items():
            v = array('f')
            v.frombytes(blob)
            if len(v) != self.dim:
                continue
            out[cid] = sum(x * y for x, y in zip(qa, v))
        return out

    def neighbors(self, term: str, k: int = 8) -> list[tuple[str, float]]:
        v = self.vectors.get(term)
        if v is None:
            return []
        scored = []
        for t, u in self.vectors.items():
            if t == term or self.freq.get(t, 0) < 3:
                continue
            scored.append((self.cosine(v, u), t))
        scored.sort(reverse=True)
        return [(t, round(s, 3)) for s, t in scored[:k]]

    # --- збереження -----------------------------------------------------------------------------
    def to_rows(self) -> list[tuple[str, int, bytes]]:
        return [(t, self.freq.get(t, 0), v.tobytes()) for t, v in self.vectors.items()]

    @classmethod
    def from_rows(cls, rows: list[tuple[str, int, bytes]], *, model_id: str = '', docs_seen: int = 0) -> 'RandomIndexing':
        ri = cls()
        for t, f, blob in rows:
            v = array('f')
            v.frombytes(blob)
            if len(v) == ri.dim:
                ri.vectors[t] = v
                ri.freq[t] = f
        ri.model_id = model_id
        ri.docs_seen = docs_seen
        return ri
