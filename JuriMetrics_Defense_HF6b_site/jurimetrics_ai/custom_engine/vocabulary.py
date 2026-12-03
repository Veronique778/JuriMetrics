"""Training-only, deterministic vocabulary; never fitted on held-out documents."""
from collections import Counter
from .tokenizer import tokenize

class Vocabulary:
    PAD, UNK = "<pad>", "<unk>"
    def __init__(self, tokens=None):
        tokens = list(tokens) if tokens is not None else [self.PAD, self.UNK]
        if (len(tokens) < 2 or tokens[:2] != [self.PAD, self.UNK] or len(tokens) > 30_000
                or len(set(tokens)) != len(tokens) or not all(isinstance(t, str) and len(t) <= 200 for t in tokens)):
            raise ValueError("Invalid vocabulary")
        self.tokens = tokens
        self.indices = {token: i for i, token in enumerate(tokens)}

    @classmethod
    def fit(cls, texts, max_tokens=12_000, min_frequency=1):
        if not 2 <= max_tokens <= 30_000 or min_frequency < 1:
            raise ValueError("Invalid vocabulary bounds")
        counts = Counter(t for text in texts for t in tokenize(text) if len(t) <= 200)
        ordered = sorted(counts, key=lambda t: (-counts[t], t))
        return cls([cls.PAD, cls.UNK] + [t for t in ordered if counts[t] >= min_frequency][:max_tokens - 2])

    def encode(self, text, max_length=256):
        if not 1 <= max_length <= 2048:
            raise ValueError("Invalid token limit")
        return [self.indices.get(token, 1) for token in tokenize(text)[:max_length]] or [1]

    def __len__(self):
        return len(self.tokens)
