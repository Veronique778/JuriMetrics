"""Random embedding + shared BiGRU + masked attention + symmetric pair head."""
import torch
from torch import nn
from torch.nn import functional as F
from .config import EngineConfig

class LegalTextEncoder(nn.Module):
    def __init__(self, vocabulary_size, config=None):
        super().__init__()
        self.config = (config or EngineConfig()).validate()
        c = self.config
        if not 2 <= vocabulary_size <= 30_000:
            raise ValueError("Invalid vocabulary size")
        self.embedding = nn.Embedding(vocabulary_size, c.embedding_dim, padding_idx=0)
        self.gru = nn.GRU(c.embedding_dim, c.hidden_dim, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(c.hidden_dim * 2, 1)
        self.projection = nn.Linear(c.hidden_dim * 2, c.output_dim)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, tokens):
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("Expected nonempty [batch,tokens]")
        mask = tokens.ne(0)
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(tokens), lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=tokens.shape[1])
        mask = mask.clone()
        mask[:, 0] = True
        attention = torch.softmax(self.attention(hidden).squeeze(-1).masked_fill(~mask, -1e9), dim=1)
        pooled = (attention.unsqueeze(-1) * hidden).sum(dim=1)
        return F.normalize(self.projection(self.dropout(pooled)), p=2, dim=1)

class SiameseLegalNetwork(nn.Module):
    def __init__(self, vocabulary_size, config=None):
        super().__init__()
        self.config = (config or EngineConfig()).validate()
        self.encoder = LegalTextEncoder(vocabulary_size, self.config)
        self.pair_head = nn.Sequential(nn.Linear(2 * self.config.output_dim + 4, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, tokens):
        return self.encoder(tokens)

    def forward(self, left_tokens, right_tokens, fact_features=None):
        left, right = self.encode(left_tokens), self.encode(right_tokens)
        if fact_features is None:
            fact_features = left.new_zeros((left.shape[0], 3))
        inputs = torch.cat((torch.abs(left-right), left*right, (left*right).sum(1, keepdim=True), fact_features), dim=1)
        return self.pair_head(inputs).squeeze(-1)


def batch_tokens(texts, vocabulary, max_length=256, device='cpu'):
    sequences = [vocabulary.encode(text, max_length) for text in texts]
    width = max(map(len, sequences), default=1)
    result = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    for i, sequence in enumerate(sequences):
        result[i, :len(sequence)] = torch.tensor(sequence, device=device)
    return result
