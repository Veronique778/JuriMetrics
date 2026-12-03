"""Small CPU-friendly architecture, initialized entirely with random weights."""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class EngineConfig:
    embedding_dim: int = 48
    hidden_dim: int = 32
    output_dim: int = 48
    max_length: int = 256
    dropout: float = 0.1

    def validate(self):
        for name in ('embedding_dim', 'hidden_dim', 'output_dim'):
            if type(getattr(self, name)) is not int or not 8 <= getattr(self, name) <= 256:
                raise ValueError(f"Invalid {name}")
        if type(self.max_length) is not int or not 8 <= self.max_length <= 2048 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid encoder bounds")
        return self

    def to_dict(self):
        return asdict(self)
