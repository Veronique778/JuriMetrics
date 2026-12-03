"""JuriMetrics' from-scratch legal encoder. Importing this package needs no ML runtime."""
from .preprocessing import normalize_text
from .tokenizer import tokenize
from .fact_extractor import extract_facts

__version__ = "1.0.0"
__all__ = ["normalize_text", "tokenize", "extract_facts"]
