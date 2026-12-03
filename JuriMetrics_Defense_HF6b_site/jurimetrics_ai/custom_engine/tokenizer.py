"""Own word tokenizer: preserves Ukrainian apostrophes, numbers and legal identifiers."""
import re
from .preprocessing import normalize_text

TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['/-][^\W_]+)*", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(normalize_text(text))
