"""Deterministic Ukrainian normalization; evidence spans use the original text."""
import re
import unicodedata

MAX_TEXT = 80_000

def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Text must be a string")
    if len(text) > MAX_TEXT:
        raise ValueError(f"Text exceeds {MAX_TEXT} characters")
    text = unicodedata.normalize("NFC", text).casefold()
    text = text.translate(str.maketrans({"’": "'", "ʼ": "'", "`": "'", "\x00": " "}))
    return re.sub(r"\s+", " ", text).strip()
