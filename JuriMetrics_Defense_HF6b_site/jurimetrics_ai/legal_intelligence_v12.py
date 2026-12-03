"""JuriMetrics v12: conservative, auditable text *signals*, NOT legal findings.

Pure Python, deterministic and offline. Extracted signals are unverified hypotheses:
anything important still requires expert confirmation against full court text.
"""
from __future__ import annotations

import re
from jurimetrics_ai.factual_constraints import canonical_text, evidence_flags, possible_fact_conflicts

VERSION = "12.0.0"
MAX_TEXT_LENGTH = 30_000

# Keys represent text cues, not legal article qualification.
SIGNALS = {
    "crosswalk": ("Пішохідний перехід", r"\b(?:пішохідн\w*\s+переход\w*|пешеходн\w*\s+переход\w*|зебр\w*)\b"),
    "pedestrian": ("Пішохід", r"\b(?:пішохід\w*|пішоход\w*|пешеход\w*|перехож\w*)\b"),
    "speeding": ("Перевищення швидкості", r"\b(?:перевищ\w*\s+швидк\w*|превыш\w*\s+скорост\w*|гнал\w*\s+(?:на\s+)?\w*|занадто\s+швидк\w*)\b"),
    "video": ("Згадується відеозапис", r"\b(?:відео\w*|видео\w*|камер\w*|відеореєстратор\w*)\b"),
    "refused_exam": ("Згадка про відмову від огляду", r"\b(?:відмов\w*|отказ\w*)\s+(?:\w+\s+){0,6}?(?:огляд\w*|освідч\w*|освидетельств\w*|алкотест\w*)\b"),
    "severe_injury": ("Згадка про тяжкі ушкодження", r"\b(?:тяжк\w*|тяжел\w*)\s+(?:тілесн\w*\s+|телесн\w*\s+)?(?:ушкоджен\w*|поврежден\w*)\b"),
}

SANCTION = re.compile(
    r"\b(?:суд\s+)?(?:дав\w*|дали|дала|признач\w*|назнач\w*|засуд\w*|"
    r"отрим\w*|получ\w*|дали\s+(?:йому|їй|ему|ей)|дали\s+строк)"
    r"(?:\s+\w+){0,7}?\s+(\d{1,2}|один|одна|два|дві|три|трьох|чотири|п.?ять|п'ять|шість|сім|вісім|дев'ять|десять)"
    r"\s+(рок\w*|рік|лет|год\w*)\b",
    re.I,
)
WORDS_TO_YEARS = {"один": 1,"одна":1,"два":2,"дві":2,"три":3,"трьох":3,"чотири":4,"п'ять":5,"пять":5,"шість":6,"сім":7,"вісім":8,"дев'ять":9,"десять":10}


def _excerpt(text: str, match: re.Match, radius: int = 65) -> str:
    left = max(0, match.start() - radius)
    right = min(len(text), match.end() + radius)
    return ("…" if left else "") + text[left:right].strip() + ("…" if right < len(text) else "")


def extract(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError("Очікується текстове поле.")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError("Надто довгий текст для одного запиту (ліміт 30 000 символів).")
    normalized = canonical_text(text)
    flags = evidence_flags(normalized)
    hits = []
    for key, (label, pattern) in SIGNALS.items():
        match = re.search(pattern, normalized, re.I | re.UNICODE)
        if match:
            # Mention, not proven occurrence; negated cues require independent review.
            preceding = normalized[max(0, match.start()-25):match.start()]
            uncertainty = bool(re.search(r"(?:не|нібито|якобы|якоби)\s*$", preceding))
            hits.append({"key": key, "label": label, "evidence": _excerpt(normalized, match), "status": "needs_review" if uncertainty else "mentioned"})

    sanction = None
    match = SANCTION.search(normalized)
    if match:
        preceding = normalized[max(0, match.start()-45):match.start()]
        negated = bool(re.search(r"\b(?:не|ані|ні|ніколи)\s+(?:\w+\s+){0,2}$", preceding))
        hypothetical = bool(re.search(r"\b(?:може|міг|могли|просил\w*|прохав|потрібно)\s+(?:\w+\s+){0,2}$", preceding))
        word = match.group(1)
        years = int(word) if word.isdecimal() else WORDS_TO_YEARS.get(word)
        if years and not (negated or hypothetical):
            sanction = {"years": years, "unit": "years", "evidence": _excerpt(normalized, match),
                        "status": "text_mention_not_verified"}

    issues = ["Витягнуті ознаки — лише текстові сигнали, а не доведені факти або юридична кваліфікація."]
    if not flags and not hits:
        issues.append("Юридично значущих ознак для автоматичного зіставлення не виявлено.")
    if "intoxication" not in flags and re.search(r"сп['’\s-]*янін|опьянен",normalized):
        issues.append("Сп’яніння згадане, але його стан не підтверджується формулюванням.")
    if re.search(r"\b(?:стверджува\w*|заперечува\w*|нібито|якобы|за\s+словами)\b", normalized):
        issues.append("У тексті є спірні твердження сторін; автоматична оцінка доказовості неможлива.")
    if len(text.strip()) < 50:
        issues.append("Короткий опис: недостатньо контексту для надійного зіставлення.")
    return {"version": VERSION, "signal_flags": flags, "mentions": hits,
            "sentencing_mention": sanction, "warnings": issues, "text_length": len(text)}


def compare(left: str, right: str) -> dict:
    a, b = extract(left), extract(right)
    disagreements = possible_fact_conflicts(left, right)
    keys = sorted(set(a["signal_flags"]) | set(b["signal_flags"]))
    shared = {key: a["signal_flags"][key] for key in keys
              if key in a["signal_flags"] and key in b["signal_flags"]
              and a["signal_flags"][key] == b["signal_flags"][key]}
    only_left = {key: a["signal_flags"][key] for key in keys if key not in b["signal_flags"]}
    only_right = {key: b["signal_flags"][key] for key in keys if key not in a["signal_flags"]}
    # Never give a probability of legal comparability for an unreviewed pair.
    return {"left": a, "right": b, "common_text_signals": shared,
            "left_only": only_left, "right_only": only_right,
            "conflicts": disagreements, "decision": "manual_legal_review_required",
            "comment": "Порівняння текстових ознак, не висновок про тотожність справ."}
