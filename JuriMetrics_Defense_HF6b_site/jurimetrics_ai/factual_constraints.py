"""Conservative factual polarities for retrieval and neural comparison.

Unknown, denied and proven are different states. Pattern coverage is deliberately
limited; this is *not* an automated evidentiary finding.
"""
from __future__ import annotations
import re
import unicodedata


def canonical_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).casefold()
    s = s.replace("’", "'").replace("ʼ", "'").replace("ё", "е")
    return " ".join(s.split())


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I | re.UNICODE) is not None


def evidence_flags(text: str) -> dict[str, str]:
    """Emit only comparatively explicit polarities; ambiguous claims stay unknown.

    A simple negation in a judicial allegation is not itself a verified fact.
    Flag states are *text signals*, not assertions about what actually occurred.
    """
    t = canonical_text(text)
    flags: dict[str, str] = {}

    collision_denied = _has(
        r"\b(?:не\s+(?:збив\w*|збил\w*|сбил\w*|наїха\w*|наеха\w*|зачеп\w*|зацеп\w*)|"
        r"(?:наїзд|наезд|зіткнення|столкновение)\s+не\s+(?:підтверджен\w*|доведен\w*|подтвержден\w*))\b", t)
    collision_reported = _has(
        r"\b(?:збив\w*|збил\w*|сбил\w*|наїзд\w*|наезд\w*|наїха\w*|наеха\w*|зачеп\w*|зацеп\w*)\b",t)
    if collision_denied:
        flags['collision']='denied'
    elif collision_reported:
        flags['collision']='reported'

    # For direct negations, check the entire phrase before individual tokens:
    # "не загинула" must be survived, while "не вижила" must be fatal.
    no_fatal_finding = _has(
        r"\b(?:смерт\w*|загибел\w*|летальн\w*)\s+не\s+(?:встановлен\w*|доведен\w*|подтвержден\w*)", t)
    negated_death = _has(r"\bне\s+(?:загин\w*|помер\w*|погиб\w*)", t)
    negated_survival = _has(r"\bне\s+(?:вижил\w*|выжил\w*)", t)
    survived_positive = _has(r"\b(?:вижил\w*|выжил\w*|жива|живий|живим|залишил\w*\s+жив\w*)\b",t)
    fatal_positive = _has(r"\b(?:загин\w*|помер\w*|погиб\w*|"
        r"смертельн\w*\s+(?:наслід\w*|исход\w*))\b",t)
    if not no_fatal_finding:
        if negated_survival and not negated_death:
            flags['fatality']='fatal'
        elif negated_death and not negated_survival:
            flags['fatality']='survived'
        elif survived_positive and not fatal_positive:
            flags['fatality']='survived'
        elif fatal_positive and not survived_positive:
            flags['fatality']='fatal'

    not_established = _has(
        r"\b(?:сп['’\s-]*янін\w*|опьянен\w*|алкогол\w*)\s+не\s+(?:встановлен\w*|підтверджен\w*|доведен\w*|установлен\w*|подтвержден\w*)", t) or _has(
        r"\bне\s+(?:встановлен\w*|підтверджен\w*|доведен\w*)\s+(?:стан\w*\s+)?(?:алкогол\w*|сп['’\s-]*янін\w*)",t)
    # A phrase such as "не перебувала у стані сп'яніння" may be a denial
    # or an unconfirmed procedural statement, not a proven sober state.
    denied_intoxication_state = _has(
        r"\bне\s+(?:перебува\w*|знаходи\w*|находи\w*)\s+(?:в|у)\s+"
        r"(?:стані|состоянии)\s+(?:алкогольн\w*\s+)?(?:сп['’\s-]*янін\w*|опьянен\w*)",t)
    explicitly_not_sober = _has(r"\bне\s+(?:був|була|был|была)?\s*(?:тверез\w*|трезв\w*)",t)
    explicitly_not_drunk = _has(r"\bне\s+(?:був|була|был|была)?\s*(?:нетверез\w*|нетрезв\w*|п['’]ян\w*|пьян\w*)",t)
    sober_positive = _has(r"\b(?:тверез\w*|трезв\w*)\b",t)
    intoxicated_positive = _has(r"\b(?:нетверез\w*|нетрезв\w*|п['’]ян\w*|пьян\w*)\b",t) or _has(
        r"\b(?:у\s+стані|в\s+стані|в\s+состоянии)\s+(?:алкогол\w*\s+)?(?:сп['’\s-]*янін\w*|опьянен\w*)",t)
    if denied_intoxication_state and not not_established:
        flags['intoxication']='denied'  # disputed statement, NEVER proven sober
    elif not not_established:
        if explicitly_not_drunk and not explicitly_not_sober: flags['intoxication']='sober'
        elif explicitly_not_sober and not explicitly_not_drunk: flags['intoxication']='reported'
        elif sober_positive and not intoxicated_positive: flags['intoxication']='sober'
        elif intoxicated_positive and not sober_positive: flags['intoxication']='reported'
    return flags


def possible_fact_conflicts(left: str, right: str) -> list[str]:
    a, b = evidence_flags(left), evidence_flags(right)
    conflicts = {
        'collision': {('denied', 'reported'), ('reported', 'denied')},
        'fatality': {('survived', 'fatal'), ('fatal', 'survived')},
        'intoxication': {('sober', 'reported'), ('reported', 'sober'),
                         ('denied', 'reported'), ('reported', 'denied')},
    }
    labels = {
        'collision': 'наїзд зазначений в одному описі та заперечений в іншому',
        'fatality': 'несумісний опис смертельного наслідку',
        'intoxication': 'суперечливі відомості про сп’яніння',
    }
    return [labels[k] for k, allowed in conflicts.items() if (a.get(k), b.get(k)) in allowed]
