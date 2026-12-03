"""Read-only candidate discovery over LegalRecord.

Records remain in the unverified annotation workspace, never silently promoted to
CourtDecision. All scores are lexical *counts*, not legal similarity probabilities.
This module is intentionally Django-independent for deterministic offline tests.
"""
from dataclasses import dataclass
from datetime import date
import re

from decisions.natural_language import interpret_search_query
from decisions.normalization import normalize_search_text

MAX_SCAN = 1200
MAX_RESULTS = 100

# Typical outcome phrases must not be decisive evidence of comparable facts.
OUTCOME_PHRASES = re.compile(
    r"\b(?:штраф\w*|позбавлен\w*\s+прав\w*|суд\s+постановив|"
    r"провадження\s+закрит\w*|визнан\w*\s+винн\w*|"
    r"стягнення\s+накладен\w*)\b", re.IGNORECASE
)
SKIP_TOKENS = frozenset({
    'водія','водій','автомобіля','року','годині','працівниками','поліції',
    'судова','судової','рішення','справи','справа','після','перед','через',
    'пройти','стан','щодо','було','встановлено','його','була','були','який',
    'якої','якому','також','однак','відповідно','згідно','судами',
    'пояснив','відмову','правила','дорожнього','руху','водієві','визначення',
    'повідомив','особа','особи','був','вона','вони','транспортним',
    'засобом','україни','купап','статті','частини','2025','2026',
})

@dataclass(frozen=True)
class PreliminaryHit:
    record: object
    matched_signals: tuple[str, ...]
    lexical_points: int
    excerpt: str


def _get(record, name, default=''):
    return record.get(name, default) if isinstance(record, dict) else getattr(record, name, default)


def normalized_article(value):
    """Treat 'ст. 130', '130 КУпАП' and '130' as the same *numeric hint*."""
    # Preserve hyphenated article numbers (286-1 differs from 286).
    import unicodedata
    text = unicodedata.normalize('NFKC', str(value or '')).casefold().replace('–', '-').replace('—', '-')
    found = re.search(r'\b(?:ст\.?|статт\w*)\s*(\d{1,4}(?:\s*-\s*\d{1,2})?)', text)
    if not found:
        found = re.search(r'(?<!\d)(\d{1,4}(?:\s*-\s*\d{1,2})?)(?!\d)', text)
    return re.sub(r'\s+', '', found.group(1)) if found else normalize_search_text(text)


def article_matches(value, sought):
    """Структурований збіг норми (v20.2, BUG-02).

    ст. 130 КК ≠ ст. 130 КУпАП; ч. 1 ≠ ч. 2; 130 ≠ 130-1 ≠ 1130. Невідомий кодекс/частина в записі
    не вважається розбіжністю (рівень визначеності показує інтерфейс через ``norms.match_norm``).
    """
    if not sought or not str(sought).strip():
        return True
    try:
        from jurimetrics_ai.autonomous_engine.norms import match_norm, parse_norm
    except ImportError:  # pragma: no cover — автономний режим без пакета jurimetrics_ai
        actual = normalized_article(value)
        expected = normalized_article(sought)
        if not actual or not expected:
            return False
        if expected.isdigit() or re.fullmatch(r'\d+-\d+', expected):
            return actual == expected
        return expected in actual
    wanted = parse_norm(sought)
    if wanted.empty:
        expected = normalize_search_text(sought)
        return bool(expected) and expected in normalize_search_text(value)
    return match_norm(parse_norm(value), wanted).ok


def _facts_only(record):
    facts = _get(record, 'facts') or _get(record, 'text') or ''
    procedure = _get(record, 'procedure') or ''
    combined = (facts + ' ' + procedure)[:16000]
    combined = OUTCOME_PHRASES.sub(' ', combined)
    return normalize_search_text(combined)


def _snippet(record):
    snippet = (_get(record, 'facts') or _get(record, 'text') or '').strip()
    # Showing text verbatim is permissible in escaped Django templates; never call it verified.
    return (snippet[:255] + '…') if len(snippet) > 255 else snippet


def rank_preliminary(records, filters, *, limit=MAX_RESULTS):
    """Return candidate hits and an explanation of scan limitations.

    Filters mimic Django's cleaned_data dictionary. Only dates, article/part,
    court and case IDs are meaningful for preliminary records. A judge filter
    excludes all records because the preliminary schema has no verified judge.
    """
    query = (filters.get('q') or '').strip()
    interpreted = interpret_search_query(query) if query else None
    chosen_article = filters.get('article') or (interpreted.article if interpreted else '')
    chosen_part = filters.get('article_part') or (interpreted.article_part if interpreted else '')
    concepts = interpreted.concepts[:24] if interpreted else ()
    date_from = filters.get('date_from')
    date_to = filters.get('date_to')
    sorted_hits = []
    scanned = 0
    for record in records:
        scanned += 1
        if scanned > MAX_SCAN:
            break
        if not article_matches(_get(record,'article'),chosen_article):
            continue
        if chosen_part and normalize_search_text(_get(record,'part')) != normalize_search_text(chosen_part):
            continue
        day = _get(record,'decision_date') or _get(record,'date')
        if day and isinstance(day, str):
            try: day = date.fromisoformat(day)
            except ValueError: day = None
        if date_from and (not day or day < date_from): continue
        if date_to and (not day or day > date_to): continue
        number = _get(record,'case_number') or ''
        record_id = _get(record,'case_id') or ''
        sought_number = normalize_search_text(filters.get('case_number') or '')
        if sought_number and sought_number not in normalize_search_text(number+' '+str(record_id)):
            continue
        court = normalize_search_text(_get(record,'court'))
        if filters.get('court') and normalize_search_text(filters['court']) not in court:
            continue
        if filters.get('judge'):
            # No judge column exists in LegalRecord. Never fabricate a match.
            continue
        if filters.get('category'):
            continue
        outcome = normalize_search_text(_get(record,'outcome'))
        if filters.get('outcome') and normalize_search_text(filters['outcome']) not in outcome:
            continue
        searchable = _facts_only(record)
        matches = []
        for choices in concepts:
            for alternative in choices:
                term = normalize_search_text(alternative)
                if term and term not in SKIP_TOKENS and term in searchable:
                    matches.append(term)
                    break
        # Only return textual candidates with at least one factual lexical match.
        if query and concepts and not matches:
            continue
        # Search with a legal article alone must not accidentally claim text similarity.
        points = len(matches)
        if query and not concepts and not (chosen_article or chosen_part):
            continue
        sorted_hits.append(PreliminaryHit(record, tuple(matches[:6]), points, _snippet(record)))
    sorted_hits.sort(key=lambda hit: (-hit.lexical_points, str(_get(hit.record,'case_id'))))
    return sorted_hits[:limit], {'scanned': min(scanned,MAX_SCAN), 'truncated_scan': scanned > MAX_SCAN,
                                  'limited_results': len(sorted_hits) > limit,
                                  'matched_total': len(sorted_hits)}
