"""Evidence-backed filters for a query, never edits to the source judgment."""
import re
from decisions.smart_search_v17 import factual_text, concepts

PATTERNS = {
    'protocol': r'\bпротокол\w*',
    'video': r'\b(?:відео\w*|відеозапис\w*|камер\w*)',
    'witness': r'\b(?:свідок|свідк\w*)',
    'absence': r'\b(?:не\s+з[’\'ʼ]?яв\w*|неявк\w*)[^.!?]{0,50}\bсуд\w*',
    'hearing': r'\b(?:судов\w*\s+(?:засідан\w*|розгляд\w*))',
}
REFUSAL = re.compile(r'\b(?:відмов\w*)[^.!?]{0,85}\b(?:огляд\w*|обстеж\w*)', re.I)
NOT_REFUSAL = re.compile(r'\bне\s+(?:відмов\w*)[^.!?]{0,85}\b(?:огляд\w*|обстеж\w*)', re.I)


def refusal_state(text):
    # Negative statements must not become positive substring matches.
    absent = bool(NOT_REFUSAL.search(text))
    residual = NOT_REFUSAL.sub('', text)
    present = bool(REFUSAL.search(residual))
    if present and absent:
        return 'contradictory'
    return 'yes' if present else 'no' if absent else 'unknown'


def matches_features(record, data):
    body = factual_text(record)
    if not body and any(data.get(key) for key in ('evidence_type', 'procedural', 'review_refusal')):
        return False
    if data.get('event') and data['event'] not in concepts(body):
        return False
    if data.get('event') == 'refusal' and refusal_state(body) in ('no', 'contradictory'):
        return False
    for key in ('evidence_type', 'procedural'):
        selected = data.get(key)
        if selected and not re.search(PATTERNS[selected], body, re.I):
            return False
    correction = data.get('review_refusal')
    if correction and refusal_state(body) != correction:
        return False
    return True


def query_facts(text, data):
    """Include original evidence and clearly identified user corrections."""
    try:
        from jurimetrics_ai.custom_engine.fact_extractor import extract_facts
        corrections = {'refusal_examination': data['review_refusal'] == 'yes'} if data.get('review_refusal') else None
        result = extract_facts(text, corrections=corrections)
    except ImportError:
        result = {}
    return result
