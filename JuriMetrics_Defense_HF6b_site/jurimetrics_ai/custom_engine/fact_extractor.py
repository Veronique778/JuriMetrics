"""Transparent, rule-based facts with original-text evidence; this is not a trained NER model."""
import re
from .preprocessing import MAX_TEXT

# First alternative in each entry supplies explicit negation; matched spans remain original.
RULES = {
    "refusal_examination": (r"не\s+відмов\w*\s+(?:від\s+)?(?:проход\w*\s+)?огляд\w*", r"відмов\w*(?:\s+\w+){0,5}\s+огляд\w*"),
    "court_absence": (r"(?<!не\s)з['’ʼ]явив\w*\s+(?:до|у|в)\s+суд\w*", r"не\s+з['’ʼ]явив\w*\s+(?:до|у|в)\s+суд\w*"),
    "protocol": (r"(?:не\s+склад\w*|відсутн\w*)\s+протокол\w*|протокол\w*\s+(?:не\s+склад\w*|відсутн\w*|немає)", r"(?:скла\w*\s+протокол\w*|протокол\w*\s+склад\w*)"),
    "video": (r"(?:відсутн\w*|немає|не\s+надан\w*)\s+відео\w*|відео\w*\s+(?:відсутн\w*|немає|не\s+надан\w*)", r"відеозапис\w*|відеодоказ\w*"),
    "accident": (r"(?:ДТП|зіткнення)\s+не\s+(?:було|сталося)|не\s+(?:було|сталося)\s+(?:ДТП|зіткнен\w*)", r"\bДТП\b|зіткнен\w*"),
    "fraud": (r"не\s+(?:було|виявлено|встановлено|вчинено)\s+шахрайств\w*", r"шахрайств\w*"),
    "theft": (r"не\s+(?:було|виявлено|встановлено|вчинено)\s+крадіжк\w*", r"крадіжк\w*|викрав\w*"),
    "driver": (r"не\s+був\s+водієм", r"воді[йяє]\w*"),
    "police": (r"поліцейськ\w*\s+не\s+був\w*", r"поліцейськ\w*|працівник\w*\s+поліці\w*"),
}

def extract_facts(text, corrections=None):
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError("Invalid fact text")
    result = {}
    for key, (negative, positive) in RULES.items():
        absent = list(re.finditer(negative, text, re.I))
        present = [m for m in re.finditer(positive, text, re.I)
                   if not any(m.start() < n.end() and m.end() > n.start() for n in absent)]
        # A nearby explicit negation invalidates an otherwise positive phrase.
        present = [m for m in present if not re.search(r"\b(?:не|немає|без)\s*$", text[max(0,m.start()-10):m.start()], re.I)]
        state = 'contradictory' if absent and present else 'present' if present else 'absent' if absent else 'unknown'
        matches = sorted([(m, False) for m in absent] + [(m, True) for m in present], key=lambda item:item[0].start())
        result[key] = {'state': state, 'value': True if state == 'present' else False if state == 'absent' else None,
                       'method': 'rule', 'evidence': [{'text':m.group(0),'start':m.start(),'end':m.end(),'value':value} for m,value in matches]}
    articles = [{'text':m.group(0),'start':m.start(),'end':m.end()} for m in re.finditer(r"\bст(?:атт(?:я|і|ею))?\.?\s*\d{1,4}(?:[-–]\d+)?", text, re.I)]
    result['article_mention'] = {'state': 'present' if articles else 'unknown', 'value': None, 'evidence': articles,
                                 'method': 'explicit_mention_only', 'verified_legal_classification': False}
    for key, value in (corrections or {}).items():
        if key not in RULES or value is not None and type(value) is not bool:
            raise ValueError("Corrections require a known fact key and boolean/null value")
        result[key] = {'state':'manual' if value is not None else 'unknown', 'value':value, 'method':'manual',
                       'evidence':[], 'original':result[key]}
    return result


def pair_fact_features(left, right):
    a, b = extract_facts(left), extract_facts(right)
    known = [k for k in RULES if a[k]['value'] is not None and b[k]['value'] is not None]
    if not known:
        return [0., 0., 0.]
    agreement = sum(a[k]['value'] == b[k]['value'] for k in known) / len(known)
    return [agreement, 1. - agreement, len(known)/len(RULES)]
