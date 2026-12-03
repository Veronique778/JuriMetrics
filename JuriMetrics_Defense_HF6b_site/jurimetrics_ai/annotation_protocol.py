"""Independent, evidence-bound legal annotation consensus (standard library only).

Never turns an automated similarity hint into a human label. For disputed pairs,
requires an explicit independent adjudicator decision bound to the same evidence.
"""
from collections import Counter

VALID = {'similar': 1, 'different': 0}


def resolve_votes(votes, *, left_digest, right_digest, adjudication=None):
    """Resolve votes without consulting case outcome or model prediction.

    votes: iterable of dicts {reviewer_id, status, left_digest, right_digest}.
    adjudication: optional dict with same digests + reviewer_id + status and
       is_adjudicated=True. All voters and adjudicator must be distinct.
    """
    seen = set()
    valid = []
    stale = 0
    for item in votes:
        reviewer = item.get('reviewer_id')
        if reviewer is None or reviewer in seen:
            return {'state': 'invalid', 'label': None, 'votes': 0, 'stale': stale}
        seen.add(reviewer)
        if item.get('left_digest') != left_digest or item.get('right_digest') != right_digest:
            stale += 1
            continue
        if item.get('status') in VALID:
            valid.append((reviewer, VALID[item['status']]))
    result = {'state': 'need_two', 'label': None, 'votes': len(valid), 'stale': stale}
    if len(valid) < 2:
        return result
    labels = {label for _, label in valid}
    if len(labels) == 1:
        return {**result, 'state': 'agreed', 'label': next(iter(labels))}
    result['state'] = 'disputed'
    if not adjudication or not adjudication.get('is_adjudicated'):
        return result
    if (adjudication.get('reviewer_id') in seen or
        adjudication.get('reviewer_id') is None or
        adjudication.get('left_digest') != left_digest or
        adjudication.get('right_digest') != right_digest or
        adjudication.get('status') not in VALID):
        return result
    return {**result, 'state': 'adjudicated', 'label': VALID[adjudication['status']]}


def agreement_summary(pairs):
    """Agreement across exactly two current independent binary labels per pair.

    Excludes disputed multi-rater cases and unknown/stale votes. Kappa withheld
    with fewer than 10 qualifying pairs or zero chance-adjusted denominator.
    """
    data = [tuple(x) for x in pairs if len(x) == 2 and set(x) <= {0, 1}]
    n = len(data)
    agreeing = sum(a == b for a, b in data)
    result = {'pairs': n, 'agreement': round(agreeing / n, 4) if n else None,
              'kappa': None, 'caution': 'Потрібно не менше 10 незалежно розмічених пар.'}
    if n < 10:
        return result
    first = Counter(a for a, _ in data)
    second = Counter(b for _, b in data)
    expected = (first[0] * second[0] + first[1] * second[1]) / (n * n)
    if expected >= 1:
        result['caution'] = 'Неможливо обчислити kappa: немає варіативності міток.'
        return result
    result['kappa'] = round((agreeing / n - expected) / (1 - expected), 4)
    result['caution'] = 'Описує узгодженість рецензентів, а не юридичну істинність.'
    return result
