"""Statistical comparison sample guard, independent of Django internals.

This prevents broken Java inputs and synthetic + real contamination.
It never infers that a locally flagged 'verified' decision is authentic.
"""
from __future__ import annotations


def validate_java_sample(decisions):
    """Return user-facing error string, or empty string when structurally analyzable."""
    if len(decisions) < 2:
        return 'Для порівняння потрібно щонайменше два рішення.'
    synthetic = [bool(getattr(getattr(d, 'source', None), 'is_synthetic', False)) for d in decisions]
    if any(synthetic) and not all(synthetic):
        return 'Не можна порівнювати вигадані та реальні рішення в одному статистичному аналізі.'
    missing_features = [getattr(d, 'case_number', str(i)) for i, d in enumerate(decisions)
                        if not getattr(d, 'features', {})]
    if missing_features:
        return ('У частини відібраних рішень відсутні структуровані обставини (features). '
                'Java не може оцінювати фактичну схожість лише за полем тексту. '
                'Доповніть ознаки або скористайтеся попереднім пошуком. '
                'Приклади без ознак: ' + ', '.join(map(str, missing_features[:3])) + '.')
    if not any(str(getattr(d, 'outcome', '')).strip() for d in decisions):
        return 'Для аналізу розбіжностей потрібні хоча б деякі заповнені результати суду.'
    return ''
