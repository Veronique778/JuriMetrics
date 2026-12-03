"""Read-only diagnostics and append-only audit event creation."""

from django.utils import timezone
from legal_ai.models import LegalRecord, LegalPair
from legal_ai.services import latest_trained_model
from .models import AuditEvent


def record_event(*, user, action, target_type, target_id, summary=''):
    """Call inside same atomic transaction as the change; never store decision text."""
    if not user or not user.is_authenticated:
        raise ValueError('Audit actor must be authenticated')
    if action not in {'record_verified', 'record_draft_saved', 'pair_reviewed', 'pair_cleared', 'pair_vote_submitted'}:
        raise ValueError('Unexpected audit event')
    return AuditEvent.objects.create(actor=user, action=action, target_type=target_type,
                                     target_id=str(target_id)[:120], summary=summary[:200])


def system_snapshot():
    # Aggregate SQL counts instead of serializing potentially sensitive case texts.
    from decisions.models import CourtDecision
    from cases.models import CourtCase
    from sources.models import DataSource
    src_verified = LegalRecord.objects.filter(source_verified=True).count()
    full_verified = LegalRecord.objects.filter(full_text_verified=True).count()
    fact_verified = LegalRecord.objects.filter(facts_verified=True).count()
    # V7 counts use independent human review consensus, not legacy single-review status.
    reviewed = 0
    counts = {
        'decisions': CourtDecision.objects.count(), 'cases': CourtCase.objects.count(),
        'sources': DataSource.objects.count(), 'ai_records': LegalRecord.objects.count(),
        'ai_pairs': LegalPair.objects.count(), 'source_verified': src_verified,
        'full_text_verified': full_verified, 'facts_verified': fact_verified,
        'pairs_reviewed': reviewed, 'pairs_unreviewed': 0,
        'audit_events': AuditEvent.objects.count(),
    }
    # Pairs require joins and digest verification; count via current data, not a stale cached value.
    verified_records = {r.case_id for r in LegalRecord.objects.select_related('verified_by').all() if r.training_ready}
    counts['training_ready_cases'] = len(verified_records)
    ready_pairs = 0
    stale = 0
    agreed = 0
    for pair in LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes').all():
        result = pair.vote_summary
        if result['state'] in ('agreed','adjudicated'):
            agreed += 1
        if result['stale'] > 0 or (pair.label is not None and not pair.current_review):
            stale += 1
        if pair.training_label is not None and pair.left_id in verified_records and pair.right_id in verified_records:
            ready_pairs += 1
    counts['training_ready_pairs'] = ready_pairs
    counts['pairs_reviewed'] = agreed
    counts['pairs_unreviewed'] = max(0, counts['ai_pairs'] - agreed)
    counts['stale_labels'] = stale
    counts['two_reviewer_pairs'] = sum(p.vote_summary['state'] in ('agreed','disputed','adjudicated') for p in LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes'))
    model = latest_trained_model()
    model_present = bool(model)
    problems=[]
    if not counts['ai_records']:problems.append('Корпус ШІ порожній: виконайте seed_legal_ai.')
    if not counts['training_ready_cases']:problems.append('Немає документів із повними перевіреними даними.')
    if not ready_pairs:problems.append('Немає пар, придатних для навчання.')
    if stale:problems.append(f'Застарілих експертних міток: {stale}.')
    if not model_present:problems.append('Немає навченої на перевірених даних моделі.')
    return {'counts':counts, 'problems':problems, 'model_available':model_present,
            'generated_at': timezone.now(), 'model_path':str(model) if model else ''}
