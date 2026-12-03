"""Read-only Django adapter for document-verification triage (no vote disclosure)."""
from jurimetrics_ai.quality_v10_2 import build_review_plan
from .models import LegalPair, LegalRecord


def quality_report(*, limit=25):
    records=[]
    for r in LegalRecord.objects.select_related('verified_by').order_by('case_id').iterator(chunk_size=500):
        records.append({'id':r.case_id,'gaps':r.training_gaps,'group':r.case_group,
                        'is_synthetic':r.is_synthetic})
    pairs=[]
    for p in LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes').order_by('pk'):
        # Counts only; individual votes and their rationales must remain blind.
        pairs.append({'id':str(p.pk),'left':p.left_id,'right':p.right_id,
                      'state':p.vote_summary['state'],'training_ready':p.training_ready})
    return build_review_plan(records,pairs,limit=limit)
