"""Aggregate data quality diagnostics — no raw decision text exported."""
from django.db.models import Count
from legal_ai.models import LegalPair, LegalRecord

def corpus_quality():
    """Aggregates and bounded record list; no source texts sent to UI by this function."""
    qs = LegalRecord.objects.all()
    total = qs.count()
    fields = ('source_verified', 'full_text_verified', 'facts_verified')
    confirmed = {field: qs.filter(**{field: True}).count() for field in fields}
    missing = {name: qs.filter(**{f'{name}__exact': ''}).count() for name in
               ('case_number','statute','article','part','law_version','court','stage','facts','text')}
    missing['decision_date'] = qs.filter(decision_date__isnull=True).count()
    missing['verification_note'] = qs.filter(verification_note='').count()
    missing['case_group'] = qs.filter(case_group='').count()
    stages = list(qs.exclude(stage='').values('stage').annotate(n=Count('case_id')).order_by('-n')[:10])
    articles = list(qs.exclude(article='').values('article').annotate(n=Count('case_id')).order_by('-n')[:10])
    labels = dict(LegalPair.objects.values_list('status').annotate(n=Count('pk')))
    gaps = [{'name': name, 'count': number, 'complete': total-number}
            for name, number in sorted(missing.items(), key=lambda x: (-x[1], x[0]))]
    return {'total': total, 'confirmed': confirmed, 'missing': gaps,
            'stages': stages, 'articles': articles, 'labels': labels}
