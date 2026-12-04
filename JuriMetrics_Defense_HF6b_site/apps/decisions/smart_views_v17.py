"""One local search workflow over actual imported documents, with honest scope."""
import re
import os
from urllib.parse import urlencode
from django.conf import settings
from django.core.paginator import Page, Paginator
from django.db.models import Q
from django.http import QueryDict
from django.shortcuts import render
from django.views.decorators.http import require_GET
from decisions.forms import DecisionSearchForm
from decisions.models import CourtDecision
from decisions.preliminary_search import normalized_article
from decisions.natural_language import interpret_search_query
from decisions.smart_search_v17 import rank_records, concepts, LABELS, factual_text
from decisions.smart_ml_v17 import rank_hybrid, default_model_dir
from decisions.search_features import matches_features, query_facts
try:  # V24.1: у production-збірці демо-модуля немає
    from decisions.demo_v17 import DEMO_CASES
except ImportError:
    DEMO_CASES = ()
from legal_ai.models import LegalRecord
from workspace.services import capture_activity, owned_restore
from workspace.guest_history_v17 import record_guest_search, KEY as GUEST_KEY

MAX_SCAN = 3000
PAGE_SIZE = 25


def _filtered_queryset(data):
    queryset = CourtDecision.objects.select_related('source').exclude(source__is_synthetic=True)
    for field, model_field in (('article', 'article'), ('article_part', 'article_part')):
        if data.get(field):
            number = normalized_article(data[field])
            if number:
                number_pattern = re.escape(number).replace(r'\-', r'\s*[-–—]\s*')
                queryset = queryset.filter(**{model_field + '__iregex': rf'(?<![\d–—-]){number_pattern}(?![\d–—-])'})
    if data.get('case_number'):
        queryset = queryset.filter(case_number__iexact=data['case_number'].strip())
    for field, model_field in (('court', 'court_name'), ('judge', 'judge_name'), ('category', 'category'), ('outcome', 'outcome')):
        if data.get(field):
            # SQLite's LIKE is not Unicode case-insensitive; Django's regex is.
            queryset = queryset.filter(**{model_field + '__iregex': re.escape(data[field])})
    if data.get('verification') == 'verified':
        queryset = queryset.filter(verification_status='verified')
    if data.get('date_from'):
        queryset = queryset.filter(decision_date__gte=data['date_from'])
    if data.get('date_to'):
        queryset = queryset.filter(decision_date__lte=data['date_to'])
    ordering = {'oldest': ('decision_date', 'pk'), 'case_number': ('case_number', 'pk')}.get(data.get('sort'), ('-decision_date', 'pk'))
    return queryset.order_by(*ordering)


def _preliminary_queryset(data):
    qs = LegalRecord.objects.order_by('case_id')
    for form_field, model_field in (('article', 'article'), ('article_part', 'part'), ('court', 'court'), ('case_number', 'case_number')):
        value = data.get(form_field)
        if value:
            qs = qs.filter(**{model_field + '__iregex': re.escape(str(value))})
    if data.get('date_from'):
        qs = qs.filter(decision_date__gte=data['date_from'])
    if data.get('date_to'):
        qs = qs.filter(decision_date__lte=data['date_to'])
    # The annotation schema lacks these fields. Never present unrelated cards as
    # satisfying an explicit filter that cannot be evaluated.
    if any(data.get(key) for key in ('judge', 'category', 'outcome', 'verification')):
        return qs.none()
    return qs


@require_GET
def search_v17(request):
    params = request.GET
    if params.get('restore'):
        params = QueryDict(mutable=True)
        params.update(owned_restore(request, 'search'))
    form = DecisionSearchForm(params if params else None)
    valid = form.is_valid() if params else True
    data = form.cleaned_data if params and valid else {}
    q = data.get('q', '').strip()
    interpretation = interpret_search_query(q)
    # Only explicitly written legal references become filters; events never infer law.
    if interpretation.article and not data.get('article'):
        data['article'] = interpretation.article
    if interpretation.article_part and not data.get('article_part'):
        data['article_part'] = interpretation.article_part
    event = data.get('event', '')
    mode = data.get('mode') or 'description'
    demo = params.get('demo') == '1'
    has_filters = bool(q or any(data.get(key) for key in ('event', 'article', 'article_part', 'case_number', 'court', 'judge', 'category', 'outcome', 'date_from', 'date_to', 'evidence_type', 'procedural', 'review_refusal', 'verification')))
    hits, prelim, demo_hits = [], [], []
    latest = None
    count = scan_count = 0
    scan_limited = False
    ai_engine = 'Локальний baseline; нейромережа ще не активована'
    if valid:
        queryset = _filtered_queryset(data)
        count = queryset.count()
        if has_filters:
            exact = queryset.filter(Q(case_number__iexact=q) | Q(source_identifier=q)) if q else queryset.none()
            if q and exact.exists():
                # Identifier lookup runs against the complete filtered database,
                # before the bounded natural-text scan. Old records remain reachable.
                candidates = list(exact[:MAX_SCAN + 1])
            elif q or event or any(data.get(k) for k in ('evidence_type', 'procedural', 'review_refusal')):
                candidates = list(queryset.exclude(circumstances='', full_text='')[:MAX_SCAN + 1])
            else:
                candidates = list(queryset[:MAX_SCAN + 1])
            scan_limited = len(candidates) > MAX_SCAN
            records = [record for record in candidates[:MAX_SCAN] if matches_features(record, data)]
            scan_count = min(len(candidates), MAX_SCAN)
            # A task description without any case facts is not a request for the
            # entire unfiltered corpus.
            task_only = bool(q and interpretation.task and not interpretation.concepts and not interpretation.article)
            if interpretation.article and q:
                primary_events = set(concepts(q)) & {'refusal', 'collision', 'fraud', 'theft', 'bribery', 'drugs'}
                if primary_events:
                    records = [record for record in records if primary_events & set(concepts(factual_text(record)))]
            if not task_only:
                hits, ai_engine = rank_hybrid(q, records, article=data.get('article', ''), limit=MAX_SCAN, event=event, model_dir=default_model_dir())
            preliminary_records = list(_preliminary_queryset(data)[:1001])
            preliminary_records = [record for record in preliminary_records[:1000] if matches_features(record, data)]
            prelim = rank_records(q, preliminary_records, article=data.get('article', ''), max_results=15, event=event) if (q or event) and not task_only else []
        else:
            latest = queryset[:MAX_SCAN]
            scan_count = min(count, MAX_SCAN)
            scan_limited = count > MAX_SCAN
        if demo:
            # Keep the same explainable ranking pipeline in the demo that the
            # production search uses. Synthetic cases are only ranking fixtures;
            # they never enter the real-corpus queryset above.
            demo_hits, demo_engine = rank_hybrid(
                q, DEMO_CASES, article=data.get('article', ''), event=event,
                limit=15, model_dir=None,
            )
            if q or event:
                ai_engine = demo_engine
        if has_filters:
            if request.user.is_authenticated:
                capture_activity(request, 'search', params, result_count=len(hits) + len(prelim))
            else:
                record_guest_search(request, params)
    model_status = {'ready': False, 'reason': 'Перевірений навчений checkpoint відсутній; працює baseline.'}
    try:
        from jurimetrics_ai.custom_engine.inference import engine_status
        model_status = engine_status(default_model_dir())
    except ImportError:
        pass
    if latest is None:
        hit_page = Paginator(hits, PAGE_SIZE).get_page(params.get('page'))
        record_page = Paginator([hit.record for hit in hits], PAGE_SIZE).get_page(hit_page.number)
        result_count = len(hits)
    else:
        # Without a query, rank_records keeps the database order and assigns zero scores.
        # Read and annotate only the recent decisions displayed on the requested page.
        record_page = Paginator(latest, PAGE_SIZE).get_page(params.get('page'))
        hits = rank_records('', record_page.object_list, max_results=PAGE_SIZE)
        hit_page = Page(hits, record_page.number, record_page.paginator)
        result_count = scan_count
    for hit in hits:
        hit.record.query_relevance = hit.score
    saved_params = params.copy()
    saved_params.pop('page', None)
    response = render(request, 'decisions/search_v17.html', {
        'form': form, 'event': event, 'demo': demo, 'mode': mode, 'q': q, 'valid': valid, 'ai_engine': ai_engine,
        'model_status': model_status, 'extracted_facts': query_facts(q, data) if q else {},
        'has_filters': has_filters, 'hits': list(hit_page), 'preliminary_hits': prelim, 'demo_hits': demo_hits,
        'query_concepts': tuple(LABELS.get(key, key) for key in concepts(q)), 'interpretation': interpretation,
        'count_db': count, 'scan_count': scan_count, 'result_count': result_count, 'count_ranked': result_count,
        'page_obj': record_page, 'hit_page': hit_page, 'query_string': saved_params.urlencode(), 'scanned_limited': scan_limited,
        'preliminary_meta': {'matched_total': len(prelim), 'scanned_total': min(LegalRecord.objects.count(), 1000)},
        'count_primary': CourtDecision.objects.exclude(source__is_synthetic=True).count(),
        'count_preliminary': LegalRecord.objects.count(),
        'ai_assist_enabled': bool(os.environ.get('OPENAI_API_KEY', '').strip()),
        'guest_history': request.session.get(GUEST_KEY, []) if not request.user.is_authenticated else [],
    })
    response['Cache-Control'] = 'private, no-store'
    return response
