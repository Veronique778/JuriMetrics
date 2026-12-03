"""Selected search results -> offline jurimetry -> private immutable evidence."""
from collections import Counter
from pathlib import Path
import re

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.http import HttpResponseBadRequest, JsonResponse
from django.db import transaction
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods

from decisions.models import CourtDecision
from decisions.preliminary_search import normalized_article
try:  # V24.1: у production-збірці демо-модуля немає
    from decisions.demo_v17 import DEMO_CASES
except ImportError:
    DEMO_CASES = ()
from analysis.models import QuickAnalysisRun
from analysis.quick_jurimetry_v17 import (
    VERSION, analyze_sample, restore_records, snapshot_digest, snapshot_records,
)
from workspace.services import capture_activity, owned_restore

CRITERIA_FIELDS = ('q', 'article', 'article_part', 'date_from', 'date_to', 'category', 'court', 'ranking_mode')


def _criteria(values, use_demo):
    return {**{key: str(values.get(key, '')).strip()[:2400 if key == 'q' else 200]
               for key in CRITERIA_FIELDS if values.get(key)},
            'requested_case_ids': list(values.getlist('case_ids')) if hasattr(values, 'getlist') else [],
            'demo': bool(use_demo), 'period_rule': 'calendar_year', 'minimum': 20}


@login_required
@require_http_methods(['GET'])
def quick_analysis_export(request, pk):
    run = get_object_or_404(QuickAnalysisRun, pk=pk, owner=request.user)
    return JsonResponse({'methodology_version': run.methodology_version,
                         'created_at': run.created_at.isoformat(),
                         'criteria': run.criteria, 'input_snapshot': run.input_snapshot,
                         'data_digest': run.data_digest, 'result': run.result},
                        json_dumps_params={'ensure_ascii': False},
                        headers={'Content-Disposition': f'attachment; filename="jurimetrics-analysis-{run.pk}.json"'})


@require_http_methods(['GET', 'POST'])
def quick_jurimetry(request):
    values = request.POST if request.method == 'POST' else request.GET
    saved = owned_restore(request, 'jurimetry') if request.method == 'GET' and request.GET.get('restore') else {}
    use_demo = str(saved.get('demo', values.get('demo', ''))) == '1'
    run = None
    restored = False
    run_id = saved.get('analysis_run') or (request.GET.get('run') if request.method == 'GET' else None)
    if run_id:
        if not request.user.is_authenticated or not str(run_id).isdecimal():
            from django.http import Http404
            raise Http404('Аналіз не знайдено')
        run = get_object_or_404(QuickAnalysisRun, pk=int(run_id), owner=request.user)
        sample = restore_records(run.input_snapshot)
        analysis = run.result
        use_demo = run.criteria.get('demo') is True
        restored = True
        message = 'Завантажено збережений знімок. Зміни поточної бази не змінюють ці результати.'
    else:
        ids = request.POST.getlist('case_ids') if request.method == 'POST' else []
        if saved:
            ids = [x for x in saved.get('case_ids', '').split(',') if x]
        sample = []
        message = ''
        if ids:
            if len(ids) > 50 or any(not i.lstrip('-').isdigit() or len(i) > 12 for i in ids):
                return HttpResponseBadRequest('Некоректний список рішень')
            if use_demo:
                known = {r.pk: r for r in DEMO_CASES}
                sample = [known[int(i)] for i in dict.fromkeys(ids) if int(i) in known]
            else:
                safe_ids = [int(i) for i in ids if int(i) > 0]
                sample = list(CourtDecision.objects.filter(pk__in=safe_ids).select_related('source', 'court_case').order_by('pk'))
                if len(sample) < len(set(safe_ids)):
                    message = 'Частина вибраних документів більше недоступна. Аналіз містить лише наведені нижче рішення.'
        else:
            query = values.get('q', '').strip()[:2400]
            article = values.get('article', '').strip()[:60]
            if query:
                from decisions.smart_ml_v17 import rank_hybrid
                qs = CourtDecision.objects.select_related('source', 'court_case').order_by('-decision_date', 'pk')
                candidates = list(qs[:3000])
                from legal_ai.custom_service import model_directory
                model_dir = model_directory()
                matches, _ = rank_hybrid(query, candidates, article=article, limit=40, model_dir=model_dir)
                sample = [hit.record for hit in matches]
                if qs.count() > 3000:
                    message = 'Перевірено лише перші 3000 рішень. Для повної вибірки спершу відфільтруйте пошук.'
            elif article:
                number = normalized_article(article)
                qs = CourtDecision.objects.filter(article_key__iregex=rf'(^|[^0-9]){re.escape(number)}([^0-9]|$)') if number else CourtDecision.objects.none()
                sample = list(qs.select_related('source', 'court_case').order_by('pk')[:40])
                if qs.count() > 40:
                    message = 'Показано перші 40 рішень за статтею; це опис вибраного набору, а не всього реєстру.'
            elif use_demo:
                sample = DEMO_CASES
            else:
                message = 'Оберіть дві або більше справ у пошуку або введіть статтю для ознайомлення з результатами.'
        analysis = analyze_sample(sample) if sample else None
        if sample and len(sample) < 2:
            message = 'Знайдено лише одне рішення. Для порівняння потрібно щонайменше два.'
        is_action = request.method == 'POST' or bool(request.GET.get('q') or request.GET.get('article'))
        if is_action and sample and request.user.is_authenticated:
            # Snapshot saving follows the same explicit history preference as searches.
            from workspace.models import WorkspacePreferences
            if not WorkspacePreferences.objects.filter(user=request.user, save_history=False).exists():
                snapshot = snapshot_records(sample)
                criteria = _criteria(values, use_demo)
                with transaction.atomic():
                    run = QuickAnalysisRun.objects.create(
                        owner=request.user, methodology_version=VERSION, criteria=criteria,
                        input_snapshot=snapshot, data_digest=snapshot_digest(snapshot, criteria), result=analysis)
                    activity = capture_activity(request, 'jurimetry', {
                        'analysis_run': str(run.pk), 'case_ids': ','.join(str(r.pk) for r in sample),
                        'narrative': values.get('q', '').strip()[:2400] or 'Порівняння відібраних рішень',
                        'article': sample[0].article, 'demo': '1' if use_demo else '0',
                    }, result_count=len(sample))
                    if activity is not None:
                        run.activity = activity
                        run.save(update_fields=['activity'])
                    else:
                        # A changed history preference must not leave an unlisted snapshot.
                        run.delete()
                        run = None
    raw_outcomes = Counter(str(getattr(r, 'outcome', '') or '').strip() or 'Результат невідомий' for r in sample)
    return render(request, 'analysis/quick_v17.html', {
        'sample': sample, 'analysis': analysis, 'raw_outcomes': list(raw_outcomes.items()),
        'message': message, 'use_demo': use_demo, 'saved_run': run, 'restored_snapshot': restored,
        'export_url': reverse('quick-analysis-export', args=[run.pk]) if run else '',
    })
