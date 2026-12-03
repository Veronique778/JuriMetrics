"""Staff-only operations cockpit. No training, destructive actions or external calls on GET."""
import csv
from django.contrib.admin.views.decorators import staff_member_required
from django.core.paginator import Paginator
from django.db.models import Q
from django.http import HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET
from .models import AuditEvent
from .services import system_snapshot
from legal_ai.models import LegalRecord

@staff_member_required
@require_GET
def home(request):
    stats = system_snapshot()
    events = AuditEvent.objects.select_related('actor')[:12]
    return render(request, 'control_center/home.html', {**stats,'events':events})

@staff_member_required
@require_GET
def audit(request):
    q = request.GET.get('q','').strip()[:100]
    action = request.GET.get('action','').strip()[:48]
    rows = AuditEvent.objects.select_related('actor')
    if q:rows = rows.filter(Q(target_id__icontains=q)|Q(actor__username__icontains=q))
    known_actions = ('record_verified','record_draft_saved','pair_reviewed','pair_cleared','pair_vote_submitted')
    if action in known_actions:rows=rows.filter(action=action)
    return render(request, 'control_center/audit.html',{
        'page_obj':Paginator(rows,30).get_page(request.GET.get('page')),
        'q':q,'action':action,'actions':known_actions,
    })

@staff_member_required
@require_GET
def audit_export(request):
    """Bounded CSV, superuser only, prevents formulas in spreadsheet clients."""
    from django.core.exceptions import PermissionDenied
    if not request.user.is_superuser:raise PermissionDenied
    from django.utils import timezone
    response = HttpResponse(content_type='text/csv; charset=utf-8')
    response['Content-Disposition']='attachment; filename="jurimetrics_audit.csv"'
    response.write('\ufeff')
    writer=csv.writer(response)
    writer.writerow(['time','actor','action','target_type','target_id','summary'])
    for event in AuditEvent.objects.select_related('actor').order_by('-created_at')[:2000]:
        def safe(v):
            s = str(v or '').replace('\r',' ').replace('\n',' ')
            return "'"+s if s.lstrip().startswith(('=','+','-','@','\t')) else s
        writer.writerow([event.created_at.isoformat(), safe(event.actor.username if event.actor else ''),
                         safe(event.action),safe(event.target_type),safe(event.target_id),safe(event.summary)])
    return response


@staff_member_required
@require_GET
def records(request):
    """Verification queue. Show derived readiness, never assert remote-source validity."""
    q = request.GET.get('q', '').strip()[:100]
    status = request.GET.get('status', '').strip()[:16]
    items = LegalRecord.objects.select_related('verified_by').order_by('case_id')
    if q:
        items = items.filter(Q(case_id__icontains=q)|Q(court__icontains=q)|Q(article__icontains=q))
    if status == 'verified':
        items = items.filter(source_verified=True, full_text_verified=True, facts_verified=True)
    elif status == 'unverified':
        items = items.filter(source_verified=False)
    elif status == 'incomplete':
        items = items.filter(Q(full_text_verified=False)|Q(facts_verified=False))
    page = Paginator(items,25).get_page(request.GET.get('page'))
    for item in page.object_list:
        item.ui_gaps = item.training_gaps
    return render(request,'control_center/records.html',{'page_obj':page,'q':q,'status':status})

@staff_member_required
@require_GET
def quality(request):
    """Corpus observability: aggregates only, no full court text in charts."""
    from .governance import corpus_quality
    return render(request, 'control_center/quality.html', {'report': corpus_quality()})


@staff_member_required
@require_GET
def models(request):
    """Training snapshot catalog. Read-only; never loads model weights."""
    from .model_registry import model_history
    return render(request, 'control_center/models.html', {'models': model_history()})


@staff_member_required
@require_GET
def diagnostic(request):
    """Safe high-level environment status. Secrets are never displayed."""
    from django.conf import settings
    from pathlib import Path
    from .model_registry import model_history
    checks = [
        ('Режим налагодження вимкнений', not settings.DEBUG,
         'Для публічного розгортання встанови DJANGO_DEBUG=false.'),
        ('Встановлений приватний SECRET_KEY',
         settings.SECRET_KEY != 'dev-only-not-for-production' and len(settings.SECRET_KEY) >= 40,
         'Задай довгий випадковий DJANGO_SECRET_KEY у .env.'),
        ('Налаштовані дозволені хости',
         bool(settings.ALLOWED_HOSTS) and '*' not in settings.ALLOWED_HOSTS,
         'Вкажи конкретні DJANGO_ALLOWED_HOSTS.'),
        ('Захищена cookie сесії', settings.SESSION_COOKIE_SECURE,
         'Публічний сервер потребує HTTPS та SESSION_COOKIE_SECURE.'),
        ('Захищена CSRF cookie', settings.CSRF_COOKIE_SECURE,
         'Публічний сервер потребує HTTPS та CSRF_COOKIE_SECURE.'),
        ('Seed-файли для старту присутні',
         (Path(settings.BASE_DIR) / 'data/legal_ai_seed/cases.jsonl').is_file(),
         'Розпакуй повний ZIP v5.'),
    ]
    return render(request, 'control_center/diagnostic.html', {
        'checks': [{'name': a, 'passed': b, 'recommendation': c} for a, b, c in checks],
        'ready_for_public': all(b for _, b, _ in checks),
        'snapshot_count': len(model_history()),
    })


@staff_member_required
@require_GET
def science(request):
    """Read-only scientific validation dashboard. No model execution on GET."""
    from pathlib import Path
    import json
    from .model_registry import model_history, _bounded_json
    from legal_ai.services import progress
    from django.conf import settings
    directory = Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'ai_training'
    verified = [x for x in model_history() if x.get('status') == 'verified_files' and x.get('science_ready')]
    latest = next((x for x in verified if x.get('is_latest')), None)
    report = None
    if latest:
        try:
            report = _bounded_json(directory/latest['name']/'model'/'science_report.json',max_bytes=500_000)
            if report.get('schema') != 'jurimetrics-science-report/1.0':
                report = None
        except (ValueError, OSError, TypeError, json.JSONDecodeError):
            report = None
    stats = progress()
    return render(request, 'control_center/science.html', {
        'report':report, 'model_info':latest, 'stats':stats,
        'hypothesis':'Поєднання семантичних і юридичних ознак покращує пошук зіставних рішень порівняно з TF-IDF.',
        'expected_report': bool(latest) and report is not None,
    })


@staff_member_required
@require_GET
def science_download(request):
    """Send a verified science HTML report as attachment; never serve raw local paths."""
    from pathlib import Path
    from django.conf import settings
    from django.http import Http404
    from .model_registry import model_history
    latest = next((x for x in model_history() if x.get('is_latest') and
                   x.get('status') == 'verified_files' and x.get('science_ready')), None)
    if latest is None:
        raise Http404('Немає перевіреного наукового звіту')
    target = Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'ai_training' / latest['name'] / 'model' / 'science_report.html'
    if target.is_symlink() or not target.is_file() or target.stat().st_size > 500_000:
        raise Http404('Звіт відсутній або пошкоджений')
    response = HttpResponse(target.read_bytes(), content_type='text/html; charset=utf-8')
    response['Content-Disposition'] = 'attachment; filename="jurimetrics_science_report.html"'
    response['Cache-Control'] = 'no-store'
    return response


@staff_member_required
@require_GET
def review_quality(request):
    """Aggregate independent reviews, preserving anonymity for non-adjudicators."""
    from jurimetrics_ai.annotation_protocol import agreement_summary
    from legal_ai.models import LegalPair
    from collections import Counter, defaultdict
    stages = Counter()
    reviewer_groups = defaultdict(list)
    disputed = []
    for pair in LegalPair.objects.select_related('left', 'right', 'reviewer').prefetch_related('votes'):
        summary = pair.vote_summary
        stages[summary['state']] += 1
        if summary['state'] == 'disputed' and request.user.is_superuser:
            disputed.append(pair)
        valid_votes = [(v.reviewer_id, {'similar':1, 'different':0}[v.status])
                       for v in pair.votes.all()
                       if v.left_digest == pair.left.evidence_digest
                       and v.right_digest == pair.right.evidence_digest
                       and v.status in ('similar','different')]
        if len(valid_votes) == 2:
            valid_votes.sort(key=lambda item:item[0])
            reviewer_groups[(valid_votes[0][0], valid_votes[1][0])].append(
                (valid_votes[0][1], valid_votes[1][1]))
    # Cohen's kappa is only defined for the same two raters on common items.
    # Choosing the largest dyad avoids pooling different reviewers into one invalid κ.
    largest = max(reviewer_groups.values(), key=len, default=[])
    return render(request, 'control_center/review_quality.html', {
        'stages':dict(stages),'agreement':agreement_summary(largest),
        'disputed':disputed[:40], 'pair_total':sum(stages.values()),
    })


@staff_member_required
@require_GET
def defense(request):
    """Safe MАН demonstration. Numbers are explicitly fictional and never real court data."""
    import math
    from legal_ai.services import progress
    scenarios = {'consistent': (90, 10), 'mixed': (55, 45), 'balanced': (50, 50)}
    selected = request.GET.get('scenario', 'consistent')
    if selected not in scenarios:
        selected = 'consistent'
    a, b = scenarios[selected]
    proportions = (a/(a+b), b/(a+b))
    entropy = -sum(p * math.log2(p) for p in proportions if p > 0)
    return render(request, 'control_center/defense.html', {
        'selected':selected, 'yes':a, 'no':b, 'entropy':round(entropy,4),
        'entropy_pct':round(100*entropy,1), 'stats':progress(),
    })
