import csv
import hashlib
import json
import logging
import re
from urllib.parse import urlencode

from django.conf import settings
from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.core.exceptions import ValidationError
from django.core.paginator import Paginator
from django.db import IntegrityError, transaction
from django.urls import reverse
from django.db.models import (
    Avg,
    Case,
    Count,
    ExpressionWrapper,
    FloatField,
    IntegerField,
    Q,
    Value,
    When,
)
from django.http import HttpResponse, HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_http_methods, require_POST

from analysis.java_client import (
    METHODOLOGY_VERSION,
    AnalyticsServiceError,
    analyze_cases,
)
from analysis.models import AnalysisRun
from analysis.narrative_discovery import understand, search_records, MAX_SCAN
from analysis.models import ResearchProject
from cases.models import CourtCase
from decisions.forms import (
    AnalysisForm,
    DecisionImportForm,
    DecisionSearchForm,
    DecisionTextPreviewForm,
    DecisionTextSaveForm,
)
from decisions.models import CourtDecision
from decisions.preliminary_search import rank_preliminary, normalized_article
from legal_ai.models import LegalRecord
from legal_ai.services import seed_legal_dataset
from decisions.natural_language import interpret_search_query
from decisions.normalization import normalize_search_text
from decisions.text_recognition import extract_decision_fields
from sources.imports import import_decisions
from sources.models import DataSource, ImportBatch, SourceRegistryEntry
from workspace.services import capture_activity, owned_restore


logger = logging.getLogger(__name__)
PAGE_SIZE = 25


def _decision_quality_queryset():
    present_conditions = (
        ~Q(case_number=""),
        ~Q(article=""),
        ~Q(article_part=""),
        ~Q(category=""),
        Q(decision_date__isnull=False),
        ~Q(court_name=""),
        ~Q(judge_name=""),
        ~Q(procedural_context=""),
        ~Q(outcome=""),
        ~Q(features={}),
        ~Q(source_url=""),
    )
    checks = [
        Case(
            When(condition, then=Value(1)),
            default=Value(0),
            output_field=IntegerField(),
        )
        for condition in present_conditions
    ]
    score = sum(checks[1:], checks[0]) * Value(100.0 / len(checks))
    return CourtDecision.objects.select_related("source").annotate(
        quality_score=ExpressionWrapper(score, output_field=FloatField())
    )


@staff_member_required
def system_status_v11(request):
    """Visible first-run diagnostic; never mutates local data or seeds automatically."""
    from pathlib import Path
    from scripts.system_doctor_v11 import java_state
    from django.conf import settings as django_settings
    from django.utils import timezone as tz
    root = Path(django_settings.BASE_DIR)
    primary = CourtDecision.objects.count()
    preliminary = LegalRecord.objects.count()
    synthetic = CourtDecision.objects.filter(source__is_synthetic=True).count()
    verified_flags = CourtDecision.objects.filter(verification_status='verified',
                                                  source__is_synthetic=False).count()
    scope_path = root / 'data' / 'semantic_v10'
    indexes = {scope: (scope_path / scope / 'index.json').is_file()
               for scope in ('preliminary', 'verified', 'synthetic')}
    return render(request, 'decisions/system_status_v11.html', {
        'primary':primary,'preliminary':preliminary,'synthetic':synthetic,
        'verified_flags':verified_flags, 'java':java_state(django_settings.ANALYTICS_SERVICE_URL),
        'e5_installed':(root / 'models' / 'semantic_e5').is_dir(),
        'indexes':indexes, 'database_name':'SQLite / PostgreSQL as configured',
        'checked_at':tz.now(),
    })

def dashboard(request):
    decisions = CourtDecision.objects.select_related("source").order_by("-decision_date")
    completed_runs = AnalysisRun.objects.filter(status=AnalysisRun.Status.COMPLETED)
    analyses = list(completed_runs[:100])
    candidate_count = sum(
        len(run.result.get("candidateDiscrepancies", []))
        for run in analyses
        if isinstance(run.result, dict)
    )
    outcome_counts = list(
        CourtDecision.objects.exclude(outcome="")
        .values("outcome")
        .annotate(count=Count("id"))
        .order_by("-count", "outcome")[:8]
    )
    years = CourtDecision.objects.exclude(decision_date__isnull=True).dates(
        "decision_date", "year", order="ASC"
    )
    year_counts = [
        {
            "year": year.year,
            "count": CourtDecision.objects.filter(decision_date__year=year.year).count(),
        }
        for year in years
    ]
    latest_import = ImportBatch.objects.order_by("-imported_at").first()
    quality_average = _decision_quality_queryset().aggregate(
        average=Avg("quality_score")
    )["average"]
    return render(
        request,
        "dashboard.html",
        {
            "case_count": CourtCase.objects.count(),
            "decision_count": CourtDecision.objects.count(),
            "source_count": DataSource.objects.count(),
            "court_count": (
                CourtDecision.objects.exclude(court_name="")
                .values("court_name")
                .distinct()
                .count()
            ),
            "average_completeness": (
                round(quality_average) if quality_average is not None else None
            ),
            "analysis_count": completed_runs.count(),
            "candidate_count": candidate_count if analyses else None,
            "outcome_counts": outcome_counts,
            "year_counts": year_counts,
            "recent_decisions": decisions[:8],
            "latest_import": latest_import,
            "has_decisions": CourtDecision.objects.exists(),
            "preliminary_count": LegalRecord.objects.count(),
        },
    )


def _decision_search_queryset(params, form):
    queryset = CourtDecision.objects.select_related("source", "court_case")
    interpretation = None
    if not params:
        queryset = queryset.order_by("-decision_date", "case_number")
    elif form.is_valid():
        data = form.cleaned_data
        # Treat article as a *field*, not as arbitrary words in search_text.
        # "130 КУпАП" must not require the token "купап" in every saved document.
        if data.get("article"):
            article_hint = normalized_article(data["article"])
            if article_hint.isdigit() or re.fullmatch(r"\d+-\d+", article_hint):
                # Numeric boundaries prevent matching 130 against 1130.
                numeric_pattern = rf"(^|[^0-9]){re.escape(article_hint)}([^0-9]|$)"
                queryset = queryset.filter(article_key__regex=numeric_pattern)
            else:
                queryset = queryset.filter(article_key__contains=article_hint)
        if data.get("article_part"):
            part_hint = normalize_search_text(data["article_part"])
            if part_hint.isdigit():
                queryset = queryset.filter(part_key__regex=rf"(^|[^0-9]){re.escape(part_hint)}([^0-9]|$)")
            else:
                queryset = queryset.filter(part_key=part_hint)
        for field in ("case_number", "court", "judge", "category", "outcome"):
            value = data.get(field)
            if value:
                for token in normalize_search_text(value).split():
                    queryset = queryset.filter(search_text__contains=token)
        query = data.get("q", "")
        if query:
            interpretation = interpret_search_query(query)
            if interpretation.article:
                article_pattern = rf"(^|[^0-9]){re.escape(interpretation.article)}([^0-9]|$)"
                queryset = queryset.filter(article_key__regex=article_pattern)
            if interpretation.article_part:
                part_pattern = rf"(^|[^0-9]){re.escape(interpretation.article_part)}([^0-9]|$)"
                queryset = queryset.filter(part_key__regex=part_pattern)
            if (
                not interpretation.concepts
                and not interpretation.article
                and not interpretation.article_part
            ):
                queryset = queryset.none()
            if interpretation.concepts:
                relevance_terms = []
                for concept in interpretation.concepts[:24]:
                    match = Q()
                    for term in concept:
                        match |= Q(search_text__contains=term)
                    relevance_terms.append(
                        Case(
                            When(match, then=Value(1)),
                            default=Value(0),
                            output_field=IntegerField(),
                        )
                    )
                queryset = queryset.annotate(
                    query_relevance=sum(relevance_terms[1:], relevance_terms[0])
                ).filter(query_relevance__gt=0)
        if data.get("date_from"):
            queryset = queryset.filter(decision_date__gte=data["date_from"])
        if data.get("date_to"):
            queryset = queryset.filter(decision_date__lte=data["date_to"])
        ordering = {
            "": ("-decision_date", "case_number"),
            "oldest": ("decision_date", "case_number"),
            "case_number": ("case_number", "-decision_date"),
        }[data.get("sort") or ""]
        if interpretation and interpretation.concepts:
            queryset = queryset.order_by("-query_relevance", *ordering)
        else:
            queryset = queryset.order_by(*ordering)
    else:
        queryset = queryset.none()
    return queryset


def search_decisions(request):
    params = request.GET
    if request.GET.get("restore"):
        from django.http import QueryDict
        params = QueryDict(mutable=True)
        params.update(owned_restore(request, "search"))
        if request.GET.get("ignore_dates") == "1":
            params.pop("date_from", None)
            params.pop("date_to", None)
    form = DecisionSearchForm(params if params else None)
    queryset = _decision_search_queryset(params, form)
    interpretation = (
        interpret_search_query(form.cleaned_data["q"])
        if form.is_valid() and form.cleaned_data.get("q")
        else None
    )

    paginator = Paginator(queryset, PAGE_SIZE)
    page_obj = paginator.get_page(request.GET.get("page"))
    query_params = params.copy()
    query_params.pop("page", None)
    if request.GET.get("restore"):
        from django.http import QueryDict
        query_params = QueryDict(mutable=True)
        query_params["restore"] = request.GET["restore"]
        if request.GET.get("ignore_dates") == "1":
            query_params["ignore_dates"] = "1"
    preliminary_total = LegalRecord.objects.count()
    preliminary_hits = []
    preliminary_meta = {}
    preliminary_filtered = (
        bool(params) and form.is_valid()
        and any(form.cleaned_data.get(field) for field in (
            'q', 'case_number', 'article', 'article_part', 'court', 'judge',
            'category', 'outcome', 'date_from', 'date_to'
        ))
    )
    if preliminary_total and preliminary_filtered:
        # Keep the preliminary list separate from verified/primary CourtDecision records.
        preliminary_hits, preliminary_meta = rank_preliminary(
            LegalRecord.objects.only(
                'case_id','case_number','article','part','facts','text',
                'procedure','decision_date','court','outcome','source_url',
                'source_verified','is_synthetic'
            ).order_by('case_id').iterator(chunk_size=250),
            form.cleaned_data,
            limit=30,
        )
    # Only intentional filtered searches are stored; browsing /search/ is not tracked.
    if params and form.is_valid() and any(
        form.cleaned_data.get(key) for key in ('q', 'case_number', 'article', 'article_part', 'court', 'judge', 'category', 'outcome')
    ):
        capture_activity(request, 'search', params, result_count=paginator.count + len(preliminary_hits))
    demo_query_url = reverse('decision-search') + '?' + urlencode({
        'q': 'відмова від огляду відео з нагрудної камери', 'article': '130',
    })
    no_dates = params.copy()
    no_dates.pop('date_from', None)
    no_dates.pop('date_to', None)
    active_dates = any(params.get(key) for key in ('date_from','date_to'))
    reset_dates_url = reverse('decision-search') + ('?' + no_dates.urlencode() if no_dates else '')
    if request.GET.get("restore"):
        reset_dates_url = reverse('decision-search') + '?restore=' + request.GET['restore'] + '&ignore_dates=1' 
    return render(
        request,
        "decisions/search.html",
        {
            "form": form,
            "page_obj": page_obj,
            "result_count": paginator.count,
            "query_string": query_params.urlencode(),
            "has_results": paginator.count > 0,
            "corpus_has_decisions": CourtDecision.objects.exists(),
            "interpretation": interpretation,
            "concept_count": min(len(interpretation.concepts), 24) if interpretation else 0,
            "concepts_truncated": len(interpretation.concepts) > 24 if interpretation else False,
            "demo_query_url": demo_query_url,
            "preliminary_filtered": preliminary_filtered,
            "preliminary_total": preliminary_total,
            "preliminary_hits": preliminary_hits,
            "preliminary_meta": preliminary_meta,
            "active_dates": active_dates,
            "no_dates_url": reset_dates_url,
        },
    )


@staff_member_required
@require_POST
def load_preliminary_corpus(request):
    """Explicit, CSRF-guarded, idempotent local seed; never certifies sources."""
    try:
        result = seed_legal_dataset()
    except (OSError, ValueError, KeyError) as exc:
        logger.exception('Local seed failed')
        messages.error(request, 'Не вдалося завантажити попередній корпус: ' + str(exc)[:180])
    else:
        messages.success(request, f"Попередніх карток: {result['total_cases']}. Нових: {result['created_cases']}. Не перевірені.")
    target = request.POST.get('next', '')
    if not (target.startswith('/') and not target.startswith('//') and url_has_allowed_host_and_scheme(
        target, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    )):
        target = reverse('decision-search')
    return redirect(target)


def _spreadsheet_safe(value):
    value = "" if value is None else str(value)
    if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def export_search_csv(request):
    if request.GET.get("restore"):
        from django.http import QueryDict
        params = QueryDict(mutable=True)
        params.update(owned_restore(request, "search"))
        if request.GET.get("ignore_dates") == "1":
            params.pop("date_from", None)
            params.pop("date_to", None)
    else:
        params = request.GET.copy()
    params.pop("page", None)
    form = DecisionSearchForm(params if params else None)
    if params and not form.is_valid():
        return HttpResponseBadRequest("Параметри пошуку некоректні; експорту не створено.")

    queryset = _decision_search_queryset(params, form)
    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = 'attachment; filename="jurimetrics-decisions.csv"'
    response.write("\ufeff")
    writer = csv.writer(response)
    writer.writerow(
        (
            "case_number",
            "article",
            "article_part",
            "decision_date",
            "court_name",
            "judge_name",
            "category",
            "outcome",
            "source_name",
            "is_synthetic",
            "source_identifier",
            "source_url",
            "completeness_percent",
        )
    )
    for decision in queryset.iterator(chunk_size=500):
        writer.writerow(
            _spreadsheet_safe(value)
            for value in (
                decision.case_number,
                decision.article,
                decision.article_part,
                decision.decision_date.isoformat() if decision.decision_date else "",
                decision.court_name,
                decision.judge_name,
                decision.category,
                decision.outcome,
                decision.source.name if decision.source else "",
                decision.source.is_synthetic if decision.source else False,
                decision.source_identifier,
                decision.source_url,
                decision.completeness_percent,
            )
        )
    return response


def decision_detail(request, pk):
    decision = get_object_or_404(
        CourtDecision.objects.select_related("source", "court_case"), pk=pk
    )
    return_to = request.GET.get("next", "")
    if not url_has_allowed_host_and_scheme(
        return_to,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return_to = ""
    return render(
        request,
        "decisions/detail.html",
        {"decision": decision, "return_url": return_to},
    )


def case_detail(request, pk):
    court_case = get_object_or_404(CourtCase, pk=pk)
    decisions = court_case.decisions.select_related("source").order_by(
        "-decision_date", "pk"
    )
    return render(
        request,
        "cases/detail.html",
        {"court_case": court_case, "decisions": decisions},
    )


@staff_member_required
@require_POST
def seed_analysis_demo(request):
    """Only an explicit staff POST may populate three unmistakably synthetic records.

    No live-register access or claim of source verification; idempotent seed.
    """
    from django.core.management import call_command
    try:
        from jurimetrics_ai.legal24.synthetic_guard import forbid_synthetic
        forbid_synthetic(True, 'seed_narrative_demo')
        call_command('seed_narrative_demo', verbosity=0)
        messages.success(request, 'Додано відсутні вигадані справи для тестування. НЕ реальні судові рішення.')
    except (OSError, ValueError, RuntimeError) as exc:
        logger.exception('Demo seed failed')
        messages.error(request, 'Не вдалося додати демонстраційні записи: '+str(exc)[:180])
    return redirect(reverse('analysis') + '?example=collision')


def analysis_page(request):
    restored = {}
    if request.method == "GET" and request.GET.get("restore"):
        restored = owned_restore(request, "jurimetry")
    selected_ids = request.POST.getlist("case_ids") if request.method == "POST" else []
    form_data = request.POST.copy() if request.method == "POST" else None
    project_id = (
        request.POST.get("project_id", "")
        if request.method == "POST"
        else request.GET.get("project", "")
    )
    project = None
    if project_id:
        if not request.user.is_authenticated:
            return redirect(f"{settings.LOGIN_URL}?next=/research/")
        project = get_object_or_404(
            ResearchProject, pk=project_id, owner=request.user
        )
    if selected_ids and not form_data.get("article"):
        form_data["article"] = "Вибрані рішення"
    initial = {
        "narrative": {
            "collision": "чувіха збила чувіху і їй дали 3 роки",
            "refusal": "водій відмовився проходити огляд на алкогольне сп'яніння, є відео з камери",
            "theft": "хтось украв телефон у людини, суд розглядав крадіжку",
            "fraud": "шахрай обманом отримав гроші через банківську картку",
        }.get(request.GET.get("example", ""), restored.get("narrative", request.GET.get("narrative", ""))[:2400]),
        "result_hint": ("3 роки позбавлення волі" if request.GET.get("example") == "collision" else restored.get("result_hint", request.GET.get("result_hint", ""))[:255]),
        "article": restored.get("article", request.GET.get("article", "")),
        "article_part": restored.get("article_part", request.GET.get("article_part", ""))[:80],
        "date_from": restored.get("date_from", request.GET.get("date_from", "")),
        "date_to": restored.get("date_to", request.GET.get("date_to", "")),
        "ranking_mode": restored.get("ranking_mode", request.GET.get("ranking_mode", "facts")),
        "verification_filter": restored.get("verification_filter", request.GET.get("verification_filter", "all")),
    }
    if project:
        initial.update(
            {
                "article": project.analysis_config.get("article", project.article),
                "article_part": project.analysis_config.get("article_part", ""),
                "date_from": project.analysis_config.get(
                    "date_from", project.date_from.isoformat() if project.date_from else ""
                ),
                "date_to": project.analysis_config.get(
                    "date_to", project.date_to.isoformat() if project.date_to else ""
                ),
                "similarity_threshold": project.analysis_config.get(
                    "similarity_threshold", str(project.similarity_threshold)
                ),
            }
        )
    if request.method == "POST" and project:
        form_data["project_id"] = str(project.pk)
    form = AnalysisForm(
        form_data,
        initial=initial,
    )
    result = None
    run = None
    error_message = ""
    return_to = (
        request.POST.get("return_to", "")
        if request.method == "POST"
        else request.GET.get("return_to", "")
    )
    if not url_has_allowed_host_and_scheme(
        return_to,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return_to = ""
    discovery_profile = None
    discovery_primary = []
    discovery_preliminary = []
    discovery_primary_meta = {}
    discovery_preliminary_meta = {}
    discovery_active = False
    if request.method == "POST" and form.is_valid():
        data = form.cleaned_data
        if not selected_ids and (data.get("narrative") or request.POST.get("analysis_action") == "discover"):
            discovery_active = True
            try:
                discovery_profile = understand(
                    data.get("narrative", ""),
                    article=data.get("article", ""),
                    result_hint=data.get("result_hint", ""),
                )
            except ValueError as exc:
                error_message = str(exc)
            if not error_message:
                # This is a bounded, explicitly non-exhaustive local scan.
                # Both corpora are consulted; verified and unverified records never merge.
                limit = data.get("result_limit") or 20
                use_outcome = data.get("ranking_mode") == "facts_outcome"
                only_verified = data.get("verification_filter") == "verified"
                queryset = CourtDecision.objects.select_related("source").order_by("pk")
                discovery_primary, discovery_primary_meta = search_records(
                    queryset[:MAX_SCAN + 1].iterator(chunk_size=200),
                    discovery_profile,
                    explicit_article=data.get("article", ""),
                    article_part=data.get("article_part", ""),
                    date_from=data.get("date_from"), date_to=data.get("date_to"),
                    limit=limit, use_outcome=use_outcome, only_verified=only_verified,
                )
                if not only_verified:
                    discovery_preliminary, discovery_preliminary_meta = search_records(
                        LegalRecord.objects.order_by("case_id")[:MAX_SCAN + 1].iterator(chunk_size=200),
                        discovery_profile, preliminary=True,
                        explicit_article=data.get("article", ""),
                        article_part=data.get("article_part", ""),
                        date_from=data.get("date_from"), date_to=data.get("date_to"),
                        limit=limit, use_outcome=use_outcome,
                    )
                else:
                    discovery_preliminary_meta = {"matches": 0, "scanned": 0,
                        "excluded_by_verification_filter": True}
            if not error_message:
                capture_activity(request, 'jurimetry', request.POST,
                                 result_count=len(discovery_primary) + len(discovery_preliminary))
            return render(request, "analysis/analysis.html", {
                "form": form, "result": None, "run": None, "error_message": error_message,
                "return_url": return_to, "project": project,
                "discovery_active": discovery_active,
                "discovery_profile": discovery_profile,
                "discovery_primary": discovery_primary,
                "discovery_preliminary": discovery_preliminary,
                "discovery_primary_meta": discovery_primary_meta,
                "discovery_preliminary_meta": discovery_preliminary_meta,
                "primary_corpus_count": CourtDecision.objects.count(),
                "preliminary_corpus_count": LegalRecord.objects.count(),
                "ranking_mode": data.get("ranking_mode") or "facts",
                "verification_filter": data.get("verification_filter") or "all",
            })
        if not selected_ids and not data.get("article"):
            error_message = "Для статистичного аналізу вкажіть статтю. Якщо вона невідома — спочатку виконайте пошук за описом."
            return render(request, "analysis/analysis.html", {
                "form":form,"result":None,"run":None,"error_message":error_message,
                "return_url":return_to,"project":project,
            })
        if selected_ids:
            try:
                selected_pks = [int(value) for value in selected_ids]
            except ValueError:
                selected_pks = []
                error_message = "Вибір містить некоректний ідентифікатор рішення."
            if not error_message and len(selected_pks) != len(set(selected_pks)):
                error_message = "Те саме рішення не можна вибрати кілька разів."
            if not error_message and len(selected_pks) < 2:
                error_message = "Для порівняння виберіть щонайменше два рішення."
            if not error_message and len(selected_pks) > settings.ANALYTICS_MAX_CASES:
                error_message = (
                    f"Можна вибрати не більше {settings.ANALYTICS_MAX_CASES} рішень."
                )
            candidates = list(
                CourtDecision.objects.filter(pk__in=selected_pks)
                .select_related("source")
                .order_by("pk")
            ) if not error_message else []
            if not error_message and len(candidates) != len(selected_pks):
                error_message = "Одне або кілька вибраних рішень більше недоступні."
            if not error_message and request.POST.get("discovery_selection") == "1":
                statuses = [
                    ('synthetic' if decision.source and decision.source.is_synthetic
                     else 'verified' if decision.verification_status == 'verified'
                     else 'unverified') for decision in candidates
                ]
                if 'unverified' in statuses:
                    error_message = "Неперевірені рішення не допускаються до статистичного порівняння через пошук за описом."
                elif len(set(statuses)) > 1:
                    error_message = "Не можна змішувати демонстраційні та реальні рішення в одному порівнянні."
        else:
            # The global search accepts `130`, `130 КУпАП`, `ст. 130`.
            # Quantitative comparison must use the same canonical matching rule.
            article_key = normalized_article(form.cleaned_data["article"])
            part_key = normalize_search_text(form.cleaned_data["article_part"])
            queryset = CourtDecision.objects.all()
            if article_key.isdigit() or re.fullmatch(r"\d+-\d+", article_key):
                article_pattern = re.escape(article_key).replace(r"\-", r"\s*[-–—]\s*")
                queryset = queryset.filter(article__iregex=rf"(?<![\d–—-]){article_pattern}(?![\d–—-])")
            else:
                queryset = queryset.filter(article_key__contains=article_key)
            if part_key:
                if part_key.isdigit():
                    queryset = queryset.filter(part_key__regex=rf"(^|[^0-9]){re.escape(part_key)}([^0-9]|$)")
                else:
                    queryset = queryset.filter(part_key=part_key)
            if form.cleaned_data["date_from"]:
                queryset = queryset.filter(decision_date__gte=form.cleaned_data["date_from"])
            if form.cleaned_data["date_to"]:
                queryset = queryset.filter(decision_date__lte=form.cleaned_data["date_to"])
            queryset = queryset.select_related("source").order_by("pk")
            candidates = list(queryset[: settings.ANALYTICS_MAX_CASES + 1])
        if not error_message and len(candidates) > settings.ANALYTICS_MAX_CASES:
            error_message = (
                f"Вибірка перевищує ліміт {settings.ANALYTICS_MAX_CASES} рішень. "
                "Уточніть період або частину статті."
            )
        elif not error_message and len(candidates) < 2:
            error_message = "Для порівняння потрібно щонайменше два рішення за заданими критеріями."
        # Never silently combine invented examples with actual cases.
        # Java comparisons use structured features; an empty map cannot measure
        # factual agreement, no matter how rich the narrative text is.
        if not error_message:
            from decisions.integration_checks_v11 import validate_java_sample
            error_message = validate_java_sample(candidates)
        if not error_message:
            criteria = {
                "article": form.cleaned_data["article"],
                "article_part": form.cleaned_data["article_part"],
                "selected_case_ids": [decision.pk for decision in candidates]
                if selected_ids else [],
                "contains_synthetic": any(
                    decision.source and decision.source.is_synthetic for decision in candidates
                ),
                "date_from": (
                    form.cleaned_data["date_from"].isoformat()
                    if form.cleaned_data["date_from"]
                    else None
                ),
                "date_to": (
                    form.cleaned_data["date_to"].isoformat()
                    if form.cleaned_data["date_to"]
                    else None
                ),
                "similarity_threshold": float(form.cleaned_data["similarity_threshold"]),
                "similarity_weights": {
                    "article": 0.25,
                    "articlePart": 0.15,
                    "category": 0.15,
                    "proceduralContext": 0.15,
                    "circumstances": 0.30,
                },
                "missing_data_policy": (
                    "Unknown features do not count as matches; records without outcomes "
                    "are excluded from outcome metrics."
                ),
                "outcome_categorization": "Exact recorded labels; no automatic grouping.",
                "selection_origin": return_to if selected_ids else "",
                "research_question": project.research_question if project else "",
                "project_config_snapshot": (
                    {
                        "title": project.title,
                        "article": project.article,
                        "date_from": project.date_from.isoformat() if project.date_from else None,
                        "date_to": project.date_to.isoformat() if project.date_to else None,
                        "courts": project.courts,
                        "factual_criteria": project.factual_criteria,
                        "procedural_criteria": project.procedural_criteria,
                        "inclusion_rules": project.inclusion_rules,
                        "exclusion_rules": project.exclusion_rules,
                        "outcome_categories": project.outcome_categories,
                        "similarity_threshold": str(project.similarity_threshold),
                    }
                    if project
                    else {}
                ),
            }
            payload = {
                "methodologyVersion": METHODOLOGY_VERSION,
                "similarityThreshold": criteria["similarity_threshold"],
                "cases": [
                    {
                        "id": str(decision.pk),
                        "sourceIdentifier": decision.source_identifier,
                        "sourceName": decision.source.name if decision.source else "",
                        "datasetVersion": (
                            decision.source.dataset_version if decision.source else ""
                        ),
                        "isSynthetic": bool(
                            decision.source and decision.source.is_synthetic
                        ),
                        "sourceUrl": decision.source_url,
                        "article": decision.article,
                        "articlePart": decision.article_part,
                        "category": decision.category,
                        "proceduralContext": decision.procedural_context,
                        "circumstances": {
                            str(key): str(value)
                            for key, value in decision.features.items()
                            if value is not None and str(value).strip()
                        },
                        "outcome": decision.outcome,
                    }
                    for decision in candidates
                ],
            }
            input_snapshot = []
            for decision, case in zip(candidates, payload["cases"]):
                input_snapshot.append(
                    {
                        **case,
                        "_manifest": {
                            "decision_id": decision.pk,
                            "case_number": decision.case_number,
                            "fingerprint": decision.fingerprint,
                            "updated_at": decision.updated_at.isoformat(),
                            "imported_at": (
                                decision.imported_at.isoformat()
                                if decision.imported_at
                                else None
                            ),
                            "source_id": decision.source_id,
                            "import_batch_id": decision.import_batch_id,
                            "source_name": decision.source.name if decision.source else "",
                            "source_identifier": decision.source_identifier,
                            "source_url": decision.source_url,
                            "is_synthetic": bool(
                                decision.source and decision.source.is_synthetic
                            ),
                        },
                    }
                )
            digest_payload = {
                "analysis_request": payload,
                "input_snapshot": input_snapshot,
                "criteria": criteria,
            }
            data_digest = hashlib.sha256(
                json.dumps(
                    digest_payload, ensure_ascii=False, sort_keys=True
                ).encode("utf-8")
            ).hexdigest()
            try:
                result = analyze_cases(payload)
                if project:
                    project.selected_case_ids = [decision.pk for decision in candidates]
                    project.analysis_config = {
                        "article": form.cleaned_data["article"],
                        "article_part": form.cleaned_data["article_part"],
                        "date_from": criteria["date_from"],
                        "date_to": criteria["date_to"],
                        "similarity_threshold": str(
                            form.cleaned_data["similarity_threshold"]
                        ),
                    }
                    project.save(
                        update_fields=(
                            "selected_case_ids",
                            "analysis_config",
                            "updated_at",
                        )
                    )
                capture_activity(request, 'jurimetry', request.POST, result_count=len(candidates))
                run = AnalysisRun.objects.create(
                    criteria=criteria,
                    case_ids=[decision.pk for decision in candidates],
                    input_snapshot=input_snapshot,
                    data_digest=data_digest,
                    methodology_version=result["methodologyVersion"],
                    service_version=result["serviceVersion"],
                    status=AnalysisRun.Status.COMPLETED,
                    sample_size=result["sampleSize"],
                    eligible_sample_size=result["eligibleSampleSize"],
                    result=result,
                    warnings=result["warnings"],
                    exclusions=result["exclusions"],
                    research_project=project,
                    research_project_title_snapshot=project.title if project else "",
                    application_version=getattr(
                        settings, "APPLICATION_VERSION", "development"
                    ),
                )
            except AnalyticsServiceError as exc:
                logger.warning("Analytics run could not be completed (%s)", exc.code)
                error_message = exc.message
                run = AnalysisRun.objects.create(
                    criteria=criteria,
                    case_ids=[decision.pk for decision in candidates],
                    input_snapshot=input_snapshot,
                    data_digest=data_digest,
                    methodology_version=METHODOLOGY_VERSION,
                    status=AnalysisRun.Status.FAILED,
                    sample_size=len(candidates),
                    result={"error": exc.code},
                    warnings=[exc.message],
                    research_project=project,
                    research_project_title_snapshot=project.title if project else "",
                    application_version=getattr(
                        settings, "APPLICATION_VERSION", "development"
                    ),
                )
                messages.error(request, error_message)
    return render(
        request,
        "analysis/analysis.html",
        {
            "form": form,
            "result": result,
            "run": run,
            "error_message": error_message,
            "return_url": return_to,
            "project": project,
        },
    )


@require_http_methods(["GET", "POST"])
@staff_member_required
def import_page(request):
    form = DecisionImportForm(request.POST or None, request.FILES or None)
    batch = None
    if request.method == "POST" and form.is_valid():
        try:
            batch = import_decisions(
                uploaded_file=form.cleaned_data["file"],
                source_name=form.cleaned_data["source_name"],
                source_url=form.cleaned_data["source_url"],
                dataset_version=form.cleaned_data["dataset_version"],
                is_synthetic=form.cleaned_data["is_synthetic"],
                uploaded_by=request.user,
            )
        except ValidationError as exc:
            form.add_error("file", exc)
        else:
            messages.success(request, "Імпорт завершено, підсумок збережено.")
    return render(
        request,
        "sources/import.html",
        {
            "form": form,
            "batch": batch,
            "recent_batches": ImportBatch.objects.select_related("source")[:10],
            "max_upload_bytes": settings.IMPORT_MAX_BYTES,
        },
    )


@require_http_methods(["GET", "POST"])
@staff_member_required
def recognize_decision_text(request):
    preview_form = DecisionTextPreviewForm()
    save_form = None
    extracted = None
    text = ""
    if request.method == "POST":
        action = request.POST.get("action")
        if action == "preview":
            preview_form = DecisionTextPreviewForm(request.POST)
            if preview_form.is_valid():
                text = preview_form.cleaned_data["text"]
        elif action == "save":
            save_form = DecisionTextSaveForm(request.POST)
            if save_form.is_valid():
                text = save_form.cleaned_data["text"]
                values = save_form.cleaned_data
                try:
                    with transaction.atomic():
                        source, _ = DataSource.objects.get_or_create(
                            name=values["source_name"],
                            defaults={
                                "url": "",
                                "is_synthetic": values["is_synthetic"],
                            },
                        )
                        if source.is_synthetic != values["is_synthetic"]:
                            raise ValidationError(
                                "Позначка синтетичності джерела вже задана й не може змінюватися."
                            )
                        batch = ImportBatch.objects.create(
                            source=source,
                            uploaded_by=request.user,
                            dataset_version="",
                            import_format=ImportBatch.Format.TEXT,
                            status=ImportBatch.Status.COMPLETED,
                            processed_count=1,
                            accepted_count=0,
                        )
                        decision = CourtDecision(
                            source=source,
                            import_batch=batch,
                            source_identifier=values["source_identifier"],
                            case_number=values["case_number"],
                            article=values["article"],
                            article_part=values["article_part"],
                            decision_date=values["decision_date"],
                            court_name=values["court_name"],
                            judge_name=values["judge_name"],
                            category=values["category"],
                            procedural_context=values["procedural_context"],
                            circumstances=values["circumstances"],
                            outcome=values["outcome"],
                            source_url=values["source_url"],
                            full_text=text,
                            imported_at=timezone.now(),
                        )
                        if decision.source_identifier and CourtDecision.objects.filter(
                            source=source,
                            source_identifier=decision.source_identifier,
                        ).exists():
                            raise ValidationError(
                                {
                                    "source_identifier": (
                                        "Цей ідентифікатор уже є в обраному джерелі."
                                    )
                                }
                            )
                        decision.full_clean()
                        if CourtDecision.objects.filter(
                            source=source,
                            fingerprint=decision.build_fingerprint(),
                        ).exists():
                            raise ValidationError(
                                "Точний текст і метадані вже імпортовано з цього джерела."
                            )
                        decision.save()
                        source.last_import_at = timezone.now()
                        source.save(update_fields=("last_import_at",))
                        batch.accepted_count = 1
                        batch.save(update_fields=("accepted_count",))
                except ValidationError as exc:
                    if hasattr(exc, "error_dict") and "source_identifier" in exc.error_dict:
                        save_form.add_error("source_identifier", exc.error_dict["source_identifier"])
                    else:
                        save_form.add_error(None, exc)
                except IntegrityError:
                    save_form.add_error(
                        "source_identifier",
                        "Запис або ідентифікатор було додано паралельно; перевірте джерело й повторіть.",
                    )
                else:
                    messages.success(
                        request,
                        "Рішення збережено як неперевірений запис; походження не підтверджено автоматично.",
                    )
                    return redirect("decision-detail", pk=decision.pk)
            if save_form.errors:
                text = request.POST.get("text", "")
        else:
            preview_form.add_error(None, "Невідома дія форми.")

        if text:
            extracted = extract_decision_fields(text)
            if save_form is None:
                initial = {
                    key: item["value"]
                    for key, item in extracted.items()
                    if key in DecisionTextSaveForm.base_fields
                }
                initial.update(
                    {
                        "text": text,
                        "source_name": "Текст, наданий користувачем",
                    }
                )
                save_form = DecisionTextSaveForm(initial=initial)

    return render(
        request,
        "sources/recognize_text.html",
        {
            "preview_form": preview_form,
            "save_form": save_form,
            "extracted": extracted,
        },
    )


@staff_member_required
def import_history(request):
    page_obj = Paginator(
        ImportBatch.objects.select_related("source", "uploaded_by"), PAGE_SIZE
    ).get_page(request.GET.get("page"))
    return render(request, "sources/import_history.html", {"page_obj": page_obj})


def data_sources(request):
    return render(
        request,
        "sources/list.html",
        {
            "sources": DataSource.objects.all(),
            "registry_entries": SourceRegistryEntry.objects.all(),
            "latest_import": ImportBatch.objects.order_by("-imported_at").first(),
            "decision_count": CourtDecision.objects.count(),
        },
    )


def data_quality(request):
    queryset = _decision_quality_queryset()
    summary = queryset.aggregate(
        average=Avg("quality_score"),
        missing_case_number=Count("pk", filter=Q(case_number="")),
        missing_article=Count("pk", filter=Q(article="")),
        missing_date=Count("pk", filter=Q(decision_date__isnull=True)),
        missing_court=Count("pk", filter=Q(court_name="")),
        missing_outcome=Count("pk", filter=Q(outcome="")),
        missing_source=Count("pk", filter=Q(source__isnull=True)),
        missing_source_url=Count("pk", filter=Q(source_url="")),
        unverified=Count("pk", filter=Q(verification_status="unverified")),
        synthetic=Count("pk", filter=Q(source__is_synthetic=True)),
    )
    duplicate_fingerprints = (
        CourtDecision.objects.values("fingerprint")
        .annotate(record_count=Count("pk"))
        .filter(record_count__gt=1)
        .values("fingerprint")
    )
    duplicate_decisions = list(
        CourtDecision.objects.filter(fingerprint__in=duplicate_fingerprints)
        .select_related("source")
        .order_by("fingerprint", "pk")[:20]
    )
    unverified_linked_decisions = list(
        CourtDecision.objects.filter(court_case__isnull=False)
        .exclude(court_case__verification_status="verified")
        .select_related("court_case")
        .order_by("pk")[:20]
    )
    corrupted_text_decisions = list(
        CourtDecision.objects.filter(
            Q(full_text__contains="\ufffd") | Q(circumstances__contains="\ufffd")
        )
        .select_related("source")
        .order_by("pk")[:20]
    )
    duplicate_group_count = (
        CourtDecision.objects.values("fingerprint")
        .annotate(record_count=Count("pk"))
        .filter(record_count__gt=1)
        .count()
    )
    unverified_link_count = (
        CourtDecision.objects.filter(court_case__isnull=False)
        .exclude(court_case__verification_status="verified")
        .count()
    )
    corrupted_text_count = CourtDecision.objects.filter(
        Q(full_text__contains="\ufffd") | Q(circumstances__contains="\ufffd")
    ).count()
    failed_text_extraction_count = ImportBatch.objects.filter(
        import_format=ImportBatch.Format.TEXT,
        rejected_count__gt=0,
    ).aggregate(total=Count("pk"))["total"]
    missing_fields = [
        ("Номер справи", summary["missing_case_number"]),
        ("Стаття", summary["missing_article"]),
        ("Дата рішення", summary["missing_date"]),
        ("Суд", summary["missing_court"]),
        ("Результат", summary["missing_outcome"]),
        ("Джерело імпорту", summary["missing_source"]),
        ("Посилання на рішення", summary["missing_source_url"]),
    ]
    page_obj = Paginator(
        queryset.order_by("quality_score", "pk"), PAGE_SIZE
    ).get_page(request.GET.get("page"))
    query_params = request.GET.copy()
    query_params.pop("page", None)
    return render(
        request,
        "decisions/data_quality.html",
        {
            "page_obj": page_obj,
            "decision_count": queryset.count(),
            "average_completeness": (
                round(summary["average"]) if summary["average"] is not None else None
            ),
            "missing_fields": missing_fields,
            "unverified_count": summary["unverified"],
            "synthetic_count": summary["synthetic"],
            "duplicate_group_count": duplicate_group_count,
            "duplicate_decisions": duplicate_decisions,
            "unverified_link_count": unverified_link_count,
            "unverified_linked_decisions": unverified_linked_decisions,
            "corrupted_text_count": corrupted_text_count,
            "corrupted_text_decisions": corrupted_text_decisions,
            "failed_text_extraction_count": failed_text_extraction_count,
            "query_string": query_params.urlencode(),
        },
    )


def methodology(request):
    return render(request, "methodology.html")


def about(request):
    return render(request, "about.html")