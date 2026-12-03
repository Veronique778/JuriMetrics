import csv
import hashlib
import json
import uuid

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import HttpResponse, HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from analysis.java_client import (
    AnalyticsServiceError,
    analyze_cases,
)
from analysis.forms import (
    DiscrepancyReviewForm,
    HypothesisForm,
    ResearchProjectForm,
    SensitivityForm,
)
from analysis.models import AnalysisRun, DiscrepancyReview, ResearchProject
from analysis.research_intelligence import (
    build_decision_graph,
    build_research_assistant,
    evaluate_research_hypothesis,
)
from decisions.models import CourtDecision


PROJECT_FIELDS = (
    "title",
    "description",
    "research_question",
    "legal_topic",
    "article",
    "date_from",
    "date_to",
    "courts",
    "factual_criteria",
    "procedural_criteria",
    "inclusion_rules",
    "exclusion_rules",
    "similarity_threshold",
    "outcome_categories",
    "selected_case_ids",
    "analysis_config",
    "notes_and_findings",
)


def _owned_project(request, pk):
    return get_object_or_404(ResearchProject, pk=pk, owner=request.user)


@login_required
def research_knowledge_graph(request, pk=None):
    project = _owned_project(request, pk) if pk is not None else None
    filters = {
        "article": request.GET.get("article", "").strip(),
        "court": request.GET.get("court", "").strip(),
        "date_from": request.GET.get("date_from") or None,
        "date_to": request.GET.get("date_to") or None,
        "search": request.GET.get("search", "").strip(),
    }
    graph = build_decision_graph(project=project, **filters)
    return render(
        request,
        "analysis/research_knowledge_graph.html",
        {
            "project": project,
            "graph": graph,
            "graph_json": json.dumps(graph),
            "filters": filters,
        },
    )


@login_required
def research_hypothesis_lab(request, pk=None):
    project = _owned_project(request, pk) if pk is not None else None
    initial = {
        "title": project.title if project else "Порівняння актуальних рішень",
        "research_question": project.research_question if project else "Чи різняться результати між досліджуваними групами?",
        "legal_topic": project.legal_topic if project else "",
        "article": project.article if project else "",
        "comparison_group": project.courts if project else "",
        "outcome_variable": "outcome",
        "minimum_sample_size": 20,
    }
    result = None
    form = HypothesisForm(request.POST or None, initial=initial)
    if request.method == "POST" and form.is_valid():
        result = evaluate_research_hypothesis(form.cleaned_data, project=project)
    return render(
        request,
        "analysis/research_hypothesis_lab.html",
        {
            "project": project,
            "form": form,
            "result": result,
            "page_title": "Гіпотезна лабораторія",
        },
    )


@login_required
def research_assistant(request, pk=None):
    project = _owned_project(request, pk) if pk is not None else None
    filters = {
        "article": request.GET.get("article", "").strip(),
        "court": request.GET.get("court", "").strip(),
        "date_from": request.GET.get("date_from") or None,
        "date_to": request.GET.get("date_to") or None,
    }
    assistant_data = build_research_assistant(project=project, **filters)
    return render(
        request,
        "analysis/research_assistant.html",
        {
            "project": project,
            "assistant": assistant_data,
        },
    )


@login_required
def research_project_list(request):
    projects = ResearchProject.objects.filter(owner=request.user).prefetch_related(
        "analysis_runs"
    )
    return render(request, "analysis/research_project_list.html", {"projects": projects})


@login_required
def research_project_create(request):
    form = ResearchProjectForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        project = form.save(commit=False)
        project.owner = request.user
        project.save()
        messages.success(request, "Дослідницький проєкт створено.")
        return redirect("research-project-detail", pk=project.pk)
    return render(
        request,
        "analysis/research_project_form.html",
        {"form": form, "page_title": "Нове дослідження"},
    )


@login_required
def research_project_detail(request, pk):
    project = _owned_project(request, pk)
    runs = list(project.analysis_runs.all()[:50])
    decision_ids = {
        int(case_id)
        for run in runs
        for case_id in run.case_ids
        if str(case_id).isdigit()
    }
    current_fingerprints = dict(
        CourtDecision.objects.filter(pk__in=decision_ids).values_list("pk", "fingerprint")
    )
    run_reproducibility = {}
    run_items = []
    for run in runs:
        changed = 0
        unavailable = 0
        for item in run.input_snapshot:
            manifest = item.get("_manifest", {})
            if not manifest:
                continue
            current = current_fingerprints.get(manifest.get("decision_id"))
            if current is None:
                unavailable += 1
            elif current != manifest.get("fingerprint"):
                changed += 1
        run_reproducibility[run.pk] = {
            "changed": changed,
            "unavailable": unavailable,
            "has_snapshot": bool(run.input_snapshot),
        }
        reviews = {
            f"{review.case_a_id}|{review.case_b_id}": review
            for review in run.discrepancy_reviews.all()
        }
        run_items.append(
            {
                "run": run,
                "discrepancies": [
                    {
                        "pair": pair,
                        "review": reviews.get(
                            f"{pair.get('caseAId')}|{pair.get('caseBId')}"
                        ),
                        "form": DiscrepancyReviewForm(
                            instance=reviews.get(
                                f"{pair.get('caseAId')}|{pair.get('caseBId')}"
                            )
                        ),
                    }
                    for pair in run.result.get("candidateDiscrepancies", [])
                ]
                if isinstance(run.result, dict)
                else [],
            }
        )
    return render(
        request,
        "analysis/research_project_detail.html",
        {
            "project": project,
            "runs": runs,
            "run_items": run_items,
            "run_reproducibility": run_reproducibility,
        },
    )


@login_required
def research_project_edit(request, pk):
    project = _owned_project(request, pk)
    form = ResearchProjectForm(request.POST or None, instance=project)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Налаштування дослідження збережено.")
        return redirect("research-project-detail", pk=project.pk)
    return render(
        request,
        "analysis/research_project_form.html",
        {"form": form, "page_title": "Редагування дослідження", "project": project},
    )


@login_required
@require_POST
def research_project_duplicate(request, pk):
    original = _owned_project(request, pk)
    duplicate = ResearchProject(owner=request.user)
    for field in PROJECT_FIELDS:
        setattr(duplicate, field, getattr(original, field))
    duplicate.title = f"{original.title} — копія"
    duplicate.pk = None
    duplicate.save()
    messages.success(request, "Дослідницький проєкт скопійовано.")
    return redirect("research-project-edit", pk=duplicate.pk)


@login_required
def research_project_delete(request, pk):
    project = _owned_project(request, pk)
    if request.method == "POST":
        project.delete()
        messages.success(request, "Проєкт видалено; збережені запуски аналізу залишилися в історії.")
        return redirect("research-project-list")
    return render(
        request,
        "analysis/research_project_confirm_delete.html",
        {"project": project},
    )


@login_required
def compare_project_runs(request, pk):
    project = _owned_project(request, pk)
    runs = list(
        project.analysis_runs.filter(status=AnalysisRun.Status.COMPLETED).order_by(
            "-created_at"
        )[:50]
    )
    selected = {}
    error_message = ""
    if request.GET.get("run_a") or request.GET.get("run_b"):
        try:
            selected = {
                "a": next(run for run in runs if run.pk == int(request.GET["run_a"])),
                "b": next(run for run in runs if run.pk == int(request.GET["run_b"])),
            }
        except (KeyError, ValueError, StopIteration):
            error_message = "Оберіть два завершені запуски цього дослідження."
    comparison = None
    if selected:
        run_a = selected["a"]
        run_b = selected["b"]
        case_ids_a = {str(value) for value in run_a.case_ids}
        case_ids_b = {str(value) for value in run_b.case_ids}
        metrics_a = run_a.result.get("metrics", {})
        metrics_b = run_b.result.get("metrics", {})
        comparison = {
            "run_a": run_a,
            "run_b": run_b,
            "criteria_changed": run_a.criteria != run_b.criteria,
            "added_case_ids": sorted(case_ids_b - case_ids_a),
            "removed_case_ids": sorted(case_ids_a - case_ids_b),
            "metrics": [
                (key, metrics_a.get(key), metrics_b.get(key))
                for key in sorted(set(metrics_a) | set(metrics_b))
            ],
            "methodology_changed": run_a.methodology_version != run_b.methodology_version,
            "digest_changed": run_a.data_digest != run_b.data_digest,
        }
    return render(
        request,
        "analysis/research_run_compare.html",
        {
            "project": project,
            "runs": runs,
            "comparison": comparison,
            "error_message": error_message,
        },
    )


@login_required
def analysis_report_csv(request, project_pk, run_pk):
    project = _owned_project(request, project_pk)
    run = get_object_or_404(
        AnalysisRun,
        pk=run_pk,
        research_project=project,
        status=AnalysisRun.Status.COMPLETED,
    )
    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="jurimetrics-run-{run.pk}.csv"'
    response.write("\ufeff")
    writer = csv.writer(response)

    def safe(value):
        text = "" if value is None else str(value)
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else text

    writer.writerow(("JuriMetrics evidence report",))
    writer.writerow(("Research project", safe(run.research_project_title_snapshot)))
    writer.writerow(("Research question", safe(run.criteria.get("research_question", ""))))
    writer.writerow(("Analysis run", run.pk))
    writer.writerow(("Executed at", run.created_at.isoformat()))
    writer.writerow(("Methodology version", safe(run.methodology_version)))
    writer.writerow(("Service version", safe(run.service_version)))
    writer.writerow(("Application version", safe(run.application_version)))
    writer.writerow(("Sample size", run.sample_size))
    writer.writerow(("Eligible sample size", run.eligible_sample_size))
    writer.writerow(("Input SHA-256", run.data_digest))
    if run.criteria.get("contains_synthetic"):
        writer.writerow(("DATA WARNING", "Synthetic demonstration data is included; not real court decisions."))
    writer.writerow(())
    writer.writerow(("Configuration key", "Value"))
    for key, value in sorted(run.criteria.items()):
        writer.writerow((safe(key), safe(json.dumps(value, ensure_ascii=False, sort_keys=True))))
    writer.writerow(())
    writer.writerow(("Metric", "Value"))
    for key, value in sorted(run.result.get("metrics", {}).items()):
        writer.writerow((safe(key), safe(json.dumps(value, ensure_ascii=False, sort_keys=True))))
    writer.writerow(())
    writer.writerow(("Warnings",))
    for warning in run.warnings:
        writer.writerow((safe(warning),))
    writer.writerow(())
    writer.writerow(("Candidate discrepancy", "Case A", "Outcome A", "Case B", "Outcome B", "Similarity", "Shared", "Differing", "Unknown", "Review status", "Review reason"))
    reviews = {
        (review.case_a_id, review.case_b_id): review
        for review in run.discrepancy_reviews.all()
    }
    for pair in run.result.get("candidateDiscrepancies", []):
        review = reviews.get((str(pair.get("caseAId")), str(pair.get("caseBId"))))
        writer.writerow(
            (
                "Human review required",
                safe(pair.get("caseAId")),
                safe(pair.get("outcomeA")),
                safe(pair.get("caseBId")),
                safe(pair.get("outcomeB")),
                safe(pair.get("similarity")),
                safe(", ".join(pair.get("sharedFeatures", []))),
                safe(", ".join(pair.get("differingFeatures", []))),
                safe(", ".join(pair.get("unknownFeatures", []))),
                safe(review.get_status_display() if review else "Не переглянуто"),
                safe(review.reason if review else ""),
            )
        )
    writer.writerow(())
    writer.writerow(
        (
            "Decision ID",
            "Case number",
            "Source identifier",
            "Source URL",
            "Source name",
            "Import batch ID",
            "Synthetic",
            "Record fingerprint at analysis",
        )
    )
    for item in run.input_snapshot:
        manifest = item.get("_manifest", {})
        writer.writerow(
            (
                safe(item.get("id")),
                safe(manifest.get("case_number")),
                safe(manifest.get("source_identifier")),
                safe(manifest.get("source_url")),
                safe(manifest.get("source_name")),
                safe(manifest.get("import_batch_id")),
                safe(manifest.get("is_synthetic")),
                safe(manifest.get("fingerprint")),
            )
        )
    return response


@login_required
@require_POST
def review_candidate_discrepancy(request, project_pk, run_pk):
    project = _owned_project(request, project_pk)
    run = get_object_or_404(
        AnalysisRun,
        pk=run_pk,
        research_project=project,
        status=AnalysisRun.Status.COMPLETED,
    )
    case_a_id = request.POST.get("case_a_id", "")
    case_b_id = request.POST.get("case_b_id", "")
    exists = any(
        str(pair.get("caseAId")) == case_a_id
        and str(pair.get("caseBId")) == case_b_id
        for pair in run.result.get("candidateDiscrepancies", [])
    )
    if not exists:
        return HttpResponseBadRequest("Цю пару не знайдено серед кандидатів збереженого запуску.")
    review = DiscrepancyReview.objects.filter(
        analysis_run=run,
        case_a_id=case_a_id,
        case_b_id=case_b_id,
    ).first() or DiscrepancyReview(
        analysis_run=run,
        case_a_id=case_a_id,
        case_b_id=case_b_id,
    )
    form = DiscrepancyReviewForm(request.POST, instance=review)
    if form.is_valid():
        review = form.save(commit=False)
        review.reviewer = request.user
        review.save()
        messages.success(request, "Статус перевірки збережено.")
    else:
        messages.error(request, "Статус не збережено: " + " ".join(
            str(error) for errors in form.errors.values() for error in errors
        ))
    return redirect("research-project-detail", pk=project.pk)


@login_required
@require_POST
def reproduce_analysis_run(request, project_pk, run_pk):
    project = _owned_project(request, project_pk)
    original = get_object_or_404(
        AnalysisRun,
        pk=run_pk,
        research_project=project,
        status=AnalysisRun.Status.COMPLETED,
    )
    payload = {
        "methodologyVersion": original.methodology_version,
        "similarityThreshold": original.criteria.get("similarity_threshold", 0.8),
        "cases": [
            {key: value for key, value in item.items() if key != "_manifest"}
            for item in original.input_snapshot
        ],
    }
    try:
        result = analyze_cases(payload)
    except AnalyticsServiceError as exc:
        AnalysisRun.objects.create(
            criteria=original.criteria,
            case_ids=original.case_ids,
            input_snapshot=original.input_snapshot,
            data_digest=original.data_digest,
            methodology_version=original.methodology_version,
            status=AnalysisRun.Status.FAILED,
            sample_size=original.sample_size,
            result={"error": exc.code},
            warnings=[exc.message],
            research_project=project,
            research_project_title_snapshot=original.research_project_title_snapshot,
            application_version=original.application_version,
            reproduced_from=original,
        )
        messages.error(request, f"Повторний розрахунок не завершився: {exc.message}")
    else:
        AnalysisRun.objects.create(
            criteria=original.criteria,
            case_ids=original.case_ids,
            input_snapshot=original.input_snapshot,
            data_digest=original.data_digest,
            methodology_version=result["methodologyVersion"],
            service_version=result["serviceVersion"],
            status=AnalysisRun.Status.COMPLETED,
            sample_size=result["sampleSize"],
            eligible_sample_size=result["eligibleSampleSize"],
            result=result,
            warnings=result["warnings"],
            exclusions=result["exclusions"],
            research_project=project,
            research_project_title_snapshot=original.research_project_title_snapshot,
            application_version=original.application_version,
            reproduced_from=original,
        )
        messages.success(request, "Аналіз повторено зі збереженого знімка входу.")
    return redirect("research-project-detail", pk=project.pk)


@login_required
def analysis_sensitivity(request, project_pk, run_pk):
    project = _owned_project(request, project_pk)
    original = get_object_or_404(
        AnalysisRun,
        pk=run_pk,
        research_project=project,
        status=AnalysisRun.Status.COMPLETED,
    )
    form = SensitivityForm(request.POST or None)
    error_message = ""
    if request.method == "POST" and form.is_valid():
        if not original.input_snapshot:
            error_message = "Для збереженого запуску відсутній знімок входу; повторний аналіз неможливий."
        elif len(original.input_snapshot) > settings.ANALYTICS_SENSITIVITY_MAX_CASES:
            error_message = "Вибірка завелика для пакетної перевірки чутливості."
        else:
            snapshot = original.input_snapshot
            cases = [
                {key: value for key, value in item.items() if key != "_manifest"}
                for item in snapshot
            ]
            group_id = uuid.uuid4().hex
            pending_runs = []
            try:
                for threshold in form.cleaned_data["thresholds"]:
                    payload = {
                        "methodologyVersion": original.methodology_version,
                        "similarityThreshold": float(threshold),
                        "cases": cases,
                    }
                    result = analyze_cases(payload)
                    criteria = {
                        **original.criteria,
                        "similarity_threshold": float(threshold),
                        "sensitivity_group": group_id,
                        "sensitivity_parent_run": original.pk,
                    }
                    digest_input = {
                        "analysis_request": payload,
                        "input_snapshot": snapshot,
                        "criteria": criteria,
                    }
                    digest = hashlib.sha256(
                        json.dumps(
                            digest_input, ensure_ascii=False, sort_keys=True
                        ).encode("utf-8")
                    ).hexdigest()
                    pending_runs.append((criteria, digest, result))
            except AnalyticsServiceError as exc:
                error_message = (
                    f"Перевірку чутливості не завершено; результати цього запуску не збережені: {exc.message}"
                )
            else:
                with transaction.atomic():
                    for criteria, digest, result in pending_runs:
                        AnalysisRun.objects.create(
                            criteria=criteria,
                            case_ids=original.case_ids,
                            input_snapshot=snapshot,
                            data_digest=digest,
                            methodology_version=result["methodologyVersion"],
                            service_version=result["serviceVersion"],
                            status=AnalysisRun.Status.COMPLETED,
                            sample_size=result["sampleSize"],
                            eligible_sample_size=result["eligibleSampleSize"],
                            result=result,
                            warnings=result["warnings"],
                            exclusions=result["exclusions"],
                            research_project=project,
                            research_project_title_snapshot=project.title,
                            application_version=original.application_version,
                        )
                return redirect(
                    f"{request.path}?group={group_id}"
                )
    group_id = request.GET.get("group", "")
    sensitivity_runs = []
    if group_id and len(group_id) == 32 and all(
        character in "0123456789abcdef" for character in group_id
    ):
        sensitivity_runs = [
            run
            for run in project.analysis_runs.filter(status=AnalysisRun.Status.COMPLETED)[:100]
            if run.criteria.get("sensitivity_group") == group_id
        ]
    signatures = {
        (
            run.eligible_sample_size,
            run.result.get("metrics", {}).get("normalizedEntropy"),
            run.result.get("metrics", {}).get("pairwiseDisagreement"),
        )
        for run in sensitivity_runs
    }
    return render(
        request,
        "analysis/research_sensitivity.html",
        {
            "project": project,
            "original": original,
            "form": form,
            "error_message": error_message,
            "sensitivity_runs": sensitivity_runs,
            "group_id": group_id if sensitivity_runs else "",
            "sensitivity_sensitive": len(signatures) > 1,
        },
    )
