"""V12 pages: no Java dependency and no database mutation by GET/POST."""
from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.http import HttpResponseBadRequest, JsonResponse
from django.shortcuts import render
from django.urls import reverse
from django.views.decorators.http import require_http_methods

from decisions.models import CourtDecision
from legal_ai.models import LegalRecord
from analysis.narrative_discovery import understand, search_records, MAX_SCAN
from jurimetrics_ai.legal_intelligence_v12 import extract, compare
from jurimetrics_ai.uncertainty_v12 import prepare, MIN_INDEPENDENT
from workspace.services import capture_activity, owned_restore

MAX_DB_ROWS=5000


def _load_synthetic():
    file=Path(settings.BASE_DIR)/"examples"/"v12"/"synthetic_cohort.json"
    return json.loads(file.read_text(encoding="utf-8"))


def _load_verified():
    # Query is bounded. No data written or silently upgraded to verified.
    total=CourtDecision.objects.count()
    if total > MAX_DB_ROWS:
        raise ValueError("Понад 5000 рішень. Для наукової оцінки потрібна фільтрація без усічення корпусу; індекс не обчислено.")
    queryset=CourtDecision.objects.select_related("source", "court_case").order_by("pk")[:MAX_DB_ROWS]
    rows=[]
    for d in queryset:
        features=d.features if isinstance(d.features,dict) else {}
        rows.append({"id":d.pk,"fingerprint":d.fingerprint,"court_case_id":d.court_case_id,
                     "case_verification_status":d.court_case.verification_status if d.court_case else "",
                     "source_synthetic": d.source.is_synthetic if d.source else None,
                     "verification_status":d.verification_status, "source_url":d.source_url,
                     "full_text":d.full_text,"full_text_reviewed":features.get('full_text_reviewed'),
                     "facts_reviewed":features.get('facts_reviewed'),
                     "article":d.article_key or d.article,"article_part":d.part_key or d.article_part,
                     "law_version":features.get('law_version'),
                     "procedural_stage":features.get('procedural_stage'),
                     "facts_group":features.get('facts_group'),
                     "outcome_category":features.get('outcome_category'),
                     "decision_date":d.decision_date.isoformat() if d.decision_date else None,
                     "final_for_analysis":features.get('final_for_analysis')})
    return rows


@login_required
@require_http_methods(["GET", "POST"])
def intelligence_v12(request):
    restored = {}
    if request.method == "GET" and request.GET.get("restore"):
        restored = owned_restore(request, "intelligence")
    first=restored.get("text", request.GET.get("text", ""))[:5000] if request.method == "GET" else ""
    second=restored.get("compare_text", request.GET.get("compare_text", ""))[:5000] if request.method == "GET" else ""
    data=None
    error=""
    candidates_primary=[]
    candidates_preliminary=[]
    corpus_info=None
    if request.method == "POST":
        first=request.POST.get("text", "")
        second=request.POST.get("compare_text", "")
        if len(first) > 30000 or len(second)>30000:
            error="Максимальний розмір кожного тексту — 30 000 символів."
        elif first.strip():
            try:
                data=compare(first,second) if second.strip() else {"left":extract(first),"right":None}
                # Candidate retrieval reuses the established heuristic scorer. Its
                # score is NOT a verified legal-comparability probability.
                profile=understand(first[:2400])
                primary= list(CourtDecision.objects.select_related('source').defer('full_text', 'search_text').order_by('pk')[:MAX_SCAN])
                preliminary=list(LegalRecord.objects.order_by('case_id')[:MAX_SCAN])
                primary_hits, primary_meta=search_records(primary,profile,limit=10)
                prelim_hits, prelim_meta=search_records(preliminary,profile,preliminary=True,limit=10)
                candidates_primary=[{
                    'id':hit.identifier,'score':hit.facts_score,'excerpt':hit.excerpt,
                    'status':hit.source_status,'reason':', '.join(hit.event_labels) or 'Лексичний збіг',
                    'url':reverse('decision-detail', args=[hit.record.pk]),
                } for hit in primary_hits]
                candidates_preliminary=[{
                    'id':hit.identifier,'score':hit.facts_score,'excerpt':hit.excerpt,
                    'status':hit.source_status,'reason':', '.join(hit.event_labels) or 'Лексичний збіг',
                    'url':hit.record.safe_source_url,
                } for hit in prelim_hits]
                capture_activity(request, 'intelligence', request.POST,
                                 result_count=len(candidates_primary)+len(candidates_preliminary))
                corpus_info={
                    'primary_total':CourtDecision.objects.count(),
                    'preliminary_total':LegalRecord.objects.count(),
                    'primary_scanned':primary_meta['scanned'],
                    'preliminary_scanned':prelim_meta['scanned'],
                    'primary_truncated':primary_meta['truncated_scan'] or CourtDecision.objects.count()>MAX_SCAN,
                    'preliminary_truncated':prelim_meta['truncated_scan'] or LegalRecord.objects.count()>MAX_SCAN,
                    'long_query_truncated':len(first)>2400,
                    'found_total':len(candidates_primary)+len(candidates_preliminary),
                }
            except ValueError as exc:
                error=str(exc)
        else:
            error="Введіть опис або фрагмент судового рішення."
    return render(request,"analysis/intelligence_v12.html",{
        "text":first,"compare_text":second,"data":data,"error":error,
        "candidates_primary":candidates_primary,
        "candidates_preliminary":candidates_preliminary,
        "corpus_info":corpus_info,
    })


@login_required
@require_http_methods(["GET"])
def uncertainty_v12(request):
    mode=request.GET.get("scope", "synthetic")
    selected=request.GET.get("cohort", "").strip()
    if mode not in {"verified","synthetic"} or len(selected)>20:
        return HttpResponseBadRequest("Некоректні параметри дослідження.")
    if request.GET.get("cohort") or request.GET.get("scope"):
        capture_activity(request, 'uncertainty', request.GET)
    try:
        records=_load_synthetic() if mode=="synthetic" else _load_verified()
        summary=prepare(records,mode=mode,selected_cohort=selected or None,minimum=MIN_INDEPENDENT)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        if request.GET.get("format") == "json":
            return JsonResponse({"error":str(exc)},status=422)
        return render(request,"analysis/uncertainty_v12.html",{
            "scope":mode,"cohort":selected,"summary":None,"error":str(exc),
            "min_independent":MIN_INDEPENDENT,
        },status=422)
    if request.GET.get("format") == "json":
        # Aggregate report only: no uploaded text, names or source links.
        return JsonResponse(summary,json_dumps_params={"ensure_ascii":False})
    return render(request,"analysis/uncertainty_v12.html",{
        "scope":mode,"cohort":selected,"summary":summary,
        "min_independent":MIN_INDEPENDENT,
    })
