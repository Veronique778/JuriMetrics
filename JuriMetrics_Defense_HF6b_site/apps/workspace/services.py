"""Only user-triggered meaningful searches are recorded. Inputs are allowlisted."""
import hashlib
import json
import re

from django.db import transaction
from django.db.models import F
from django.utils import timezone

from .models import SavedActivity, WorkspacePreferences


ALLOWED_FIELDS = {
    "search": ("q", "case_number", "article", "article_part", "court", "judge", "category", "outcome", "date_from", "date_to", "sort", "event", "mode", "demo", "evidence_type", "procedural", "review_refusal", "verification"),
    "jurimetry": ("case_ids", "narrative", "result_hint", "article", "article_part", "date_from", "date_to", "ranking_mode", "verification_filter", "result_limit", "similarity_threshold", "demo", "analysis_run"),
    "intelligence": ("text", "compare_text"),
    "uncertainty": ("scope", "cohort"),
}
REPLAY_ROUTES = {"search": "decision-search", "jurimetry": "quick-jurimetry-v17", "intelligence": "legal-intelligence-v12", "uncertainty": "uncertainty-index-v12"}
MAX_ITEMS_PER_USER = 250
# Keep saved parameters compatible with the 50-selection analysis endpoint.
MAX_SELECTED_DECISIONS = 50
SEARCH_FILTER_FIELDS = ("q", "case_number", "article", "article_part", "court", "judge",
                        "category", "outcome", "date_from", "date_to", "event", "evidence_type",
                        "procedural", "review_refusal", "verification")


def has_meaningful_params(kind, params):
    """Match the inputs that actually select records; mode/sort alone do not."""
    fields = {
        "search": SEARCH_FILTER_FIELDS,
        "jurimetry": ("case_ids", "analysis_run", "narrative", "article", "article_part", "date_from", "date_to"),
        "intelligence": ("text", "compare_text"),
        "uncertainty": ("scope", "cohort"),
    }.get(kind, ())
    return any(params.get(key) for key in fields)


def _selected_ids(values):
    """Store the entire valid selection or reject it; never truncate silently."""
    if hasattr(values, "getlist"):
        raw = values.getlist("case_ids")
    else:
        raw = values.get("case_ids", "")
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    ids = [part.strip() for value in raw for part in str(value).split(",") if part.strip()]
    if len(ids) > MAX_SELECTED_DECISIONS or any((len(value) > 12 or not re.fullmatch(r"-?[0-9]+", value)) for value in ids):
        return ""
    return ",".join(dict.fromkeys(ids))


def sanitize_params(kind, values):
    result = {}
    for key in ALLOWED_FIELDS.get(kind, ()):
        if key == "case_ids":
            selected = _selected_ids(values)
            if selected:
                result[key] = selected
            continue
        value = values.get(key, "")
        if isinstance(value, (list, tuple)):
            value = value[0] if value else ""
        if value is None:
            continue
        if key == "analysis_run":
            candidate = str(value).strip()
            if re.fullmatch(r"[1-9][0-9]{0,17}", candidate):
                result[key] = candidate
            continue
        value = str(value).strip()[:(5000 if key in {"text", "compare_text"} else 2400 if key in {"q", "narrative"} else 150)]
        if value:
            result[key] = value
    return result


def capture_activity(request, kind, values, *, result_count=None, explicit=False):
    """Save an authenticated activity; explicit saves bypass automatic-history preference.

    ``explicit`` is set by a POST action after the user presses Save. Never derive
    it from query parameters or set it for automatic search/analysis capture.
    """
    if not request.user.is_authenticated or kind not in ALLOWED_FIELDS:
        return None
    if not explicit and WorkspacePreferences.objects.filter(user=request.user, save_history=False).exists():
        return None
    params = sanitize_params(kind, values)
    if not has_meaningful_params(kind, params):
        return None
    query = next((params.get(k) for k in ("q", "narrative", "text", "article", "case_number", "event", "court", "date_from", "date_to", "case_ids", "cohort") if params.get(k)), "Дослідження")
    title = " ".join(query.split())[:157] + ("…" if len(" ".join(query.split())) > 157 else "")
    fingerprint = hashlib.sha256(json.dumps(params, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    count = max(0, min(int(result_count), 1_000_000)) if result_count is not None else None
    with transaction.atomic():
        record, created = SavedActivity.objects.get_or_create(
            user=request.user, kind=kind, fingerprint=fingerprint,
            defaults={"title": title, "query": query, "parameters": params, "result_count": count},
        )
        if not created:
            SavedActivity.objects.filter(pk=record.pk).update(
                visits=F('visits') + 1, result_count=count, last_used_at=timezone.now()
            )
        # Restrict stored history to keep the app fast and private.
        excess_ids = list(SavedActivity.objects.filter(user=request.user, favorite=False)
                          .order_by("-last_used_at", "-pk").values_list("pk", flat=True)[MAX_ITEMS_PER_USER:])
        if excess_ids:
            SavedActivity.objects.filter(user=request.user, pk__in=excess_ids).delete()
    return record


def owned_restore(request, kind):
    """Return saved parameters or raise 404; never expose another user's query."""
    from django.http import Http404
    identifier = request.GET.get('restore', '')
    if not identifier or not identifier.isdecimal() or len(identifier) > 12:
        raise Http404("Запит не знайдено")
    if not request.user.is_authenticated:
        raise Http404("Запит не знайдено")
    record = SavedActivity.objects.filter(pk=int(identifier), user=request.user, kind=kind).first()
    if record is None:
        raise Http404("Запит не знайдено")
    return record.parameters
