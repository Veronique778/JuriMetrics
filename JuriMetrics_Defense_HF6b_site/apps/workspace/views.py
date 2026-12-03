from urllib.parse import urlencode

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView, PasswordChangeView
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import HttpResponseBadRequest, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse, reverse_lazy
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .guest_history_v17 import transfer_guest_searches
from .forms import JuriAuthenticationForm, JuriRegistrationForm, ProfileForm
from .models import SavedActivity, WorkspacePreferences
from .services import REPLAY_ROUTES, capture_activity
from .suggestions import suggest


class AccountLoginView(LoginView):
    template_name = "workspace/login.html"
    authentication_form = JuriAuthenticationForm
    redirect_authenticated_user = True

    def form_valid(self, form):
        response = super().form_valid(form)
        transfer_guest_searches(self.request)
        return response


class AccountPasswordChangeView(PasswordChangeView):
    template_name = "workspace/password_change.html"
    success_url = reverse_lazy("workspace:profile")

    def form_valid(self, form):
        messages.success(self.request, "Пароль успішно змінено.")
        return super().form_valid(form)


@require_http_methods(["GET", "POST"])
def register(request):
    if request.user.is_authenticated:
        return redirect("workspace:home")
    form = JuriRegistrationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        login(request, user)
        transfer_guest_searches(request)
        messages.success(request, "Ласкаво просимо до JuriMetrics! Історія доступна лише вам.")
        return redirect("workspace:home")
    return render(request, "workspace/register.html", {"form": form})


@login_required
@require_GET
def home(request):
    qs = SavedActivity.objects.filter(user=request.user)
    recent = list(qs[:8])
    kind_labels = dict(SavedActivity.Kind.choices)
    kinds = [dict(row, label=kind_labels.get(row["kind"], row["kind"]))
             for row in qs.values("kind").annotate(total=Count("id")).order_by("kind")]
    favorites = list(qs.filter(favorite=True)[:5])
    prefs, _ = WorkspacePreferences.objects.get_or_create(user=request.user)
    return render(request, "workspace/home.html", {
        "recent": recent, "kinds": kinds, "favorites": favorites,
        "total": qs.count(), "prefs": prefs,
    })


@login_required
@require_GET
def history(request):
    selected = request.GET.get("kind", "")
    if selected and selected not in SavedActivity.Kind.values:
        return HttpResponseBadRequest("Невідома категорія")
    qs = SavedActivity.objects.filter(user=request.user)
    if selected:
        qs = qs.filter(kind=selected)
    if request.GET.get("favorite") == "1":
        qs = qs.filter(favorite=True)
    search_text = request.GET.get("q", "").strip()[:120]
    if search_text:
        qs = qs.filter(Q(title__icontains=search_text) | Q(query__icontains=search_text))
    paginator = Paginator(qs, 16)
    page_obj = paginator.get_page(request.GET.get("page"))
    return render(request, "workspace/history.html", {
        "page_obj": page_obj, "selected": selected,
        "favorites_only": request.GET.get("favorite") == "1",
        "history_query": search_text,
        "categories": SavedActivity.Kind.choices,
        "history_count": SavedActivity.objects.filter(user=request.user).count(),
    })


@login_required
@require_POST
def toggle_favorite(request, pk):
    item = get_object_or_404(SavedActivity, pk=pk, user=request.user)
    item.favorite = not item.favorite
    item.save(update_fields=("favorite",))
    return redirect("workspace:history")


@login_required
@require_POST
def delete_activity(request, pk):
    item = get_object_or_404(SavedActivity, pk=pk, user=request.user)
    item.delete()
    messages.success(request, "Запис видалено з особистої історії.")
    return redirect("workspace:history")


@login_required
@require_POST
def clear_history(request):
    category = request.POST.get("kind", "")
    if category and category not in SavedActivity.Kind.values:
        return HttpResponseBadRequest("Невідома категорія")
    records = SavedActivity.objects.filter(user=request.user)
    if category:
        records = records.filter(kind=category)
    count, _ = records.delete()
    messages.success(request, "Особисту історію очищено.")
    return redirect("workspace:history")


@login_required
@require_GET
def replay(request, pk):
    # Private identifier instead of leaking the original case text into a URL.
    item = get_object_or_404(SavedActivity, pk=pk, user=request.user)
    if item.kind == SavedActivity.Kind.UNCERTAINTY:
        # This report takes only public scope/cohort parameters (no private narrative).
        return redirect(reverse(REPLAY_ROUTES[item.kind]) + "?" + urlencode({
            key: value for key, value in item.parameters.items() if key in ("scope", "cohort")
        }))
    if (item.kind == SavedActivity.Kind.JURIMETRY
            and not item.parameters.get("case_ids") and not item.parameters.get("analysis_run")):
        # Legacy v13-v16 analyses used a different form and must replay there.
        return redirect(reverse("analysis") + "?restore=" + str(item.pk))
    return redirect(reverse(REPLAY_ROUTES[item.kind]) + "?restore=" + str(item.pk))


@login_required
@require_http_methods(["GET", "POST"])
def profile(request):
    prefs, _ = WorkspacePreferences.objects.get_or_create(user=request.user)
    form = ProfileForm(request.POST or None, instance=request.user)
    if request.method == "POST" and form.is_valid():
        form.save()
        prefs.save_history = request.POST.get("save_history") == "on"
        prefs.save(update_fields=("save_history", "updated_at"))
        messages.success(request, "Налаштування збережено.")
        return redirect("workspace:profile")
    return render(request, "workspace/profile.html", {"form": form, "prefs": prefs})


@require_GET
def suggestions(request):
    text = request.GET.get("q", "")
    if len(text) > 160:
        return JsonResponse({"items": [], "error": "Запит надто довгий"}, status=400)
    response = JsonResponse({"items": suggest(text), "note": "Підказки є тематичними гіпотезами, а не юридичними висновками."})
    response["Cache-Control"] = "private, max-age=15"
    response["X-Content-Type-Options"] = "nosniff"
    return response


@login_required
@require_GET
def export_history(request):
    """User-scoped JSON archive; no data of other accounts and no user passwords."""
    items = list(SavedActivity.objects.filter(user=request.user).values(
        "kind", "title", "query", "parameters", "result_count", "visits",
        "favorite", "created_at", "last_used_at",
    )[:1001])
    response = JsonResponse({
        "format": "jurimetrics-personal-history-1", "exported": min(len(items), 1000),
        "truncated": len(items) > 1000, "items": items[:1000],
    }, json_dumps_params={"ensure_ascii": False})
    response["Content-Disposition"] = 'attachment; filename="jurimetrics-my-history.json"'
    response["Cache-Control"] = "private, no-store"
    return response


@login_required
@require_POST
def import_history(request):
    """Import only the current user's history; never trust user IDs in JSON."""
    from .portability import (MAX_UPLOAD_BYTES, ImportValidationError,
                              prepare_history_import, import_history_for_user)
    uploaded = request.FILES.get('file')
    if uploaded is None or uploaded.size > MAX_UPLOAD_BYTES:
        messages.error(request, 'Оберіть JSON-файл розміром до 512 КБ.')
        return redirect('workspace:history')
    try:
        prepared = prepare_history_import(uploaded.read(MAX_UPLOAD_BYTES + 1))
        added, skipped = import_history_for_user(request.user, prepared)
    except ImportValidationError as exc:
        messages.error(request, str(exc))
    else:
        messages.success(request, f'Імпортовано {added} записів, пропущено повторів: {skipped}.')
    return redirect('workspace:history')


@login_required
@require_POST
def save_case(request, pk):
    """Explicitly save this case number to the current user's private favorites."""
    from decisions.models import CourtDecision

    decision = get_object_or_404(CourtDecision, pk=pk)
    case_number = decision.case_number.strip()
    if not case_number:
        return HttpResponseBadRequest("У рішення відсутній номер справи.")
    item = capture_activity(request, SavedActivity.Kind.SEARCH,
                            {"mode": "number", "case_number": case_number}, explicit=True)
    SavedActivity.objects.filter(pk=item.pk, user=request.user).update(favorite=True)
    messages.success(request, "Справу додано до особистого обраного.")
    return redirect("decision-detail", pk=decision.pk)
