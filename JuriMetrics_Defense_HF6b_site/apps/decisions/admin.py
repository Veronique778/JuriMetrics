from django.contrib import admin

from decisions.models import CourtDecision


@admin.register(CourtDecision)
class CourtDecisionAdmin(admin.ModelAdmin):
    list_display = (
        "case_number",
        "article",
        "decision_date",
        "court_name",
        "outcome",
        "verification_status",
    )
    list_filter = ("article", "category", "verification_status", "decision_date")
    search_fields = ("case_number", "source_identifier", "court_name", "search_text")
    readonly_fields = ("search_text", "fingerprint", "created_at", "updated_at", "imported_at")