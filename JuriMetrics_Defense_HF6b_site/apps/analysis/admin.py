from django.contrib import admin

from analysis.models import AnalysisRun, DiscrepancyReview, ResearchProject


@admin.register(ResearchProject)
class ResearchProjectAdmin(admin.ModelAdmin):
    list_display = ("title", "owner", "article", "created_at", "updated_at")
    search_fields = ("title", "research_question", "owner__username")
    list_filter = ("created_at", "updated_at")


@admin.register(AnalysisRun)
class AnalysisRunAdmin(admin.ModelAdmin):
    list_display = (
        "created_at",
        "status",
        "methodology_version",
        "sample_size",
        "eligible_sample_size",
    )
    list_filter = ("status", "methodology_version", "created_at")
    readonly_fields = (
        "criteria",
        "case_ids",
        "input_snapshot",
        "data_digest",
        "methodology_version",
        "service_version",
        "status",
        "sample_size",
        "eligible_sample_size",
        "result",
        "warnings",
        "exclusions",
        "research_project",
        "research_project_title_snapshot",
        "application_version",
        "reproduced_from",
        "created_at",
    )


@admin.register(DiscrepancyReview)
class DiscrepancyReviewAdmin(admin.ModelAdmin):
    list_display = ("analysis_run", "case_a_id", "case_b_id", "status", "reviewer", "updated_at")
    list_filter = ("status", "updated_at")
    search_fields = ("case_a_id", "case_b_id", "reason", "reviewer__username")
    readonly_fields = (
        "analysis_run",
        "case_a_id",
        "case_b_id",
        "status",
        "reason",
        "reviewer",
        "created_at",
        "updated_at",
    )