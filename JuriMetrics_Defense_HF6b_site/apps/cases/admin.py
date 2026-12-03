from django.contrib import admin

from cases.models import CourtCase


@admin.register(CourtCase)
class CourtCaseAdmin(admin.ModelAdmin):
    list_display = ("case_number", "article", "category", "court_name", "verification_status")
    list_filter = ("category", "verification_status", "jurisdiction")
    search_fields = ("case_number", "external_id", "article", "court_name")