from django.contrib import admin

from sources.models import DataSource, ImportBatch, SourceRegistryEntry


@admin.register(SourceRegistryEntry)
class SourceRegistryEntryAdmin(admin.ModelAdmin):
    list_display = (
        "name",
        "institution",
        "source_type",
        "availability",
        "retrieval_status",
        "links_checked_at",
        "last_retrieval_attempt",
        "last_successful_retrieval",
    )
    list_filter = ("source_type", "availability", "access_method", "retrieval_status")
    search_fields = ("name", "institution", "notes", "usage_terms")


@admin.register(DataSource)
class DataSourceAdmin(admin.ModelAdmin):
    list_display = ("name", "dataset_version", "is_synthetic", "last_import_at")
    list_filter = ("is_synthetic",)
    search_fields = ("name", "url", "dataset_version")


@admin.register(ImportBatch)
class ImportBatchAdmin(admin.ModelAdmin):
    list_display = (
        "source",
        "original_filename",
        "import_format",
        "status",
        "processed_count",
        "accepted_count",
        "rejected_count",
        "duplicate_count",
        "imported_at",
    )
    list_filter = ("status", "import_format", "imported_at")
    search_fields = ("original_filename", "source__name", "dataset_version")
    readonly_fields = (
        "source",
        "uploaded_by",
        "original_filename",
        "dataset_version",
        "import_format",
        "status",
        "processed_count",
        "accepted_count",
        "rejected_count",
        "duplicate_count",
        "errors",
        "manifest",
        "imported_at",
    )