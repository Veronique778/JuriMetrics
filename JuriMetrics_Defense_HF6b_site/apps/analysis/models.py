from django.conf import settings
from django.db import models


class ResearchProject(models.Model):
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="jurimetrics_research_projects",
    )
    title = models.CharField("Назва дослідження", max_length=200)
    description = models.TextField("Опис", blank=True)
    research_question = models.TextField("Дослідницьке питання", blank=True)
    legal_topic = models.CharField("Правова тема", max_length=200, blank=True)
    article = models.CharField("Стаття", max_length=100, blank=True)
    date_from = models.DateField("Дата від", null=True, blank=True)
    date_to = models.DateField("Дата до", null=True, blank=True)
    courts = models.TextField("Суди або регіони", blank=True)
    factual_criteria = models.TextField("Фактичні критерії", blank=True)
    procedural_criteria = models.TextField("Процесуальні критерії", blank=True)
    inclusion_rules = models.TextField("Правила включення", blank=True)
    exclusion_rules = models.TextField("Правила виключення", blank=True)
    similarity_threshold = models.DecimalField(
        "Поріг подібності",
        max_digits=3,
        decimal_places=2,
        default=0.80,
    )
    outcome_categories = models.TextField("Категорії результатів", blank=True)
    selected_case_ids = models.JSONField(default=list, blank=True)
    analysis_config = models.JSONField(default=dict, blank=True)
    notes_and_findings = models.TextField("Нотатки та висновки", blank=True)
    created_at = models.DateTimeField("Створено", auto_now_add=True)
    updated_at = models.DateTimeField("Оновлено", auto_now=True)

    class Meta:
        ordering = ("-updated_at", "-pk")
        indexes = [models.Index(fields=("owner", "-updated_at"))]
        verbose_name = "Дослідницький проєкт"
        verbose_name_plural = "Дослідницькі проєкти"

    def __str__(self):
        return self.title


class AnalysisRun(models.Model):
    class Status(models.TextChoices):
        COMPLETED = "completed", "Завершено"
        FAILED = "failed", "Помилка"

    criteria = models.JSONField(default=dict)
    case_ids = models.JSONField(default=list)
    input_snapshot = models.JSONField(default=list)
    data_digest = models.CharField(max_length=64, blank=True)
    methodology_version = models.CharField(max_length=40)
    service_version = models.CharField(max_length=80, blank=True)
    status = models.CharField(max_length=12, choices=Status.choices)
    sample_size = models.PositiveIntegerField(default=0)
    eligible_sample_size = models.PositiveIntegerField(default=0)
    result = models.JSONField(default=dict, blank=True)
    warnings = models.JSONField(default=list, blank=True)
    exclusions = models.JSONField(default=dict, blank=True)
    research_project = models.ForeignKey(
        ResearchProject,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="analysis_runs",
    )
    research_project_title_snapshot = models.CharField(max_length=200, blank=True)
    application_version = models.CharField(max_length=80, default="development")
    reproduced_from = models.ForeignKey(
        "self",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="reproductions",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-created_at",)
        verbose_name = "Аналітичний запуск"
        verbose_name_plural = "Аналітичні запуски"


class DiscrepancyReview(models.Model):
    class Status(models.TextChoices):
        UNREVIEWED = "unreviewed", "Не переглянуто"
        UNDER_REVIEW = "under_review", "На розгляді"
        EXPLAINED = "explained", "Пояснено відмінностями"
        NEEDS_INVESTIGATION = "needs_investigation", "Потребує подальшої перевірки"
        NOT_COMPARABLE = "not_comparable", "Не є порівнюваними"

    analysis_run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.CASCADE,
        related_name="discrepancy_reviews",
    )
    case_a_id = models.CharField(max_length=80)
    case_b_id = models.CharField(max_length=80)
    status = models.CharField(
        max_length=24,
        choices=Status.choices,
        default=Status.UNREVIEWED,
    )
    reason = models.TextField(blank=True)
    reviewer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="jurimetrics_discrepancy_reviews",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("case_a_id", "case_b_id")
        constraints = [
            models.UniqueConstraint(
                fields=("analysis_run", "case_a_id", "case_b_id"),
                name="analysis_discrepancy_review_unique_pair",
            )
        ]
        verbose_name = "Перевірка кандидатної розбіжності"
        verbose_name_plural = "Перевірки кандидатних розбіжностей"

class QuickAnalysisRun(models.Model):
    """Immutable selected-corpus evidence, privately owned independently of projects."""
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
                              related_name='jurimetrics_quick_runs')
    activity = models.OneToOneField('workspace.SavedActivity', null=True, blank=True,
                                   on_delete=models.CASCADE, related_name='analysis_snapshot')
    methodology_version = models.CharField(max_length=80)
    criteria = models.JSONField(default=dict)
    input_snapshot = models.JSONField(default=list)
    data_digest = models.CharField(max_length=64)
    result = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created_at', '-pk')
