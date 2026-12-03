import hashlib
import json

from django.core.exceptions import ValidationError
from django.core.validators import URLValidator
from django.db import models
from django.db.models import Q

from cases.models import CourtCase, VerificationStatus
from core.validators import normalize_feature_map
from decisions.normalization import normalize_search_text
from sources.models import DataSource, ImportBatch


class CourtDecision(models.Model):
    court_case = models.ForeignKey(
        CourtCase,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="decisions",
        verbose_name="Справа",
    )
    source = models.ForeignKey(
        DataSource,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="decisions",
        verbose_name="Джерело даних",
    )
    import_batch = models.ForeignKey(
        ImportBatch,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="decisions",
        verbose_name="Пакет імпорту",
    )
    source_identifier = models.CharField("Ідентифікатор у джерелі", max_length=160, blank=True)
    case_number = models.CharField("Номер справи", max_length=120, db_index=True)
    article = models.CharField("Стаття", max_length=100, db_index=True)
    article_key = models.CharField(max_length=120, db_index=True, editable=False)
    article_part = models.CharField("Частина статті", max_length=80, blank=True)
    part_key = models.CharField(max_length=100, blank=True, db_index=True, editable=False)
    category = models.CharField("Категорія", max_length=160, blank=True)
    decision_date = models.DateField("Дата рішення", null=True, blank=True, db_index=True)
    court_name = models.CharField("Суд", max_length=255, blank=True)
    judge_name = models.CharField("Суддя", max_length=255, blank=True)
    circumstances = models.TextField("Обставини", blank=True)
    features = models.JSONField("Структуровані ознаки", default=dict, blank=True)
    procedural_context = models.CharField("Процесуальний контекст", max_length=255, blank=True)
    outcome = models.CharField("Результат", max_length=255, blank=True, db_index=True)
    source_url = models.URLField(
        "Оригінальне джерело",
        max_length=1000,
        blank=True,
        validators=[URLValidator(schemes=("http", "https"))],
    )
    full_text = models.TextField("Текст рішення", blank=True)
    verification_status = models.CharField(
        "Статус перевірки",
        max_length=20,
        choices=VerificationStatus.choices,
        default=VerificationStatus.UNVERIFIED,
    )
    search_text = models.TextField("Нормалізований текст для пошуку", blank=True, editable=False)
    fingerprint = models.CharField(max_length=64, db_index=True, editable=False)
    imported_at = models.DateTimeField("Час імпорту", null=True, blank=True)
    created_at = models.DateTimeField("Створено", auto_now_add=True)
    updated_at = models.DateTimeField("Оновлено", auto_now=True)

    class Meta:
        ordering = ("-decision_date", "case_number")
        indexes = [
            models.Index(fields=("article", "article_part")),
            models.Index(fields=("category", "decision_date")),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=("source", "source_identifier"),
                condition=~Q(source_identifier=""),
                name="decision_source_identifier_unique_when_set",
            )
        ]
        verbose_name = "Судове рішення"
        verbose_name_plural = "Судові рішення"

    def clean(self):
        _, errors = normalize_feature_map(self.features)
        if errors:
            raise ValidationError({"features": errors})
        if self.source_url:
            URLValidator(schemes=("http", "https"))(self.source_url)
        if self.court_case and self.court_case.verification_status != VerificationStatus.VERIFIED:
            raise ValidationError(
                {"court_case": "Можна пов'язувати лише з перевіреною справою."}
            )
        if self.source_url:
            URLValidator(schemes=("http", "https"))(self.source_url)

    def build_fingerprint(self):
        fingerprint_source = json.dumps(
            {
                "case_number": self.case_number,
                "article": self.article,
                "article_part": self.article_part,
                "category": self.category,
                "decision_date": self.decision_date.isoformat() if self.decision_date else "",
                "court_name": self.court_name,
                "judge_name": self.judge_name,
                "circumstances": self.circumstances,
                "procedural_context": self.procedural_context,
                "features": self.features,
                "outcome": self.outcome,
                "source_url": self.source_url,
                "full_text": self.full_text,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()

    def save(self, *args, **kwargs):
        _, errors = normalize_feature_map(self.features)
        if errors:
            raise ValidationError({"features": errors})
        feature_text = " ".join(f"{key} {value}" for key, value in sorted(self.features.items()))
        searchable = (
            self.case_number,
            self.article,
            self.article_part,
            self.category,
            self.court_name,
            self.judge_name,
            self.circumstances,
            feature_text,
            self.procedural_context,
            self.outcome,
            self.full_text,
        )
        self.search_text = normalize_search_text(" ".join(searchable))
        self.article_key = normalize_search_text(self.article)
        self.part_key = normalize_search_text(self.article_part)
        self.fingerprint = self.build_fingerprint()
        if kwargs.get("update_fields") is not None:
            kwargs["update_fields"] = set(kwargs["update_fields"]) | {
                "search_text",
                "article_key",
                "part_key",
                "fingerprint",
            }
        super().save(*args, **kwargs)

    def __str__(self):
        return f"{self.case_number} — {self.article}"

    @property
    def completeness_percent(self):
        fields = (
            self.case_number,
            self.article,
            self.article_part,
            self.category,
            self.decision_date,
            self.court_name,
            self.judge_name,
            self.procedural_context,
            self.outcome,
            self.features,
            self.source_url,
        )
        completed = sum(bool(value) for value in fields)
        return round(completed * 100 / len(fields))