from django.core.exceptions import ValidationError
from django.db import models
from django.db.models import Q

from core.validators import normalize_feature_map

class VerificationStatus(models.TextChoices):
    UNVERIFIED = "unverified", "Не перевірено"
    VERIFIED = "verified", "Перевірено"
    NEEDS_REVIEW = "needs_review", "Потребує перевірки"


class CourtCase(models.Model):
    external_id = models.CharField("Зовнішній ідентифікатор", max_length=160, blank=True)
    case_number = models.CharField("Номер справи", max_length=120, db_index=True)
    category = models.CharField("Категорія справи", max_length=160, blank=True)
    court_name = models.CharField("Суд", max_length=255, blank=True)
    jurisdiction = models.CharField("Юрисдикція", max_length=100, default="Україна")
    article = models.CharField("Стаття", max_length=100, blank=True, db_index=True)
    article_part = models.CharField("Частина статті", max_length=80, blank=True)
    circumstances = models.TextField("Обставини", blank=True)
    features = models.JSONField("Структуровані ознаки", default=dict, blank=True)
    event_date = models.DateField("Дата події", null=True, blank=True)
    proceeding_date = models.DateField("Дата провадження", null=True, blank=True)
    verification_status = models.CharField(
        "Статус перевірки",
        max_length=20,
        choices=VerificationStatus.choices,
        default=VerificationStatus.UNVERIFIED,
    )
    created_at = models.DateTimeField("Створено", auto_now_add=True)
    updated_at = models.DateTimeField("Оновлено", auto_now=True)

    class Meta:
        ordering = ("case_number",)
        indexes = [models.Index(fields=("article", "article_part"))]
        constraints = [
            models.UniqueConstraint(
                fields=("external_id",),
                condition=~Q(external_id=""),
                name="case_external_id_unique_when_set",
            )
        ]
        verbose_name = "Справа"
        verbose_name_plural = "Справи"

    @property
    def completeness_percent(self):
        fields = (
            self.external_id,
            self.court_name,
            self.category,
            self.article,
            self.circumstances,
            self.event_date,
            self.proceeding_date,
            self.verification_status == VerificationStatus.VERIFIED,
        )
        completed = sum(bool(value) for value in fields)
        return round(completed * 100 / len(fields))

    def clean(self):
        _, errors = normalize_feature_map(self.features)
        if errors:
            raise ValidationError({"features": errors})

    def __str__(self):
        return self.case_number