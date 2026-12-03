
from django.conf import settings
from django.core.validators import URLValidator
from django.db import models


class SourceRegistryEntry(models.Model):
    class SourceType(models.TextChoices):
        DECISION_REGISTER = "decision_register", "Реєстр судових рішень"
        OPEN_DATA = "open_data", "Відкриті дані"
        INSTITUTIONAL_INFORMATION = "institutional_information", "Інформація установи"

    class AccessMethod(models.TextChoices):
        MANUAL_PORTAL = "manual_portal", "Ручний доступ до порталу"
        DATASET_CATALOG = "dataset_catalog", "Каталог набору даних"
        REFERENCE_ONLY = "reference_only", "Довідковий ресурс"

    class Availability(models.TextChoices):
        RESTRICTED = "restricted", "Доступ обмежений правилами"
        CATALOG_ONLY = "catalog_only", "Доступна сторінка каталогу"
        REFERENCE_ONLY = "reference_only", "Лише довідкова інформація"
        UNKNOWN = "unknown", "Поточний стан не перевірено"

    class RetrievalStatus(models.TextChoices):
        NOT_ATTEMPTED = "not_attempted", "Отримання не виконувалось"
        SUCCEEDED = "succeeded", "Отримання підтверджено"
        FAILED = "failed", "Остання спроба невдала"

    slug = models.SlugField(unique=True)
    name = models.CharField("Назва джерела", max_length=200)
    institution = models.CharField("Установа", max_length=200)
    source_type = models.CharField(
        "Тип джерела", max_length=32, choices=SourceType.choices
    )
    homepage_url = models.URLField("Офіційна сторінка", max_length=1000)
    dataset_url = models.URLField(
        "Сторінка набору даних", max_length=1000, blank=True
    )
    access_method = models.CharField(
        "Спосіб доступу", max_length=24, choices=AccessMethod.choices
    )
    availability = models.CharField(
        "Перевірений стан доступу", max_length=24, choices=Availability.choices
    )
    notes = models.TextField("Обмеження та примітки", blank=True)
    data_format = models.CharField("Формат даних", max_length=80, blank=True)
    usage_terms = models.TextField("Ліцензія / умови використання", blank=True)
    retrieval_status = models.CharField(
        "Статус отримання даних",
        max_length=16,
        choices=RetrievalStatus.choices,
        default=RetrievalStatus.NOT_ATTEMPTED,
    )
    last_retrieval_attempt = models.DateTimeField(
        "Остання спроба отримання", null=True, blank=True
    )
    links_checked_at = models.DateField("Посилання перевірено", null=True, blank=True)
    last_successful_retrieval = models.DateTimeField(
        "Останнє успішне отримання даних", null=True, blank=True
    )

    class Meta:
        ordering = ("name",)
        verbose_name = "Запис реєстру джерел"
        verbose_name_plural = "Реєстр джерел"

    def __str__(self):
        return self.name


class DataSource(models.Model):
    name = models.CharField("Назва джерела", max_length=200, unique=True)
    url = models.URLField(
        "URL або довідка",
        max_length=1000,
        blank=True,
        validators=[URLValidator(schemes=("http", "https"))],
    )
    dataset_version = models.CharField("Версія набору", max_length=120, blank=True)
    is_synthetic = models.BooleanField("Синтетичні дані", default=False)
    created_at = models.DateTimeField("Створено", auto_now_add=True)
    last_import_at = models.DateTimeField("Останній імпорт", null=True, blank=True)

    class Meta:
        ordering = ("name",)
        verbose_name = "Джерело даних"
        verbose_name_plural = "Джерела даних"

    def __str__(self):
        label = " (синтетичне)" if self.is_synthetic else ""
        return f"{self.name}{label}"


class ImportBatch(models.Model):
    class Status(models.TextChoices):
        COMPLETED = "completed", "Завершено"
        COMPLETED_WITH_ERRORS = "completed_with_errors", "Завершено з помилками"

    class Format(models.TextChoices):
        CSV = "csv", "CSV"
        JSON = "json", "JSON"
        TEXT = "text", "Текст рішення"
        JSONL = "jsonl", "JSONL"
        ZIP = "zip", "ZIP документів"
        PDF = "pdf", "PDF із текстовим шаром"

    source = models.ForeignKey(
        DataSource, on_delete=models.PROTECT, related_name="import_batches"
    )
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="decision_imports",
    )
    original_filename = models.CharField(max_length=255, blank=True)
    dataset_version = models.CharField(max_length=120, blank=True)
    import_format = models.CharField(max_length=8, choices=Format.choices)
    status = models.CharField(max_length=24, choices=Status.choices)
    processed_count = models.PositiveIntegerField(default=0)
    accepted_count = models.PositiveIntegerField(default=0)
    rejected_count = models.PositiveIntegerField(default=0)
    duplicate_count = models.PositiveIntegerField(default=0)
    errors = models.JSONField(default=list, blank=True)
    manifest = models.JSONField(default=dict, blank=True)
    imported_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("-imported_at",)
        verbose_name = "Пакет імпорту"
        verbose_name_plural = "Пакети імпорту"
