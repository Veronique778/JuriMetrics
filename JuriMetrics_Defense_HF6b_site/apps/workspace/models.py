"""Private, per-account activity. No anonymous tracking and no automatic publication."""
from django.conf import settings
from django.db import models


class WorkspacePreferences(models.Model):
    id = models.BigAutoField(primary_key=True)
    user = models.OneToOneField(settings.AUTH_USER_MODEL, related_name="jurimetrics_preferences", on_delete=models.CASCADE)
    save_history = models.BooleanField(default=True, verbose_name="Зберігати мою історію")
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Налаштування {self.user_id}"


class SavedActivity(models.Model):
    id = models.BigAutoField(primary_key=True)
    class Kind(models.TextChoices):
        SEARCH = "search", "Пошук рішень"
        JURIMETRY = "jurimetry", "Юриметрія"
        INTELLIGENCE = "intelligence", "Аналіз тексту"
        UNCERTAINTY = "uncertainty", "Індекс невизначеності"

    user = models.ForeignKey(settings.AUTH_USER_MODEL, related_name="jurimetrics_history", on_delete=models.CASCADE)
    kind = models.CharField(max_length=24, choices=Kind.choices, db_index=True)
    title = models.CharField(max_length=160)
    query = models.TextField(max_length=5000, blank=True)
    parameters = models.JSONField(default=dict)
    fingerprint = models.CharField(max_length=64, db_index=True)
    result_count = models.PositiveIntegerField(null=True, blank=True)
    visits = models.PositiveIntegerField(default=1)
    favorite = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    last_used_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ("-last_used_at", "-pk")
        indexes = [models.Index(fields=("user", "kind", "-last_used_at"), name="workspace_u_kind_latest_idx")]
        constraints = [models.UniqueConstraint(fields=("user", "kind", "fingerprint"), name="uniq_workspace_user_query")]
        verbose_name = "Особистий запит"
        verbose_name_plural = "Історія запитів"

    def __str__(self):
        return f"{self.get_kind_display()}: {self.title}"
