from django.conf import settings
from django.db import models


class AuditEvent(models.Model):
    """Minimal staff action trail: no full decision text or personal details."""
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    action = models.CharField(max_length=48, db_index=True)
    target_type = models.CharField(max_length=48)
    target_id = models.CharField(max_length=120)
    summary = models.CharField(max_length=200, blank=True)

    class Meta:
        ordering = ('-created_at', '-id')
        verbose_name = 'Подія аудиту'
        verbose_name_plural = 'Журнал аудиту'
        indexes = [models.Index(fields=['action', 'created_at'], name='control_audit_action_idx')]

    def __str__(self):
        return f'{self.created_at:%Y-%m-%d %H:%M} | {self.action} | {self.target_type}:{self.target_id}'
