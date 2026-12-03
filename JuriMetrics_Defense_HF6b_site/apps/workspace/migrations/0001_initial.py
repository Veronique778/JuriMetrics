from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    initial = True
    dependencies = [migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations = [
        migrations.CreateModel(name="WorkspacePreferences", fields=[
            ("id", models.BigAutoField(primary_key=True, serialize=False)),
            ("save_history", models.BooleanField(default=True, verbose_name="Зберігати мою історію")),
            ("updated_at", models.DateTimeField(auto_now=True)),
            ("user", models.OneToOneField(on_delete=django.db.models.deletion.CASCADE, related_name="jurimetrics_preferences", to=settings.AUTH_USER_MODEL)),
        ]),
        migrations.CreateModel(name="SavedActivity", fields=[
            ("id", models.BigAutoField(primary_key=True, serialize=False)),
            ("kind", models.CharField(choices=[("search", "Пошук рішень"), ("jurimetry", "Юриметрія"), ("intelligence", "Аналіз тексту"), ("uncertainty", "Індекс невизначеності")], db_index=True, max_length=24)),
            ("title", models.CharField(max_length=160)),
            ("query", models.TextField(blank=True, max_length=5000)),
            ("parameters", models.JSONField(default=dict)),
            ("fingerprint", models.CharField(db_index=True, max_length=64)),
            ("result_count", models.PositiveIntegerField(blank=True, null=True)),
            ("visits", models.PositiveIntegerField(default=1)),
            ("favorite", models.BooleanField(default=False)),
            ("created_at", models.DateTimeField(auto_now_add=True)),
            ("last_used_at", models.DateTimeField(auto_now=True)),
            ("user", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="jurimetrics_history", to=settings.AUTH_USER_MODEL)),
        ], options={"ordering": ("-last_used_at", "-pk"), "verbose_name": "Особистий запит", "verbose_name_plural": "Історія запитів"}),
        migrations.AddConstraint(model_name="savedactivity", constraint=models.UniqueConstraint(fields=("user", "kind", "fingerprint"), name="uniq_workspace_user_query")),
        migrations.AddIndex(model_name="savedactivity", index=models.Index(fields=["user", "kind", "-last_used_at"], name="workspace_u_kind_latest_idx")),
    ]
