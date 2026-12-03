from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):
    dependencies = [('analysis', '0005_discrepancyreview'), ('workspace', '0001_initial'),
                    migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations = [migrations.CreateModel(
        name='QuickAnalysisRun',
        fields=[('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('methodology_version', models.CharField(max_length=80)),
                ('criteria', models.JSONField(default=dict)),
                ('input_snapshot', models.JSONField(default=list)),
                ('data_digest', models.CharField(max_length=64)),
                ('result', models.JSONField(default=dict)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('activity', models.OneToOneField(blank=True, null=True, on_delete=django.db.models.deletion.CASCADE, related_name='analysis_snapshot', to='workspace.savedactivity')),
                ('owner', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE,
                                            related_name='jurimetrics_quick_runs', to=settings.AUTH_USER_MODEL))],
        options={'ordering': ('-created_at', '-pk')})]
