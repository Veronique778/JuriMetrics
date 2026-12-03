from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion

class Migration(migrations.Migration):
    initial = True
    dependencies = [migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations = [
        migrations.CreateModel(name='AuditEvent', fields=[
            ('id',models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
            ('created_at',models.DateTimeField(auto_now_add=True, db_index=True)),
            ('action',models.CharField(max_length=48, db_index=True)),
            ('target_type',models.CharField(max_length=48)),
            ('target_id',models.CharField(max_length=120)),
            ('summary',models.CharField(blank=True,max_length=200)),
            ('actor',models.ForeignKey(blank=True,null=True,on_delete=django.db.models.deletion.SET_NULL,to=settings.AUTH_USER_MODEL)),
        ], options={'ordering':('-created_at','-id'),'verbose_name':'Подія аудиту','verbose_name_plural':'Журнал аудиту'}),
        migrations.AddIndex(model_name='auditevent', index=models.Index(fields=['action','created_at'],name='control_audit_action_idx')),
    ]
