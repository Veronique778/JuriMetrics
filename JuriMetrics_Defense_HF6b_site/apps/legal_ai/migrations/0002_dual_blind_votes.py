from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion

class Migration(migrations.Migration):
    dependencies = [('legal_ai', '0001_initial'), migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations = [
        migrations.AddField(model_name='legalpair', name='is_adjudicated', field=models.BooleanField(default=False)),
        migrations.CreateModel(name='PairVote', fields=[
            ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
            ('status', models.CharField(max_length=12, choices=[('similar', 'Зіставні'), ('different', 'Не зіставні'), ('unknown', 'Недостатньо даних')])),
            ('rationale', models.TextField()),
            ('left_digest', models.CharField(max_length=64)),
            ('right_digest', models.CharField(max_length=64)),
            ('created_at', models.DateTimeField(auto_now_add=True)),
            ('updated_at', models.DateTimeField(auto_now=True)),
            ('pair', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='votes', to='legal_ai.legalpair')),
            ('reviewer', models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, to=settings.AUTH_USER_MODEL)),
        ], options={'ordering':('created_at','pk')}),
        migrations.AddConstraint(model_name='pairvote', constraint=models.UniqueConstraint(fields=('pair','reviewer'), name='legalai_unique_pair_vote')),
    ]
