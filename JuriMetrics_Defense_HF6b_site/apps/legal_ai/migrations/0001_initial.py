from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion

class Migration(migrations.Migration):
    initial=True
    dependencies=[migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations=[
        migrations.CreateModel(name='LegalRecord', fields=[
            ('case_id',models.CharField(max_length=100,primary_key=True,serialize=False)),
            ('case_number',models.CharField(blank=True,max_length=120)),
            ('case_group',models.CharField(blank=True,max_length=100)),
            ('text',models.TextField(blank=True)),
            ('facts',models.TextField(blank=True)),
            ('procedure',models.TextField(blank=True)),
            ('statute',models.CharField(blank=True,max_length=100)),
            ('article',models.CharField(blank=True,max_length=80)),
            ('part',models.CharField(blank=True,max_length=40)),
            ('law_version',models.CharField(blank=True,max_length=200)),
            ('stage',models.CharField(blank=True,max_length=160)),
            ('outcome',models.CharField(blank=True,max_length=255)),
            ('decision_date',models.DateField(blank=True,null=True)),
            ('court',models.CharField(blank=True,max_length=255)),
            ('source_url',models.URLField(blank=True,max_length=500)),
            ('source_verified',models.BooleanField(default=False)),
            ('full_text_verified',models.BooleanField(default=False)),
            ('facts_verified',models.BooleanField(default=False)),
            ('verified_at',models.DateTimeField(blank=True,null=True)),
            ('verification_note',models.TextField(blank=True)),
            ('is_synthetic',models.BooleanField(default=False)),
            ('updated_at',models.DateTimeField(auto_now=True)),
            ('verified_by',models.ForeignKey(blank=True,null=True,on_delete=django.db.models.deletion.SET_NULL,to=settings.AUTH_USER_MODEL)),
        ], options={'ordering':('case_id',), 'verbose_name':'Рішення для розмітки','verbose_name_plural':'Рішення для розмітки'}),
        migrations.CreateModel(name='LegalPair',fields=[
            ('id',models.BigAutoField(auto_created=True,primary_key=True,serialize=False,verbose_name='ID')),
            ('status',models.CharField(choices=[('pending','Не розмічено'),('similar','Зіставні'),('different','Не зіставні'),('unknown','Недостатньо даних')],default='pending',max_length=12)),
            ('rationale',models.TextField(blank=True)),
            ('reviewed_at',models.DateTimeField(blank=True,null=True)),
            ('left_digest',models.CharField(blank=True,max_length=64)),
            ('right_digest',models.CharField(blank=True,max_length=64)),
            ('similarity_hint',models.FloatField(blank=True,null=True)),
            ('priority',models.CharField(default='СЕРЕДНІЙ',max_length=20)),
            ('assistant_reason',models.TextField(blank=True)),
            ('created_at',models.DateTimeField(auto_now_add=True)),
            ('left',models.ForeignKey(on_delete=django.db.models.deletion.CASCADE,related_name='left_pairs',to='legal_ai.legalrecord')),
            ('right',models.ForeignKey(on_delete=django.db.models.deletion.CASCADE,related_name='right_pairs',to='legal_ai.legalrecord')),
            ('reviewer',models.ForeignKey(blank=True,null=True,on_delete=django.db.models.deletion.SET_NULL,to=settings.AUTH_USER_MODEL)),
        ],options={'ordering':('id',)}),
        migrations.AddConstraint(model_name='legalpair',constraint=models.UniqueConstraint(fields=('left','right'),name='legalai_pair_unique')),
        migrations.AddConstraint(model_name='legalpair',constraint=models.CheckConstraint(condition=~models.Q(left=models.F('right')),name='legalai_pair_distinct')),
    ]
