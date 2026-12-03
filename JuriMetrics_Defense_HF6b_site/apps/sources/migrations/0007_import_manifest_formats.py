from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('sources', '0006_sourceregistryentry_data_format_and_more')]
    operations = [
        migrations.AddField(model_name='importbatch', name='manifest', field=models.JSONField(blank=True, default=dict)),
        migrations.AlterField(model_name='importbatch', name='import_format', field=models.CharField(max_length=8, choices=[('csv', 'CSV'), ('json', 'JSON'), ('text', 'Текст рішення'), ('jsonl', 'JSONL'), ('zip', 'ZIP документів'), ('pdf', 'PDF із текстовим шаром')])),
    ]
