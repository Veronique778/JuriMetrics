from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("sources", "0002_alter_datasource_url"),
    ]

    operations = [
        migrations.AddField(
            model_name="importbatch",
            name="original_filename",
            field=models.CharField(blank=True, max_length=255),
        ),
    ]
