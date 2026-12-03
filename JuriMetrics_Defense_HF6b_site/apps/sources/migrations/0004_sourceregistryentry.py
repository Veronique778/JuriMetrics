from datetime import date

from django.db import migrations, models


def add_verified_registry_entries(apps, schema_editor):
    RegistryEntry = apps.get_model("sources", "SourceRegistryEntry")
    entries = [
        {
            "slug": "edrsr-register",
            "name": "Єдиний державний реєстр судових рішень (ЄДРСР)",
            "institution": "Державна судова адміністрація України",
            "source_type": "decision_register",
            "homepage_url": "https://reyestr.court.gov.ua/",
            "dataset_url": "https://reyestr.court.gov.ua/Rules",
            "access_method": "manual_portal",
            "availability": "restricted",
            "notes": (
                "Офіційні правила підтверджують безоплатний доступ до текстів, "
                "але забороняють автоматичні/автоматизовані масові запити й "
                "копіювання та встановлюють обмеження частоти. JuriMetrics не "
                "виконує scraping; доступність окремих рішень залежить від "
                "офіційного порталу."
            ),
        },
        {
            "slug": "data-gov-ua-edrsr-catalog",
            "name": "Каталог наборів ЄДРСР на data.gov.ua",
            "institution": "Портал відкритих даних України",
            "source_type": "open_data",
            "homepage_url": "https://data.gov.ua/",
            "dataset_url": (
                "https://data.gov.ua/dataset/"
                "1a6b5c08-0879-4387-8878-ac0027494274"
            ),
            "access_method": "dataset_catalog",
            "availability": "catalog_only",
            "notes": (
                "Перевірено сторінку каталогу; її опис стосується набору "
                "судових рішень, переданих до ЄДРСР. Вміст архіву, його схема, "
                "розмір, ліцензія для конкретного використання та пряме "
                "завантаження не перевірені. Потрібна окрема перевірка перед "
                "використанням; імпорт ZIP не підтримується."
            ),
        },
        {
            "slug": "court-gov-ua",
            "name": "Портал судової влади України",
            "institution": "Судова влада України",
            "source_type": "institutional_information",
            "homepage_url": "https://court.gov.ua/",
            "dataset_url": "",
            "access_method": "reference_only",
            "availability": "reference_only",
            "notes": (
                "Офіційний інституційний довідковий ресурс. У межах цієї "
                "перевірки не підтверджено окремий API або набір для імпорту "
                "судових рішень; автоматичне отримання не реалізоване."
            ),
        },
    ]
    for entry in entries:
        RegistryEntry.objects.get_or_create(
            slug=entry["slug"],
            defaults={**entry, "links_checked_at": date(2026, 10, 21)},
        )


def remove_seeded_registry_entries(apps, schema_editor):
    RegistryEntry = apps.get_model("sources", "SourceRegistryEntry")
    RegistryEntry.objects.filter(
        slug__in=("edrsr-register", "data-gov-ua-edrsr-catalog", "court-gov-ua")
    ).delete()


class Migration(migrations.Migration):
    dependencies = [("sources", "0003_importbatch_original_filename")]

    operations = [
        migrations.CreateModel(
            name="SourceRegistryEntry",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                ("slug", models.SlugField(unique=True)),
                ("name", models.CharField(max_length=200, verbose_name="Назва джерела")),
                ("institution", models.CharField(max_length=200, verbose_name="Установа")),
                (
                    "source_type",
                    models.CharField(
                        choices=[
                            ("decision_register", "Реєстр судових рішень"),
                            ("open_data", "Відкриті дані"),
                            ("institutional_information", "Інформація установи"),
                        ],
                        max_length=32,
                        verbose_name="Тип джерела",
                    ),
                ),
                (
                    "homepage_url",
                    models.URLField(max_length=1000, verbose_name="Офіційна сторінка"),
                ),
                (
                    "dataset_url",
                    models.URLField(
                        blank=True, max_length=1000, verbose_name="Сторінка набору даних"
                    ),
                ),
                (
                    "access_method",
                    models.CharField(
                        choices=[
                            ("manual_portal", "Ручний доступ до порталу"),
                            ("dataset_catalog", "Каталог набору даних"),
                            ("reference_only", "Довідковий ресурс"),
                        ],
                        max_length=24,
                        verbose_name="Спосіб доступу",
                    ),
                ),
                (
                    "availability",
                    models.CharField(
                        choices=[
                            ("restricted", "Доступ обмежений правилами"),
                            ("catalog_only", "Доступна сторінка каталогу"),
                            ("reference_only", "Лише довідкова інформація"),
                            ("unknown", "Поточний стан не перевірено"),
                        ],
                        max_length=24,
                        verbose_name="Перевірений стан доступу",
                    ),
                ),
                ("notes", models.TextField(blank=True, verbose_name="Обмеження та примітки")),
                (
                    "links_checked_at",
                    models.DateField(
                        blank=True, null=True, verbose_name="Посилання перевірено"
                    ),
                ),
                (
                    "last_successful_retrieval",
                    models.DateTimeField(
                        blank=True,
                        null=True,
                        verbose_name="Останнє успішне отримання даних",
                    ),
                ),
            ],
            options={
                "verbose_name": "Запис реєстру джерел",
                "verbose_name_plural": "Реєстр джерел",
                "ordering": ("name",),
            },
        ),
        migrations.RunPython(add_verified_registry_entries, remove_seeded_registry_entries),
    ]
