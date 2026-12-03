from django.db import migrations

from decisions.normalization import normalize_search_text


def rebuild_search_text(apps, schema_editor):
    decision_model = apps.get_model("decisions", "CourtDecision")
    batch = []
    queryset = decision_model.objects.all().only(
        "id",
        "case_number",
        "article",
        "article_part",
        "category",
        "court_name",
        "judge_name",
        "circumstances",
        "features",
        "procedural_context",
        "outcome",
        "full_text",
    )
    for decision in queryset.iterator(chunk_size=500):
        feature_text = " ".join(
            f"{key} {value}" for key, value in sorted((decision.features or {}).items())
        )
        searchable = (
            decision.case_number,
            decision.article,
            decision.article_part,
            decision.category,
            decision.court_name,
            decision.judge_name,
            decision.circumstances,
            feature_text,
            decision.procedural_context,
            decision.outcome,
            decision.full_text,
        )
        decision.search_text = normalize_search_text(" ".join(searchable))
        batch.append(decision)
        if len(batch) == 500:
            decision_model.objects.bulk_update(batch, ["search_text"])
            batch.clear()
    if batch:
        decision_model.objects.bulk_update(batch, ["search_text"])


class Migration(migrations.Migration):
    dependencies = [
        ("decisions", "0002_alter_courtdecision_fingerprint_and_more"),
    ]

    operations = [
        migrations.RunPython(rebuild_search_text, migrations.RunPython.noop),
    ]
