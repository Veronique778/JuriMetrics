from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from decisions.demo_v17 import DEMO_CASES
from decisions.models import CourtDecision
from sources.models import DataSource


SOURCE_NAME = "JuriMetrics: вигаданий демонстраційний набір"


class Command(BaseCommand):
    help = "Idempotently load clearly fictional cases for a public demo."

    @transaction.atomic
    def handle(self, *args, **options):
        source, _ = DataSource.objects.get_or_create(
            name=SOURCE_NAME,
            defaults={"dataset_version": "demo-v1", "is_synthetic": True},
        )
        if not source.is_synthetic:
            raise CommandError(
                f"Refusing to write demo cases to non-synthetic source: {SOURCE_NAME}"
            )

        created = 0
        for sample in DEMO_CASES:
            _, was_created = CourtDecision.objects.update_or_create(
                source=source,
                source_identifier=f"demo-v1:{sample.case_number}",
                defaults={
                    "case_number": sample.case_number,
                    "article": sample.article,
                    "article_part": sample.article_part,
                    "category": sample.category,
                    "decision_date": sample.decision_date,
                    "court_name": sample.court_name,
                    "judge_name": "",
                    "circumstances": sample.circumstances,
                    "features": {},
                    "procedural_context": sample.procedural_context,
                    "outcome": sample.outcome,
                    "source_url": "",
                    "full_text": sample.full_text or sample.circumstances,
                    "verification_status": "unverified",
                },
            )
            created += int(was_created)

        self.stdout.write(
            self.style.SUCCESS(
                f"Demo data ready: {CourtDecision.objects.filter(source=source).count()} "
                f"fictional cases ({created} newly added)."
            )
        )
