"""Explain training blockers without modifying models or importing PyTorch."""
import json
from collections import Counter
from django.core.management.base import BaseCommand
from legal_ai.models import LegalPair, LegalRecord
from legal_ai.services import progress
from jurimetrics_ai.preflight import split_preflight


class Command(BaseCommand):
    help = 'Read-only AI readiness, legal metadata gaps and grouped train/test preflight.'

    def add_arguments(self, parser):
        parser.add_argument('--seed', type=int, default=42)

    def handle(self, *args, **options):
        stats = progress()
        gaps = Counter()
        ready_records = {}
        for record in LegalRecord.objects.all().iterator():
            for gap in record.training_gaps:
                gaps[gap] += 1
            if record.training_ready:
                ready_records[record.case_id] = record.case_group
        labels = []
        for pair in LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes'):
            if pair.training_ready:
                labels.append((pair.left_id, pair.right_id, pair.training_label))
        diagnosis = split_preflight(ready_records, labels, seed=options['seed'])
        result = {'workflow': stats, 'record_blockers': dict(gaps.most_common()),
                  'split_preflight': diagnosis,
                  'next_action': ('Відкрий /legal-ai/ і підтвердь першоджерела та факти; '
                                  'потім розміть юридично зіставні та незіставні пари.')}
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
