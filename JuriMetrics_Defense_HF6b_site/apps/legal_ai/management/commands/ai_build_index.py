import json
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from legal_ai.custom_service import build_corpus_index


class Command(BaseCommand):
    help = 'Snapshot actual factual documents for retrieval; exclude metadata-only rows. No pretrained weights.'

    def add_arguments(self, parser):
        parser.add_argument('--output', type=Path)
        parser.add_argument('--verified-only', action='store_true')

    def handle(self, *args, **options):
        try:
            result = build_corpus_index(options['output'], verified_only=options['verified_only'])
        except (ValueError, OSError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
