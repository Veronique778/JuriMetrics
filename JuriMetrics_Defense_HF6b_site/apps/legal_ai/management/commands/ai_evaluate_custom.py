import json
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from legal_ai.custom_service import model_directory, atomic_json


class Command(BaseCommand):
    help = 'Evaluate a frozen custom checkpoint on its held-out case groups against lexical baselines.'

    def add_arguments(self, parser):
        parser.add_argument('--cases', required=True, type=Path)
        parser.add_argument('--pairs', required=True, type=Path)
        parser.add_argument('--model-dir', type=Path)
        parser.add_argument('--output', type=Path)

    def handle(self, *args, **options):
        try:
            from jurimetrics_ai.custom_engine.evaluator import evaluate_checkpoint
            result = evaluate_checkpoint(model_directory(options['model_dir']), options['cases'], options['pairs'])
            if options['output']:
                atomic_json(options['output'], result)
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
