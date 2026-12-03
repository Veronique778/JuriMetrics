import json
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from legal_ai.custom_service import model_directory


class Command(BaseCommand):
    help = 'Train the JuriMetrics shared text encoder from random weights on local reviewed data.'

    def add_arguments(self, parser):
        parser.add_argument('--cases', required=True, type=Path)
        parser.add_argument('--pairs', required=True, type=Path)
        parser.add_argument('--output', type=Path)
        parser.add_argument('--epochs', type=int, default=30)
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        parser.add_argument('--allow-synthetic', action='store_true')

    def handle(self, *args, **options):
        try:
            from jurimetrics_ai.custom_engine.trainer import train
            result = train(options['cases'], options['pairs'], model_directory(options['output']),
                           epochs=options['epochs'], seed=options['seed'], allow_synthetic=options['allow_synthetic'], device=options['device'])
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
