import json
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from legal_ai.custom_service import artifact_home


class Command(BaseCommand):
    help = 'Validate reviewed JSONL/CSV pairs and freeze case-group split. No automatic labels.'

    def add_arguments(self, parser):
        parser.add_argument('--cases', type=Path)
        parser.add_argument('--pairs', type=Path)
        parser.add_argument('--output', type=Path)
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--allow-synthetic', action='store_true', help='Synthetic smoke tests only; never scientific evaluation.')

    def handle(self, *args, **options):
        from jurimetrics_ai.custom_engine.dataset import prepare_dataset
        cases, pairs = options['cases'], options['pairs']
        try:
            if bool(cases) != bool(pairs):
                raise ValueError('Provide both --cases and --pairs, or neither to export genuinely reviewed Django records.')
            if not cases:
                if options['allow_synthetic']:
                    raise ValueError('Synthetic mode requires explicit --cases and --pairs.')
                from legal_ai.services import export_for_training
                snapshot, _ = export_for_training(seed=options['seed'])
                cases, pairs = snapshot / 'cases.jsonl', snapshot / 'pairs.jsonl'
            output = options['output'] or artifact_home() / 'datasets' / 'prepared'
            result = prepare_dataset(cases, pairs, output, seed=options['seed'], allow_synthetic=options['allow_synthetic'])
            result = dict(result, cases_path=str(cases.resolve()), pairs_path=str(pairs.resolve()), output=str(output.resolve()))
        except (ValueError, OSError, ImportError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
