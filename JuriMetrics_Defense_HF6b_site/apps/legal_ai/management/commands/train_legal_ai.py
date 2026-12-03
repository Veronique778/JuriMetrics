"""Compatibility command for verified Django reviews; delegates to the custom text encoder."""
import json
from django.core.management.base import BaseCommand, CommandError
from legal_ai.services import export_for_training
from legal_ai.custom_service import model_directory


class Command(BaseCommand):
    help = 'Compatibility wrapper: export genuinely reviewed pairs and train the from-scratch custom encoder.'

    def add_arguments(self, parser):
        parser.add_argument('--epochs', type=int, default=40)
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--use-e5', action='store_true', help='Removed: pretrained features are not the custom engine')

    def handle(self, *args, **options):
        if options['use_e5']:
            raise CommandError('E5 не використовується у власному рушії. Приберіть --use-e5; модель навчається з нуля.')
        if not 1 <= options['epochs'] <= 500:
            raise CommandError('epochs має бути 1..500')
        try:
            snapshot, _ = export_for_training(seed=options['seed'])
            from jurimetrics_ai.custom_engine.trainer import train
            result = train(snapshot / 'cases.jsonl', snapshot / 'pairs.jsonl', model_directory(),
                           epochs=options['epochs'], seed=options['seed'])
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
