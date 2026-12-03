"""CLI for the same bounded local importer used by the staff upload page."""
from pathlib import Path

from django.core.exceptions import ValidationError
from django.core.files import File
from django.core.management.base import BaseCommand, CommandError

from sources.imports import import_decisions


class Command(BaseCommand):
    help = 'Імпорт локальних CSV/TSV/JSON/JSONL/TXT/PDF/ZIP із журналом походження; мережеві запити не виконуються.'

    def add_arguments(self, parser):
        parser.add_argument('path', type=Path)
        parser.add_argument('--source-name', required=True)
        parser.add_argument('--source-url', default='')
        parser.add_argument('--dataset-version', default='')
        parser.add_argument('--synthetic', action='store_true', help='Позначити тестовий корпус синтетичним.')

    def handle(self, *args, **options):
        path = options['path']
        try:
            with path.open('rb') as stream:
                batch = import_decisions(
                    uploaded_file=File(stream, name=path.name),
                    source_name=options['source_name'],
                    source_url=options['source_url'],
                    dataset_version=options['dataset_version'],
                    is_synthetic=options['synthetic'],
                )
        except (OSError, ValidationError) as exc:
            message = '; '.join(exc.messages) if isinstance(exc, ValidationError) else str(exc)
            raise CommandError(message) from exc
        self.stdout.write(f'Пакет {batch.pk}: оброблено={batch.processed_count}, прийнято={batch.accepted_count}, дублікати={batch.duplicate_count}, відхилено={batch.rejected_count}')
        for error in batch.errors:
            self.stderr.write(error)
        if batch.rejected_count:
            # The successful rows remain journaled; callers can detect partial failure.
            raise CommandError(f'Пакет {batch.pk} збережено з помилками; перегляньте журнал імпорту.')
