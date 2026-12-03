"""Import downloaded *official* DSA annual decision METADATA, not texts."""
from pathlib import Path
from datetime import date
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from django.utils import timezone
from decisions.models import CourtDecision
from sources.models import DataSource, ImportBatch
import hashlib
from sources.dsa_metadata_v17 import iter_metadata,DSA_2026,DSA_2025


class Command(BaseCommand):
    help='Без мережі: імпорт CSV/ZIP метаданих відкритих даних ЄДРСР (НЕ текстів судових рішень).'
    def add_arguments(self,parser):
        parser.add_argument('file',type=str)
        parser.add_argument('--year',type=int,choices=list(range(2006,2028)),required=True)
        parser.add_argument('--max-rows',type=int,default=10000)
        parser.add_argument('--dry-run',action='store_true')
    def handle(self,*args,**options):
        file=Path(options['file'])
        if not file.is_file():raise CommandError('Файл не знайдено')
        year=options['year']
        if options['max_rows']<1 or options['max_rows']>100000:raise CommandError('Максимум 100000 рядків за запуск')
        homepage={2026:DSA_2026,2025:DSA_2025}.get(year,'https://dsa.court.gov.ua/dsa/inshe/oddata/')
        rows=iter_metadata(file,options['max_rows'])
        if options['dry_run']:
            examples=list(next(rows,None) for _ in range(3))
            examples=[r for r in examples if r]
            if not examples:
                raise CommandError('Не знайдено рядків потрібного формату у файлі. Перевір readme набору ДСА; ZIP може мати іншу структуру.')
            self.stdout.write(f'Прикладів метаданих: {len(examples)}; без запису до БД')
            for row in examples:self.stdout.write(f"{row['source_identifier']} / {row['case_number']}")
            return
        source,_=DataSource.objects.get_or_create(name=f'ДСА ЄДРСР відкриті метадані {year}',defaults={'url':homepage,'dataset_version':str(year),'is_synthetic':False})
        batch=ImportBatch.objects.create(
            source=source, original_filename=file.name[:255], dataset_version=str(year),
            import_format=ImportBatch.Format.CSV,
            status=ImportBatch.Status.COMPLETED,
            processed_count=0, accepted_count=0, rejected_count=0, duplicate_count=0,
        )
        accepted=duplicates=rejected=0
        for row in rows:
            row.pop('_dsa_metadata_only',None)
            key=row['source_identifier']
            if CourtDecision.objects.filter(source=source,source_identifier=key).exists():
                duplicates+=1;continue
            row['decision_date']=date.fromisoformat(row['decision_date']) if row['decision_date'] else None
            try:
                with transaction.atomic():
                    CourtDecision.objects.create(source=source,import_batch=batch,verification_status='unverified',imported_at=timezone.now(),**row)
                accepted+=1
            except (ValueError,TypeError):rejected+=1
        if accepted+duplicates+rejected==0:
            batch.delete()
            raise CommandError('Нуль рядків метаданих: можливо, архів має непідтримуваний формат. Не заявляй про успішний імпорт.')
        batch.processed_count=accepted+duplicates+rejected
        batch.accepted_count=accepted
        batch.duplicate_count=duplicates
        batch.rejected_count=rejected
        batch.status=ImportBatch.Status.COMPLETED_WITH_ERRORS if rejected else ImportBatch.Status.COMPLETED
        batch.save(update_fields=['processed_count','accepted_count','duplicate_count','rejected_count','status'])
        source.last_import_at=timezone.now();source.save(update_fields=['last_import_at'])
        self.stdout.write(self.style.SUCCESS(f'Імпортовано метаданих: {accepted}; дублікати {duplicates}; відхилено {rejected}. Тексти, статті й результати відсутні до окремої перевірки.'))
