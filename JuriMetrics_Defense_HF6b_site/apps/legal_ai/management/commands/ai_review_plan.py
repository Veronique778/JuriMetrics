"""Data readiness triage, never automatic legal annotations."""
import json
from pathlib import Path
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from legal_ai.quality_v10_2 import quality_report
from jurimetrics_ai.quality_v10_2 import report_as_csv

class Command(BaseCommand):
    help='Read-only report identifying what evidence to verify next; optional safe CSV export.'

    def add_arguments(self, parser):
        parser.add_argument('--limit',type=int,default=30)
        parser.add_argument('--csv',action='store_true',help='Save local review queue under data/quality_reports/')

    def handle(self,*args,**opts):
        try:
            report=quality_report(limit=opts['limit'])
        except ValueError as exc:
            raise CommandError(str(exc)) from exc
        if opts['csv']:
            folder=Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'quality_reports'
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/'review_queue_v10_2.csv'
            temp=folder/'.review_queue_v10_2.csv.tmp'
            temp.write_text(report_as_csv(report),encoding='utf-8-sig')
            temp.replace(path)
            report['csv_path']=str(path)
        self.stdout.write(json.dumps(report,ensure_ascii=False,indent=2))
