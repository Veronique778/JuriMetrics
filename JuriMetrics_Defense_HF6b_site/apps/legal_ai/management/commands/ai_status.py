from django.core.management.base import BaseCommand
from legal_ai.services import progress
from legal_ai.custom_service import model_directory
import json
class Command(BaseCommand):
    help='Show reviewed/verified dataset progress.'
    def handle(self,*a,**k):
        from jurimetrics_ai.custom_engine.inference import engine_status
        result = progress()
        result['custom_engine'] = engine_status(model_directory())
        result['model_directory'] = str(model_directory())
        self.stdout.write(json.dumps(result,ensure_ascii=False,indent=2))
