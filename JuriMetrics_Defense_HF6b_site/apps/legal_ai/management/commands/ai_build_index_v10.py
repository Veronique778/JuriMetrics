from django.core.management.base import BaseCommand,CommandError
from legal_ai.semantic_v10 import build_index
import json

class Command(BaseCommand):
    help = 'Build trusted or preliminary fact-only index (lexical offline, E5 local semantic).'

    def add_arguments(self,parser):
        parser.add_argument('--scope',choices=['preliminary','verified','synthetic'],default='preliminary')
        parser.add_argument('--backend',choices=['lexical','e5'],default='lexical')

    def handle(self,*args,**options):
        try:
            result=build_index(options['scope'],options['backend'])
        except (ValueError,RuntimeError,OSError,ImportError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result,ensure_ascii=False,indent=2))
