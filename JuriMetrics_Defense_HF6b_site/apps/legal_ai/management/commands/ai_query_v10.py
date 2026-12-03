from django.core.management.base import BaseCommand,CommandError
from legal_ai.semantic_v10 import semantic_search
import json

class Command(BaseCommand):
    help = 'Search a previously built index with explicit provenance and legal filters.'
    def add_arguments(self,parser):
        parser.add_argument('--text',required=True)
        parser.add_argument('--scope',choices=['preliminary','verified','synthetic'],default='preliminary')
        parser.add_argument('--article',default='')
        parser.add_argument('--part',default='')
        parser.add_argument('--top',type=int,default=10)
    def handle(self,*args,**opts):
        try:
            result=semantic_search(opts['text'],scope=opts['scope'],article=opts['article'],part=opts['part'],top=opts['top'])
        except (ValueError,OSError,RuntimeError,ImportError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(result,ensure_ascii=False,indent=2))
