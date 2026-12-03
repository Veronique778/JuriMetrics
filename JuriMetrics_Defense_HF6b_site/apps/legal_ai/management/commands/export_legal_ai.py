from django.core.management.base import BaseCommand,CommandError
from legal_ai.services import export_for_training
import json
class Command(BaseCommand):
    help='Export only verified real cases and current manually reviewed labels as an immutable snapshot.'
    def handle(self,*a,**k):
        try:
            snapshot,manifest=export_for_training()
        except (ValueError,OSError) as exc:raise CommandError(str(exc)) from exc
        self.stdout.write(self.style.SUCCESS(str(snapshot)))
        self.stdout.write(json.dumps(manifest,ensure_ascii=False,indent=2))
