"""Read-only inspection of both narrative candidate sets."""
import json
from django.core.management.base import BaseCommand
from analysis.narrative_discovery import understand, search_records
from decisions.models import CourtDecision
from legal_ai.models import LegalRecord

class Command(BaseCommand):
    help='Read-only check of candidate discovery in primary and preliminary corpora.'
    def add_arguments(self,parser):
        parser.add_argument('--query',default='чувіха сбила чувіху і їй дали 3 роки')
        parser.add_argument('--article',default='')
    def handle(self,*args,**opts):
        profile=understand(opts['query'],article=opts['article'])
        c,cm=search_records(CourtDecision.objects.order_by('pk')[:1801],profile,
                            explicit_article=opts['article'],limit=10)
        p,pm=search_records(LegalRecord.objects.order_by('case_id')[:1801],profile,
                            preliminary=True,explicit_article=opts['article'],limit=10)
        self.stdout.write(json.dumps({
            'status':'read_only',
            'query':opts['query'],
            'events':profile.event_labels,
            'possible_sentence_years':profile.years,
            'primary_corpus_size':CourtDecision.objects.count(),
            'primary_candidate_count_in_scan':cm['matches'],
            'primary_candidate_ids':[hit.identifier for hit in c],
            'preliminary_corpus_size':LegalRecord.objects.count(),
            'preliminary_candidate_count_in_scan':pm['matches'],
            'preliminary_ids':[hit.identifier for hit in p],
            'limitations':'Rules-based local retrieval, not external court search or legal-equivalence inference.',
        },indent=2,ensure_ascii=False))
