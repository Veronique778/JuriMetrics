"""Non-mutating local diagnostics for both search corpora."""
import json
from django.core.management.base import BaseCommand
from decisions.models import CourtDecision
from decisions.preliminary_search import rank_preliminary
from legal_ai.models import LegalRecord


class Command(BaseCommand):
    help = 'Show counts and the lexical-candidate search separately; never edits data.'

    def add_arguments(self, parser):
        parser.add_argument('--query', default='відмова від огляду відео з нагрудної камери')
        parser.add_argument('--article', default='130')
        parser.add_argument('--part', default='')

    def handle(self, *args, **options):
        total_verified_search = CourtDecision.objects.count()
        total_preliminary = LegalRecord.objects.count()
        records = LegalRecord.objects.only(
            'case_id','case_number','article','part','facts','text',
            'procedure','decision_date','court','outcome'
        ).order_by('case_id').iterator(chunk_size=250)
        matches, summary = rank_preliminary(records, {
            'q': options['query'], 'article': options['article'],
            'article_part': options['part']}, limit=5)
        info = {
            'court_decision_records': total_verified_search,
            'preliminary_legal_ai_records': total_preliminary,
            'lexical_candidate_count': summary['matched_total'],
            'sample_candidate_ids': [hit.record.case_id for hit in matches],
            'note': 'Lexical candidates are not source-verified, not legal conclusions, and not model predictions.',
            'action_if_empty': ('python manage.py seed_legal_ai' if not total_preliminary else
                                'Clear date/article-part filters or check search query'),
        }
        self.stdout.write(json.dumps(info, indent=2, ensure_ascii=False))
