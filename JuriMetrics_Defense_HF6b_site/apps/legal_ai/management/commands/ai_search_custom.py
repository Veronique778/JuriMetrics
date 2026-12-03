import json
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from legal_ai.custom_service import model_directory


class Command(BaseCommand):
    help = 'Search actual Django decisions with the same local baseline/custom engine as the web application.'

    def add_arguments(self, parser):
        parser.add_argument('--text', required=True)
        parser.add_argument('--article', default='')
        parser.add_argument('--part', default='')
        parser.add_argument('--limit', type=int, default=10)
        parser.add_argument('--model-dir', type=Path)
        parser.add_argument('--index', type=Path, help='Search a frozen factual snapshot, separately from the live database')
        parser.add_argument('--verified-only', action='store_true')

    def handle(self, *args, **options):
        from decisions.models import CourtDecision
        from decisions.smart_ml_v17 import rank_hybrid
        from jurimetrics_ai.custom_engine.fact_extractor import extract_facts
        from jurimetrics_ai.custom_engine.inference import engine_status
        text = options['text'].strip()
        if not text or len(text) > 2400 or not 1 <= options['limit'] <= 100:
            raise CommandError('Text must contain 1–2400 characters; --limit must be 1–100.')
        if options.get('index'):
            self.search_snapshot(text, options)
            return
        queryset = CourtDecision.objects.order_by('-decision_date', 'pk')
        if options['verified_only']:
            queryset = queryset.filter(verification_status='verified')
        if options['part']:
            from decisions.normalization import normalize_search_text
            queryset = queryset.filter(part_key=normalize_search_text(options['part']))
        total = queryset.count()
        try:
            path = model_directory(options['model_dir'])
            results, mode = rank_hybrid(text, list(queryset[:3000]), article=options['article'], limit=options['limit'], model_dir=path)
            payload = {'mode': mode, 'engine': engine_status(path), 'facts': extract_facts(text),
                       'corpus_size': total, 'scanned': min(total, 3000), 'truncated': total > 3000,
                       'results': [{'id': hit.record.pk, 'case_number': hit.record.case_number,
                                    'score': hit.score, 'explanation': list(hit.reasons),
                                    'metadata_only': hit.metadata_only, 'source_url': hit.record.source_url,
                                    'verification_status': hit.record.verification_status} for hit in results],
                       'message': '' if results else 'У доступному корпусі не знайдено відповідних рішень. Імпортуйте документи; демонстраційні результати не підставляються.'}
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2))

    def search_snapshot(self, text, options):
        from legal_ai.custom_service import load_corpus_index
        from jurimetrics_ai.custom_engine.inference import Engine, engine_status
        from decisions.preliminary_search import article_matches
        from decisions.normalization import normalize_search_text
        try:
            snapshot = load_corpus_index(options['index'])
            documents = snapshot['documents']
            if options['verified_only']:
                documents = [d for d in documents if d.get('verification_status') == 'verified']
            if options['article']:
                documents = [d for d in documents if article_matches(d.get('article', ''), options['article'])]
            if options['part']:
                documents = [d for d in documents if normalize_search_text(d.get('article_part', '')) == normalize_search_text(options['part'])]
            model = model_directory(options['model_dir'])
            payload = Engine(model).search(text, documents, options['limit'])
            by_id = {d['id']: d for d in documents}
            for result in payload['results']:
                document = by_id[result['id']]
                result.update(case_number=document.get('case_number', ''),
                              source_url=document.get('source_url', ''),
                              verification_status=document.get('verification_status', ''), metadata_only=False)
            payload.update(source='frozen_factual_snapshot', index=str(options['index'].resolve()),
                           corpus_sha256=snapshot['corpus_sha256'], engine=engine_status(model),
                           message='Пошук у збереженому знімку корпусу. Зміни поточної бази сюди не включено; для оновлення створіть новий індекс.')
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2))
