"""Private local artifacts for the custom engine; never read pretrained models."""
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from django.conf import settings


def artifact_home():
    configured = getattr(settings, 'JURIMETRICS_DATA_HOME', None) or os.environ.get('JURIMETRICS_DESKTOP_HOME')
    if configured:
        return Path(configured).expanduser().resolve()
    from desktop_app.runtime import profile_root
    return profile_root()


def model_directory(explicit=None):
    from jurimetrics_ai.custom_engine.inference import default_model_dir
    return Path(explicit if explicit is not None else default_model_dir()).expanduser().resolve()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.index-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def build_corpus_index(destination=None, *, verified_only=False):
    from decisions.models import CourtDecision
    from decisions.smart_search_v17 import factual_text
    queryset = CourtDecision.objects.order_by('pk')
    if verified_only:
        queryset = queryset.filter(verification_status='verified')
    documents = []
    for record in queryset.iterator(chunk_size=200):
        facts = factual_text(record)
        if facts:
            documents.append({'id': record.pk, 'text': facts, 'source_url': record.source_url,
                              'case_number': record.case_number, 'article': record.article,
                              'article_part': record.article_part,
                              'verification_status': record.verification_status,
                              'sha256': sha256(facts.encode('utf-8')).hexdigest()})
    payload = {'schema': 1, 'scope': 'verified' if verified_only else 'available_unverified_and_verified',
               'mode': 'factual_text_snapshot', 'documents': documents,
               'metadata_only_excluded': queryset.count() - len(documents)}
    payload['corpus_sha256'] = sha256(json.dumps(documents, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    if len(documents) > 100_000 or len(json.dumps(payload, ensure_ascii=False, indent=2).encode('utf-8')) > 64_000_000:
        raise ValueError('Corpus snapshot exceeds supported 64 MB / 100000 document limit; export a smaller corpus')
    target = Path(destination) if destination else artifact_home() / 'custom_engine_index.json'
    atomic_json(target, payload)
    return {'index': str(target), 'documents': len(documents),
            'metadata_only_excluded': payload['metadata_only_excluded'],
            'scope': payload['scope'], 'corpus_sha256': payload['corpus_sha256'],
            'mode': 'factual_text_snapshot', 'neural_weights_created': False}


def load_corpus_index(path):
    """Read an immutable factual snapshot; checksums detect corruption, not authenticity."""
    path = Path(path)
    if path.stat().st_size > 64_000_000:
        raise ValueError('Corpus snapshot exceeds 64 MB limit')
    with path.open('rb') as stream:
        data = stream.read(64_000_001)
    if len(data) > 64_000_000:
        raise ValueError('Corpus snapshot exceeds 64 MB limit')
    payload = json.loads(data.decode('utf-8'))
    if (not isinstance(payload, dict) or type(payload.get('schema')) is not int
            or payload['schema'] != 1 or payload.get('mode') != 'factual_text_snapshot'):
        raise ValueError('Unsupported corpus snapshot schema')
    documents = payload.get('documents')
    if not isinstance(documents, list) or len(documents) > 100_000:
        raise ValueError('Invalid corpus snapshot documents')
    seen = set()
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError('Invalid corpus snapshot document')
        identifier = document.get('id')
        text = document.get('text')
        if (type(identifier) is not int or identifier < 1 or identifier in seen
                or not isinstance(text, str) or not text.strip() or len(text) > 80_000):
            raise ValueError('Invalid or duplicate factual document in corpus snapshot')
        seen.add(identifier)
        if document.get('sha256') != sha256(text.encode('utf-8')).hexdigest():
            raise ValueError('Factual document checksum mismatch')
        for name in ('case_number', 'article', 'article_part', 'source_url', 'verification_status'):
            if not isinstance(document.get(name, ''), str):
                raise ValueError('Invalid corpus snapshot metadata')
    expected = sha256(json.dumps(documents, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    if payload.get('corpus_sha256') != expected:
        raise ValueError('Corpus snapshot checksum mismatch')
    return payload
