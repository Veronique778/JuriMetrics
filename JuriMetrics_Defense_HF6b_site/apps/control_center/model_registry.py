"""Dependency-free, bounded validation of local training artifacts.

Never executes / unpickles model weight files. Django imported only if no root provided.
"""
from hashlib import sha256
from pathlib import Path
import json
import re

_SNAPSHOT_RE = re.compile(r'^snapshot-\d{8}T\d{12}Z$')
_SCIENCE_FILES = {'evaluation_pairs.jsonl', 'science_report.json', 'science_report.html'}
_ALLOWED_MODEL_FILES = {
    'network_weights.pt', 'metadata.json', 'facts_vocab.json', 'facts_idf.npy',
    'procedure_vocab.json', 'procedure_idf.npy', 'split.json', 'evaluation.json',
}


def _bounded_json(path: Path, max_bytes=200_000):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError('Missing, linked or oversized metadata')
    return json.loads(path.read_text(encoding='utf-8'))


def _hash_matches(path, expected):
    if (not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected)
            or not path.is_file() or path.is_symlink()):
        return False
    digest = sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


def model_history(*, limit=40, root=None):
    """List only metadata of valid named local snapshots. Never unpickle weights."""
    if root is None:
        from django.conf import settings
        root = Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'ai_training'
    base = Path(root)
    if not base.is_dir() or base.is_symlink():
        return []
    latest = None
    try:
        ptr = _bounded_json(base / 'latest.json', max_bytes=2048)
        if isinstance(ptr, dict) and _SNAPSHOT_RE.fullmatch(ptr.get('snapshot', '')):
            latest = ptr['snapshot']
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError):
        pass
    rows = []
    for folder in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if len(rows) >= limit:
            break
        if not _SNAPSHOT_RE.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        item = {'name': folder.name, 'is_latest': folder.name == latest, 'status': 'incomplete',
                'cases': 0, 'pairs': 0, 'f1': None, 'baseline_f1': None, 'reason': 'Не завершено навчання або відсутні файли'}
        try:
            manifest = _bounded_json(folder / 'manifest.json')
            for k in ('cases', 'pairs'):
                if isinstance(manifest.get(k), int) and manifest[k] >= 0:
                    item[k] = manifest[k]
            if not all(_hash_matches(folder / f'{key}.jsonl', manifest.get(f'{key}_sha256'))
                       for key in ('cases', 'pairs')):
                item['status'] = 'invalid'
                item['reason'] = 'Контрольні суми навчальних даних не збігаються'
            else:
                if (folder / 'model').is_symlink():
                    item['status'] = 'invalid'
                    item['reason'] = 'Заборонене символічне посилання на модель'
                    rows.append(item)
                    continue
                hashes = manifest.get('model_files_sha256')
                if not isinstance(hashes, dict) or not _ALLOWED_MODEL_FILES.issubset(hashes.keys()) or set(hashes) not in (_ALLOWED_MODEL_FILES, _ALLOWED_MODEL_FILES | _SCIENCE_FILES):
                    item['reason'] = 'Модель не має повного перевіреного комплекту'
                elif not all(_hash_matches(folder / 'model' / fname, digest) for fname, digest in hashes.items()):
                    item['status'] = 'invalid'
                    item['reason'] = 'Файли моделі відсутні або змінені'
                else:
                    metadata = _bounded_json(folder / 'model' / 'metadata.json')
                    if metadata.get('dataset_type') != 'self_declared_source_verified_real':
                        item['status'] = 'invalid'
                        item['reason'] = 'Неприпустимий тип навчального набору'
                    else:
                        item['status'] = 'verified_files'
                        item['reason'] = 'Хеші збігаються; юридична достовірність не доведена'
                        item['science_ready'] = _SCIENCE_FILES.issubset(hashes)
                        evaluation = _bounded_json(folder / 'model' / 'evaluation.json')
                        test = evaluation.get('test', {})
                        if isinstance(test, dict):
                            score = test.get('f1')
                            if isinstance(score, (int, float)) and 0 <= score <= 1:
                                item['f1'] = round(float(score), 4)
                        baseline = evaluation.get('baselines', {}).get('facts_tfidf', {}).get('test', {})
                        if isinstance(baseline, dict):
                            score = baseline.get('f1')
                            if isinstance(score, (int, float)) and 0 <= score <= 1:
                                item['baseline_f1'] = round(float(score), 4)
        except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
            item['status'] = 'invalid'
            item['reason'] = 'Пошкоджені або нечитабельні метадані'
        rows.append(item)
    return rows


