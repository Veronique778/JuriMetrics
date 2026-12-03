"""Offline evidence that a corpus archive was downloaded by JuriMetrics from a listed DSA open-data resource.

This checks the app-generated local download manifest against the exact file and its SHA-256.
It is NOT a cryptographic signature from the data publisher. Unattested user files remain manual.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


_OFFICIAL_URL_PATTERNS = (
    re.compile(r'^https://(?:court\.gov\.ua|dsa\.court\.gov\.ua)/storage/portal/open_data_files/\d+/\d+/[\w-]+\.zip$', re.I),
    re.compile(r'^https://data\.gov\.ua/dataset/[\w-]+/resource/[\w-]+/download/edrsr_data_20\d\d\.zip$', re.I),
)


def is_official_archive_url(url: str) -> bool:
    """Only specific publicly listed dataset resource URL shapes, never arbitrary URLs on official hosts."""
    return isinstance(url, str) and any(p.fullmatch(url) for p in _OFFICIAL_URL_PATTERNS)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for part in iter(lambda: fh.read(2 ** 20), b''):
            h.update(part)
    return h.hexdigest()


def check_download_provenance(path, *, source_url: str = '') -> dict:
    """Returns verified=True only if the local manifest exists, is consistent and hashes the precise archive."""
    path = Path(path)
    out = {'verified': False, 'url': '', 'sha256': '', 'reason': ''}
    if not path.is_file():
        out['reason'] = 'архів відсутній'
        return out
    mf = path.with_name(path.name + '.provenance.json')
    if not mf.is_file():
        out['reason'] = 'немає маніфесту завантаження з офіційного джерела (локальний файл не верифіковано)'
        return out
    try:
        if mf.stat().st_size > 65536:
            raise ValueError('маніфест завеликий')
        manifest = json.loads(mf.read_text(encoding='utf-8'))
        url = manifest.get('url', '')
        if not is_official_archive_url(url):
            raise ValueError('посилання не є ресурсом офіційного набору ЄДРСР')
        if source_url and source_url != url:
            raise ValueError('URL джерела не збігається з URL маніфесту')
        claimed_path = Path(manifest.get('path', ''))
        if not claimed_path.is_absolute() or claimed_path.resolve() != path.resolve():
            raise ValueError('маніфест стосується іншого файлу')
        if not manifest.get('ok') or not re.fullmatch(r'[0-9a-f]{64}', manifest.get('sha256', '')):
            raise ValueError('маніфест не містить допустимої контрольної суми')
        expected = manifest['sha256']
        if path.stat().st_size != int(manifest.get('size', -1)):
            raise ValueError('розмір файлу не збігається з маніфестом')
        if file_sha256(path) != expected:
            raise ValueError('SHA-256 архіву не збігається з маніфестом')
        out.update(verified=True, url=url, sha256=expected,
                   reason='файл збігається з локальним маніфестом завантаження JuriMetrics з офіційного ресурсу; '
                          'маніфест не є цифровим підписом ДСА')
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        out['reason'] = f'маніфест не підтверджує походження: {exc}'
    return out
