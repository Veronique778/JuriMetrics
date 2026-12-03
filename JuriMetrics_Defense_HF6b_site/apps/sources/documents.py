"""Bounded local document readers. Never fetch URLs or extract ZIPs to disk."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import PurePosixPath
import re
import stat
import zipfile

from django.core.exceptions import ValidationError

SUPPORTED_EXTENSIONS = {'.csv', '.tsv', '.json', '.jsonl', '.txt', '.pdf', '.zip'}
PROCESSING_VERSION = 'jurimetrics-local-ingest-1'
MAX_RECORDS = 10_000


def document_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _decode(content, suffix):
    try:
        return content.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        if suffix in {'.csv', '.tsv', '.txt'}:
            try:
                return content.decode('cp1251')
            except UnicodeDecodeError:
                pass
        raise ValidationError('Текст має бути UTF-8; CSV/TXT також підтримують Windows-1251.') from exc


def _text_record(text):
    if not text.strip():
        raise ValidationError('Документ не містить текстового шару або текст порожній.')
    # Only literal metadata with explicit labels; leave everything else unknown.
    result = {'full_text': text, 'case_number': '', 'article': ''}
    match = re.search(r'(?im)\bсправа\s*(?:№|N)\s*([\dА-Яа-яІіЇїЄєҐґA-Za-z/\-]+)', text)
    if match:
        result['case_number'] = match.group(1)
    return result


def _parse_plain(content, filename):
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix == '.pdf':
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValidationError('Для PDF з текстовим шаром встановіть необов’язкову залежність pypdf; OCR не виконується.') from exc
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise ValidationError('Зашифрований PDF не підтримується.')
            if len(reader.pages) > 500:
                raise ValidationError('PDF перевищує ліміт 500 сторінок.')
            text_parts = []
            characters = 0
            for page in reader.pages:
                text = page.extract_text() or ''
                characters += len(text)
                if characters > 2_000_000:
                    raise ValidationError('Текст PDF перевищує ліміт 2 000 000 символів.')
                text_parts.append(text)
            return [_text_record('\n'.join(text_parts))]
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError('Не вдалося прочитати PDF із текстовим шаром.') from exc
    text = _decode(content, suffix)
    if suffix == '.txt':
        return [_text_record(text)]
    if suffix == '.json':
        try:
            records = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationError(f'Некоректний JSON: {exc.msg}.') from exc
        if not isinstance(records, list):
            raise ValidationError('JSON має містити масив записів.')
    elif suffix == '.jsonl':
        records = []
        for line_number, line in enumerate(io.StringIO(text), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append({'_parse_error': f'JSONL рядок {line_number}: некоректний JSON.'})
            if len(records) > MAX_RECORDS:
                raise ValidationError('Один пакет імпорту може містити не більше 10 000 рядків.')
    elif suffix in {'.csv', '.tsv'}:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=',;\t').delimiter
        except csv.Error:
            delimiter = '\t' if suffix == '.tsv' else ';' if text[:4096].count(';') > text[:4096].count(',') else ','
        records = []
        try:
            for record in csv.DictReader(io.StringIO(text), delimiter=delimiter):
                records.append(record)
                if len(records) > MAX_RECORDS:
                    raise ValidationError('Один пакет імпорту може містити не більше 10 000 рядків.')
        except csv.Error as exc:
            raise ValidationError('Некоректна таблиця CSV.') from exc
    else:
        raise ValidationError(f'Непідтримуваний формат документа: {suffix}.')
    if not records:
        raise ValidationError('Файл не містить записів.')
    if not all(isinstance(record, dict) for record in records):
        raise ValidationError("Кожен запис має бути JSON-об'єктом або рядком CSV.")
    if len(records) > MAX_RECORDS:
        raise ValidationError('Один пакет імпорту може містити не більше 10 000 рядків.')
    return records


def read_upload(content, filename, expanded_limit):
    """Return (records, manifest). Unsafe ZIP envelopes abort before any DB write."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValidationError('Підтримуються CSV, TSV, JSON, JSONL, TXT, PDF та ZIP.')
    manifest = {'processing_version': PROCESSING_VERSION, 'upload_sha256': hashlib.sha256(content).hexdigest(), 'documents': []}
    if suffix != '.zip':
        records = _parse_plain(content, filename)
        for record in records:
            record['_import_filename'] = filename
        return records, manifest
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > 1000:
                raise ValidationError('ZIP перевищує ліміт 1000 файлів.')
            total_size = 0
            files = []
            for member in members:
                path = PurePosixPath(member.filename.replace('\\', '/'))
                if path.is_absolute() or '..' in path.parts or (path.parts and ':' in path.parts[0]) or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValidationError('ZIP містить небезпечний шлях або символічне посилання.')
                if member.flag_bits & 1:
                    raise ValidationError('Зашифрований ZIP не підтримується.')
                if member.is_dir():
                    continue
                total_size += member.file_size
                if total_size > expanded_limit:
                    raise ValidationError('Розпакований ZIP перевищує налаштований ліміт розміру.')
                if path.suffix.lower() not in SUPPORTED_EXTENSIONS - {'.zip'}:
                    raise ValidationError('ZIP може містити лише CSV, TSV, JSON, JSONL, TXT або PDF без вкладених архівів.')
                files.append(member)
            records = []
            for member in files:
                try:
                    with archive.open(member) as stream:
                        payload = stream.read(expanded_limit + 1)
                    if len(payload) > expanded_limit:
                        raise ValidationError('ZIP-документ перевищує ліміт розміру.')
                    parsed = _parse_plain(payload, member.filename)
                except ValidationError as exc:
                    parsed = [{'_parse_error': '; '.join(exc.messages)}]
                for record in parsed:
                    record['_import_filename'] = member.filename
                records.extend(parsed)
                if len(records) > MAX_RECORDS:
                    raise ValidationError('Один пакет імпорту може містити не більше 10 000 рядків.')
            if not records:
                raise ValidationError('ZIP не містить документів.')
            return records, manifest
    except (zipfile.BadZipFile, RuntimeError, EOFError, NotImplementedError) as exc:
        raise ValidationError('Некоректний або непідтримуваний ZIP.') from exc
