import json
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from django.core.exceptions import ValidationError
from django.conf import settings
from django.core.validators import URLValidator
from django.db import transaction
from django.utils import timezone

from core.validators import normalize_feature_map
from decisions.models import CourtDecision
from sources.models import DataSource, ImportBatch
from sources.dsa_metadata_v17 import looks_like_dsa_row, map_dsa_row
from sources.documents import read_upload, document_hash
from jurimetrics_ai.custom_engine.fact_extractor import extract_facts
from jurimetrics_ai.custom_engine.preprocessing import MAX_TEXT


REQUIRED_FIELDS = {"case_number", "article"}
TEXT_LIMITS = {
    "source_identifier": 160,
    "case_number": 120,
    "article": 100,
    "article_part": 80,
    "category": 160,
    "court_name": 255,
    "judge_name": 255,
    "procedural_context": 255,
    "outcome": 255,
}


def _records_from_upload(uploaded_file):
    """Compatibility wrapper for older callers; parsing stays local and bounded."""
    content = uploaded_file.read(settings.IMPORT_MAX_BYTES + 1)
    if len(content) > settings.IMPORT_MAX_BYTES:
        raise ValidationError("Файл перевищує налаштований ліміт розміру.")
    records, _ = read_upload(content, uploaded_file.name, getattr(settings, "IMPORT_MAX_EXPANDED_BYTES", 4 * settings.IMPORT_MAX_BYTES))
    return records


def _validate_record(row, row_number):
    errors = []
    if row.get("_parse_error"):
        return {}, [f"Рядок {row_number}: {row['_parse_error']}"]
    if None in row:
        errors.append(f"Рядок {row_number}: кількість колонок CSV не відповідає заголовку.")
    record = {str(key).strip(): value for key, value in row.items() if key is not None}
    if looks_like_dsa_row(record):
        try:
            record = map_dsa_row(record)
        except ValueError as exc:
            return {}, [f"Рядок {row_number}: {exc}"]
    has_text = any(isinstance(record.get(key), str) and record[key].strip() for key in ("full_text", "circumstances"))
    required = set() if has_text else {"case_number"} if record.get("_dsa_metadata_only") is True else REQUIRED_FIELDS
    for field in required:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Рядок {row_number}: обов'язкове поле «{field}» відсутнє.")
    normalized = {}
    for field, limit in TEXT_LIMITS.items():
        value = record.get(field, "")
        if value is None:
            value = ""
        if not isinstance(value, str):
            errors.append(f"Рядок {row_number}: поле «{field}» має бути текстом.")
            value = ""
        value = value.strip()
        if len(value) > limit:
            errors.append(f"Рядок {row_number}: поле «{field}» перевищує {limit} символів.")
        normalized[field] = value

    decision_date = None
    raw_date = record.get("decision_date", "")
    if raw_date not in ("", None):
        if not isinstance(raw_date, str):
            errors.append(f"Рядок {row_number}: дата має бути у форматі YYYY-MM-DD.")
        else:
            try:
                decision_date = date.fromisoformat(raw_date.strip())
            except ValueError:
                errors.append(f"Рядок {row_number}: дата має бути у форматі YYYY-MM-DD.")

    source_url = record.get("source_url", "")
    if source_url is None:
        source_url = ""
    if not isinstance(source_url, str):
        errors.append(f"Рядок {row_number}: «source_url» має бути текстом.")
        source_url = ""
    source_url = source_url.strip()
    if len(source_url) > 1000:
        errors.append(f"Рядок {row_number}: URL перевищує 1000 символів.")
    if source_url:
        try:
            parsed_url = urlsplit(source_url)
            if parsed_url.username or parsed_url.password:
                raise ValidationError("URL не може містити облікові дані.")
            URLValidator(schemes=("http", "https"))(source_url)
        except (ValidationError, ValueError):
            errors.append(f"Рядок {row_number}: «source_url» має бути коректним HTTP(S) URL.")

    circumstances = record.get("circumstances", "")
    full_text = record.get("full_text", "")
    if not isinstance(circumstances, str) or not isinstance(full_text, str):
        errors.append(f"Рядок {row_number}: текстові поля обставин і рішення мають бути рядками.")
        circumstances = circumstances if isinstance(circumstances, str) else ""
        full_text = full_text if isinstance(full_text, str) else ""
    if len(circumstances) > 2_000_000 or len(full_text) > 2_000_000:
        errors.append(f"Рядок {row_number}: текст перевищує ліміт 2 000 000 символів.")
    features = record.get("features", {})
    if isinstance(features, str):
        try:
            features = json.loads(features) if features.strip() else {}
        except json.JSONDecodeError:
            errors.append(f"Рядок {row_number}: «features» має містити коректний JSON-об'єкт.")
            features = {}
    if not isinstance(features, dict):
        errors.append(f"Рядок {row_number}: «features» має бути JSON-об'єктом.")
        features = {}
    normalized_features, feature_errors = normalize_feature_map(features)
    errors.extend(f"Рядок {row_number}: {error}" for error in feature_errors)

    # Uploaded "verified" is a claim, never independent human verification.
    requested_status = record.get("verification_status", "unverified") or "unverified"
    if not isinstance(requested_status, str) or requested_status not in {"unverified", "verified", "needs_review"}:
        errors.append(f"Рядок {row_number}: невідомий статус перевірки.")
    verification_status = "needs_review" if isinstance(requested_status, str) and requested_status in {"verified", "needs_review"} else "unverified"
    normalized.update(
        verification_status=verification_status,
        decision_date=decision_date,
        source_url=source_url,
        circumstances=circumstances.strip(),
        full_text=full_text.strip(),
        features=normalized_features,
    )
    return normalized, errors


@transaction.atomic
def import_decisions(*, uploaded_file, source_name, source_url="", dataset_version="",
                     is_synthetic=False, uploaded_by=None):
    if uploaded_file.size > settings.IMPORT_MAX_BYTES:
        raise ValidationError("Файл перевищує налаштований ліміт розміру.")
    suffix = Path(uploaded_file.name).suffix.lower()
    if source_url:
        URLValidator(schemes=("http", "https"))(source_url)
        if len(source_url) > 1000 or urlsplit(source_url).username or urlsplit(source_url).password:
            raise ValidationError("URL джерела має бути до 1000 символів без облікових даних.")
    source_name = source_name.strip()
    if not source_name or len(source_name) > 200:
        raise ValidationError("Потрібна назва джерела до 200 символів.")
    if len(dataset_version) > 120:
        raise ValidationError("Версія набору перевищує 120 символів.")
    content = uploaded_file.read(settings.IMPORT_MAX_BYTES + 1)
    if len(content) > settings.IMPORT_MAX_BYTES:
        raise ValidationError("Файл перевищує налаштований ліміт розміру.")
    rows, manifest = read_upload(content, uploaded_file.name, getattr(settings, "IMPORT_MAX_EXPANDED_BYTES", 4 * settings.IMPORT_MAX_BYTES))
    if len(rows) > 10000:
        raise ValidationError("Один пакет імпорту може містити не більше 10 000 рядків.")
    valid_records = []
    errors = []
    rejected = 0
    errors_truncated = False
    for row_number, row in enumerate(rows, start=2):
        record, row_errors = _validate_record(row, row_number)
        if row_errors:
            rejected += 1
            manifest["documents"].append({"row": row_number, "filename": row.get("_import_filename", ""), "status": "rejected", "errors": row_errors[:5]})
            remaining_error_slots = max(0, 100 - len(errors))
            errors.extend(row_errors[:remaining_error_slots])
            if len(row_errors) > remaining_error_slots and not errors_truncated:
                errors.append("Показано перші 100 помилок; інші помилки не перелічено.")
                errors_truncated = True
        else:
            valid_records.append((record, row_number, row))

    source, created = DataSource.objects.get_or_create(
        name=source_name,
        defaults={
            "url": source_url,
            "dataset_version": dataset_version,
            "is_synthetic": is_synthetic,
        },
    )
    if not created and source.is_synthetic != is_synthetic:
        raise ValidationError(
            "Ознака синтетичного джерела не збігається з попередніми імпортами. "
            "Перевірте джерело або використайте окрему назву."
        )
    if not created and source_url and source.url and source.url != source_url:
        raise ValidationError(
            "URL джерела відрізняється від попередніх імпортів; "
            "використайте окрему назву джерела або перевірте походження."
        )
    if (
        not created
        and dataset_version
        and source.dataset_version
        and source.dataset_version != dataset_version
    ):
        raise ValidationError(
            "Версія набору відрізняється від попередніх імпортів; "
            "використайте окрему назву джерела для нової версії."
        )
    if source_url and not source.url:
        source.url = source_url
    if dataset_version and not source.dataset_version:
        source.dataset_version = dataset_version
    source.save()

    imported_at = timezone.now()
    import_format = {".json": "json", ".jsonl": "jsonl", ".csv": "csv", ".tsv": "csv", ".txt": "text", ".pdf": "pdf", ".zip": "zip"}[suffix]
    batch = ImportBatch.objects.create(
        source=source,
        uploaded_by=uploaded_by,
        original_filename=Path(uploaded_file.name).name[:255],
        dataset_version=dataset_version,
        import_format=import_format,
        status=(
            ImportBatch.Status.COMPLETED_WITH_ERRORS
            if errors
            else ImportBatch.Status.COMPLETED
        ),
        processed_count=len(rows),
        rejected_count=rejected,
        errors=errors[:100],
        manifest=manifest,
    )
    accepted = 0
    duplicates = 0
    for record, row_number, raw in valid_records:
        decision = CourtDecision(
            source=source,
            import_batch=batch,
            imported_at=imported_at,
            **record,
        )
        decision.fingerprint = decision.build_fingerprint()
        if decision.source_identifier:
            existing = CourtDecision.objects.filter(
                source=source,
                source_identifier=decision.source_identifier,
            ).first()
            # Never silently discard changed content under the same document ID.
            if existing and existing.fingerprint != decision.fingerprint:
                batch.rejected_count += 1
                batch.errors = (batch.errors + [f"Рядок {row_number}: ідентифікатор рішення вже існує з іншим вмістом; потрібна ручна перевірка."])[:100]
                batch.status = ImportBatch.Status.COMPLETED_WITH_ERRORS
                manifest["documents"].append({"row": row_number, "filename": raw.get("_import_filename", ""), "source_identifier": decision.source_identifier, "status": "conflicting_document_id"})
                continue
            duplicate = existing is not None
        else:
            existing = CourtDecision.objects.filter(
                source=source,
                source_identifier="",
                fingerprint=decision.fingerprint,
            ).first()
            duplicate = existing is not None
        if duplicate:
            duplicates += 1
        else:
            decision.save()
            accepted += 1
        fact_text = decision.full_text or decision.circumstances
        manifest["documents"].append({
            "row": row_number,
            "filename": raw.get("_import_filename", ""),
            "decision_id": decision.pk if not duplicate else existing.pk,
            "source_identifier": decision.source_identifier,
            "text_sha256": document_hash(fact_text),
            "extracted_facts": extract_facts(fact_text[:MAX_TEXT]),
            "fact_text_chars": min(len(fact_text), MAX_TEXT),
            "total_text_chars": len(fact_text),
            "fingerprint": decision.fingerprint,
            "verification_claim": raw.get("verification_status", "unverified"),
            "verification_status": decision.verification_status if not duplicate else existing.verification_status,
            "status": "duplicate" if duplicate else "accepted",
        })

    source.last_import_at = imported_at
    source.save(update_fields=("url", "dataset_version", "is_synthetic", "last_import_at"))
    batch.accepted_count = accepted
    batch.duplicate_count = duplicates
    batch.manifest = manifest
    batch.save(update_fields=("accepted_count", "duplicate_count", "rejected_count", "errors", "status", "manifest"))
    return batch
