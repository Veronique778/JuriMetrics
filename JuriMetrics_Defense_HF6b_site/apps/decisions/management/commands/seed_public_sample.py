"""Load a bounded, user-approved sample of anonymized official court texts."""
import json
import logging
import os
import re
import base64
from datetime import date
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from pathlib import Path

from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone
from striprtf.striprtf import rtf_to_text

from decisions.models import CourtDecision
from sources.models import DataSource

LOG = logging.getLogger(__name__)
SOURCE_NAME = "ДСА ЄДРСР — вибірка 20 відкритих рішень (демо)"
SOURCE_PAGE = "https://dsa.court.gov.ua/dsa/inshe/oddata/7636/"
MAX_ROWS = 20
MAX_RTF_BYTES = 1_000_000
MAX_TEXT_CHARS = 80_000

_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?38)?0\d(?:[\s().-]?\d){8}(?!\d)")
_IBAN = re.compile(r"\bUA\s?(?:\d\s?){27}\b", re.I)
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_TAX_ID = re.compile(
    r"(?i)(?:РНОКПП|ІПН|ідентифікаційний номер|реєстраційний номер "
    r"облікової картки платника податків)\s*(?:№|:)?\s*\d{8,12}"
)
_PASSPORT = re.compile(
    r"(?i)(?:паспорт(?:ні)? дані|паспорт(?:а|ом)?(?: громадянина)?|"
    r"серія паспорта)\s*(?:серії?\s*)?[A-ZА-ЯІЇЄҐ]{0,3}\s*№?\s*\d{5,12}"
)
_BIRTH_DATE = re.compile(
    r"(?i)(дата народження|народив(?:ся|лася)|дата народж\.?)\s*[:,-]?\s*"
    r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"
)
_ADDRESS = re.compile(
    r"(?i)(?:зареєстрован(?:ий|а|е) за адресою|місце проживання|"
    r"адреса проживання|проживає за адресою)\s*[:,-]?\s*[^\n;]{3,180}"
)
_FULL_NAME = re.compile(
    r"\b[А-ЯІЇЄҐ][а-яіїєґ’'\-]{1,30}\s+"
    r"[А-ЯІЇЄҐ][а-яіїєґ’'\-]{1,30}\s+"
    r"[А-ЯІЇЄҐ][а-яіїєґ’'\-]{1,30}\b"
)
_PSEUDONYM = re.compile(r"\b(?:ОСОБА|ІНФОРМАЦІЯ|АДРЕСА)[_\s]\d+\b", re.I)


def _manifest():
    encoded = os.environ.get("JURIMETRICS_EDRSR_SAMPLE_B64", "").strip()
    if encoded:
        raw = base64.b64decode(encoded, validate=True).decode("utf-8")
    else:
        manifest_path = Path(__file__).resolve().parents[4] / "data" / "public_demo_sample.json"
        raw = manifest_path.read_text(encoding="utf-8")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"Manifest must contain 1..{MAX_ROWS} records")
    checked = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid manifest row")
        doc_id = str(row.get("doc_id", "")).strip()
        case_number = str(row.get("case_number", "")).strip()
        source_url = str(row.get("source_url", "")).strip()
        parsed = urlparse(source_url)
        if (
            not doc_id.isdigit()
            or not case_number
            or doc_id in seen
            or parsed.scheme != "https"
            or parsed.hostname != "od.reyestr.court.gov.ua"
            or not parsed.path.startswith("/files/")
        ):
            raise ValueError("Manifest contains an invalid or duplicate source")
        decision_date = date.fromisoformat(str(row.get("decision_date", "")))
        seen.add(doc_id)
        checked.append({
            "doc_id": doc_id,
            "case_number": case_number[:120],
            "decision_date": decision_date,
            "court_name": str(row.get("court_name", ""))[:255],
            "category": str(row.get("category", ""))[:160],
            "source_url": source_url,
        })
    return checked


def _fetch_rtf(url):
    request = Request(url, headers={"User-Agent": "JuriMetrics public demo importer/1.0"})
    with urlopen(request, timeout=12) as response:
        final = urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != "od.reyestr.court.gov.ua":
            raise ValueError("Source redirected outside the official open-data host")
        payload = response.read(MAX_RTF_BYTES + 1)
    if len(payload) > MAX_RTF_BYTES:
        raise ValueError("Source document exceeds the demo import size limit")
    return rtf_to_text(payload.decode("latin-1"), encoding="cp1251", errors="ignore")


def sanitize_public_text(text):
    text = (text or "")[:MAX_TEXT_CHARS]
    # Source rows are accepted only if the official text already masks parties.
    if len(_PSEUDONYM.findall(text)) < 3:
        raise ValueError("Source text is missing official anonymization markers")
    text = _EMAIL.sub("[EMAIL REDACTED]", text)
    text = _PHONE.sub("[PHONE REDACTED]", text)
    text = _IBAN.sub("[ACCOUNT REDACTED]", text)
    text = _CARD.sub("[NUMBER REDACTED]", text)
    text = _TAX_ID.sub("[TAX ID REDACTED]", text)
    text = _PASSPORT.sub("[PASSPORT REDACTED]", text)
    text = _BIRTH_DATE.sub(r"\1: [DATE REDACTED]", text)
    text = _ADDRESS.sub("[ADDRESS REDACTED]", text)
    # The selected corpus entries passed this same full-name screen locally;
    # mask any remaining capitalized three-part names defensively.
    text = _FULL_NAME.sub("[PERSON REDACTED]", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if len(text) < 1000:
        raise ValueError("Sanitized source text is too short for the demo")
    return text


class Command(BaseCommand):
    help = "Load the small public-source decision sample configured for the Render demo."

    def handle(self, *args, **options):
        try:
            rows = _manifest()
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.stderr.write(self.style.WARNING(f"Public sample skipped: {exc}"))
            return

        source, _ = DataSource.objects.get_or_create(
            name=SOURCE_NAME,
            defaults={"url": SOURCE_PAGE, "dataset_version": "sample-20", "is_synthetic": False},
        )
        if source.is_synthetic:
            self.stderr.write(self.style.ERROR("Public sample source is incorrectly marked synthetic"))
            return

        imported = skipped = 0
        for row in rows:
            identifier = f"edrsr-open:{row['doc_id']}"
            if CourtDecision.objects.filter(source=source, source_identifier=identifier).exists():
                imported += 1
                continue
            try:
                plain_text = sanitize_public_text(_fetch_rtf(row["source_url"]))
            except Exception as exc:
                skipped += 1
                LOG.warning("Public EDRSR sample item %s skipped (%s)", row["doc_id"], type(exc).__name__)
                continue

            defaults = {
                "case_number": row["case_number"],
                "article": "",
                "article_part": "",
                "category": row["category"],
                "decision_date": row["decision_date"],
                "court_name": row["court_name"],
                "judge_name": "",
                "circumstances": plain_text[:2400],
                "features": {},
                "procedural_context": "Офіційний відкритий текст ЄДРСР; демо-вибірка",
                "outcome": "",
                "source_url": row["source_url"],
                "full_text": plain_text,
                "verification_status": "unverified",
                "imported_at": timezone.now(),
            }
            with transaction.atomic():
                CourtDecision.objects.update_or_create(
                    source=source,
                    source_identifier=identifier,
                    defaults=defaults,
                )
            imported += 1

        source.dataset_version = "sample-20"
        source.last_import_at = timezone.now()
        source.save(update_fields=("dataset_version", "last_import_at"))
        message = f"Official public demo decisions refreshed: {imported}; skipped: {skipped}."
        self.stdout.write(self.style.SUCCESS(message) if imported else self.style.WARNING(message))
