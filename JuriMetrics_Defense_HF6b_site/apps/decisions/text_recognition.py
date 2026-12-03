import re
from datetime import date

from decisions.normalization import normalize_search_text


CASE_NUMBER_PATTERN = re.compile(
    r"\b(?:справа|провадження)\s*(?:№|no\.?\s*)?\s*"
    r"(\d{1,8}/\d{1,8}/\d{1,4}(?:/\d{1,4})?)",
    re.IGNORECASE,
)
ARTICLE_PATTERN = re.compile(
    r"\b(?:статт\w*|ст\.)\s*(?:№\s*)?(\d{1,3}(?:-\d{1,2})?(?:-\d{1,2})?)",
    re.IGNORECASE,
)
PART_PATTERN = re.compile(r"\b(?:частин\w*|ч\.)\s*(\d{1,2})", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{2}[./]\d{2}[./]\d{4})\b"
)
JUDGE_PATTERN = re.compile(
    r"(?:головуюч\w*\s+судд\w*|судд\w*)\s*[:\-]?\s*"
    r"([А-ЯІЇЄҐ][А-Яа-яІіЇїЄєҐґ'’\- ]{2,80})",
    re.IGNORECASE,
)
COURT_LINE_PATTERN = re.compile(r"^\s*[^.!?]{0,240}\bсуд\b[^.!?]{0,160}", re.IGNORECASE)
LEGAL_CODE_PATTERNS = (
    (re.compile(r"\bкупап\b|кодекс\w*\s+україни\s+про\s+адміністративн", re.IGNORECASE), "КУпАП"),
    (re.compile(r"\bкк\s+україни\b|кримінальн\w*\s+кодекс\w*", re.IGNORECASE), "КК України"),
    (re.compile(r"\bкпк\s+україни\b|кримінальн\w*\s+процесуальн\w*\s+кодекс\w*", re.IGNORECASE), "КПК України"),
    (re.compile(r"\bцк\s+україни\b|цивільн\w*\s+кодекс\w*", re.IGNORECASE), "ЦК України"),
)


def _field(value, evidence="", status=None):
    return {
        "value": value,
        "status": status or ("explicit" if value else "not_found"),
        "evidence": evidence[:240],
    }


def _date_value(raw_date):
    try:
        if "-" in raw_date:
            return date.fromisoformat(raw_date).isoformat()
        separator = "." if "." in raw_date else "/"
        day, month, year = raw_date.split(separator)
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return ""


def extract_decision_fields(text):
    case_match = CASE_NUMBER_PATTERN.search(text)
    article_match = ARTICLE_PATTERN.search(text)
    part_match = PART_PATTERN.search(text)
    date_match = DATE_PATTERN.search(text)
    judge_match = JUDGE_PATTERN.search(text)
    court_match = next(
        (
            match
            for line in text.splitlines()
            if (
                (match := COURT_LINE_PATTERN.search(line))
                and "суддя" not in normalize_search_text(line)
            )
        ),
        None,
    )
    code_match = next(
        (
            (pattern.search(text), label)
            for pattern, label in LEGAL_CODE_PATTERNS
            if pattern.search(text)
        ),
        (None, ""),
    )

    case_evidence = case_match.group(0) if case_match else ""
    article_evidence = article_match.group(0) if article_match else ""
    part_evidence = part_match.group(0) if part_match else ""
    date_evidence = date_match.group(0) if date_match else ""
    judge_evidence = judge_match.group(0) if judge_match else ""
    court_evidence = court_match.group(0).strip() if court_match else ""
    code_evidence = code_match[0].group(0) if code_match[0] else ""

    extracted_date = _date_value(date_match.group(1)) if date_match else ""
    return {
        "case_number": _field(case_match.group(1) if case_match else "", case_evidence),
        "article": _field(article_match.group(1) if article_match else "", article_evidence),
        "article_part": _field(part_match.group(1) if part_match else "", part_evidence),
        "decision_date": _field(
            extracted_date,
            date_evidence,
            "needs_confirmation" if date_match else None,
        ),
        "court_name": _field(court_evidence, court_evidence),
        "judge_name": _field(
            judge_match.group(1).strip(" .,:;\t") if judge_match else "",
            judge_evidence,
        ),
        "legal_code": _field(code_match[1], code_evidence),
        "category": _field(""),
        "procedural_context": _field(""),
        "outcome": _field(""),
        "source_identifier": _field(""),
        "source_url": _field(""),
    }
