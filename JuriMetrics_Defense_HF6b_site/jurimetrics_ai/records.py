"""Validated, bounded plain-text legal records. No code is executed from documents."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import json
import re
from urllib.parse import urlsplit

MAX_FILE_BYTES = 12_000_000
MAX_TEXT_CHARS = 80_000
MAX_RECORDS = 10_000
ID_PATTERN = re.compile(r"^[A-Za-zА-Яа-яІіЇїЄєҐґ0-9_.:-]{1,100}$")
ARTICLE_PATTERN = re.compile(r"(?:ст(?:атт(?:ею|і|я|ю))?\.?\s*)(\d{1,4}(?:[-–]\d{1,3})?)", re.I)
PART_PATTERN = re.compile(r"(?:ч(?:астин(?:ою|и|а))?\.?\s*)(\d{1,2})", re.I)
STATUTE_PATTERN = re.compile(r"\b(?:КУпАП|КУАП|КК\s*України|КПК\s*України|ЦК\s*України)\b", re.I)
END_FACTS = re.compile(r"\b(?:ПОСТАНОВИВ|УХВАЛИВ|ВИРІШИВ|РЕЗОЛЮТИВНА\s+ЧАСТИНА)\b\s*:?", re.I)
START_FACTS = re.compile(r"\b(?:ВСТАНОВИВ|ВСТАНОВИЛА|ВСТАНОВЛЕНО)\b\s*:?", re.I)
PRIVATE_EMAIL = re.compile(r"(?<!\w)[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}(?!\w)")
PRIVATE_PHONE = re.compile(r"(?<!\d)(?:\+?380|0)\s*\(?\d{2}\)?[-\s]*\d{3}[-\s]*\d{2}[-\s]*\d{2}(?!\d)")


def verified_registry_link(case_id: str, url: str) -> bool:
    """Format check only; this cannot establish the legal authenticity of a document."""
    try:
        p = urlsplit(url)
        return (case_id.isdecimal() and p.scheme == 'https'
                and p.hostname == 'reyestr.court.gov.ua'
                and not p.username and not p.password and p.port in (None,443)
                and p.path.rstrip('/') == '/Review/' + case_id
                and not p.query and not p.fragment)
    except (ValueError,AttributeError):
        return False


def redact(text: str) -> str:
    """Minimal output redaction, not legal-grade de-identification."""
    return PRIVATE_PHONE.sub("[PHONE]", PRIVATE_EMAIL.sub("[EMAIL]", text))


def clean_prose(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(text, str):
        raise ValueError("Expected text string")
    if len(text) > max_chars:
        raise ValueError(f"Text exceeds {max_chars} characters")
    return " ".join(text.replace("\x00", " ").split())


def metadata_hint(text: str) -> dict[str, str]:
    """Weak regex hints only; legal norm and law version must be verified."""
    article = ARTICLE_PATTERN.search(text)
    part = PART_PATTERN.search(text)
    statute = STATUTE_PATTERN.search(text)
    norm = statute.group(0).upper().replace(" ", "") if statute else ""
    if norm == "КУАП":
        norm = "КУПАП"
    return {"statute": norm, "article": article.group(1) if article else "", "part": part.group(1) if part else ""}


def extract_procedure(facts: str) -> str:
    """Weak procedural sentence hints, never a substitute for legal annotation."""
    keywords = ("протокол", "свідк", "відео", "доказ", "оскарж", "адвокат", "захисник", "експертиз")
    pieces = re.split(r"(?<=[.!?])\s+", facts)
    return clean_prose(" ".join(piece for piece in pieces if any(k in piece.lower() for k in keywords)))[:4000]


def extract_facts(text: str) -> str:
    """Extract descriptive part; never read the operative outcome as facts."""
    match = START_FACTS.search(text)
    if not match:
        return ""  # Fail closed: unknown structure, rather than leaking verdict words.
    content = text[match.end():]
    end = END_FACTS.search(content)
    return clean_prose(content[:end.start() if end else None])[:12_000]


@dataclass(frozen=True)
class Case:
    case_id: str
    case_group: str
    text: str
    facts: str
    procedure: str
    statute: str
    article: str
    part: str
    law_version: str
    outcome: str
    date: str
    court: str
    source_url: str
    source_verified: bool
    kind: str
    stage: str = ""

    @classmethod
    def from_dict(cls, obj: dict) -> "Case":
        if not isinstance(obj, dict):
            raise ValueError("Each case must be a JSON object")
        case_id = obj.get("case_id")
        if not isinstance(case_id, str) or not ID_PATTERN.fullmatch(case_id):
            raise ValueError("Invalid case_id (1-100 safe characters)")
        values = {}
        for name in ("case_group", "text", "facts", "procedure", "statute", "article", "part", "law_version", "outcome", "date", "court", "source_url", "kind", "stage"):
            raw = obj.get(name, "")
            values[name] = clean_prose(raw, MAX_TEXT_CHARS if name == "text" else 12_000 if name in ("facts", "procedure") else 300)
        if not values["case_group"]:
            values["case_group"] = case_id
        if not ID_PATTERN.fullmatch(values["case_group"]):
            raise ValueError("Invalid case_group")
        if not (values["text"] or values["facts"]):
            raise ValueError(f"{case_id}: at least text or facts required")
        if values["date"]:
            date.fromisoformat(values["date"])
        if values["source_url"]:
            p = urlsplit(values["source_url"])
            if p.scheme != "https" or not p.hostname or p.username or p.password:
                raise ValueError(f"{case_id}: source_url must be an HTTPS URL without credentials")
        flag = obj.get("source_verified", False)
        if not isinstance(flag, bool):
            raise ValueError("source_verified must be boolean")
        if flag and not verified_registry_link(case_id, values["source_url"]):
            raise ValueError("A verified Ukrainian court record requires an exact EDRSR HTTPS Review URL and matching numeric ID")
        if values["kind"] not in ("", "real", "synthetic"):
            raise ValueError("kind must be real or synthetic")
        if not values["facts"] and values["text"]:
            values["facts"] = extract_facts(values["text"])
        if not values["procedure"] and values["facts"]:
            values["procedure"] = extract_procedure(values["facts"])
        hint = metadata_hint(values["text"])
        for name in ("statute", "article", "part"):
            if not values[name]:
                values[name] = hint[name]
        if values["statute"].upper().replace(" ", "") in ("КУАП", "КУПАП"):
            values["statute"] = "КУПАП"
        return cls(case_id=case_id, source_verified=flag, **values)

    @property
    def legally_identified(self) -> bool:
        return all((self.statute, self.article, self.part, self.law_version))

    @property
    def provenance_ok(self) -> bool:
        return self.kind == "real" and self.source_verified and verified_registry_link(self.case_id,self.source_url)

    def safe_summary(self) -> dict:
        return {"case_id": self.case_id, "case_group": self.case_group, "statute": self.statute, "article": self.article,
                "part": self.part, "law_version": self.law_version, "stage": self.stage, "date": self.date,
                "court": self.court, "source_url": self.source_url if self.provenance_ok else "",
                "source_verified": self.source_verified, "kind": self.kind,
                "preview": redact(self.facts[:350])}


def read_jsonl(path: str | Path, *, max_records: int = MAX_RECORDS) -> list[dict]:
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Input file exceeds {MAX_FILE_BYTES} bytes")
    rows = []
    with path.open(encoding="utf-8-sig") as file:
        for lineno, line in enumerate(file, 1):
            if not line.strip():
                continue
            if len(rows) >= max_records:
                raise ValueError("Too many records")
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON, line {lineno}: {exc}") from exc
    return rows


def load_cases(path: str | Path) -> dict[str, Case]:
    out = {}
    for item in read_jsonl(path):
        case = Case.from_dict(item)
        if case.case_id in out:
            raise ValueError(f"Duplicate case_id: {case.case_id}")
        out[case.case_id] = case
    if not out:
        raise ValueError("Empty cases file")
    return out


@dataclass(frozen=True)
class Annotation:
    left: str
    right: str
    label: int
    annotated_by: str
    kind: str
    stage: str = ""

    @classmethod
    def from_dict(cls, obj: dict) -> "Annotation":
        if not isinstance(obj, dict):
            raise ValueError("Pair must be an object")
        a, b = obj.get("left"), obj.get("right")
        if not isinstance(a, str) or not isinstance(b, str) or not ID_PATTERN.fullmatch(a) or not ID_PATTERN.fullmatch(b) or a == b:
            raise ValueError("Pair must have two different valid case IDs")
        if type(obj.get("label")) is not int or obj["label"] not in (0, 1):
            raise ValueError("Pair label must be integer 0 or 1")
        author = obj.get("annotated_by", "")
        kind = obj.get("kind", "real")
        if not isinstance(author, str) or not author.strip() or len(author) > 100 or kind not in ("real", "synthetic"):
            raise ValueError("Pair needs annotated_by and valid kind")
        return cls(left=a, right=b, label=obj["label"], annotated_by=author, kind=kind)


def load_annotations(path: str | Path, cases: dict[str, Case]) -> list[Annotation]:
    seen = set()
    pairs = []
    for obj in read_jsonl(path, max_records=100_000):
        ann = Annotation.from_dict(obj)
        if ann.left not in cases or ann.right not in cases:
            raise ValueError(f"Unknown case referenced: {ann.left}, {ann.right}")
        key = tuple(sorted((ann.left, ann.right)))
        if key in seen:
            raise ValueError(f"Repeated annotated pair: {key}")
        seen.add(key)
        pairs.append(ann)
    if not pairs:
        raise ValueError("Empty annotations file")
    return pairs
