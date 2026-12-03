"""Offline, explainable Ukrainian/Russian search ranking over *available* records.

No weights are called 'trained'. No outcome labels are used as evidence of factual
similarity. Never guesses a law article from an ordinary event description.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


SYNONYMS = {
    "fraud": ("шахрай", "шахра", "мошенн", "обман", "обдур", "ошука", "заволод", "афер", "виман"),
    "money": ("грош", "кошт", "денег", "деньг", "переказ", "платіж", "банків", "картк", "карту", "рахунк"),
    "collision": ("збив", "збила", "збит", "наїх", "наех", "сбил", "сбила", "наїзд", "авар", "дтп", "зіткн"),
    "pedestrian": ("пішох", "пешеход", "перехож", "переход", "пішохідк"),
    "refusal": ("відмов", "отказ", "відмовив", "відмовил", "не пройшов огляд", "не пройшла огляд"),
    "test": ("огляд", "освідчен", "освидетел", "драгер", "drager", "алкотест"),
    "intox": ("сп'ян", "спян", "алкогол", "нетверез", "п'ян", "пьян", "опьян"),
    "theft": ("крадіж", "вкрав", "украв", "вкрал", "украл", "краж", "викрав", "викрал", "похит"),
    "injury": ("травм", "ушкоджен", "поврежден", "тілесн", "телесн"),
    "fatal": ("загин", "загиб", "помер", "смерт", "погиб", "не вижив"),
    "bribery": ("хабар", "взят", "неправомірн", "вигод", "корупц"),
    "drugs": ("наркот", "канаб", "марихуан", "психотроп", "збут"),
    "evidence": ("відео", "видео", "камер", "свідок", "свидетел", "протокол"),
}

LABELS = {
    "fraud": "Обман / шахрайство", "money": "Кошти", "collision": "Дорожня подія",
    "pedestrian": "Пішохід", "refusal": "Відмова", "test": "Огляд", "intox": "Сп’яніння",
    "theft": "Викрадення", "injury": "Ушкодження", "fatal": "Загибель", "bribery": "Хабар",
    "drugs": "Наркотичні речовини", "evidence": "Докази",
}
STOP = frozenset("що які було була були вони вона його її особа особи demo цей цієї це для від через тому суд суддя справу рішення судове потрібно знайти шукаю схожі та або але як який при про над під між той ці ті чи було були".split())


def normalize(value):
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("’", "'").replace("ʼ", "'").replace("`", "'").replace("ё", "е")
    return " ".join(re.findall(r"[\w']+", text, re.UNICODE))


def concepts(text):
    normalized = normalize(text)
    return tuple(key for key, variants in SYNONYMS.items() if any(variant in normalized for variant in variants))


def tokens(text):
    return frozenset(w for w in normalize(text).split() if len(w) > 2 and w not in STOP and not w.isdigit())


def chargrams(text, n=3):
    value = normalize(text).replace(" ", "")[:1600]
    return set(value[i:i+n] for i in range(max(0,len(value)-n+1)))


def factual_text(record):
    """Strip dispositive sections from every text channel, including LegalRecord.text."""
    try:
        from jurimetrics_ai.retrieval_v10 import fact_only
    except ImportError:
        def fact_only(value):
            return re.split(r"\b(?:ПОСТАНОВИВ|УХВАЛИВ|ВИРІШИВ)\s*:", value, maxsplit=1, flags=re.I)[0]
    values = []
    for field in ("circumstances", "facts", "text", "full_text"):
        value = str(getattr(record, field, "") or "")
        if value:
            cleaned = fact_only(value)[:3500].strip()
            if cleaned and cleaned not in values:
                values.append(cleaned)
    return " ".join(values)


def metadata_text(record):
    return " ".join(str(getattr(record, field, "") or "") for field in ("case_number", "case_id", "source_identifier", "article", "article_part", "court_name", "court", "category", "procedural_context"))


def _fact_states(text):
    try:
        from jurimetrics_ai.factual_constraints import evidence_flags
        flags = evidence_flags(text)
        return {k: v for k, v in flags.items() if k in ("fatality", "intoxication") and v not in (None, "unknown", "unspecified")}
    except (ImportError, ValueError, TypeError):
        return {}


def _opposes(key, a, b):
    return (key == "fatality" and {a,b} == {"fatal", "survived"}) or (key == "intoxication" and {a,b} == {"sober", "reported"})


@dataclass(frozen=True)
class RankedResult:
    record: object
    score: int
    reasons: tuple[str,...]
    metadata_only: bool


def rank_records(query, records, *, article="", max_results=30, event=""):
    """Return bounded, transparent rankings; never fabricate candidates.

    Unlike old `interpret_search_query`, unrecognised words may still match
    characters and tokens. Searches by exact case number work with metadata only.
    """
    query = str(query or "")[:2400].strip()
    requested = set(concepts(query))
    if event and event in SYNONYMS:
        requested.add(event)
    query_tok = tokens(query)
    grams = chargrams(query)
    nquery = normalize(query)
    q_states = _fact_states(query)
    output = []
    for record in records:
        if article:
            from decisions.preliminary_search import article_matches
            if not article_matches(getattr(record, 'article', ''), article):
                continue
        body = factual_text(record)
        meta = metadata_text(record)
        searchable = normalize(body + " " + meta)
        normalized_meta = normalize(meta)
        is_metadata = not bool(body.strip())
        if not query and not requested:
            output.append(RankedResult(record, 0, ("Відповідає вибраним фільтрам",), is_metadata))
            continue
        if not searchable:
            continue
        score = 0
        reasons = []
        # Strong identifier match works even when there is no full text.
        case_id = normalize(str(getattr(record, "case_number", "") or getattr(record, "case_id", "")))
        if nquery and (nquery == case_id or nquery == normalize(getattr(record, "source_identifier", ""))):
            score += 100
            reasons.append("Точний номер рішення / справи")
        if is_metadata:
            if score:
                output.append(RankedResult(record, score, tuple(reasons), True))
            continue
        matched = requested & set(concepts(body))
        if matched:
            score += min(50, 15 * len(matched))
            reasons.append("Збіг ознак: " + ", ".join(LABELS.get(x,x) for x in sorted(matched)[:5]))
        # Match base forms to handle Ukrainian inflection and typos.
        doc_tok = tokens(body)
        overlap = query_tok & doc_tok
        if overlap:
            score += min(40, 8 * len(overlap))
            reasons.append("Спільні слова: " + ", ".join(sorted(overlap)[:4]))
        stems = {t[:5] for t in query_tok if len(t)>=5} & {t[:5] for t in doc_tok if len(t)>=5}
        if stems:
            score += min(20, 4 * len(stems))
        # Character n-grams rescue queries outside our dictionary.
        if grams and (doc_grams := chargrams(body)):
            coefficient = len(grams & doc_grams) / max(1,len(grams))
            if coefficient >= 0.12:
                score += round(25 * coefficient)
                if not reasons:
                    reasons.append("Текстова подібність")
        # Penalise explicit contradictory facts, without interpreting unknown states.
        states = _fact_states(body)
        opposites = [key for key, value in q_states.items() if key in states and _opposes(key,value,states[key])]
        if opposites:
            score -= 55
            reasons.append("Увага: суперечливі факти — перевірити вручну")
        if requested and not matched and not overlap and score < 65:
            continue
        if score > 0:
            output.append(RankedResult(record, score, tuple(reasons[:4]), is_metadata))
    if query or requested:
        output.sort(key=lambda h: (-h.score, str(getattr(h.record,"case_number","") or getattr(h.record,"case_id",""))))
    return output[:max(1,min(3000,max_results))]
