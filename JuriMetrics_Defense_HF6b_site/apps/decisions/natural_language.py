import re
from dataclasses import dataclass
from datetime import date

from decisions.normalization import normalize_search_text


STOP_WORDS = {
    "а", "але", "або", "в", "від", "для", "до", "за", "і", "із", "й",
    "на", "не", "про", "та", "у", "це", "що", "як", "суд", "справа",
    "потрібно", "знайти", "знайди", "порівняти", "рішення", "рішеннями",
    "подібні", "однаковими", "різними", "результати", "справи", "справ",
    "обставинами", "схожі", "аналогічні",
}

LEGAL_CODES = (
    (re.compile(r"\bкупап\b", re.IGNORECASE), "КУпАП"),
    (re.compile(r"\bкк\s*україни\b|\bкримінальн\w*\s+кодекс\w*", re.IGNORECASE), "КК України"),
    (re.compile(r"\bкпк\s*україни\b|\bкримінальн\w*\s+процесуальн\w*\s+кодекс\w*", re.IGNORECASE), "КПК України"),
    (re.compile(r"\bцк\s*україни\b|\bцивільн\w*\s+кодекс\w*", re.IGNORECASE), "ЦК України"),
    (re.compile(r"\bцпк\s*україни\b|\bцивільн\w*\s+процесуальн\w*\s+кодекс\w*", re.IGNORECASE), "ЦПК України"),
    (re.compile(r"\bкас\s*україни\b|\bкодекс\w*\s+адміністративн\w*\s+судочинств\w*", re.IGNORECASE), "КАС України"),
)

ARTICLE_PATTERN = re.compile(
    r"\b(?:статт\w*|ст\.)\s*(?:№\s*)?(\d{1,3}(?:-\d{1,2})?(?:-\d{1,2})?)",
    re.IGNORECASE,
)
PART_PATTERN = re.compile(r"\b(?:частин\w*|ч\.)\s*(\d{1,2})", re.IGNORECASE)
DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})\b")

INTENTS = (
    (("порівняти", "порівняння", "зіставити"), "comparison"),
    (
        (
            "різними рішеннями",
            "різні рішення",
            "різними результатами",
            "різні результати",
            "неоднаков",
            "розбіжност",
        ),
        "disagreement",
    ),
    (("подібні справи", "аналогічні справи", "схожі справи"), "similar_cases"),
)

SYNONYM_CONCEPTS = (
    (
        (
            "відмова від проходження огляду",
            "відмовився від проходження огляду",
            "відмовилась від проходження огляду",
            "відмовився пройти огляд",
            "відмовилась пройти огляд",
        ),
        (
            "відмова від проходження огляду",
            "відмовився від проходження огляду",
            "відмовилась від проходження огляду",
            "відмовився пройти огляд",
            "відмовилася пройти огляд",
            "відмовилась пройти огляд",
            "відмовився від огляду",
            "відмови від огляду",
            "не пройшов огляд",
            "не пройшла огляд",
        ),
    ),
    (
        (
            "позбавлення права керування",
            "позбавили права керування",
            "позбавив права керування",
            "позбавлено права керування",
            "позбавити права керування",
            "позбавлення права на керування",
        ),
        (
            "позбавлення права керування",
            "позбавили права керування",
            "позбавив права керування",
            "позбавлено права керування",
            "позбавити права керування",
            "позбавлення права на керування",
            "позбавлення права керувати",
            "позбавлення права керування транспортними засобами",
            "позбавлення посвідчення водія",
        ),
    ),
    (
        ("алкогольного сп'яніння", "алкогольного сп’яніння", "стан сп'яніння", "стан сп’яніння"),
        (
            "алкогольного сп'яніння",
            "алкогольного сп’яніння",
            "стан сп'яніння",
            "стан сп’яніння",
            "у стані сп'яніння",
            "у стані сп’яніння",
        ),
    ),
    (
        ("не з'явився до суду", "не з’явився до суду", "не з'явилася до суду", "не з’явилася до суду"),
        (
            "не з'явився до суду",
            "не з’явився до суду",
            "не з'явилася до суду",
            "не з’явилася до суду",
            "неявка до суду",
            "не з'явився в суд",
            "не з’явився в суд",
        ),
    ),
)


@dataclass(frozen=True)
class SearchInterpretation:
    article: str
    article_part: str
    legal_code: str
    mentioned_dates: tuple[str, ...]
    task: str
    concepts: tuple[tuple[str, ...], ...]


def _parse_date(raw_date):
    try:
        parsed = date.fromisoformat(raw_date) if "-" in raw_date else date.fromisoformat(
            f"{raw_date[6:10]}-{raw_date[3:5]}-{raw_date[0:2]}"
        )
    except ValueError:
        return None
    return parsed.isoformat()


def interpret_search_query(query):
    normalized = normalize_search_text(query)
    article_match = ARTICLE_PATTERN.search(query)
    article = article_match.group(1) if article_match else ""
    part_match = PART_PATTERN.search(query)
    article_part = part_match.group(1) if part_match else ""

    legal_code = next(
        (label for pattern, label in LEGAL_CODES if pattern.search(query)),
        "",
    )
    task = next(
        (
            label
            for phrases, label in INTENTS
            if any(normalize_search_text(phrase) in normalized for phrase in phrases)
        ),
        "",
    )
    mentioned_dates = tuple(
        dict.fromkeys(
            parsed
            for match in DATE_PATTERN.finditer(query)
            if (parsed := _parse_date(match.group(1)))
        )
    )

    concepts = []
    remaining = normalized
    legal_code_aliases = {
        "КУпАП": (
            "купап",
            "кодекс україни про адміністративні правопорушення",
            "кодексу україни про адміністративні правопорушення",
        ),
        "КК України": ("кк", "кримінальний кодекс", "кримінального кодексу"),
        "КПК України": ("кпк", "кримінальний процесуальний кодекс"),
        "ЦК України": ("цк", "цивільний кодекс", "цивільного кодексу"),
        "ЦПК України": ("цпк", "цивільний процесуальний кодекс"),
        "КАС України": ("кас", "кодекс адміністративного судочинства"),
    }
    if legal_code and not article:
        concepts.append(
            tuple(
                dict.fromkeys(
                    normalize_search_text(alias)
                    for alias in legal_code_aliases[legal_code]
                )
            )
        )
    for phrases, alternatives in SYNONYM_CONCEPTS:
        if any(normalize_search_text(phrase) in normalized for phrase in phrases):
            concept = tuple(dict.fromkeys(normalize_search_text(item) for item in alternatives))
            concepts.append(concept)
            for phrase in phrases:
                remaining = remaining.replace(normalize_search_text(phrase), " ")
    for phrases, _ in INTENTS:
        for phrase in phrases:
            remaining = remaining.replace(normalize_search_text(phrase), " ")
    for match in DATE_PATTERN.finditer(query):
        remaining = remaining.replace(normalize_search_text(match.group(1)), " ")

    excluded = STOP_WORDS | {"стаття", "ст", "частина", "ч", "купап", "україни"}
    excluded.update(article.split("-"))
    excluded.update(article_part.split())
    for _, label in LEGAL_CODES:
        excluded.update(normalize_search_text(label).split())
    # V14: colloquial traffic incidents previously generated only literal slang
    # terms ("чувіха", "наїхала") which rarely occur in court summaries.
    # Expand as *search alternatives*, never as confirmed legal qualification.
    road_actions = ("збив", "збила", "збили", "сбил", "сбила", "збито",
                    "наїхав", "наїхала", "наехал", "наехала", "наїзд",
                    "зачепив", "зачепила", "зацепил")
    road_people = ("пішохід", "пішоход", "пішохідк", "пешеход", "людин",
                   "дівчин", "чувіх", "жінк", "женщин", "перехож", "потерпіл")
    words = remaining.split()
    if any(w.startswith(part) for w in words for part in road_actions) and any(
            w.startswith(part) for w in words for part in road_people):
        concepts.append(tuple(normalize_search_text(term) for term in (
            "наїзд", "наїхав", "наїхала", "збив", "збила", "збито", "сбил", "зачепив")))
        concepts.append(tuple(normalize_search_text(term) for term in (
            "пішохід", "пішоход", "потерпіл", "жінку", "людину", "перехож")))
        remaining = " ".join(w for w in words if not any(w.startswith(part)
                             for part in road_actions + road_people))
    excluded |= {"чувіха", "чувіху", "чувіхи", "чувак", "чувака", "років", "роки",
                 "дали", "дала", "дав", "отримала", "отримав", "тюрми", "тюрма"}
    for token in remaining.split():
        if len(token) >= 3 and token not in excluded:
            concepts.append((token,))

    unique_concepts = []
    seen = set()
    for concept in concepts:
        if concept not in seen:
            unique_concepts.append(concept)
            seen.add(concept)

    return SearchInterpretation(
        article=article,
        article_part=article_part,
        legal_code=legal_code,
        mentioned_dates=mentioned_dates,
        task=task,
        concepts=tuple(unique_concepts),
    )
