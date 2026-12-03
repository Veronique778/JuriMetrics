"""Низькорівневі текстові утиліти автономного рушія (лише стандартна бібліотека).

Українська / російська / англійська: нормалізація, токенізація, власний легкий стемер,
визначення мови, речення, n-грами, стабільні хеші. Жодних зовнішніх NLP-залежностей і
жодних мережевих викликів.
"""
from __future__ import annotations

import hashlib
import functools
import re
import unicodedata
import zlib
from typing import Iterable, Iterator, NamedTuple

APOSTROPHES = "’ʼ`´‘′ʹ"  # ’ ʼ ` ´ ‘ ′ ʹ  -> '

# Латинські літери, що візуально збігаються з кириличними (ловимо змішані слова).
_HOMOGLYPHS = {
    'A': 'А', 'B': 'В', 'C': 'С', 'E': 'Е', 'H': 'Н', 'I': 'І', 'K': 'К', 'M': 'М',
    'O': 'О', 'P': 'Р', 'T': 'Т', 'X': 'Х', 'Y': 'У',
    'a': 'а', 'c': 'с', 'e': 'е', 'i': 'і', 'o': 'о', 'p': 'р', 'x': 'х', 'y': 'у',
}
_CYR_RE = re.compile(r'[Ѐ-ӿ]')
_LAT_RE = re.compile(r'[A-Za-z]')

# Слово: число/номер справи з роздільниками, або слово з апострофом/дефісом.
TOKEN_RE = re.compile(
    r"\d+(?:[/.\-]\d+)+|\d+|[^\W\d_]+(?:['’ʼ\-][^\W\d_]+)*", re.UNICODE)

_FOLD_TABLE = str.maketrans({
    'ё': 'е', 'ы': 'и', 'э': 'е', 'ъ': None, 'ї': 'и', 'і': 'и', 'є': 'е', 'ґ': 'г',
})


class Token(NamedTuple):
    text: str      # оригінальний фрагмент
    norm: str      # згорнута форма (fold)
    start: int
    end: int


def clean_text(text: str, *, max_chars: int = 2_000_000) -> str:
    """NFC, єдині апострофи, прибрані керуючі символи; регістр зберігається."""
    if not isinstance(text, str):
        text = '' if text is None else str(text)
    text = text[:max_chars]
    text = unicodedata.normalize('NFC', text)
    for ch in APOSTROPHES:
        text = text.replace(ch, "'")
    text = text.replace(' ', ' ').replace('​', '').replace('﻿', '')
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', ' ', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    return text


def _repair_homoglyphs(word: str) -> str:
    if _CYR_RE.search(word) and _LAT_RE.search(word):
        return ''.join(_HOMOGLYPHS.get(c, c) for c in word)
    return word


@functools.lru_cache(maxsize=262144)          # v22: чиста функція — кешування прискорює конвеєр у ~2 рази
def fold_word(word: str) -> str:
    """Регістр + уніфікація uk/ru літер + без апострофів. Для порівняння слів."""
    word = _repair_homoglyphs(word).casefold()
    for ch in APOSTROPHES + "'":
        word = word.replace(ch, '')
    return word.translate(_FOLD_TABLE)


def fold(text: str) -> str:
    return ' '.join(fold_word(t.text) for t in tokenize(text))


def tokenize(text: str) -> list[Token]:
    text = clean_text(text)
    out: list[Token] = []
    for m in TOKEN_RE.finditer(text):
        raw = m.group(0)
        out.append(Token(raw, fold_word(raw), m.start(), m.end()))
    return out


# --- мови -----------------------------------------------------------------
_UK_WORDS = frozenset('що це був була було були його її їх який яка які та але щоб тому також'.split())
_RU_WORDS = frozenset('что это был была было были его её их который которая которые и но чтобы поэтому также'.split())
_UK_CH = set('іїєґ')
_RU_CH = set('ыэъё')


def detect_language(text: str) -> str:
    """'uk' | 'ru' | 'en' | 'mixed' | 'unknown' (евристика за літерами та службовими словами)."""
    text = clean_text(text)
    letters = [c for c in text.casefold() if c.isalpha()]
    if len(letters) < 3:
        return 'unknown'
    cyr = sum(1 for c in letters if 'Ѐ' <= c <= 'ӿ')
    lat = sum(1 for c in letters if 'a' <= c <= 'z')
    if lat > 0.6 * len(letters):
        return 'en'
    if cyr < 0.4 * len(letters):
        return 'unknown'
    uk = sum(2 for c in letters if c in _UK_CH)
    ru = sum(2 for c in letters if c in _RU_CH)
    words = [w for w in re.findall(r'[^\W\d_]+', text.casefold())]
    uk += sum(1 for w in words if w in _UK_WORDS)
    ru += sum(1 for w in words if w in _RU_WORDS)
    if uk and ru and min(uk, ru) * 3 > max(uk, ru):
        return 'mixed'
    if ru > uk:
        return 'ru'
    return 'uk'


# --- стеми ----------------------------------------------------------------
# Закінчення вже у «згорнутому» вигляді (і→и, є→е, ї→и, ы→и, э→е). Довші — першими.
_RAW_ENDINGS = """
овими ового овому ових овий овою ована овано ований овані
ування уванн ують уючи увала ували увало
иться ються ется атися ятися итися ться тися шись
ається яється ується
ами ями ові еві ого ому ими ыми ою ею ью ую юю
ий ей ой ія ие ия ть ти ше ся сь
ам ям ах ях ів ев ов л ла ло ли
ає яє ує ює ить ать ять ете ите ешь ишь уть ють
ом ем им ым ім єм
а я у ю е и о ы ь й в м х
""".split()
_ENDINGS = sorted({fold_word(s) for s in _RAW_ENDINGS}, key=lambda s: (-len(s), s))
_MAX_STEM = 6
_PAST_LIKE = frozenset(fold_word(x) for x in 'ла ло ли ов ев ам ям'.split())


@functools.lru_cache(maxsize=262144)
def stem(norm_word: str) -> str:
    """Власний легкий стемер: зняти одне закінчення, обрізати до 6 символів.

    Приймає вже згорнуте слово (fold_word). Числа й номери не змінюються.
    Дієслівні/родові закінчення знімаються лише якщо залишається ≥5 літер.
    """
    w = norm_word
    if len(w) <= 4 or not w[0].isalpha():
        return w[:_MAX_STEM]
    for suffix in _ENDINGS:
        if w.endswith(suffix):
            need = 5 if suffix in _PAST_LIKE else 4
            if len(w) - len(suffix) >= need:
                w = w[: len(w) - len(suffix)]
                break
    return w[:_MAX_STEM]


STOPWORDS = frozenset(fold_word(w) for w in """
і й та в у з із до по на за для не від про що як або а це цей ця ці цього цієї цим цих при чи також
але то там тут ось вже ще лише тільки між під над без через після перед його її їх він вона вони воно
був була було були буде будуть є ми ви я ти мене мені нас вас нам вам себе свій своє свою свої
якій який яка які якого якої яким яких коли де куди звідки чому тому тоді якщо щоб бо адже проте однак
кожний кожна кожне будь-який інший інша інше інші сам сама саме самі
и в во не на с со к по от за из для что как или это тот та те этот эта эти при но
был была было были есть он она они оно его ее их мы вы я
the a an and or of to in on for with by at from is are was were be been this that these those it its
""".split())


def content_stems(text: str, *, drop_stop: bool = True, keep_numbers: bool = True) -> list[str]:
    out = []
    for t in tokenize(text):
        w = t.norm
        if not w:
            continue
        if w[0].isdigit():
            if keep_numbers and len(w) >= 3:
                out.append(w)
            continue
        if len(w) < 3:
            continue
        if drop_stop and w in STOPWORDS:
            continue
        out.append(stem(w))
    return out


# --- речення ----------------------------------------------------------------
_ABBREV = frozenset(fold_word(a) for a in (
    'ст ч п пп абз вул просп пров пл ім див напр проф доц тел вип ухв постан м с т'.split()))
_ABBREV_MAY_END = frozenset(fold_word(a) for a in 'грн тис млн млрд коп тощо ін рр р рік'.split())
_END_PUNCT = '.!?\u2026'


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Межі речень (start, end) у clean_text(text).

    Не ріже «ст. 130», «ч. 1», «грн.», ініціали «Іванов І. І.», десяткові числа.
    Новий рядок — межа після завершальної пунктуації або перед великою літерою/цифрою.
    """
    text = clean_text(text)
    n = len(text)
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        boundary_end = None
        if ch in _END_PUNCT:
            j = i
            while j < n and text[j] in _END_PUNCT:
                j += 1
            nxt = text[j:j + 1]
            if nxt and nxt not in ' \n\t"\u00bb)\u201d' and not nxt.isupper():
                i = j
                continue
            if ch == '.' and j == i + 1:
                m = re.search(r'([^\W\d_]+|\d+)$', text[max(start, i - 14):i])
                word = m.group(1) if m else ''
                lowered = fold_word(word)
                k = j
                while k < n and text[k] in ' \t':
                    k += 1
                follow = text[k:k + 1]
                is_initial = len(word) == 1 and word.isupper()
                if is_initial or lowered in _ABBREV or (word.isdigit() and follow and not follow.isupper()):
                    i = j
                    continue
                if follow and (follow.islower() or follow.isdigit()):
                    i = j
                    continue
            boundary_end = j
        elif ch == '\n':
            j = i
            while j < n and text[j] in ' \t\n':
                j += 1
            before = text[start:i].rstrip()
            follow = text[j:j + 1]
            if before and (before[-1] in _END_PUNCT + ':;' or not follow or follow.isupper()
                           or follow.isdigit() or follow in '-\u2014\u2022'):
                boundary_end = i
                i = j - 1 if j > i else i
            else:
                i += 1
                continue
        if boundary_end is not None:
            if text[start:boundary_end].strip():
                spans.append((start, boundary_end))
            start = max(boundary_end, i + 1) if ch == '\n' else boundary_end
            i = start
            continue
        i += 1
    if text[start:n].strip():
        spans.append((start, n))
    return _bound_spans(text, spans)


MAX_SENTENCE_CHARS = 4000


def _bound_spans(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Аудит 2026-11-09: «речення» довше за MAX_SENTENCE_CHARS ділиться за межею клаузи («; », «, ») або пробілом.

    Рушії (матчер понять, контекст тверджень, твердження аналітика) обробляють речення квадратично за кількістю згадок:
    вставлений без розділових знаків текст на 100 000 символів аналізувався 6+ хвилин і займав 3,5 ГБ пам'яті, а на
    110 000 — зривав запис історії. Звичайні речення (до 4000 символів) не змінюються."""
    if all(b - a <= MAX_SENTENCE_CHARS for a, b in spans):
        return spans
    out: list[tuple[int, int]] = []
    for a, b in spans:
        while b - a > MAX_SENTENCE_CHARS:
            lo, hi = a + MAX_SENTENCE_CHARS // 2, a + MAX_SENTENCE_CHARS
            seg = text[lo:hi]
            cut = max(seg.rfind('; '), seg.rfind(', '))
            if cut < 0:
                cut = seg.rfind(' ')
            cut = lo + cut + 1 if cut >= 0 else hi
            out.append((a, cut))
            a = cut
        out.append((a, b))
    return out


def sentences(text: str) -> list[str]:
    text = clean_text(text)
    return [text[s:e].strip() for s, e in split_sentences(text) if text[s:e].strip()]


# --- n-грами та хеші ------------------------------------------------------
def char_ngrams(text: str, n: int = 3, limit: int = 4000) -> set[str]:
    s = ''.join(t.norm for t in tokenize(text))[:limit]
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def word_shingles(norm_tokens: list[str], k: int = 5) -> set[int]:
    if len(norm_tokens) < k:
        return {stable_hash(' '.join(norm_tokens))} if norm_tokens else set()
    return {stable_hash(' '.join(norm_tokens[i:i + k])) for i in range(len(norm_tokens) - k + 1)}


def stable_hash(value: str) -> int:
    """Стабільний між запусками 64-бітний хеш (на відміну від hash())."""
    return int.from_bytes(hashlib.blake2b(value.encode('utf-8'), digest_size=8).digest(), 'big')


def bucket(value: str, size: int) -> int:
    return zlib.crc32(value.encode('utf-8')) % size


def text_fingerprint(text: str) -> str:
    """SHA-256 від послідовності згорнутих слів: стійкий до пробілів, регістру, пунктуації."""
    norm = ' '.join(t.norm for t in tokenize(text))
    return hashlib.sha256(norm.encode('utf-8')).hexdigest()


def jaccard(a: Iterable, b: Iterable) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def iter_windows(seq: list, size: int) -> Iterator[list]:
    for i in range(0, max(1, len(seq) - size + 1)):
        yield seq[i:i + size]


def excerpt(text: str, start: int, end: int, radius: int = 90) -> str:
    text = clean_text(text)
    a, b = max(0, start - radius), min(len(text), end + radius)
    prefix = '…' if a > 0 else ''
    suffix = '…' if b < len(text) else ''
    return prefix + re.sub(r'\s+', ' ', text[a:b]).strip() + suffix
