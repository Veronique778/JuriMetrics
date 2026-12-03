"""Законний імпорт судових рішень: лише локальні файли, які користувач отримав дозволеним способом.

Підтримується: CSV/TSV (у т.ч. метадані відкритого набору ЄДРСР з data.gov.ua), JSON, JSONL,
XLSX (якщо встановлено openpyxl), тека з текстами (.txt .html .htm .rtf .docx .pdf*), ZIP-архів
(безпечне читання в пам'ять із лімітами). Нічого не завантажується з інтернету і не обходиться
жодних обмежень реєстру. Кожен імпорт має запис в історії; дублікати виявляються.
* PDF — лише якщо встановлено pypdf.
"""
from __future__ import annotations

import csv
import html
import io
import json
import re
import time
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .dates import parse_date
from .norms import normalize_article, normalize_case_number
from .storage import Storage
from .text import clean_text, text_fingerprint, word_shingles, jaccard, fold_word

MAX_FILE_BYTES = 300 * 1024 * 1024
MAX_TEXT_CHARS = 2_000_000
MAX_ZIP_MEMBERS = 60000
MAX_ZIP_TOTAL = 3 * 1024 * 1024 * 1024
MAX_ZIP_MEMBER = 60 * 1024 * 1024
MAX_RATIO = 200
TEXT_EXT = {'.txt', '.html', '.htm', '.rtf', '.docx', '.pdf', '.xml'}
TABLE_EXT = {'.csv', '.tsv', '.json', '.jsonl', '.ndjson', '.xlsx'}
REGISTRY_URL = 'https://reyestr.court.gov.ua/Review/{doc_id}'

# Синоніми назв полів (uk/ru/en + поля відкритого набору ЄДРСР) → канонічне поле
FIELD_SYNONYMS = {
    'doc_id': ['doc_id', 'docid', 'id_doc', 'document_id', 'documentid', 'id рішення', 'ідентифікатор', 'ід', 'reg_num', 'regnum'],
    'case_number': ['case_number', 'cause_num', 'causenum', 'case_no', 'case', 'номер справи', 'номер_справи', 'справа', '№ справи',
                    'номер дела', 'номер_дела', 'case number'],
    'court': ['court', 'court_name', 'суд', 'назва суду', 'суд_назва', 'court name', 'суд (назва)'],
    'court_code': ['court_code', 'код суду', 'courtcode'],
    'judge': ['judge', 'суддя', 'судья', 'judges', 'суддя-доповідач'],
    'decision_date': ['decision_date', 'adjudication_date', 'date', 'дата', 'дата ухвалення', 'дата рішення', 'дата_рішення',
                      'дата решения', 'decision date', 'date_publ'],
    'text': ['text', 'full_text', 'fulltext', 'текст', 'текст рішення', 'decision_text', 'doc_text', 'body', 'content'],
    'circumstances': ['circumstances', 'facts', 'обставини', 'фабула', 'summary', 'опис'],
    'source_url': ['source_url', 'url', 'link', 'doc_url', 'посилання', 'джерело', 'source link'],
    'article': ['article', 'стаття', 'статья', 'article_number'],
    'part': ['part', 'article_part', 'частина', 'часть'],
    'code': ['code', 'кодекс'],
    'outcome': ['outcome', 'result', 'результат', 'рішення суду', 'resolution'],
    'instance': ['instance', 'інстанція', 'инстанция'],
    'form': ['form', 'judgment_form', 'judgment_code', 'форма', 'вид рішення', 'вид документа'],
    'justice_kind': ['justice_kind', 'вид судочинства', 'судочинство'],
    'category': ['category', 'category_code', 'категорія'],
    'is_synthetic': ['is_synthetic', 'synthetic', 'demo', 'синтетичн', 'is_demo'],
    'license': ['license', 'ліцензія'],
}
_ALIAS = {}
for canon, names in FIELD_SYNONYMS.items():
    for n in names:
        _ALIAS[n.casefold()] = canon


def canonical_field(name: str) -> str | None:
    key = re.sub(r'\s+', ' ', str(name or '').strip().casefold().replace('\ufeff', ''))
    return _ALIAS.get(key) or _ALIAS.get(key.replace('_', ' ')) or _ALIAS.get(key.replace(' ', '_'))


class ImportSourceError(ValueError):
    """v20.5: джерело не вдалося прочитати (пошкоджений архів / книга Excel, непідтримуваний формат тощо).
    Пакет у журналі імпорту позначається як «failed», а не «done» — успіх не імітується."""


def _explain_source_error(exc: BaseException) -> str:
    name = type(exc).__name__
    if isinstance(exc, zipfile.BadZipFile) or name in ('InvalidFileException',):
        return 'файл пошкоджений або не є справжнім ZIP/XLSX-архівом'
    if isinstance(exc, UnicodeDecodeError):
        return 'не вдалося визначити кодування тексту'
    return str(exc) or name


@dataclass
class ImportReport:
    batch_id: int = 0
    added: int = 0
    updated: int = 0
    duplicates: int = 0
    skipped: int = 0
    errors: int = 0
    messages: list[str] = field(default_factory=list)
    seconds: float = 0.0
    case_ids: list[int] = field(default_factory=list)
    unchanged: int = 0                 # v20.2: записи старої бази без змін (синхронізація)
    removed: int = 0                   # v20.2: копії ручних записів, видалених у старій базі
    incomplete: int = 0                # v20.2: лише метадані / короткий опис (< 600 символів тексту)
    dup_reasons: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {'batch_id': self.batch_id, 'added': self.added, 'updated': self.updated, 'duplicates': self.duplicates,
                'skipped': self.skipped, 'errors': self.errors, 'messages': self.messages[:200], 'seconds': round(self.seconds, 1),
                'unchanged': self.unchanged, 'removed': self.removed, 'incomplete': self.incomplete,
                'dup_reasons': dict(self.dup_reasons)}

    def summary_uk(self) -> str:
        out = (f'Додано: {self.added}, оновлено: {self.updated}, дублікатів: {self.duplicates}, пропущено: {self.skipped}, '
               f'помилок: {self.errors} (пакет №{self.batch_id}, {self.seconds:.1f} с).')
        if self.unchanged:
            out += f' Без змін: {self.unchanged}.'
        if self.removed:
            out += f' Прибрано копій видалених ручних записів: {self.removed}.'
        return out

    def details_uk(self) -> list[str]:
        """Пояснення для користувача: чому дублікати, що з неповними записами (v20.2)."""
        lines = []
        if self.dup_reasons:
            lines.append('Дублікати (не додані вдруге, статистика не подвоюється): ' +
                         '; '.join(f'{k} — {v}' for k, v in sorted(self.dup_reasons.items(), key=lambda kv: -kv[1])))
        if self.skipped:
            lines.append(f'Пропущено {self.skipped} записів без тексту, номера справи та ID документа.')
        if self.incomplete:
            lines.append(f'{self.incomplete} записів містять лише метадані або короткий опис (< 600 символів) — вони НЕ '
                         'вважаються повними текстами рішень; результат і норма для них визначаються з низькою впевненістю.')
        return lines


# ───────────────────────────── читання форматів ─────────────────────────────
def decode_bytes(data: bytes) -> str:
    for enc in ('utf-8-sig', 'cp1251'):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode('latin-1', errors='replace')


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'head', 'noscript'):
            self._skip += 1
        if tag in ('p', 'br', 'div', 'tr', 'li', 'h1', 'h2', 'h3', 'h4', 'table'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style', 'head', 'noscript') and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    p = _HTMLText()
    try:
        p.feed(raw)
        p.close()
    except Exception:  # noqa: BLE001 — зламаний HTML: грубе очищення
        return re.sub(r'<[^>]+>', ' ', raw)
    return re.sub(r'[ \t]+', ' ', ''.join(p.parts))


_RTF_DEST = frozenset('aftncn aftnsep aftnsepc annotation atnauthor atndate atnicn atnid atnparent atnref atntime atrfend '
                      'atrfstart author background bkmkend bkmkstart blipuid buptim category colorschememapping colortbl '
                      'comment company creatim datafield datastore defchp defpap do doccomm docvar dptxbxtext ebcend ebcstart '
                      'factoidname falt fchars ffdeftext ffentrymcr ffexitmcr ffformat ffhelptext ffl ffname ffstattext field '
                      'file filetbl fldinst fldtype fname fontemb fontfile fonttbl footer footerf footerl footerr footnote '
                      'formfield ftncn ftnsep ftnsepc g generator gridtbl header headerf headerl headerr hl hlfr hlinkbase hlloc '
                      'hlsrc hsv htmltag info keycode keywords latentstyles lchars levelnumbers leveltext lfolevel linkval list '
                      'listlevel listname listoverride listoverridetable listpicture liststylename listtable listtext lsdlockedexcept '
                      'macc maccPr mailmerge maln malnScr manager margPr mbar mbarPr mbaseJc mbegChr mborderBox mborderBoxPr mbox '
                      'mboxPr mchr mcount mctrlPr md mdeg mdegHide mden mdiff mdPr me mendChr meqArr meqArrPr mf mfName mfPr '
                      'mfunc mfuncPr mgroupChr mgroupChrPr mgrow mhideBot mhideLeft mhideRight mhideTop mhtmltag mlim mlimloc '
                      'mlimlow mlimlowPr mlimupp mlimuppPr mm mmaddfieldname mmath mmathPict mmathPr mmaxdist mmc mmcJc mmconnectstr '
                      'mmconnectstrdata mmcPr mmcs mmdatasource mmheadersource mmmailsubject mmodso mmodsofilter mmodsofldmpdata '
                      'mmodsomappedname mmodsoname mmodsorecipdata mmodsosort mmodsosrc mmodsotable mmodsoudl mmodsoudldata '
                      'mmodsouniquetag mmPr mmquery mmr mnary mnaryPr mnoBreak mnum mobjDist moMath moMathPara moMathParaPr mopEmu '
                      'mphant mphantPr mplcHide mpos mr mrad mradPr mrPr msepChr mshow mshp msPre msPrePr msSub msSubPr msSubSup '
                      'msSubSupPr msSup msSupPr mstrikeBLTR mstrikeH mstrikeTLBR mstrikeV msub msubHide msup msupHide mtransp '
                      'mtype mvertJc mvfmf mvfml mvtof mvtol mzeroAsc mzeroDesc mzeroWid nesttableprops nextfile nonesttables '
                      'objalias objclass objdata object objname objsect objtime oldcprops oldpprops oldsprops oldtprops oleclsid '
                      'operator panose password passwordhash pgp pgptbl picprop pict pn pnseclvl pntext pntxta pntxtb printim '
                      'private propname protend protstart protusertbl pxe result revtbl revtim rsidtbl rxe shp shpgrp shpinst '
                      'shppict shprslt shptxt sn sp staticval stylesheet subject sv svb tc template themedata title txe ud upr '
                      'userprops wgrffmtfilter windowcaption writereservation writereservhash xe xform xmlattrname xmlattrvalue '
                      'xmlclose xmlname xmlnstbl xmlopen'.split())
_RTF_SPECIAL = {'par': '\n', 'sect': '\n\n', 'page': '\n\n', 'line': '\n', 'tab': '\t', 'emdash': '—', 'endash': '–',
                'emspace': ' ', 'enspace': ' ', 'qmspace': ' ', 'bullet': '•', 'lquote': '‘', 'rquote': '’',
                'ldblquote': '«', 'rdblquote': '»', 'row': '\n', 'cell': ' ', 'nestcell': ' '}
_RTF_TOKEN = re.compile(r"\\([a-z]{1,32})(-?\d{1,10})?[ ]?|\\'([0-9a-f]{2})|\\([^a-z])|([{}])|[\r\n]+|(.)", re.I | re.S)


def rtf_to_text(data: bytes) -> str:
    """Мінімальний RTF → текст (кириличні cp1251 \\'hh та юнікод \\uN), без зовнішніх бібліотек."""
    s = data.decode('latin-1')
    m = re.search(r'\\ansicpg(\d+)', s[:2000])
    codepage = f'cp{m.group(1)}' if m else 'cp1251'
    stack: list[tuple[int, bool]] = []
    ignorable = False
    ucskip = 1
    curskip = 0
    out: list[str] = []
    pending = bytearray()

    def flush():
        if pending:
            try:
                out.append(pending.decode(codepage))
            except (UnicodeDecodeError, LookupError):
                out.append(pending.decode('cp1251', errors='replace'))
            pending.clear()

    for match in _RTF_TOKEN.finditer(s):
        word, arg, hexcode, char, brace, tchar = match.groups()
        if brace:
            curskip = 0
            if brace == '{':
                stack.append((ucskip, ignorable))
            elif stack:
                flush()
                ucskip, ignorable = stack.pop()
        elif char:
            curskip = 0
            if char == '~':
                if not ignorable:
                    flush()
                    out.append('\u00a0')
            elif char in '{}\\':
                if not ignorable:
                    flush()
                    out.append(char)
            elif char == '*':
                ignorable = True
        elif word:
            curskip = 0
            if word in _RTF_DEST:
                ignorable = True
            elif ignorable:
                pass
            elif word in _RTF_SPECIAL:
                flush()
                out.append(_RTF_SPECIAL[word])
            elif word == 'uc':
                ucskip = int(arg or 1)
            elif word == 'u':
                flush()
                c = int(arg or 0)
                if c < 0:
                    c += 0x10000
                out.append(chr(c))
                curskip = ucskip
        elif hexcode:
            if curskip > 0:
                curskip -= 1
            elif not ignorable:
                pending.append(int(hexcode, 16))
        elif tchar:
            if curskip > 0:
                curskip -= 1
            elif not ignorable:
                flush()
                out.append(tchar)
    flush()
    return ''.join(out)


def docx_to_text(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        info = zf.getinfo('word/document.xml')
        if info.file_size > MAX_ZIP_MEMBER or (info.compress_size and info.file_size / info.compress_size > MAX_RATIO):
            raise ValueError('DOCX: завеликий або підозрілий вміст')
        xml = zf.read(info).decode('utf-8', errors='replace')
    xml = re.sub(r'</w:p>', '\n', xml)
    xml = re.sub(r'<w:tab/>', '\t', xml)
    parts = re.findall(r'<w:t(?:\s[^>]*)?>([^<]*)</w:t>|(\n)|(\t)', xml)
    text = ''.join(a or b or c for a, b, c in parts)
    return html.unescape(text)


def pdf_to_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ValueError('Для PDF потрібен пакет pypdf (необов\'язковий). Конвертуйте PDF у TXT або встановіть pypdf.') from exc
    reader = PdfReader(io.BytesIO(data))
    return '\n'.join((page.extract_text() or '') for page in reader.pages[:500])


def bytes_to_text(name: str, data: bytes) -> str:
    ext = Path(name).suffix.casefold()
    if ext == '.rtf' or data[:5] == b'{\\rtf':
        return rtf_to_text(data)
    if ext == '.docx':
        return docx_to_text(data)
    if ext == '.pdf':
        return pdf_to_text(data)
    raw = decode_bytes(data)
    if ext in ('.html', '.htm', '.xml') or re.match(r'\s*<(?:!doctype|html)', raw[:200], re.I):
        return html_to_text(raw)
    return raw


# ───────────────────────────── нормалізація запису ─────────────────────────────
def normalize_record(raw: dict) -> dict:
    rec: dict = {}
    extra: dict = {}
    for k, v in raw.items():
        canon = canonical_field(k)
        if v is None:
            continue
        if isinstance(v, (int, float)):
            v = str(v)
        if not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
        if canon:
            if canon not in rec or (not rec[canon] and v):
                rec[canon] = v
        else:
            extra[str(k)[:60]] = v[:500]
    text = clean_text(rec.get('text', ''))[:MAX_TEXT_CHARS]
    if not text.strip() and rec.get('circumstances'):
        text = clean_text(rec['circumstances'])[:MAX_TEXT_CHARS]
        rec['_short_text'] = True
    rec['text'] = text
    rec['doc_id'] = re.sub(r'\D', '', rec.get('doc_id', ''))[:14]
    rec['case_number'] = clean_text(rec.get('case_number', '')).strip()[:120]
    d = parse_date(rec.get('decision_date', ''))
    rec['decision_date'] = d.isoformat() if d else ''
    url = rec.get('source_url', '').strip()
    if url and not re.match(r'^https?://[^\s/$.?#].[^\s]*$', url, re.I):
        url = ''
    if not url and rec['doc_id']:
        url = REGISTRY_URL.format(doc_id=rec['doc_id'])
    rec['source_url'] = url[:1000]
    for k in ('court', 'judge', 'outcome', 'instance', 'form', 'justice_kind', 'category', 'code', 'license', 'court_code'):
        rec[k] = clean_text(rec.get(k, '')).strip()[:500]
    # v20.2 (BUG-02): «ч. 2 ст. 130 КУпАП» у полі статті → стаття 130, частина 2, кодекс КУпАП (а не лише «130»)
    if rec.get('article'):
        from .norms import parse_norm
        spec = parse_norm(rec['article'], code=rec.get('code', ''), part=re.sub(r'\D', '', rec.get('part', ''))[:2])
        rec['article'] = spec.article or normalize_article(rec['article'])
        rec['part'] = spec.part
        if spec.code and not rec.get('code'):
            rec['code'] = spec.code
    else:
        rec['article'] = ''
        rec['part'] = re.sub(r'\D', '', rec.get('part', ''))[:2]
    synth = str(rec.get('is_synthetic', '')).strip().casefold()
    rec['is_synthetic'] = synth in ('1', 'true', 'yes', 'так', 'да', 'synthetic', 'demo')
    rec['_extra'] = extra
    return rec


# ───────────────────────────── джерела ─────────────────────────────
def _iter_csv(fh: io.TextIOBase, name: str) -> Iterator[dict]:
    csv.field_size_limit(min(2 ** 31 - 1, 512 * 1024 * 1024))
    sample = fh.read(65536)
    fh.seek(0)
    delim = '\t' if name.casefold().endswith('.tsv') else None
    if delim is None:
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
        except csv.Error:
            delim = ';' if sample.count(';') > sample.count(',') else ','
    for row in csv.DictReader(fh, delimiter=delim):
        if row:
            yield {k: v for k, v in row.items() if k is not None}


def _open_text(path: Path) -> io.TextIOBase:
    raw = path.open('rb')
    head = raw.read(200000)
    raw.seek(0)
    try:
        head.decode('utf-8-sig')
        enc = 'utf-8-sig'
    except UnicodeDecodeError:
        enc = 'cp1251'
    return io.TextIOWrapper(raw, encoding=enc, errors='replace', newline='')


def _iter_json_bytes(data: bytes, name: str) -> Iterator[dict]:
    text = decode_bytes(data)
    if name.casefold().endswith(('.jsonl', '.ndjson')):
        for line in text.splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
        return
    obj = json.loads(text)
    if isinstance(obj, dict):
        for key in ('records', 'items', 'data', 'cases', 'decisions', 'documents'):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            obj = [obj]
    for item in obj if isinstance(obj, list) else []:
        if isinstance(item, dict):
            yield item


_XL_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
_XL_REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
_XL_DATE_IDS = set(range(14, 23)) | {27, 30, 36, 45, 46, 47, 50, 57}


def _xl_col(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return max(0, n - 1)


def _iter_xlsx_stdlib(path_or_bytes) -> Iterator[dict]:
    """Мінімальний читач першого аркуша XLSX без сторонніх пакетів (рядки, числа, логічні значення, дати)."""
    import xml.etree.ElementTree as ET
    from datetime import date as _date, timedelta
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else str(path_or_bytes)
    try:
        zf = zipfile.ZipFile(src)
    except zipfile.BadZipFile as exc:
        raise ValueError('Файл XLSX пошкоджений або це не XLSX.') from exc
    with zf:
        names = set(zf.namelist())
        shared = []
        if 'xl/sharedStrings.xml' in names:
            for si in ET.fromstring(zf.read('xl/sharedStrings.xml')).iter(_XL_NS + 'si'):
                shared.append(''.join(t.text or '' for t in si.iter(_XL_NS + 't')))
        date_styles = set()
        if 'xl/styles.xml' in names:
            st = ET.fromstring(zf.read('xl/styles.xml'))
            custom = {}
            nf = st.find(_XL_NS + 'numFmts')
            for f in (nf if nf is not None else []):
                code = (f.get('formatCode') or '').lower()
                custom[int(f.get('numFmtId', '0'))] = bool(re.search(r'[dmy]', re.sub(r'"[^"]*"|\\.', '', code)))
            xfs = st.find(_XL_NS + 'cellXfs')
            for i, xf in enumerate(xfs if xfs is not None else []):
                fid = int(xf.get('numFmtId', '0'))
                if fid in _XL_DATE_IDS or custom.get(fid):
                    date_styles.add(i)
        sheet = 'xl/worksheets/sheet1.xml'
        try:
            wb = ET.fromstring(zf.read('xl/workbook.xml'))
            rels = ET.fromstring(zf.read('xl/_rels/workbook.xml.rels'))
            first = wb.find(f'{_XL_NS}sheets/{_XL_NS}sheet')
            rid = first.get(_XL_REL) if first is not None else None
            for rel in rels:
                if rel.get('Id') == rid:
                    target = rel.get('Target', '').lstrip('/')
                    sheet = target if target.startswith('xl/') else 'xl/' + target
        except (KeyError, ET.ParseError):
            pass
        if sheet not in names:
            raise ValueError('У файлі XLSX не знайдено аркуша з даними.')
        header = None
        with zf.open(sheet) as fh:
            for _, el in ET.iterparse(fh, events=('end',)):
                if el.tag != _XL_NS + 'row':
                    continue
                cells = {}
                for c in el.iter(_XL_NS + 'c'):
                    t, s_ = c.get('t'), c.get('s')
                    v = c.find(_XL_NS + 'v')
                    if t == 's':
                        val = shared[int(v.text)] if v is not None and v.text is not None else ''
                    elif t == 'inlineStr':
                        val = ''.join(x.text or '' for x in c.iter(_XL_NS + 't'))
                    elif t == 'b':
                        val = 'TRUE' if v is not None and v.text == '1' else 'FALSE'
                    else:
                        val = v.text if v is not None and v.text is not None else ''
                        if val and s_ is not None and int(s_) in date_styles:
                            try:
                                val = (_date(1899, 12, 30) + timedelta(days=int(float(val)))).isoformat()
                            except (ValueError, OverflowError):
                                pass
                        elif re.fullmatch(r'-?\d+\.0', val or ''):
                            val = val[:-2]
                    cells[_xl_col(c.get('r', 'A'))] = val
                el.clear()
                if not cells:
                    continue
                width = max(cells) + 1
                row = [cells.get(i, '') for i in range(width)]
                if header is None:
                    header = [str(h or '').strip() for h in row]
                    continue
                yield {header[i]: row[i] for i in range(min(len(header), len(row))) if header[i]}


def _iter_xlsx(path_or_bytes) -> Iterator[dict]:
    try:
        import openpyxl  # type: ignore
    except Exception:  # noqa: BLE001 — v20.3: вбудований читач XLSX (лише стандартна бібліотека)
        yield from _iter_xlsx_stdlib(path_or_bytes)
        return
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else str(path_or_bytes)
    wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0]
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        if not header:
            return
        names = [str(h or '').strip() for h in header]
        for r in rows:
            yield {names[i]: ('' if v is None else str(v)) for i, v in enumerate(r) if i < len(names) and names[i]}
    finally:
        wb.close()


class LegalImporter:
    def __init__(self, storage: Storage, indexer, *, user_id: int = 0):
        self.storage = storage
        self.indexer = indexer
        self.user_id = user_id

    # --- публічний API ----------------------------------------------------------------------------
    def import_path(self, path: str | Path, *, source_kind: str = 'user_file', license: str = '', notes: str = '',
                    progress: Callable[[str], None] | None = None, cancel: Callable[[], bool] | None = None) -> ImportReport:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'Файл або теку не знайдено: {path}')
        kind = 'folder' if path.is_dir() else (path.suffix.casefold().lstrip('.') or 'file')
        return self.import_records(self._records_from_path(path), source=str(path), kind=kind, source_kind=source_kind,
                                   license=license, notes=notes, progress=progress, cancel=cancel)

    def import_records(self, records: Iterable[dict], *, source: str, kind: str, source_kind: str = 'user_file',
                       license: str = '', notes: str = '', progress: Callable[[str], None] | None = None,
                       cancel: Callable[[], bool] | None = None, legacy: bool = False, chunk_size: int = 1,
                       on_chunk: Callable[[int], None] | None = None) -> ImportReport:
        """Імпорт записів. Кожен запис — окрема (вкладена) транзакція: помилка відкочує лише його.

        ``chunk_size`` > 1 (міграції): записи фіксуються пакетами — збій процесу втрачає щонайбільше один пакет,
        а повторний запуск продовжує з місця зупинки (імпорт ідемпотентний: дублікати розпізнаються).
        """
        rep = ImportReport()
        t0 = time.time()
        if source_kind == 'official_open_data' and not license:
            license = 'CC BY 4.0 — Державна судова адміністрація України (data.gov.ua)'
        rep.batch_id = self.storage.start_batch(source=source, kind=kind, user_id=self.user_id, license=license, notes=notes)
        status = 'done'
        it = iter(enumerate(records))
        try:
            while True:
                chunk = []
                for _ in range(max(1, int(chunk_size))):
                    try:
                        nxt = next(it, None)
                    except ImportSourceError:
                        status = 'failed'
                        raise
                    except Exception as exc:  # noqa: BLE001 — збій читання джерела: пакет «failed», чітка помилка
                        status = 'failed'
                        msg = f'Не вдалося прочитати {Path(source).name or source}: {_explain_source_error(exc)}'
                        rep.errors += 1
                        rep.messages.append(msg)
                        raise ImportSourceError(msg) from exc
                    if nxt is None:
                        break
                    chunk.append(nxt)
                if not chunk:
                    break
                stop = False
                with self.storage.tx():
                    for i, raw in chunk:
                        if cancel and cancel():
                            status = 'cancelled'
                            rep.messages.append('Імпорт скасовано користувачем.')
                            stop = True
                            break
                        try:
                            if isinstance(raw, Exception):
                                raise raw
                            self._one(raw, rep, source_kind=source_kind, license=license, legacy=legacy)
                        except Exception as exc:  # noqa: BLE001 — одна погана позиція не зупиняє імпорт
                            rep.errors += 1
                            if len(rep.messages) < 200:
                                rep.messages.append(f'Запис {i + 1}: {exc}')
                            with self.storage.tx() as db:
                                self.storage.log_event(db, rep.batch_id, None, 'error', str(exc))
                        if progress and (i + 1) % 25 == 0:
                            progress(f'Оброблено {i + 1}: +{rep.added} / оновл. {rep.updated} / дубл. {rep.duplicates}')
                if on_chunk:
                    on_chunk(chunk[-1][0] + 1)
                if stop:
                    break
        finally:
            rep.seconds = time.time() - t0
            if status == 'done' and not (rep.added or rep.updated or rep.duplicates or rep.skipped or rep.errors
                                         or rep.unchanged or rep.removed):
                status = 'empty'
                rep.messages.append('У джерелі не знайдено жодного запису — нічого не імпортовано.')
            self.storage.finish_batch(rep.batch_id, rep.as_dict(), status)
        return rep

    # --- джерела ------------------------------------------------------------------------------------
    def _records_from_path(self, path: Path) -> Iterator[dict]:
        if path.is_dir():
            yield from self._records_from_folder(path)
            return
        size = path.stat().st_size
        if size > MAX_FILE_BYTES and path.suffix.casefold() not in ('.csv', '.tsv', '.jsonl', '.ndjson'):
            raise ValueError(f'Файл завеликий ({size // 1024 // 1024} МБ). Розділіть його або використайте CSV/JSONL.')
        ext = path.suffix.casefold()
        if ext in ('.csv', '.tsv'):
            with _open_text(path) as fh:
                yield from _iter_csv(fh, path.name)
        elif ext in ('.json', '.jsonl', '.ndjson'):
            yield from _iter_json_bytes(path.read_bytes(), path.name)
        elif ext == '.xlsx':
            yield from _iter_xlsx(path)
        elif ext == '.zip':
            yield from self._records_from_zip(path)
        elif ext in TEXT_EXT:
            yield self._text_record(path.name, path.read_bytes())
        else:
            raise ImportSourceError(f'Непідтримуваний формат: {ext or "без розширення"}. Підтримуються CSV, TSV, JSON, JSONL, '
                                    f'XLSX, ZIP, TXT, HTML, RTF, DOCX, PDF.')

    def _text_record(self, name: str, data: bytes) -> dict:
        text = bytes_to_text(name, data)
        stem = Path(name).stem
        rec = {'text': text, '_file': name}
        if re.fullmatch(r'\d{6,12}', stem):
            rec['doc_id'] = stem  # файли відкритого набору часто названі за ID документа
        return rec

    def _records_from_folder(self, folder: Path) -> Iterator[dict]:
        count = 0
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.name.startswith(('.', '~$')):
                continue
            ext = p.suffix.casefold()
            if ext not in TEXT_EXT | TABLE_EXT:
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                yield ValueError(f'{p.name}: завеликий файл')
                continue
            count += 1
            try:
                if ext in TABLE_EXT:
                    yield from self._records_from_path(p)
                else:
                    yield self._text_record(p.name, p.read_bytes())
            except Exception as exc:  # noqa: BLE001
                yield ValueError(f'{p.name}: {exc}')

    def _records_from_zip(self, path: Path) -> Iterator[dict]:
        """Вміст читається в пам'ять (на диск нічого не розпаковується); небезпечні імена членів архіву пропускаються."""
        with zipfile.ZipFile(path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if len(infos) > MAX_ZIP_MEMBERS:
                raise ValueError(f'Забагато файлів в архіві ({len(infos)}).')
            total = sum(i.file_size for i in infos)
            if total > MAX_ZIP_TOTAL:
                raise ValueError('Архів після розпакування завеликий (> 3 ГБ). Розпакуйте частинами.')
            for info in infos:
                name = info.filename
                if _unsafe_member(name):
                    yield ValueError(f'{name}: пропущено (небезпечний шлях у архіві: абсолютний шлях або «..»)')
                    continue
                ext = Path(name).suffix.casefold()
                if ext not in TEXT_EXT | TABLE_EXT or Path(name).name.startswith(('.', '~$')) or '__MACOSX' in name:
                    continue
                if info.file_size > MAX_ZIP_MEMBER or (info.compress_size and info.file_size / max(1, info.compress_size) > MAX_RATIO):
                    yield ValueError(f'{name}: пропущено (завеликий або підозріло стиснутий файл)')
                    continue
                try:
                    data = zf.read(info)
                    if ext in ('.csv', '.tsv'):
                        yield from _iter_csv(io.StringIO(decode_bytes(data)), name)
                    elif ext in ('.json', '.jsonl', '.ndjson'):
                        yield from _iter_json_bytes(data, name)
                    elif ext == '.xlsx':
                        yield from _iter_xlsx(data)
                    else:
                        yield self._text_record(name, data)
                except Exception as exc:  # noqa: BLE001
                    yield ValueError(f'{name}: {exc}')

    # --- один запис --------------------------------------------------------------------------------
    def _one(self, raw: dict, rep: ImportReport, *, source_kind: str, license: str, legacy: bool) -> None:
        rec = normalize_record(raw)
        legacy_uid = str(raw.get('_legacy_uid', '') or '')
        text = rec['text']
        if not text.strip() and not rec['case_number'] and not rec['doc_id']:
            rep.skipped += 1
            return
        is_demo = 1 if rec['is_synthetic'] else 0
        sha = text_fingerprint(text) if len(text) >= 200 else ''
        verification = 'unverified'
        link = source_link_check(rec['doc_id'], rec['source_url'])
        if link['status'] == 'consistent' or (rec['doc_id'] and link['status'] == 'no_url'):
            verification = 'source_linked'      # є реквізити / узгоджене посилання — але сторінку НЕ звірено (не «перевірено»)
        if legacy and raw.get('_legacy_verification') in ('source-checked', 'verified', 'source_checked'):
            verification = 'source_checked'
        if is_demo:
            verification = 'demo'
        meta = {k: rec[k] for k in ('article', 'part', 'code', 'outcome', 'instance', 'form', 'justice_kind', 'category', 'court_code')
                if rec.get(k)}
        if rec.get('_short_text'):
            meta['short_text'] = True
        if rec.get('_extra'):
            meta['extra'] = dict(list(rec['_extra'].items())[:30])
        if legacy_uid:
            meta['legacy_sha'] = self.legacy_sha(raw)
        with self.storage.tx() as db:
            dup = None
            if legacy_uid:
                row = db.execute('SELECT id, meta_json, source_name FROM ae_cases WHERE legacy_uid=?', (legacy_uid,)).fetchone()
                if row:
                    old_meta = json.loads(row['meta_json'] or '{}')
                    if old_meta.get('legacy_sha') == meta['legacy_sha']:
                        rep.unchanged += 1
                        rep.case_ids.append(row['id'])
                        return
                    if old_meta.get('legacy_sha') and row['source_name'] == 'legacy':
                        # запис старої бази відредаговано — оновлюємо копію (джерело істини для legacy-копій — стара база)
                        fields = {'case_number': rec['case_number'], 'court': rec['court'], 'decision_date': rec['decision_date'],
                                  'outcome_field': rec['outcome'][:255], 'source_url': rec['source_url'], 'text': text,
                                  'text_sha': sha, 'text_len': len(text), 'meta_json': json.dumps({**old_meta, **meta}, ensure_ascii=False)}
                        if verification == 'source_checked':
                            fields['verification'] = verification
                        self.storage.update_case(db, row['id'], fields)
                        self._reindex(db, row['id'])
                        self.storage.log_event(db, rep.batch_id, row['id'], 'updated', 'запис старої бази змінено — копію оновлено')
                        rep.updated += 1
                        rep.case_ids.append(row['id'])
                        return
                    dup = (row['id'], 'той самий запис старої бази')
            if dup is None:
                dup = self.storage.find_duplicate(db, doc_id=rec['doc_id'], url=rec['source_url'], text_sha=sha,
                                                  case_number_norm=normalize_case_number(rec['case_number']),
                                                  decision_date=rec['decision_date'], court=rec['court'])
            if dup is None and rec['case_number'] and len(text) >= 400:
                dup = self._near_duplicate(db, rec)
            if dup is not None:
                case_id, reason = dup
                if legacy_uid:
                    # пов'язуємо запис старої бази з наявною справою, щоб наступна синхронізація не рахувала його знову
                    cur = db.execute('SELECT legacy_uid, meta_json FROM ae_cases WHERE id=?', (case_id,)).fetchone()
                    if cur and not cur['legacy_uid']:
                        m2 = json.loads(cur['meta_json'] or '{}')
                        m2['legacy_sha'] = meta.get('legacy_sha', '')
                        db.execute('UPDATE ae_cases SET legacy_uid=?, meta_json=? WHERE id=?',
                                   (legacy_uid, json.dumps(m2, ensure_ascii=False), case_id))
                merged = self._merge(db, case_id, rec, sha, meta)
                if merged:
                    rep.updated += 1
                    self.storage.log_event(db, rep.batch_id, case_id, 'updated', f'{reason}; доповнено: {merged}')
                    self._reindex(db, case_id)
                else:
                    rep.duplicates += 1
                    rep.dup_reasons[reason] = rep.dup_reasons.get(reason, 0) + 1
                    self.storage.log_event(db, rep.batch_id, case_id, 'duplicate', reason)
                rep.case_ids.append(case_id)
                return
            fields = {
                'doc_id': rec['doc_id'] or None, 'case_number': rec['case_number'], 'court': rec['court'], 'judge': rec['judge'],
                'decision_date': rec['decision_date'], 'form': rec['form'], 'outcome_field': rec['outcome'][:255],
                'source_url': rec['source_url'], 'source_name': source_kind, 'license': rec['license'] or license,
                'verification': verification, 'is_demo': is_demo, 'text': text, 'text_sha': sha, 'text_len': len(text),
                'legacy_uid': legacy_uid, 'import_batch': rep.batch_id,
                'meta_json': json.dumps(meta, ensure_ascii=False),
            }
            case_id = self.storage.insert_case(db, fields)
            record = {**meta, 'text': text, 'case_number': rec['case_number'], 'doc_id': rec['doc_id'], 'court': rec['court'],
                      'judge': rec['judge'], 'decision_date': rec['decision_date'], 'outcome': rec['outcome']}
            if rec.get('instance'):
                record['instance'] = _instance_code(rec['instance'])
            prof, pfields = self.indexer.profile_fields(record)
            self.storage.update_case(db, case_id, pfields)
            self.indexer.index_profile(db, case_id, prof)
            self.storage.log_event(db, rep.batch_id, case_id, 'added', rec.get('_file', '') or rec['case_number'])
            rep.added += 1
            if len(text) < 600:
                rep.incomplete += 1
            rep.case_ids.append(case_id)

    def _near_duplicate(self, db, rec: dict) -> tuple[int, str] | None:
        norm = normalize_case_number(rec['case_number'])
        rows = db.execute('SELECT id, text FROM ae_cases WHERE case_number_norm=? AND text_len>=400 LIMIT 20', (norm,)).fetchall()
        if not rows:
            return None
        mine = word_shingles([fold_word(w) for w in rec['text'][:20000].split()], 5)
        for r in rows:
            other = word_shingles([fold_word(w) for w in r[1][:20000].split()], 5)
            if jaccard(mine, other) >= 0.9:
                return r[0], 'майже ідентичний текст (≥90% збігу) і той самий номер справи'
        return None

    def _merge(self, db, case_id: int, rec: dict, sha: str, meta: dict) -> str:
        row = db.execute('SELECT doc_id, source_url, text_len, text_sha, court, judge, decision_date, case_number, form, outcome_field, '
                         'meta_json FROM ae_cases WHERE id=?', (case_id,)).fetchone()
        updates: dict = {}
        notes = []
        prev_sha = ''
        if rec['doc_id'] and not row['doc_id']:
            updates['doc_id'] = rec['doc_id']
            notes.append('ID ЄДРСР')
        if rec['source_url'] and not row['source_url']:
            updates['source_url'] = rec['source_url']
            notes.append('посилання')
        if len(rec['text']) >= 600 and len(rec['text']) > row['text_len'] * 1.3:
            updates.update({'text': rec['text'], 'text_sha': sha, 'text_len': len(rec['text'])})
            notes.append('повний текст')
        elif (rec['doc_id'] and rec['doc_id'] == row['doc_id'] and sha and sha != row['text_sha']
              and len(rec['text']) >= 200 and len(rec['text']) >= 0.9 * (row['text_len'] or 0)):
            # v20.3: той самий документ ЄДРСР (однаковий ID) з іншим, не коротшим текстом — нова версія тексту;
            # попередній відбиток зберігається в метаданих (журнал походження)
            updates.update({'text': rec['text'], 'text_sha': sha, 'text_len': len(rec['text'])})
            prev_sha = row['text_sha'] or ''
            notes.append('нова версія тексту того самого документа')
        for k in ('case_number', 'court', 'judge', 'decision_date', 'form'):
            if rec.get(k) and not row[k]:
                updates[k] = rec[k]
                notes.append(k)
        if rec.get('outcome') and not row['outcome_field']:
            updates['outcome_field'] = rec['outcome'][:255]
            notes.append('результат')
        old_meta_keys = set(json.loads(row['meta_json'] or '{}'))
        if any(k not in old_meta_keys for k in meta if k != 'extra') and not updates:
            notes.append('метадані')
            updates['meta_json'] = row['meta_json']
        if updates:
            old_meta = json.loads(row['meta_json'] or '{}')
            for k, v in meta.items():
                old_meta.setdefault(k, v)
            if prev_sha:
                old_meta['previous_text_sha'] = (old_meta.get('previous_text_sha') or [])[-9:] + [prev_sha]
            updates['meta_json'] = json.dumps(old_meta, ensure_ascii=False)
            if 'doc_id' in updates or 'source_url' in updates:
                cur = db.execute('SELECT verification FROM ae_cases WHERE id=?', (case_id,)).fetchone()[0]
                if cur == 'unverified':
                    updates['verification'] = 'source_linked'
            self.storage.update_case(db, case_id, updates)
        return ', '.join(notes)

    def _reindex(self, db, case_id: int) -> None:
        row = db.execute('SELECT * FROM ae_cases WHERE id=?', (case_id,)).fetchone()
        meta = json.loads(row['meta_json'] or '{}')
        record = {**meta, 'text': row['text'], 'case_number': row['case_number'], 'doc_id': row['doc_id'], 'court': row['court'],
                  'judge': row['judge'], 'decision_date': row['decision_date'], 'outcome': row['outcome_field']}
        prof, pfields = self.indexer.profile_fields(record)
        self.storage.update_case(db, case_id, pfields)
        self.indexer.index_profile(db, case_id, prof)

    # --- стара база програми --------------------------------------------------------------------------
    @staticmethod
    def legacy_payload(r) -> dict:
        return {'_legacy_uid': r.uid, '_legacy_verification': getattr(r, 'verification', 'unverified'),
                'case_number': r.case_number, 'article': r.article, 'part': r.part, 'text': r.circumstances,
                'outcome': r.outcome, 'decision_date': r.date, 'court': r.court, 'source_url': r.url}

    @staticmethod
    def legacy_sha(raw: dict) -> str:
        import hashlib as _hl
        return _hl.sha256('\x1f'.join(str(raw.get(k) or '') for k in (
            'case_number', 'article', 'part', 'text', 'outcome', 'decision_date', 'court', 'source_url',
            '_legacy_verification')).encode('utf-8', 'replace')).hexdigest()[:24]

    def legacy_plan(self, legacy_records: Iterable, *, remove_missing_prefix: str = '') -> dict:
        """Що зробить синхронізація (без запису): нові / змінені / без змін / до видалення."""
        have = {}
        for row in self.storage.read().execute("SELECT legacy_uid, meta_json FROM ae_cases WHERE legacy_uid<>''"):
            try:
                have[row[0]] = json.loads(row[1] or '{}').get('legacy_sha', '')
            except ValueError:
                have[row[0]] = ''
        plan = {'new': 0, 'changed': 0, 'unchanged': 0, 'removed': 0}
        seen = set()
        for r in legacy_records:
            if getattr(r, 'kind', '') == 'DEMO':
                continue
            seen.add(r.uid)
            sha = self.legacy_sha(self.legacy_payload(r))
            if r.uid not in have:
                plan['new'] += 1
            elif have[r.uid] and have[r.uid] != sha:
                plan['changed'] += 1
            else:
                plan['unchanged'] += 1
        if remove_missing_prefix:
            plan['removed'] = sum(1 for uid in have if uid.startswith(remove_missing_prefix) and uid not in seen)
        return plan

    def sync_legacy(self, legacy_records: Iterable, progress=None, *, remove_missing_prefix: str = '',
                    chunk_size: int = 1) -> ImportReport:
        """Скопіювати / оновити записи старої бази v19 (без змін у ній). ДЕМО-записи не копіюються.

        v20.2: ідемпотентно — незмінені записи не дублюються (лічильник «без змін»), відредаговані — оновлюються,
        а копії РУЧНИХ записів (``remove_missing_prefix``), видалених у старій базі, прибираються.
        """
        seen: set[str] = set()

        def gen():
            for r in legacy_records:
                if getattr(r, 'kind', '') == 'DEMO':
                    continue
                seen.add(r.uid)
                yield self.legacy_payload(r)
        rep = self.import_records(gen(), source='стара база JuriMetrics (native_records / Django)', kind='legacy',
                                  source_kind='legacy', progress=progress, legacy=True, chunk_size=chunk_size)
        if remove_missing_prefix:
            rows = self.storage.read().execute('SELECT id, legacy_uid FROM ae_cases WHERE legacy_uid LIKE ?',
                                               (remove_missing_prefix + '%',)).fetchall()
            for cid, luid in rows:
                if luid not in seen:
                    self.storage.delete_case(cid)
                    with self.storage.tx() as db:
                        self.storage.log_event(db, rep.batch_id, cid, 'removed', f'ручний запис {luid} видалено у старій базі')
                    rep.removed += 1
            if rep.removed:
                self.storage.finish_batch(rep.batch_id, rep.as_dict(), 'done')
        return rep


def _instance_code(value: str) -> str:
    v = value.casefold()
    if 'апеляц' in v or 'appeal' in v:
        return 'appeal'
    if 'касац' in v or 'верховн' in v or 'cassation' in v:
        return 'cassation'
    if 'перш' in v or 'first' in v or 'місцев' in v:
        return 'first'
    return ''


def _unsafe_member(name: str) -> bool:
    """v20.5: «../», абсолютні шляхи, диски Windows — ознаки атаки zip-slip (навіть якщо файл лише читається)."""
    n = (name or '').replace('\\', '/')
    return n.startswith('/') or bool(re.match(r'^[A-Za-z]:', n)) or any(part == '..' for part in n.split('/'))


def source_link_check(doc_id: str, url: str) -> dict:
    """v20.5: відповідність номера документа ЄДРСР і посилання. Коректний формат посилання НЕ доводить,
    що сторінка існує чи доступна: статус «узгоджено» означає лише збіг реквізитів, а не звірку першоджерела."""
    from urllib.parse import urlsplit
    doc_id = str(doc_id or '').strip()
    url = str(url or '').strip()
    if not url:
        return {'status': 'no_url', 'note': 'посилання на першоджерело відсутнє'}
    try:
        parts = urlsplit(url)
    except ValueError:
        return {'status': 'invalid_url', 'note': 'некоректне посилання'}
    host = (parts.hostname or '').lower()
    if parts.scheme not in ('http', 'https') or not host:
        return {'status': 'invalid_url', 'note': 'посилання не є веб-адресою'}
    if host == 'reyestr.court.gov.ua' or host.endswith('.reyestr.court.gov.ua'):
        m = re.search(r'/Review/(\d{5,12})\b', parts.path)
        if not m:
            return {'status': 'unknown_format', 'note': 'посилання на ЄДРСР без номера документа'}
        if doc_id and m.group(1) != doc_id:
            return {'status': 'mismatch', 'note': f'номер у посиланні ({m.group(1)}) не збігається з ID документа ({doc_id})'}
        return {'status': 'consistent', 'note': 'номер документа і посилання узгоджені (сторінку не звірено)'}
    return {'status': 'other_host', 'note': f'посилання не на ЄДРСР ({host}) — джерело не перевірено'}
