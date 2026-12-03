"""JuriMetrics 22.0 — завантаження офіційних відкритих даних ЛИШЕ за явною дією користувача.

Дозволено:
  * архіви відкритих даних ЄДРСР зі сторінок ДСА (``dsa.court.gov.ua``, ``court.gov.ua``) та порталу ``data.gov.ua``;
  * файли повних текстів, на які вказує поле ``doc_url`` офіційних метаданих (сервер відкритих даних
    ``od.reyestr.court.gov.ua``) — з обмеженням частоти запитів і зупинкою на першій відмові.

Заборонено й не реалізовано: автоматизований доступ до вебінтерфейсу ``reyestr.court.gov.ua`` (захищений CAPTCHA),
обхід CAPTCHA, підміна User-Agent під браузер, повтори після 403/429, паралельні запити. Сторінка входу / CAPTCHA /
HTML замість файлу → зупинка з поясненням. Жодних прихованих мережевих звернень: функції викликаються лише з кнопок
інтерфейсу або командного рядка.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .schema import CorpusDB, now

USER_AGENT = 'JuriMetrics/22.0 (MAN research tool; user-initiated open-data download)'
ARCHIVE_HOSTS = ('data.gov.ua', 'dsa.court.gov.ua', 'court.gov.ua')
TEXT_HOSTS = ('od.reyestr.court.gov.ua',)
BLOCKED = {'reyestr.court.gov.ua': 'Вебінтерфейс ЄДРСР захищено від автоматизованого доступу (CAPTCHA) — програма його не '
                                   'завантажує. Використайте відкриті набори даних або збережіть рішення вручну.'}
DEFAULT_DELAY = 2.0          # секунд між запитами текстів (ввічливий темп)
MAX_TEXTS_PER_RUN = 500
TIMEOUT = 40


@dataclass
class UrlCheck:
    ok: bool
    host: str = ''
    kind: str = ''
    reasons: list = field(default_factory=list)


def _host_in(host: str, hosts) -> bool:
    return any(host == h or host.endswith('.' + h) for h in hosts)


def check_url(url: str, *, purpose: str = 'archive', extra_hosts=()) -> UrlCheck:
    """Перевірка допустимості без мережі. ``purpose``: archive | text."""
    try:
        p = urlsplit((url or '').strip())
    except ValueError:
        return UrlCheck(False, reasons=['Некоректне посилання.'])
    host = (p.hostname or '').lower().rstrip('.')
    res = UrlCheck(True, host, purpose)
    if p.scheme not in ('https', 'http'):
        res.reasons.append('Підтримуються лише посилання http(s).')
    if p.username or p.password:
        res.reasons.append('Посилання з логіном/паролем не підтримуються.')
    if re.search(r'captcha|login|signin|auth', url or '', re.I):
        res.reasons.append('Посилання веде на сторінку входу або CAPTCHA — завантаження не виконується.')
    allowed = (TEXT_HOSTS if purpose == 'text' else ARCHIVE_HOSTS) + tuple(extra_hosts)
    if host == 'reyestr.court.gov.ua' or (host.endswith('.reyestr.court.gov.ua') and not _host_in(host, TEXT_HOSTS)):
        res.reasons.append(BLOCKED['reyestr.court.gov.ua'])
    elif not _host_in(host, allowed):
        res.reasons.append(f'Хост «{host or "?"}» не входить до переліку офіційних джерел для цієї дії: ' + ', '.join(allowed))
    if purpose == 'archive' and p.scheme != 'https' and not _host_in(host, tuple(extra_hosts)):
        res.reasons.append('Архіви завантажуються лише через HTTPS.')
    res.ok = not res.reasons
    return res


MIN_TEXT_CHARS = 100          # коротше — порожній / пошкоджений документ або службова сторінка


def document_format(data: bytes, ctype: str = '') -> str:
    """Формат за сигнатурою байтів (не за розширенням і не за заголовком сервера)."""
    head = data[:2048].lstrip()
    if head.startswith(b'{\\rtf'):
        return 'rtf'
    low = head[:512].lower()
    if low.startswith(b'<!doctype html') or low.startswith(b'<html') or b'<html' in low or ctype.startswith('text/html'):
        return 'html'
    if head.startswith(b'%PDF'):
        return 'pdf'
    if head.startswith(b'PK'):
        return 'zip/docx'
    if not head:
        return 'empty'
    try:
        head.decode('utf-8')
        return 'text'
    except UnicodeDecodeError:
        return 'binary'


def _looks_like_block(body: bytes, ctype: str) -> str:
    head = body[:4096].decode('utf-8', errors='replace').casefold()
    if 'captcha' in head or 'recaptcha' in head:
        return 'Сервер повернув сторінку CAPTCHA — завантаження зупинено (обхід не виконується).'
    if ctype.startswith('text/html') and ('<form' in head and ('пароль' in head or 'password' in head)):
        return 'Сервер повернув сторінку входу — завантаження зупинено.'
    return ''


def head_archive(url: str, *, opener=None, timeout: float = 30, extra_hosts=()) -> dict:
    """V25 (JuriSync): HEAD-запит до ресурсу офіційного набору — розмір, ETag, Last-Modified, щоб не завантажувати незмінений
    набір. Лише дозволені офіційні хости; 403 / капча / HTML не обходяться — повертається помилка з поясненням."""
    import urllib.error
    import urllib.request
    chk = check_url(url, purpose='archive', extra_hosts=extra_hosts)
    if not chk.ok:
        return {'ok': False, 'error': ' '.join(chk.reasons)}
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'JuriMetrics/25 (open-data sync)'})
    try:
        with (opener.open(req, timeout=timeout) if opener else urllib.request.urlopen(req, timeout=timeout)) as r:
            h = r.headers
            return {'ok': True, 'status': r.status, 'size': int(h.get('Content-Length') or 0) or None, 'etag': h.get('ETag'),
                    'last_modified': h.get('Last-Modified'), 'content_type': h.get('Content-Type')}
    except urllib.error.HTTPError as e:
        return {'ok': False, 'status': e.code, 'error': f'сервер відповів {e.code}'}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return {'ok': False, 'offline': True, 'error': f'мережа недоступна: {e}'}


def probe_url(url: str, *, purpose: str = 'archive', method: str = 'HEAD', opener=None, timeout: float = 25) -> dict:
    """V25: перевірка доступності офіційного джерела (за дією користувача). Лише хости з allowlist для ``purpose``;
    вебінтерфейс reyestr.court.gov.ua не опитується (захищений CAPTCHA — автоматизований доступ не виконується)."""
    import time as _t
    import urllib.error
    import urllib.request
    chk = check_url(url, purpose=purpose)
    if not chk.ok:
        return {'url': url, 'ok': False, 'skipped': True, 'error': ' '.join(chk.reasons)}
    req = urllib.request.Request(url, method=method, headers={'User-Agent': 'JuriMetrics/25 diagnostics (open data)'})
    t0 = _t.time()
    try:
        with (opener.open(req, timeout=timeout) if opener else urllib.request.urlopen(req, timeout=timeout)) as r:
            body = r.read(400) if method == 'GET' else b''
            return {'url': url, 'ok': True, 'status': r.status, 'content_type': r.headers.get('Content-Type'),
                    'size': r.headers.get('Content-Length'), 'last_modified': r.headers.get('Last-Modified'), 'etag': r.headers.get('ETag'),
                    'ms': round((_t.time() - t0) * 1000), 'body_head': body.decode('utf-8', 'replace') if body else None}
    except urllib.error.HTTPError as e:
        return {'url': url, 'ok': False, 'status': e.code, 'ms': round((_t.time() - t0) * 1000)}
    except Exception as e:  # noqa: BLE001
        return {'url': url, 'ok': False, 'error': f'{type(e).__name__}: {e}', 'ms': round((_t.time() - t0) * 1000)}


def fetch_document_bytes(url: str, *, opener=None, timeout: float = TIMEOUT) -> dict:
    """V25.1 hotfix: ОДИН запит повного тексту за офіційним doc_url БЕЗ запису в базу (режим «перевірити один документ»).
    Ті самі правила, що й TextFetcher: лише хост з allowlist для текстів, перевірка адреси після перенаправлення, без обходу
    CAPTCHA / обмежень. Повертає статус, заголовки, байти, SHA-256 і формат за сигнатурою; ``error`` — причина відмови."""
    chk = check_url(url, purpose='text')
    out = {'url': url, 'allowed': chk.ok, 'host': chk.host}
    if not chk.ok:
        return dict(out, ok=False, error='URL не дозволений політикою: ' + ' '.join(chk.reasons))
    opener = opener or urllib.request.build_opener(_TextRedirect())
    t0 = time.perf_counter()
    try:
        with opener.open(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=timeout) as resp:
            out.update(status=getattr(resp, 'status', None), content_type=resp.headers.get('Content-Type'),
                       content_length=resp.headers.get('Content-Length'), last_modified=resp.headers.get('Last-Modified'),
                       final_url=getattr(resp, 'geturl', lambda: url)() or url)
            data = resp.read(MAX_TEXT_BYTES + 1)
    except urllib.error.HTTPError as exc:
        return dict(out, ok=False, status=exc.code, error=f'сервер відповів кодом {exc.code}', ms=round((time.perf_counter() - t0) * 1000))
    except (urllib.error.URLError, OSError) as exc:
        return dict(out, ok=False, error=f'мережа недоступна: {exc}', ms=round((time.perf_counter() - t0) * 1000))
    out['ms'] = round((time.perf_counter() - t0) * 1000)
    out['bytes'] = len(data)
    out['sha256'] = hashlib.sha256(data).hexdigest()
    ctype = (out.get('content_type') or '').split(';')[0].strip().lower()
    out['format'] = document_format(data, ctype)
    out['data'] = data
    fchk = check_url(out['final_url'], purpose='text')
    if not fchk.ok:
        return dict(out, ok=False, error='відповідь з недозволеної адреси після перенаправлення: ' + ' '.join(fchk.reasons))
    if len(data) > MAX_TEXT_BYTES:
        return dict(out, ok=False, error='файл перевищує 30 МБ')
    why = _looks_like_block(data, ctype)
    if why:
        return dict(out, ok=False, error=why, blocked=True)
    if urlsplit(out['final_url']).path.lower().endswith('.rtf') and out['format'] != 'rtf':
        return dict(out, ok=False, blocked=True, error=f'сервер повернув {out["format"]} замість RTF (Content-Type: {ctype or "немає"})')
    return dict(out, ok=True)


OPEN_DATA_TERMS = ('Відкриті дані ЄДРСР (Державна судова адміністрація України; набори на data.gov.ua за наказом ДСА №1120 '
                   'від 15.11.2019): вільне використання й поширення відкритих даних з обов\'язковим посиланням на джерело '
                   '(Закон України «Про доступ до публічної інформації»). JuriMetrics зберігає для кожного документа doc_url, '
                   'дату отримання й SHA-256 та посилається на ЄДРСР.')


def access_conditions(host: str = TEXT_HOSTS[0], *, opener=None, timeout: float = 20) -> dict:
    """V25.1.2: умови автоматизованого доступу до сервера повних текстів перед МАСОВИМ отриманням (> 10 документів):
    robots.txt (заборона /files/ → масове отримання заборонено; Crawl-delay → пауза не менша), умови відкритих даних.
    Недоступний robots.txt (мережа / 5xx) → умови НЕ підтверджено. 404 → обмежень для роботів сервер не публікує."""
    import urllib.robotparser
    url = f'https://{host}/robots.txt'
    out = {'host': host, 'robots_url': url, 'terms': OPEN_DATA_TERMS, 'min_delay_s': DEFAULT_DELAY}
    opener = opener or urllib.request.build_opener(_TextRedirect())
    try:
        with opener.open(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=timeout) as r:
            body = r.read(200_000).decode('utf-8', 'replace')
            status = getattr(r, 'status', 200)
    except urllib.error.HTTPError as e:
        status, body = e.code, ''
    except (urllib.error.URLError, OSError) as e:
        return dict(out, ok=False, robots_status=None, reason=f'robots.txt недоступний ({e}) — умови доступу не підтверджено')
    out['robots_status'] = status
    if status == 404 or (status == 200 and body.lstrip().startswith('<')):
        return dict(out, ok=True, robots='не опубліковано (404) — сервер не встановлює обмежень для роботів',
                    reason='обмежень не опубліковано; діють умови відкритих даних і ввічлива пауза')
    if status != 200:
        return dict(out, ok=False, reason=f'robots.txt відповів {status} — умови доступу не підтверджено')
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(body.splitlines())
    allowed = rp.can_fetch(USER_AGENT, f'https://{host}/files/') and rp.can_fetch('*', f'https://{host}/files/')
    delay = rp.crawl_delay(USER_AGENT) or rp.crawl_delay('*')
    if delay:
        out['min_delay_s'] = max(DEFAULT_DELAY, float(delay))
    return dict(out, ok=bool(allowed), robots='дозволяє /files/' if allowed else 'ЗАБОРОНЯЄ /files/',
                reason=None if allowed else 'robots.txt забороняє автоматизований доступ до /files/ — масове отримання не виконується')


def download_archive(url: str, dest_dir, *, opener=None, progress=None, cancel=None, extra_hosts=(),
                     max_bytes: int = 8 * 1024 ** 3) -> dict:
    """Потокове завантаження архіву з докачуванням (HTTP Range). Результат: шлях, SHA-256, розмір, URL, час."""
    chk = check_url(url, purpose='archive', extra_hosts=extra_hosts)
    if not chk.ok:
        return {'ok': False, 'error': ' '.join(chk.reasons)}
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = Path(urlsplit(url).path).name or 'opendata.zip'
    if not re.search(r'\.(zip|csv|json|jsonl|xml|tsv)$', name, re.I):
        name += '.zip'
    final, part = dest_dir / name, dest_dir / (name + '.part')
    opener = opener or urllib.request.build_opener()
    have = part.stat().st_size if part.is_file() else 0
    headers = {'User-Agent': USER_AGENT}
    if have:
        headers['Range'] = f'bytes={have}-'
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as resp:
            final_url = getattr(resp, 'geturl', lambda: url)() or url
            fchk = check_url(final_url, purpose='archive', extra_hosts=extra_hosts)
            if not fchk.ok:
                return {'ok': False, 'error': 'Переадресація на недозволену адресу: ' + ' '.join(fchk.reasons)}
            ctype = (resp.headers.get('Content-Type') or '').split(';')[0].strip().lower()
            status = getattr(resp, 'status', 200)
            mode = 'ab' if (have and status == 206) else 'wb'
            if mode == 'wb':
                have = 0
            # Фінальний аудит 2026-11-09 (D1): довжина відповіді та діапазон докачування перевіряються. Раніше обрив
            # з’єднання посеред тіла (read() повертає b'' без винятку) вважався завершеним завантаженням.
            expected = None
            clen = (resp.headers.get('Content-Length') or '').strip()
            if clen.isdigit():
                expected = have + int(clen)
            if mode == 'ab':
                crange = (resp.headers.get('Content-Range') or '').strip()
                m = re.fullmatch(r'bytes\s+(\d+)-(\d+)/(\d+|\*)', crange)
                # без Content-Range (нестандартний сервер) діапазон не перевірити — лишається перевірка довжини
                if crange and (not m or int(m.group(1)) != have):
                    part.unlink(missing_ok=True)
                    return {'ok': False, 'error': 'Сервер повернув некоректний діапазон докачування (Content-Range не '
                                                  'відповідає збереженій частині). Частину видалено; наступна спроба '
                                                  'завантажить файл повністю.'}
                if m and m.group(3) != '*':
                    expected = int(m.group(3))
            first = resp.read(65536)
            why = _looks_like_block(first, ctype)
            if why or ctype.startswith('text/html'):
                return {'ok': False, 'error': why or 'Сервер повернув HTML-сторінку, а не файл набору даних. Відкрийте сторінку '
                                                     'набору в браузері й скопіюйте пряме посилання на архів.'}
            total = expected or (int(resp.headers.get('Content-Length') or 0) + have)
            with open(part, mode) as out:
                out.write(first)
                done = have + len(first)
                while True:
                    if cancel and cancel():
                        return {'ok': False, 'error': 'Завантаження скасовано; частину збережено — його можна продовжити.',
                                'partial': str(part), 'bytes': done}
                    b = resp.read(1024 * 1024)
                    if not b:
                        break
                    out.write(b)
                    done += len(b)
                    if done > max_bytes:
                        return {'ok': False, 'error': 'Перевищено допустимий розмір файлу.'}
                    if progress:
                        progress({'stage': 'download', 'done': done, 'total': total})
    except urllib.error.HTTPError as exc:
        return {'ok': False, 'error': f'Сервер відповів кодом {exc.code} — завантаження зупинено (повтори не виконуються).'}
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        kept = part.is_file() and part.stat().st_size > 0
        return {'ok': False, 'error': f'Мережа недоступна або з’єднання перервано: {type(exc).__name__}: {exc}. ' +
                ('Частину збережено — наступна спроба продовжить завантаження.' if kept else 'Дані не отримано — повторіть пізніше.'),
                'partial': str(part) if kept else ''}
    if expected is not None and done != expected:
        return {'ok': False, 'partial': str(part), 'bytes': done,
                'error': f'З’єднання обірвалося: отримано {done} з {expected} байт. Неповний файл не використовується; '
                         'частину збережено — наступна спроба продовжить завантаження.'}
    h = hashlib.sha256()
    with open(part, 'rb') as fh:
        for b in iter(lambda: fh.read(4 * 1024 * 1024), b''):
            h.update(b)
    digest = h.hexdigest()
    note = ''
    if final.exists():
        # v22.1: наявний файл ніколи не перезаписується мовчки
        old = hashlib.sha256()
        with open(final, 'rb') as fh:
            for b in iter(lambda: fh.read(4 * 1024 * 1024), b''):
                old.update(b)
        if old.hexdigest() == digest:
            part.unlink()                 # щойно завантажена ідентична копія (наш тимчасовий файл)
            note = 'файл з таким самим вмістом уже був завантажений раніше — використано наявний'
        else:
            final = dest_dir / f'{Path(name).stem}_{time.strftime("%Y%m%d_%H%M%S")}{Path(name).suffix}'
            note = 'файл з такою назвою вже існує й має інший вміст — нову версію збережено під іншою назвою'
    if part.exists():
        part.replace(final)          # звичайний закритий файл (не SQLite) — перейменування безпечне
    meta = {'ok': True, 'path': str(final), 'url': url, 'sha256': digest, 'size': final.stat().st_size,
            'retrieved_at': now(), 'content_type': ctype, 'note': note}
    (dest_dir / (final.name + '.provenance.json')).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    return meta


# Public metadata from the DSA 2026 open-data release. Only the link ships with the demo.
ONLINE_EXAMPLE_ID = '141089183'
ONLINE_EXAMPLE_URL = 'https://od.reyestr.court.gov.ua/files/70/cf29a40f5f8afa2aadfe9a5cc0b6cd3e.rtf'
PUBLIC_REGISTRY = 'https://reyestr.court.gov.ua/'


def online_file_url(value: str) -> str:
    p = urlsplit(value.strip())
    if (not check_url(value, purpose='text').ok or p.hostname != 'od.reyestr.court.gov.ua'
            or p.port not in (None, 80, 443) or not re.fullmatch(r'/files/(?:[\w-]+/)*[\w.-]+\.rtf', p.path, re.I)):
        raise ValueError('Для читання потрібне пряме посилання на RTF-файл відкритих даних ЄДРСР.')
    return 'https://od.reyestr.court.gov.ua' + p.path


class _OnlineFileRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, online_file_url(newurl))


def registry_doc_id(value: str) -> str:
    m = re.fullmatch(r'(?:https?://(?:www\.)?reyestr\.court\.gov\.ua/Review/)?([0-9]{1,12})/?', value.strip(), re.I)
    return m.group(1) if m else ''


def read_online_decision(db, value: str, *, opener=None):
    """Read the public RTF on demand. Search and CAPTCHA remain in the user's browser."""
    from .opendata import decode_document
    doc_id = registry_doc_id(value)
    if doc_id:
        rows = db.rows("SELECT doc_url,reg_status FROM decisions WHERE doc_id=? AND data_level='official_metadata' "
                       "AND owner_id IS NULL", (doc_id,))
        if rows and rows[0]['reg_status'] == 'removed':
            raise ValueError('У локальному наборі цей запис позначено як вилучений. Перевірте його стан у реєстрі.')
        value = (rows[0]['doc_url'] if rows else None) or (ONLINE_EXAMPLE_URL if doc_id == ONLINE_EXAMPLE_ID else '')
        if not value:
            raise ValueError('У локальному наборі немає прямого посилання. Натисніть «Рішення у браузері» для цього ID.')
    url = online_file_url(value)
    opener = opener or urllib.request.build_opener(_OnlineFileRedirect())
    with opener.open(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=TIMEOUT) as resp:
        url = online_file_url(resp.geturl())
        data = resp.read(30 * 1024 * 1024 + 1)
        if len(data) > 30 * 1024 * 1024:
            raise ValueError('Файл перевищує ліміт перегляду 30 МБ.')
        why = _looks_like_block(data, resp.headers.get('Content-Type', '').lower())
        if why or not data.lstrip().startswith(b'{\\rtf'):
            raise ValueError(why or 'Сервер не повернув RTF-документ. Перевірте рішення у браузері.')
    text, _ = decode_document(urlsplit(url).path, data)
    if not text.strip():
        raise ValueError('Не вдалося прочитати текст документа.')
    return url, text


@dataclass
class FetchReport:
    requested: int = 0
    fetched: int = 0
    skipped: int = 0
    failed: list = field(default_factory=list)
    stopped: str = ''
    reverified_identical: list = field(default_factory=list)
    http_requests: int = 0          # V25.1.2: фактично виконані HTTP-запити (не плутати з запланованими)
    seconds: float = 0.0
    quarantined: list = field(default_factory=list)     # доопрацювання 2026-11-09: mismatch → карантин, не текст рішення
    links: dict = field(default_factory=dict)           # decision_id → статус перевірки прив'язки збереженого тексту

    def to_dict(self) -> dict:
        return asdict(self)


MAX_TEXT_BYTES = 30 * 1024 * 1024


class _TextRedirect(urllib.request.HTTPRedirectHandler):
    """Аудит 2026-11-09: кожне перенаправлення має вести на дозволений хост повних текстів (раніше стандартний opener
    ішов за перенаправленням на будь-яку адресу, зокрема 127.0.0.1, а відповідь зберігалася як «офіційний текст»)."""

    def __init__(self, extra_hosts=()):
        super().__init__()
        self.extra_hosts = tuple(extra_hosts)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        chk = check_url(newurl, purpose='text', extra_hosts=self.extra_hosts)
        if not chk.ok:
            raise urllib.error.URLError('перенаправлення на недозволену адресу: ' + ' '.join(chk.reasons))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class TextFetcher:
    """Завантаження повних текстів за ``doc_url`` офіційних метаданих. Послідовно, з паузою, до першої відмови."""

    def __init__(self, db: CorpusDB, *, opener=None, delay: float = DEFAULT_DELAY, extra_hosts=(), sleep=time.sleep):
        self.db = db
        self.opener = opener or urllib.request.build_opener(_TextRedirect(extra_hosts))
        self.delay = delay
        self.extra_hosts = tuple(extra_hosts)
        self.sleep = sleep

    def run(self, decision_ids: list[int], *, limit: int = MAX_TEXTS_PER_RUN, cancel=None, progress=None,
            reverify: bool = False) -> FetchReport:
        """``reverify=True`` (V25.1 hotfix): наявний текст, що НЕ проходить перевірку походження (legal24.provenance), теж
        отримується повторно з офіційного doc_url — так відновлюються старі тексти (побайтове підтвердження оригіналу)."""
        from .opendata import decode_document, store_text
        t0 = time.perf_counter()
        rep = FetchReport()
        with self.db.read() as c:
            rows = []
            for i in range(0, len(decision_ids), 900):
                part = decision_ids[i:i + 900]
                rows += [dict(r) for r in c.execute(
                    f"SELECT d.id, d.doc_id, d.doc_url, d.has_text, d.data_level, d.cause_num, d.adjudication_date, jf.name AS form, "
                    f"ct.name AS court FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN dictionaries jf ON "
                    f"jf.kind='judgment_forms' AND jf.code=d.judgment_code WHERE d.id IN ({','.join('?' * len(part))})", part)]
        # V25.1: текст, відновлений без оригінальних байтів (provenance.original_bytes=false), теж отримується повторно —
        # це єдиний спосіб побайтово підтвердити його офіційне походження
        with self.db.read() as c:
            recovered = {x[0] for x in c.execute(
                "SELECT d.id FROM decisions d JOIN source_documents s ON s.decision_id=d.id AND s.sha256=d.text_sha256 "
                "WHERE coalesce(s.provenance,'') LIKE '%\"original_bytes\": false%'")} if rows else set()
        if reverify and rows:
            from jurimetrics_ai.legal24.provenance import verified_texts
            ok_now = set(verified_texts(self.db, [r['id'] for r in rows if r['has_text']]))
            recovered |= {r['id'] for r in rows if r['has_text'] and r['id'] not in ok_now}
        todo = [r for r in rows if r['doc_url'] and (not r['has_text'] or r['id'] in recovered)]
        rep.skipped = len(rows) - len(todo)
        todo = todo[:limit]
        rep.requested = len(todo)
        for i, r in enumerate(todo):
            if cancel and cancel():
                rep.stopped = 'скасовано користувачем'
                break
            chk = check_url(r['doc_url'], purpose='text', extra_hosts=self.extra_hosts)
            if not chk.ok:
                rep.failed.append({'doc_id': r['doc_id'], 'error': ' '.join(chk.reasons)})
                continue
            if i:
                self.sleep(self.delay)
            rep.http_requests += 1
            try:
                with self.opener.open(urllib.request.Request(r['doc_url'], headers={'User-Agent': USER_AGENT}), timeout=TIMEOUT) as resp:
                    ctype = (resp.headers.get('Content-Type') or '').split(';')[0].strip().lower()
                    data = resp.read(MAX_TEXT_BYTES + 1)
                    final_url = getattr(resp, 'geturl', lambda: r['doc_url'])() or r['doc_url']
            except urllib.error.HTTPError as exc:
                rep.stopped = f'сервер відповів кодом {exc.code} на документ {r["doc_id"]} — подальші запити не виконуються'
                break
            except (urllib.error.URLError, OSError) as exc:
                rep.stopped = f'мережа недоступна: {exc}'
                break
            final_chk = check_url(final_url, purpose='text', extra_hosts=self.extra_hosts)
            if not final_chk.ok:
                rep.failed.append({'doc_id': r['doc_id'], 'error': 'відповідь отримано з недозволеної адреси після перенаправлення: '
                                   + ' '.join(final_chk.reasons)})
                continue
            if len(data) > MAX_TEXT_BYTES:
                # не обрізаємо мовчки: обрізаний документ втратив би резолютивну частину
                rep.failed.append({'doc_id': r['doc_id'], 'error': 'файл перевищує 30 МБ — не збережено (обрізання не допускається)'})
                continue
            why = _looks_like_block(data, ctype)
            if why:
                rep.stopped = why
                break
            # V25.1: HTTP 200 — не доказ отримання рішення. Файл .rtf має бути RTF-документом; HTML замість RTF — це сторінка
            # помилки / обмеження доступу: автоматичне отримання зупиняється (не «стукаємо» далі).
            fmt = document_format(data, ctype)
            if urlsplit(final_url).path.lower().endswith('.rtf') and fmt != 'rtf':
                rep.stopped = (f'сервер повернув {fmt} замість RTF на документ {r["doc_id"]} (Content-Type: {ctype or "немає"}) — '
                               'ймовірно, сторінка помилки чи обмеження; подальші запити не виконуються')
                break
            name = Path(urlsplit(final_url).path).name or (r['doc_id'] + '.html')
            text, enc = decode_document(name, data)
            if len(text.strip()) < MIN_TEXT_CHARS:
                rep.failed.append({'doc_id': r['doc_id'], 'error': f'порожній або пошкоджений документ ({len(text.strip())} символів)'})
                continue
            # Аудит 2026-11-09: рівень «official_text» — лише для запису з офіційними метаданими. Посилання на сервер
            # відкритих даних у неперевірених (manual) метаданих не підвищує джерело до офіційного.
            level = ('synthetic' if r['data_level'] == 'synthetic' else
                     'official_text' if r['data_level'] == 'official_metadata' else 'user_text')
            # Доопрацювання 2026-11-09: реквізити перевіряються ДО збереження. Текст з офіційного doc_url, що суперечить
            # метаданим (номер справи / дата), іде в карантин і не обробляється — до ручної перевірки він не є доказом.
            from jurimetrics_ai.legal23.fulltext import check_link, extract_requisites
            from jurimetrics_ai.legal23.quarantine import put as quarantine_put
            link = check_link(r, extract_requisites(text), by='doc_id')
            prov = {'url': r['doc_url'], 'final_url': final_url, 'retrieved_at': now(), 'content_type': ctype,
                    'downloaded_by_program': True, 'link_status': link['status']}
            chk_sql = ('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) '
                       'VALUES(?,?,?,?,?,?)')
            with self.db.write() as c:
                if link['status'] == 'mismatch':
                    why = 'реквізити тексту суперечать метаданим: ' + ', '.join(k for k, v in link['checks'].items() if v is False)
                    qid = quarantine_put(c, r['id'], data, text, source='official_download', origin=r['doc_url'], encoding=enc,
                                         mime=ctype or 'unknown', intended_level=level, reason=why, checks=link['checks'],
                                         provenance=prov)
                    c.execute(chk_sql, (r['id'], None, now(), 'mismatch', json.dumps(link['checks'], ensure_ascii=False),
                                        f'текст з офіційного doc_url у карантині №{qid}: {why}'))
                    rep.quarantined.append({'doc_id': r['doc_id'], 'decision_id': r['id'], 'quarantine_id': qid, 'reason': why})
                    continue
                # V25.1: рівень official_text — лише коли реквізити ПІДТВЕРДЖЕНО (номер справи + дата + форма); «частково» /
                # «неможливо перевірити» зберігається як отриманий документ (user_text) і не потрапляє до навчання чи метрик.
                if level == 'official_text' and link['status'] != 'verified':
                    level = 'user_text'
                prov['format'] = fmt
                is_new = store_text(c, r['id'], data, text, kind='full_text', origin=r['doc_url'], encoding=enc,
                                    mime=ctype or 'unknown', text_level=level, provenance=prov)
                sha = hashlib.sha256(data).hexdigest()
                sid = c.execute('SELECT id, kind FROM source_documents WHERE decision_id=? AND sha256=?', (r['id'], sha)).fetchone()
                if not is_new and sid is not None and level != 'user_text':
                    # V25.1 hotfix: повторно отримані байти ІДЕНТИЧНІ збереженим (старий текст) — це побайтове підтвердження;
                    # запис рішення вказує на цей документ, а перевірка прив'язки нижче фіксує результат
                    c.execute("UPDATE decisions SET has_text=1, text_sha256=?, text_level=?, updated_at=? WHERE id=?",
                              (sha, level, now(), r['id']))
                    rep.reverified_identical.append(r['doc_id'])
                c.execute(chk_sql, (r['id'], sid[0] if sid else None, now(), link['status'],
                                    json.dumps(link['checks'], ensure_ascii=False), 'текст отримано за doc_url офіційних метаданих'))
            rep.links[r['id']] = link['status']
            rep.fetched += 1
            if progress:
                progress({'stage': 'texts', 'done': i + 1, 'total': len(todo)})
        rep.seconds = round(time.perf_counter() - t0, 2)
        self.db.audit('fetch_texts', details=rep.to_dict())
        return rep
