"""Додавання джерела за URL (v20.3) — лише з перевіркою допустимості доступу і лише за явною дією користувача.

Правила (нічого не обходиться):
  * тільки HTTPS, порт 443, без логінів/паролів у посиланні;
  * автоматичне завантаження дозволене лише з офіційного порталу відкритих даних ``data.gov.ua`` (ліцензія
    CC BY 4.0, набори ЄДРСР від ДСА України) — це перелік ``ALLOWED_HOSTS``;
  * ``reyestr.court.gov.ua`` автоматично НЕ завантажується: реєстр захищено від автоматизованого доступу (CAPTCHA),
    обходити його заборонено. Для окремих рішень — відкрийте посилання в браузері й збережіть текст, або
    використайте відкриті набори ЄДРСР;
  * перед завантаженням перевіряється ``robots.txt``; HTML-сторінки, сторінки входу та CAPTCHA відхиляються;
  * обмеження розміру й часу; результат має SHA-256 і записується в журнал походження.
Без інтернету функція чесно повідомляє, що мережа недоступна; решта програми працює повністю офлайн.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import urllib.error
import urllib.request
import urllib.robotparser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

USER_AGENT = 'JuriMetrics/21.0 (offline legal research tool; user-initiated download)'
ALLOWED_HOSTS = {'data.gov.ua': 'Єдиний державний вебпортал відкритих даних (CC BY 4.0)'}
BLOCKED_HOSTS = {'reyestr.court.gov.ua': 'ЄДРСР захищено від автоматизованого доступу (CAPTCHA). Автоматичне завантаження '
                                         'не виконується. Відкрийте рішення в браузері й збережіть текст або використайте '
                                         'відкриті набори ЄДРСР на data.gov.ua.'}
ALLOWED_TYPES = ('text/csv', 'application/json', 'application/zip', 'application/x-zip-compressed', 'application/octet-stream',
                 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'text/plain', 'application/x-ndjson',
                 'application/jsonl')
MAX_BYTES = 300 * 1024 * 1024
TIMEOUT = 30


@dataclass
class Admissibility:
    ok: bool
    reasons: list = field(default_factory=list)
    host: str = ''
    source_label: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FetchResult:
    ok: bool
    path: str = ''
    url: str = ''
    sha256: str = ''
    size: int = 0
    content_type: str = ''
    checks: dict = field(default_factory=dict)
    error: str = ''


def _host_allowed(host: str) -> str:
    host = (host or '').lower().rstrip('.')
    for h, label in ALLOWED_HOSTS.items():
        if host == h or host.endswith('.' + h):
            return label
    return ''


def check_url(url: str) -> Admissibility:
    """Перевірка допустимості БЕЗ мережевих звернень."""
    url = (url or '').strip()
    try:
        parts = urlsplit(url)
    except ValueError:
        return Admissibility(False, ['Некоректне посилання.'])
    host = (parts.hostname or '').lower()
    reasons = []
    if parts.scheme != 'https':
        reasons.append('Дозволено лише HTTPS.')
    if parts.username or parts.password:
        reasons.append('Посилання з логіном/паролем не підтримуються.')
    if parts.port not in (None, 443):
        reasons.append('Нестандартний порт заборонено.')
    for h, why in BLOCKED_HOSTS.items():
        if host == h or host.endswith('.' + h):
            reasons.append(why)
    label = _host_allowed(host)
    if not label and not any(host == h or host.endswith('.' + h) for h in BLOCKED_HOSTS):
        reasons.append(f'Автоматичне завантаження з «{host or "?"}» не дозволено: підтримується лише офіційний портал '
                       'відкритих даних data.gov.ua. Для інших джерел збережіть файл законним способом і імпортуйте його.')
    if re.search(r'captcha|login|signin|auth', url, re.I):
        reasons.append('Посилання веде на сторінку входу або перевірки CAPTCHA — завантаження не виконується.')
    return Admissibility(not reasons, reasons, host, label)


class UnsafeTarget(ValueError):
    """v20.5: адреса (або переадресація) веде на недозволений хост чи приватну / локальну мережу."""


MAX_REDIRECTS = 5


def assert_public_host(host: str, resolver=None) -> list[str]:
    """Захист від доступу до локальних служб і приватних мереж (SSRF): УСІ адреси хоста мають бути публічними.
    Без мережі — ConnectionError (зрозуміле повідомлення), а не тихий збій."""
    resolver = resolver or socket.getaddrinfo
    try:
        infos = resolver(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConnectionError(f'Мережа недоступна (не вдалося визначити адресу {host}): {exc}') from exc
    addrs = sorted({i[4][0] for i in infos})
    if not addrs:
        raise ConnectionError(f'Не вдалося визначити адресу {host}.')
    for a in addrs:
        ip = ipaddress.ip_address(a.split('%')[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local or ip.is_private:
            raise UnsafeTarget(f'Адреса {host} ({a}) належить до локальної або приватної мережі — завантаження заблоковано.')
    return addrs


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Кожна переадресація проходить ту саму перевірку, що й початкова адреса (хост, HTTPS, порт, приватні IP)."""
    max_redirections = MAX_REDIRECTS

    def __init__(self, resolver=None):
        super().__init__()
        self.resolver = resolver

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        adm = check_url(newurl)
        if not adm.ok:
            raise UnsafeTarget('Переадресацію на недозволену адресу заблоковано: ' + ' '.join(adm.reasons))
        assert_public_host(urlsplit(newurl).hostname or '', self.resolver)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_opener(resolver=None):
    return urllib.request.build_opener(_SafeRedirect(resolver))


def _robots_allows(url: str, opener) -> tuple[bool, str]:
    parts = urlsplit(url)
    robots_url = f'{parts.scheme}://{parts.netloc}/robots.txt'
    rp = urllib.robotparser.RobotFileParser()
    try:
        with opener.open(urllib.request.Request(robots_url, headers={'User-Agent': USER_AGENT}), timeout=TIMEOUT) as resp:
            body = resp.read(512 * 1024).decode('utf-8', errors='replace')
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False, f'robots.txt недоступний ({exc.code}) — вважаємо доступ забороненим'
        return True, f'robots.txt відсутній ({exc.code}) — обмежень не задано'
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectionError(f'Мережа недоступна: {exc}') from exc
    rp.parse(body.splitlines())
    allowed = rp.can_fetch(USER_AGENT, url)
    return allowed, 'robots.txt дозволяє' if allowed else 'robots.txt забороняє автоматичне завантаження цього шляху'


def fetch(url: str, dest_dir: Path, *, opener=None, max_bytes: int = MAX_BYTES, resolver=None) -> FetchResult:
    """Завантаження допустимого набору даних у ``dest_dir``. Мережеві помилки → зрозуміле повідомлення.

    v20.5: перевіряються IP-адреси хоста (без приватних / локальних), кожна HTTP-переадресація і кінцева адреса відповіді."""
    adm = check_url(url)
    res = FetchResult(False, url=url, checks={'admissibility': adm.to_dict()})
    if not adm.ok:
        res.error = ' '.join(adm.reasons)
        return res
    try:
        if opener is None or resolver is not None:
            res.checks['addresses'] = assert_public_host(adm.host, resolver)
        opener = opener or safe_opener(resolver)
    except UnsafeTarget as exc:
        res.error = str(exc)
        return res
    except ConnectionError as exc:
        res.error = str(exc) + ' Без інтернету імпортуйте файл, збережений раніше.'
        return res
    try:
        allowed, note = _robots_allows(url, opener)
        res.checks['robots'] = note
        if not allowed:
            res.error = note
            return res
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': ', '.join(ALLOWED_TYPES)})
        with opener.open(req, timeout=TIMEOUT) as resp:
            final = getattr(resp, 'geturl', lambda: url)() or url
            if final != url:
                fin = check_url(final)
                if not fin.ok:
                    raise UnsafeTarget('Кінцева адреса після переадресації недозволена: ' + ' '.join(fin.reasons))
                res.checks['final_url'] = final
            ctype = (resp.headers.get('Content-Type') or '').split(';')[0].strip().lower()
            res.content_type = ctype
            if ctype.startswith('text/html'):
                res.error = 'Сервер повернув HTML-сторінку, а не файл набору даних (можливо, сторінка входу або CAPTCHA).'
                return res
            if ctype and ctype not in ALLOWED_TYPES:
                res.error = f'Непідтримуваний тип вмісту: {ctype}.'
                return res
            length = int(resp.headers.get('Content-Length') or 0)
            if length and length > max_bytes:
                res.error = f'Файл завеликий ({length // 1024 // 1024} МБ > {max_bytes // 1024 // 1024} МБ).'
                return res
            name = Path(urlsplit(url).path).name or 'dataset'
            if not re.search(r'\.(csv|tsv|json|jsonl|ndjson|zip|xlsx|txt)$', name, re.I):
                name += {'text/csv': '.csv', 'application/json': '.json', 'application/zip': '.zip'}.get(ctype, '.bin')
            dest_dir = Path(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            target = dest_dir / re.sub(r'[^\w.\-]+', '_', name)
            h = hashlib.sha256()
            size = 0
            with open(target, 'wb') as fh:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        fh.close()
                        target.unlink(missing_ok=True)
                        res.error = 'Перевищено допустимий розмір файла — завантаження зупинено.'
                        return res
                    if size <= 4096 and re.search(rb'captcha|<html', chunk[:4096], re.I):
                        fh.close()
                        target.unlink(missing_ok=True)
                        res.error = 'Отримано сторінку перевірки (CAPTCHA/HTML) — завантаження не виконується.'
                        return res
                    h.update(chunk)
                    fh.write(chunk)
        res.ok, res.path, res.size, res.sha256 = True, str(target), size, h.hexdigest()
        return res
    except UnsafeTarget as exc:
        res.error = str(exc)
        return res
    except ConnectionError as exc:
        res.error = str(exc) + ' Без інтернету імпортуйте файл, збережений раніше.'
        return res
    except urllib.error.HTTPError as exc:
        res.error = f'Сервер відповів помилкою {exc.code}.'
        return res
    except (urllib.error.URLError, OSError, ValueError) as exc:
        res.error = f'Мережа недоступна або з’єднання перервано: {exc}. Без інтернету імпортуйте файл, збережений раніше.'
        return res
