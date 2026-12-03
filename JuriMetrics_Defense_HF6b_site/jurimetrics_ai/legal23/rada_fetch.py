"""JuriMetrics 23.0 — конектор порталу відкритих даних Верховної Ради (data.rada.gov.ua).

Мережа — ЛИШЕ за явною дією користувача («Завантажити акт з data.rada…»), за правилами порталу: User-Agent «OpenData»,
пауза 5–7 с між запитами, не більше 200 МБ на добу, без переспрямувань (переспрямування на zakon.rada.gov.ua, закритий
для роботів, = відмова), зупинка на першій відмові. Сайт zakon.rada.gov.ua програма не опитує.
"""
from __future__ import annotations

import random
import time

from .lawbase import RADA_TXT, REGISTRY_TITLES, import_act_text, now


class RadaOpenData:
    """Клієнт відкритих даних ВР з дотриманням опублікованих правил анонімного доступу."""
    HOST = 'data.rada.gov.ua'
    DAILY_LIMIT = 190 * 1024 * 1024
    MAX_TEXT_BYTES = 60 * 1024 * 1024

    def __init__(self, db, *, opener=None, sleep=time.sleep, delay=(5.0, 7.0), rng=None):
        import random
        import urllib.request
        self.db = db
        self.sleep = sleep
        self.delay = delay
        self.rng = rng or random.Random()

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):     # переадресація = відмова сервера (на zakon.rada, закритий для роботів)
                return None
        self.opener = opener or urllib.request.build_opener(NoRedirect())

    def _budget(self, add: int = 0) -> int:
        day = time.strftime('%Y-%m-%d')
        key = f'rada_bytes_{day}'
        v = int(self.db.scalar('SELECT value FROM schema_meta WHERE key=?', (key,)) or 0) + add
        if add:
            with self.db.write() as c:
                c.execute('INSERT OR REPLACE INTO schema_meta(key, value) VALUES(?,?)', (key, str(v)))
        return v

    def fetch_text(self, nreg: str) -> tuple[bytes, str]:
        import urllib.error
        import urllib.parse
        import urllib.request
        remaining = self.DAILY_LIMIT - self._budget()
        if remaining <= 0:
            raise RuntimeError('Досягнуто денного ліміту анонімного доступу до відкритих даних ВР (~200 МБ/добу). Продовжте завтра.')
        url = RADA_TXT.format(nreg=urllib.parse.quote(nreg, safe='/'))
        req = urllib.request.Request(url, headers={'User-Agent': 'OpenData', 'X-Client': 'JuriMetrics/23.0 (MAN research; user-initiated)'})
        try:
            with self.opener.open(req, timeout=180) as r:
                status = getattr(r, 'status', 200)
                if status in (301, 302, 303, 307, 308):
                    raise PermissionError('Сервер переадресував запит (відмова в автоматичному доступі) — повтори не виконуються.')
                # Read one extra byte to DETECT truncation, never silently
                # import an incomplete legislative text as an official act.
                read_limit = min(self.MAX_TEXT_BYTES, remaining)
                body = r.read(read_limit + 1)
                if len(body) > read_limit:
                    raise RuntimeError('Відповідь перевищує допустимий розмір або залишок денного ліміту; '
                                       'неповний текст НЕ імпортовано.')
                ctype = (r.headers.get('Content-Type') or '').lower()
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                raise PermissionError('Сервер переадресував запит (відмова в автоматичному доступі) — повтори не виконуються.') from exc
            raise
        if b'<html' in body[:400].lower() or 'html' in ctype:
            raise PermissionError('Замість тексту отримано HTML-сторінку — можливо, доступ обмежено. Завантаження зупинено.')
        self._budget(len(body))
        return body, url

    def fetch_and_import(self, nregs: list[str], *, progress=None, cancel=None) -> dict:
        out = {'imported': [], 'unchanged': [], 'errors': [], 'stopped': ''}
        for i, nreg in enumerate(nregs):
            if cancel and cancel():
                out['stopped'] = 'скасовано користувачем'
                break
            if i:
                self.sleep(self.rng.uniform(*self.delay))
            try:
                body, url = self.fetch_text(nreg)
                text = body.decode('utf-8', errors='replace') if body[:3] != b'\xef\xbb\xbf' else body[3:].decode('utf-8', 'replace')
                if text.count('�') > 50:
                    text = body.decode('cp1251', errors='replace')
                r = import_act_text(self.db, text, nreg=nreg, source='rada_open_data', source_url=url, retrieved_at=now(),
                                    expected_title=REGISTRY_TITLES.get(nreg))
                out['imported' if r['status'] == 'imported' else 'unchanged'].append(nreg)
            except (PermissionError, RuntimeError) as exc:
                out['errors'].append({'nreg': nreg, 'error': str(exc)})
                out['stopped'] = str(exc)
                break                                    # відмова або ліміт — далі не продовжуємо
            except Exception as exc:  # noqa: BLE001
                out['errors'].append({'nreg': nreg, 'error': f'{type(exc).__name__}: {exc}'})
                out['stopped'] = 'помилка мережі — повтори не виконуються автоматично'
                break
            if progress:
                progress({'stage': 'rada', 'done': i + 1, 'total': len(nregs)})
        return out
