"""Клієнт JuriCloud. Якщо сервер не налаштований або недоступний — застосунок працює з локальною базою (без підміни даних)."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from .contract import API_VERSION


class JuriCloudClient:
    def __init__(self, base_url: str = '', timeout: float = 5.0, opener=None):
        self.base = (base_url or '').rstrip('/')
        self.timeout = timeout
        self.opener = opener

    @classmethod
    def from_settings(cls, settings: dict | None):
        return cls((settings or {}).get('juricloud_url', ''))

    def _get(self, path: str, **params):
        url = self.base + path + ('?' + urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, '')}) if params else '')
        req = urllib.request.Request(url, headers={'Accept': 'application/json'})
        op = self.opener.open if self.opener else urllib.request.urlopen
        with op(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode('utf-8'))

    def ping(self) -> dict:
        if not self.base:
            return {'ok': False, 'state': 'not_configured', 'label': 'не налаштовано (працює локальна база)'}
        try:
            st = self._get('/v1/status')
            ok = str(st.get('api_version', '')).split('.')[0] == API_VERSION.split('.')[0]
            return {'ok': ok, 'state': 'connected' if ok else 'incompatible', 'label': f'підключено · v{st.get("api_version")}' if ok
                    else f'несумісна версія API {st.get("api_version")}', 'status': st}
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as e:
            return {'ok': False, 'state': 'offline', 'label': 'сервер недоступний — використовується локальна база', 'error': str(e)}

    def document(self, doc_id: str) -> dict:
        return self._get(f'/v1/documents/{urllib.parse.quote(str(doc_id))}')

    def search(self, q: str, **filters) -> dict:
        return self._get('/v1/search', q=q, **filters)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--ping', action='store_true')
    a = ap.parse_args()
    print(json.dumps(JuriCloudClient(a.url).ping(), ensure_ascii=False, indent=1, default=str))
