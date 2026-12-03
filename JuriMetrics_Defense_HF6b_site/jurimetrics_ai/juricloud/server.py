"""Сервер JuriCloud (FastAPI). Необов'язковий: застосунок працює без нього. Запуск (Windows, без Docker):

    py -3.13 -m pip install fastapi uvicorn
    py -3.13 -m jurimetrics_ai.juricloud.server --profile "%LOCALAPPDATA%\\JuriMetricsDesktop" --port 8765

За замовчуванням слухає лише 127.0.0.1. Тільки читання: синхронізація / запис через API не відкриваються (до перевірки походження
корпусу база в хмару не переноситься).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .contract import API_VERSION


def create_app(profile_dir):
    from fastapi import FastAPI, HTTPException

    from jurimetrics_ai.juridata import JuriData
    from jurimetrics_ai.jurisync import JuriSync
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    corpus = LegalCorpus22(Path(profile_dir))
    jd, js = JuriData(corpus), JuriSync(corpus)
    app = FastAPI(title='JuriCloud', version=API_VERSION)

    @app.get('/v1/status')
    def status():
        return {'api_version': API_VERSION, **jd.status()}

    @app.get('/v1/documents/{doc_id}')
    def document(doc_id: str):
        d = jd.document(doc_id)
        if d is None:
            raise HTTPException(404, 'рішення не знайдено')
        return d.to_dict()

    @app.get('/v1/documents/{doc_id}/text')
    def text(doc_id: str):
        r = jd.full_text(doc_id)
        if not r.get('ok'):
            raise HTTPException(404, r.get('reason'))
        return r

    @app.get('/v1/search')
    def search(q: str = '', court_code: str = '', date_from: str = '', date_to: str = '', justice_kind: str = '', category_code: str = '',
               limit: int = 30):
        f = {k: v for k, v in dict(court_code=court_code, date_from=date_from, date_to=date_to, justice_kind=justice_kind,
                                   category_code=category_code).items() if v}
        return jd.search(q, limit=min(limit, 200), **f)

    @app.get('/v1/sync/runs')
    def runs(limit: int = 20):
        return js.history(min(limit, 200))

    @app.get('/v1/sync/freshness')
    def freshness():
        return js.freshness()

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args()
    import uvicorn
    uvicorn.run(create_app(a.profile), host=a.host, port=a.port)


if __name__ == '__main__':
    main()
