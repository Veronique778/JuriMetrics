"""Контракт API JuriCloud (v1). Один і той самий контракт обслуговує:
* локальний сервер (FastAPI поверх SQLite через JuriData Core) — уже зараз, на Windows без Docker;
* майбутній центральний сервер (PostgreSQL + pgvector + сховище офіційних текстів) — та сама схема відповідей.

GET  /v1/status                          → JuriData.status() + версія API
GET  /v1/documents/{doc_id}              → Document (метадані, офіційне посилання, походження, контрольні суми, доступність, історія)
GET  /v1/documents/{doc_id}/text         → лише full_text_verified, інакше 404 з причиною
GET  /v1/search?q=&court_code=&date_from=&date_to=&justice_kind=&category_code=&limit=
GET  /v1/sync/runs?limit=                → журнал JuriSync
GET  /v1/sync/freshness                  → дата актуальності
"""
API_VERSION = '1.0'
ENDPOINTS = ('/v1/status', '/v1/documents/{doc_id}', '/v1/documents/{doc_id}/text', '/v1/search', '/v1/sync/runs', '/v1/sync/freshness')
