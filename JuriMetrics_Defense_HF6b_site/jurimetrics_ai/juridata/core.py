"""JuriData Core: єдиний шар доступу до даних, відокремлений від GUI та нейромереж.

Моделі отримують тексти ЛИШЕ через ``verified_texts`` / ``training_corpus`` (усередині — перевірка походження конкретного
source_document, legal24.provenance). GUI, JuriSync, JuriCloud-сервер і скрипти користуються цим самим класом.

Рівні доступності документа (``availability``):
  full_text_verified    — офіційний повний текст, походження конкретного документа підтверджено (придатний для навчання);
  full_text_unverified  — текст є, але походження не підтверджено (показується з позначкою, НЕ для навчання й метрик);
  metadata_only         — є лише офіційні метадані й посилання; повного тексту в базі немає;
  restricted            — у реєстрі status=0: загального доступу до тексту немає;
  absent_from_source    — рішення зникло з нового знімка офіційного набору.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

_CASE_RE = re.compile(r'^\s*\d{1,4}[-/]\d{1,7}[-/]\d{2,4}(?:[-/]\S+)?\s*$')


@dataclass
class Document:
    doc_id: str
    cause_num: str | None
    official_url: str | None
    source: str | None
    retrieved_at: str | None
    last_checked: str | None
    metadata_checksum: str | None
    text_sha256: str | None
    metadata_status: str            # official_metadata / manual / legacy / synthetic
    text_status: str                # verified / unverified / none
    availability: str
    court: str | None = None
    region_code: str | None = None
    adjudication_date: str | None = None
    receipt_date: str | None = None
    justice_kind: str | None = None
    judgment_code: str | None = None
    category_code: str | None = None
    history: list = field(default_factory=list)
    id: int | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def verified_texts_db(db, ids: list[int], stats: Counter | None = None) -> dict[int, str]:
    """Єдиний вхід текстів для моделей (JM-Neural, JM-FactLaw, експерименти): лише тексти з підтвердженим походженням."""
    from jurimetrics_ai.legal24.provenance import verified_texts
    return verified_texts(db, ids, stats)


class JuriData:
    def __init__(self, corpus):
        self.corpus = corpus
        self.db = corpus.db

    # ───────── тексти (єдиний вхід для моделей) ─────────
    def verified_texts(self, ids: list[int], stats: Counter | None = None) -> dict[int, str]:
        from jurimetrics_ai.legal24.provenance import verified_texts
        return verified_texts(self.db, ids, stats)

    def full_text(self, doc_id: str) -> dict:
        """Повний текст лише з позначкою статусу. Неперевірений текст не видається як офіційний."""
        d = self.document(doc_id)
        if d is None:
            return {'ok': False, 'reason': 'рішення з таким ID у базі немає'}
        if d.availability != 'full_text_verified':
            return {'ok': False, 'availability': d.availability, 'reason': {
                'metadata_only': 'у базі лише офіційні метадані; повного тексту немає',
                'restricted': 'у реєстрі обмежено доступ до тексту (status=0)',
                'absent_from_source': 'рішення відсутнє в останньому офіційному знімку',
                'full_text_unverified': 'текст є, але його походження не підтверджено — не використовується як офіційний',
            }.get(d.availability, d.availability), 'official_url': d.official_url}
        t = self.verified_texts([d.id])
        return {'ok': True, 'text': t.get(d.id), 'sha256': d.text_sha256, 'official_url': d.official_url}

    # ───────── документ ─────────
    def _availability(self, r, verified: bool) -> tuple[str, str]:
        if r['reg_status'] == 'absent_from_source':
            return 'absent_from_source', 'verified' if verified else ('unverified' if r['has_text'] else 'none')
        if verified:
            return 'full_text_verified', 'verified'
        if r['has_text']:
            return 'full_text_unverified', 'unverified'
        if r['reg_status'] == 'removed':
            return 'restricted', 'none'
        return 'metadata_only', 'none'

    def document(self, doc_id: str) -> Document | None:
        from jurimetrics_ai.legal22.opendata import review_url
        rows = self.db.rows(
            "SELECT d.*, c.name AS court_name, c.region_code, j.source_path AS job_path, j.finished_at AS job_finished "
            "FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN import_jobs j ON j.id=d.import_job_id WHERE d.doc_id=? "
            "ORDER BY d.owner_id IS NOT NULL LIMIT 1", (str(doc_id),))
        if not rows:
            return None
        r = rows[0]
        verified = bool(self.verified_texts([r['id']]))
        avail, tstat = self._availability(r, verified)
        last = self.db.scalar('SELECT max(checked_at) FROM text_link_checks WHERE decision_id=?', (r['id'],)) \
            if self._has('text_link_checks') else None
        hist = [{'version': h['version'], 'replaced_at': h['replaced_at'], 'reason': h['reason'], 'row_checksum': h['row_checksum']}
                for h in self.db.rows('SELECT version, replaced_at, reason, row_checksum FROM decision_versions WHERE decision_id=? '
                                      'ORDER BY version', (r['id'],))]
        return Document(
            id=r['id'], doc_id=r['doc_id'], cause_num=r['cause_num'], official_url=review_url(r['doc_id'], r['data_level']),
            source=r['job_path'] or r.get('doc_url'), retrieved_at=r.get('imported_at') or r['job_finished'],
            last_checked=last or r.get('updated_at'), metadata_checksum=r.get('row_checksum'), text_sha256=r.get('text_sha256'),
            metadata_status=r['data_level'], text_status=tstat, availability=avail, court=r['court_name'],
            region_code=r['region_code'], adjudication_date=r['adjudication_date'], receipt_date=r['receipt_date'],
            justice_kind=r['justice_kind_code'], judgment_code=r['judgment_code'], category_code=r['category_code'], history=hist)

    def _has(self, table) -> bool:
        return bool(self.db.scalar("SELECT count(*) FROM sqlite_master WHERE name=?", (table,)))

    # ───────── пошук ─────────
    def _docs(self, where: str, args, limit: int, order: str = 'd.adjudication_date DESC') -> list[dict]:
        rows = self.db.rows(f"SELECT d.doc_id FROM decisions d LEFT JOIN courts c ON c.id=d.court_id WHERE {where} "
                            f"AND d.data_level='official_metadata' AND d.owner_id IS NULL ORDER BY {order} LIMIT ?", (*args, limit))
        return [self.document(r['doc_id']).to_dict() for r in rows]

    def by_case_number(self, cause_num: str, limit: int = 50) -> list[dict]:
        return self._docs('d.cause_num=?', (cause_num.strip(),), limit)

    def by_doc_id(self, doc_id: str) -> list[dict]:
        d = self.document(doc_id)
        return [d.to_dict()] if d and d.metadata_status == 'official_metadata' else []

    def by_norm(self, act: str, article: str, part: str = '', limit: int = 50) -> dict:
        """Кодекс / стаття / частина. Рішення з текстом — за посиланням у тексті; без тексту — потенційні за офіційною категорією."""
        from jurimetrics_ai.legal23.analyst23 import decisions_for_ref
        from jurimetrics_ai.legal23.lawbase import ABBR_TO_NREG
        nreg = ABBR_TO_NREG.get(act, act)
        r = decisions_for_ref(self.db, nreg, article, part)
        ids = (r.get('text_ids') or [])[:limit]
        docs = [self.document(x['doc_id']).to_dict() for x in
                self.db.rows(f"SELECT doc_id FROM decisions WHERE id IN ({','.join('?' * len(ids))})", ids)] if ids else []
        return {'confirmed_by_text': docs, 'n_text': r.get('text_confirmed'), 'n_potential_by_category': r.get('metadata_potential'),
                'potential_note': 'потенційні — лише за офіційною категорією справи, без тексту; не є підтвердженням застосування статті'}

    def filtered(self, *, court_code: str = '', region_code: str = '', date_from: str = '', date_to: str = '', justice_kind: str = '',
                 category_code: str = '', judgment_code: str = '', limit: int = 50) -> dict:
        w, a = ['1=1'], []
        for col, v in (('d.court_code', court_code), ('c.region_code', region_code), ('d.justice_kind_code', justice_kind),
                       ('d.category_code', category_code), ('d.judgment_code', judgment_code)):
            if v:
                w.append(f'{col}=?')
                a.append(str(v))
        if date_from:
            w.append('d.adjudication_date>=?')
            a.append(date_from)
        if date_to:
            w.append('d.adjudication_date<=?')
            a.append(date_to)
        where = ' AND '.join(w)
        total = self.db.scalar(f"SELECT count(*) FROM decisions d LEFT JOIN courts c ON c.id=d.court_id WHERE {where} "
                               f"AND d.data_level='official_metadata' AND d.owner_id IS NULL", a)
        return {'total': total, 'items': self._docs(where, a, limit)}

    def fulltext(self, text: str, limit: int = 50) -> dict:
        """BM25 (SQLite FTS5) лише по документах з текстом; кожен результат позначено рівнем доступності."""
        from jurimetrics_ai.legal22.search import Filters
        r = self.corpus.search.search(text=text, filters=Filters(), limit=limit)
        items = []
        for h in r.get('hits') or r.get('results') or []:
            did = h.get('doc_id') or self.db.scalar('SELECT doc_id FROM decisions WHERE id=?', (h.get('id'),))
            d = self.document(did) if did else None
            if d:
                items.append(dict(d.to_dict(), bm25=h.get('bm25') or h.get('score')))
        return {'items': items, 'n_with_text': self.db.scalar("SELECT count(*) FROM decisions WHERE has_text=1 AND data_level='official_metadata'"),
                'note': None if items else 'повнотекстових збігів немає (або в базі немає повних текстів)'}

    def search(self, query: str, *, limit: int = 30, **filters) -> dict:
        """Гібридний пошук: номер справи / ID рішення / явна стаття / BM25 + фільтри; злиття рангів (RRF, k=60)."""
        q = (query or '').strip()
        lists: dict[str, list[str]] = {}
        if re.fullmatch(r'\d{5,12}', q):
            lists['doc_id'] = [d['doc_id'] for d in self.by_doc_id(q)]
        if _CASE_RE.match(q):
            lists['case'] = [d['doc_id'] for d in self.by_case_number(q, limit)]
        from jurimetrics_ai.legal24.semantic import explicit_refs
        for e in explicit_refs(q):
            if e.get('act'):
                lists.setdefault('norm', []).extend(d['doc_id'] for d in self.by_norm(e['act'], e['article'], e['part'], limit)['confirmed_by_text'])
        if not lists and q:
            lists['bm25'] = [d['doc_id'] for d in self.fulltext(q, limit)['items']]
        if filters:
            allowed = {d['doc_id'] for d in self.filtered(limit=100000, **filters)['items']}
            lists = {k: [x for x in v if x in allowed] for k, v in lists.items()}
            if not q:
                lists['filter'] = list(allowed)[:limit]
        score: Counter = Counter()
        for _src, ids in lists.items():
            for rank, did in enumerate(dict.fromkeys(ids), start=1):
                score[did] += 1.0 / (60 + rank)
        out = [dict(self.document(did).to_dict(), score=round(s, 6), sources=[k for k, v in lists.items() if did in v])
               for did, s in score.most_common(limit)]
        return {'query': q, 'items': out, 'sources_used': list(lists), 'n': len(out)}

    # ───────── навчальні вибірки ─────────
    def training_corpus_report(self) -> dict:
        """Скільки документів придатні для JM-Neural / JM-FactLaw і чому інші виключено (з причинами й числами)."""
        from jurimetrics_ai.legal24.provenance import audit_counts, where_clause
        w = where_clause(self.db)
        base = "FROM source_documents s JOIN decisions d ON d.id=s.decision_id"
        verified = self.db.scalar(f"SELECT count(DISTINCT d.id) {base} WHERE {w}") or 0
        neural = self.db.scalar(f"SELECT count(DISTINCT d.id) {base} WHERE {w} AND d.category_code IS NOT NULL AND d.category_code!='' "
                                f"AND d.judgment_code IN ('1','2','3')") or 0
        reasons = {
            'metadata_only_no_text': self.db.scalar("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND coalesce(has_text,0)=0") or 0,
            'restricted_status0': self.db.scalar("SELECT count(*) FROM decisions WHERE reg_status='removed'") or 0,
            'not_official_metadata': self.db.scalar("SELECT count(*) FROM decisions WHERE data_level!='official_metadata'") or 0,
            'user_owned': self.db.scalar('SELECT count(*) FROM decisions WHERE owner_id IS NOT NULL') or 0,
            'procedural_rulings_excluded_for_neural': self.db.scalar(
                f"SELECT count(DISTINCT d.id) {base} WHERE {w} AND d.judgment_code NOT IN ('1','2','3')") or 0,
        }
        reasons.update({f'text_{k}': v for k, v in audit_counts(self.db).items() if k in ('hash_mismatch',)})
        return {'verified_full_texts': verified, 'neural_candidates': neural,
                'factlaw_candidates_note': 'для JM-FactLaw додатково потрібна стаття з резолютивної частини (обвинувальний вирок / '
                                           'постанова про притягнення) — точне число дає перевірка датасету FactLaw',
                'excluded': reasons, 'neural_min_docs': 500, 'factlaw_min_docs': 500}

    # ───────── стан бази ─────────
    def status(self) -> dict:
        q = self.db.scalar
        st = {
            'decisions': q('SELECT count(*) FROM decisions'),
            'official_metadata': q("SELECT count(*) FROM decisions WHERE data_level='official_metadata'"),
            'with_text': q('SELECT count(*) FROM decisions WHERE has_text=1'),
            'synthetic': q("SELECT count(*) FROM decisions WHERE data_level='synthetic'"),
            'restricted': q("SELECT count(*) FROM decisions WHERE reg_status='removed'"),
            'absent_from_source': q("SELECT count(*) FROM decisions WHERE reg_status='absent_from_source'"),
            'snapshot_max_receipt_date': q("SELECT max(receipt_date) FROM decisions WHERE data_level='official_metadata'"),
            'import_errors': q('SELECT count(*) FROM import_errors') if self._has('import_errors') else 0,
        }
        st['verified_full_texts'] = self.training_corpus_report()['verified_full_texts']
        if self._has('sync_runs'):
            last = self.db.rows("SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1")
            st['last_sync'] = last[0] if last else None
        return st
