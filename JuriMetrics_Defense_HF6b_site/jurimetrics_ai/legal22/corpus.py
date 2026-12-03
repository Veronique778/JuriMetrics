"""JuriMetrics 22.0 — єдина точка доступу до корпусу й дослідницьких функцій (для GUI, CLI і тестів).

    corpus = LegalCorpus22(profile_dir)
    corpus.import_opendata(path, cancel=…, progress=…)    # офіційний архів / CSV / JSON / XML
    corpus.attach_texts(folder_or_zip)                       # тексти, названі за ID документа
    corpus.process(cancel=…, progress=…)                     # конвеєр (факти, докази, результати, індекс)
    corpus.search.search(…) / corpus.search.similar(id)      # багаторівневий пошук і схожість (S)
    corpus.analyst.ask('Знайди справи…', owner_id=…)         # AI-аналітик
    corpus.jui(ids=…)                                         # наукове ядро
    corpus.export(ids, 'вибірка.xlsx')                        # 14 листів
"""
from __future__ import annotations

from pathlib import Path

from . import VERSION
from .assertions import AssertionEngine, default_ontology
from .schema import CorpusDB, default_path


class LegalCorpus22:
    def __init__(self, profile_dir, *, db_path=None, app_version: str = VERSION):
        self.profile_dir = Path(profile_dir)
        self.db = CorpusDB(db_path or default_path(self.profile_dir), app_version=app_version,
                           backup_dir=self.profile_dir / 'backups' / 'corpus_v22')
        self.engine = AssertionEngine(default_ontology())
        from .analyst import Analyst
        from .opendata import OpenDataImporter
        from .pipeline import Pipeline
        from .search import CorpusSearch
        self.importer = OpenDataImporter(self.db)
        self.interrupted_jobs = self.importer.mark_interrupted()
        self.pipeline = Pipeline(self.db, self.engine)
        self.search = CorpusSearch(self.db, self.engine.onto)
        self.analyst = Analyst(self)
        # D8 (09.11.2026): незавершені копії від перерваних запусків (*.partial у власній теці копій, старші за годину)
        try:
            removed = _remove_stale_partial_backups(self.db.backup_dir)
            if removed:
                self.db.migration_notes.append(f'Видалено незавершені резервні копії від перерваних запусків (*.partial): '
                                               f'{len(removed)} файл(ів), {sum(x[1] for x in removed) / 2**30:.2f} ГБ.')
        except OSError:
            pass
        # Доопрацювання 2026-11-09: тексти, прив'язані попередніми версіями всупереч реквізитам, → карантин (лише після
        # перевіреної резервної копії; якщо переносити нічого — база не змінюється).
        try:
            from jurimetrics_ai.legal23.quarantine import retro_quarantine
            self.quarantine_retro = retro_quarantine(self)
            if self.quarantine_retro.get('moved'):
                self.db.migration_notes.append(f'У карантин перенесено {self.quarantine_retro["moved"]} текст(ів), реквізити яких '
                                               f'суперечать метаданим; перед цим створено перевірену копію: '
                                               f'{self.quarantine_retro.get("backup")}')
            if self.quarantine_retro.get('failed'):
                ids = ', '.join(str(x) for x in self.quarantine_retro.get('failed_ids', [])[:10])
                self.db.migration_notes.append(f'УВАГА: {self.quarantine_retro["failed"]} текст(ів) не вдалося перенести в карантин '
                                               f'(рішення: {ids}…); їх зміни відкочено, решту перенесено. Подробиці — журнал '
                                               'карантину (дія retro_failed).')
        except Exception as exc:  # noqa: BLE001 — без копії нічого не змінюється; програма запускається далі
            self.quarantine_retro = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            self.db.migration_notes.append(f'Карантин текстів попередніх версій НЕ виконано (база не змінена): {exc}')

    # ── імпорт / обробка ──
    def import_opendata(self, path, **kw):
        res = self.importer.run(path, **kw)
        self.search.invalidate()
        self.refresh_category_map()
        return res

    def refresh_category_map(self) -> dict:
        """Зіставлення «норма → категорія ЄДРСР» з фактично завантаженого довідника (після кожного імпорту)."""
        from .diagnostics import _meta_set
        from .norms_map import map_stamp, refresh_category_map
        r = refresh_category_map(self.db)
        _meta_set(self.db, 'category_map_stamp', map_stamp(r['categories_in_dictionary']))
        # v23: універсальне зіставлення категорій з УСІМА статтями імпортованої нормативної бази
        try:
            from jurimetrics_ai.legal23.catmap import build
            r['universal'] = build(self.db)
        except Exception as exc:  # noqa: BLE001 — відсутність нормативної бази не блокує імпорт
            r['universal'] = {'error': f'{type(exc).__name__}: {exc}'}
        return r

    # ── v23: нормативна база, повні тексти, гіпотези кваліфікації ──
    def import_lawbase(self, path=None, *, kinds=('konstytutsiia', 'kodeksy', 'zakony'), only=None, progress=None, cancel=None) -> dict:
        from jurimetrics_ai.legal23 import lawbase
        if path is None:
            r = lawbase.ensure_bundled(self.db, progress=progress, cancel=cancel)
        else:
            r = lawbase.import_lawcodex_dir(self.db, path, kinds=kinds, only=only, progress=progress, cancel=cancel)
        if r.get('imported'):
            r['category_map'] = self.refresh_category_map().get('universal')
            self.search.invalidate()
        return r

    def import_fulltexts(self, path, **kw) -> dict:
        from jurimetrics_ai.legal23.fulltext import FullTextImporter
        r = FullTextImporter(self).run(path, **kw)
        self.search.invalidate()
        return r

    def qualify(self, text: str, **kw) -> dict:
        from jurimetrics_ai.legal23.qualify import hypotheses
        return hypotheses(self.db, text, **kw)

    # ── перевірка й підготовка бази (v22.1) ──
    def health(self, owner_id=None) -> dict:
        from .diagnostics import health
        return health(self, owner_id)

    def prepare(self, **kw) -> dict:
        from .diagnostics import prepare
        return prepare(self, **kw)

    def describe(self, text: str) -> dict:
        from .research import describe
        return describe(self, text)

    def research(self, **kw) -> dict:
        from .research import ResearchSearch
        return ResearchSearch(self).run(**kw)

    def attach_texts(self, path, **kw):
        from .opendata import TextAttacher
        return TextAttacher(self.db).attach(path, **kw)

    def add_documents(self, files, *, owner_id, private=True, **kw):
        from .opendata import import_documents
        return import_documents(self.db, files, owner_id=owner_id, private=private, **kw)

    def process(self, **kw):
        res = self.pipeline.run(**kw)
        self.search.invalidate()
        return res

    def migrate_legacy(self, legacy_path=None, **kw):
        from .legacy import migrate_legacy
        return migrate_legacy(self.db, legacy_path or (self.profile_dir / 'autonomous_ai.sqlite3'), **kw)

    # ── аналіз ──
    def similar(self, decision_id: int, *, owner_id: int = 0, **kw):
        from .evaluation import active_model
        return self.search.similar(decision_id, model=active_model(self.db, self.search, owner_id), **kw)

    def similar_to_text(self, text: str, *, owner_id: int = 0, k: int = 10, cross: bool = False,
                        include_synthetic: bool = False, official_only: bool = False) -> dict:
        """Схожі рішення для ОПИСУ справи (не з бази): опис аналізується тими самими модулями, що й рішення."""
        from collections import Counter

        from jurimetrics_ai.autonomous_engine.text import content_stems

        from .evaluation import active_model
        from .search import Filters, build_where
        from .similarity import CaseVec, load_vectors
        r = self.pipeline.analyze(text, meta={})
        v = CaseVec(-1, 'опис', r.get('category') or '', '', r.get('instance') or '', '', '', None, '', True, 'manual', 'manual', 'auto')
        for n in r['norms']:
            v.norms[(n['code'], n['article'], n['part'])] = n['role']
        v.states = {k_: s['status'] for k_, s in r['states'].items()}
        v.evidence = {e['evidence_type']: e['state'] for e in r['evidence']}
        v.parties = {p['role'] for p in r['parties']}
        v.reasoning = dict(Counter(content_stems(text)).most_common(120))
        f = Filters(owner_id=owner_id, text_only=True, include_synthetic=include_synthetic)
        if official_only:
            f.levels = ['official_metadata']
            f.include_synthetic = False
        notes = []
        if v.category and not cross:
            f.categories = [v.category]
            notes.append(f'вид судочинства: {v.category}')
        if v.primary and not cross:
            f.norm = f'ст. {v.primary[1]} {v.primary[0]}'.strip()
            notes.append(f'норма: {f.norm}')
        where, args = build_where(f)
        ids = [x['id'] for x in self.db.rows(f'SELECT d.id AS id FROM decisions d WHERE {where} LIMIT 1500', args)]
        model = active_model(self.db, self.search, owner_id)
        vecs = load_vectors(self.db, ids)
        res = sorted((model.compare(v, vecs[i]) for i in ids if i in vecs), key=lambda x: -x.S)[:k]
        meta = {h['id']: h for h in self.search._hits([(x.b, x.S, [], [], []) for x in res], {})}
        return {'hard_filters': notes, 'n_candidates': len(ids), 'description_profile': {
            'category': v.category, 'norms': [list(k_) for k_ in v.norms], 'states': v.states, 'evidence': v.evidence},
            'results': [{**meta.get(x.b, {}), 'sim': x.to_dict()} for x in res]}

    def jui(self, **kw):
        from .jui import analyze
        return analyze(self.db, **kw)

    def export(self, ids, path, **kw):
        from .export import export
        return export(self.db, ids, path, **kw)

    def quality(self, owner_id=None):
        from .quality import blocking_fields, overview
        return {'overview': overview(self.db, owner_id=owner_id), 'blocking': blocking_fields(self.db, owner_id=owner_id)}

    def modules(self):
        from .modes import available_modes, modules_status
        return {'modules': modules_status(self.profile_dir), 'modes': available_modes(self.profile_dir)}

    def doctor(self) -> dict:
        integ = self.db.integrity(quick=True)
        return {'version': VERSION, 'db': str(self.db.path), 'schema_ok': integ['ok'], 'counts': integ['counts'], 'fts5': self.db.fts,
                'interrupted_import_jobs': self.interrupted_jobs, 'migration_notes': self.db.migration_notes}


def _remove_stale_partial_backups(folder, *, older_than_s: float = 3600) -> list:
    """Видалити залишки ПЕРЕРВАНИХ резервних копій (ім'я *.partial або *.partial-journal/-wal/-shm) лише у власній теці
    копій бази. Свіжі файли (молодші за годину) не чіпаються: вони можуть належати копії, що створюється зараз."""
    import re
    import time
    from pathlib import Path
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out, cutoff = [], time.time() - older_than_s
    for p in folder.iterdir():
        if not p.is_file() or not re.fullmatch(r'.+_\d{8}_\d{6}_\d+\.partial(?:-journal|-wal|-shm)?', p.name):
            continue
        try:
            st = p.stat()
            if st.st_mtime < cutoff:
                p.unlink()
                out.append((p.name, st.st_size))
        except OSError:
            continue                 # Windows: файл ще відкритий іншим процесом — залишаємо
    return out
