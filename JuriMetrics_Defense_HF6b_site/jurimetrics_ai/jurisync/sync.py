"""JuriSync: оркестрація офіційної синхронізації поверх наявних, уже перевірених компонентів.

Не дублює код, що вже є: завантаження з докачуванням (legal22.fetch.download_archive, HTTP Range), перевірка походження
(legal22.provenance), потоковий транзакційний імпорт з відновленням, дедуплікацією, контрольними сумами рядків, історією версій
і статусом «вилучено» (legal22.opendata.OpenDataImporter). JuriSync додає:

* реєстр джерел і журнал синхронізацій (таблиці sync_sources, sync_runs — лише додавання, наявні таблиці не змінюються);
* визначення, чи змінився віддалений набір (HEAD: Content-Length / ETag / Last-Modified), без вигаданих API;
* перевірку формату архіву (обов'язкові файли й колонки офіційного набору) до імпорту;
* «прийняття» офіційного архіву, перенесеного з іншого комп'ютера: лише якщо SHA-256 і розмір збігаються з маніфестом
  початкового завантаження, а URL маніфесту — ресурс офіційного набору;
* виявлення рішень, що зникли з нового знімка того самого річного набору (позначка, а не видалення);
* стан актуальності: дата останньої успішної синхронізації — показується, коли мережі немає (демо-бази як запасного варіанта немає).
"""
from __future__ import annotations

import csv
import io
import json
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

REQUIRED_MEMBERS = ('documents.csv', 'courts.csv', 'justice_kinds.csv', 'judgment_forms.csv', 'cause_categories.csv')
REQUIRED_COLUMNS = ('doc_id', 'court_code', 'judgment_code', 'justice_kind', 'category_code', 'cause_num', 'adjudication_date',
                    'receipt_date', 'doc_url', 'status')

SCHEMA = """
CREATE TABLE IF NOT EXISTS sync_sources(
  id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, title TEXT, dataset_year INTEGER, kind TEXT DEFAULT 'edrsr_open_data',
  added_at TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS sync_runs(
  id INTEGER PRIMARY KEY, source_id INTEGER, started_at TEXT, finished_at TEXT, status TEXT, mode TEXT, url TEXT,
  remote_size INTEGER, remote_etag TEXT, remote_last_modified TEXT, archive_path TEXT, archive_sha256 TEXT, archive_size INTEGER,
  import_job_id INTEGER, rows_done INTEGER, inserted INTEGER, updated INTEGER, duplicates INTEGER, removed INTEGER,
  absent_marked INTEGER, errors INTEGER, seconds REAL, message TEXT, details TEXT);
CREATE INDEX IF NOT EXISTS ix_sync_runs_status ON sync_runs(status, finished_at);
"""


@dataclass
class SyncResult:
    status: str = 'pending'              # up_to_date | imported | offline | failed | rejected | cancelled
    message: str = ''
    run_id: int | None = None
    url: str = ''
    archive_path: str = ''
    archive_sha256: str = ''
    remote: dict = field(default_factory=dict)
    format_check: dict = field(default_factory=dict)
    import_result: dict = field(default_factory=dict)
    absent_marked: int = 0
    seconds: float = 0.0

    def to_dict(self):
        return asdict(self)


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def check_archive_format(path) -> dict:
    """Офіційний формат: zip з обов'язковими файлами; documents.csv — TAB, обов'язкові колонки. Читає лише заголовок."""
    p = Path(path)
    out = {'ok': False, 'path': str(p), 'problems': []}
    try:
        with zipfile.ZipFile(p) as z:
            names = set(z.namelist())
            miss = [m for m in REQUIRED_MEMBERS if m not in names]
            if miss:
                out['problems'].append(f'немає файлів: {", ".join(miss)}')
            if 'documents.csv' in names:
                with z.open('documents.csv') as fh:
                    head = io.TextIOWrapper(fh, encoding='utf-8', newline='').readline()
                cols = next(csv.reader([head], delimiter='\t'))
                out['columns'] = cols
                missc = [c for c in REQUIRED_COLUMNS if c not in cols]
                if missc:
                    out['problems'].append(f'немає колонок: {", ".join(missc)}')
                out['documents_csv_bytes'] = z.getinfo('documents.csv').file_size
    except (zipfile.BadZipFile, OSError, StopIteration, UnicodeDecodeError) as e:
        out['problems'].append(f'архів пошкоджений або не zip: {e}')
    out['ok'] = not out['problems']
    return out


def adopt_transferred_archive(archive, original_manifest) -> dict:
    """Офіційний архів, перенесений з іншого комп'ютера (USB, мережа). Приймається, ЛИШЕ якщо початковий маніфест завантаження
    має офіційний URL набору, а SHA-256 і розмір збігаються побайтово. Пишеться новий маніфест із посиланням на початковий."""
    from jurimetrics_ai.legal22.provenance import file_sha256, is_official_archive_url
    a = Path(archive)
    m = json.loads(Path(original_manifest).read_text(encoding='utf-8'))
    reasons = []
    if not is_official_archive_url(m.get('url', '')):
        reasons.append('URL маніфесту не є ресурсом офіційного набору ЄДРСР')
    if a.stat().st_size != int(m.get('size', -1)):
        reasons.append('розмір не збігається з маніфестом')
    sha = file_sha256(a)
    if sha != m.get('sha256'):
        reasons.append('SHA-256 не збігається з маніфестом')
    if reasons:
        return {'ok': False, 'reasons': reasons, 'sha256': sha}
    new = dict(m, path=str(a.resolve()), transferred_from=m.get('path'), adopted_at=_now(),
               note=(m.get('note', '') + ' | перенесено: SHA-256 перевірено побайтово').strip(' |'))
    a.with_name(a.name + '.provenance.json').write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding='utf-8')
    return {'ok': True, 'sha256': sha, 'url': m['url']}


class JuriSync:
    def __init__(self, corpus, *, opener=None):
        self.corpus = corpus
        self.db = corpus.db
        self.opener = opener
        with self.db.write() as c:
            for stmt in (x.strip() for x in SCHEMA.split(';')):
                if stmt:
                    c.execute(stmt)          # executescript завершує транзакцію самовільно — тут не можна

    # ---------- журнал ----------
    def _start(self, mode, url='', path=''):
        with self.db.write() as c:
            sid = None
            if url:
                c.execute('INSERT OR IGNORE INTO sync_sources(url, added_at) VALUES(?,?)', (url, _now()))
                sid = c.execute('SELECT id FROM sync_sources WHERE url=?', (url,)).fetchone()[0]
            return c.execute('INSERT INTO sync_runs(source_id, started_at, status, mode, url, archive_path) VALUES(?,?,?,?,?,?)',
                             (sid, _now(), 'running', mode, url, str(path))).lastrowid

    def _finish(self, rid, res: SyncResult, t0):
        res.seconds = round(time.time() - t0, 1)
        ir = res.import_result or {}
        with self.db.write() as c:
            c.execute('UPDATE sync_runs SET finished_at=?, status=?, remote_size=?, remote_etag=?, remote_last_modified=?, '
                      'archive_path=?, archive_sha256=?, import_job_id=?, rows_done=?, inserted=?, updated=?, duplicates=?, '
                      'removed=?, absent_marked=?, errors=?, seconds=?, message=?, details=? WHERE id=?',
                      (_now(), res.status, res.remote.get('size'), res.remote.get('etag'), res.remote.get('last_modified'),
                       res.archive_path, res.archive_sha256, ir.get('job_id'), ir.get('rows_done'), ir.get('inserted'),
                       ir.get('updated'), ir.get('duplicates'), ir.get('removed'), res.absent_marked, ir.get('errors'), res.seconds,
                       res.message[:2000], json.dumps({'format': res.format_check}, ensure_ascii=False)[:20000], rid))
        res.run_id = rid
        return res

    def history(self, limit=20) -> list[dict]:
        return self.db.rows('SELECT * FROM sync_runs ORDER BY id DESC LIMIT ?', (limit,))

    def freshness(self) -> dict:
        """Дата актуальності локальної бази = остання успішна синхронізація / імпорт офіційного набору."""
        last = self.db.rows("SELECT finished_at, url, archive_sha256, status FROM sync_runs WHERE status IN ('imported','up_to_date') "
                            "ORDER BY finished_at DESC LIMIT 1")
        job = self.db.rows("SELECT finished_at, source_path, source_sha256 FROM import_jobs WHERE status='done' "
                           "ORDER BY finished_at DESC LIMIT 1") if self._has('import_jobs') else []
        return {'last_sync': last[0] if last else None, 'last_official_import': job[0] if job else None,
                'as_of': (last[0]['finished_at'] if last else (job[0]['finished_at'] if job else None))}

    def _has(self, table) -> bool:
        return bool(self.db.scalar("SELECT count(*) FROM sqlite_master WHERE name=?", (table,)))

    # ---------- мережа ----------
    def check_remote(self, url: str, timeout: float = 30) -> dict:
        """HEAD-запит через legal22.fetch (єдиний дозволений модуль мережевого доступу до офіційних наборів)."""
        from jurimetrics_ai.legal22.fetch import head_archive
        return head_archive(url, opener=self.opener, timeout=timeout)

    def _unchanged(self, url, remote) -> bool:
        last = self.db.rows("SELECT remote_size, remote_etag, remote_last_modified FROM sync_runs WHERE url=? AND status IN "
                            "('imported','up_to_date') ORDER BY id DESC LIMIT 1", (url,))
        if not last or not remote.get('ok'):
            return False
        l0 = last[0]
        same_size = remote.get('size') and l0['remote_size'] == remote.get('size')
        same_tag = (remote.get('etag') and l0['remote_etag'] == remote.get('etag')) or \
                   (remote.get('last_modified') and l0['remote_last_modified'] == remote.get('last_modified'))
        return bool(same_size and same_tag)

    # ---------- синхронізація ----------
    def sync(self, *, url: str = '', archive: str | Path = '', dest_dir=None, filters: dict | None = None, mark_absent: bool = False,
             dataset_year: int | None = None, cancel=None, progress=None, force: bool = False) -> SyncResult:
        """url — завантажити/оновити офіційний набір; archive — ручний імпорт офіційного архіву з маніфестом походження."""
        t0 = time.time()
        res = SyncResult(url=url)
        rid = self._start('download' if url else 'manual', url, archive)
        try:
            path = Path(archive) if archive else None
            if url:
                res.remote = self.check_remote(url)
                if not res.remote.get('ok'):
                    res.status = 'offline' if res.remote.get('offline') else 'failed'
                    fr = self.freshness()
                    res.message = (f'{res.remote.get("error")}. Працюємо з останньою перевіреною локальною базою'
                                   + (f' (актуальна на {fr["as_of"]}).' if fr['as_of'] else ' (офіційних імпортів ще не було).'))
                    return self._finish(rid, res, t0)
                if not force and self._unchanged(url, res.remote):
                    res.status, res.message = 'up_to_date', 'Набір на сервері не змінився з останньої синхронізації.'
                    return self._finish(rid, res, t0)
                from jurimetrics_ai.legal22.fetch import download_archive
                dl = download_archive(url, dest_dir or (Path(self.corpus.profile_dir) / 'downloads' / 'edrsr'), opener=self.opener,
                                      progress=progress, cancel=cancel)
                if not dl.get('ok'):
                    res.status, res.message = 'failed', dl.get('error', 'завантаження не вдалося')
                    return self._finish(rid, res, t0)
                path = Path(dl['path'])
            if path is None or not path.is_file():
                res.status, res.message = 'failed', 'архів не задано або не знайдено'
                return self._finish(rid, res, t0)
            res.archive_path = str(path)
            res.format_check = check_archive_format(path)
            if not res.format_check['ok']:
                res.status, res.message = 'rejected', 'Формат не відповідає офіційному набору: ' + '; '.join(res.format_check['problems'])
                return self._finish(rid, res, t0)
            from jurimetrics_ai.legal22.provenance import check_download_provenance
            ev = check_download_provenance(path, source_url=url)
            res.archive_sha256 = ev.get('sha256', '')
            if not ev['verified']:
                res.status, res.message = 'rejected', ('Походження архіву не підтверджено (' + ev.get('reason', '') +
                                                       '). Офіційний статус не присвоюється; імпорт не виконано.')
                return self._finish(rid, res, t0)
            from jurimetrics_ai.legal22.opendata import OpenDataImporter
            imp = OpenDataImporter(self.db)
            resume = next((j['id'] for j in imp.resumable_jobs() if j['source_sha256'] == ev['sha256']), None)
            r = imp.run(path, resume_job=resume, cancel=cancel, progress=progress, data_level='official_metadata',
                        source_url=ev.get('url') or url, filters=filters)
            res.import_result = r.to_dict() if hasattr(r, 'to_dict') else dict(r.__dict__)
            if res.import_result.get('status') not in (None, 'done'):
                res.status, res.message = 'cancelled' if res.import_result.get('status') == 'cancelled' else 'failed', \
                    res.import_result.get('error') or 'імпорт не завершено; його можна продовжити'
                return self._finish(rid, res, t0)
            if mark_absent and dataset_year:
                res.absent_marked = self.mark_absent(path, dataset_year, filters=filters)
            res.status = 'imported'
            ir = res.import_result
            res.message = (f'Імпортовано офіційний набір: рядків {ir.get("rows_done")}, нових {ir.get("inserted")}, змінених '
                           f'{ir.get("updated")}, без змін {ir.get("duplicates")}, вилучених у реєстрі {ir.get("removed")}.')
            return self._finish(rid, res, t0)
        except Exception as e:  # noqa: BLE001 — журнал фіксує будь-яку помилку; часткова робота відновлюється з import_jobs
            res.status, res.message = 'failed', f'{type(e).__name__}: {e}'
            return self._finish(rid, res, t0)

    def mark_absent(self, archive, dataset_year: int, *, filters: dict | None = None, batch: int = 50000) -> int:
        """Рішення року dataset_year (за датою надходження), що були в базі як офіційні, але відсутні в новому повному знімку,
        позначаються reg_status='absent_from_source' (дані не видаляються). Потоково, через тимчасову таблицю (обмежена RAM)."""
        jk = set(str(x) for x in (filters or {}).get('justice_kinds') or [])
        with self.db.write() as c:
            c.execute('CREATE TEMP TABLE IF NOT EXISTS _snap(doc_id TEXT PRIMARY KEY)')
            c.execute('DELETE FROM _snap')
            with zipfile.ZipFile(archive) as z, z.open('documents.csv') as fh:
                rd = csv.reader(io.TextIOWrapper(fh, encoding='utf-8', newline=''), delimiter='\t')
                hdr = next(rd)
                i_id, i_jk = hdr.index('doc_id'), hdr.index('justice_kind')
                buf = []
                for row in rd:
                    if len(row) != len(hdr) or (jk and row[i_jk] not in jk):
                        continue
                    buf.append((row[i_id],))
                    if len(buf) >= batch:
                        c.executemany('INSERT OR IGNORE INTO _snap VALUES(?)', buf)
                        buf.clear()
                if buf:
                    c.executemany('INSERT OR IGNORE INTO _snap VALUES(?)', buf)
            cond = f" AND justice_kind_code IN ({','.join('?' * len(jk))})" if jk else ''
            n = c.execute(f"UPDATE decisions SET reg_status='absent_from_source' WHERE data_level='official_metadata' AND owner_id IS NULL "
                          f"AND substr(receipt_date,1,4)=? AND coalesce(reg_status,'active')!='absent_from_source' "
                          f"AND doc_id NOT IN (SELECT doc_id FROM _snap){cond}", (str(dataset_year), *sorted(jk))).rowcount
            c.execute('DROP TABLE _snap')
        return n
