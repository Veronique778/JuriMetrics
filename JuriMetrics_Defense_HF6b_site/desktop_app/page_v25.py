"""V25 Phase 1 — Data Center: реальний стан даних, аудит, синхронізація з офіційним набором, індексація.

Усі показники — з JuriData Core / JuriSync; кожна кнопка виконує справжню операцію у фоновому потоці (GUI не блокується).
Якщо показника немає — «Немає даних». Демо-бази як запасного варіанта немає.
"""
from __future__ import annotations

import json
from pathlib import Path
from tkinter import filedialog

from . import ui_kit as K
from .ui_kit import GREEN, INK, MUTED, ORANGE, RED

NO_DATA = 'Немає даних'


def _n(v):
    return NO_DATA if v is None else (f'{v:,}'.replace(',', ' ') if isinstance(v, int) else str(v))


class V25PagesMixin:
    def draw_datacenter25(self):
        self.heading('Data Center',
                     'Стан локальної бази, офіційних джерел і синхронізації. Офіційні метадані й підтверджені повні тексти рахуються '
                     'окремо: метадані не замінюють тексти. Усі дії виконуються у фоні.')
        self._dc_cards = {}
        grid = self.tk.Frame(self.content, bg=self.content.cget('bg'))
        grid.pack(fill='x', pady=(4, 8))
        cards = [('db', 'Локальна база'), ('meta', 'Офіційні метадані'), ('texts', 'Підтверджені повні тексти'),
                 ('train', 'Придатні для навчання (JM-Neural)'), ('sync', 'Остання синхронізація'), ('asof', 'Актуальність даних'),
                 ('errors', 'Помилки імпорту'), ('server', 'Сервер JuriCloud'), ('net', 'Офіційні джерела')]
        for i, (key, title) in enumerate(cards):
            f = self.tk.Frame(grid, bg=K.SURFACE, padx=12, pady=8)
            f.grid(row=i // 3, column=i % 3, sticky='nsew', padx=4, pady=4)
            grid.columnconfigure(i % 3, weight=1)
            self.lbl(f, title, size=8, fg=MUTED).pack(anchor='w')
            v = self.lbl(f, '…', size=13, fg=INK)
            v.pack(anchor='w')
            self._dc_cards[key] = v
        r = self._v23_row()
        self.btn(r, 'Оновити показники', self._dc_refresh, primary=True).pack(side='left')
        self.btn(r, 'Аудит бази (read-only)', self._dc_audit, small=True).pack(side='left', padx=6)
        self.btn(r, 'Перевірити джерела', self._dc_sources, small=True).pack(side='left', padx=6)
        self.btn(r, 'Синхронізувати з офіційним набором…', self._dc_sync, small=True).pack(side='left', padx=6)
        self.btn(r, 'Індексувати тексти', self._dc_index, small=True).pack(side='left', padx=6)
        self._dc_prog = self.lbl(self.content, '', size=9, fg=MUTED, wraplength=1000, justify='left')
        self._dc_prog.pack(anchor='w', pady=(6, 2))
        self._dc_out = self._txt22(self.content, height=12)
        self.lbl(self.content, 'Журнал синхронізацій', size=9, fg=MUTED).pack(anchor='w', pady=(8, 2))
        self._dc_tv = K.tree(self.content, [('id', '№', 50), ('start', 'Початок', 150), ('status', 'Статус', 100), ('mode', 'Режим', 80),
                                            ('rows', 'Рядків', 90), ('new', 'Нових', 80), ('upd', 'Змінено', 80), ('same', 'Без змін', 90),
                                            ('rem', 'Вилучено', 80), ('abs', 'Зникли', 70), ('msg', 'Повідомлення', 380)], height=6)
        self._dc_refresh()

    def _dc_set(self, key, text, color=INK):
        try:
            self._dc_cards[key].configure(text=text, fg=color)
        except Exception:  # noqa: BLE001 — сторінку закрито
            pass

    def _dc_refresh(self):
        corpus = self.corpus22

        def job(_c=None):
            from jurimetrics_ai.juridata import JuriData
            from jurimetrics_ai.jurisync import JuriSync
            jd = JuriData(corpus)
            js = JuriSync(corpus)
            st = jd.status()
            st['training'] = jd.training_corpus_report()
            st['freshness'] = js.freshness()
            st['history'] = js.history(20)
            st['quick_check'] = corpus.db.scalar('PRAGMA quick_check')
            # Застосунок не звертається до мережі поза дозволеним модулем legal22/fetch.py: сервер JuriCloud у Phase 1 лише
            # налаштовується (перевірка з'єднання — `python -m jurimetrics_ai.juricloud.client --ping`).
            url = (getattr(self, 'settings', {}) or {}).get('juricloud_url', '')
            st['server'] = ({'ok': False, 'state': 'configured', 'label': f'налаштовано: {url} (з\'єднання з застосунку не перевіряється)'}
                            if url else {'ok': False, 'state': 'not_configured', 'label': 'не налаштовано (працює локальна база)'})
            return st

        def done(st):
            self._dc_set('db', f'{_n(st["decisions"])} записів · перевірка: {st["quick_check"]}', GREEN if st['quick_check'] == 'ok' else RED)
            self._dc_set('meta', f'{_n(st["official_metadata"])} (обмежено доступ: {_n(st["restricted"])})')
            self._dc_set('texts', _n(st['verified_full_texts']), GREEN if st['verified_full_texts'] else ORANGE)
            tr = st['training']
            self._dc_set('train', f'{_n(tr["neural_candidates"])} (потрібно ≥ {tr["neural_min_docs"]})',
                         GREEN if tr['neural_candidates'] >= tr['neural_min_docs'] else ORANGE)
            ls = st.get('last_sync')
            self._dc_set('sync', f'{ls["status"]} · {ls["finished_at"] or ls["started_at"]}' if ls else NO_DATA)
            fr = st['freshness']
            self._dc_set('asof', f'база на {fr["as_of"] or NO_DATA}; знімок до {st["snapshot_max_receipt_date"] or NO_DATA}')
            self._dc_set('errors', _n(st['import_errors']), RED if st['import_errors'] else INK)
            sv = st.get('server') or {}
            self._dc_set('server', sv.get('label') or sv.get('state') or NO_DATA, GREEN if sv.get('ok') else MUTED)
            ex = tr['excluded']
            self._write22(self._dc_out, [('Чому документи не потрапляють у навчання\n', 'h')] +
                          [f'• {k}: {_n(v)}\n' for k, v in ex.items()] +
                          [('\nСинтетичних записів: ' + _n(st['synthetic']) + '\n', 'warn' if st['synthetic'] else 'muted'),
                           (tr['factlaw_candidates_note'] + '\n', 'muted')])
            for i in self._dc_tv.get_children():
                self._dc_tv.delete(i)
            for h in st['history']:
                self._dc_tv.insert('', 'end', values=(h['id'], h['started_at'], h['status'], h['mode'], _n(h['rows_done']), _n(h['inserted']),
                                                      _n(h['updated']), _n(h['duplicates']), _n(h['removed']), _n(h['absent_marked']),
                                                      (h['message'] or '')[:200]))
        self.jobs.submit('dc25', job, done, self.job_error('Data Center'), label='Data Center: показники')

    def _dc_audit(self):
        corpus = self.corpus22

        def job(_c=None):
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
            import audit_corpus_readonly as A
            return A.audit(Path(corpus.db.path), log=lambda *_: None)

        def done(a):
            self._write22(self._dc_out, [('Read-only аудит\n', 'h')] + [f'{k}: {json.dumps(a.get(k), ensure_ascii=False)[:300]}\n' for k in (
                'decisions_total', 'unique_cases', 'by_data_level', 'by_text_level', 'with_text', 'official_with_text', 'training_suitable',
                'synthetic_count', 'duplicates_doc_id', 'duplicate_text_sha', 'by_year', 'integrity_quick', 'elapsed_s')])
        self.jobs.submit('dc25_audit', job, done, self.job_error('Аудит'), label='Аудит бази')

    def _dc_sources(self):
        prof = Path(self.corpus22.profile_dir)

        def job(_c=None):
            from jurimetrics_ai.legal22.fetch import probe_url
            urls = [json.loads(m.read_text(encoding='utf-8')).get('url') for m in sorted((prof / 'downloads' / 'edrsr').glob('*.provenance.json'))]
            targets = [('data.gov.ua (відкриті дані)', 'https://data.gov.ua/', 'archive'),
                       ('dsa.court.gov.ua (відкриті дані ДСА)', 'https://dsa.court.gov.ua/dsa/inshe/oddata/', 'archive')]
            targets += [('офіційний архів, завантажений раніше', u, 'archive') for u in urls if u]
            sample = self.corpus22.db.scalar("SELECT doc_url FROM decisions WHERE doc_url LIKE 'https://od.reyestr.court.gov.ua/%' LIMIT 1")
            if sample:
                targets.append(('od.reyestr.court.gov.ua (файли повних текстів)', sample, 'text'))
            probes = []
            for label, u, purpose in targets:
                p = probe_url(u, purpose=purpose)
                p['label'] = label
                probes.append(p)
            probes.append({'label': 'reyestr.court.gov.ua', 'ok': False, 'skipped': True,
                           'error': 'не перевіряється: вебінтерфейс захищено CAPTCHA, автоматизований доступ не виконується'})
            return {'probes': probes}

        def done(r):
            ok = sum(p['ok'] for p in r['probes'])
            self._dc_set('net', f'{ok} з {len(r["probes"])} доступні', GREEN if ok else RED)
            self._write22(self._dc_out, [('Офіційні джерела (реальні запити, без обходу обмежень)\n', 'h')] +
                          [(f'{"✓" if p["ok"] else "✗"} {p.get("status", "")} {p["label"]} — {p.get("error") or p.get("last_modified") or ""}\n',
                            None if p['ok'] else 'warn') for p in r['probes']])
        self.jobs.submit('dc25_src', job, done, self.job_error('Джерела'), label='Перевірка джерел')

    def _dc_sync(self):
        prof = Path(self.corpus22.profile_dir)
        mans = sorted((prof / 'downloads' / 'edrsr').glob('*.provenance.json'))
        url, archive = '', ''
        if mans and self.messagebox.askyesno('Синхронізація', 'Перевірити оновлення раніше завантаженого офіційного набору на сервері '
                                             'й імпортувати зміни? (Ні — вибрати локальний офіційний архів із маніфестом)'):
            url = json.loads(mans[-1].read_text(encoding='utf-8')).get('url', '')
        else:
            archive = getattr(self, 'filedialog', filedialog).askopenfilename(title='Офіційний архів ЄДРСР (поруч має бути .provenance.json)',
                                                 filetypes=[('ZIP', '*.zip')])
            if not archive:
                return
        corpus = self.corpus22
        q = []

        def prog(info):
            q.append(info)

        def tick():
            if q:
                i = q[-1]
                self._dc_prog.configure(text='Прогрес: ' + ', '.join(f'{k}={v}' for k, v in i.items() if k in
                                                                    ('stage', 'done', 'total', 'rows_done', 'inserted')))
            if getattr(self, '_dc_running', False):
                self.life.after(500, tick)

        def job(_c=None):
            from jurimetrics_ai.jurisync import JuriSync
            return JuriSync(corpus).sync(url=url, archive=archive, progress=prog).to_dict()

        def done(r):
            self._dc_running = False
            self._dc_prog.configure(text=f'Синхронізація: {r["status"]} за {r["seconds"]} с')
            self._write22(self._dc_out, [(f'Синхронізація: {r["status"]}\n', 'h'), r['message'] + '\n'])
            self._dc_refresh()
        self._dc_running = True
        tick()
        self.jobs.submit('dc25_sync', job, done, self.job_error('Синхронізація'), label='Синхронізація')

    def _dc_index(self):
        corpus = self.corpus22

        def job(_c=None):
            return corpus.process()

        def done(r):
            self._write22(self._dc_out, [('Індексація текстів (розбір, норми, FTS)\n', 'h'),
                                         json.dumps(r, ensure_ascii=False, default=str)[:1500] + '\n'])
            self._dc_refresh()
        self.jobs.submit('dc25_index', job, done, self.job_error('Індексація'), label='Індексація')


class FullTextCenterMixin:
    """V25.1: Full Text Center у розділі «Повні тексти». Реальні лічильники; кожна кнопка — справжня операція у фоні.
    Мережа — лише через legal22.fetch (TextFetcher / probe_url); CAPTCHA, авторизація й обмеження не обходяться."""

    def _ftc25_panel(self):
        tk = self.tk
        box = tk.Frame(self.content, bg=K.PANEL, padx=12, pady=10)
        box.pack(fill='x', pady=(4, 10))
        self.lbl(box, 'Full Text Center — офіційні повні тексти', size=11, weight='bold', bg=K.PANEL).pack(anchor='w')
        grid = tk.Frame(box, bg=K.PANEL)
        grid.pack(fill='x', pady=(6, 4))
        self._ftc = {}
        for i, (k, t) in enumerate([('received', 'Отримано (повні тексти)'), ('verified', 'Підтверджено (походження)'),
                                    ('recovered', 'Відновлено без оригіналу'), ('rejected', 'Відхилено / карантин'),
                                    ('corrupted', 'Пошкоджено (остання перевірка)'), ('train', 'Придатні для навчання')]):
            f = tk.Frame(grid, bg=K.SURFACE, padx=10, pady=6)
            f.grid(row=0, column=i, sticky='nsew', padx=3)
            grid.columnconfigure(i, weight=1)
            self.lbl(f, t, size=8, fg=MUTED, bg=K.SURFACE).pack(anchor='w')
            v = self.lbl(f, '…', size=12, fg=INK, bg=K.SURFACE)
            v.pack(anchor='w')
            self._ftc[k] = v
        r1 = tk.Frame(box, bg=K.PANEL)
        r1.pack(fill='x', pady=(4, 0))
        for text, fn in (('Перевірити доступ до джерела', self._ftc_probe), ('Отримати один документ', self._ftc_one),
                         ('Відновити наявні тексти', self._ftc_recover), ('Імпортувати офіційні документи…', self._ftc_grow),
                         ('Перевірити походження', self._ftc_audit)):
            self.btn(r1, text, fn, small=True).pack(side='left', padx=(0, 6))
        r2 = tk.Frame(box, bg=K.PANEL)
        r2.pack(fill='x', pady=(4, 0))
        for text, fn in (('Індексувати тексти', self._ftc_index), ('Сформувати навчальний корпус', self._ftc_corpus),
                         ('Призупинити', self._ftc_pause), ('Продовжити', self._ftc_resume)):
            self.btn(r2, text, fn, small=True).pack(side='left', padx=(0, 6))
        self._ftc_msg = self.lbl(box, '', size=9, fg=MUTED, bg=K.PANEL, wraplength=1000, justify='left')
        self._ftc_msg.pack(anchor='w', pady=(6, 0))
        self._ftc_out = self._txt22(box, height=8)
        self._ftc_cancel = False
        self._ftc_last = None
        self._ftc_counts()

    def _ftc_outdir(self) -> Path:
        return Path(self.corpus22.profile_dir) / 'v251_fulltext'

    def _ftc_show(self, title, obj, tag=None):
        self._write22(self._ftc_out, [(title + '\n', 'h'), (json.dumps(obj, ensure_ascii=False, indent=1, default=str)[:6000] + '\n', tag)])

    def _ftc_counts(self):
        corpus, outdir = self.corpus22, self._ftc_outdir()

        def job(_c=None):
            from jurimetrics_ai.juridata import JuriData
            db = corpus.db
            rep = JuriData(corpus).training_corpus_report()
            last = outdir / 'audit_texts.json'
            corrupted = None
            if last.is_file():
                st = json.loads(last.read_text(encoding='utf-8')).get('by_status', {})
                corrupted = sum(v for k, v in st.items() if k.startswith(('corrupted', 'block_page', 'error_page', 'empty')))
            return {'received': db.scalar("SELECT count(*) FROM source_documents WHERE kind='full_text'"),
                    'verified': rep['verified_full_texts'],
                    'recovered': db.scalar("SELECT count(*) FROM source_documents WHERE provenance LIKE '%\"original_bytes\": false%'"),
                    'rejected': db.scalar("SELECT count(*) FROM text_quarantine WHERE status IN ('pending','rejected')")
                    if db.scalar("SELECT count(*) FROM sqlite_master WHERE name='text_quarantine'") else 0,
                    'corrupted': corrupted, 'train': rep['neural_candidates']}

        def done(c):
            for k, v in c.items():
                try:
                    self._ftc[k].configure(text=_n(v))
                except Exception:  # noqa: BLE001
                    pass
        self.jobs.submit('ftc_counts', job, done, self.job_error('Лічильники текстів'), label='Лічильники текстів')

    def _ftc_run(self, title, fn, label):
        self._ftc_last = (title, fn, label)
        self._ftc_cancel = False
        self._ftc_msg.configure(text=f'{label}: виконується…')

        def done(r):
            self._ftc_msg.configure(text=f'{label}: готово')
            self._ftc_show(title, r)
            self._ftc_counts()
        self.jobs.submit('ftc', lambda _c=None: fn(), done, self.job_error(label), label=label)

    def _ftc_probe(self):
        db = self.corpus22.db

        def fn():
            from jurimetrics_ai.legal22.fetch import probe_url
            url = db.scalar("SELECT doc_url FROM decisions WHERE data_level='official_metadata' AND coalesce(reg_status,'active')='active' "
                            "AND doc_url LIKE 'https://od.reyestr.court.gov.ua/files/%.rtf' LIMIT 1")
            if not url:
                return {'result': 'у базі немає офіційного doc_url — спершу імпортуйте офіційний набір (Data Center)'}
            return probe_url(url, purpose='text')
        self._ftc_run('Доступ до джерела повних текстів', fn, 'Перевірка доступу')

    def _ftc_backup(self) -> dict:
        """V25.1 hotfix: будь-який запис з Full Text Center — лише після підтвердженої резервної копії бази (одна на сесію)."""
        bk = getattr(self, '_ftc_bk', None)
        if bk and bk.get('ok'):
            return bk
        from jurimetrics_ai.legal24.realcheck import ensure_backup
        corpus = self.corpus22
        self._ftc_bk = ensure_backup(Path(corpus.db.path), Path(corpus.profile_dir) / 'backups')
        return self._ftc_bk

    def _ftc_one(self):
        corpus, out = self.corpus22, self._ftc_outdir()

        def fn():
            # 1) перевірка ОДНОГО реального документа БЕЗ запису (метадані — read-only)
            from jurimetrics_ai.legal24.realcheck import DIAG_OK, check_one_document
            P = check_one_document(Path(corpus.db.path), out / 'check_one')
            res = {'check_without_write': {k: P.get(k) for k in ('doc_id', 'result', 'http', 'requisites', 'decode')}}
            if P.get('status') != DIAG_OK:
                res['result'] = 'НЕ підтверджено: ' + str(P.get('result'))
                return res
            # 2) запис у базу — лише після резервної копії
            bk = self._ftc_backup()
            res['backup'] = bk
            if not bk.get('ok'):
                res['result'] = 'документ перевірено, але ЗАПИС ЗАБОРОНЕНО: резервну копію не створено — ' + str(bk.get('reason'))
                return res
            from jurimetrics_ai.juridata import JuriData
            from jurimetrics_ai.legal22.fetch import TextFetcher
            did = corpus.db.scalar('SELECT id FROM decisions WHERE doc_id=?', (P['doc_id'],))
            rep = TextFetcher(corpus.db, delay=2.0).run([did], limit=1, reverify=True)
            d = JuriData(corpus).document(P['doc_id'])
            res.update(report=rep.to_dict(), juridata_availability=d.availability, official_url=d.official_url,
                       result='підтверджено й збережено' if d.availability == 'full_text_verified' else 'НЕ підтверджено після запису')
            return res
        self._ftc_run('Отримання одного документа', fn, 'Один документ')

    def _ftc_recover(self):
        corpus, out = self.corpus22, self._ftc_outdir()

        def fn():
            from jurimetrics_ai.legal24.recovery import apply_recovery, verified_files
            v = verified_files(Path(corpus.profile_dir), Path(corpus.db.path), out)
            ok = sum(1 for i in v['items'] if i.get('link_status') == 'verified' and not i.get('db_has_text'))
            res = {'files': v['files'], 'summary': v['summary'], 'note': v['decision']}
            # V25.1.2: старі тексти в базі — офлайн-переперевірка (без мережі) з оригінальних байтів з офіційного doc_url
            from jurimetrics_ai.legal24.recovery import offline_reverify
            dry = offline_reverify(Path(corpus.db.path), out / 'offline')
            res['offline_dry_run'] = {k: dry[k] for k in ('checked', 'verified_offline', 'needs_refetch', 'requisites_not_confirmed')}
            if ok or dry['checked']:
                bk = self._ftc_backup()
                res['backup'] = bk
                if not bk.get('ok'):
                    res['imported_as_recovered'] = 'ЗАПИС ЗАБОРОНЕНО: резервну копію не створено — ' + str(bk.get('reason'))
                    return res
            res['imported_as_recovered'] = apply_recovery(Path(corpus.profile_dir), out) if ok else {'recovered_txt_imported': 0}
            if dry['checked']:
                done = offline_reverify(Path(corpus.db.path), out / 'offline', write_db=corpus.db, backup=bk)
                res['offline_reverify'] = {k: done[k] for k in ('checked', 'verified_offline', 'needs_refetch',
                                                                 'requisites_not_confirmed', 'outcomes', 'seconds')}
            return res
        self._ftc_run('Відновлення наявних текстів', fn, 'Відновлення')

    def _ftc_audit(self):
        corpus, out = self.corpus22, self._ftc_outdir()

        def fn():
            from jurimetrics_ai.legal24.recovery import audit_texts
            r = audit_texts(Path(corpus.db.path), out, None)
            return {k: r[k] for k in ('texts_checked', 'by_status', 'strict_provenance_verified_now', 'old_corpora', 'seconds')}
        self._ftc_run('Перевірка походження всіх текстів', fn, 'Перевірка походження')

    def _ftc_grow(self):
        from tkinter import simpledialog
        n = simpledialog.askinteger('Імпорт офіційних документів', 'Найбільша кількість документів (адаптивно: етапи 1 → 10 → 100 → '
                                    '500 → 1000, не більше потрібного для активації моделей; пауза 2 с; зупинка на першій відмові '
                                    'сервера або якщо етап підтвердив < 80 %). Спершу буде створено резервну копію бази.',
                                    initialvalue=10, minvalue=1, maxvalue=10000)
        if not n:
            return
        corpus, out = self.corpus22, self._ftc_outdir()

        def fn():
            bk = self._ftc_backup()
            if not bk.get('ok'):
                return {'result': 'ЗАПИС ЗАБОРОНЕНО: резервну копію не створено — ' + str(bk.get('reason'))}
            from jurimetrics_ai.legal22.fetch import access_conditions
            from jurimetrics_ai.legal24.realcheck import grow_adaptive
            acc = access_conditions()
            g = grow_adaptive(corpus, out, backup=bk, access=acc, ask=lambda info: info['checkpoint'] <= n, max_docs=n,
                              cancel=lambda: self._ftc_cancel)
            fp = g.get('final_plan') or g['initial_plan']
            return {'access': {k: acc.get(k) for k in ('ok', 'robots', 'min_delay_s', 'reason')}, 'totals': g.get('totals'),
                    'stages': g.get('stages'), 'result': g.get('result'),
                    'plan': {'neural_ready': fp['neural_ready_now'], 'factlaw_ready': fp['factlaw_ready_now'],
                             'factlaw_eligible': fp['factlaw']['eligible_total'], 'need_total': fp['need_total'],
                             'exceeds_max': fp['exceeds_max']}}
        self._ftc_run('Імпорт офіційних документів за doc_url', fn, 'Імпорт документів')

    def _ftc_index(self):
        corpus = self.corpus22
        from jurimetrics_ai.legal24.realcheck import index_verified
        self._ftc_run('Індексація текстів з підтвердженим походженням', lambda: index_verified(corpus), 'Індексація')

    def _ftc_corpus(self):
        corpus = self.corpus22

        def fn():
            from jurimetrics_ai.legal23 import factlaw, neural23
            nd = neural23.build_dataset(corpus)
            fd = factlaw.build_dataset(corpus)
            return {'JM-Neural': {'docs': len(nd['docs']), 'classes': len(nd['classes']), 'min_docs': neural23.CRITERIA['min_docs'],
                                  'provenance': nd.get('provenance'), 'excluded_small_classes': len(nd.get('excluded_small_classes') or {})},
                    'JM-FactLaw': {'docs': len(fd['docs']), 'classes': len(fd['classes']), 'min_docs': factlaw.CRITERIA['min_docs'],
                                   'stats': fd.get('stats')},
                    'note': 'Це перевірка датасету (без навчання). Навчання — в AI Training Center; пороги не знижуються.'}
        self._ftc_run('Навчальний корпус (лише перевірені тексти)', fn, 'Навчальний корпус')

    def _ftc_pause(self):
        self._ftc_cancel = True
        self._ftc_msg.configure(text='Призупинення: поточний документ завершиться, далі запити не надсилаються.')

    def _ftc_resume(self):
        if self._ftc_last:
            title, fn, label = self._ftc_last
            self._ftc_run(title, fn, label)          # уже отримані документи пропускаються (мають текст)
