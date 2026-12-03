"""JuriMetrics 22.1 — сторінка «Джерела та база даних» і фонова підготовка бази.

Кнопки: «Підключити офіційні дані», «Завантажити архів», «Імпортувати ZIP із комп'ютера», «Перебудувати індекс»,
«Перевірити базу», «Показати якість даних», «Відкрити таблицю рішень», «Експорт в Excel». Усі операції з базою та мережею —
у фонових потоках (JobRunner); інтерфейс оновлюється лише в головному потоці. Мережа — за кнопкою або окремою явною згодою на регулярні оновлення.
"""
from __future__ import annotations

import webbrowser
import threading

from . import ui_kit as K
from .runtime import profile_root
from .ui_kit import BG, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

JK_CHOICES = [('admin_offence', 'Адмінправопорушення'), ('criminal', 'Кримінальне'), ('civil', 'Цивільне'),
              ('administrative', 'Адміністративне'), ('commercial', 'Господарське')]


class V221PagesMixin:
    # ═════════════════════ фонова підготовка бази після запуску ═════════════════════
    def _v221_autoprepare(self, corpus):
        """Один раз за сеанс: перенесення нових записів v20/v21, зіставлення норм, обробка ще не оброблених текстів (до 10 хв).
        Не блокує інтерфейс; результат — одне повідомлення (без дублювання)."""
        if getattr(self, '_v221_prep_started', False):
            return
        self._v221_prep_started = True

        def job():
            r = corpus.prepare(budget_s=600.0, process=True, include_legacy=False,
                               progress=self.jobs.progress_cb('v22prep'))
            # v23: перший запуск — вбудований знімок кодексів і Конституції (локально, без мережі; ідемпотентно)
            try:
                if not getattr(self, 'start_background', True):
                    raise LookupError('skip')
                lb = corpus.import_lawbase(None, progress=self.jobs.progress_cb('v22prep'))
                if lb.get('status') == 'imported':
                    r.setdefault('notes', []).append(f'Нормативну базу імпортовано: {lb.get("articles", 0)} статей '
                                                     f'{lb.get("imported", 0)} актів (знімок офіційних текстів ВР).')
            except LookupError:
                pass
            except Exception as exc:  # noqa: BLE001
                r.setdefault('notes', []).append(f'Нормативну базу не імпортовано: {exc}')
            return r

        def ok(r):
            notes = [n for n in (r or {}).get('notes', []) if n]
            if notes:
                self.notify('Підготовка бази: ' + ' '.join(notes), 'ok' if not r.get('pending_left') else 'info', seconds=12)

        def err(exc, tb=''):
            try:
                self._log_error('Підготовка бази', tb)
            except Exception:  # noqa: BLE001
                pass
            self.notify(f'Фонова підготовка бази не виконана: {exc}', 'warn', seconds=0)
        try:
            self.jobs.submit('v22prep', job, ok, err, label='Підготовка бази')
        except Exception:  # noqa: BLE001 — середовище без черги задач (тести) — підготовка виконається під час запиту
            pass

    # ═════════════════════════════ ДЖЕРЕЛА ТА БАЗА ДАНИХ ═════════════════════════════
    def draw_sources22(self):
        tk = self.tk
        self.heading('Джерела та база даних',
                     'Офіційні відкриті дані ЄДРСР (ДСА України, data.gov.ua). Архів edrsr_data_<рік>.zip містить ЛИШЕ метадані '
                     '(реквізити, суд, категорія, посилання на файл тексту) — без повних текстів рішень. Повні тексти додаються окремо: '
                     'ручним імпортом файлів або завантаженням за посиланнями відкритих даних для вибраних рішень. Вебінтерфейс '
                     'reyestr.court.gov.ua програма не опитує (захист від автоматизованого доступу не обходиться).')
        cards = tk.Frame(self.content, bg=BG)
        cards.pack(fill='x')
        self._s221_cards = {}
        for i, (key, title) in enumerate((('db', 'База'), ('disk', 'Диск'), ('sync', 'Остання синхронізація'), ('src', 'Джерела'))):
            f = tk.Frame(cards, bg=PANEL, padx=12, pady=8)
            f.grid(row=0, column=i, sticky='nsew', padx=4, pady=4)
            cards.grid_columnconfigure(i, weight=1, uniform='s221')
            self.lbl(f, title, size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
            v = self.lbl(f, '…', size=10, bg=PANEL, wraplength=260, justify='left')
            v.pack(anchor='w')
            self._s221_cards[key] = v
        grid = tk.Frame(self.content, bg=BG)
        grid.pack(fill='x', pady=(6, 0))
        actions = [
            ('Автопідключення ЄДРСР', self._s221_auto_sync,
             'Однією операцією: паспорт ДСА → завантаження ZIP → SHA-256 → імпорт у базу. Фільтри — нижче.'),
            ('Підключити офіційні дані', self._s221_connect, 'Визначити поточні файли наборів ДСА / data.gov.ua (посилання щодня змінюються)'),
            ('Завантажити архів', self._s221_download, 'Завантажити архів вибраного набору (з докачуванням) у профіль'),
            ('Імпортувати ZIP із комп’ютера', self._s221_import, 'Перевірка структури → імпорт з фільтрами → докладний звіт'),
            ('Перебудувати індекс', self._s221_rebuild, 'Обробити необроблені тексти й тексти, оброблені старими правилами'),
            ('Перевірити базу', self._s221_check, '9 можливих причин порожньої видачі + цілісність SQLite + перенесення v20/v21'),
            ('Показати якість даних', self._s221_quality, 'Повнота полів, дублікати, некоректні дати'),
            ('Відкрити таблицю рішень', lambda: self.show('corpus22'), 'Таблиця рішень з фільтрами й карткою рішення'),
            ('Експорт в Excel', self._s221_export, 'Decisions, Courts, Norms, Facts, Evidence, Outcomes, Sources, Statistics'),
        ]
        for i, (t, fn, tip) in enumerate(actions):
            b = self.btn(grid, t, fn, primary=i == 0, tooltip=tip)
            b.grid(row=i // 3, column=i % 3, sticky='ew', padx=4, pady=4)
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform='s221b')
        flt = tk.Frame(self.content, bg=PANEL, padx=12, pady=8)
        flt.pack(fill='x', pady=(6, 0))
        self.lbl(flt, 'Види судочинства для імпорту', size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
        row = tk.Frame(flt, bg=PANEL)
        row.pack(fill='x')
        saved = set(self.settings.get('v221_import_kinds', ['admin_offence']))
        # v23: явний перемикач «Усі категорії» (замість неочевидного «зніміть усі позначки»)
        self._s221_all = tk.BooleanVar(value=bool(self.settings.get('v23_import_all_kinds', False)))
        self._s221_kinds = {}
        self._s221_kind_checks = []
        allc = tk.Checkbutton(row, text='Усі категорії', variable=self._s221_all, bg=PANEL, fg=INK, selectcolor=SURFACE,
                              activebackground=PANEL, font=(K.FONT, 10, 'bold'), command=lambda: self._s221_sync_all())
        allc.pack(side='left', padx=(0, 14))
        for key, title in JK_CHOICES:
            v = tk.BooleanVar(value=key in saved)
            self._s221_kinds[key] = v
            cb = tk.Checkbutton(row, text=title, variable=v, bg=PANEL, fg=INK, selectcolor=SURFACE, activebackground=PANEL,
                                font=(K.FONT, 10))
            cb.pack(side='left', padx=(0, 10))
            self._s221_kind_checks.append(cb)
        row2 = tk.Frame(flt, bg=PANEL)
        row2.pack(fill='x', pady=(4, 0))
        self.lbl(row2, 'Роки рішень:', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        saved_years = {y.strip() for y in str(self.settings.get('v221_import_years', '')).split(',') if y.strip()}
        self._s221_year_vars = {}
        import datetime as _dt
        for y in range(2018, _dt.date.today().year + 1):
            v = tk.BooleanVar(value=str(y) in saved_years)
            self._s221_year_vars[str(y)] = v
            tk.Checkbutton(row2, text=str(y), variable=v, bg=PANEL, fg=INK, selectcolor=SURFACE, activebackground=PANEL,
                           font=(K.FONT, 9)).pack(side='left')
        self.lbl(row2, ' інші:', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        self._s221_years = tk.Entry(row2, width=12, bg=SURFACE, fg=INK, insertbackground=INK, relief='flat')
        self._s221_years.insert(0, ', '.join(sorted(y for y in saved_years if y not in self._s221_year_vars)))
        self._s221_years.pack(side='left', padx=4)
        K.context_menu(self._s221_years)
        self.lbl(row2, '(жодного року — усі роки)', size=8, fg=MUTED, bg=PANEL).pack(side='left', padx=4)
        row3 = tk.Frame(flt, bg=PANEL)
        row3.pack(fill='x', pady=(4, 0))
        self._s221_scope = self.lbl(row3, '', size=9, fg=INK, bg=PANEL)
        self._s221_scope.pack(side='left')
        self._s221_sync_all()
        self._s221_keep_raw = tk.BooleanVar(value=bool(self.settings.get('v221_keep_raw', True)))
        tk.Checkbutton(row3, text='зберігати первинний рядок метаданих (більша база)', variable=self._s221_keep_raw, bg=PANEL,
                       fg=INK, selectcolor=SURFACE, activebackground=PANEL, font=(K.FONT, 9)).pack(side='left', padx=12)
        # Opt-in online checks only; a daily DSA open-data snapshot is NOT a live EDRSR stream.
        online = tk.Frame(self.content, bg=PANEL, padx=12, pady=8)
        online.pack(fill='x', pady=(8, 2))
        self._s221_online_var = tk.BooleanVar(value=bool(self.settings.get('v221_online_enabled', False)))
        tk.Checkbutton(online, text='Оновлювати офіційні дані онлайн автоматично', variable=self._s221_online_var,
                       command=self._s221_online_toggle, bg=PANEL, fg=INK, selectcolor=SURFACE,
                       activebackground=PANEL, font=(K.FONT, 10, 'bold')).pack(side='left')
        self.btn(online, 'Перевірити оновлення зараз', lambda: self._s221_online_run(force=True), small=True).pack(side='right')
        from jurimetrics_ai.legal22.online_update import read_state, status_text
        status = read_state(profile_root() / 'downloads' / 'edrsr')
        self._s221_online_status = self.lbl(self.content,
            'Офіційний набір ДСА оновлюється раз на добу. Автооновлення перевіряє його кожні 6 годин, '
            'завантажує ZIP лише за потреби. Повні тексти — окремо. ' + status_text(status),
            size=9, fg=MUTED, wraplength=1150, justify='left')
        self._s221_online_status.pack(anchor='w', pady=(2, 3))
        self._s221_prog = self.lbl(self.content, 'Хід операції: —', size=10, fg=MUTED, wraplength=1000, justify='left')
        self._s221_prog.pack(anchor='w', pady=(6, 2))
        self.btn(self.content, 'Скасувати поточну операцію', self._v22_cancel_now, small=True, kind='ghost').pack(anchor='e')
        self.lbl(self.content, 'Офіційні джерела', size=11, weight='bold').pack(anchor='w', pady=(6, 2))
        self._s221_src = K.tree(self.content, [('src', 'Джерело', 300), ('state', 'Доступність', 150), ('file', 'Поточний файл', 260),
                                               ('page', 'Сторінка', 330)], height=5)
        self._s221_src.bind('<Double-1>', lambda e: self._s221_open_page())
        self._s221_src_rows = {}
        from jurimetrics_ai.legal22.connector import OFFICIAL_SOURCES
        for s_ in OFFICIAL_SOURCES:
            iid = self._s221_src.insert('', 'end', values=(s_['title'], 'не перевірено' if s_['automated'] else 'лише вручну', '—',
                                                           s_['page']))
            self._s221_src_rows[iid] = {'source': s_, 'disc': None}
        self.lbl(self.content, 'Подвійний клік — відкрити сторінку джерела в браузері (ручний перегляд).', size=9, fg=MUTED).pack(anchor='w')
        self.lbl(self.content, 'Звіт', size=11, weight='bold').pack(anchor='w', pady=(8, 2))
        self._s221_txt = self._txt22(self.content, height=16)
        self._s221_refresh_cards()

    def _progress_s221(self, message):
        lbl = getattr(self, '_s221_prog', None)
        if lbl is not None and self.tab == 'sources22':
            try:
                lbl.configure(text='Хід операції: ' + str(message)[:300], fg=INK)
            except self.tk.TclError:
                pass

    def _s221_progress(self):
        cb = self.jobs.progress_cb('s221')

        def f(info):
            if isinstance(info, dict):
                st = info.get('stage', '')
                if st == 'download':
                    tot = info.get('total') or 0
                    cb(f'завантаження: {info["done"] / 1e6:.1f} МБ' + (f' з {tot / 1e6:.1f} МБ' if tot else ''))
                elif 'record' in info:
                    cb(f'{st}: прочитано {info.get("read", info["record"])} · додано {info.get("inserted", "—")} · оновлено '
                       f'{info.get("updated", "—")} · без змін {info.get("duplicates", "—")} · пропущено фільтром '
                       f'{info.get("skipped_filter", 0)} · помилки {info.get("errors", "—")}')
                elif 'done' in info and info.get('total'):
                    cb(f'{st}: {info["done"]} / {info["total"]}' + (f' · помилки {info["errors"]}' if info.get('errors') else ''))
                else:
                    cb(st)
            else:
                cb(str(info))
        return f

    def _s221_log(self, chunks, append=True):
        self._write22(self._s221_txt, chunks, append=append)

    def _s221_refresh_cards(self):
        corpus = self.corpus22

        def job(c):
            return corpus.health(self.user_id)

        def done(h):
            c = h['counts']
            self._s221_cards['db'].configure(text=f'рішень: {c["total"]} (офіційних метаданих {c["official_metadata"]}, синтетичних {c["synthetic"]}); 'f'з текстом: {c["with_text"]}; '
                                                  f'оброблено: {c["processed"]}; очікують: {c["pending"]}; '
                                                  f'старих: {c["legacy"]}, ручних: {c["manual"]}')
            d = h.get('disk') or {}
            self._s221_cards['disk'].configure(text=f'вільно {d.get("free_gb", "?")} ГБ з {d.get("total_gb", "?")} ГБ',
                                               fg=RED if d.get('free_gb', 99) < 2 else INK)
            ls = h.get('last_sync') or {}
            self._s221_cards['sync'].configure(text=(f'{ls.get("at", "")[:16].replace("T", " ")} · +{ls.get("added", 0)} / '
                                                     f'оновл. {ls.get("updated", 0)}') if ls else 'офіційні дані ще не імпортовано')
            self._s221_cards['src'].configure(text='натисніть «Підключити офіційні дані»')
        self._j22('Стан бази', job, done, page='sources22', lane='v22sum', cancellable=False)

    def _s221_open_page(self):
        sel = self._s221_src.selection()
        if sel:
            row = self._s221_src_rows.get(sel[0])
            if row:
                webbrowser.open(row['source']['page'])

    # ── Опціональне автоматичне оновлення метаданих ДСА ──
    def _s221_online_toggle(self):
        enabled = bool(self._s221_online_var.get())
        if enabled:
            try:
                filters = self._s221_filters()
            except ValueError as exc:
                self._s221_online_var.set(False)
                self.notify(str(exc), 'warn')
                return
            if not self.messagebox.askyesno('Автоматичне оновлення ЄДРСР',
                    'Дозволити JuriMetrics автоматично звертатися до офіційного паспорта ДСА за 2026 рік '
                    'та, якщо з’явилися нові дані, завантажувати великий ZIP (приблизно 326 МБ) й імпортувати його?\n\n'
                    'Перевірка кожні 6 годин, поки програма відкрита. Офіційний набір оновлюється раз на день; '
                    'це НЕ прямий потік судових рішень і НЕ автоматичне завантаження повних текстів.\n\n'
                    'Можна вимкнути в будь-який час.'):
                self._s221_online_var.set(False)
                return
            self.settings['v221_online_filters'] = filters
            self.settings['v221_online_keep_raw'] = bool(self._s221_keep_raw.get())
            self.settings['v221_online_enabled'] = True
            self.save_settings()
            self._s221_online_run(force=True)
        else:
            self.settings['v221_online_enabled'] = False
            self.save_settings()
            event = getattr(self, '_s221_online_cancel', None)
            if event is not None:
                event.set()
            self.notify('Автоматичне онлайн-оновлення вимкнено.', 'info')

    def _s221_online_tick(self):
        # Application-owned hourly timer; no network is performed without opt-in.
        if getattr(self, '_closed', False):
            return
        if self.settings.get('v221_online_enabled'):
            self._s221_online_run(force=False)
        if not getattr(self, '_closed', False):
            self.life.after(900_000, self._s221_online_tick, owner='app')

    def _s221_online_run(self, *, force=False):
        if any(self.jobs.busy(lane) for lane in ('v221online', 's221', 'maintenance', 'v22prep')):
            if force:
                self.notify('Завантаження або імпорт уже виконується. Дочекайтеся завершення.', 'info')
            return
        from jurimetrics_ai.legal22.online_update import sync_daily, check_due, read_state
        from jurimetrics_ai.legal22.connector import report_text
        dest = profile_root() / 'downloads' / 'edrsr'
        if not force and not check_due(read_state(dest)):
            return
        if force and not self.settings.get('v221_online_enabled'):
            if not self.messagebox.askyesno('Перевірити ЄДРСР онлайн',
                    'Перевірити актуальний архів ДСА за 2026 рік? За потреби програма завантажить понад 300 МБ '
                    'та імпортує офіційні метадані. Ця дія не вмикає регулярні оновлення.'):
                return
        filters = dict(self.settings.get('v221_online_filters') or {})
        keep_raw = bool(self.settings.get('v221_online_keep_raw', False))
        # When the user manually checks from the sources page, use the visible filters.
        if force and self.tab == 'sources22':
            try:
                filters = self._s221_filters()
            except ValueError as exc:
                self.notify(str(exc), 'warn')
                return
            keep_raw = bool(self._s221_keep_raw.get())
        event = threading.Event()
        self._s221_online_cancel = event
        corpus = self.corpus22
        cb = self.jobs.progress_cb('v221online')
        def job():
            return sync_daily(corpus, dest, filters=filters, keep_raw=keep_raw,
                              force_check=force, cancel=event.is_set, progress=cb)
        def done(rep):
            if getattr(self, '_closed', False):
                return
            status = rep.get('status')
            if status == 'updated':
                counts = rep.get('counts', {})
                self.notify('ЄДРСР оновлено: додано {}, оновлено {}. Повні тексти додаються окремо.'.format(
                    counts.get('added', 0), counts.get('updated', 0)), 'ok', seconds=12)
            elif status == 'up_to_date':
                if force:
                    self.notify('ЄДРСР: нової версії метаданих не виявлено.', 'info')
            elif status == 'error':
                self.notify('Онлайн-оновлення не виконано: ' + str(rep.get('error', 'невідома помилка')),
                            'warn', seconds=0)
            if self.tab == 'sources22':
                from jurimetrics_ai.legal22.online_update import read_state, status_text
                st = read_state(dest)
                if hasattr(self, '_s221_online_status'):
                    self._s221_online_status.configure(text=status_text(st))
                if status == 'updated':
                    self._s221_log([('\nОновлення з офіційного джерела ДСА\n', 'h')] +
                                   [t + '\n' for t in report_text(rep)])
                    self._s221_refresh_cards()
        def fail(exc, tb):
            if not getattr(self, '_closed', False):
                self._log_error('ЄДРСР онлайн', tb)
                self.notify('Помилка фонового оновлення ЄДРСР: ' + str(exc), 'warn', seconds=0)
        self.jobs.submit('v221online', job, done, fail, label='Онлайн-перевірка офіційного архіву ДСА')

    # ── 0. Підключення та імпорт одним натисканням ──
    def _s221_auto_sync(self):
        # The network operation is explicitly initiated by the user and never runs at startup.
        key = 'dsa_2026'
        selection = self._s221_src.selection()
        if selection:
            picked = self._s221_src_rows.get(selection[0], {}).get('source', {})
            if picked.get('key') in ('dsa_2025', 'dsa_2026'):
                key = picked['key']
        year = 2025 if key == 'dsa_2025' else 2026
        try:
            filters = self._s221_filters()
        except ValueError as exc:
            self.notify(str(exc), 'warn', seconds=10)
            return
        keep_raw = bool(self._s221_keep_raw.get())
        kinds = filters.get('justice_kind_keys') or []
        coverage = ', '.join(kinds) if kinds else 'УСІ види судочинства (великий імпорт)'
        if not self.messagebox.askyesno(
            'Підключення ЄДРСР',
            f'Завантажити офіційний відкритий архів ДСА за {year} рік і імпортувати метадані?\n\n'
            f'Категорії: {coverage}\n\n'
            'Архів може займати понад 300 МБ, база — декілька ГБ. '
            'Повних текстів в архіві немає. Змінення існуючих даних без журналу/резервної копії заборонено.\n\n'
            'Почати операцію?',
        ):
            return
        from jurimetrics_ai.legal22.connector import report_text, sync_official
        target = profile_root() / 'downloads' / 'edrsr'
        corpus = self.corpus22

        def job(cancel):
            return sync_official(corpus, key, target, filters=filters, keep_raw=keep_raw,
                                 progress=self._s221_progress(), cancel=cancel)

        def done(r):
            if not r.get('ok'):
                self._s221_log([('\nАвтопідключення ЄДРСР не завершено\n', 'warn'),
                                f'Етап: {r.get("stage", "невідомо")}; причина: {r.get("error", "?")}\n',
                                f'Офіційна сторінка: {r.get("page", "https://dsa.court.gov.ua/dsa/inshe/oddata/7636/")}\n',
                                'Якщо сервер недоступний: завантажте ZIP у браузері та використайте «Імпортувати ZIP із комп’ютера». '
                                'Без маніфесту програма чесно позначить його локальне походження як непідтверджене.\n'])
                self.notify('Не вдалося підключити ЄДРСР: ' + str(r.get('error', 'невідома помилка')), 'warn', seconds=0)
                return
            self._s221_log([('\nАвтопідключення ЄДРСР — завершено\n', 'h')] +
                            [line + '\n' for line in report_text(r)])
            self._s221_refresh_cards()
            self.notify('Завантажено дані: +{} рішень. Тексти треба підключити окремо.'.format(
                r.get('counts', {}).get('added', 0)), 'ok', seconds=12)

        self._j22('Автопідключення та імпорт ЄДРСР', job, done, page='sources22', lane='s221')

    # ── 1. Підключити ──
    def _s221_connect(self):
        from jurimetrics_ai.legal22.connector import OFFICIAL_SOURCES, discover

        def job(c):
            out = {}
            for s_ in OFFICIAL_SOURCES:
                if c():
                    break
                out[s_['key']] = discover(s_['key'])
            return out

        def done(res):
            ok_n = 0
            for iid, row in self._s221_src_rows.items():
                d = res.get(row['source']['key'])
                if d is None:
                    continue
                row['disc'] = d
                arch = [r for r in d.get('resources', []) if r['kind'] == 'archive']
                state = 'доступне' if d.get('ok') else ('лише вручну' if not d.get('automated') else 'недоступне')
                ok_n += int(bool(d.get('ok')))
                self._s221_src.item(iid, values=(row['source']['title'], state, arch[0]['name'] if arch else '—', row['source']['page']))
            self._s221_cards['src'].configure(text=f'доступних наборів: {ok_n} з {len(res)}', fg=GREEN if ok_n else ORANGE)
            lines = [('\nПідключення до офіційних джерел\n', 'h')]
            for key, d in res.items():
                lines.append((f'{d["title"]}: ' + ('доступне' if d.get('ok') else d.get('error') or 'недоступне') + '\n',
                              'ok' if d.get('ok') else 'warn'))
                for r in d.get('resources', []):
                    lines.append(f'   • {r["name"]} ({r["kind"]}) — {r["url"]}\n')
            lines.append(('Архіви містять лише метадані; повних текстів у них немає.\n', 'muted'))
            self._s221_log(lines)
        self._j22('Підключення до офіційних даних', job, done, page='sources22', lane='s221')

    # ── 2. Завантажити ──
    def _s221_download(self):
        sel = self._s221_src.selection()
        row = self._s221_src_rows.get(sel[0]) if sel else None
        if row is None:
            rows = [r for r in self._s221_src_rows.values() if r.get('disc') and r['disc'].get('ok')]
            row = rows[0] if rows else None
        if row is None or not (row.get('disc') or {}).get('ok'):
            self.notify('Спершу натисніть «Підключити офіційні дані» й виберіть доступний набір у таблиці.', 'warn')
            return
        arch = [r for r in row['disc']['resources'] if r['kind'] == 'archive']
        if not arch:
            self.notify('У вибраному наборі немає архіву.', 'warn')
            return
        url = arch[0]['url']
        if not self.messagebox.askyesno('JuriMetrics', f'Завантажити {arch[0]["name"]} ({row["source"]["title"]})?\n\n{url}\n\n'
                                                       'Архів великий (сотні МБ). Завантаження можна скасувати й продовжити пізніше.'):
            return
        from jurimetrics_ai.legal22.connector import download
        dest = profile_root() / 'downloads' / 'edrsr'

        def job(c):
            return download(url, dest, progress=self._s221_progress(), cancel=c)

        def done(r):
            if not r.get('ok'):
                self._s221_log([(f'\nЗавантаження не завершено: {r.get("error")}\n', 'warn')])
                return
            self._s221_log([('\nАрхів завантажено\n', 'h'), f'{r["path"]}\nSHA-256: {r["sha256"]}\nрозмір: {r["size"]:,} байт\n'
                            .replace(',', ' '), (r.get('attribution', '') + '\n', 'muted')])
            if self.messagebox.askyesno('JuriMetrics', 'Архів завантажено. Імпортувати його зараз (із фільтрами на цій сторінці)?'):
                self._s221_run_import(r['path'], source_url=url)
        self._j22('Завантаження архіву', job, done, page='sources22', lane='s221')

    # ── 3. Імпорт ──
    def _s221_sync_all(self):
        all_on = bool(self._s221_all.get())
        for cb in getattr(self, '_s221_kind_checks', []):
            cb.configure(state='disabled' if all_on else 'normal')
        lbl = getattr(self, '_s221_scope', None)
        if lbl is not None:
            kinds = [t for k, t in JK_CHOICES if self._s221_kinds[k].get()]
            lbl.configure(text='Обсяг імпорту: ' + ('УСІ категорії (великий імпорт)' if all_on else
                                                    (', '.join(kinds) if kinds else 'не вибрано жодної категорії')),
                          fg=ORANGE if (all_on or not kinds) else INK)

    def _s221_selected_years(self) -> list[str]:
        ys = [y for y, v in getattr(self, '_s221_year_vars', {}).items() if v.get()]
        ys += [y.strip() for y in self._s221_years.get().replace(';', ',').split(',') if y.strip().isdigit() and len(y.strip()) == 4]
        return sorted(set(ys))

    def _s221_filters(self) -> dict:
        """Фільтри імпорту. «Усі категорії» — лише явним перемикачем; без вибору категорій імпорт не починається."""
        all_on = bool(getattr(self, '_s221_all', None) and self._s221_all.get())
        kinds = [k for k, v in self._s221_kinds.items() if v.get()]
        years = self._s221_selected_years()
        if not all_on and not kinds:
            raise ValueError('Не вибрано жодної категорії: позначте потрібні види судочинства або явно увімкніть «Усі категорії».')
        self.settings['v221_import_kinds'] = kinds
        self.settings['v23_import_all_kinds'] = all_on
        self.settings['v221_import_years'] = ', '.join(years)
        self.settings['v221_keep_raw'] = bool(self._s221_keep_raw.get())
        self.save_settings()
        f = {}
        if kinds and not all_on:
            f['justice_kind_keys'] = kinds
        if years:
            f['years'] = years
        return f

    def _s221_import(self):
        name = self.filedialog.askopenfilename(title='Архів відкритих даних ЄДРСР (edrsr_data_<рік>.zip)',
                                               filetypes=[('Архів / CSV', '*.zip *.csv *.tsv'), ('Усі файли', '*.*')])
        if name:
            self._s221_run_import(name)

    def _s221_run_import(self, path, source_url=''):
        corpus = self.corpus22
        try:
            filters = self._s221_filters()
        except ValueError as exc:
            self.notify(str(exc), 'warn', seconds=10)
            return
        keep_raw = bool(self._s221_keep_raw.get())
        uid = self.user_id
        from jurimetrics_ai.legal22.connector import import_official, report_text, resolve_filters

        def job(c):
            f = resolve_filters(path, filters)
            rep = import_official(corpus, path, filters=f, source_url=source_url, progress=self._s221_progress(), cancel=c,
                                  keep_raw=keep_raw, owner_id=None)
            return rep

        def done(rep):
            lines = [('\nЗвіт імпорту\n', 'h')] + [ln + '\n' for ln in report_text(rep)]
            self._s221_log(lines)
            self._s221_refresh_cards()
            if rep.get('ok'):
                self.notify(f'Імпорт завершено: додано {rep["counts"]["added"]}, оновлено {rep["counts"]["updated"]}.', 'ok')
        self._j22('Імпорт офіційного архіву', job, done, page='sources22', lane='s221')

    # ── 4. Індекс ──
    def _s221_rebuild(self):
        corpus = self.corpus22
        from jurimetrics_ai.legal22.diagnostics import rebuild_index

        def done(r):
            p = r['pipeline']
            self._s221_log([('\nПеребудова індексу\n', 'h'),
                            f'оброблено зараз: {p["processed"]} з {p["total"]} (помилок {p["errors"]}, {p["seconds"]} с, режим {p["mode"]}); '
                            f'оброблених текстів усього: {r["processed_total"]}; документів у FTS: {r["fts_rows"]}; '
                            f'зіставлень «норма → категорія»: {r["category_map"]["mappings"]}\n',
                            ('Індекс узгоджений.\n', 'ok') if r['fts_consistent'] else ('FTS містить менше документів, ніж оброблено — '
                                                                                         'повторіть перебудову.\n', 'warn')])
            self._s221_refresh_cards()
        self._j22('Перебудова індексу', lambda c: rebuild_index(corpus, cancel=c, progress=self._s221_progress()), done,
                  page='sources22', lane='s221')

    # ── 5. Перевірка ──
    def _s221_check(self):
        corpus = self.corpus22
        uid = self.user_id

        def job(c):
            prep = corpus.prepare(process=False, include_legacy=False)
            return {'prep': prep, 'health': corpus.health(uid), 'integrity': corpus.db.integrity(quick=True)}

        def done(r):
            h = r['health']
            lines = [('\nПеревірка бази\n', 'h')]
            for n_ in r['prep'].get('notes', []):
                lines.append((n_ + '\n', 'ok'))
            for c_ in h['checks']:
                lines.append(((' ✓ ' if c_['ok'] else ' ✗ ') + c_['title'] + ': ', 'ok' if c_['ok'] else 'err' if c_['severity'] == 'high'
                              else 'warn'))
                lines.append(c_['detail'] + '\n')
                if c_.get('action'):
                    lines.append((f'     → {c_["action"]}\n', 'muted'))
            ig = r['integrity']
            lines.append((f'Цілісність SQLite: {"OK" if ig.get("ok") else "ПОМИЛКА"}\n', 'ok' if ig.get('ok') else 'err'))
            self._s221_log(lines)
            self._s221_refresh_cards()
        self._j22('Перевірка бази', job, done, page='sources22', lane='s221')

    # ── 6. Якість ──
    def _s221_quality(self):
        corpus = self.corpus22

        def done(q):
            ov, bl = q['overview'], q['blocking']
            lines = [('\nЯкість даних\n', 'h'),
                     f'рішень: {ov["total"]}; офіційні метадані: {ov["confirmed_sources"]}; з повним текстом: {ov["with_text"]}; з визначеним '
                     f'результатом: {ov["classified"]}; перевірено експертом: {ov["expert_outcomes"]}\n']
            for b in bl[:10]:
                lines.append(f'  {b["field"]}: бракує в {b.get("missing", 0)} ({b.get("share", 0):.0%}) — {b["impact"]}\n')
            self._s221_log(lines)
        self._j22('Якість даних', lambda c: corpus.quality(self.user_id), done, page='sources22', lane='s221')

    # ── 8. Експорт ──
    def _s221_export(self):
        corpus = self.corpus22
        last = ((getattr(self, '_a22_last', None) or {}).get('sample') or {})
        ids = list(last.get('ids') or [])
        scope = f'активна вибірка AI-аналітика ({len(ids)} рішень)'
        if not ids:
            ids = [r['id'] for r in corpus.db.rows("SELECT id FROM decisions WHERE data_level='official_metadata' AND (owner_id IS NULL OR "
                                                    "owner_id=?) ORDER BY id LIMIT 200000", (self.user_id,))]
            scope = f'лише офіційні рішення бази (до 200 000; зараз {len(ids)})'
        if not ids:
            self.notify('У базі немає реальних рішень для експорту.', 'warn')
            return
        path = self.filedialog.asksaveasfilename(title=f'Експорт: {scope}', defaultextension='.xlsx', initialfile='JuriMetrics_v22_1.xlsx',
                                                 filetypes=[('Excel', '*.xlsx')])
        if not path:
            return
        meta = {'Вибірка': scope}

        def done(r):
            if r.get('error'):
                self._s221_log([(f'\nЕкспорт не виконано: {r["error"]}\n', 'warn')])
            else:
                self._s221_log([('\nЕкспорт\n', 'h'), f'{r.get("path")} · рядків: ' +
                                ', '.join(f'{k} — {v}' for k, v in (r.get('rows') or {}).items()) + '\n'])
        self._j22('Експорт в Excel', lambda c: corpus.export(ids, path, meta=meta), done, page='sources22', lane='s221')
