"""«Мої матеріали» v20.3: Збережені справи, Історія, Дослідницькі проєкти, Дані та імпорт (менеджер наборів даних).

Дані та імпорт: CSV/XLSX/JSON/JSONL, тексти рішень (TXT/DOCX/PDF/RTF/HTML), ZIP і теки; відкриті набори ЄДРСР
(data.gov.ua); додавання джерела за URL лише з перевіркою допустимості (без обходу CAPTCHA чи захисту реєстру);
перевірка номерів, ID і посилань; дублікати й оновлення; контроль якості метаданих; журнал походження записів.
Кожен імпорт виконується з перевіреною резервною копією (MigrationGuard): без підтвердженої копії дані не змінюються.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import ui_kit as K
from .runtime import profile_root
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, SURFACE

_KINDS_UK = {'analysis': 'аналіз', 'case': 'справа', 'comparison': 'порівняння', 'report': 'звіт / дослідження', 'search': 'пошук',
             'cohort': 'когорта'}


class MaterialsPagesMixin:
    # ═════════════════════════════ ЗБЕРЕЖЕНІ ═════════════════════════════
    def draw_saved(self):
        tk = self.tk
        self.heading('Збережені справи', 'Збережені рішення, аналізи AI, дослідження та обране. Видно лише вашому локальному акаунту.')
        if not self.user_id:
            K.state_panel(self.content, 'info', 'Ви працюєте як гість',
                          'Аналізи й справи зберігаються в локальному акаунті (окремо для кожного користувача). Обране гостя '
                          'показано нижче.', [('Увійти / зареєструватися', lambda: self.show('account'))])
        else:
            items = self.ai_engine.storage.saved_items(self.user_id)
            self.lbl(self.content, f'Збережене ({len(items)})', size=12, weight='bold', fg=CYAN).pack(anchor='w', pady=(4, 2))
            if items:
                holder = tk.Frame(self.content, bg=BG, height=300)
                holder.pack(fill='x')
                holder.pack_propagate(False)
                tv = K.tree(holder, [('id', '#', 50), ('kind', 'Тип', 130), ('when', 'Збережено', 140), ('title', 'Назва', 560)])
                for it in items[:1000]:
                    tv.insert('', 'end', iid=str(it['id']), values=(it['id'], _KINDS_UK.get(it['kind'], it['kind']),
                                                                    it['created_at'][:16].replace('T', ' '), it['title'][:140]))
                tv.bind('<Double-1>', lambda e: tv.selection() and self.account_open_saved(int(tv.selection()[0])))
                bar = tk.Frame(self.content, bg=BG)
                bar.pack(fill='x', pady=4)
                self.btn(bar, 'Відкрити', lambda: tv.selection() and self.account_open_saved(int(tv.selection()[0])), small=True,
                         primary=True).pack(side='left')
                self.btn(bar, 'Видалити зі збереженого', lambda: self._saved_delete(tv), small=True, kind='danger').pack(side='left', padx=6)
                self.btn(bar, 'Порівняти виділені справи', lambda: self._saved_compare(tv, items), small=True).pack(side='left')
            else:
                K.state_panel(self.content, 'empty', 'Ще нічого не збережено',
                              'Зберігайте справи з пошуку («До обраного») або з картки рішення, аналізи — з AI-аналітика.')
        favs = []
        try:
            favs = self.store.favorites(self.user_id)
        except Exception:  # noqa: BLE001
            pass
        self.lbl(self.content, f'Обране з нотатками ({len(favs)})', size=12, weight='bold', fg=CYAN).pack(anchor='w', pady=(14, 2))
        if favs:
            holder = tk.Frame(self.content, bg=BG, height=200)
            holder.pack(fill='x')
            holder.pack_propagate(False)
            tv2 = K.tree(holder, [('uid', 'Запис', 260), ('note', 'Нотатка', 520), ('when', 'Додано', 140)])
            for i, (uid, note, when) in enumerate(favs[:500]):
                tv2.insert('', 'end', iid=str(i), values=(uid, note or '(без нотатки)', str(when)[:16]))

            def open_fav(_=None):
                sel = tv2.selection()
                if not sel:
                    return
                uid = favs[int(sel[0])][0]
                rec = None
                try:
                    rec = self.shared.record_by_uid(uid)
                except Exception:  # noqa: BLE001
                    rec = None
                if rec is None:
                    self.notify('Запис не знайдено в спільному корпусі (можливо, його видалено зі старої бази).', 'warn')
                else:
                    self.open_record(rec)
            tv2.bind('<Double-1>', open_fav)
        else:
            self.lbl(self.content, 'Немає записів в обраному.', size=9, fg=MUTED).pack(anchor='w')
        if self.user_id:
            reports = self.store.saved_analyses(self.user_id)
            if reports:
                self.lbl(self.content, f'Збережені аналізи v19 ({len(reports)})', size=11, weight='bold', fg=CYAN).pack(anchor='w', pady=(14, 2))
                for report_id, created, narrative, article, _ in reports[:12]:
                    self.lbl(self.content, f'#{report_id}  {created[:16]}  ст. {article} · {narrative[:90]}', size=9, fg=MUTED).pack(anchor='w')

    def _saved_delete(self, tv):
        sel = tv.selection()
        if not sel:
            return
        if not self.messagebox.askyesno('Збережене', f'Видалити {len(sel)} елемент(и) зі збереженого? Самі рішення в базі залишаться.'):
            return
        for s in sel:
            self.ai_engine.storage.delete_saved(self.user_id, int(s))
        self.show('saved')

    def _saved_compare(self, tv, items):
        ids = []
        for s in tv.selection():
            it = next((x for x in items if str(x['id']) == s), None)
            if it and it['kind'] == 'case':
                cid = (it.get('payload') or {}).get('case_id') or it.get('ref')
                if cid:
                    ids.append(int(cid))
        if len(ids) < 2:
            self.notify('Виділіть щонайменше дві збережені справи.', 'info')
            return
        self.compare_basket, self.compare_demo = ids[:6], False
        self.show('compare')

    # ═════════════════════════════ ІСТОРІЯ ═════════════════════════════
    def draw_history(self):
        tk = self.tk
        self.heading('Історія', 'Приватний журнал на цьому комп’ютері, окремо для кожного локального акаунта.')
        self.ai_history_block()
        if self.user_id:
            self.btn(self.content, 'Архівувати мою історію AI', self.account_clear_ai, small=True, kind='danger').pack(anchor='w', pady=(0, 10))
        self.lbl(self.content, 'Пошукові запити', size=12, weight='bold', fg=CYAN).pack(anchor='w', pady=(4, 4))
        controls = tk.Frame(self.content, bg=BG)
        controls.pack(fill='x', pady=(0, 6))
        self.ttk.Checkbutton(controls, text='Зберігати нові пошуки', variable=self.history_enabled, style='JM.TCheckbutton',
                             command=self._history_toggle).pack(side='left')
        self.btn(controls, 'Очистити історію пошуку', self.clear_history, small=True).pack(side='right')
        holder = tk.Frame(self.content, bg=BG, height=280)
        holder.pack(fill='x')
        holder.pack_propagate(False)
        tv = K.tree(holder, [('date', 'Дата', 150), ('query', 'Запит', 420), ('article', 'Норма', 120), ('count', 'Знайдено', 90)])
        history = self.store.history(self.user_id)
        for i, row in enumerate(history):
            tv.insert('', 'end', iid=str(i), values=row)

        def restore(_=None):
            sel = tv.selection()
            if sel:
                selected = history[int(sel[0])]
                self.query.set(selected[1])
                self.article.set(selected[2])
                self.demo.set(False)
                self._last_page = None
                self.show('search')
        tv.bind('<Double-1>', restore)
        self.lbl(self.content, 'Подвійний клік відновлює запит у «Пошуку рішень».', size=9, fg=MUTED).pack(anchor='w', pady=6)

    def _history_toggle(self):
        self.settings['history_enabled'] = bool(self.history_enabled.get())
        self.save_settings()

    # ═════════════════════════════ ДОСЛІДНИЦЬКІ ПРОЄКТИ ═════════════════════════════
    def draw_projects(self):
        tk = self.tk
        self.heading('Дослідницькі проєкти', 'Гіпотези, збережені юриметричні дослідження (з пакетом відтворюваності) і звіти.')
        if not self.user_id:
            K.state_panel(self.content, 'info', 'Потрібен локальний акаунт', 'Проєкти прив’язуються до акаунта.',
                          [('Увійти / зареєструватися', lambda: self.show('account'))])
            return
        form = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        form.pack(fill='x')
        self.lab_title = getattr(self, 'lab_title', None) or tk.StringVar()
        self.lab_hypothesis = getattr(self, 'lab_hypothesis', None) or tk.StringVar()
        self.lbl(form, 'Назва дослідження', size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
        K.entry(form, self.lab_title).pack(fill='x', ipady=5)
        self.lbl(form, 'Гіпотеза (перевірювана, з визначеною когортою)', size=9, fg=MUTED, bg=PANEL).pack(anchor='w', pady=(6, 0))
        K.entry(form, self.lab_hypothesis).pack(fill='x', ipady=5)
        self.btn(form, 'Створити проєкт', self.save_project, small=True, primary=True).pack(anchor='e', pady=(8, 0))
        projects = self.store.projects(self.user_id)
        self.lbl(self.content, f'Проєкти ({len(projects)})', size=12, weight='bold', fg=CYAN).pack(anchor='w', pady=(12, 2))
        for r in projects[:30]:
            self.lbl(self.content, f'#{r[0]}  {r[1]} — {r[2][:140]}', size=10, fg=INK, wraplength=1000, justify='left').pack(anchor='w')
        if not projects:
            self.lbl(self.content, 'Ще немає проєктів.', size=9, fg=MUTED).pack(anchor='w')
        rep = getattr(self, '_jm_report', None)
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x', pady=10)
        if rep is not None:
            self.btn(bar, 'Зберегти поточне юриметричне дослідження', self._project_save_jm, primary=True).pack(side='left')
            self.lbl(bar, f'  {rep.scope[:90]} · n = {rep.n}', size=9, fg=MUTED).pack(side='left')
        else:
            self.lbl(bar, 'Щоб зберегти дослідження, обчисліть індикатори в «Юриметрії».', size=9, fg=MUTED).pack(side='left')
        items = [i for i in self.ai_engine.storage.saved_items(self.user_id) if i['kind'] in ('report', 'cohort')]
        self.lbl(self.content, f'Збережені дослідження ({len(items)})', size=12, weight='bold', fg=CYAN).pack(anchor='w', pady=(8, 2))
        if items:
            holder = tk.Frame(self.content, bg=BG, height=220)
            holder.pack(fill='x')
            holder.pack_propagate(False)
            tv = K.tree(holder, [('id', '#', 50), ('when', 'Збережено', 140), ('title', 'Дослідження', 640)])
            for it in items:
                tv.insert('', 'end', iid=str(it['id']), values=(it['id'], it['created_at'][:16].replace('T', ' '), it['title'][:160]))

            def show_pkg(_=None):
                sel = tv.selection()
                if sel:
                    it = self.ai_engine.storage.saved_item(self.user_id, int(sel[0]))
                    if it:
                        K.show_text_window(self.root, it['title'], json.dumps(it.get('payload'), ensure_ascii=False, indent=1))
            tv.bind('<Double-1>', show_pkg)
            self.lbl(self.content, 'Подвійний клік — пакет відтворюваності (параметри, seed, відбиток даних, ID рішень, результати).',
                     size=9, fg=MUTED).pack(anchor='w')

    def save_project(self):
        try:
            pid = self.store.create_project(self.user_id, self.lab_title.get(), self.lab_hypothesis.get())
            self.lab_title.set('')
            self.lab_hypothesis.set('')
            self.notify(f'Проєкт #{pid} створено.', 'ok')
            self.show('projects')
        except ValueError as exc:
            self.notify(str(exc), 'warn')

    def _project_save_jm(self):
        rep = getattr(self, '_jm_report', None)
        if rep is None or not self.user_id:
            return
        r = rep.result
        title = f'J* = {"—" if r["J"] is None else round(r["J"], 1)} · {rep.scope[:110]}'
        self.ai_engine.storage.save_item(self.user_id, 'report', title, '', rep.reproducibility())
        self.notify('Дослідження збережено з пакетом відтворюваності.', 'ok')
        self.show('projects')

    # ═════════════════════════════ ДАНІ ТА ІМПОРТ ═════════════════════════════
    def draw_data(self):
        tk = self.tk
        self.heading('Дані та імпорт', 'Імпорт рішень лише із законних джерел. Перед кожним імпортом створюється перевірена резервна '
                                       'копія; без неї дані не змінюються. Нічого не завантажується з реєстру автоматично, CAPTCHA '
                                       'чи обмеження доступу не обходяться.')
        try:
            from jurimetrics_ai.autonomous_engine.datasets import DATA_CLASS_UK, DatasetManager
            dm = DatasetManager(self.ai_engine)
            classes = dm.classes()
            h = self.ai_engine.search_service.index_health()
        except Exception as exc:  # noqa: BLE001
            K.state_panel(self.content, 'error', 'Рушій AI недоступний', str(exc))
            return
        tiles = tk.Frame(self.content, bg=BG)
        tiles.pack(fill='x')
        for key, label in DATA_CLASS_UK.items():
            t = tk.Frame(tiles, bg=PANEL, padx=12, pady=8)
            t.pack(side='left', fill='x', expand=True, padx=(0, 8))
            self.lbl(t, str(classes.get(key, 0)), size=17, weight='bold', fg=CYAN if key != 'synthetic' else ORANGE, bg=PANEL).pack(anchor='w')
            self.lbl(t, label, size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
        self.lbl(self.content, 'Класи даних не змішуються: синтетичні (ДЕМО) ніколи не входять у реальну статистику; позначку '
                               '«звірено» ставить користувач у картці рішення після перевірки за першоджерелом.', size=9, fg=MUTED,
                 wraplength=1000, justify='left').pack(anchor='w', pady=(4, 8))
        box = self._block('Імпорт', 'CSV / XLSX / JSON / JSONL (поля: case_number, court, decision_date, text, doc_id, source_url, '
                                    'article…); тексти рішень TXT / DOCX / PDF / RTF / HTML; ZIP; теки. Повторний імпорт оновлює наявні '
                                    'рішення (за ID документа, посиланням або текстом), дублікати не створюються.')
        row = tk.Frame(box, bg=PANEL)
        row.pack(anchor='w', pady=4)
        self.btn(row, 'Файл / ZIP…', lambda: self.data_import('file'), primary=True, tooltip='Ctrl+O').pack(side='left')
        self.btn(row, 'Тека…', lambda: self.data_import('folder')).pack(side='left', padx=6)
        self.btn(row, 'Відкритий набір ЄДРСР (data.gov.ua)…', lambda: self.data_import('file', official=True),
                 tooltip='Файл, завантажений з data.gov.ua (CC BY 4.0, джерело — ДСА України)').pack(side='left')
        self.btn(row, 'Додати джерело за посиланням…', self.data_add_url,
                 tooltip='Лише HTTPS data.gov.ua; перевірка robots.txt; без CAPTCHA/входу').pack(side='left', padx=6)
        row2 = tk.Frame(box, bg=PANEL)
        row2.pack(anchor='w', pady=4)
        self.btn(row2, 'Додати рішення вручну', self.edit_manual_record, small=True).pack(side='left')
        legacy = 0
        try:
            legacy = self.shared.legacy_count()
        except Exception:  # noqa: BLE001
            pass
        self.btn(row2, f'Синхронізувати стару базу v19 ({legacy})', self.ai_sync_legacy, small=True).pack(side='left', padx=6)
        seed = self.store.root / 'data' / 'legal_ai_seed' / 'cases.jsonl'
        if seed.is_file():
            self.btn(row2, '100 реєстрових кандидатів (неповні)', self.import_seed, small=True, kind='ghost').pack(side='left')
        self._data_prog = K.ProgressMeter(box, width=400)
        self._data_prog_lbl = self.lbl(box, '', size=9, fg=MUTED, bg=PANEL)
        box2 = self._block('Контроль якості й походження', 'Перевірка номерів справ, ID документів і посилань, дат, норм, результатів, '
                                                          'повноти текстів і можливих дублікатів. Позначені записи не видаляються.')
        r3 = tk.Frame(box2, bg=PANEL)
        r3.pack(anchor='w', pady=4)
        self.btn(r3, 'Перевірити якість метаданих', self.data_quality, small=True, primary=True).pack(side='left')
        self.btn(r3, 'Журнал імпорту й походження', self.data_batches, small=True).pack(side='left', padx=6)
        self.btn(r3, 'Оновити застарілі профілі', self.data_reindex, small=True,
                 tooltip=f'Профілів, що потребують оновлення: {h["outdated_profile"]}').pack(side='left')
        self.btn(r3, 'Навчити семантичну модель', self.ai_train_semantic, small=True, kind='ghost').pack(side='left', padx=6)
        self.lbl(box2, f'Рішень: {h["cases"]} · повний текст: {h["full_text"]} · короткий опис: {h["short_text"]} · лише метадані: '
                       f'{h["metadata_only"]} · без норми: {h["no_norm"]} · без джерела: {h["no_source"]} · груп можливих дублікатів: '
                       f'{h["possible_duplicates"]} · застарілих профілів: {h["outdated_profile"]}', size=9, fg=MUTED, bg=PANEL,
                 wraplength=980, justify='left').pack(anchor='w')
        self._data_out = tk.Frame(self.content, bg=BG)
        self._data_out.pack(fill='x', pady=6)
        self._block('Законні джерела', 'Відкриті дані ЄДРСР на data.gov.ua (ліцензія CC BY 4.0, зазначайте ДСА України як джерело); '
                                       'файли, отримані за запитом або збережені вами вручну з reyestr.court.gov.ua через браузер. '
                                       'Автоматичне завантаження з реєстру не виконується: реєстр захищено від автоматизованого доступу.')

    def _data_progress(self, msg: str):
        try:
            if not self._data_prog.winfo_ismapped():
                self._data_prog_lbl.pack(anchor='w')
                self._data_prog.pack(anchor='w', pady=(2, 0))
            self._data_prog_lbl.configure(text=str(msg)[:160])
            import re
            m = re.search(r'(\d+)\s*/\s*(\d+)', str(msg))
            if m and int(m.group(2)):
                self._data_prog.set(int(m.group(1)) / int(m.group(2)))
        except (AttributeError, self.tk.TclError):
            pass

    _progress_io = _data_progress

    def data_import(self, kind: str = 'file', *, official: bool = False, path: str | None = None, origin_uri: str = '',
                    origin_kind: str = '', checks: dict | None = None):
        if path is None:
            if kind == 'folder':
                path = self.filedialog.askdirectory(title='Тека з рішеннями (TXT/HTML/RTF/DOCX/PDF/CSV/JSON)')
            else:
                path = self.filedialog.askopenfilename(title='Файл з рішеннями', filetypes=[
                    ('Підтримувані', '*.csv *.tsv *.json *.jsonl *.xlsx *.zip *.txt *.html *.htm *.rtf *.docx *.pdf'), ('Усі файли', '*.*')])
        if not path:
            return
        eng = self.ai_engine
        uid = self.user_id
        prog = self.jobs.progress_cb('io')

        def job():
            from jurimetrics_ai.autonomous_engine.datasets import DatasetManager
            from jurimetrics_ai.autonomous_engine.migration import MigrationGuard
            from .shared_corpus import APP_VERSION
            with MigrationGuard(eng.storage, kind='import', app_version=APP_VERSION,
                                details={'path': str(path), 'official': official}) as guard:
                rep, warnings = DatasetManager(eng).import_file(path, user_id=uid, official=official, origin_uri=origin_uri,
                                                                origin_kind=origin_kind or ('open_data' if official else kind),
                                                                checks=checks, progress=prog)
                guard.details['report'] = rep.as_dict()
            sem = eng.maybe_train_semantic(progress=prog)
            return rep, warnings, sem, guard.backups

        def done(res):
            rep, warnings, sem, backups = res
            msg = rep.summary_uk()
            if sem:
                msg += ' · семантична модель: ' + ('навчена' if sem.get('ready') else sem.get('message', 'не навчена'))
            self.notify(msg, 'ok' if (rep.added or rep.updated) else 'warn', seconds=12)
            details = []
            if rep.messages:
                details += ['Повідомлення імпорту:'] + rep.messages[:30]
            if warnings:
                details += ['', 'Попередження контролю якості:'] + warnings
            if backups:
                details += ['', 'Резервна копія перед імпортом: ' + ', '.join(Path(b).name for b in backups)]
            if self.tab == 'data':
                self.show('data')
                if details:
                    t = K.text_box(self._data_out, height=10)
                    t.insert('end', '\n'.join(details))
                    t.configure(state='disabled')

        def fail(exc, tb):
            self._log_error('import', tb)
            from jurimetrics_ai.autonomous_engine.migration import MigrationBlocked
            if isinstance(exc, MigrationBlocked):
                self.notify(f'Імпорт не виконано: {exc}', 'error', seconds=0)
            else:
                self.notify(f'Імпорт: {exc}', 'error', details=tb)
        self.jobs.submit('io', job, done, fail, label='Імпорт рішень')

    def data_add_url(self):
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Додати джерело за посиланням')
        top.geometry('760x360')
        top.configure(bg=BG)
        self.lbl(top, 'Посилання на файл набору даних (HTTPS):', size=10).pack(anchor='w', padx=12, pady=(12, 4))
        url = tk.StringVar()
        e = K.entry(top, url, width=90)
        e.pack(fill='x', padx=12, ipady=6)
        K.context_menu(e)
        info = self.lbl(top, 'Дозволено: офіційний портал відкритих даних data.gov.ua. Перед завантаженням перевіряються протокол, '
                             'домен, robots.txt і тип вмісту; сторінки входу, CAPTCHA та HTML відхиляються. Реєстр '
                             'reyestr.court.gov.ua автоматично не завантажується.', size=9, fg=MUTED, wraplength=720, justify='left')
        info.pack(anchor='w', padx=12, pady=8)
        res_lbl = self.lbl(top, '', size=10, fg=ORANGE, wraplength=720, justify='left')
        res_lbl.pack(anchor='w', padx=12)

        def check():
            from .dataset_fetch import check_url
            adm = check_url(url.get())
            res_lbl.configure(text=('✓ Посилання допустиме: ' + adm.source_label) if adm.ok else ('✕ ' + ' '.join(adm.reasons)),
                              fg=GREEN if adm.ok else ORANGE)
            return adm

        def go():
            adm = check()
            if not adm.ok:
                return
            u = url.get().strip()
            top.destroy()
            dest = profile_root() / 'downloads'

            def job():
                from .dataset_fetch import fetch
                return fetch(u, dest)

            def done(fr):
                if not fr.ok:
                    self.notify(f'Завантаження не виконано: {fr.error}', 'warn', seconds=0)
                    return
                self.notify(f'Завантажено {fr.size // 1024} КБ (SHA-256 {fr.sha256[:12]}…). Імпорт…', 'info')
                self.data_import('file', official=True, path=fr.path, origin_uri=u, origin_kind='url', checks=fr.checks)
            self.jobs.submit('io', job, done, self.job_error('Завантаження набору даних'), label='Завантаження набору даних')
        bar = tk.Frame(top, bg=BG)
        bar.pack(fill='x', padx=12, pady=12)
        self.btn(bar, 'Перевірити допустимість', check, small=True).pack(side='left')
        self.btn(bar, 'Завантажити й імпортувати', go, small=True, primary=True).pack(side='left', padx=6)
        self.btn(bar, 'Скасувати', top.destroy, small=True, kind='ghost').pack(side='left')

    def data_quality(self):
        eng = self.ai_engine

        def job():
            from jurimetrics_ai.autonomous_engine.datasets import quality_report
            return quality_report(eng.storage, sample=500)

        def done(q):
            if self.tab != 'data':
                return
            out = self._data_out
            for w in out.winfo_children():
                w.destroy()
            self.lbl(out, f'Контроль якості: {q["n"]} рішень · без попереджень: {q["clean_share"]:.0%}', size=12, weight='bold',
                     fg=CYAN).pack(anchor='w')
            if not q['issues']:
                self.lbl(out, 'Проблем не виявлено.', size=10, fg=GREEN).pack(anchor='w')
            else:
                holder = self.tk.Frame(out, bg=BG, height=min(300, 50 + 30 * len(q['issues'])))
                holder.pack(fill='x')
                holder.pack_propagate(False)
                tv = K.tree(holder, [('issue', 'Проблема', 360), ('sev', 'Рівень', 90), ('n', 'Записів', 80), ('share', 'Частка', 80)])
                sev_uk = {'error': 'помилка', 'warn': 'увага', 'info': 'інформація'}
                for i, it in enumerate(q['issues']):
                    tv.insert('', 'end', iid=str(i), values=(it['label'], sev_uk.get(it['severity'], it['severity']), it['count'],
                                                             f'{it["share"]:.0%}'))
                tv.bind('<Double-1>', lambda e: tv.selection() and self.show_case_list(
                    q['issues'][int(tv.selection()[0])]['label'], q['issues'][int(tv.selection()[0])]['case_ids']))
                self.lbl(out, 'Подвійний клік — перелік записів (до 500).', size=9, fg=MUTED).pack(anchor='w')
            for n in q['notes']:
                self.lbl(out, 'ℹ ' + n, size=9, fg=MUTED, wraplength=1000, justify='left').pack(anchor='w')
        self.jobs.submit('io', job, done, self.job_error('Контроль якості'), label='Контроль якості метаданих')

    def data_batches(self):
        from jurimetrics_ai.autonomous_engine.datasets import DatasetManager
        try:
            batches = DatasetManager(self.ai_engine).batches(300)
        except Exception as exc:  # noqa: BLE001
            self.notify(str(exc), 'error')
            return
        top = self.tk.Toplevel(self.root)
        top.title('Журнал імпорту й походження')
        top.geometry('1100x520')
        top.configure(bg=BG)
        tv = K.tree(top, [('id', '#', 40), ('when', 'Початок', 130), ('kind', 'Тип', 80), ('src', 'Джерело', 330), ('add', '+', 45),
                          ('upd', 'Оновл.', 55), ('dup', 'Дубл.', 50), ('err', 'Помилки', 60), ('st', 'Статус', 70),
                          ('sha', 'SHA-256 файла', 160)])
        for b in batches:
            sha = (b['sources'][0]['sha256'][:16] + '…') if b.get('sources') and b['sources'][0].get('sha256') else ''
            tv.insert('', 'end', iid=str(b['id']), values=(b['id'], (b['started_at'] or '')[:16], b['kind'], (b['source'] or '')[-70:],
                                                           b['added'], b['updated'], b['duplicates'], b['errors'], b['status'], sha))
        tv.bind('<Double-1>', lambda e: tv.selection() and K.show_text_window(
            top, f'Пакет імпорту #{tv.selection()[0]}',
            json.dumps(next(b for b in batches if str(b['id']) == tv.selection()[0]), ensure_ascii=False, indent=2, default=str)))

    def data_reindex(self):
        sc = self.shared
        self._ai_run_bg('Оновлення профілів рішень', lambda: sc.upgrade(progress=self._ai_progress),
                        lambda msgs: (self.notify('; '.join(msgs) if msgs else 'Оновлення не потрібне.', 'ok'),
                                      self.tab == 'data' and self.show('data')))

    # ═════════════════════════════ ручний запис (форма замість 7 діалогів) ═════════════════════════════
    def edit_manual_record(self, existing=None):
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Рішення вручну (статус «не перевірено»)')
        top.geometry('760x640')
        top.configure(bg=BG)
        fields = [('case_number', 'Номер справи'), ('article', 'Стаття (напр. ч. 1 ст. 130 КУпАП)'), ('date', 'Дата РРРР-ММ-ДД'),
                  ('court', 'Суд'), ('outcome', 'Результат'), ('url', 'Посилання на першоджерело (HTTPS)')]
        vars_ = {}
        for key, cap in fields:
            self.lbl(top, cap, size=9, fg=MUTED).pack(anchor='w', padx=12, pady=(6, 0))
            vars_[key] = tk.StringVar(value=getattr(existing, key, '') if existing else '')
            K.entry(top, vars_[key], width=80).pack(fill='x', padx=12, ipady=4)
        self.lbl(top, 'Обставини / текст рішення', size=9, fg=MUTED).pack(anchor='w', padx=12, pady=(6, 0))
        txt = K.RichTextInput(top, self.life, height=8, max_chars=12000)
        txt.pack(fill='both', expand=True, padx=12)
        if existing:
            txt.set(existing.circumstances or '')

        def save():
            from .shared_corpus import MANUAL_PREFIX
            manual_uid = None
            if existing is not None and existing.uid.startswith(MANUAL_PREFIX):
                manual_uid = existing.uid[len(MANUAL_PREFIX):]
            try:
                saved = self.store.save_manual_record(case_number=vars_['case_number'].get(), article=vars_['article'].get(),
                                                      circumstances=txt.get(), outcome=vars_['outcome'].get(), date=vars_['date'].get(),
                                                      court=vars_['court'].get(), url=vars_['url'].get(), uid=manual_uid)
            except ValueError as exc:
                self.notify(str(exc), 'warn')
                return
            top.destroy()
            self.notify('Запис збережено (статус «не перевірено»). Оновлюю спільний корпус…', 'ok')
            self.after_legacy_change([MANUAL_PREFIX + saved])
        bar = tk.Frame(top, bg=BG)
        bar.pack(fill='x', padx=12, pady=10)
        self.btn(bar, 'Зберегти', save, primary=True).pack(side='left')
        self.btn(bar, 'Скасувати', top.destroy).pack(side='left', padx=6)
