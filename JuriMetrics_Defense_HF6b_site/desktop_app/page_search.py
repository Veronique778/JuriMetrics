"""Пошук рішень (v20.3): велике універсальне поле, компактні основні фільтри, розгортані розширені параметри,
перегляд результату з поясненням релевантності, відкриття оригіналу й швидкі дії
«Порівняти», «До обраного», «Статистика вибірки».

Пошук виконується у постійному фоновому потоці (смуга ``search`` з політикою «лише останній запит»):
старий запит не може перезаписати результат нового; поки триває пошук, видно індикатор; стан пошуку
зберігається поза віджетами, тож після повернення на сторінку показується останній результат.
"""
from __future__ import annotations

import csv
import webbrowser

from . import ui_kit as K
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, SURFACE

_INSTANCES = [('', 'усі інстанції'), ('first', 'перша'), ('appeal', 'апеляційна'), ('cassation', 'касаційна')]


class SearchPageMixin:
    # ───────────────────────────── стан ─────────────────────────────
    def _search_vars(self):
        if getattr(self, '_sv', None) is None:
            tk = self.tk
            self._sv = {'mode': tk.StringVar(value='auto'), 'instance': tk.StringVar(value=''), 'sort': tk.StringVar(value='relevance'),
                        'strict': tk.BooleanVar(value=False), 'verified': tk.BooleanVar(value=False),
                        'fulltext': tk.BooleanVar(value=False), 'incompat': tk.BooleanVar(value=False),
                        'advanced': tk.BooleanVar(value=False)}
            self._last_page = None
            self._search_page_no = 1
            self.compare_basket: list[int] = []
        return self._sv

    def _outcome_choices(self):
        from jurimetrics_ai.autonomous_engine.outcomes import OUTCOME_LABELS
        return [('', 'будь-який результат'), ('favourable', 'сприятливий для особи')] + \
            [(k, v) for k, v in OUTCOME_LABELS.items() if k != 'unknown']

    def _build_query(self, page: int = 1):
        from jurimetrics_ai.autonomous_engine.search_service import SearchFilters, SearchQuery
        sv = self._search_vars()
        out_txt = self.outcome_filter.get().strip()
        code = next((k for k, v in self._outcome_choices() if v == out_txt), out_txt)
        inst = next((k for k, v in _INSTANCES if v == sv['instance'].get()), sv['instance'].get())
        f = SearchFilters(norm=self.article.get().strip(), strict_norm=sv['strict'].get(), court=self.court_filter.get().strip(),
                          instance=inst, year=self.year_filter.get().strip(), outcome=code, verified_only=sv['verified'].get(),
                          full_text_only=sv['fulltext'].get())
        from jurimetrics_ai.autonomous_engine.search_service import MODE_UK, SORT_UK
        mode = next((k for k, v in MODE_UK.items() if v == sv['mode'].get()), sv['mode'].get() or 'auto')
        sort = next((k for k, v in SORT_UK.items() if v == sv['sort'].get()), sv['sort'].get() or 'relevance')
        return SearchQuery(text=self.query.get().strip(), mode=mode, filters=f, sort=sort, page=page, page_size=50,
                           demo=False, include_incompatible=sv['incompat'].get())

    # ───────────────────────────── сторінка ─────────────────────────────
    def draw_search(self):
        from jurimetrics_ai.autonomous_engine.search_service import MODE_UK, SORT_UK
        tk, ttk = self.tk, self.ttk
        sv = self._search_vars()
        self.lbl(self.content, 'Пошук рішень', size=20, weight='bold').pack(anchor='w')
        box = tk.Frame(self.content, bg=BG)
        box.pack(fill='x', pady=(6, 4))
        self.search_input = tk.Entry(box, textvariable=self.query, font=('Segoe UI', 14), bg=SURFACE, fg=INK, insertbackground=INK,
                                     relief='flat', highlightthickness=1, highlightbackground='#354b70', highlightcolor=CYAN)
        self.search_input.pack(side='left', fill='x', expand=True, ipady=9, padx=(0, 8))
        self.search_input.bind('<Return>', lambda e: self.perform_search())
        K.context_menu(self.search_input)
        self.btn(box, 'Знайти', self.perform_search, primary=True, tooltip='Enter').pack(side='left')
        self.btn(box, 'Запитати AI →', self._search_with_ai, tooltip='Передати запит і фільтри в AI-аналітик').pack(side='left', padx=(8, 0))
        self.lbl(self.content, 'Номер справи (754/1001/23), ID документа ЄДРСР, слова або опис обставин — режим визначається '
                               'автоматично.', size=9, fg=MUTED).pack(anchor='w')
        filt = tk.Frame(self.content, bg=BG)
        filt.pack(fill='x', pady=(8, 2))
        for cap, var, w, tip in (('Норма', self.article, 16, 'Напр.: ч. 1 ст. 130 КУпАП, 185 КК, 286-1'),
                                 ('Суд', self.court_filter, 18, 'Частина назви суду'),
                                 ('Рік', self.year_filter, 9, '2024 або 2022-2024')):
            self.lbl(filt, cap, size=9, fg=MUTED).pack(side='left', padx=(0, 4))
            e = K.entry(filt, var, width=w)
            e.pack(side='left', ipady=5, padx=(0, 10))
            e.bind('<Return>', lambda ev: self.perform_search())
            K.Tooltip(e, tip, self.life)
        self.lbl(filt, 'Результат', size=9, fg=MUTED).pack(side='left', padx=(0, 4))
        oc = ttk.Combobox(filt, textvariable=self.outcome_filter, values=[v for _, v in self._outcome_choices()], width=26,
                          style='JM.TCombobox')
        oc.pack(side='left', padx=(0, 10))
        oc.bind('<<ComboboxSelected>>', lambda e: self.perform_search(save=False))
        self.btn(filt, 'Скинути фільтри', self.search_reset, small=True).pack(side='left')
        adv_btn = self.btn(filt, '▾ Розширені', self._search_toggle_adv, small=True, kind='ghost')
        adv_btn.pack(side='left', padx=6)
        self._adv_btn = adv_btn
        self._adv = tk.Frame(self.content, bg=PANEL, padx=10, pady=6)
        row = tk.Frame(self._adv, bg=PANEL)
        row.pack(fill='x')
        for cap, var, vals, w in (('Режим', sv['mode'], list(MODE_UK.values()), 30), ('Інстанція', sv['instance'], [v for _, v in _INSTANCES], 16),
                                  ('Сортування', sv['sort'], list(SORT_UK.values()), 22)):
            self.lbl(row, cap, size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
            cb = ttk.Combobox(row, textvariable=var, values=vals, state='readonly', width=w, style='JM.TCombobox')
            cb.pack(side='left', padx=(0, 10))
            if not var.get() or var.get() in ('auto', 'relevance'):
                var.set(vals[0])
            cb.bind('<<ComboboxSelected>>', lambda e: self.perform_search(save=False))
        row2 = tk.Frame(self._adv, bg=PANEL)
        row2.pack(fill='x', pady=(6, 0))
        for cap, var in (('лише точні збіги норми', sv['strict']), ('лише звірені з першоджерелом', sv['verified']),
                         ('лише з повним текстом', sv['fulltext']), ('показувати непорівнянні', sv['incompat']),
                         ):
            ttk.Checkbutton(row2, text=cap, variable=var, style='JMP.TCheckbutton',
                            command=lambda: (self._update_header(), self.perform_search(save=False))).pack(side='left', padx=(0, 12))
        if sv['advanced'].get():
            self._adv.pack(fill='x', pady=(4, 2), after=filt)
            adv_btn.configure(text='▴ Розширені')
        # результати + перегляд
        head = tk.Frame(self.content, bg=BG)
        head.pack(fill='x', pady=(8, 4))
        self.results_label = self.lbl(head, 'Результати', size=10, fg=MUTED)
        self.results_label.pack(side='left')
        self._search_act = K.ActivityBar(head, self.life, height=4, bg=BG, width=110)
        self._search_act.pack(side='left', padx=10)
        for cap, fn, tip in (('Статистика вибірки', self.search_stats, 'Статистика за ВСІМА знайденими рішеннями'),
                             ('Порівняти', self.search_compare, 'Виділіть 2+ рішення (Ctrl+клік)'),
                             ('До обраного', self.search_favorite, 'Зберегти виділені рішення'),
                             ('Експорт CSV', self.search_export_csv, 'Ctrl+E')):
            self.btn(head, cap, fn, small=True, tooltip=tip).pack(side='right', padx=(6, 0))
        self._search_notes = tk.Frame(self.content, bg=BG)
        self._search_notes.pack(fill='x')
        pane = tk.PanedWindow(self.content, orient='horizontal', bg=BG, sashwidth=6, bd=0)
        pane.pack(fill='both', expand=True)
        left = tk.Frame(pane, bg=BG)
        right = tk.Frame(pane, bg=BG)
        pane.add(left, minsize=420, stretch='always')
        pane.add(right, minsize=280, stretch='always')
        self.after(60, lambda: pane.winfo_exists() and pane.sash_place(0, int(pane.winfo_width() * 0.62), 1))
        self.table = K.tree(left, [('case', 'Справа', 130), ('date', 'Дата', 82), ('court', 'Суд', 200), ('norm', 'Норма', 110),
                                   ('outcome', 'Результат', 150), ('data', 'Дані', 90)], selectmode='extended')
        self.table.tag_configure('exact', background='#24406a')
        self.table.tag_configure('incompat', foreground='#7b8aa6')
        self.table.bind('<<TreeviewSelect>>', lambda e: self._search_preview())
        self.table.bind('<Double-1>', lambda e: self.open_selected())
        self.table.bind('<Return>', lambda e: self.open_selected())
        pager = tk.Frame(left, bg=BG)
        pager.pack(fill='x', pady=4)
        self.btn(pager, '◀', lambda: self._search_goto(-1), small=True).pack(side='left')
        self._page_lbl = self.lbl(pager, '', size=9, fg=MUTED)
        self._page_lbl.pack(side='left', padx=8)
        self.btn(pager, '▶', lambda: self._search_goto(1), small=True).pack(side='left')
        self._preview = K.text_box(right)
        self._preview_bar = tk.Frame(right, bg=BG)
        self._preview_bar.pack(fill='x', pady=4)
        self.btn(self._preview_bar, 'Картка рішення', self.open_selected, small=True).pack(side='left')
        self.btn(self._preview_bar, 'Відкрити оригінал', self._search_open_original, small=True).pack(side='left', padx=6)
        self._search_rows_by_iid = {}
        if self._last_page is not None:
            self._search_fill(self._last_page)
        else:
            self.perform_search(save=False)

    def _search_toggle_adv(self):
        sv = self._search_vars()
        sv['advanced'].set(not sv['advanced'].get())
        self.show('search')

    def _search_leave(self):
        pass

    # ───────────────────────────── виконання ─────────────────────────────
    def perform_search(self, save=True, page: int = 1):
        self._search_vars()
        try:
            q = self._build_query(page)
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Пошук: {exc}', 'error')
            return
        svc = self.ai_engine.search_service
        self._search_page_no = page
        self._search_set_loading(True)

        def job():
            return svc.search(q)

        def done(res):
            self._last_page = res
            if save and self.history_enabled.get() and (q.text or q.filters.norm):
                try:
                    self.store.save_history(q.text, q.filters.norm, res.found, self.user_id)
                except Exception:  # noqa: BLE001
                    pass
            if self.tab == 'search':
                self._search_set_loading(False)
                self._search_fill(res)

        def fail(exc, tb):
            self._log_error('search', tb)
            if self.tab == 'search':
                self._search_set_loading(False)
                self._search_clear()
                K.state_panel(self._search_notes, 'error', 'Пошук не виконано', f'{exc}. Деталі — у журналі ui_errors.log.',
                              [('Повторити', lambda: self.perform_search(save=False)), ('Скинути фільтри', self.search_reset)])
        self.jobs.submit('search', job, done, fail, label='Пошук рішень')

    def _search_set_loading(self, on: bool):
        try:
            if on:
                self._search_act.start()
                self.results_label.configure(text='Пошук…')
            else:
                self._search_act.stop()
        except (AttributeError, self.tk.TclError):
            pass

    def search_reset(self):
        sv = self._search_vars()
        from jurimetrics_ai.autonomous_engine.search_service import MODE_UK, SORT_UK
        for v in (self.query, self.article, self.court_filter, self.year_filter, self.outcome_filter):
            v.set('')
        sv['mode'].set(MODE_UK['auto'])
        sv['instance'].set(_INSTANCES[0][1])
        sv['sort'].set(SORT_UK['relevance'])
        for k in ('strict', 'verified', 'fulltext', 'incompat'):
            sv[k].set(False)
        self.perform_search(save=False)

    def _search_goto(self, delta: int):
        p = self._last_page
        if p is None:
            return
        target = max(1, min(p.pages, p.page + delta))
        if target != p.page:
            self.perform_search(save=False, page=target)

    def _search_clear(self):
        try:
            for r in self.table.get_children():
                self.table.delete(r)
            for w in self._search_notes.winfo_children():
                w.destroy()
            self._preview.configure(state='normal')
            self._preview.delete('1.0', 'end')
        except (AttributeError, self.tk.TclError):
            pass

    def _search_fill(self, page):
        self._search_clear()
        self._search_rows_by_iid = {}
        self.rows = []
        try:
            tv = self.table
        except AttributeError:
            return
        items = list(page.exact) + list(page.items)
        for it in items:
            iid = f'{"x" if it in page.exact else "r"}{it.case_id}'
            if iid in self._search_rows_by_iid:
                continue
            tags = ('exact',) if it.match in ('exact_number', 'doc_id') or it in page.exact else ()
            if not it.compatible:
                tags = tags + ('incompat',)
            tv.insert('', 'end', iid=iid, tags=tags, values=(
                it.title.replace('№ ', ''), it.decision_date, (it.court or '')[:48], it.norm_label or '—',
                (it.outcome_label or '')[:46], it.verification_uk + (' · ДЕМО' if it.is_demo else '')))
            self._search_rows_by_iid[iid] = it
        found = page.found
        txt = f'Знайдено: {found}' + (f' (точних збігів номера: {len(page.exact)})' if page.exact else '')
        if page.excluded:
            txt += f' · відкинуто як непорівнянні: {page.excluded}'
        txt += f' · база: {page.corpus_size}' + (' · ДЕМО' if page.query.demo else '')
        self.results_label.configure(text=txt)
        self._page_lbl.configure(text=f'сторінка {page.page} з {page.pages}')
        notes = []
        if page.filters_applied:
            notes.append('Фільтри: ' + '; '.join(page.filters_applied))
        notes += page.corrections
        notes += page.notes[:4]
        for n in notes:
            self.lbl(self._search_notes, '• ' + n, size=9, fg=ORANGE if 'Можливо' in n or 'виправ' in n else MUTED, wraplength=1000,
                     justify='left').pack(anchor='w')
        if not found:
            acts = [('Скинути фільтри', self.search_reset)]
            if page.empty_code == 'empty_db':
                acts = [('Підключити ЄДРСР', lambda: self.show('sources23'))]
            elif page.query.text:
                acts.append(('Запитати AI', self._search_with_ai))
            K.state_panel(self._search_notes, 'empty', 'Нічого не знайдено', page.empty_reason or 'Немає рішень за цими умовами.', acts)
        self.status.set(txt)
        children = tv.get_children()
        if children:
            tv.selection_set(children[0])
            tv.focus(children[0])

    # ───────────────────────────── перегляд і дії ─────────────────────────────
    def _search_selected(self) -> list:
        try:
            return [self._search_rows_by_iid[i] for i in self.table.selection() if i in self._search_rows_by_iid]
        except (AttributeError, self.tk.TclError):
            return []

    def _search_preview(self):
        sel = self._search_selected()
        t = self._preview
        t.configure(state='normal')
        t.delete('1.0', 'end')
        if not sel:
            return
        it = sel[0]
        t.insert('end', it.title + ('  · ДЕМО' if it.is_demo else '') + '\n', 'h')
        t.insert('end', f'{it.court or "суд не вказано"} · {it.decision_date or "дата невідома"} · інстанція: '
                        f'{({"first": "перша", "appeal": "апеляційна", "cassation": "касаційна"}).get(it.instance, "невідомо")}\n')
        t.insert('end', f'Норма: {it.norm_label or "не визначено"}' + (f' — {it.norm_note}' if it.norm_note else '') + '\n')
        t.insert('end', f'Результат: {it.outcome_label or "не визначено"}' +
                 (f' (впевненість: {it.outcome_confidence})' if it.outcome_confidence else '') + '\n')
        t.insert('end', f'Дані: {it.verification_uk} · {it.completeness_uk}' + (f' · ID ЄДРСР {it.doc_id}' if it.doc_id else '') + '\n')
        if it.score is not None:
            t.insert('end', f'Оцінка релевантності: {it.score:.3f} (впорядкування, не ймовірність)\n', 'muted')
        if it.reasons:
            t.insert('end', '\nЧому знайдено\n', 'h')
            for r in it.reasons[:8]:
                t.insert('end', '• ' + str(r) + '\n')
        if not it.compatible:
            t.insert('end', '\nПозначено як непорівнянне з умовами запиту.\n', 'warn')
        try:
            text = self.ai_engine.corpus(it.is_demo).text(it.case_id) or ''
        except Exception:  # noqa: BLE001
            text = ''
        if text:
            t.insert('end', '\nФрагмент тексту\n', 'h')
            t.insert('end', text[:1500] + ('…' if len(text) > 1500 else '') + '\n', 'muted')
        else:
            t.insert('end', '\nПовний текст відсутній (лише метадані).\n', 'muted')
        if it.url:
            t.insert('end', '\nОригінал: ', 'muted')
            t.insert('end', it.url + '\n', ('link', 'orig'))
            t.tag_bind('orig', '<Button-1>', lambda e: webbrowser.open(it.url))
        t.configure(state='disabled')

    def open_selected(self):
        sel = self._search_selected()
        if not sel:
            self.notify('Спочатку виберіть рішення у таблиці.', 'info')
            return
        self.open_case_card(sel[0].case_id, demo=sel[0].is_demo, explanation=sel[0].reasons or None)

    def _search_open_original(self):
        sel = self._search_selected()
        if sel and sel[0].url:
            from .ai_chat import _safe_url
            url = _safe_url(sel[0].url)
            if url:
                webbrowser.open(url)
                return
        self.notify('Посилання на оригінал у даних відсутнє (не вигадується).', 'info')

    def search_compare(self):
        sel = self._search_selected()
        if len(sel) < 2:
            self.notify('Виділіть щонайменше два рішення (Ctrl+клік), щоб порівняти.', 'info')
            return
        self.compare_basket = [s.case_id for s in sel][:6]
        self.compare_demo = sel[0].is_demo
        self.show('compare')

    def search_favorite(self):
        sel = self._search_selected()
        if not sel:
            self.notify('Виділіть рішення, щоб додати до обраного.', 'info')
            return
        if not self.user_id:
            self.notify('Збережене прив’язується до локального акаунта. Увійдіть, щоб зберігати.', 'info',
                        action=('Увійти', lambda: self.show('account')))
            return
        st = self.ai_engine.storage
        for it in sel:
            if not it.is_demo:
                st.save_item(self.user_id, 'case', f'Справа {it.title}', str(it.case_id), {'case_id': it.case_id})
        self.notify(f'Додано до збереженого: {sum(1 for s in sel if not s.is_demo)}' +
                    (' (ДЕМО-записи не зберігаються)' if any(s.is_demo for s in sel) else ''), 'ok')

    def search_stats(self):
        p = self._last_page
        if p is None or not p.found:
            self.notify('Спочатку виконайте пошук із результатами.', 'info')
            return
        ids = list(dict.fromkeys([i.case_id for i in p.exact] + list(p.all_ids or [i.case_id for i in p.items])))
        self.stats_preset_ids = (ids, 'Вибірка пошуку: ' + ('; '.join(p.filters_applied) or (p.query.text or 'усі рішення')),
                                 p.query.demo)
        self.show('statistics')

    def search_export_csv(self):
        p = self._last_page
        if p is None or not p.found:
            self.notify('Спочатку виконайте пошук із результатами.', 'info')
            return
        filename = self.filedialog.asksaveasfilename(title='Зберегти результати', defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if not filename:
            return
        ids = list(dict.fromkeys([i.case_id for i in p.exact] + list(p.all_ids or [i.case_id for i in p.items])))
        try:
            rows = self.ai_engine.corpus(p.query.demo).rows(ids)
            with open(filename, 'w', encoding='utf-8-sig', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['case_id', 'case_number', 'doc_id', 'decision_date', 'court', 'instance', 'code', 'article', 'part',
                            'outcome_group', 'verification', 'text_len', 'source_url', 'is_demo'])
                for cid in ids:
                    r = rows.get(cid)
                    if r:
                        from jurimetrics_ai.legal22.export import csv_safe     # фінальний аудит 2026-11-09 (D5)
                        w.writerow([csv_safe(x) for x in (
                                    cid, r.get('case_number'), r.get('doc_id'), r.get('decision_date'), r.get('court'), r.get('instance'),
                                    r.get('primary_code'), r.get('primary_article'), r.get('primary_part'), r.get('outcome_group'),
                                    r.get('verification'), r.get('text_len'), r.get('source_url'), r.get('is_demo'))])
        except OSError as exc:
            self.notify(f'Експорт: {exc}', 'error')
            return
        self.notify(f'CSV збережено: {filename} ({len(ids)} рішень)', 'ok')

    def _search_with_ai(self):
        q = self.query.get().strip()
        art = self.article.get().strip()
        if not q and not art:
            self.notify('Введіть опис події, номер справи або норму.', 'info')
            return
        self.ai_prefill = (q + (f' ({art})' if art and art not in q else '')).strip()
        self.show('ai')
