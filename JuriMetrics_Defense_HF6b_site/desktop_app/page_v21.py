"""JuriMetrics 21.0 — нативні сторінки дослідницької платформи (Tkinter, без вебу всередині вікна).

  Картка справи (Case Intelligence) · Дослідницький діалог · Наукова лабораторія (+ звіти) · Граф знань ·
  Суперечності 2.0 · Розмітка й оцінювання.
Усі тривалі обчислення виконуються у фонових потоках (JobRunner) зі скасуванням; результат застосовується лише
якщо сторінка все ще відкрита (без «застарілих» оновлень)."""
from __future__ import annotations

import json
import threading

from . import ui_kit as K
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

from jurimetrics_ai.research.case_intel import SOURCE_UK

KIND_COLOR = {'decision': '#54bffa', 'court': '#f9c785', 'norm': '#b7a6ff', 'fact': '#76d7b9', 'evidence': '#ff9fb2',
              'procedure': '#9fd3ff', 'argument': '#ffd27a', 'outcome': '#e9f0ff', 'cluster': '#4967de'}
EDGE_COLOR = {'contradiction_candidate': '#ff8a8a', 'different_outcome': '#f9c785', 'similar_circumstances': '#54bffa',
              'cites': '#b7a6ff'}
SECTION_TAG = {'header': '#22324f', 'facts': '#1b3a35', 'positions': '#3a2f1b', 'reasoning': '#2b2547', 'dispositive': '#3d2230'}
CARD_GROUPS = [('requisites', 'Реквізити'), ('structure', 'Структура документа'), ('outcome', 'Результат (резолютивна частина)'),
               ('norms', 'Правові норми'), ('participants', 'Учасники та ролі'), ('procedural', 'Процесуальні обставини'),
               ('established', 'Встановлені факти'), ('claims', 'Усі твердження (джерело)'), ('evidence', 'Докази та статуси'),
               ('chronology', 'Хронологія'), ('unknowns', 'Невідоме / лише твердження сторони'), ('warnings', 'Неповні чи суперечливі дані')]


class ResearchV21Mixin:
    # ═════════════════════════════ спільне ═════════════════════════════
    @property
    def rx(self):
        p = getattr(self, '_rx', None)
        if p is None:
            from jurimetrics_ai.research import ResearchPlatform
            p = ResearchPlatform(self.ai_engine, app_version='21.0')
            self._rx = p
            if p.schema.get('backups'):
                self.notify('Створено дослідницькі таблиці v21; перед цим зроблено перевірену резервну копію бази.', 'ok')
        return p

    def _v21_cancel_flag(self):
        ev = threading.Event()
        self._v21_cancel = ev
        return ev

    def _v21_cancel_button(self, parent):
        def cancel():
            ev = getattr(self, '_v21_cancel', None)
            if ev is not None:
                ev.set()
                self.notify('Скасування… (поточний крок завершиться, результат не буде застосовано)', 'info')
        return self.btn(parent, 'Скасувати обчислення', cancel, small=True)

    def _v21_job(self, lane, fn, done, title, *, page):
        ev = self._v21_cancel_flag()
        owner_id = self.user_id

        def ok(res):
            if ev.is_set() or self.user_id != owner_id:
                self.notify(f'{title}: скасовано.', 'info')
                return
            if self.tab == page:
                done(res)
        self.jobs.submit(lane, lambda: fn(ev.is_set), ok, self.job_error(title), label=title)

    def _v21_text(self, parent, *, height=None):
        t = K.text_box(parent, height=height)
        K.context_menu(t, readonly=True)
        return t

    @staticmethod
    def _v21_write(t, lines, *, tag=None):
        t.configure(state='normal')
        t.delete('1.0', 'end')
        for ln in lines:
            if isinstance(ln, tuple):
                t.insert('end', ln[0] + '\n', ln[1])
            else:
                t.insert('end', str(ln) + '\n', tag or ())
        t.configure(state='disabled')

    def _v21_active_ids(self):
        try:
            ctx = self.rx.assistant.load(f'user{self.user_id}')
        except Exception:  # noqa: BLE001
            return []
        return list((ctx.get('active') or {}).get('ids') or [])

    def _v21_ids_source(self, parent):
        """Вибір набору справ: активна вибірка дослідницького діалогу / збережена когорта / уся база."""
        tk, ttk = self.tk, self.ttk
        row = tk.Frame(parent, bg=BG)
        row.pack(fill='x', pady=(0, 6))
        self.lbl(row, 'Набір справ:', size=10).pack(side='left')
        opts = ['Активна вибірка дослідницького діалогу']
        cohorts = []
        try:
            cohorts = self.rx.lab.cohorts(user_id=self.user_id)
        except Exception:  # noqa: BLE001
            pass
        opts += [f'Когорта №{c["id"]}: {c["name"]} ({c["n"]})' for c in cohorts[:60]]
        opts.append('Уся база (без ДЕМО)')
        var = tk.StringVar(value=opts[0] if self._v21_active_ids() or not cohorts else opts[1])
        ttk.Combobox(row, textvariable=var, values=opts, state='readonly', width=64, style='JM.TCombobox').pack(side='left', padx=6)

        def resolve():
            v = var.get()
            if v.startswith('Активна'):
                return self._v21_active_ids()
            if v.startswith('Когорта'):
                cid = int(v.split('№')[1].split(':')[0])
                return list(self.rx.lab.cohort(cid, user_id=self.user_id)['case_ids'])
            return self.ai_engine.storage.case_ids()
        return row, resolve

    # ═════════════════════════════ CASE INTELLIGENCE ═════════════════════════════
    def draw_case_intel(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Картка справи · Case Intelligence',
                     'Завантажте PDF / DOCX / TXT або вставте текст рішення. Кожен розпізнаний елемент прив’язаний до фрагмента '
                     'тексту: натисніть на нього — фрагмент підсвітиться ліворуч. Автоматичний розбір, ваші виправлення та '
                     'історія змін зберігаються окремо; початковий текст не змінюється.')
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x', pady=(0, 6))
        self.btn(bar, 'Відкрити файл…', self._ci_open_file, primary=True).pack(side='left')
        self.btn(bar, 'Вставити текст…', self._ci_paste).pack(side='left', padx=6)
        num = tk.StringVar()
        self.lbl(bar, 'або справа з бази (№ / id):', size=10).pack(side='left', padx=(12, 4))
        e = K.entry(bar, num, width=18)
        e.pack(side='left', ipady=3)
        K.context_menu(e)
        self.btn(bar, 'Відкрити', lambda: self._ci_from_case(num.get())).pack(side='left', padx=4)
        bar2 = tk.Frame(self.content, bg=BG)
        bar2.pack(fill='x', pady=(0, 6))
        cards = self.rx.cards.cards(user_id=self.user_id, limit=100)
        self._ci_pick = tk.StringVar()
        vals = [f'#{c["id"]} · {c["title"]}' for c in cards]
        self.lbl(bar2, 'Збережені картки:', size=10).pack(side='left')
        cb = ttk.Combobox(bar2, textvariable=self._ci_pick, values=vals, state='readonly', width=48, style='JM.TCombobox')
        cb.pack(side='left', padx=6)
        cb.bind('<<ComboboxSelected>>', lambda e_: self._ci_load(int(self._ci_pick.get().split('·')[0].strip('# '))))
        pw = tk.PanedWindow(self.content, orient='horizontal', bg=BG, sashwidth=6, sashrelief='flat')
        pw.pack(fill='both', expand=True)
        left = tk.Frame(pw, bg=PANEL)
        right = tk.Frame(pw, bg=BG)
        pw.add(left, minsize=260, stretch='always')
        pw.add(right, minsize=300, stretch='always')
        self._ci_doc = K.text_box(left, font_size=10)
        K.context_menu(self._ci_doc, readonly=True)
        for sec, col in SECTION_TAG.items():
            self._ci_doc.tag_configure('sec_' + sec, background=col)
        self._ci_doc.tag_configure('hl', background='#f9c785', foreground='#101626')
        self._ci_doc.tag_raise('hl')
        nb = ttk.Notebook(right)
        nb.pack(fill='both', expand=True)
        f1, f2, f3 = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        nb.add(f1, text='Картка')
        nb.add(f2, text='Схожі справи')
        nb.add(f3, text='Історія змін')
        self._ci_nb = nb
        self._ci_tree = ttk.Treeview(f1, columns=('v', 's'), show='tree headings', style='JM.Treeview', height=14)
        self._ci_tree.heading('#0', text='Елемент')
        self._ci_tree.heading('v', text='Значення / статус')
        self._ci_tree.heading('s', text='Джерело')
        self._ci_tree.column('#0', width=230, minwidth=120)
        self._ci_tree.column('v', width=150, minwidth=80)
        self._ci_tree.column('s', width=120, minwidth=70)
        sb = ttk.Scrollbar(f1, command=self._ci_tree.yview)
        self._ci_tree.configure(yscrollcommand=sb.set)
        acts = tk.Frame(f1, bg=BG)
        acts.pack(side='bottom', fill='x', pady=4)
        sb.pack(side='right', fill='y')
        self._ci_tree.pack(fill='both', expand=True)
        self._ci_tree.bind('<<TreeviewSelect>>', lambda e_: self._ci_select())
        acts2 = tk.Frame(f1, bg=BG)
        acts2.pack(side='bottom', fill='x', before=sb)
        for i, (cap, fn) in enumerate((('Знайти схожі справи', self._ci_similar), ('Підтвердити', lambda: self._ci_mark('confirm')),
                                       ('Позначити помилкою', lambda: self._ci_mark('reject')), ('Змінити значення…', self._ci_set_value),
                                       ('Додати факт з виділеного', self._ci_add_from_selection),
                                       ('Повторний розбір', self._ci_reanalyze))):
            self.btn(acts if i < 3 else acts2, cap, fn, small=True, primary=i == 0).pack(side='left', padx=2, pady=2)
        self._ci_sim = self._v21_text(f2)
        self._ci_hist = self._v21_text(f3)
        self._ci_items = {}
        cur = getattr(self, '_ci_card_id', None)
        if cur and any(c['id'] == cur for c in cards):
            self._ci_load(cur)
        else:
            self._v21_write(self._ci_doc, ['Відкрийте файл, вставте текст або виберіть справу з бази.'])

    def _ci_open_file(self):
        path = self.filedialog.askopenfilename(title='Текст судового рішення', filetypes=[
            ('Документи', '*.pdf *.docx *.txt *.html *.htm *.rtf'), ('Усі файли', '*.*')])
        if not path:
            return
        cards = self.rx.cards
        owner_id = self.user_id

        def job(cancelled):
            from jurimetrics_ai.research.case_intel import extract_text
            text, info = extract_text(path)
            if not text.strip():
                raise ValueError(info['ocr'].get('message') or 'У файлі немає текстового шару; OCR недоступний.')
            if cancelled():
                return None
            return cards.create(text, title=info['name'], source=info, user_id=owner_id)
        self._v21_job('io', job, self._ci_load, 'Розбір документа', page='case_intel')

    def _ci_paste(self):
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Вставити текст рішення')
        top.geometry('760x520')
        top.configure(bg=BG)
        t = K.text_box(top)
        t.configure(state='normal')
        K.context_menu(t)
        t.focus_set()
        row = tk.Frame(top, bg=BG)
        row.pack(fill='x', pady=6)

        def go():
            text = t.get('1.0', 'end').strip()
            if not text:
                return
            top.destroy()
            owner_id = self.user_id
            self._v21_job('io', lambda c: None if c() else self.rx.cards.create(text, source={'kind': 'paste'}, user_id=owner_id),
                          self._ci_load, 'Розбір тексту', page='case_intel')
        self.btn(row, 'Розібрати', go, primary=True).pack(side='left', padx=8)

    def _ci_from_case(self, value):
        value = (value or '').strip()
        if not value:
            return
        st = self.ai_engine.storage
        cid = int(value) if value.isdigit() and st.get_case(int(value), with_text=False) else None
        if cid is None:
            found = st.lookup_case_number(value)
            cid = found[0]['id'] if found else None
        if cid is None:
            self.notify(f'Справу «{value}» у базі не знайдено.', 'warn')
            return
        owner_id = self.user_id
        self._v21_job('io', lambda c: None if c() else self.rx.cards.create_from_case(self.ai_engine, cid, user_id=owner_id), self._ci_load,
                      'Картка справи з бази', page='case_intel')

    def _ci_load(self, card_id):
        self._ci_card_id = card_id
        cards = self.rx.cards
        text = cards.text(card_id, user_id=self.user_id)
        card = cards.effective(card_id, user_id=self.user_id)
        self._ci_card = card
        d = self._ci_doc
        d.configure(state='normal')
        d.delete('1.0', 'end')
        d.insert('1.0', text)
        for s in card['structure']:
            d.tag_add('sec_' + s['section'], f'1.0+{s["start"]}c', f'1.0+{s["end"]}c')
        d.configure(state='disabled')
        tv = self._ci_tree
        tv.delete(*tv.get_children())
        self._ci_items = {}
        for key, title in CARD_GROUPS:
            val = card.get(key)
            node = tv.insert('', 'end', text=title, open=key in ('requisites', 'outcome', 'established', 'evidence', 'warnings'))
            if key == 'requisites':
                for k, v in val.items():
                    iid = tv.insert(node, 'end', text=k, values=(v.get('value', ''), v.get('basis', 'текст')))
                    self._ci_items[iid] = (f'requisites.{k}.value', v)
            elif key == 'outcome':
                iid = tv.insert(node, 'end', text=val.get('label', ''), values=(val.get('code', ''), val.get('basis', '')))
                self._ci_items[iid] = ('outcome.code', val)
            elif isinstance(val, list):
                for i, it in enumerate(val):
                    lab = it.get('label') or it.get('date') or it.get('text') or it.get('mention') or ''
                    v = it.get('value') or it.get('status_label') or it.get('status') or it.get('note') or it.get('quote', '')[:60]
                    v = {'TRUE': 'так', 'FALSE': 'ні', 'UNKNOWN': 'невідомо'}.get(v, v)
                    src = it.get('source_label') or SOURCE_UK.get(it.get('source', ''), it.get('source')) or it.get('section') or it.get('kind', '')
                    mark = {'rejected': ' ✗', 'confirmed': ' ✓'}.get(it.get('human', ''), '') + (' ✎' if it.get('origin') == 'human' else '')
                    iid = tv.insert(node, 'end', text=str(lab)[:80] + mark, values=(str(v)[:80], str(src)))
                    self._ci_items[iid] = (f'{key}.{i}', it)
        hist = cards.history(card_id, user_id=self.user_id)
        self._v21_write(self._ci_hist, [f'{h["at"]} · {h["text"]}' for h in hist] +
                        ['', f'Людських виправлень у чинній картці: {card.get("human_edits", 0)}.'])
        self.notify(f'Картка #{card_id}: {len(card["claims"])} тверджень, {len(card["evidence"])} доказів, '
                    f'результат — {card["outcome"].get("label", "")}.', 'ok')

    def _ci_select(self):
        sel = self._ci_tree.selection()
        if not sel or sel[0] not in self._ci_items:
            return
        _, it = self._ci_items[sel[0]]
        a, b = int(it.get('start', 0) or 0), int(it.get('end', 0) or 0)
        d = self._ci_doc
        d.tag_remove('hl', '1.0', 'end')
        spans = [(a, b)] if b > a else []
        spans += [tuple(x) for x in it.get('spans', [])]
        for x, y in spans:
            d.tag_add('hl', f'1.0+{x}c', f'1.0+{y}c')
        if spans:
            d.see(f'1.0+{spans[0][0]}c')

    def _ci_mark(self, op):
        sel = self._ci_tree.selection()
        if not sel or sel[0] not in self._ci_items:
            self.notify('Виберіть елемент картки.', 'info')
            return
        path, _ = self._ci_items[sel[0]]
        if path.startswith(('requisites', 'outcome')):
            self.notify('Для реквізитів і результату використайте «Змінити значення…».', 'info')
            return
        self.rx.cards.edit(self._ci_card_id, op, path, note='позначено в інтерфейсі', user_id=self.user_id)
        self._ci_load(self._ci_card_id)

    def _ci_set_value(self):
        sel = self._ci_tree.selection()
        if not sel or sel[0] not in self._ci_items:
            self.notify('Виберіть реквізит або результат.', 'info')
            return
        path, it = self._ci_items[sel[0]]
        if not path.startswith(('requisites', 'outcome')):
            path = path + '.value'
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Виправлення')
        top.configure(bg=BG)
        val = tk.StringVar(value=str(it.get('code', it.get('value', '')) if path == 'outcome.code' else it.get('value', '')))
        note = tk.StringVar()
        self.lbl(top, f'Поле: {path}', size=10).pack(anchor='w', padx=10, pady=(10, 2))
        if path == 'outcome.code':
            from jurimetrics_ai.autonomous_engine.outcomes import OUTCOME_LABELS
            self.ttk.Combobox(top, textvariable=val, values=list(OUTCOME_LABELS), state='readonly', width=30,
                              style='JM.TCombobox').pack(padx=10, anchor='w')
        else:
            K.entry(top, val, width=50).pack(padx=10, anchor='w', ipady=3)
        self.lbl(top, 'Пояснення (необов’язково):', size=10).pack(anchor='w', padx=10, pady=(8, 2))
        K.entry(top, note, width=50).pack(padx=10, anchor='w', ipady=3)

        def save():
            self.rx.cards.edit(self._ci_card_id, 'set', path, val.get().strip(), note=note.get(), user_id=self.user_id)
            top.destroy()
            self._ci_load(self._ci_card_id)
        self.btn(top, 'Зберегти виправлення', save, primary=True).pack(anchor='w', padx=10, pady=10)

    def _ci_add_from_selection(self):
        d = self._ci_doc
        try:
            a = len(d.get('1.0', 'sel.first'))
            b = len(d.get('1.0', 'sel.last'))
        except self.tk.TclError:
            self.notify('Виділіть фрагмент тексту ліворуч.', 'info')
            return
        self.rx.cards.edit(self._ci_card_id, 'add', 'claims', {'label': 'Факт, позначений людиною', 'source': 'court_established',
                                                               'source_label': 'позначено людиною', 'start': a, 'end': b},
                           note='додано з виділення', user_id=self.user_id)
        self._ci_load(self._ci_card_id)

    def _ci_reanalyze(self):
        if getattr(self, '_ci_card_id', None):
            self.rx.cards.reanalyze(self._ci_card_id, user_id=self.user_id)
            self._ci_load(self._ci_card_id)

    def _ci_similar(self):
        cid = getattr(self, '_ci_card_id', None)
        if not cid:
            return
        card = self._ci_card
        prim = next((n for n in card['norms'] if n.get('primary')), {})
        own = (self.rx.cards.info(cid, user_id=self.user_id).get('case_id'),)
        q = self.rx.cards.query_text(cid, user_id=self.user_id)

        def job(cancelled):
            self.rx.sync_index()
            return self.rx.retrieval.search(q, code=prim.get('code', ''), article=prim.get('article', ''), part=prim.get('part', ''),
                                            limit=15, exclude_ids=[x for x in own if x])

        def done(res):
            lines = [(f'Після фільтрів норми: {res.counts["after_filters"]}; релевантних: {res.counts["relevant"]}; показано: '
                      f'{res.counts["shown"]}. Лексичний рушій: {res.lexical_engine or "—"}.', 'h'), (res.disclaimer, 'muted')]
            for h in res.hits:
                r = h.row
                lines.append((f'{r["case_number"]} · {r["court"]} · {r["decision_date"]} · результат: {r["outcome_group"]} · '
                              f'оцінка {h.score:.3f}', 'h'))
                lines.append('  внесок: ' + ', '.join(f'{k} {v["contribution"]:.3f}' for k, v in h.contributions.items()))
                if h.matched:
                    lines.append(('  збігається: ' + ', '.join(m['label'] for m in h.matched), 'q'))
                if h.different:
                    lines.append(('  відрізняється: ' + ', '.join(m['label'] for m in h.different), 'warn'))
                if h.missing:
                    lines.append(('  невідомо в рішенні: ' + ', '.join(m['label'] for m in h.missing[:6]), 'muted'))
                for qd in h.evidence_quotes[:3]:
                    lines.append(('  «' + qd['quote'] + '»', 'muted'))
                lines.append(f'  повнота даних: {h.completeness["share"]:.0%}; перевірка: {h.completeness["verification"]}'
                             + (' · ДЕМО' if h.completeness['is_demo'] else ''))
            self._v21_write(self._ci_sim, lines)
            self._ci_nb.select(1)
        self._v21_job('research', job, done, 'Пошук схожих справ', page='case_intel')

    # ═════════════════════════════ ДОСЛІДНИЦЬКИЙ ДІАЛОГ ═════════════════════════════
    def draw_rdialog(self):
        tk = self.tk
        self.heading('Дослідницький діалог', 'Один активний дослідницький контекст: «Знайди справи щодо шахрайства» → «Тепер '
                                             'залиш ті, де використовувалися електронні платежі» → «Порівняй результати судів» → '
                                             '«Чому рішення відрізняються?» → «Побудуй статистику саме цієї вибірки» → '
                                             '«Збережи це як дослідження». Уточнення звужують активну вибірку.')
        self._rd_log = self._v21_text(self.content)
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill='x', pady=6)
        var = tk.StringVar()
        e = K.entry(row, var, width=90)
        e.pack(side='left', fill='x', expand=True, ipady=5)
        K.context_menu(e)
        key = f'user{self.user_id}'

        def send(event=None):
            text = var.get().strip()
            if not text:
                return
            var.set('')
            owner_id = self.user_id
            self._v21_job('ai', lambda c: None if c() else self.rx.assistant.handle(key, text, user_id=owner_id),
                          lambda r: self._rd_show(text, r),
                          'Дослідницький діалог', page='rdialog')
        e.bind('<Return>', send)
        self.btn(row, 'Надіслати', send, primary=True).pack(side='left', padx=6)
        self.btn(row, 'Новий контекст', lambda: (self.rx.assistant.reset(key), self._v21_write(self._rd_log, ['Контекст очищено.'])),
                 small=True).pack(side='left')
        ctx = self.rx.assistant.load(key)
        lines = [(f'Активна вибірка: {(ctx.get("active") or {}).get("n", 0)} рішень · реплік: {len(ctx["turns"])}', 'h')]
        lines += [f'› {t["text"]}  [{t["intent"]}]' for t in ctx['turns'][-12:]]
        self._v21_write(self._rd_log, lines)
        e.focus_set()

    def _rd_show(self, text, res):
        t = self._rd_log
        t.configure(state='normal')
        t.insert('end', f'\n› {text}\n', 'h')
        for ln in res.get('lines', []):
            t.insert('end', ln + '\n')
        t.insert('end', f'[{res["intent"]}] активна вибірка: {res["context"]["active_n"]} · {res["context"]["sample_key"] or ""}\n', 'muted')
        t.configure(state='disabled')
        t.see('end')

    # ═════════════════════════════ НАУКОВА ЛАБОРАТОРІЯ ═════════════════════════════
    def draw_lab(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Наукова лабораторія', 'Дослідницький проєкт → когорта (журнал відбору, відбиток даних) → експеримент '
                                            '(параметри, зерно, версія алгоритму) → відтворення → науковий звіт. Порівняння '
                                            'юридично незіставних справ супроводжується попередженням.')
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill='x')
        projects = self.rx.lab.projects(user_id=self.user_id)
        self._lab_proj = tk.StringVar(value=(f'#{projects[0]["id"]} · {projects[0]["title"]}' if projects else ''))
        self.lbl(top, 'Проєкт:', size=10).pack(side='left')
        ttk.Combobox(top, textvariable=self._lab_proj, values=[f'#{p["id"]} · {p["title"]}' for p in projects], state='readonly',
                     width=50, style='JM.TCombobox').pack(side='left', padx=6)
        self.btn(top, 'Новий проєкт…', self._lab_new_project, small=True).pack(side='left')
        nb = ttk.Notebook(self.content)
        nb.pack(fill='both', expand=True, pady=6)
        f1, f2 = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        nb.add(f1, text='1 · Когорта')
        nb.add(f2, text='2 · Експеримент і звіт')
        form = tk.Frame(f1, bg=BG)
        form.pack(fill='x')
        self._lab_vars = {k: tk.StringVar(value=v) for k, v in (('name', 'Когорта'), ('code', 'КУпАП'), ('article', '130'),
                                                                ('part', '1'), ('instance', 'first'), ('date_from', ''),
                                                                ('date_to', ''), ('include', ''), ('exclude', ''),
                                                                ('editions', ''), ('min_text_len', '0'))}
        labels = {'name': 'Назва', 'code': 'Кодекс', 'article': 'Стаття', 'part': 'Частина', 'instance': 'Інстанція',
                  'date_from': 'Дата від', 'date_to': 'Дата до', 'include': 'Обов’язково (поняття=+/−, через кому)',
                  'exclude': 'Виключити (поняття=+/−)', 'editions': 'Межі редакцій (дати через кому)',
                  'min_text_len': 'Мін. довжина тексту'}
        for i, (k, v) in enumerate(self._lab_vars.items()):
            self.lbl(form, labels[k], size=9, fg=MUTED).grid(row=(i // 4) * 2, column=i % 4, sticky='w', padx=4)
            en = K.entry(form, v, width=30 if k in ('include', 'exclude', 'editions') else 18)
            en.grid(row=(i // 4) * 2 + 1, column=i % 4, sticky='we', padx=4, pady=(0, 6), ipady=2)
            K.context_menu(en)
        self._lab_verified = tk.BooleanVar(value=False)
        self._lab_known = tk.BooleanVar(value=False)
        ttk.Checkbutton(form, text='Лише звірені з першоджерелом', variable=self._lab_verified,
                        style='JM.TCheckbutton').grid(row=6, column=0, sticky='w')
        ttk.Checkbutton(form, text='Лише з відомим результатом', variable=self._lab_known,
                        style='JM.TCheckbutton').grid(row=6, column=1, sticky='w')
        row = tk.Frame(f1, bg=BG)
        row.pack(fill='x', pady=6)
        self.btn(row, 'Сформувати когорту', self._lab_build, primary=True).pack(side='left')
        self.btn(row, 'Зберегти когорту в проєкт', self._lab_save_cohort).pack(side='left', padx=6)
        self.btn(row, 'Довідник понять', self._lab_concepts, small=True).pack(side='left')
        self.btn(row, 'Аудит корпусу', self._lab_audit, small=True).pack(side='left', padx=6)
        self._lab_out = self._v21_text(f1)
        # експеримент
        er = tk.Frame(f2, bg=BG)
        er.pack(fill='x')
        _, self._lab_ids_resolve = None, None
        cohorts = self.rx.lab.cohorts(user_id=self.user_id)
        self._lab_coh = tk.StringVar(value=(f'№{cohorts[0]["id"]}: {cohorts[0]["name"]} ({cohorts[0]["n"]})' if cohorts else ''))
        self.lbl(er, 'Когорта:', size=10).grid(row=0, column=0, sticky='w')
        ttk.Combobox(er, textvariable=self._lab_coh, values=[f'№{c["id"]}: {c["name"]} ({c["n"]})' for c in cohorts], state='readonly',
                     width=46, style='JM.TCombobox').grid(row=0, column=1, columnspan=3, sticky='w', padx=4)
        self._lab_kind = tk.StringVar(value='Гіпотеза: відмінності між групами')
        self.lbl(er, 'Метод:', size=10).grid(row=1, column=0, sticky='w')
        ttk.Combobox(er, textvariable=self._lab_kind, values=['Гіпотеза: відмінності між групами', 'Невизначеність A/B/C'],
                     state='readonly', width=34, style='JM.TCombobox').grid(row=1, column=1, sticky='w', padx=4)
        self._lab_p = {k: tk.StringVar(value=v) for k, v in (('group_by', 'court'), ('features', ''), ('extra', ''),
                                                             ('positive', ''), ('B', '2000'), ('seed', '21'), ('min_n', '5'))}
        cap = {'group_by': 'Групувати за (court/year/edition/instance)', 'features': 'Ознаки страт (порожньо — авто)',
               'extra': 'Додаткові страти (year, edition…)', 'positive': 'Результат для частки', 'B': 'Перестановок / бутстреп B',
               'seed': 'Зерно', 'min_n': 'Мін. справ у страті'}
        for i, (k, v) in enumerate(self._lab_p.items()):
            self.lbl(er, cap[k], size=9, fg=MUTED).grid(row=2 + (i // 4) * 2, column=i % 4, sticky='w', padx=4)
            en = K.entry(er, v, width=22)
            en.grid(row=3 + (i // 4) * 2, column=i % 4, sticky='we', padx=4, pady=(0, 6), ipady=2)
            K.context_menu(en)
        row2 = tk.Frame(f2, bg=BG)
        row2.pack(fill='x', pady=4)
        self.btn(row2, 'Запустити експеримент', self._lab_run, primary=True).pack(side='left')
        self._v21_cancel_button(row2).pack(side='left', padx=6)
        self.btn(row2, 'Відтворити останній', self._lab_reproduce).pack(side='left', padx=6)
        self.btn(row2, 'Справи груп…', self._lab_cases).pack(side='left')
        self.btn(row2, 'Науковий звіт…', self._lab_report).pack(side='left', padx=6)
        pw = tk.PanedWindow(f2, orient='vertical', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True)
        hold = tk.Frame(pw, bg=PANEL)
        self._lab_canvas = tk.Canvas(pw, bg=PANEL, height=170, highlightthickness=0)
        pw.add(self._lab_canvas, minsize=80)
        pw.add(hold, minsize=120)
        self._lab_res = self._v21_text(hold)
        last = getattr(self, '_lab_last', None)
        if last:
            self._lab_render(last)

    def _lab_pid(self):
        v = self._lab_proj.get()
        return int(v.split('·')[0].strip('# ')) if v else None

    def _lab_new_project(self):
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Новий дослідницький проєкт')
        top.configure(bg=BG)
        vs = {k: tk.StringVar() for k in ('title', 'question', 'hypothesis')}
        for k, cap in (('title', 'Назва'), ('question', 'Дослідницьке питання'), ('hypothesis', 'Гіпотеза')):
            self.lbl(top, cap, size=10).pack(anchor='w', padx=10, pady=(8, 2))
            en = K.entry(top, vs[k], width=80)
            en.pack(padx=10, ipady=3)
            K.context_menu(en)

        def save():
            try:
                pid = self.rx.lab.create_project(vs['title'].get(), question=vs['question'].get(), hypothesis=vs['hypothesis'].get(),
                                                 user_id=self.user_id)
            except ValueError as exc:
                self.notify(str(exc), 'warn')
                return
            top.destroy()
            self._lab_proj.set(f'#{pid} · {vs["title"].get()}')
            self.show('lab')
        self.btn(top, 'Створити', save, primary=True).pack(anchor='w', padx=10, pady=10)

    @staticmethod
    def _parse_concepts(s):
        out = {}
        for part in [x.strip() for x in (s or '').split(',') if x.strip()]:
            if '=' in part:
                c, v = part.split('=', 1)
                out[c.strip()] = -1 if v.strip() in ('-', '−', '-1', 'ні', 'no') else 1
            else:
                out[part] = 1
        return out

    def _lab_spec(self):
        from jurimetrics_ai.research.lab import CohortSpec
        v = {k: x.get().strip() for k, x in self._lab_vars.items()}
        return CohortSpec(name=v['name'] or 'Когорта', code=v['code'], article=v['article'], part=v['part'], instance=v['instance'],
                          date_from=v['date_from'], date_to=v['date_to'], include=self._parse_concepts(v['include']),
                          exclude=self._parse_concepts(v['exclude']),
                          edition_boundaries=[x.strip() for x in v['editions'].split(',') if x.strip()],
                          verified_only=bool(self._lab_verified.get()), require_known_outcome=bool(self._lab_known.get()),
                          min_text_len=int(v['min_text_len'] or 0) if v['min_text_len'].isdigit() else 0)

    def _lab_build(self):
        spec = self._lab_spec()

        def done(b):
            self._lab_built = b
            lines = [(f'Когорта «{spec.name}»: {b["n"]} рішень · відбиток даних {b["data_hash"][:16]}…', 'h')]
            lines += [f'  {s["step"]}: {s["n"]}' for s in b['flow']]
            lines += [f'  виключено — {k}: {v}' for k, v in b['excluded'].items()]
            lines += [('Результати: ' + ', '.join(f'{k}: {v}' for k, v in b['outcomes'].items()), 'q')]
            lines += [(w, 'warn') for w in b['warnings']] or [('Попереджень щодо зіставності немає.', 'q')]
            self._v21_write(self._lab_out, lines)
        self._v21_job('research', lambda c: self.rx.lab.build_cohort(spec), done, 'Формування когорти', page='lab')

    def _lab_save_cohort(self):
        b = getattr(self, '_lab_built', None)
        if not b:
            self.notify('Спершу сформуйте когорту.', 'info')
            return
        cid = self.rx.lab.save_cohort(b, project_id=self._lab_pid(), user_id=self.user_id)
        self.notify(f'Когорту №{cid} збережено ({b["n"]} рішень).', 'ok')
        self.show('lab')

    def _lab_audit(self):
        def done(a):
            lines = [(f'Аудит корпусу: {a["n"]} записів', 'h'), 'Класи даних: ' + ', '.join(f'{k}: {v}' for k, v in a['classes'].items()),
                     ('Повнота метаданих:', 'h')]
            lines += [f'  {f}: {d["filled"]} ({(d["share"] or 0):.0%})' for f, d in a['metadata_completeness'].items()]
            lines += [f'Повний текст: {a["full_text"]["with_full_text"]} ({(a["full_text"]["share"] or 0):.0%})',
                      f'Залишкові дублікати: однаковий текст — {a["duplicates"]["identical_text_extra_copies"]}; '
                      f'номер+дата+суд — {a["duplicates"]["same_number_date_court_extra"]}',
                      ('Походження:', 'h')] + [f'  {k}: {v}' for k, v in a['provenance'].items()]
            pd = a.get('personal_data') or {}
            lines.append(('Можливі персональні дані у текстах:', 'h'))
            lines += [(f'  {k}: {v["occurrences"]} збігів у {v["cases"]} справах (приклади id: {v["example_case_ids"][:5]})', 'warn')
                      for k, v in pd.items()] or [('  не виявлено', 'q')]
            lines += [(a.get('personal_data_note', ''), 'muted')] + [(x, 'muted') for x in a['notes']]
            self._v21_write(self._lab_out, lines)
        from jurimetrics_ai.research.integrity import corpus_audit
        self._v21_job('research', lambda c: corpus_audit(self.ai_engine.storage), done, 'Аудит корпусу', page='lab')

    def _lab_concepts(self):
        onto = self.ai_engine.onto
        lines = [f'{c.id:28} {c.role:10} {c.label}' for c in sorted(onto.concepts.values(), key=lambda x: (x.role, x.id))]
        K.show_text_window(self.root, 'Поняття онтології (ідентифікатори для критеріїв)', '\n'.join(lines))

    def _lab_run(self):
        v = self._lab_coh.get()
        if not v:
            self.notify('Немає збереженої когорти.', 'info')
            return
        coh = int(v.split('№')[1].split(':')[0])
        p = {k: x.get().strip() for k, x in self._lab_p.items()}
        kind = 'uncertainty' if self._lab_kind.get().startswith('Невизнач') else 'hypothesis_groups'
        params = {'group_by': p['group_by'] or 'court', 'features': [x.strip() for x in p['features'].split(',') if x.strip()],
                  'extra_strata': [x.strip() for x in p['extra'].split(',') if x.strip()], 'positive': p['positive'],
                  'B': int(p['B'] or 1000), 'seed': int(p['seed'] or 21), 'min_n': int(p['min_n'] or 5)}
        pid = self._lab_pid()

        owner_id = self.user_id
        def job(cancelled):
            return self.rx.lab.run(kind, coh, params, project_id=pid, user_id=owner_id, cancel=cancelled)
        self._v21_job('research', job, self._lab_render, 'Експеримент лабораторії', page='lab')

    def _lab_render(self, res):
        self._lab_last = res
        lines = [(f'Експеримент №{res.get("experiment_id", "—")} · {res["kind"]} · когорта {res["cohort"]["name"]} '
                  f'(n = {res["cohort"]["n"]}) · хеш результату {res["result_hash"][:12]}…', 'h')]
        if res['cohort'].get('data_changed_since_cohort'):
            lines.append(('Дані змінилися після збереження когорти — результат описує поточний стан бази.', 'warn'))
        lines += [(x, 'warn') for x in res['cohort'].get('warnings', [])]
        lines += res.get('explanation', [])
        if res['kind'] == 'hypothesis_groups':
            lines.append(('Можливі фактори змішування (повна варіація між групами):', 'h'))
            lines += [f'  {c["factor"]}: {c["max_total_variation"]:.2f}' + (' ⚠' if c['flag'] else '') for c in res['confounders']]
            lines.append(('Розподіли результатів за групами:', 'h'))
            lines += [f'  {g}: ' + ', '.join(f'{k} {v}' for k, v in d.items()) for g, d in res['distributions'].items()]
            lines += [('Методичні застереження:', 'h')] + [('  ' + m, 'muted') for m in res['method_notes']]
        else:
            lines.append(('Аналіз чутливості:', 'h'))
            for s in res['sensitivity']:
                h = '—' if s['H_Y_given_X'] is None else f'{s["H_Y_given_X"]:.3f}'
                lines.append(f'  {s["variant"]}: H(Y|X) = {h} (N = {s["N_covered"]})')
            lines += [('Межі інтерпретації:', 'h')] + [('  ' + m, 'muted') for m in res['interpretation_limits']]
        self._v21_write(self._lab_res, lines)
        self._lab_chart(res)

    def _lab_chart(self, res):
        c = self._lab_canvas
        c.delete('all')
        w = max(400, c.winfo_width() or 600)
        if res['kind'] == 'hypothesis_groups':
            rr = [r for r in res['standardized_rates'] if r.get('rate') is not None][:8]
            title = f'Стандартизована частка «{res["positive_label"]}» (95 % ДІ)'
            items = [(r['group'], r['rate'], r['ci95']) for r in rr]
        else:
            st = [s for s in res['A_heterogeneity']['strata'] if s['used']][:8]
            hmax = res['A_heterogeneity']['H_max'] or 1
            title = f'H(Y|X=x) у стратах, біти (максимум {hmax:.2f})'
            items = [(s['label'], s['H'] / hmax, None) for s in st]
        c.create_text(10, 12, anchor='w', text=title, fill=INK, font=('Segoe UI', 10, 'bold'))
        left, bw = 230, w - 300
        for i, (lab, v, ci) in enumerate(items):
            y = 30 + i * 17
            c.create_text(10, y + 6, anchor='w', text=str(lab)[:36], fill=MUTED, font=('Segoe UI', 8))
            c.create_rectangle(left, y, left + max(1, bw * v), y + 12, fill=CYAN, outline='')
            if ci:
                c.create_line(left + bw * ci[0], y + 6, left + bw * ci[1], y + 6, fill=INK, width=2)
            c.create_text(left + bw + 8, y + 6, anchor='w', text=f'{v:.0%}' if res['kind'] == 'hypothesis_groups' else f'{v:.2f}',
                          fill=INK, font=('Segoe UI', 8))
        if not items:
            c.create_text(10, 40, anchor='w', text='Немає даних для діаграми (страти / групи замалі).', fill=MUTED)

    def _lab_reproduce(self):
        res = getattr(self, '_lab_last', None)
        if not res or not res.get('experiment_id'):
            self.notify('Немає збереженого експерименту.', 'info')
            return

        def done(r):
            msg = (f'Відтворення №{r["experiment_id"]}: дані ' + ('не змінилися' if r['data_unchanged'] else 'ЗМІНИЛИСЯ') +
                   '; результат ' + ('ідентичний' if r['result_identical'] else 'ВІДРІЗНЯЄТЬСЯ') + '.')
            self.notify(msg, 'ok' if r['data_unchanged'] and r['result_identical'] else 'warn', seconds=10)
        self._v21_job('research', lambda c: self.rx.lab.reproduce(res['experiment_id'], user_id=self.user_id), done, 'Відтворення', page='lab')

    def _lab_cases(self):
        res = getattr(self, '_lab_last', None)
        if not res or res['kind'] != 'hypothesis_groups':
            self.notify('Переглянути справи груп можна після перевірки гіпотези.', 'info')
            return
        st = self.ai_engine.storage
        lines = []
        for g, ids in res['cases_by_group'].items():
            rows = st.get_cases(ids[:200])
            lines.append(f'== {g} ({len(ids)}) ==')
            lines += [f'  #{i} {rows[i]["case_number"]} · {rows[i]["decision_date"]} · {rows[i]["outcome_group"]}' for i in ids[:200] if i in rows]
        K.show_text_window(self.root, 'Вихідні справи груп (id можна відкрити в «Картці справи»)', '\n'.join(lines))

    def _lab_report(self):
        res = getattr(self, '_lab_last', None)
        if not res or not res.get('experiment_id'):
            self.notify('Спершу запустіть і збережіть експеримент.', 'info')
            return
        rep = self.rx.reports.build(res['experiment_id'], user_id=self.user_id)
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Науковий звіт — редагування перед експортом')
        top.geometry('860x620')
        top.configure(bg=BG)
        self.lbl(top, 'Обчислені показники не редагуються; ви можете змінити тему, питання, гіпотезу та додати коментарі.',
                 size=9, fg=MUTED, wraplength=820, justify='left').pack(anchor='w', padx=10, pady=6)
        fields = {}
        for k, cap, init in (('topic', 'Тема', rep['topic']), ('question', 'Дослідницьке питання', rep['question']),
                             ('hypothesis', 'Гіпотеза', rep['hypothesis']), ('interpretation_note', 'Коментар до інтерпретації', ''),
                             ('limitations_note', 'Коментар до обмежень', '')):
            self.lbl(top, cap, size=10).pack(anchor='w', padx=10)
            t = tk.Text(top, height=3, wrap='word', bg=PANEL, fg=INK, insertbackground=INK, relief='flat', font=('Segoe UI', 10))
            t.pack(fill='x', padx=10, pady=(0, 6))
            t.insert('1.0', init or '')
            K.context_menu(t)
            fields[k] = t
        prev = self._v21_text(top, height=8)
        self._v21_write(prev, ['Інтерпретація (обчислено):'] + rep['interpretation'] + ['', 'Обмеження:'] + rep['limitations'][:8])
        row = tk.Frame(top, bg=BG)
        row.pack(fill='x', pady=6)

        def save_and_export():
            edits = {k: t.get('1.0', 'end').strip() for k, t in fields.items()}
            edits = {k: v for k, v in edits.items() if v and v != (rep.get(k) or '')}
            rid = self.rx.reports.save(rep, edits=edits, user_id=self.user_id)
            loaded = self.rx.reports.load(rid, user_id=self.user_id)
            path = self.filedialog.asksaveasfilename(title='Експорт звіту', defaultextension='.html', filetypes=[
                ('HTML', '*.html'), ('Markdown', '*.md'), ('JSON', '*.json'), ('CSV (перелік рішень)', '*.csv'),
                ('Word', '*.docx'), ('Excel', '*.xlsx'), ('PDF', '*.pdf')])
            if not path:
                self.notify(f'Версію звіту {loaded["_version"]} збережено (без експорту).', 'ok')
                return
            try:
                self.rx.reports.export(loaded, path)
                self.notify(f'Звіт (версія {loaded["_version"]}) експортовано: {path}', 'ok')
            except ValueError as exc:
                self.notify(str(exc), 'warn')
        self.btn(row, 'Зберегти версію та експортувати…', save_and_export, primary=True).pack(side='left', padx=10)

    # ═════════════════════════════ ГРАФ ЗНАНЬ ═════════════════════════════
    def draw_graph(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Граф знань', 'Вузли й зв’язки будуються лише зі структурованих даних справ; кожне ребро має пояснення. '
                                   'Колесо миші — масштаб, перетягування — переміщення, клік — вибір і підсвічування групи, '
                                   'подвійний клік по рішенню — картка справи, по групі — розгорнути.')
        _, resolve = self._v21_ids_source(self.content)
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill='x')
        self._kg_kinds = {}
        for k, lab in (('decision', 'рішення'), ('court', 'суди'), ('norm', 'норми'), ('fact', 'факти'), ('evidence', 'докази'),
                       ('procedure', 'процедура'), ('argument', 'аргументи'), ('outcome', 'результати')):
            v = tk.BooleanVar(value=k not in ('procedure',))
            self._kg_kinds[k] = v
            ttk.Checkbutton(row, text=lab, variable=v, style='JM.TCheckbutton', command=self._kg_redraw).pack(side='left')
        q = tk.StringVar()
        self.lbl(row, '  пошук вузла:', size=10).pack(side='left')
        en = K.entry(row, q, width=18)
        en.pack(side='left', ipady=2)
        K.context_menu(en)
        en.bind('<Return>', lambda e: self._kg_search(q.get()))
        self.btn(row, 'Побудувати', lambda: self._kg_build(resolve()), primary=True, small=True).pack(side='left', padx=6)
        pw = tk.PanedWindow(self.content, orient='horizontal', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True, pady=6)
        self._kg_canvas = tk.Canvas(pw, bg=PANEL, highlightthickness=0)
        info = tk.Frame(pw, bg=BG)
        pw.add(self._kg_canvas, minsize=300, stretch='always')
        pw.add(info, minsize=200)
        def first_layout(event, pw_=pw):
            if event.width > 400:
                self._v21_sash(pw_, 0.68)
                pw_.unbind('<Configure>')
        pw.bind('<Configure>', first_layout)
        self._kg_info = self._v21_text(info)
        c = self._kg_canvas
        c.bind('<MouseWheel>', self._kg_zoom)
        c.bind('<Button-4>', lambda e: self._kg_zoom(e, 1.1))
        c.bind('<Button-5>', lambda e: self._kg_zoom(e, 0.9))
        c.bind('<ButtonPress-1>', self._kg_press)
        c.bind('<B1-Motion>', lambda e: c.scan_dragto(e.x, e.y, gain=1))
        c.bind('<Double-Button-1>', self._kg_double)
        if getattr(self, '_kg_graph', None) is not None:
            self.after(50, self._kg_redraw)
        else:
            c.create_text(20, 20, anchor='nw', fill=MUTED, text='Виберіть набір справ і натисніть «Побудувати».')

    def _kg_build(self, ids, *, expand=False):
        if not ids:
            self.notify('Набір справ порожній.', 'info')
            return

        def job(cancelled):
            from jurimetrics_ai.research.knowledge_graph import layout
            g = self.rx.graph(ids, cluster=False if expand else None)
            return g, layout(g, width=1400, height=900)

        def done(res):
            self._kg_graph, self._kg_pos = res
            self._kg_sel = None
            self._kg_zoomf = 1.0
            self._kg_redraw()
            m = self._kg_graph.meta
            self._v21_write(self._kg_info, [(f'Рішень: {m["n_decisions"]}' + (' · ЗГОРНУТО У ГРУПИ' if m.get('clustered') else ''), 'h'),
                                            m.get('hint', ''), 'Вузли: ' + ', '.join(f'{k} {v}' for k, v in m['node_counts'].items()),
                                            'Зв’язки: ' + ', '.join(f'{k} {v}' for k, v in m['edge_counts'].items())])
        self._v21_job('research', job, done, 'Побудова графа знань', page='graph')

    def _kg_redraw(self):
        g = getattr(self, '_kg_graph', None)
        if g is None:
            return
        c = self._kg_canvas
        c.delete('all')
        kinds = {k for k, v in self._kg_kinds.items() if v.get()} | {'cluster'}
        sel = getattr(self, '_kg_sel', None)
        group = (g.neighbors(sel) | {sel}) if sel else set()
        pos = self._kg_fit()
        for e in g.edges:
            a, b = g.nodes[e['source']], g.nodes[e['target']]
            if a['kind'] not in kinds or b['kind'] not in kinds:
                continue
            (x1, y1), (x2, y2) = pos[e['source']], pos[e['target']]
            hot = sel and (e['source'] == sel or e['target'] == sel)
            col = EDGE_COLOR.get(e['type'], '#3a4d70')
            c.create_line(x1, y1, x2, y2, fill=col if (hot or not sel) else '#26324a', width=2 if hot else 1, tags=('edge',))
        for nid, n in g.nodes.items():
            if n['kind'] not in kinds:
                continue
            x, y = pos[nid]
            r = 9 if n['kind'] in ('decision', 'cluster') else 6
            if n['kind'] == 'cluster':
                r = min(26, 8 + n.get('size', 1) ** 0.5 * 2)
            dim = sel and nid not in group
            c.create_oval(x - r, y - r, x + r, y + r, fill='#2a3550' if dim else KIND_COLOR.get(n['kind'], INK),
                          outline=ORANGE if nid == sel else '', width=3, tags=('node', 'n:' + nid))
            if not dim and (n['kind'] in ('decision', 'cluster', 'court', 'outcome') or nid in group):
                c.create_text(x + r + 3, y, anchor='w', text=n['label'][:40], fill=MUTED if dim else INK, font=('Segoe UI', 8))

    def _kg_fit(self):
        """Розміщення вписується у видиму область полотна (з урахуванням масштабу користувача)."""
        c = self._kg_canvas
        c.update_idletasks()
        w, h = max(300, c.winfo_width()), max(240, c.winfo_height())
        xs = [p[0] for p in self._kg_pos.values()] or [0]
        ys = [p[1] for p in self._kg_pos.values()] or [0]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        sx = (w - 160) / ((x1 - x0) or 1)
        sy = (h - 40) / ((y1 - y0) or 1)
        z = getattr(self, '_kg_zoomf', 1.0)
        cx, cy = w / 2, h / 2
        return {k: (cx + ((x - x0) * sx + 20 - cx) * z, cy + ((y - y0) * sy + 20 - cy) * z) for k, (x, y) in self._kg_pos.items()}

    @staticmethod
    def _v21_sash(pw, share):
        try:
            pw.update_idletasks()
            pw.sash_place(0, int(pw.winfo_width() * share), 0)
        except Exception:  # noqa: BLE001 — панель уже закрита
            pass

    def _kg_node_at(self, event):
        c = self._kg_canvas
        x, y = c.canvasx(event.x), c.canvasy(event.y)
        for item in c.find_overlapping(x - 3, y - 3, x + 3, y + 3):
            for t in c.gettags(item):
                if t.startswith('n:'):
                    return t[2:]
        return None

    def _kg_press(self, event):
        self._kg_canvas.scan_mark(event.x, event.y)
        nid = self._kg_node_at(event)
        if nid is None:
            return
        self._kg_sel = nid
        g = self._kg_graph
        n = g.nodes[nid]
        lines = [(f'{n["label"]} · {n["kind"]}', 'h')]
        for k in ('court', 'date', 'outcome', 'verification', 'size'):
            if n.get(k):
                lines.append(f'{k}: {n[k]}')
        lines.append(('Зв’язки з поясненнями:', 'h'))
        for e in g.edges:
            if nid in (e['source'], e['target']):
                other = g.nodes[e['target'] if e['source'] == nid else e['source']]
                lines.append(f'• {e["label"]} → {other["label"][:50]}: {e["explanation"]}')
                if e.get('quote'):
                    lines.append(('   «' + e['quote'] + '»', 'muted'))
        self._v21_write(self._kg_info, lines)
        self._kg_redraw()

    def _kg_zoom(self, event, factor=None):
        if getattr(self, '_kg_graph', None) is None:
            return
        if factor is None:
            factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._kg_zoomf = min(8.0, max(0.2, getattr(self, '_kg_zoomf', 1.0) * factor))
        self._kg_redraw()

    def _kg_search(self, text):
        g = getattr(self, '_kg_graph', None)
        if g is None:
            return
        hits = g.find(text)
        if not hits:
            self.notify('Вузол не знайдено.', 'info')
            return
        self._kg_sel = hits[0]
        self._kg_redraw()
        self.notify(f'Знайдено вузлів: {len(hits)} (виділено перший).', 'info')

    def _kg_double(self, event):
        nid = self._kg_node_at(event)
        if nid is None:
            return
        n = self._kg_graph.nodes[nid]
        if n['kind'] == 'cluster':
            self._kg_build(n['members'], expand=True)
        elif n['kind'] == 'decision':
            cid = n['case_id']
            owner_id = self.user_id
            self._v21_job('io', lambda c: None if c() else self.rx.cards.create_from_case(self.ai_engine, cid, user_id=owner_id),
                          lambda card_id: (setattr(self, '_ci_card_id', card_id), self.show('case_intel')), 'Картка справи',
                          page='graph')

    # ═════════════════════════════ СУПЕРЕЧНОСТІ 2.0 ═════════════════════════════
    def draw_contra2(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Суперечності 2.0', 'Для кожної пари схожих рішень з різними результатами — вісім перевірок (норми, редакція, '
                                         'істотні факти, докази, процедура, інстанція, результати, можливе пояснення) і категорія. '
                                         'Жодна категорія не є висновком про корупцію, неправомірність чи упередженість суду.')
        _, resolve = self._v21_ids_source(self.content)
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill='x')
        thr = tk.StringVar(value='0.6')
        eds = tk.StringVar(value='')
        self.lbl(row, 'Поріг схожості:', size=10).pack(side='left')
        K.entry(row, thr, width=6).pack(side='left', padx=4, ipady=2)
        self.lbl(row, 'Межі редакцій (дати через кому):', size=10).pack(side='left', padx=(10, 2))
        K.entry(row, eds, width=26).pack(side='left', ipady=2)

        def run():
            ids = resolve()
            b = [x.strip() for x in eds.get().split(',') if x.strip()]
            try:
                t = float(thr.get().replace(',', '.'))
            except ValueError:
                t = 0.6
            self._v21_job('research', lambda c: self.rx.contradictions(edition_boundaries=b).scan(ids, min_similarity=t),
                          self._c2_render, 'Аналіз суперечностей', page='contra2')
        self.btn(row, 'Аналізувати', run, primary=True, small=True).pack(side='left', padx=8)
        pw = tk.PanedWindow(self.content, orient='vertical', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True, pady=6)
        top = tk.Frame(pw, bg=BG)
        bot = tk.Frame(pw, bg=BG)
        pw.add(top, minsize=120)
        pw.add(bot, minsize=150)
        self._c2_tree = K.tree(top, [('cat', 'Категорія', 300), ('s', 'Схожість', 70), ('a', 'Справа A', 180), ('b', 'Справа B', 180)],
                               height=8)
        self._c2_tree.bind('<<TreeviewSelect>>', lambda e: self._c2_detail())
        self._c2_txt = self._v21_text(bot)
        if getattr(self, '_c2_last', None):
            self._c2_render(self._c2_last)

    def _c2_render(self, res):
        self._c2_last = res
        tv = self._c2_tree
        tv.delete(*tv.get_children())
        for k, rep in enumerate(res['reports']):
            tv.insert('', 'end', iid=str(k), values=(rep['category_uk'], f'{rep["similarity"]:.2f}' if rep['similarity'] else '—',
                                                     f'{rep["a"]["case_number"]} · {rep["a"]["outcome_group"]}',
                                                     f'{rep["b"]["case_number"]} · {rep["b"]["outcome_group"]}'))
        self._v21_write(self._c2_txt, [(f'Рішень: {res["n_cases"]}; пар із різними результатами та схожістю ≥ {res["min_similarity"]}: '
                                        f'{res["pairs_discordant"]}; показано звітів: {res["reports_shown"]}.', 'h'),
                                       'Категорії: ' + (', '.join(f'{k}: {v}' for k, v in res['categories'].items()) or '—'),
                                       (res['disclaimer'], 'muted'), 'Виберіть пару, щоб побачити звіт.'])

    def _c2_detail(self):
        sel = self._c2_tree.selection()
        if not sel:
            return
        rep = self._c2_last['reports'][int(sel[0])]
        col = {'pass': 'q', 'fail': 'err', 'unknown': 'muted', 'warn': 'warn'}
        lines = [(f'{rep["a"]["case_number"]} ({rep["a"]["court"]}, {rep["a"]["decision_date"]}) ↔ {rep["b"]["case_number"]} '
                  f'({rep["b"]["court"]}, {rep["b"]["decision_date"]})', 'h'), (f'Категорія: {rep["category_uk"]}', 'h')]
        for ch in rep['checks']:
            lines.append((f'{ch["n"]}. {ch["title"]}: {ch["status_uk"]} — {ch["detail"]}', col[ch['status']]))
        lines.append(('За зіставність: ' + (', '.join(rep['pros']) or '—'), 'q'))
        lines.append(('Проти зіставності: ' + (', '.join(rep['cons']) or '—'), 'warn'))
        cp = rep['completeness']
        ev = cp['evidence_determined_share']
        ev_s = '—' if ev is None else f'{ev:.0%}'
        lines.append(f'Повнота: спільно визначені істотні факти {cp["essential_fact_coverage"]:.0%}; визначений стан доказів {ev_s}; '
                     f'повні тексти: {"так" if cp["full_texts"] else "ні"}; перевірка: {", ".join(cp["verification"])}')
        lines.append((rep['disclaimer'], 'muted'))
        self._v21_write(self._c2_txt, lines)

    # ═════════════════════════════ РОЗМІТКА Й ОЦІНЮВАННЯ ═════════════════════════════
    def draw_training(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Розмітка та оцінювання AI', 'Незалежна розмітка пар кількома експертами (результати справ приховано), '
                                                  'погодження розбіжностей, активне навчання і метрики на тестовій частині. '
                                                  'Модель навчається лише на людських мітках.')
        nb = ttk.Notebook(self.content)
        nb.pack(fill='both', expand=True)
        f1, f2, f3 = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        nb.add(f1, text='Розмітка пари')
        nb.add(f2, text='Згода експертів')
        nb.add(f3, text='Оцінювання моделей')
        row = tk.Frame(f1, bg=BG)
        row.pack(fill='x')
        self._tc_ann = tk.StringVar(value=self.settings.get('annotator', self.username if self.user_id else 'експерт_1'))
        self.lbl(row, 'Експерт:', size=10).pack(side='left')
        K.entry(row, self._tc_ann, width=16).pack(side='left', padx=4, ipady=2)
        _, resolve = self._v21_ids_source(f1)
        self.btn(row, 'Запропонувати пари (активне навчання)', lambda: self._tc_suggest(resolve()), primary=True,
                 small=True).pack(side='left', padx=8)
        self._tc_queue = K.tree(f1, [('a', 'Справа A', 90), ('b', 'Справа B', 90), ('p', 'Пріоритет', 70), ('r', 'Чому ця пара', 420)],
                                height=5)
        self._tc_queue.bind('<<TreeviewSelect>>', lambda e: self._tc_open())
        pw = tk.PanedWindow(f1, orient='horizontal', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True, pady=4)
        la, lb = tk.Frame(pw, bg=PANEL), tk.Frame(pw, bg=PANEL)
        pw.add(la, minsize=200, stretch='always')
        pw.add(lb, minsize=200, stretch='always')
        self._tc_ta, self._tc_tb = self._v21_text(la), self._v21_text(lb)
        form = tk.Frame(f1, bg=BG)
        form.pack(fill='x')
        self._tc_y = tk.IntVar(value=-1)
        for v, cap in ((0, 'незіставні'), (1, 'частково'), (2, 'зіставні')):
            ttk.Radiobutton(form, text=cap, variable=self._tc_y, value=v, style='JM.TRadiobutton').pack(side='left')
        self._tc_same, self._tc_diff, self._tc_err, self._tc_expl = (tk.StringVar() for _ in range(4))
        for cap, var, w in (('однакові обставини', self._tc_same, 18), ('відмінні', self._tc_diff, 18), ('помилка AI', self._tc_err, 14),
                            ('пояснення', self._tc_expl, 24)):
            self.lbl(form, cap + ':', size=9, fg=MUTED).pack(side='left', padx=(8, 2))
            en = K.entry(form, var, width=w)
            en.pack(side='left', ipady=2)
            K.context_menu(en)
        self.btn(form, 'Зберегти мітку', self._tc_save, primary=True, small=True).pack(side='left', padx=8)
        self._tc_agree = self._v21_text(f2)
        r2 = tk.Frame(f2, bg=BG)
        r2.pack(fill='x', pady=4)
        self.btn(r2, 'Оновити згоду', self._tc_agreement, small=True).pack(side='left')
        self._tc_adj = tk.StringVar()
        self.lbl(r2, 'Арбітраж: id A, id B, мітка 0/1/2:', size=10).pack(side='left', padx=(10, 2))
        K.entry(r2, self._tc_adj, width=16).pack(side='left', ipady=2)
        self.btn(r2, 'Погодити', self._tc_adjudicate, small=True).pack(side='left', padx=4)
        self._tc_eval = self._v21_text(f3)
        r3 = tk.Frame(f3, bg=BG)
        r3.pack(fill='x', pady=4)
        self.btn(r3, 'Передати підсумкові мітки в навчання', self._tc_sync, small=True).pack(side='left')
        self.btn(r3, 'Порівняти моделі на тестовій частині', self._tc_compare, primary=True, small=True).pack(side='left', padx=6)
        self._tc_agreement()

    def _tc_suggest(self, ids):
        def done(sug):
            tv = self._tc_queue
            tv.delete(*tv.get_children())
            for s in sug:
                tv.insert('', 'end', values=(s['a'], s['b'], s['priority'], '; '.join(s['reasons'])))
            if not sug:
                self.notify('Немає пар для пропозиції (замало справ або всі розмічено).', 'info')
        self._v21_job('research', lambda c: self.rx.training.suggestions(ids, n=30), done, 'Активне навчання', page='training')

    def _tc_open(self):
        sel = self._tc_queue.selection()
        if not sel:
            return
        a, b = (int(x) for x in self._tc_queue.item(sel[0], 'values')[:2])
        from jurimetrics_ai.autonomous_engine.annotation import outcome_blind_text
        st = self.ai_engine.storage
        for t, cid in ((self._tc_ta, a), (self._tc_tb, b)):
            r = st.get_case(cid) or {}
            self._v21_write(t, [(f'#{cid} · {r.get("case_number", "")} (результат приховано)', 'h'),
                                outcome_blind_text(r.get('text') or '')])
        self._tc_pair = (a, b)
        self._tc_y.set(-1)

    def _tc_save(self):
        pair = getattr(self, '_tc_pair', None)
        if not pair or self._tc_y.get() < 0:
            self.notify('Виберіть пару і мітку зіставності.', 'info')
            return
        try:
            self.rx.training.label(self._tc_ann.get(), pair[0], pair[1], self._tc_y.get(),
                                   same=[x.strip() for x in self._tc_same.get().split(',') if x.strip()],
                                   different=[x.strip() for x in self._tc_diff.get().split(',') if x.strip()],
                                   ai_error=self._tc_err.get(), explanation=self._tc_expl.get())
        except ValueError as exc:
            self.notify(str(exc), 'warn')
            return
        self.settings['annotator'] = self._tc_ann.get()
        self.notify(f'Мітку збережено: пара {pair[0]}–{pair[1]}.', 'ok')
        for v in (self._tc_same, self._tc_diff, self._tc_err, self._tc_expl):
            v.set('')
        self._tc_agreement()

    def _tc_agreement(self):
        ag = self.rx.training.agreement()
        lines = [(f'Розмічено пар: {ag["pairs_labelled"]}; з двома+ експертами: {ag["pairs_multi"]}; експерти: '
                  f'{", ".join(ag["annotators"]) or "—"}; неузгоджених розбіжностей: {ag["open_disagreements"]}', 'h')]
        for k in ag['kappa']:
            lines.append(f'  {k["annotators"][0]} × {k["annotators"][1]}: κ Коена = {k["kappa"]:.3f}, збіг {k["percent_agreement"]:.0%}, '
                         f'спільних пар {k["pairs"]}' if k['kappa'] is not None else f'  {k["annotators"]}: κ не визначено')
        for d in ag['disagreements'][:50]:
            lines.append(((f'  розбіжність {d["case_a"]}–{d["case_b"]}: ' + ', '.join(f'{a}={v}' for a, v in d['labels'].items()) +
                           (' (погоджено)' if d['adjudicated'] else '')), 'muted' if d['adjudicated'] else 'warn'))
        self._v21_write(self._tc_agree, lines)

    def _tc_adjudicate(self):
        try:
            a, b, y = (int(x) for x in self._tc_adj.get().replace(';', ',').split(','))
            self.rx.training.adjudicate(a, b, y, adjudicator=self._tc_ann.get() or 'арбітр')
        except ValueError:
            self.notify('Формат: id A, id B, мітка (0/1/2).', 'warn')
            return
        self._tc_agreement()

    def _tc_sync(self):
        r = self.rx.training.sync_to_training()
        self.notify(f'У конвеєр навчання передано {r["synced"]} підсумкових людських міток ({r["by_basis"]}).', 'ok')

    def _tc_compare(self):
        def done(res):
            lines = [(f'Тестових пар: {res["test_pairs"]} · розміри частин: {res["split"]["sizes"]} · відкинуто через межі груп: '
                      f'{res["split"]["dropped_cross"]}', 'h')]
            lk = res['split'].get('leakage') or {}
            if lk:
                lines.append(f'Перевірка витоку: {"чисто" if lk.get("clean", True) else "ВИЯВЛЕНО ВИТІК"}')
            for name, m in res['models'].items():
                lines.append((name, 'h'))
                if not m.get('n'):
                    lines.append('  ' + m.get('note', 'немає даних'))
                    continue
                cf = m['confusion']

                def f(x):
                    return '—' if x is None else f'{x:.3f}'
                lines.append(f'  n = {m["n"]} (позитивних {m["positives"]}); P = {f(cf["precision"])}, R = {f(cf["recall"])}, '
                             f'F1 = {f(cf["f1"])}; TP {cf["tp"]} FP {cf["fp"]} FN {cf["fn"]} TN {cf["tn"]}')
                lines.append('  ' + ', '.join(f'{k} = {f(m[k])}' for k in ('P@5', 'R@5', 'nDCG@5', 'P@10', 'R@10', 'nDCG@10')))
                cal = m.get('calibration') or {}
                if cal.get('n'):
                    lines.append(f'  калібрування: ECE = {cal["ece"]:.3f}, Brier = {cal["brier"]:.3f}')
                lines.append(f'  швидкість: {m["pairs_per_second"] or 0:.0f} пар/с; пам’ять Python (пік): {m["peak_python_mb"]:.1f} МБ')
                if m.get('warning'):
                    lines.append(('  ' + m['warning'], 'warn'))
            if not res['test_pairs']:
                lines.append(('Тестових пар немає — метрики не показуються (жодних вигаданих відсотків).', 'warn'))
            self._v21_write(self._tc_eval, lines)
        self._v21_job('research', lambda c: self.rx.training.compare_models(self.rx.training.scorers()), done, 'Оцінювання моделей',
                      page='training')


_ = (GREEN, RED, SURFACE, json)
