"""JuriMetrics 22.0 — нативні сторінки (Tkinter): AI-аналітик, База судових рішень, Якість бази, Імпорт ЄДРСР,
Таблиці та експорт, Схожість і калібрування, Невизначеність (JUI), Режими й модулі.

Правила: усі звернення до бази й обчислення — у фонових потоках (JobRunner), інтерфейс оновлюється лише в головному
потоці й лише якщо сторінка та користувач не змінилися; помилки показуються без втрати введеного тексту; графіки
будуються лише з реальних чисел вибірки (порожній стан пояснюється).
"""
from __future__ import annotations

import json
import threading

from . import ui_kit as K
from .charts import ChartCanvas, ChartSpec, Datum, from_counts
from .runtime import profile_root
from .ui_kit import ACCENT, BG, CYAN, FAINT, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

STATUS_COLOR = {'ESTABLISHED_BY_COURT': GREEN, 'NOT_ESTABLISHED': RED, 'DISPUTED': ORANGE, 'SUPPORTED': CYAN, 'ALLEGED': INK,
                'DENIED': MUTED, 'UNKNOWN': FAINT}
CATEGORY_UK = {'': 'усі види судочинства', 'criminal': 'Кримінальне', 'civil': 'Цивільне', 'commercial': 'Господарське',
               'administrative': 'Адміністративне', 'admin_offence': 'Адмінправопорушення'}
LEVEL_UK = {'official_metadata': 'офіційні метадані', 'manual': 'вручну', 'legacy': 'з v20/v21', 'synthetic': 'СИНТЕТИЧНІ'}
TEXT_UK = {'none': 'без тексту', 'official_text': 'офіційний текст', 'user_text': 'текст із файлу', 'manual': 'вручну',
           'legacy': 'з v20/v21', 'synthetic': 'синтетичний'}
SEVERITY_COLOR = {'high': RED, 'medium': ORANGE, 'low': MUTED}


class V22PagesMixin:
    # ═════════════════════════════ спільне ═════════════════════════════
    @property
    def corpus22(self):
        c = getattr(self, '_corpus22', None)
        if c is None:
            from jurimetrics_ai.legal22.corpus import LegalCorpus22
            c = LegalCorpus22(profile_root())
            self._corpus22 = c
            for n in c.db.migration_notes:
                self.notify(n, 'ok')
            try:
                self._v221_autoprepare(c)            # v22.1: фонова підготовка бази (не блокує інтерфейс)
            except Exception:  # noqa: BLE001
                pass
            if c.interrupted_jobs:
                self.notify(f'Знайдено перерваний імпорт ({c.interrupted_jobs}). Його можна продовжити: «Імпорт ЄДРСР» → «Продовжити».',
                            'warn', seconds=0)
        return c

    def _j22(self, title: str, fn, done, *, page: str, lane: str = 'v22', cancellable: bool = True):
        """Фонова задача: fn(cancel_flag) у робочому потоці; done(result) — у головному, лише на тій самій сторінці й акаунті."""
        ev = threading.Event()
        self._v22_cancel = ev
        owner = self.user_id

        def ok(res):
            if ev.is_set():
                self.notify(f'{title}: скасовано.', 'info')
                return
            if self.user_id != owner:
                return                      # результат попереднього користувача не показується новому
            if self.tab == page:
                done(res)
        self.jobs.submit(lane, lambda: fn(ev.is_set), ok, self.job_error(title), label=title)
        return ev

    def _v22_cancel_now(self):
        ev = getattr(self, '_v22_cancel', None)
        if ev is not None:
            ev.set()
            self.notify('Скасування… поточний пакет буде збережено, решту — зупинено.', 'info')

    def _progress_cb(self, lane='v22'):
        cb = self.jobs.progress_cb(lane)

        def f(info):
            if isinstance(info, dict):
                st = info.get('stage', '')
                if 'done' in info and 'total' in info and info['total']:
                    cb(f'{st}: {info["done"]}/{info["total"]}')
                elif 'record' in info:
                    cb(f'{st}: запис {info["record"]} · додано {info.get("inserted", "?")} · повторів {info.get("duplicates", "?")}')
                else:
                    cb(st)
            else:
                cb(str(info))
        return f

    def _txt22(self, parent, *, height=None, size=10):
        t = K.text_box(parent, height=height, font_size=size)
        K.context_menu(t, readonly=True)
        t.tag_configure('h', font=(K.FONT + ' Semibold', size + 1), foreground=CYAN, spacing1=6, spacing3=2)
        t.tag_configure('b', font=(K.FONT + ' Semibold', size))
        t.tag_configure('muted', foreground=MUTED)
        t.tag_configure('ok', foreground=GREEN)
        t.tag_configure('warn', foreground=ORANGE)
        t.tag_configure('err', foreground=RED)
        t.tag_configure('q', foreground=INK, lmargin1=18, lmargin2=18, background=SURFACE)
        t.tag_configure('user', foreground=CYAN, font=(K.FONT + ' Semibold', size), spacing1=10)
        return t

    @staticmethod
    def _write22(t, chunks, *, append=False):
        t.configure(state='normal')
        if not append:
            t.delete('1.0', 'end')
        for c in chunks:
            if isinstance(c, tuple):
                t.insert('end', c[0], c[1])
            else:
                t.insert('end', str(c))
        t.configure(state='disabled')
        if append:
            t.see('end')

    def _md22(self, t, text, *, append=True):
        """Мінімальний markdown: **жирний** → тег b; рядки зберігаються."""
        import re
        chunks = []
        for line in text.split('\n'):
            pos = 0
            for m in re.finditer(r'\*\*(.+?)\*\*', line):
                chunks.append(line[pos:m.start()])
                chunks.append((m.group(1), 'b'))
                pos = m.end()
            chunks.append(line[pos:] + '\n')
        self._write22(t, chunks, append=append)

    def _tile22(self, parent, title, value, sub='', color=INK):
        f = self.tk.Frame(parent, bg=PANEL, padx=14, pady=10)
        self.lbl(f, title, size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
        self.lbl(f, str(value), size=18, weight='bold', fg=color, bg=PANEL).pack(anchor='w')
        if sub:
            self.lbl(f, sub, size=8, fg=FAINT, bg=PANEL, wraplength=140, justify='left').pack(anchor='w', fill='x')
        return f

    def _tiles22(self, parent, items):
        row = self.tk.Frame(parent, bg=BG)
        row.pack(fill='x', pady=(0, 8))
        for i, it in enumerate(items):
            w = self._tile22(row, *it)
            w.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 8, 0))
            row.grid_columnconfigure(i, weight=1, uniform='tiles')
        return row

    def _sortable(self, tv, on_sort):
        for col in tv['columns']:
            tv.heading(col, command=lambda c=col: on_sort(c))

    # ═════════════════════════════ ОГЛЯД (блок корпусу v22) ═════════════════════════════
    def _dash22(self):
        box = self.tk.Frame(self.content, bg=BG)
        box.pack(fill='x', pady=(0, 6))
        self.lbl(box, 'Судові рішення за джерелом', size=11, weight='bold').pack(anchor='w')
        holder = self.tk.Frame(box, bg=BG)
        holder.pack(fill='x')
        self.lbl(holder, 'Завантаження показників…', size=9, fg=MUTED).pack(anchor='w')
        corpus = self.corpus22
        uid = self.user_id or None

        def job(c):
            rows = corpus.db.rows(
                "SELECT data_level, count(*) AS records, sum(has_text) AS texts FROM decisions "
                "WHERE owner_id IS NULL OR owner_id=? GROUP BY data_level", (uid,))
            return {r['data_level']: (r['records'], r['texts']) for r in rows}

        def done(levels):
            for w in holder.winfo_children():
                w.destroy()
            official, official_texts = levels.get('official_metadata', (0, 0))
            legacy, legacy_texts = levels.get('legacy', (0, 0))
            demo, demo_texts = levels.get('synthetic', (0, 0))
            self._tiles22(holder, [('Офіційні метадані', official, 'записів ЄДРСР'),
                                   ('З текстом у ЄДРСР-базі', official_texts, 'серед офіційних записів'),
                                   ('Перенесені з архіву', legacy, f'з повним текстом: {legacy_texts}'),
                                   ('Непідтверджені (поза аналізом)', 0, 'Завжди виключені з вибірки')])
        self._j22('Огляд корпусу', job, done, page='dashboard', lane='v22sum')

    # ═════════════════════════════ AI-АНАЛІТИК 22 ═════════════════════════════
    def draw_ai22(self):
        tk, ttk = self.tk, self.ttk
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill='x')
        self.lbl(top, 'AI-аналітик', size=19, weight='bold').pack(side='left')
        self.lbl(top, 'локальний рушій: правила + онтологія + статистика · без зовнішніх AI-сервісів', size=9, fg=MUTED).pack(
            side='left', padx=12, pady=(8, 0))
        pw = tk.PanedWindow(self.content, orient='horizontal', bg=BG, sashwidth=6, sashrelief='flat', bd=0)
        pw.pack(fill='both', expand=True, pady=(8, 0))
        # ліва колонка: режим, історія
        left = tk.Frame(pw, bg=PANEL, padx=10, pady=10)
        self.lbl(left, 'Режим аналізу', size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
        from jurimetrics_ai.legal22.modes import available_modes
        modes = available_modes(profile_root())
        self._a22_mode = tk.StringVar(value=self.settings.get('v22_mode', 'lightweight'))
        for key, m in modes.items():
            rb = tk.Radiobutton(left, text=m['label'].split(' — ')[0], value=key, variable=self._a22_mode, bg=PANEL, fg=INK,
                                selectcolor=SURFACE, activebackground=PANEL, activeforeground=INK, anchor='w',
                                state='normal' if m['available'] else 'disabled', font=(K.FONT, 9),
                                command=lambda: self._a22_set_mode())
            rb.pack(fill='x')
            if not m['available']:
                K.Tooltip(rb, m.get('reason', 'недоступно'), self.life)
        # V25: ядро завжди працює лише з офіційними даними (analyst.ask примусово official_only=True), тому перемикач, який
        # нічого не змінював, вимкнено й пояснено — раніше він вводив користувача в оману.
        self._a22_official_only = tk.BooleanVar(value=True)
        _oc = ttk.Checkbutton(left, text='ТІЛЬКИ офіційні дані ЄДРСР (завжди)', variable=self._a22_official_only, style='JMP.TCheckbutton')
        _oc.state(['disabled'])
        _oc.pack(anchor='w', pady=(6, 0))
        K.Tooltip(_oc, 'Аналіз, статистика й ШІ використовують лише офіційні метадані ЄДРСР; ручні, архівні й синтетичні записи '
                       'виключені політикою verified-only.', self.life)
        self._a22_synth = tk.BooleanVar(value=False)
        self._a22_synth_check = ttk.Checkbutton(left, text='синтетичні дані: заборонені у production',
                                                 variable=self._a22_synth, style='JMP.TCheckbutton')
        self._a22_synth_check.state(['disabled'])  # verification-only: cannot enable demo
        def _a22_source_changed(*_):
            self._a22_synth.set(False)                      # V24: синтетика не вмикається за жодних налаштувань
            self._a22_synth_check.state(['disabled'])
        self._a22_official_only.trace_add('write', _a22_source_changed)
        _a22_source_changed()
        self.btn(left, 'Новий діалог', self._a22_new, small=True).pack(fill='x', pady=(10, 4))
        self.lbl(left, 'Історія (лише ваш акаунт)', size=9, fg=MUTED, bg=PANEL).pack(anchor='w', pady=(8, 2))
        self._a22_hist = tk.Listbox(left, bg=SURFACE, fg=INK, selectbackground=ACCENT, relief='flat', highlightthickness=0,
                                    font=(K.FONT, 9), activestyle='none')
        self._a22_hist.pack(fill='both', expand=True)
        self._a22_hist.bind('<<ListboxSelect>>', lambda e: self._a22_open_history())
        pw.add(left, minsize=160, width=190)
        # Центр: діалог. Composer is packed BEFORE the growing chat history, so
        # even on a small Windows screen Tk cannot allocate all height to the log.
        # The send/cancel buttons get their OWN row: Text no longer hides them
        # by requesting its default 80-character width (v22.0.0 regression).
        center = tk.Frame(pw, bg=BG)
        examples = (
            'Знайди справи, де водіїв звинувачували у відмові від огляду, але не було достатніх доказів',
            'Статистика результатів за ч. 1 ст. 130 КУпАП у 2025 році',
            'Порівняй практику судів щодо стягнення боргу за позикою',
            'Чоловік заволодів чужими грошима шляхом обману',
            'Водій збив пішохода, потерпілий отримав тяжкі травми, але водій стверджує, що не міг уникнути зіткнення',
            'Водій заперечує відмову від проходження огляду на стан сп’яніння, відеозапису немає. ч.1 ст.130 КУпАП',
            'Якість бази даних',
        )
        ex = tk.Frame(center, bg=BG)
        ex.pack(side='bottom', fill='x', pady=(6, 0))
        self.lbl(ex, 'Приклад:', size=9, fg=MUTED).pack(side='left', padx=(0, 6))
        self._a22_examples = ttk.Combobox(ex, values=examples, state='readonly', width=1)
        self._a22_examples.pack(side='left', fill='x', expand=True)
        self._a22_examples.set('Оберіть приклад запиту…')
        self._a22_examples.bind('<<ComboboxSelected>>', lambda e: self._a22_example(self._a22_examples.get()))

        inp = tk.Frame(center, bg=BG)
        inp.pack(side='bottom', fill='x', pady=(8, 0))
        self._a22_input = tk.Text(inp, height=3, width=1, wrap='word', bg=SURFACE, fg=INK, insertbackground=INK,
                                  relief='flat', font=(K.FONT, 11), padx=10, pady=8, undo=True)
        self._a22_input.pack(fill='x')
        K.context_menu(self._a22_input)
        self._a22_input.bind('<Control-Return>', lambda e: (self._a22_send(), 'break')[1])
        draft = getattr(self, '_a22_draft', '')
        if draft:
            self._a22_input.insert('1.0', draft)
        actions = tk.Frame(inp, bg=BG)
        actions.pack(fill='x', pady=(5, 0))
        self._a22_send_btn = self.btn(actions, 'Надіслати', self._a22_send, primary=True, tooltip='Ctrl+Enter')
        self._a22_send_btn.pack(side='right')
        self._a22_cancel_btn = self.btn(actions, 'Скасувати', self._v22_cancel_now, small=True, kind='ghost')
        self._a22_cancel_btn.pack(side='right', padx=(0, 8))
        self._a22_diag_btn = self.btn(actions, 'Діагностика пошуку', self._a22_diagnostics, small=True,
                                      tooltip='На якому етапі зникають рішення: фактичні числа з бази + перевірка бази')
        self._a22_diag_btn.pack(side='left')
        # V27.0.1: окремий екран аналізу позовної заяви (PDF) — той самий сервіс, що й у вебі
        self._a22_claim_btn = self.btn(actions, 'Позовна заява (PDF)…', self.claim_open, small=True,
                                       tooltip='Завантажити PDF позовної заяви: факти, гіпотези, перевірені джерела або причина відмови')
        self._a22_claim_btn.pack(side='left', padx=(6, 0))
        try:
            self._a23_attach_input(self._a22_input, actions)     # v23: довжина тексту + автозбереження чернетки
        except Exception:  # noqa: BLE001
            pass
        # Pack the log LAST: it takes only the space that remains after input/actions.
        self._a22_log = self._txt22(center, size=11)
        self._a22_log.master.pack_configure(side='top', fill='both', expand=True)
        pw.add(center, minsize=360, width=560)
        # права частина: вкладки
        right = tk.Frame(pw, bg=BG)
        nb = ttk.Notebook(right, style='JM.TNotebook')
        nb.pack(fill='both', expand=True)
        self._a22_tabs = {}
        for key, title in (('law', 'Право'), ('basis', 'Основа даних'), ('facts', 'Факти'), ('evidence', 'Докази'), ('norms', 'Норми'),
                           ('similar', 'Схожі'),
                           ('contra', 'Супереч.'), ('stats', 'Статистика'), ('sources', 'Джерела'), ('diag', 'Діагностика'),
                           ('algo', 'Алгоритм')):
            fr = tk.Frame(nb, bg=PANEL)
            nb.add(fr, text=title)
            if key == 'stats':
                self._a22_chart = ChartCanvas(fr, height=260)
                self._a22_chart.pack(fill='x')
                self._a22_chart.set(None, empty_text='Діаграма з’явиться після аналізу (лише з реальних даних вибірки).')
            if key == 'sources':
                self._a22_src = K.tree(fr, [('tier', 'Рівень збігу', 130), ('doc', 'ID документа', 105), ('court', 'Суд', 200),
                                            ('date', 'Дата', 85), ('outcome', 'Результат', 150), ('level', 'Походження', 110)],
                                       height=8)
                self._a22_src.bind('<Double-1>', lambda e: self._a22_open_source())
            t = self._txt22(fr, size=10)
            self._a22_tabs[key] = t
        self._a22_nb = nb
        pw.add(right, minsize=340, width=480)
        self._a22_refresh_history()
        if not getattr(self, '_a22_last', None):
            self._md22(self._a22_log, '**Напишіть запитання звичайною українською мовою.** Наприклад: «Знайди справи, де водіїв '
                                      'звинувачували у відмові від огляду, але не було достатніх доказів».\n'
                                      'Відповідь містить правову проблему, умови, вибірку, встановлені результати зі статистикою, '
                                      'пояснення розрахунків і джерела; невідоме позначається окремо.', append=False)
        else:
            self._a22_render(self._a22_last, replay=True)

    def _a22_set_mode(self):
        self.settings['v22_mode'] = self._a22_mode.get()
        self.save_settings()

    def _a22_example(self, q):
        self._a22_input.delete('1.0', 'end')
        self._a22_input.insert('1.0', q)
        self._a22_input.focus_set()

    def _a22_new(self):
        self.corpus22.analyst.reset(self.user_id)
        self._a22_last = None
        self._md22(self._a22_log, '**Новий діалог.** Контекст попередніх уточнень скинуто.', append=False)

    def _a22_leave(self):
        try:
            self._a22_draft = self._a22_input.get('1.0', 'end').strip()
        except Exception:  # noqa: BLE001
            pass

    def _a22_send(self):
        q = self._a22_input.get('1.0', 'end').strip()
        if not q:
            self.notify('Введіть запитання.', 'warn')
            return
        # GUI-тест 10.11.2026: повторне «Надіслати» під час аналізу ставило в чергу ДРУГИЙ такий самий аналіз (черга ai22
        # послідовна) — час очікування подвоювався, а «Скасувати» зупиняв лише останній. Поки попередній аналіз не
        # скасовано, новий не приймається.
        prev = getattr(self, '_a22_job_cancel', None)
        if self.jobs.busy('ai22') and prev is not None and not prev.is_set():
            self.notify('Попереднє запитання ще аналізується — дочекайтеся відповіді або натисніть «Скасувати».', 'warn')
            return
        mode = self._a22_mode.get()
        official = bool(self._a22_official_only.get())
        synth = False  # never include synthetic in a real AI answer
        self.settings['v22_official_only'] = official
        self.settings['v22_include_synthetic'] = synth
        self.save_settings()
        self._write22(self._a22_log, [('\nВи: ', 'user'), (q + '\n', 'user'), ('… аналіз триває (фоновий потік)\n', 'muted')],
                      append=True)
        corpus = self.corpus22
        uid = self.user_id

        def job(cancelled):
            text = q + (' (синтетичні дані)' if synth and 'синтетичн' not in q.casefold() else '')
            from jurimetrics_ai.legal23.analyst23 import ask as ask23     # v23: право, 5 рівнів, основа даних, метадані
            return ask23(corpus, text, owner_id=uid, mode=mode, official_only=official)

        def done(res):
            self._a22_input.delete('1.0', 'end')      # поле очищається лише після успішної відповіді
            self._a22_draft = ''
            self.settings['v23_ai_draft'] = ''
            if getattr(self, '_a23_len_lbl', None) is not None:
                try:
                    self._a23_len_lbl.configure(text='0 символів')
                except self.tk.TclError:
                    pass
            self._a22_last = res
            self._a22_render(res)
            self._a22_refresh_history()
        self._a22_job_cancel = self._j22('AI-аналітик', job, done, page='ai22', lane='ai22')

    def _a22_render(self, res, *, replay=False):
        if replay:
            self._write22(self._a22_log, [('Ви: ', 'user'), (res['question'] + '\n', 'user')], append=False)
        self._md22(self._a22_log, res.get('conclusion', ''), append=True)
        try:
            self._a23_render_extra(res)
        except Exception:  # noqa: BLE001 — відповідь v22 з історії не має блоків v23
            pass
        if res.get('clarify'):
            self._write22(self._a22_log, [('Уточнення: ' + ' '.join(res['clarify']) + '\n', 'warn')], append=True)
        T = self._a22_tabs
        desc = res.get('description') or {}
        tiers = res.get('tiers') or {}
        # ── факти: спершу ВАШ опис (завжди, навіть за порожньої видачі), потім — точні збіги ──
        lines = []
        if desc.get('facts'):
            lines.append(('Аналіз вашого опису\n', 'h'))
            for fx in desc['facts']:
                lines.append((f'{fx["label"]}: {fx["status_uk"]}\n', 'b'))
                if fx['positive_sources']:
                    lines.append(f'  стверджує: {", ".join(fx["positive_sources"])}\n')
                if fx['admitted_by']:
                    lines.append((f'  підтверджує сама особа, щодо якої ведеться провадження: {", ".join(fx["admitted_by"])}\n', 'ok'))
                if fx['negative_sources']:
                    lines.append((f'  заперечує: {", ".join(fx["negative_sources"])}\n', 'warn'))
                if fx['supporting_evidence']:
                    lines.append(f'  підтверджується (за описом): {", ".join(fx["supporting_evidence"])}\n')
                lines.append((f'  висновок суду: невідомо (UNKNOWN) — {fx["court_note"]}\n', 'muted'))
                for a in fx['assertions'][:6]:
                    lines.append((f'    «{a["quote"][:140]}» — джерело: {a["source"]}; {a["kind"]}; {a["status"]}' +
                                  (f'; докази: {", ".join(a["evidence"])}' if a['evidence'] else '') + '\n', 'q'))
            if desc.get('contradictions'):
                lines.append(('Суперечності в описі\n', 'h'))
                lines += [(f'  {c}\n', 'warn') for c in desc['contradictions']]
            else:
                lines.append(('Суперечностей в описі не виявлено.\n', 'ok'))
        elif desc:
            lines.append(('Юридично значущих тверджень в описі не розпізнано.\n', 'muted'))
        cond = (res.get('parsed') or {}).get('conditions') or []
        if cond:
            lines.append(('Умови пошуку\n', 'h'))
            lines += [f'  {c["mode"]} · {c["label"]} · {c["want"]}\n' for c in cond]
        if res.get('facts'):
            lines.append((f'Факти в точних збігах (n={res.get("sample", {}).get("n", 0)})\n', 'h'))
            for fp in res['facts']:
                lines.append((fp['label'] + '\n', 'b'))
                for st, v in fp['statuses'].items():
                    lines.append((f'  {v["label"]}: {v["k"]}\n', 'ok' if st == 'ESTABLISHED_BY_COURT' else 'warn' if st in (
                        'DISPUTED', 'NOT_ESTABLISHED') else ()))
                lines.append((f'  не згадано: {fp["not_mentioned"]}\n', 'muted'))
        self._write22(T['facts'], lines or ['Юридичних положень не виявлено.'])
        # ── докази ──
        ev = []
        if desc.get('evidence'):
            ev.append(('Докази у вашому описі\n', 'h'))
            for e in desc['evidence']:
                ev.append((f'{e["label"]}: {e.get("state_uk", e["state"])} ({e.get("basis", "")})\n', 'b'))
                if e.get('linked_facts'):
                    ev.append(f'  підтверджує: {", ".join(e["linked_facts"])}\n')
                if e.get('quote'):
                    ev.append((f'  «{e["quote"][:160]}»\n', 'q'))
        for m_ in desc.get('missing') or []:
            ev.append((f'• {m_}\n', 'muted'))
        if res.get('evidence'):
            ev.append((f'Докази в точних збігах\n', 'h'))
            for e in res['evidence']:
                ev.append((e['label'] + ': ', 'b'))
                ev.append(', '.join(f'{k} — {v}' for k, v in e['states'].items()) + '\n')
        self._write22(T['evidence'], ev or ['Доказів не виявлено ні в описі, ні у вибірці.'])
        # ── норми ──
        nl = []
        if desc.get('norms'):
            nl.append(('Норми у вашому описі\n', 'h'))
            nl += [f'  {n["label"]}\n' for n in desc['norms']]
        fn = res.get('funnel') or {}
        nm = fn.get('norm') or {}
        if nm.get('article'):
            nl.append(('Перевірка норми в базі\n', 'h'))
            nl.append(f'  за текстом рішення (основна норма): {nm.get("text_primary", 0)}; згадується: {nm.get("text_any", 0)}\n')
            nl.append(f'  за категорією ЄДРСР (лише метадані): {nm.get("metadata_by_category", 0)}; необроблені тексти: '
                      f'{nm.get("pending_text_by_category", 0)}\n')
            for mp in (nm.get('category_map') or [])[:8]:
                nl.append((f'  категорія {mp["category_code"]} «{(mp["category_name"] or "")[:90]}» ({mp["method"]})\n', 'muted'))
        for n in res.get('norms') or []:
            nl.append(f'{(("ч. " + n["part"] + " ") if n["part"] else "")}ст. {n["article"]} {n["code"]} — у {n["n"]} точних збігах '
                      f'(основна в {n["primary_n"]})\n')
        self._write22(T['norms'], nl or ['Норм не виявлено.'])
        # ── схожі: точні / потенційні / несумісні ──
        sl = []
        for key, title in (('exact', 'Точні збіги (входять до статистики, якщо результат визначено)'),
                           ('potential', 'Потенційно релевантні — НЕ підтверджені, до статистики не входять'),
                           ('incompatible', 'Юридично несумісні — показано для порівняння, до статистики не входять')):
            items = tiers.get(key) or []
            n_all = tiers.get(f'n_{key}', len(items))
            sl.append((f'{title}: {n_all}\n', 'h'))
            for h in items[:12]:
                sl.append((f'ID {h["doc_id"]} · {h["court"] or "суд не зазначено"} · {h["date"] or "дата невідома"} · '
                           f'{h["outcome_label"]}' + (f' · оцінка {h["score"]:.2f}' if h.get('score') else '') + '\n', 'b'))
                if h.get('similar'):
                    sl.append(('  схоже: ' + '; '.join(h['similar'][:5]) + '\n', 'ok'))
                if h.get('different'):
                    sl.append(('  відмінності / невідоме: ' + '; '.join(h['different'][:4]) + '\n', 'muted'))
                if h.get('incompatible_reasons'):
                    sl.append(('  несумісне: ' + '; '.join(h['incompatible_reasons'][:4]) + '\n', 'warn'))
                if h.get('outcome_quote'):
                    sl.append((f'  резолютивна частина: «{h["outcome_quote"][:200]}»\n', 'q'))
        if not tiers and (res.get('hits') or res.get('unverified')):        # відповіді з історії v22.0.x
            sl.append(('Відповідь попередньої версії (без поділу на рівні збігу)\n', 'muted'))
        self._write22(T['similar'], sl)
        # ── суперечності (у будь-якому режимі) ──
        con = res.get('contradictions') or {}
        cl = []
        if isinstance(con, dict) and 'description' in con:
            cl.append(('Суперечності у вашому описі\n', 'h'))
            cl += [(f'  {c}\n', 'warn') for c in con['description']] or [('  не виявлено\n', 'ok')]
            cc = con.get('cases')
            cl.append(('Точні збіги з протилежними результатами\n', 'h'))
            if isinstance(cc, dict) and cc.get('pairs_similar') is not None:
                cl.append(f'Пар дуже схожих рішень: {cc["pairs_similar"]}; з протилежними результатами: {cc["pairs_opposite"]}\n')
                cl.append((cc.get('formula', '') + '\n', 'muted'))
                cl += [f'  {e["a"]} ↔ {e["b"]} · S={e["S"]:.3f} · {e["a_group"]} / {e["b_group"]}\n' for e in cc.get('examples', [])]
            elif isinstance(cc, dict) and cc.get('error'):
                cl.append((f'  помилка обчислення: {cc["error"]}\n', 'err'))
            else:
                cl.append(('  потрібно щонайменше 2 точні збіги\n', 'muted'))
        elif isinstance(con, dict) and con.get('pairs_similar') is not None:
            cl.append(f'Пар дуже схожих рішень: {con["pairs_similar"]}; з протилежними результатами: {con["pairs_opposite"]}\n')
        self._write22(T['contra'], cl or ['Аналіз суперечностей недоступний для цієї відповіді.'])
        # ── статистика: лише точні збіги з визначеним результатом ──
        rs = res.get('research_stats') or {}
        st = res.get('stats') or {}
        sl = []
        spec = None
        if rs:
            sl.append((f'Знаменник: {rs.get("denominator", "")}\n', 'h'))
            sl.append(f'Точних збігів: {rs.get("n_exact", 0)}; з визначеним результатом: {rs.get("n_known", 0)}; невідомий результат: '
                      f'{rs.get("n_unknown", 0)}\n')
            if rs.get('status'):
                sl.append((rs['status'] + '\n', 'warn'))
            for o in rs.get('outcomes') or []:
                sl.append(f'  {o["label"]}: {o["k"]} з {o["n"]}' + (f' = {o["share"]:.1%} (95 % ДІ {o["ci95"][0]:.1%}–{o["ci95"][1]:.1%})'
                                                                    if 'share' in o else '') + '\n')
            if rs.get('verification'):
                sl.append(('Як визначено результати: ' + '; '.join(f'{k} — {v}' for k, v in rs['verification'].items()) + '\n', 'muted'))
            if rs.get('by_year'):
                sl.append(('За роками\n', 'h'))
                sl += [f'  {y}: ' + ', '.join(f'{k} — {v}' for k, v in d.items()) + '\n' for y, d in rs['by_year'].items()]
            if rs.get('by_court'):
                sl.append(('За судами\n', 'h'))
                sl += [f'  {c}: ' + ', '.join(f'{k} — {v}' for k, v in d.items()) + '\n' for c, d in list(rs['by_court'].items())[:15]]
            h = rs.get('heterogeneity') or {}
            if h:
                sl.append(('Неоднорідність\n', 'h'))
                if h.get('entropy_mm_normalized') is not None:
                    sl.append(f'  H_MM = {h["entropy_mm_normalized"]:.3f} ({h["interpretation"]}); K = {h["K"]}\n')
                sl.append((f'  {h.get("formula", "")}\n', 'muted'))
                hc = h.get('courts') or {}
                if hc.get('cramers_v_corrected') is not None:
                    sl.append(f'  Суди × результат: χ² = {hc["chi2"]}, df = {hc["df"]}, p = {hc["p_value"]}, V Крамера (скор.) = '
                              f'{hc["cramers_v_corrected"]}\n')
                elif hc.get('note'):
                    sl.append((f'  {hc["note"]}\n', 'muted'))
            for d_ in rs.get('different_outcomes') or []:
                sl.append((f'  {d_["a"]} ({d_["a_outcome"]}) ↔ {d_["b"]} ({d_["b_outcome"]}): {d_["note"]}\n', 'muted'))
            if rs.get('disclaimer'):
                sl.append((rs['disclaimer'] + '\n', 'muted'))
            known = [o for o in rs.get('outcomes') or [] if 'share' in o]
            if known:
                spec = ChartSpec(title='Результати точних збігів', x_title='Частка рішень, % (лінія — 95 % ДІ Вілсона)',
                                 y_title='Результат', unit='%', n=rs['n_known'],
                                 data=[Datum(o['label'], o['k'], o['n'], tuple(o['ci95'])) for o in known],
                                 scope=f'вибірка {res["sample"]["id"]}', demo=bool(st.get('synthetic')))
        else:
            for cat, blk in (st.get('by_category') or {}).items():
                sl.append((f'{blk["title"]}: n={blk["n"]}, відомий результат — {blk["n_known"]}\n', 'h'))
                for o in blk['outcomes']:
                    sl.append(f'  {o["label"]}: {o["k"]}/{blk["n_known"]}\n')
        j = res.get('jui')
        if j and j.get('JUI'):
            jv = j['JUI']
            sl.append(('\nJUI (експериментальний)\n', 'h'))
            sl.append((f'{jv.get("value")} · {jv.get("formula") or jv.get("status")}\n', ()))
            sl.append((j['disclaimer'] + '\n', 'muted'))
        self._write22(T['stats'], sl or [st.get('status', 'Статистика з’явиться після аналізу.')])
        self._a22_chart.set(spec, empty_text=rs.get('status') or st.get('status') or 'Недостатньо даних для діаграми.')
        # ── джерела ──
        tv = self._a22_src
        tv.delete(*tv.get_children())
        self._a22_src_rows = {}
        sources = res.get('sources') or []
        for s_ in sources:
            tier = s_.get('tier_uk') or {'verified_match': 'точний збіг', 'candidate': 'кандидат'}.get(s_.get('status'), '')
            iid = tv.insert('', 'end', values=(tier, s_['doc_id'], s_['court'], s_['date'], s_.get('outcome', ''),
                                               LEVEL_UK.get(s_['level'], s_['level'])))
            self._a22_src_rows[iid] = s_
        n_ex = sum(1 for s_ in sources if s_.get('tier') == 'exact')
        self._write22(T['sources'], [
            (f'Точних збігів у списку: {n_ex} з {len(sources)}. ' if sources else 'Джерел немає: ' +
             ('; '.join(fn.get('diagnosis') or []) or 'жодне рішення не пройшло відбір.') + '\n'),
            'Подвійний клік — картка рішення (реквізити, текст, походження). Посилання на ЄДРСР — лише для реальних документів із '
            'перевіреним ідентифікатором; рішення «лише метадані» не мають тексту в базі.'])
        self._a22_render_funnel(res)
        self._write22(T['algo'], [x + '\n' for x in res.get('algorithm') or []] +
                      [('\nВибірка: ' + json.dumps(res.get('sample', {}).get('definition', ''), ensure_ascii=False) + '\n', 'muted')])

    def _a22_render_funnel(self, res, health=None):
        T = self._a22_tabs
        fn = (res or {}).get('funnel') or {}
        out = []
        if fn:
            out.append(('Діагностика пошуку: де зникають рішення\n', 'h'))
            for st in fn.get('stages', []):
                n = 'пропущено' if st['n'] == -1 else str(st['n'])
                out.append((f'{n:>9}  ', 'b'))
                out.append(st['label'] + '\n')
                if st.get('note'):
                    out.append((f'           {st["note"]}\n', 'muted'))
            if fn.get('lost'):
                out.append(('Причини відсіву\n', 'h'))
                for l_ in fn['lost']:
                    out.append((f'  {l_["stage"]}: −{l_["lost"]} ({l_["from"]} → {l_["to"]}) — {l_["reason"]}\n', 'warn'))
            for d in fn.get('diagnosis') or []:
                out.append((d + '\n', 'err' if 'порожня' in d or 'ВСІ' in d else 'warn'))
            info = fn.get('info') or {}
            if info:
                out.append(('Стан бази для цього запиту\n', 'h'))
                out.append(f'  реальних рішень: {info.get("real", 0)}; синтетичних: {info.get("synthetic", 0)}; з текстом: '
                           f'{info.get("with_text", 0)}; проіндексовано: {info.get("indexed", 0)}; очікують обробки: '
                           f'{info.get("pending_text", 0)}; з нормами: {info.get("with_norms", 0)}; з визначеним результатом: '
                           f'{info.get("with_outcome", 0)}\n')
            prep = (res or {}).get('preparation') or {}
            for n_ in prep.get('notes', []):
                out.append((f'Підготовка: {n_}\n', 'muted'))
        if health:
            out.append(('Перевірка бази (9 можливих причин порожньої видачі)\n', 'h'))
            for c in health['checks']:
                out.append(((' ✓ ' if c['ok'] else ' ✗ ') + c['title'] + ': ', 'ok' if c['ok'] else 'err' if c['severity'] == 'high'
                            else 'warn'))
                out.append(c['detail'] + '\n')
                if c.get('action'):
                    out.append((f'     → {c["action"]}\n', 'muted'))
        self._write22(T['diag'], out or ['Надішліть запит або натисніть «Діагностика пошуку».'])

    def _a22_diagnostics(self):
        corpus = self.corpus22
        uid = self.user_id
        last = getattr(self, '_a22_last', None)

        def job(c):
            return corpus.health(uid)

        def done(h):
            self._a22_render_funnel(last, health=h)
            try:
                self._a22_nb.select(list(self._a22_tabs).index('diag'))
            except Exception:  # noqa: BLE001
                pass
        self._j22('Діагностика пошуку', job, done, page='ai22', lane='v22diag', cancellable=False)

    def _a22_open_source(self):
        sel = self._a22_src.selection()
        if not sel:
            return
        s_ = self._a22_src_rows.get(sel[0])
        if s_:
            r = self.corpus22.db.rows('SELECT id FROM decisions WHERE doc_id=?', (s_['doc_id'],))
            if r:
                self._c22_open_card(r[0]['id'])

    def _a22_refresh_history(self):
        lb = getattr(self, '_a22_hist', None)
        if lb is None:
            return
        uid = self.user_id
        corpus = self.corpus22

        def job(c):
            return corpus.analyst.history(uid, 60)

        def done(rows):
            lb.delete(0, 'end')
            self._a22_hist_ids = []
            for r in rows:
                lb.insert('end', f'{r["ts"][5:16]} · {r["question"][:40]}')
                self._a22_hist_ids.append(r['id'])
        self._j22('Історія аналітика', job, done, page='ai22', lane='v22hist', cancellable=False)

    def _a22_open_history(self):
        sel = self._a22_hist.curselection()
        if not sel:
            return
        hid = self._a22_hist_ids[sel[0]]
        item = self.corpus22.analyst.history_item(self.user_id, hid)
        if item:
            ans = item['answer']
            ans.setdefault('question', item['question'])
            ans.setdefault('sources', [])
            self._a22_last = ans
            self._a22_render(ans, replay=True)

    # ═════════════════════════════ БАЗА СУДОВИХ РІШЕНЬ ═════════════════════════════
    def draw_corpus22(self):
        tk, ttk = self.tk, self.ttk
        self.heading('База судових рішень', 'Нормалізований корпус v22: офіційні метадані ЄДРСР, тексти з підтвердженим походженням, '
                                            'автоматично витягнуті та експертно перевірені ознаки — окремо, без підміни. Синтетичні '
                                            'дані позначено й за замовчуванням не змішуються з реальними.')
        self._c22_tiles = tk.Frame(self.content, bg=BG)
        self._c22_tiles.pack(fill='x')
        charts = tk.Frame(self.content, bg=BG)
        charts.pack(fill='x', pady=(4, 6))
        self._c22_ch = {}
        for i, key in enumerate(('years', 'categories', 'courts')):
            cv = ChartCanvas(charts, height=210)
            cv.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 6, 0))
            charts.grid_columnconfigure(i, weight=1, uniform='c22')
            self._c22_ch[key] = cv
        # фільтри
        fb = tk.Frame(self.content, bg=PANEL, padx=10, pady=8)
        fb.pack(fill='x')
        self._c22_f = {k: tk.StringVar(value=v) for k, v in (('cat', ''), ('norm', ''), ('y1', ''), ('y2', ''), ('court', ''),
                                                               ('text', ''), ('outcome', ''), ('ver', ''), ('case', ''))}
        self._c22_synth = tk.BooleanVar(value=False)
        self._c22_textonly = tk.BooleanVar(value=False)

        def lab(t):
            self.lbl(fb, t, size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 2))
        lab('Вид')
        ttk.Combobox(fb, textvariable=self._c22_f['cat'], values=list(CATEGORY_UK), width=14, state='readonly',
                     style='JM.TCombobox').pack(side='left')
        lab('Стаття')
        K.entry(fb, self._c22_f['norm'], width=16).pack(side='left', ipady=2)
        lab('Роки')
        K.entry(fb, self._c22_f['y1'], width=6).pack(side='left', ipady=2)
        K.entry(fb, self._c22_f['y2'], width=6).pack(side='left', ipady=2, padx=(2, 0))
        lab('Суд')
        K.entry(fb, self._c22_f['court'], width=16).pack(side='left', ipady=2)
        lab('Текст')
        e = K.entry(fb, self._c22_f['text'], width=18)
        e.pack(side='left', ipady=2)
        e.bind('<Return>', lambda ev: self._c22_load(0))
        fb2 = tk.Frame(self.content, bg=PANEL, padx=10, pady=4)
        fb2.pack(fill='x')
        # v23: номер справи / ID документа і статус перевірки — окремі фільтри
        self.lbl(fb2, 'Справа або ID', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 2))
        ce = K.entry(fb2, self._c22_f['case'], width=16)
        ce.pack(side='left', ipady=2)
        ce.bind('<Return>', lambda ev: self._c22_load(0))
        self.lbl(fb2, 'Перевірка', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 2))
        ttk.Combobox(fb2, textvariable=self._c22_f['ver'], values=['', 'прив\'язку тексту перевірено', 'перевірено експертом',
                                                                   'лише автоматично', 'без тексту'], width=24, state='readonly',
                     style='JM.TCombobox').pack(side='left', padx=(0, 8))
        # Synthetic corpus option intentionally removed from production explorer.
        ttk.Checkbutton(fb2, text='лише з текстом', variable=self._c22_textonly, style='JMP.TCheckbutton').pack(side='left', padx=8)
        self.btn(fb2, 'Застосувати', lambda: self._c22_load(0), primary=True, small=True).pack(side='left', padx=8)
        self.btn(fb2, 'Обробити тексти', self._c22_process, small=True,
                 tooltip='Конвеєр: частини документа, норми, твердження, докази, результат, індекс FTS5').pack(side='left')
        self.btn(fb2, 'Дублікати', self._c22_dups, small=True, kind='ghost').pack(side='left', padx=4)
        self.btn(fb2, 'Перевірка дат', self._c22_dates, small=True, kind='ghost').pack(side='left')
        self.btn(fb2, 'Позначити вибрані як перевірені', lambda: self._c22_mark('expert_confirmed'), small=True, kind='ghost').pack(
            side='left', padx=4)
        self.btn(fb2, 'Експорт вибірки…', self._c22_export, small=True, kind='ghost').pack(side='left')
        self.btn(fb2, 'Скасувати', self._v22_cancel_now, small=True, kind='ghost').pack(side='right')
        holder = tk.Frame(self.content, bg=BG, height=380)
        holder.pack(fill='both', expand=True, pady=(6, 0))
        holder.pack_propagate(False)
        cols = [('doc_id', 'ID документа', 105), ('date', 'Дата', 88), ('court', 'Суд', 250), ('category', 'Вид', 120),
                ('cause', 'Номер справи', 120), ('outcome', 'Результат', 200), ('text', 'Текст', 110), ('ver', 'Перевірка', 110),
                ('level', 'Походження', 110)]
        self._c22_tv = K.tree(holder, cols, selectmode='extended')
        self._c22_tv.bind('<Double-1>', lambda e: self._c22_open_selected())
        self._c22_tv.bind('<Return>', lambda e: self._c22_open_selected())
        self._sortable(self._c22_tv, self._c22_sort)
        nav = tk.Frame(self.content, bg=BG)
        nav.pack(fill='x', pady=4)
        self.btn(nav, '‹ Попередня', lambda: self._c22_load(max(0, self._c22_page - 1)), small=True).pack(side='left')
        self.btn(nav, 'Наступна ›', lambda: self._c22_load(self._c22_page + 1), small=True).pack(side='left', padx=6)
        self._c22_pageinfo = self.lbl(nav, '', size=9, fg=MUTED)
        self._c22_pageinfo.pack(side='left', padx=8)
        self._c22_page = 0
        self._c22_order = getattr(self, '_c22_order', ('d.adjudication_date', 'DESC'))
        self._c22_summary()
        self._c22_load(0)

    def _c22_filters(self):
        from jurimetrics_ai.legal22.search import Filters
        f = Filters(owner_id=self.user_id or None, include_synthetic=False, text_only=self._c22_textonly.get())
        cat = self._c22_f['cat'].get()
        if cat:
            f.categories = [cat]
        self._c22_univ = None
        if self._c22_f['norm'].get().strip():
            ntext = self._c22_f['norm'].get().strip()
            # v23: будь-яка стаття будь-якого акта (універсальний парсер); старий фільтр — лише для кодексів v22
            try:
                from jurimetrics_ai.legal23.refs import ReferenceParser
                rr = [x for x in ReferenceParser.from_db(self.corpus22.db).parse(ntext) if x.act_key]
            except Exception:  # noqa: BLE001
                rr = []
            if rr and rr[0].act_key not in ('8073-10', '2341-14', '435-15', '1618-15', '4651-17', '2747-15', '1798-12', '2947-14',
                                            '322-08', '2755-17'):
                self._c22_univ = rr[0]
            else:
                f.norm = ntext
                f.norm_role = 'any'
        y1, y2 = self._c22_f['y1'].get().strip(), self._c22_f['y2'].get().strip()
        if y1.isdigit():
            f.date_from = f'{y1}-01-01'
        if y2.isdigit():
            f.date_to = f'{y2}-12-31'
        return f

    def _c22_summary(self):
        corpus = self.corpus22
        uid = self.user_id or None

        def job(c):
            from jurimetrics_ai.legal22.quality import overview
            return overview(corpus.db, owner_id=uid, include_synthetic=False)

        def done(ov):
            for w in self._c22_tiles.winfo_children():
                w.destroy()
            n = ov['total']
            self._tiles22(self._c22_tiles, [
                ('Усього записів', f'{n:,}'.replace(',', ' '), 'синтетичних: ' + str(ov['by_level'].get('synthetic', 0))),
                ('Офіційні метадані', ov['confirmed_sources'], 'з офіційних наборів ЄДРСР'),
                ('З повним текстом', ov['with_text'], f'офіційний текст: {ov["official_texts"]}'),
                ('Класифіковано результатів', ov['classified'], f'перевірено експертом: {ov["expert_outcomes"]}', GREEN),
                ('Неперевірені результати', ov['unverified_outcomes'], 'визначено правилами', ORANGE),
                ('Черга обробки', ov['pipeline_pending'], f'вилучено з реєстру: {ov["removed_from_registry"]}')])
            self._c22_ch['years'].set(from_counts('Розподіл за роками', [(y, k) for y, k in ov['by_year']][-12:], x_title='рішень',
                                                  y_title='рік') if ov['by_year'] else None, empty_text='База порожня.')
            self._c22_ch['categories'].set(from_counts('За видами судочинства', ov['by_category'][:8], x_title='рішень',
                                                       y_title='вид') if ov['by_category'] else None, empty_text='База порожня.')
            self._c22_ch['courts'].set(from_counts('Найбільші суди', [(c[:34], k) for c, k in ov['by_court'][:8]], x_title='рішень',
                                                   y_title='суд') if ov['by_court'] else None, empty_text='База порожня.')
        self._j22('Огляд бази', job, done, page='corpus22', lane='v22sum')

    def _c22_sort(self, col):
        m = {'doc_id': 'd.doc_id', 'date': 'd.adjudication_date', 'court': 'court', 'category': 'd.category', 'cause': 'd.cause_num',
             'outcome': 'o.label', 'text': 'd.has_text', 'ver': 'd.verification', 'level': 'd.data_level'}[col]
        cur = getattr(self, '_c22_order', ('', ''))
        self._c22_order = (m, 'ASC' if cur != (m, 'ASC') else 'DESC')
        self._c22_load(0)

    def _c22_load(self, page):
        from jurimetrics_ai.legal22.search import build_where
        f = self._c22_filters()
        where, args = build_where(f)
        court = self._c22_f['court'].get().strip()
        text = self._c22_f['text'].get().strip()
        corpus = self.corpus22
        order = self._c22_order
        per = 60

        case = self._c22_f['case'].get().strip()
        ver = self._c22_f['ver'].get()
        univ = getattr(self, '_c22_univ', None)

        def job(c):
            w, a = where, list(args)
            if court:
                w += ' AND ct.name LIKE ?'
                a.append(f'%{court}%')
            if case:
                w += ' AND (d.doc_id = ? OR d.cause_num LIKE ?)'
                a += [case, f'%{case}%']
            if ver == 'прив\'язку тексту перевірено':
                w += " AND d.id IN (SELECT decision_id FROM text_link_checks WHERE status='verified')"
            elif ver == 'перевірено експертом':
                w += " AND (o.verified LIKE 'expert%' OR d.verification LIKE 'expert%')"
            elif ver == 'лише автоматично':
                w += " AND d.has_text=1 AND coalesce(o.verified, 'auto') = 'auto'"
            elif ver == 'без тексту':
                w += ' AND d.has_text=0'
            if univ is not None:
                from jurimetrics_ai.legal23.analyst23 import decisions_for_ref
                levels = ('official_metadata',)
                dr = decisions_for_ref(corpus.db, univ.act_key, univ.article, univ.part, levels=levels, limit=20000)
                cats = [x['category_code'] for x in dr['categories']]
                cond = [f'd.id IN ({",".join(str(i) for i in dr["text_ids"]) or "NULL"})']
                if cats:
                    cond.append(f'(d.has_text=0 AND d.category_code IN ({",".join("?" * len(cats))}))')
                    a += cats
                w += ' AND (' + ' OR '.join(cond) + ')'
            ids_fts = None
            if text:
                terms = corpus.search.expand_terms(corpus.search.corrector.correct(text)[0], [])
                ids_fts = corpus.search.fts(terms, where, args, limit=20000)
                if not ids_fts:
                    w += ' AND (d.cause_num LIKE ? OR d.doc_id = ?)'
                    a += [f'%{text}%', text]
                else:
                    w += f' AND d.id IN ({",".join(str(i) for i in list(ids_fts)[:20000])})'
            base = (f'FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id WHERE {w}')
            n = corpus.db.scalar(f'SELECT count(*) {base}', a)
            rows = corpus.db.rows(f'SELECT d.id, d.doc_id, d.adjudication_date, ct.name AS court, d.category, d.cause_num, o.label, o.verified, '
                                  f'd.text_level, d.verification, d.data_level {base} ORDER BY {order[0]} {order[1]} '
                                  f'LIMIT {per} OFFSET {page * per}', a)
            return n, rows

        def done(res):
            n, rows = res
            self._c22_page = page
            self._c22_count = n
            tv = self._c22_tv
            tv.delete(*tv.get_children())
            self._c22_ids = {}
            for r in rows:
                iid = tv.insert('', 'end', values=(r['doc_id'], r['adjudication_date'] or '—', r['court'] or '— (немає в метаданих)',
                                                   CATEGORY_UK.get(r['category'] or '', 'не визначено'), r['cause_num'] or '—',
                                                   r['label'] or 'не визначено', TEXT_UK.get(r['text_level'], r['text_level']),
                                                   ('експерт' if (r['verified'] or '').startswith('expert') else r['verification']),
                                                   LEVEL_UK.get(r['data_level'], r['data_level'])))
                self._c22_ids[iid] = r['id']
            pages = max(1, (n + per - 1) // per)
            self._c22_pageinfo.configure(text=f'Знайдено {n:,} записів · сторінка {page + 1} з {pages} · подвійний клік — відкрити рішення'
                                         .replace(',', ' '))
        self._j22('Завантаження таблиці', job, done, page='corpus22', lane='v22tbl')

    def _c22_selected_ids(self):
        return [self._c22_ids[i] for i in self._c22_tv.selection() if i in getattr(self, '_c22_ids', {})]

    def _c22_open_selected(self):
        ids = self._c22_selected_ids()
        if ids:
            self._c22_open_card(ids[0])

    def _c22_open_card(self, did):
        from jurimetrics_ai.legal22.quality import decision_card
        card = decision_card(self.corpus22.db, did, owner_id=self.user_id or None)
        if card is None:
            self.notify('Рішення недоступне (немає в базі або це приватний документ іншого акаунта).', 'warn')
            return
        tk, ttk = self.tk, self.ttk
        win = tk.Toplevel(self.root)
        d = card['decision']
        win.title(f'Рішення {d["doc_id"]} — JuriMetrics 22')
        win.configure(bg=BG)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        win.geometry(f'{min(1200, sw - 80)}x{min(820, sh - 120)}')
        pw = tk.PanedWindow(win, orient='horizontal', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True, padx=10, pady=10)
        lpane = tk.Frame(pw, bg=BG)
        if d['data_level'] == 'official_metadata' and d.get('doc_url') and d.get('reg_status') != 'removed':
            def read_online():
                self._online_initial = d['doc_id']
                win.destroy()
                self.show('online23')
            self.btn(lpane, 'Переглянути в ЄДРСР онлайн', read_online).pack(anchor='w')
        lt = self._txt22(lpane, size=10)
        pw.add(lpane, minsize=380, width=620)
        text = card['sources'][0]['text'] if card['sources'] else ''
        self._write22(lt, [text or 'Повного тексту немає (лише метадані). Додайте текст у розділі «Імпорт ЄДРСР».'])
        lt.tag_configure('hl', background=ORANGE, foreground='#111111')
        right = tk.Frame(pw, bg=BG)
        pw.add(right, minsize=320)
        rt = self._txt22(right, size=10)
        o = card['outcome'] or {}
        chunks = [('Реквізити\n', 'h'), f'ID документа: {d["doc_id"]}\nСправа: {d["cause_num"] or "—"}\nСуд: {d["court"] or "—"}\n'
                  f'Дата: {d["adjudication_date"] or "—"} · інстанція: {d["instance"] or "—"}\nВид: {CATEGORY_UK.get(d["category"] or "", "—")} '
                  f'({d["category_basis"] or "—"})\nПоходження: {LEVEL_UK.get(d["data_level"], d["data_level"])} · текст: '
                  f'{TEXT_UK.get(d["text_level"], d["text_level"])}\n', ('Першоджерело: ' + (card['source_url'] or 'немає (не ID ЄДРСР)') + '\n',
                                                                         'muted'),
                  ('\nРезультат\n', 'h'), f'{o.get("label", "не визначено")} · {o.get("verified", "")} · достовірність: '
                                          f'{o.get("confidence", "")}\n', (f'«{o.get("quote") or ""}»\n', 'q'),
                  (f'{o.get("basis", "")}\n', 'muted'), ('\nПоложення (статуси доведеності)\n', 'h')]
        for s in card['states']:
            chunks.append((f'• {s["label"]}: {s["status"]}', ()))
            chunks.append((f'  стверджує: {s["positive_sources"]} · заперечує: {s["negative_sources"]} · суд: {s["court_finding"]} · '
                           f'достатність: {s["evidence_sufficiency"]}\n', 'muted'))
        chunks.append(('\nДокази\n', 'h'))
        chunks += [f'• {e["label"]}: {e["state"]}\n' for e in card['evidence']] or ['—\n']
        chunks.append(('\nНорми\n', 'h'))
        chunks += [f'• {(("ч. " + n["part"] + " ") if n["part"] else "")}ст. {n["article"]} {n["code"]} ({n["role"]})\n' for n in card['norms']]
        chunks.append(('\nТвердження (клік у переліку нижче — підсвітити фрагмент)\n', 'h'))
        self._write22(rt, chunks)
        lst = tk.Listbox(right, bg=SURFACE, fg=INK, height=8, relief='flat', font=(K.FONT, 9), selectbackground=ACCENT)
        lst.pack(fill='x', pady=4)
        asr = card['assertions']
        for a in asr:
            lst.insert('end', f'{a["proof_status"]} · {a["label"]} · {a["source"]} · {a["via"]}')

        def hl(e=None):
            sel = lst.curselection()
            if not sel:
                return
            a = asr[sel[0]]
            lt.tag_remove('hl', '1.0', 'end')
            if a['start'] is not None and text:
                lt.tag_add('hl', f'1.0+{a["start"]}c', f'1.0+{a["end_"]}c')
                lt.see(f'1.0+{a["start"]}c')
        lst.bind('<<ListboxSelect>>', hl)
        bar = tk.Frame(right, bg=BG)
        bar.pack(fill='x', pady=4)
        from jurimetrics_ai.legal22 import categories as cats
        mod = cats.get(d['category'] or '')
        codes = list(mod.outcomes) + ['upheld', 'changed', 'overturned', 'remanded', 'interim'] if mod else []
        var = tk.StringVar(value=o.get('code', ''))
        ttk.Combobox(bar, textvariable=var, values=codes, state='readonly', width=22, style='JM.TCombobox').pack(side='left')

        def confirm():
            from jurimetrics_ai.legal22.quality import confirm_outcome
            if not self.user_id:
                self.notify('Ручна перевірка зберігається в акаунті — увійдіть.', 'warn')
                return
            try:
                r = confirm_outcome(self.corpus22.db, did, code=var.get(), user_id=self.user_id)
                self.notify(f'Результат {r["verdict"]}: {r["old"]} → {r["new"]} (автоматичне значення збережено).', 'ok')
            except (ValueError, KeyError) as exc:
                self.notify(str(exc), 'error')
        self.btn(bar, 'Підтвердити / виправити результат', confirm, small=True, primary=True).pack(side='left', padx=6)
        bar2 = tk.Frame(right, bg=BG)
        bar2.pack(fill='x', pady=(0, 4))
        props = {f'{s_["label"]} ({s_["status"]})': s_['proposition'] for s_ in card['states']}
        pvar, svar = tk.StringVar(value=next(iter(props), '')), tk.StringVar(value='')
        ttk.Combobox(bar2, textvariable=pvar, values=list(props), state='readonly', width=34, style='JM.TCombobox').pack(side='left')
        from jurimetrics_ai.legal22.evaluation import STATUSES7
        ttk.Combobox(bar2, textvariable=svar, values=list(STATUSES7), state='readonly', width=22, style='JM.TCombobox').pack(
            side='left', padx=4)

        def fix_fact():
            from jurimetrics_ai.legal22.evaluation import label_fact
            if not self.user_id:
                self.notify('Виправлення фактів зберігається в акаунті — увійдіть.', 'warn')
                return
            if not pvar.get() or not svar.get():
                self.notify('Оберіть положення і правильний статус.', 'warn')
                return
            label_fact(self.corpus22.db, self.user_id, did, props[pvar.get()], svar.get())
            self.notify('Статус виправлено; автоматичне значення збережено для оцінювання правил.', 'ok')
        self.btn(bar2, 'Виправити статус факту', fix_fact, small=True).pack(side='left')
        self.btn(bar, 'Схожі справи', lambda: (win.destroy(), self._s22_open(did)), small=True).pack(side='left')
        self.btn(bar, 'Закрити', win.destroy, small=True, kind='ghost').pack(side='right')
        self._c22_card_win = win
        return win

    def _c22_process(self):
        corpus = self.corpus22

        def job(c):
            return corpus.process(cancel=c, progress=self._progress_cb())

        def done(r):
            self.notify(f'Оброблено {r["processed"]} з {r["total"]} документів (помилок: {r["errors"]}; {r["per_doc_ms"]} мс/док).'
                        + (' Скасовано.' if r['cancelled'] else ''), 'ok')
            self._c22_summary()
            self._c22_load(0)
        self._j22('Обробка текстів', job, done, page='corpus22')

    def _c22_dups(self):
        from jurimetrics_ai.legal22.quality import find_duplicates
        r = find_duplicates(self.corpus22.db)
        K.show_text_window(self.root, 'Пошук дублікатів', json.dumps(r, ensure_ascii=False, indent=1))

    def _c22_dates(self):
        from jurimetrics_ai.legal22.quality import invalid_dates
        r = invalid_dates(self.corpus22.db)
        K.show_text_window(self.root, 'Перевірка дат', json.dumps(r, ensure_ascii=False, indent=1))

    def _c22_mark(self, verification):
        ids = self._c22_selected_ids()
        if not ids:
            self.notify('Виберіть рядки (Ctrl/Shift + клік).', 'warn')
            return
        if not self.user_id:
            self.notify('Масове маркування зберігається з автором — увійдіть в акаунт.', 'warn')
            return
        from jurimetrics_ai.legal22.quality import mass_mark
        n = mass_mark(self.corpus22.db, ids, verification=verification, user_id=self.user_id)
        self.notify(f'Позначено {n} записів ({verification}). Зміни записано в журнал перевірок.', 'ok')
        self._c22_load(self._c22_page)

    def _c22_export(self):
        ids = self._c22_selected_ids()
        if not ids:
            from jurimetrics_ai.legal22.search import build_where
            where, args = build_where(self._c22_filters())
            ids = [r['id'] for r in self.corpus22.db.rows(f'SELECT d.id AS id FROM decisions d WHERE {where} LIMIT 200000', args)]
        self._e22_ids = ids
        self._e22_source = f'База судових рішень: {len(ids)} записів за поточними фільтрами / вибором'
        self.show('export22')

    # ═════════════════════════════ ЯКІСТЬ БАЗИ ═════════════════════════════
    def draw_dbquality22(self):
        tk = self.tk
        self.heading('Якість бази даних', 'Які саме поля заважають дослідженню, наскільки повні метадані, скільки результатів визначено '
                                          'й перевірено. Невідоме не замінюється припущеннями.')
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x', pady=(0, 6))
        self._q22_synth = tk.BooleanVar(value=False)
        # Scientific dashboard is permanently official-only.
        self.btn(bar, 'Оновити', self._q22_load, small=True, primary=True).pack(side='left', padx=8)
        self.btn(bar, 'Перевірити цілісність', self._q22_integrity, small=True).pack(side='left')
        self.btn(bar, 'Резервна копія корпусу', self._q22_backup, small=True).pack(side='left', padx=6)
        self._q22_tv = K.tree(self.content, [('field', 'Поле', 200), ('missing', 'Бракує', 90), ('share', 'Частка', 80),
                                             ('sev', 'Вплив', 80), ('impact', 'Що це блокує', 520), ('fix', 'Що зробити', 360)], height=10)
        for sev, col in SEVERITY_COLOR.items():
            self._q22_tv.tag_configure(sev, foreground=col)
        self._q22_txt = self._txt22(self.content, height=14)
        self._q22_load()

    def _q22_load(self):
        corpus = self.corpus22
        uid = self.user_id or None
        synth = self._q22_synth.get()

        def job(c):
            from jurimetrics_ai.legal22.quality import blocking_fields, overview
            return overview(corpus.db, owner_id=uid, include_synthetic=synth), blocking_fields(corpus.db, owner_id=uid,
                                                                                              include_synthetic=synth)

        def done(res):
            ov, bl = res
            tv = self._q22_tv
            tv.delete(*tv.get_children())
            for b in bl:
                tv.insert('', 'end', values=(b['field'], b.get('missing', ''), f'{b.get("share", 0):.1%}',
                                             {'high': 'високий', 'medium': 'середній', 'low': 'низький'}[b['severity']], b['impact'],
                                             b.get('fix', '')), tags=(b['severity'],))
            ch = [('Повнота метаданих\n', 'h')]
            for f, d in ov['completeness'].items():
                bar = '█' * int(d['share'] * 30) + '░' * (30 - int(d['share'] * 30))
                ch.append(f'{d["label"]:<28} {bar} {d["share"]:.1%} ({d["filled"]})\n')
            ch.append(('\nПоходження даних\n', 'h'))
            ch += [f'{LEVEL_UK.get(k, k)}: {v}\n' for k, v in ov['by_level'].items()]
            ch += [f'текст — {TEXT_UK.get(k, k)}: {v}\n' for k, v in ov['by_text_level'].items()]
            ch.append(('\nЖурнал імпорту\n', 'h'))
            ch += [f'{k}: {v}\n' for k, v in ov['import_messages'].items()] or ['повідомлень немає\n']
            self._write22(self._q22_txt, ch)
        self._j22('Якість бази', job, done, page='dbquality22', lane='v22q')

    def _q22_integrity(self):
        corpus = self.corpus22
        self._j22('Перевірка цілісності', lambda c: corpus.db.integrity(),
                  lambda r: self.notify(('Цілісність корпусу: OK. ' if r['ok'] else 'ПРОБЛЕМИ цілісності: ') +
                                        json.dumps(r['counts'], ensure_ascii=False)[:300], 'ok' if r['ok'] else 'error', seconds=0),
                  page='dbquality22')

    def _q22_backup(self):
        corpus = self.corpus22
        self._j22('Резервна копія корпусу', lambda c: corpus.db.backup(label='manual'),
                  lambda p: self.notify(f'Перевірену резервну копію створено: {p}', 'ok', seconds=0), page='dbquality22')

    # ═════════════════════════════ ІМПОРТ ЄДРСР ═════════════════════════════
    def draw_import22(self):
        tk = self.tk
        self.heading('Імпорт ЄДРСР', 'Офіційні відкриті дані ЄДРСР (ДСА України / data.gov.ua): архів edrsr_data_<рік>.zip з метаданими '
                                     'documents.csv і довідниками. Повних текстів в архіві немає — їх можна прив’язати з файлів, названих '
                                     'за ID документа, або завантажити з сервера відкритих даних для вибраної вибірки (за вашою дією, '
                                     'з паузою між запитами). Обхід CAPTCHA й захисту реєстру не виконується.')
        grid = tk.Frame(self.content, bg=BG)
        grid.pack(fill='x')
        actions = [
            ('1. Перевірити структуру файлу…', self._i22_inspect, 'Показати члени архіву, кодування, поля й відповідність офіційному формату'),
            ('2. Імпортувати архів / CSV / JSON / XML…', self._i22_import, 'Потоковий імпорт з усуненням повторів і журналом'),
            ('Продовжити перерваний імпорт', self._i22_resume, 'Відновлення з місця зупинки (номер запису зафіксовано в базі)'),
            ('3. Прив’язати тексти (тека / ZIP)…', self._i22_attach, 'Файли RTF/HTML/TXT/DOCX/PDF, у назві — ID документа'),
            ('Додати документи вручну…', self._i22_manual, 'Приватні документи вашого акаунта (TXT/RTF/HTML/DOCX/PDF)'),
            ('Завантажити архів за посиланням…', self._i22_download, 'Лише офіційні хости (data.gov.ua, court.gov.ua); з докачуванням'),
            ('Завантажити тексти для вибірки…', self._i22_fetch, 'За doc_url, послідовно, 1 запит / 2 с, зупинка на першій відмові'),
            ('4. Обробити тексти', self._c22_process_any, 'Конвеєр: факти, докази, результати, індекс'),
        ]
        for i, (t, fn, tip) in enumerate(actions):
            b = self.btn(grid, t, fn, primary=t.startswith('2.'), tooltip=tip)
            b.grid(row=i // 3, column=i % 3, sticky='ew', padx=4, pady=4)
        for c in range(3):
            grid.grid_columnconfigure(c, weight=1, uniform='i22')
        self.btn(self.content, 'Скасувати поточну операцію', self._v22_cancel_now, small=True, kind='ghost').pack(anchor='e')
        self.lbl(self.content, 'Хід операції показується в рядку стану внизу вікна (з індикатором активності).', size=9,
                 fg=MUTED).pack(anchor='w')
        self._i22_txt = self._txt22(self.content, height=12)
        self.lbl(self.content, 'Журнал задач імпорту', size=11, weight='bold').pack(anchor='w', pady=(8, 2))
        self._i22_jobs = K.tree(self.content, [('id', '№', 50), ('status', 'Стан', 100), ('path', 'Джерело', 360), ('rows', 'Записів', 80),
                                               ('ins', 'Додано', 80), ('dup', 'Повторів', 80), ('upd', 'Оновлено', 80),
                                               ('err', 'Помилок / попер.', 110), ('next', 'Продовжити з', 100)], height=6)
        self._i22_jobs_load()

    def _i22_jobs_load(self):
        rows = self.corpus22.db.rows('SELECT * FROM import_jobs ORDER BY id DESC LIMIT 30')
        tv = self._i22_jobs
        tv.delete(*tv.get_children())
        for r in rows:
            tv.insert('', 'end', iid=str(r['id']), values=(r['id'], r['status'], r['source_path'], r['rows_done'], r['inserted'],
                                                           r['duplicates'], r['updated'], f'{r["errors"]} / {r["warnings"]}',
                                                           f'{r["member"] or ""}#{r["next_record"] or 0}'))

    def _i22_log(self, chunks):
        self._write22(self._i22_txt, chunks, append=True)

    def _i22_inspect(self):
        name = self.filedialog.askopenfilename(title='Офіційний архів або файл відкритих даних',
                                               filetypes=[('Архів / CSV / JSON / XML', '*.zip *.csv *.tsv *.json *.jsonl *.xml'),
                                                          ('Усі файли', '*.*')])
        if not name:
            return
        from jurimetrics_ai.legal22.opendata import inspect_source

        def done(info):
            ch = [('\nСтруктура: ' + name + '\n', 'h'),
                  ('Офіційний формат: ' + ('так' if info['official_format'] else 'ні') + (' · СИНТЕТИЧНІ дані (маркер)' if info['synthetic']
                                                                                          else '') + '\n', 'ok' if info['official_format'] else 'warn')]
            for m in info['members']:
                ch.append(f'• {m["member"]} — {m["kind"]}, {m["size"]:,} байт'.replace(',', ' ') +
                          (f', {m["encoding"]}, розділювач {m["delimiter"]!r}' if m['encoding'] else '') + '\n')
                if m['header']:
                    ch.append((f'    поля: {", ".join(m["header"])}\n', 'muted'))
                if m['missing_official']:
                    ch.append((f'    бракує офіційних полів: {", ".join(m["missing_official"])}\n', 'warn'))
            ch.append(f'Файлів текстів у джерелі: {info["texts"]}\n')
            ch += [(w + '\n', 'warn') for w in info['warnings']]
            self._i22_log(ch)
        self._j22('Перевірка структури', lambda c: inspect_source(name), done, page='import22')

    def _i22_import(self, path=None, resume=None):
        name = path or self.filedialog.askopenfilename(title='Імпорт відкритих даних ЄДРСР',
                                                       filetypes=[('Архів / CSV / JSON / XML', '*.zip *.csv *.tsv *.json *.jsonl *.xml'),
                                                                  ('Усі файли', '*.*')])
        if not name:
            return
        corpus = self.corpus22
        uid = self.user_id or None

        def job(c):
            return corpus.import_opendata(name, resume_job=resume, cancel=c, progress=self._progress_cb(), owner_id=uid)

        def done(r):
            self._i22_log([('\nІмпорт: ' + name + '\n', 'h'), f'Стан: {r.status} · записів {r.rows_done} · додано {r.inserted} · оновлено '
                           f'{r.updated} · повторів {r.duplicates} · вилучених з реєстру {r.removed} · помилок {r.errors} · попереджень '
                           f'{r.warnings} · текстів {r.texts_attached} · {r.seconds} с\n', (f'Рівень даних: {r.data_level}\n', 'muted')] +
                          [(n + '\n', 'warn') for n in r.notes])
            self._i22_jobs_load()
            self.notify(f'Імпорт: {r.status}, додано {r.inserted}.', 'ok')
        self._j22('Імпорт відкритих даних', job, done, page='import22')

    def _i22_resume(self):
        rows = self.corpus22.importer.resumable_jobs()
        if not rows:
            self.notify('Перерваних задач імпорту немає.', 'info')
            return
        sel = self._i22_jobs.selection()
        job = next((r for r in rows if sel and str(r['id']) == sel[0]), rows[0])
        self._i22_import(path=job['source_path'], resume=job['id'])

    def _i22_attach(self):
        name = self.filedialog.askdirectory(title='Тека з текстами рішень (назва файлу містить ID документа)')
        if not name:
            name = self.filedialog.askopenfilename(title='або ZIP з текстами', filetypes=[('ZIP', '*.zip')])
        if not name:
            return
        corpus = self.corpus22
        self._j22('Прив’язка текстів', lambda c: corpus.attach_texts(name, cancel=c, progress=self._progress_cb()),
                  lambda r: self._i22_log([('\nТексти: ' + name + '\n', 'h'), f'прив’язано {r["attached"]}, уже були {r["same"]}, без '
                                           f'відповідних метаданих {len(r["unmatched"])}, порожніх {len(r["empty"])}, '
                                           f'НЕ прив’язано через суперечність реквізитів {len(r.get("mismatch", []))}, '
                                           f'конфлікт з наявним текстом {len(r.get("conflicts", []))}\n']), page='import22')

    def _i22_manual(self):
        files = self.filedialog.askopenfilenames(title='Документи рішень', filetypes=[('Документи', '*.txt *.rtf *.html *.htm *.docx *.pdf')])
        if not files:
            return
        corpus = self.corpus22
        uid = self.user_id or None
        self._j22('Додавання документів', lambda c: corpus.add_documents(list(files), owner_id=uid, private=bool(uid), cancel=c),
                  lambda r: self._i22_log([f'\nДодано документів: {r["added"]}, повторів {r["duplicates"]}, порожніх {len(r["empty"])}. '
                                           f'{"Приватні для вашого акаунта." if uid else "Гостьовий режим: документи спільні."}\n']),
                  page='import22')

    def _i22_download(self):
        from tkinter import simpledialog
        url = simpledialog.askstring('Офіційне посилання', 'Пряме посилання на архів відкритих даних (data.gov.ua / court.gov.ua):',
                                     parent=self.root)
        if not url:
            return
        from jurimetrics_ai.legal22.fetch import check_url, download_archive
        chk = check_url(url, purpose='archive')
        if not chk.ok:
            self.notify(' '.join(chk.reasons), 'error', seconds=0)
            return
        dest = profile_root() / 'downloads'

        def job(c):
            return download_archive(url, dest, progress=self._progress_cb(), cancel=c)

        def done(r):
            if not r.get('ok'):
                self.notify(r.get('error', 'Помилка завантаження'), 'error', seconds=0)
                return
            self._i22_log([f'\nЗавантажено {r["path"]} ({r["size"]} байт, SHA-256 {r["sha256"][:16]}…). Тепер можна імпортувати.\n'])
            if self.messagebox.askyesno('JuriMetrics', 'Архів завантажено. Імпортувати зараз?'):
                self._i22_import(path=r['path'])
        self._j22('Завантаження архіву', job, done, page='import22')

    def _i22_fetch(self):
        last = getattr(self, '_a22_last', None) or {}
        ids = list((last.get('sample') or {}).get('ids') or [])
        if not ids:
            ids = [r['id'] for r in self.corpus22.db.rows("SELECT id FROM decisions WHERE has_text=0 AND doc_url IS NOT NULL "
                                                           "AND data_level='official_metadata' LIMIT 100")]
        if not ids:
            self.notify('Немає рішень без тексту з посиланням на офіційний текст.', 'info')
            return
        n = min(len(ids), 500)
        if not self.messagebox.askyesno('JuriMetrics', f'Завантажити до {n} текстів з офіційного сервера відкритих даних? '
                                                       'Запити виконуються послідовно з паузою 2 с; на першій відмові сервера (403/429/CAPTCHA) '
                                                       'завантаження зупиняється.'):
            return
        from jurimetrics_ai.legal22.fetch import TextFetcher
        corpus = self.corpus22
        self._j22('Завантаження текстів', lambda c: TextFetcher(corpus.db).run(ids, limit=n, cancel=c, progress=self._progress_cb()),
                  lambda r: self._i22_log([f'\nТексти: запитано {r.requested}, отримано {r.fetched}, пропущено {r.skipped}; '
                                           f'{r.stopped or "без зупинок"}\n']), page='import22')

    def _i22_legacy(self):
        self.notify('Перенесення неперевіреного legacy-корпусу вимкнено.', 'warn')
        return
        corpus = self.corpus22
        self._j22('Перенесення бази v20/v21', lambda c: corpus.migrate_legacy(cancel=c, progress=self._progress_cb()),
                  lambda r: self._i22_log([f'\nПеренесення: додано {r["added"]} (синтетичних {r["synthetic"]}), уже були {r["already"]}, '
                                           f'текстів доєднано {r["texts_attached"]}. Резервна копія: {r["backup"] or "не потрібна"}\n']),
                  page='import22')

    def _c22_process_any(self):
        corpus = self.corpus22
        self._j22('Обробка текстів', lambda c: corpus.process(cancel=c, progress=self._progress_cb()),
                  lambda r: self._i22_log([f'\nОбробка: {r["processed"]} з {r["total"]}, помилок {r["errors"]}, {r["seconds"]} с '
                                           f'({r["per_doc_ms"]} мс/документ)\n']), page=self.tab)

    # ═════════════════════════════ ТАБЛИЦІ ТА ЕКСПОРТ ═════════════════════════════
    def draw_export22(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Таблиці та експорт', 'Excel — експорт вибраної дослідницької вибірки для перевірки й презентації (основне сховище — '
                                           'SQLite). 15 листів (обов’язкові: Decisions, Courts, Norms, Facts, Evidence, Outcomes, Sources, Statistics) з фільтрами, гіперпосиланнями на першоджерело й датами як датами. Ліміт '
                                           'Excel — 1 048 576 рядків на лист: більші листи автоматично дублюються в CSV.')
        from jurimetrics_ai.legal22.export import SHEETS
        box = tk.Frame(self.content, bg=PANEL, padx=14, pady=10)
        box.pack(fill='x')
        self._e22_src = tk.StringVar(value='last')
        src = getattr(self, '_e22_source', '')
        last = (getattr(self, '_a22_last', None) or {}).get('sample') or {}
        opts = [('last', f'Активна вибірка AI-аналітика ({last.get("id", "—")}, {last.get("n", 0)} рішень)'),
                ('explorer', src or 'Вибір / фільтр «Бази судових рішень» (відкрийте розділ і натисніть «Експорт вибірки»)'),
                ('all', 'Усі реальні рішення з текстом (без синтетичних; до 200 000)')]
        if src:
            self._e22_src.set('explorer')
        for k, t in opts:
            tk.Radiobutton(box, text=t, value=k, variable=self._e22_src, bg=PANEL, fg=INK, selectcolor=SURFACE, activebackground=PANEL,
                           font=(K.FONT, 10), anchor='w').pack(fill='x')
        row = tk.Frame(box, bg=PANEL)
        row.pack(fill='x', pady=(8, 0))
        self._e22_fmt = tk.StringVar(value='xlsx')
        for k, t in (('xlsx', 'Excel (.xlsx)'), ('csv', 'CSV (тека файлів)'), ('parquet', 'Parquet (якщо встановлено pyarrow)')):
            tk.Radiobutton(row, text=t, value=k, variable=self._e22_fmt, bg=PANEL, fg=INK, selectcolor=SURFACE, activebackground=PANEL,
                           font=(K.FONT, 10)).pack(side='left', padx=(0, 12))
        self.btn(box, 'Експортувати…', self._e22_run, primary=True).pack(anchor='w', pady=(10, 0))
        self.lbl(self.content, 'Листи', size=11, weight='bold').pack(anchor='w', pady=(10, 2))
        self.lbl(self.content, ' · '.join(SHEETS), size=10, fg=MUTED, wraplength=1000, justify='left').pack(anchor='w')
        self._e22_txt = self._txt22(self.content, height=10)

    def _e22_run(self):
        mode = self._e22_src.get()
        corpus = self.corpus22
        if mode == 'last':
            ids = list(((getattr(self, '_a22_last', None) or {}).get('sample') or {}).get('ids') or [])
        elif mode == 'explorer':
            ids = list(getattr(self, '_e22_ids', []) or [])
        else:
            ids = [r['id'] for r in corpus.db.rows("SELECT id FROM decisions WHERE has_text=1 AND data_level='official_metadata' "
                                                    "AND (owner_id IS NULL OR owner_id=?) LIMIT 200000", (self.user_id,))]
        if not ids:
            self.notify('Вибірка порожня — нічого експортувати.', 'warn')
            return
        fmt = self._e22_fmt.get()
        ext = {'xlsx': '.xlsx', 'csv': '', 'parquet': ''}[fmt]
        path = self.filedialog.asksaveasfilename(title='Зберегти експорт', defaultextension=ext,
                                                 initialfile=f'JuriMetrics22_вибірка{ext or "_csv"}',
                                                 filetypes=[('Excel', '*.xlsx')] if fmt == 'xlsx' else [('Тека', '*')])
        if not path:
            return
        last = getattr(self, '_a22_last', None) or {}
        stats = last.get('jui') if mode == 'last' else None
        contra = [{'Рішення A': e['a'], 'Рішення B': e['b'], 'S': e['S'], 'Група A': e['a_group'], 'Група B': e['b_group']}
                  for e in ((last.get('contradictions') or {}).get('examples') or [])] if mode == 'last' else []
        meta = {'Джерело вибірки': mode, 'Запит': last.get('question', '') if mode == 'last' else '',
                'Визначення вибірки': (last.get('sample') or {}).get('definition', '') if mode == 'last' else ''}
        self._j22('Експорт', lambda c: corpus.export(ids, path, stats=stats, contradictions=contra, meta=meta, fmt=fmt),
                  lambda r: (self._write22(self._e22_txt, [json.dumps(r, ensure_ascii=False, indent=1)]),
                             self.notify(r.get('error') or f'Експортовано: {r["path"]}', 'error' if r.get('error') else 'ok', seconds=0)),
                  page='export22')

    # ═════════════════════════════ СХОЖІСТЬ І КАЛІБРУВАННЯ ═════════════════════════════
    def draw_sim22(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Схожість і калібрування', 'S = 0.15N + 0.25F + 0.20E + 0.15P + 0.10C + 0.10R + 0.05T − штраф (стартова гіпотеза; '
                                                'ваги калібруються на експертних парах). Невідомий компонент = 0 (не «однаковий»). S — '
                                                'показник алгоритмічної схожості, а не ймовірність результату.')
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x')
        self._s22_ref = tk.StringVar(value=str(getattr(self, '_s22_ref_id', '') or ''))
        self.lbl(bar, 'Рішення (ID у базі або ID ЄДРСР):', size=10).pack(side='left')
        K.entry(bar, self._s22_ref, width=14).pack(side='left', padx=6, ipady=2)
        self._s22_mode = tk.StringVar(value='strict')
        ttk.Combobox(bar, textvariable=self._s22_mode, values=['strict', 'cross'], state='readonly', width=8,
                     style='JM.TCombobox').pack(side='left')
        self._s22_stage = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text='та сама стадія', variable=self._s22_stage, style='JM.TCheckbutton').pack(side='left', padx=6)
        self.btn(bar, 'Знайти схожі', self._s22_run, primary=True, small=True).pack(side='left', padx=6)
        lab = tk.Frame(self.content, bg=BG)
        lab.pack(fill='x', pady=(6, 0))
        self.lbl(lab, 'Експертна мітка для вибраної пари:', size=9, fg=MUTED).pack(side='left')
        for key, t in (('very', 'дуже схожі'), ('moderate', 'помірно'), ('weak', 'слабко'), ('incompatible', 'несумісні')):
            self.btn(lab, t, lambda k=key: self._s22_label(k), small=True, kind='ghost').pack(side='left', padx=2)
        self.btn(lab, 'Калібрувати ваги', self._s22_calibrate, small=True).pack(side='right')
        self.btn(lab, 'Версії ваг', self._s22_versions, small=True, kind='ghost').pack(side='right', padx=4)
        self.btn(lab, 'Оцінити правила', self._s22_evaluate, small=True, kind='ghost',
                 tooltip='Матриці помилок класифікації результатів і статусів на вашій ручній розмітці').pack(side='right')
        pw = tk.PanedWindow(self.content, orient='vertical', bg=BG, sashwidth=6)
        pw.pack(fill='both', expand=True, pady=6)
        top = tk.Frame(pw, bg=BG)
        self._s22_tv = K.tree(top, [('doc', 'ID документа', 105), ('S', 'S', 60), ('band', 'Смуга', 110), ('F', 'Факти', 60),
                                    ('E', 'Докази', 60), ('N', 'Норми', 60), ('compl', 'Повнота', 70), ('rel', 'Надійність', 80),
                                    ('contra', 'Суперечності', 220), ('outcome', 'Результат', 200)], height=10)
        self._s22_tv.bind('<<TreeviewSelect>>', lambda e: self._s22_explain())
        pw.add(top, minsize=160, height=300)
        bottom = tk.Frame(pw, bg=BG)
        self._s22_txt = self._txt22(bottom, size=10)
        pw.add(bottom, minsize=120)
        if getattr(self, '_s22_ref_id', None):
            self._s22_run()

    def _s22_open(self, did):
        self._s22_ref_id = did
        self.show('sim22')

    def _s22_resolve(self):
        v = self._s22_ref.get().strip()
        if not v:
            return None
        rows = self.corpus22.db.rows('SELECT id FROM decisions WHERE doc_id=? OR id=? LIMIT 1', (v, int(v) if v.isdigit() else -1))
        return rows[0]['id'] if rows else None

    def _s22_run(self):
        did = self._s22_resolve()
        if did is None:
            self.notify('Рішення не знайдено.', 'warn')
            return
        self._s22_ref_id = did
        corpus = self.corpus22
        mode, stage, uid = self._s22_mode.get(), self._s22_stage.get(), self.user_id

        def done(res):
            if res.get('error'):
                self.notify(res['error'], 'error')
                return
            self._s22_last = res
            tv = self._s22_tv
            tv.delete(*tv.get_children())
            from jurimetrics_ai.legal22.similarity import LABEL_UK
            for i, r in enumerate(res['results']):
                s = r['sim']
                f = lambda x: '—' if x is None else f'{x:.2f}'  # noqa: E731
                tv.insert('', 'end', iid=str(i), values=(r['doc_id'], f'{s["S"]:.3f}', LABEL_UK[s['band']], f(s['components']['F']),
                                                         f(s['components']['E']), f(s['components']['N']), f'{s["completeness"]:.0%}',
                                                         f'{s["reliability"]:.2f}',
                                                         '; '.join(c['label'] + ' ' + c['a'] + '↔' + c['b'] for c in s['contradictions'])[:120],
                                                         r.get('outcome_label', '')))
            self._write22(self._s22_txt, [('Жорсткі фільтри: ', 'b'), '; '.join(res['hard_filters']) + '\n',
                                          f'Кандидатів після фільтрів: {res["n_candidates"]} · розподіл за смугами: {res["bands"]} · '
                                          f'{res["seconds"]} с\n', ('Ваги: ' + json.dumps(res['model']['weights'], ensure_ascii=False) +
                                                                     '\n', 'muted'), 'Виберіть рядок — пояснення кожного компонента.\n'])
        self._j22('Пошук схожих справ', lambda c: corpus.similar(did, owner_id=uid, mode=mode, same_stage=stage), done, page='sim22')

    def _s22_explain(self):
        sel = self._s22_tv.selection()
        res = getattr(self, '_s22_last', None)
        if not sel or not res:
            return
        r = res['results'][int(sel[0])]
        s = r['sim']
        self._write22(self._s22_txt, [(f'{r["doc_id"]} · S = {s["S"]:.3f} (S на відомих компонентах {s["S_known"]:.3f})\n', 'h')] +
                      [x + '\n' for x in s['explanation']] +
                      [('\nФактична схожість F і доказова E показані окремо; штраф π — за суттєві суперечності статусів.\n', 'muted')])

    def _s22_label(self, label):
        sel = self._s22_tv.selection()
        res = getattr(self, '_s22_last', None)
        if not sel or not res:
            self.notify('Виберіть пару в таблиці.', 'warn')
            return
        if not self.user_id:
            self.notify('Розмітка зберігається в акаунті — увійдіть.', 'warn')
            return
        from jurimetrics_ai.legal22.evaluation import add_pair
        r = res['results'][int(sel[0])]
        add_pair(self.corpus22.db, self.user_id, res['ref'], r['id'], label)
        self.notify(f'Пару збережено з міткою «{label}».', 'ok')

    def _s22_calibrate(self):
        if not self.user_id:
            self.notify('Калібрування використовує вашу розмітку — увійдіть.', 'warn')
            return
        corpus = self.corpus22
        uid = self.user_id

        def job(c):
            from jurimetrics_ai.legal22.evaluation import run_calibration
            return run_calibration(corpus.db, corpus.search, uid)

        def done(r):
            if r.get('status') != 'ok':
                self.notify(r.get('note', 'Калібрування неможливе.'), 'warn', seconds=0)
                return
            t = r.get('test') or {}
            self._write22(self._s22_txt, [('Калібрування ваг (не навчання нейромережі)\n', 'h'),
                                          f'Пар: {r["n_pairs"]} (train {r["n_train"]}, test {r["n_test"]}, виключено змішаних '
                                          f'{r["excluded_mixed_pairs"]} — контроль витоку)\n',
                                          f'Нові ваги: {r["weights"]}\nПороги: {r["thresholds"]}\n',
                                          f'Test: concordance {t.get("concordance")}, Spearman {t.get("spearman")}, точність смуг '
                                          f'{t.get("band_accuracy")}, якість відхилення {t.get("rejection_quality")}\n',
                                          f'Пошук (test): {r.get("retrieval_test")}\n', (r.get('warning', '') + '\n', 'warn'),
                                          'Версію збережено неактивною — активуйте її у «Версії ваг».\n'])
        self._j22('Калібрування ваг', job, done, page='sim22')

    def _s22_evaluate(self):
        if not self.user_id:
            self.notify('Оцінювання використовує вашу розмітку — увійдіть.', 'warn')
            return
        from jurimetrics_ai.legal22 import evaluation as ev
        corpus = self.corpus22
        uid = self.user_id

        def job(c):
            return ev.evaluate_outcomes(corpus.db, uid), ev.evaluate_facts(corpus.db, uid), ev.label_counts(corpus.db, uid)

        def done(res):
            out, facts, counts = res
            ch = [('Оцінювання правил на вашій розмітці (не навчання)\n', 'h'), f'Розмітка: {counts}\n']

            def conf(title, cf):
                if not cf or not cf.get('labels'):
                    return [(title + ': недостатньо розмітки\n', 'muted')]
                rows = [(f'{title}: точність {cf["accuracy"]}, macro-F1 {cf["macro_f1"]}\n', 'b'),
                        '   еталон \\ визначено: ' + ' | '.join(cf['labels']) + '\n']
                rows += [f'   {lab}: ' + ' | '.join(str(x) for x in row) + '\n' for lab, row in zip(cf['labels'], cf['matrix'])]
                return rows
            ch += conf('Результати (усі категорії)', out.get('overall'))
            for cat, cf in (out.get('per_category') or {}).items():
                ch += conf(f'Результати · {cat}', cf)
            ch += conf('Статуси тверджень', facts if facts.get('n') else None)
            self._write22(self._s22_txt, ch)
        self._j22('Оцінювання правил', job, done, page='sim22')

    def _s22_versions(self):
        if not self.user_id:
            self.notify('Увійдіть в акаунт.', 'warn')
            return
        from jurimetrics_ai.legal22 import evaluation as ev
        rows = ev.compare_versions(self.corpus22.db, self.user_id)
        win = self.tk.Toplevel(self.root)
        win.title('Версії ваг метрики S')
        win.configure(bg=BG)
        tv = K.tree(win, [('id', '№', 50), ('version', 'Версія', 110), ('active', 'Активна', 70), ('conc', 'Concordance', 100),
                          ('sp', 'Spearman', 90), ('acc', 'Точність смуг', 100), ('rej', 'Відхилення', 90), ('ds', 'Датасет', 70),
                          ('at', 'Створено', 150)], height=10)
        for r in rows:
            tv.insert('', 'end', iid=str(r['id']), values=(r['id'], r['version'], 'так' if r['active'] else '', r['test_concordance'],
                                                           r['test_spearman'], r['test_band_accuracy'], r['rejection_quality'],
                                                           r['dataset_version'], r['created_at']))
        bar = self.tk.Frame(win, bg=BG)
        bar.pack(fill='x', pady=6)

        def act(vid):
            ev.activate(self.corpus22.db, self.user_id, vid)
            self.notify('Активну версію ваг змінено.' if vid else 'Повернуто стартові ваги (гіпотеза).', 'ok')
            win.destroy()
        self.btn(bar, 'Активувати вибрану', lambda: act(int(tv.selection()[0])) if tv.selection() else None, small=True,
                 primary=True).pack(side='left', padx=6)
        self.btn(bar, 'Відкат до стартових ваг', lambda: act(None), small=True).pack(side='left')

    # ═════════════════════════════ НЕВИЗНАЧЕНІСТЬ (JUI) ═════════════════════════════
    def draw_jui22(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Невизначеність практики (JUI)', 'Окремо: ентропія результатів, неоднорідність судів (χ², V Крамера з поправкою), '
                                                      'суперечливі пари, вплив нормативної зміни і неповнота даних. Невідомі результати не '
                                                      'входять до знаменника. Статистична аномалія не доводить корупцію — лише підстава для '
                                                      'експертного дослідження.')
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x')
        self._j22_src = tk.StringVar(value='last')
        ttk.Combobox(bar, textvariable=self._j22_src, values=['last', 'category'], state='readonly', width=10,
                     style='JM.TCombobox').pack(side='left')
        self._j22_cat = tk.StringVar(value='admin_offence')
        ttk.Combobox(bar, textvariable=self._j22_cat, values=list(CATEGORY_UK)[1:], state='readonly', width=16,
                     style='JM.TCombobox').pack(side='left', padx=6)
        self._j22_synth = tk.BooleanVar(value=False)
        # Demo switch removed: JUI never accepts synthetic cases.
        self.lbl(bar, 'межа редакції (РРРР-ММ-ДД):', size=9, fg=MUTED).pack(side='left', padx=(10, 2))
        self._j22_boundary = tk.StringVar(value='')
        K.entry(bar, self._j22_boundary, width=11).pack(side='left', ipady=2)
        self._j22_contra = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text='суперечливі пари (повільно)', variable=self._j22_contra, style='JM.TCheckbutton').pack(side='left',
                                                                                                                       padx=6)
        self.btn(bar, 'Обчислити', self._j22_run, primary=True, small=True).pack(side='left', padx=6)
        charts = tk.Frame(self.content, bg=BG)
        charts.pack(fill='x', pady=6)
        self._j22_ch1 = ChartCanvas(charts, height=250)
        self._j22_ch1.grid(row=0, column=0, sticky='nsew')
        self._j22_ch2 = ChartCanvas(charts, height=250)
        self._j22_ch2.grid(row=0, column=1, sticky='nsew', padx=(6, 0))
        charts.grid_columnconfigure(0, weight=1, uniform='j')
        charts.grid_columnconfigure(1, weight=1, uniform='j')
        for c in (self._j22_ch1, self._j22_ch2):
            c.set(None, empty_text='Оберіть вибірку й натисніть «Обчислити». Графіки будуються лише з реальних підрахунків.')
        self._j22_txt = self._txt22(self.content, height=18)

    def _j22_run(self):
        corpus = self.corpus22
        last = (getattr(self, '_a22_last', None) or {}).get('sample') or {}
        src = self._j22_src.get()
        boundary = self._j22_boundary.get().strip() or None
        contra = self._j22_contra.get()
        from jurimetrics_ai.legal22.search import Filters
        if src == 'last':
            ids = list(last.get('ids') or [])
            if not ids:
                self.notify('Немає активної вибірки AI-аналітика — оберіть «category».', 'warn')
                return
            f = None
        else:
            ids = None
            f = Filters(categories=[self._j22_cat.get()], include_synthetic=False, owner_id=self.user_id or None)

        def job(c):
            from jurimetrics_ai.legal22.jui import analyze, contradiction_component, dependencies, load_sample
            use = ids if ids is not None else [r['id'] for r in load_sample(corpus.db, f)]
            cp = contradiction_component(corpus.search, use, max_cases=300) if contra else None
            res = analyze(corpus.db, filters=f, ids=ids, boundary=boundary, contradiction_pairs=cp)
            res['dependencies'] = dependencies(corpus.db, use)
            return res

        def done(r):
            q = r['quality']
            ch = [('Якість вибірки\n', 'h'), f'n={q["n_total"]}, відомий результат {q["n_known_outcome"]} · невідомий {q["share_unknown_outcome"]} · '
                  f'з текстом {q["share_with_text"]} · перевірено експертом {q["share_expert_verified"]} · синтетичних {q["share_synthetic"]}\n',
                  (f'Оцінка: {q["grade"]} ({q["grade_note"]})\n', 'ok' if q['grade'] == 'достатня' else 'warn')]
            if q.get('warning'):
                ch.append((q['warning'] + '\n', 'warn'))
            j = r['JUI']
            ch += [('\nJUI — правова неоднорідність (експериментальний)\n', 'h'),
                   (f'{j.get("value")} · {j.get("interpretation", "")} · {j.get("formula") or j.get("status")}\n', 'b')]
            for key, blk in r['per_category'].items():
                ch.append((f'\n{blk["title"]} (n відомих = {blk["n_known"]})\n', 'h'))
                e = blk.get('entropy') or {}
                ch.append(f'Ентропія H_MM = {e.get("H_mm")} (ДІ бутстреп {e.get("ci95")}); {e.get("status") or e.get("formula")}\n')
                ct = blk.get('courts') or {}
                if ct.get('courts') and ct.get('chi2') is not None:
                    ch.append(f'Суди: χ²={ct["chi2"]}, df={ct["df"]}, p={ct["p_value"]}, V Крамера (поправка) = {ct["cramers_v_corrected"]}; '
                              f'основний результат «{ct["main_label"]}» — загалом {ct["overall_share"]:.1%}\n')
                    if ct.get('warning'):
                        ch.append((ct['warning'] + '\n', 'warn'))
                    for c_ in ct['courts']:
                        ch.append((f'  {c_["court"][:50]}: {c_["share"]:.1%} (n={c_["n"]}, ДІ {c_["ci95"]}) z={c_["z"]} p(Холм)={c_["p_holm"]}'
                                   + ('  ⚠ статистична аномалія' if c_['anomaly'] else '') + '\n', 'warn' if c_['anomaly'] else ()))
                else:
                    ch.append((ct.get('status', '') + '\n', 'muted'))
                nc = blk.get('normative_change')
                if nc:
                    ch.append(f'Нормативна зміна: {json.dumps(nc, ensure_ascii=False)[:400]}\n')
            cp = r['components'].get('contradictions')
            if cp:
                ch.append(('\nСуперечливі позиції\n', 'h'))
                ch.append(f'{cp.get("share")} (ДІ {cp.get("ci95")}); пар S ≥ {cp["tau"]}: {cp["pairs_similar"]}, протилежних: '
                          f'{cp["pairs_opposite"]} {cp.get("status", "")}\n')
            inc = r['components'].get('incompleteness') or {}
            ch.append(('\nНеповнота даних (окремо від JUI)\n', 'h'))
            ch.append(f'U_результат={inc.get("U_outcome")}, U_текст={inc.get("U_text")}, U_дата={inc.get("U_date")}, U_суд={inc.get("U_court")}\n')
            dep = r.get('dependencies') or {}
            if dep.get('edges'):
                ch.append(('\nГраф залежностей: стан положення → результат (асоціації, не причинність)\n', 'h'))
                for e in dep['edges'][:15]:
                    ch.append(f'  {e["label"][:40]} [{e["status"]}] → {e["group"]}: {e["k"]}/{e["n"]} = {e["share"]:.0%} '
                              f'(ДІ {e["ci95"][0]:.0%}–{e["ci95"][1]:.0%}; база {e["base_share"]:.0%}; lift {e["lift"]})\n')
            hyps = list(r['hypotheses']) + list(dep.get('hypotheses') or [])
            if hyps:
                ch.append(('\nГіпотези для перевірки (не висновки)\n', 'h'))
                ch += [f'• {h["text"]} — {h["status"]}\n' for h in hyps]
            ch.append(('\n' + r['disclaimer'] + '\n', 'warn'))
            self._write22(self._j22_txt, ch)
            main = r.get('main_category')
            blk = r['per_category'].get(main) if main else None
            if blk and blk['distribution'] and blk['n_known']:
                self._j22_ch1.set(ChartSpec(title=f'Результати · {blk["title"]}', x_title='Частка, % (лінія — 95 % ДІ Вілсона)',
                                            y_title='група результату', unit='%', n=blk['n_known'],
                                            data=[Datum(d['label'], d['k'], d['n'], tuple(d['ci95']) if d['ci95'] else None)
                                                  for d in blk['distribution'] if d['k']], demo=bool(q.get('share_synthetic'))))
                courts = (blk.get('courts') or {}).get('courts') or []
                if courts and 'share' in courts[0]:
                    self._j22_ch2.set(ChartSpec(title=f'Частка «{blk["courts"]["main_label"]}» за судами', x_title='Частка, % (95 % ДІ)',
                                                y_title='суд', unit='%', n=sum(c_['n'] for c_ in courts),
                                                data=[Datum(c_['court'][:40], c_['k'], c_['n'], tuple(c_['ci95'])) for c_ in courts],
                                                demo=bool(q.get('share_synthetic'))))
                else:
                    self._j22_ch2.set(None, empty_text='Недостатньо судів із достатньою кількістю рішень для порівняння.')
            else:
                self._j22_ch1.set(None, empty_text='Недостатньо даних: немає відомих результатів у вибірці.')
                self._j22_ch2.set(None, empty_text='Недостатньо даних.')
        self._j22('JUI', job, done, page='jui22')

    # ═════════════════════════════ РЕЖИМИ Й МОДУЛІ ═════════════════════════════
    def draw_modes22(self):
        tk = self.tk
        self.heading('Режими й модулі', 'Чесний стан локальних модулів: що активне, що не встановлено і які можливості недоступні. '
                                        'Правила й TF-IDF не є нейронною мережею; нова велика мовна модель не створювалася.')
        info = self.corpus22.modules()
        tv = K.tree(self.content, [('name', 'Модуль', 420), ('kind', 'Тип', 220), ('state', 'Стан', 120), ('note', 'Примітка', 480)],
                    height=14)
        tv.tag_configure('on', foreground=GREEN)
        tv.tag_configure('off', foreground=ORANGE)
        for m in info['modules']:
            tv.insert('', 'end', values=(m['name'], m['kind'], 'активний' if m['active'] else 'не встановлено', m.get('note', '')),
                      tags=('on' if m['active'] else 'off',))
        t = self._txt22(self.content, height=12)
        ch = [('Режими\n', 'h')]
        for k, m in info['modes'].items():
            ch.append((f'{m["label"]}: ' + ('доступний' if m['available'] else 'НЕДОСТУПНИЙ') + '\n', 'ok' if m['available'] else 'warn'))
            if m.get('reason'):
                ch.append((f'   {m["reason"]}\n', 'muted'))
        ch += [('\nТермінологія\n', 'h'), 'Індексація — побудова FTS5 / TF-IDF (нічого не навчає). Зміна правил — нова версія коду '
               'класифікаторів (оцінюється на розмітці). Налаштування ваг — калібрування 7 ваг метрики S на експертних парах. Навчання '
               'параметрів моделі — у v22 не виконується (успадкована мала мережа JM-PairNet v20 — окремо, у розділі «Керування моделями»). '
               'v23.1: власна нейромережа JM-Neural навчається на реальних рішеннях ЄДРСР з офіційними категоріями '
               '(TRAIN_NEURAL_V23_WINDOWS.bat) і вмикається лише після проходження критеріїв на відкладеній вибірці.\n']
        self._write22(t, ch)
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill='x', pady=6)
        self.lbl(row, 'Тема інтерфейсу (діє після перезапуску):', size=10).pack(side='left')
        for th, lab in (('dark', 'темна графітова'), ('light', 'світла графітова')):
            self.btn(row, lab, lambda th=th: self._m22_theme(th), small=True, kind='ghost').pack(side='left', padx=4)

    def _m22_theme(self, theme):
        self.settings['theme'] = theme
        self.save_settings()
        self.notify(f'Тему «{theme}» збережено — перезапустіть програму.', 'ok')
