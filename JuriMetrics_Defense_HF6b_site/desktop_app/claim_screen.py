"""V27.0.1 · екран «Аналіз позовної заяви (PDF)» у десктопі.

Відкривається кнопкою на сторінці AI-аналітика та кнопкою «Аналіз PDF» на головній (окреме вікно, без нової вкладки
навігації). Готовий звіт можна зберегти у файл лише за дією користувача («Зберегти звіт…»). Викликає ТОЙ САМИЙ сервіс,
що й веб: jurimetrics_ai.legal27.claim_report.analyze_pdf. Байти файлу читаються в пам'ять і після аналізу
відкидаються; звіт не зберігається в історії, налаштуваннях чи журналах.
"""
from __future__ import annotations

import os

from tkinter import ttk

from . import ui_kit as UI

TITLE = 'Аналіз позовної заяви (PDF)'


class ClaimScreenMixin:
    _claim_win = None
    _claim_report = None

    # ── вікно ──
    def claim_open(self):
        tk = self.tk
        if self._claim_win is not None:
            try:
                self._claim_win.lift()
                return self._claim_win
            except tk.TclError:
                self._claim_win = None
        w = tk.Toplevel(self.root)
        w.title(TITLE)
        w.geometry('920x690')
        w.configure(bg=UI.BG)
        self._claim_win = w

        top = tk.Frame(w, bg=UI.PANEL, highlightbackground=UI.BORDER, highlightthickness=1)
        top.pack(fill='x', padx=22, pady=(22, 14))
        tk.Frame(top, height=2, bg=UI.ACCENT).pack(fill='x')
        intro = tk.Frame(top, bg=UI.PANEL)
        intro.pack(fill='x', padx=20, pady=16)
        tk.Label(intro, text=TITLE, bg=UI.PANEL, fg=UI.INK, font=('Georgia', 22)).pack(anchor='w')
        description = tk.Label(intro, bg=UI.PANEL, fg=UI.MUTED, font=(UI.FONT, 10),
                               justify='left', wraplength=820, text=(
            'Завантажте PDF із текстовим шаром (до 15 МБ і 100 сторінок). У звіті будуть витягнуті факти, '
            'правові гіпотези, перевірені джерела або пояснення, чому висновку немає. '
            'Заява обробляється в пам’яті. Скани без текстового шару не розпізнаються. '
            'Звіт має дослідницький характер.'
        ))
        description.pack(anchor='w', pady=(7, 14))
        intro.bind('<Configure>', lambda event: description.configure(wraplength=max(220, event.width)), add='+')

        row = tk.Frame(intro, bg=UI.PANEL)
        row.pack(fill='x')
        self._claim_btn = UI.button(row, 'Обрати PDF…', self.claim_pick, kind='primary')
        self._claim_btn.pack(side='left')
        self._claim_save_btn = UI.button(row, 'Зберегти звіт…', self.claim_save)
        self._claim_save_btn.configure(state='disabled', disabledforeground=UI.FAINT)
        self._claim_save_btn.pack(side='left', padx=(8, 0))
        self._claim_status = UI.label(intro, 'Файл не обрано.', size=10, fg=UI.MUTED, bg=UI.PANEL)
        self._claim_status.pack(anchor='w', pady=(9, 0))

        body = tk.Frame(w, bg=UI.PANEL, highlightbackground=UI.BORDER, highlightthickness=1)
        body.pack(fill='both', expand=True, padx=22, pady=(0, 22))
        scrollbar = ttk.Scrollbar(body, style='JM.Vertical.TScrollbar')
        scrollbar.pack(side='right', fill='y')
        self._claim_text = tk.Text(body, wrap='word', bg=UI.PANEL, fg=UI.INK, relief='flat', borderwidth=0,
                                   selectbackground=UI.ACCENT, selectforeground=UI.ACCENT_TEXT,
                                   yscrollcommand=scrollbar.set, font=(UI.FONT, 10), padx=20, pady=14)
        self._claim_text.pack(fill='both', expand=True)
        scrollbar.configure(command=self._claim_text.yview)
        self._claim_text.tag_configure('h', foreground=UI.CYAN, font=('Georgia', 13), spacing1=12, spacing3=4)
        self._claim_text.tag_configure('b', spacing3=2)
        self._claim_text.configure(state='disabled')
        w.protocol('WM_DELETE_WINDOW', self.claim_close)
        return w

    def claim_close(self):
        if self._claim_win is not None:
            try:
                self._claim_win.destroy()
            except self.tk.TclError:
                pass
        self._claim_win = None
        self._claim_report = None            # звіт не лишається в пам'яті програми після закриття вікна

    # ── дії ──
    def claim_pick(self):
        path = self.filedialog.askopenfilename(parent=self._claim_win, title='Позовна заява (PDF)',
                                               filetypes=[('PDF', '*.pdf'), ('Усі файли', '*.*')])
        if path:
            self.claim_analyze_path(path)

    def claim_analyze_path(self, path: str, *, sync: bool = False):
        from jurimetrics_ai.legal27 import claim_report as C
        try:
            size = os.path.getsize(path)
        except OSError as e:
            self._claim_render({'status': 'error', 'error': {'code': 'io', 'message': f'файл недоступний: {type(e).__name__}'}})
            return None
        if size > C.MAX_BYTES:                 # завеликий файл не читається в пам'ять узагалі
            rep = {'version': C.VERSION, 'status': 'rejected_input', 'input': {'bytes': size},
                   'error': {'code': 'too_large', 'message': C.ERRORS['too_large'].format(mb=size / 1048576,
                                                                                           lim=C.MAX_BYTES // 1048576)}}
            self._claim_render(rep)
            return rep
        with open(path, 'rb') as fh:
            data = fh.read()
        return self.claim_analyze_bytes(data, filename=os.path.basename(path), sync=sync)

    def claim_analyze_bytes(self, data: bytes, *, filename: str | None = None, sync: bool = False):
        from jurimetrics_ai.legal27 import claim_report as C
        corpus = self.corpus22
        if self._claim_win is None:
            self.claim_open()
        self._claim_status.configure(text='Аналіз… (фоновий потік)', fg=UI.MUTED)
        if sync:
            rep = C.analyze_pdf(corpus, data, filename=filename)
            self._claim_render(rep)
            return rep
        self.jobs.submit('claim', lambda: C.analyze_pdf(corpus, data, filename=filename), self._claim_render,
                         lambda exc, tb: self._claim_render({'status': 'error', 'error': {
                             'code': 'ui', 'message': f'технічна помилка: {type(exc).__name__}'}}),
                         label=TITLE)
        return None

    def _claim_render(self, rep: dict):
        from jurimetrics_ai.legal27 import claim_report as C
        self._claim_report = rep
        if self._claim_win is None:
            return
        st = {'answered': 'Готово: є перевірені джерела.', 'refused': 'Готово: висновку немає (див. причину).',
              'rejected_input': 'Файл не прийнято.', 'error': 'Помилка.'}.get(rep.get('status'), str(rep.get('status')))
        colors = {'answered': UI.GREEN, 'refused': UI.ORANGE, 'rejected_input': UI.ORANGE, 'error': UI.RED}
        self._claim_status.configure(text=st, fg=colors.get(rep.get('status'), UI.MUTED))
        self._claim_save_btn.configure(state='normal' if rep.get('status') in ('answered', 'refused') else 'disabled')
        t = self._claim_text
        t.configure(state='normal')
        t.delete('1.0', 'end')
        for title, lines in C.view_sections(rep):
            t.insert('end', title + '\n', 'h')
            for ln in lines:
                t.insert('end', '  • ' + ln + '\n', 'b')
        t.configure(state='disabled')

    def claim_save(self, path: str | None = None):
        """V27.0.1-hf2: зберегти ГОТОВИЙ звіт у файл, який обере користувач (лише за його дією). Нічого не пишеться в
        історію, корпус чи профіль програми; самого PDF у звіті немає (лише його SHA-256 і витягнуті поля)."""
        from jurimetrics_ai.legal27 import claim_report as C
        rep = self._claim_report
        if not rep or rep.get('status') not in ('answered', 'refused'):
            return None
        if path is None:
            path = self.filedialog.asksaveasfilename(parent=self._claim_win, title='Зберегти звіт', defaultextension='.html',
                                                     initialfile=C.report_filename(rep),
                                                     filetypes=[('HTML (для перегляду й друку)', '*.html'), ('Текст', '*.txt')])
        if not path:
            return None
        body = C.render_text(rep) if str(path).lower().endswith('.txt') else C.render_html(rep)
        with open(path, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(body)
        if self._claim_win is not None:
            self._claim_status.configure(text=f'Звіт збережено: {os.path.basename(path)}', fg=UI.GREEN)
        return path

    def claim_rendered_text(self) -> str:
        return self._claim_text.get('1.0', 'end') if self._claim_win is not None else ''
