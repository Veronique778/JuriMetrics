"""AI-аналітик (робочий простір) v20.4 — діалог з автономним юридичним AI (Tkinter, лише стандартна бібліотека).

Ліворуч: історія діалогу, поле введення, додавання документа, активні обставини справи (перегляд, редагування,
повторний аналіз). Праворуч: вкладки «Розпізнані факти», «Умови й перевірка» (v20.4), «Знайдені рішення», «Порівняння»,
«Статистика», «Джерела».
На вузькому вікні панелі розташовуються вертикально; межу між ними можна перетягувати.

Єдиний шлях виконання: AutonomousLegalAI.ask() / reanalyze() у постійному фоновому потоці (смуга ``ai``).
Стан аналізу зберігається поза віджетами (AnalysisController) — перехід між розділами, повернення чи зміна
користувача не губить результат і не змішує дані різних акаунтів.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction

import json
import re
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from . import ui_kit as K
from .runtime import profile_root
from .ui_kit import ACCENT, BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

_VERDICT = {'same': 'однаково', 'partial': 'частково', 'different': 'відрізняється', 'unknown': 'невідомо'}
_COND_MARK = {'met': '✔ виконано', 'not_met': '✘ не виконано', 'unknown': '? невідомо'}
_MOD_UK = {'MUST': 'MUST · обов’язково', 'MUST_NOT': 'MUST_NOT · заборонено', 'SHOULD': 'SHOULD · бажано',
           'UNKNOWN': 'UNKNOWN · стан не встановлено'}
_VER_UK = {'unverified': 'не перевірено', 'source_linked': 'є посилання', 'source_checked': 'звірено', 'expert_verified': 'експертно',
           'demo': 'ДЕМО'}
_STATUS_UK = {'asserted': 'є', 'negated': 'відсутнє / заперечено', 'unknown': 'не згадано', 'asked': 'питання',
              'not_examined': 'є, але не досліджено', 'inadmissible': 'визнано недопустимим', 'uncertain': 'невизначено',
              'reported': 'зі слів сторони', 'examined': 'суд дослідив', 'rejected': 'суд відхилив',
              'mentioned': 'згадано (наявність не встановлено)', 'present': 'є (дослідження — невідомо)'}
_EDIT_STATES = [('asserted', 'є'), ('negated', 'відсутнє'), ('not_examined', 'є, але не досліджено'),
                ('inadmissible', 'визнано недопустимим'), ('remove', '— прибрати (не згадано)')]
MAX_PROMPT = 60000


def _short(text: str, n: int) -> str:
    """Короткий підпис для таблиці-огляду (повний текст — у панелі деталей, нічого не губиться)."""
    text = ' '.join(str(text or '').split())
    return text if len(text) <= n else text[:n - 1].rstrip() + '…'


def _dump_text(widget) -> list:
    """Знімок вмісту текстового поля з тегами (для повернення до огляду порівняння)."""
    out, tags = [], ()
    for kind, value, _idx in widget.dump('1.0', 'end-1c', text=True, tag=True):
        if kind == 'tagon':
            tags = tags + (value,)
        elif kind == 'tagoff':
            tags = tuple(t for t in tags if t != value)
        elif kind == 'text':
            out.append((value, tags))
    return out


def _safe_url(url: str) -> str:
    from .native_store import safe_url
    return safe_url(url or '')


def _compact_chat_answer(data: dict) -> str:
    """Лаконічне подання у чаті; повні цитати/формули/12 критеріїв лишаються у вкладках та звіті.
    Не додає не підтверджених корпусом тверджень."""
    prompt = (data.get('prompt') or '').strip().casefold().rstrip('.!? ')
    if prompt in ('привіт', 'вітаю', 'добрий день', 'доброго дня', 'добрий вечір', 'привет', 'hello', 'hi', 'що ти вмієш',
                  'що ти можеш', 'як користуватися', 'як почати', 'помощь', 'help', 'що робити'):
        return data.get('text') or ''
    lines = []
    for w in (data.get('warnings') or []):
        if 'ДЕМО-РЕЖИМ' in w:
            lines.append('⚠ ДЕМО: наведені рішення вигадані, результати ілюстративні.')
    lim = data.get('limitations') or []
    if any('база рішень порожня' in x for x in lim):
        return ('\n'.join(lines + [
            'У мене поки немає завантажених судових рішень у новій базі AI. '
            'Тому я не можу чесно знайти схожі справи чи показати реальні відсотки. '
            'Імпортуйте рішення у розділі «Дані та імпорт» або окремо оберіть ДЕМО-режим.',
            'Ознаки опису я розпізнав; їх можна перевірити у вкладці «Розпізнані факти».',
        ]) + '\n')
    found = (data.get('lookup') or {}).get('found') or []
    hits = (data.get('search') or {}).get('hits') or []
    sample = data.get('sample')
    if found:
        lines.append(f'За номером або ID знайдено {len(found)} рішень у локальній базі.')
    q = data.get('query') or {}
    hard = [c for c in q.get('conditions', []) if c.get('modality') in ('MUST', 'MUST_NOT')]
    if hard:
        lines.append('Умови запиту: ' + '; '.join(f'[{c["id"]}] {c["modality"]} {c["label"]}' for c in hard) + '.')
    if data.get('search') and sample:
        if hits:
            lines.append(f'Підтверджено {sample.get("n", 0)} рішень (вибірка {sample.get("sample_id")}), у яких текстом рішення '
                         f'обґрунтовано ВСІ обов’язкові умови; показано {len(hits)} найближчих.')
            for h in hits[:3]:
                lines.append(f'• {h["title"]} — ✔ умови підтверджено; схожість {h["score"]:.2f}; '
                             f'{(h.get("outcome") or {}).get("label") or "результат не визначений"}.')
        else:
            lines.append('Жодне рішення не має текстового підтвердження всіх обов’язкових умов — підтверджених збігів немає.')
        if sample.get('unverified'):
            lines.append(f'⚠ Неперевірених кандидатів: {sample["unverified"]} — це НЕ збіги (бракує підтвердження умов); '
                         'див. вкладку «Умови й перевірка».')
        lines.append('Цитати, що підтверджують кожну умову, — у вкладці «Умови й перевірка».')
    elif data.get('search'):
        if hits:
            lines.append(f'Знайдено {len(hits)} найближчих рішень за вашим описом. Це оцінка схожості, а не прогноз вироку.')
            for h in hits[:3]:
                r = h.get('row') or {}
                lines.append(f'• {h["title"]} — схожість {h["score"]:.2f}; '
                             f'{(h.get("outcome") or {}).get("label") or "результат не визначений"}.')
                if r.get('source_url') and data.get('mode') != 'demo':
                    lines.append('  Джерело: ' + r['source_url'])
        else:
            lines.append('Схожих справ за цими умовами в доступній базі не знайдено. Це не висновок про весь ЄДРСР.')
    cc = data.get('court_comparison')
    if cc:
        lines.append(f'Порівняння судів: {cc.get("courts", 0)} судів, n={cc.get("n", 0)}. Деталі — у вкладці «Порівняння». '
                     'Розбіжності — кандидати для експертної перевірки, а не докази порушень.')
    if data.get('stats'):
        from jurimetrics_ai.autonomous_engine.statistics import share_text
        st = data['stats']
        if st.get('insufficient') or not st.get('n'):
            lines.append(f'Статистика: недостатньо даних ({st["scope"]}, n={st.get("n", 0)}).')
        else:
            lines.append(f'Статистика за групою: {st["scope"]}, n={st["n"]}' +
                         (f' (та сама вибірка {st["sample_id"]})' if st.get('sample_id') else '. Це всі записи групи, не лише схожі') + '.')
            section = next((x for x in st.get('sections', []) if x.get('key') == 'outcomes'), None)
            if section:
                for r in section.get('rows', [])[:3]:
                    lines.append(f'• {r["label"]}: {r["k"]}/{r["n"]} ({share_text(r)}).')
                if (section.get('missing') or {}).get('k'):
                    lines.append(f'• Результат не визначено: {section["missing"]["k"]} (поза знаменником).')
        lines.append('Діаграма й джерела — у вкладці «Статистика».')
    if not lines:
        lines.append('Запит розібрано. Результат і розпізнані ознаки дивіться в панелі праворуч.')
    if (data.get('questions') or []) and not hits:
        lines.append('Уточнення: ' + data['questions'][0])
    if found or hits:
        lines.append('Повні критерії порівняння, докази та цитати — у вкладках праворуч.')
    return '\n'.join(lines) + '\n'


# ───────────────────────────── стан поза віджетами ─────────────────────────────
@dataclass
class AIState:
    session_id: int | None = None
    last: dict | None = None
    context: dict | None = None
    draft: str = ''
    pending_prompt: str = ''
    started_at: float = 0.0
    error: str = ''
    error_details: str = ''
    seq: int = 0
    log: list = field(default_factory=list)


class AnalysisController:
    """Стан AI-аналітика окремо для кожного користувача (0 — гість)."""

    def __init__(self):
        self._states: dict[int, AIState] = {}

    def state(self, user_id: int) -> AIState:
        st = self._states.get(int(user_id or 0))
        if st is None:
            st = AIState()
            self._states[int(user_id or 0)] = st
        return st

    def reset(self, user_id: int) -> AIState:
        self._states[int(user_id or 0)] = AIState()
        return self._states[int(user_id or 0)]


def _drafts_path() -> Path:
    return profile_root() / 'drafts_v20_3.json'


def load_drafts() -> dict:
    try:
        return json.loads(_drafts_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


LAST_DRAFT_ERROR = ''


def save_draft(user_id: int, text: str) -> bool:
    """Атомарне збереження чернетки. v20.5: помилка запису більше не ковтається мовчки — повертається False,
    причина — у LAST_DRAFT_ERROR і журналі (інтерфейс показує попередження про ризик втрати чернетки)."""
    global LAST_DRAFT_ERROR
    try:
        d = load_drafts()
        if text.strip():
            d[str(int(user_id or 0))] = {'text': text[:MAX_PROMPT], 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}
        else:
            d.pop(str(int(user_id or 0)), None)
        p = _drafts_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
        tmp.replace(p)
        LAST_DRAFT_ERROR = ''
        return True
    except OSError as exc:
        import logging
        LAST_DRAFT_ERROR = f'Чернетку не збережено: {exc}'
        logging.getLogger('jurimetrics.desktop').warning(LAST_DRAFT_ERROR)
        return False


class AIChatMixin:
    """AI-аналітик (робочий простір) + картка справи + імпорт у новий AI (сумісність)."""

    # ───────────────────────────── рушій і стан ─────────────────────────────
    @property
    def ai_engine(self):
        eng = getattr(self, '_ai_engine', None)
        if eng is None:
            from jurimetrics_ai.autonomous_engine import AutonomousLegalAI
            home = profile_root()
            eng = AutonomousLegalAI(home / 'autonomous_ai.sqlite3', law_lookup=self._ai_law_lookup,
                                    ontology_user_file=home / 'ontology_user.json')
            self._ai_engine = eng
        return eng

    def _ai_law_lookup(self, code: str, article: str, on_date: str) -> list:
        try:
            rows = self.store.law_editions(article, on_date[:10] if on_date else '')
        except Exception:  # noqa: BLE001
            return []
        return [(r[3], r[4], r[5], r[6]) for r in rows]

    def _ai_ctl(self) -> AnalysisController:
        ctl = getattr(self, '_ai_controller', None)
        if ctl is None:
            ctl = AnalysisController()
            self._ai_controller = ctl
        return ctl

    def _ai_state(self):
        self._ai_ctl()
        if not hasattr(self, '_ai_demo'):
            self._ai_demo = self.tk.BooleanVar(value=False)
            self._ai_incompat = self.tk.BooleanVar(value=False)
        return self._ai_ctl().state(self.user_id)

    @property
    def _ai_busy(self) -> bool:
        return self.jobs.busy('ai')

    @property
    def _ai_last(self):
        return self._ai_ctl().state(self.user_id).last

    @_ai_last.setter
    def _ai_last(self, value):
        self._ai_ctl().state(self.user_id).last = value

    @property
    def _ai_session(self):
        return self._ai_ctl().state(self.user_id).session_id

    @_ai_session.setter
    def _ai_session(self, value):
        self._ai_ctl().state(self.user_id).session_id = value

    @property
    def _ai_session_user(self):
        return self.user_id

    @_ai_session_user.setter
    def _ai_session_user(self, value):
        pass

    # ───────────────────────────── фонові задачі (сумісність) ─────────────────────────────
    def _ai_run_bg(self, label: str, fn, on_done, on_error=None):
        def err(exc, tb):
            self._log_error(label, tb)
            if on_error:
                on_error(exc)
            else:
                self.notify(f'{label}: {exc}', 'error', details=tb)
        self.jobs.submit('io', fn, on_done, err, label=label)

    def _ai_progress(self, msg: str):
        """Безпечно з будь-якого потоку: повідомлення передається в головний потік через чергу."""
        self.jobs.progress('io', str(msg))

    # ───────────────────────────── розмітка вкладки ─────────────────────────────
    def draw_ai(self):
        st = self._ai_state()
        tk, ttk = self.tk, self.ttk
        if not st.draft:
            st.draft = (load_drafts().get(str(int(self.user_id or 0))) or {}).get('text', '')
        head = tk.Frame(self.content, bg=BG)
        head.pack(fill='x')
        self.lbl(head, 'AI-аналітик', size=20, weight='bold').pack(side='left')
        self.lbl(head, '  автономний: правила, онтологія, пошук і статистика на ваших рішеннях — не мовна модель, без мережі',
                 size=9, fg=MUTED).pack(side='left', pady=(8, 0))
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill='x', pady=(6, 6))
        self.lbl(top, 'Діалог:', fg=MUTED, size=10).pack(side='left')
        self._ai_sessions = []
        self._ai_session_var = tk.StringVar()
        self._ai_session_box = ttk.Combobox(top, textvariable=self._ai_session_var, state='readonly', width=44, style='JM.TCombobox')
        self._ai_session_box.pack(side='left', padx=6)
        self._ai_session_box.bind('<<ComboboxSelected>>', lambda e: self._ai_open_selected_session())
        self.btn(top, 'Новий діалог', self._ai_new_session, small=True).pack(side='left', padx=4)
        ttk.Checkbutton(top, text='Показувати непорівнянні', variable=self._ai_incompat, style='JM.TCheckbutton').pack(side='left')
        self._ai_info = self.lbl(top, '', fg=MUTED, size=8)
        self._ai_info.pack(side='right')
        self._ai_pane = tk.PanedWindow(self.content, orient='horizontal', bg=BG, sashwidth=7, bd=0, sashrelief='flat')
        self._ai_pane.pack(fill='both', expand=True)
        left = tk.Frame(self._ai_pane, bg=BG)
        right = tk.Frame(self._ai_pane, bg=BG)
        self._ai_pane.add(left, minsize=360, stretch='always')
        self._ai_pane.add(right, minsize=340, stretch='always')
        self._ai_left, self._ai_right = left, right
        self._ai_orient = 'horizontal'
        self.content.bind('<Configure>', self._ai_relayout, add='+')
        self.after(80, self._ai_place_sash)
        self._ai_build_left(left)
        self._ai_build_right(right)
        self._ai_refresh_sessions()
        self._ai_update_info()
        if st.last is not None:
            self._ai_render(st.last, append=False)
        elif st.session_id is not None:
            self._ai_load_session(st.session_id)
        else:
            self._ai_welcome()
        self._ai_render_context(st.context)
        if self._ai_busy and st.pending_prompt:
            self._ai_write('\nВи: ' + st.pending_prompt + '\n', 'user')
            self._ai_busy_ui(True)
        if st.error:
            self._ai_show_error(st.error, st.error_details)
        prefill = getattr(self, 'ai_prefill', '')
        if prefill:
            self.ai_prefill = ''
            self._ai_rich.set(prefill)
            self.after(120, self._ai_send)

    def _ai_place_sash(self):
        try:
            if self._ai_pane.winfo_exists():
                w = self._ai_pane.winfo_width()
                h = self._ai_pane.winfo_height()
                if self._ai_orient == 'horizontal':
                    self._ai_pane.sash_place(0, int(w * 0.5), 1)
                else:
                    # v20.5: у вертикальному компонуванні результатам — більше місця (поле введення лишається видимим)
                    self._ai_pane.sash_place(0, 1, int(h * 0.40))
        except self.tk.TclError:
            pass

    def _ai_toggle_results(self):
        """v20.5: розгорнути панель результатів на весь розмір / повернути діалог (зручно на 1024×768 і при масштабі 150 %)."""
        try:
            pane = self._ai_pane
            panes = pane.panes()
            if not self._ai_results_max and len(panes) < 2:
                return
            if not self._ai_results_max:
                left = self.root.nametowidget(str(panes[0]))
                pane.forget(left)
                self._ai_results_left = left
                self._ai_results_max = True
                self._ai_max_btn.configure(text='⤡ Повернути діалог')
            else:
                left = getattr(self, '_ai_results_left', None)
                right = self.root.nametowidget(str(panes[0]))
                if left is not None:
                    pane.forget(right)
                    pane.add(left, minsize=360, stretch='always')
                    pane.add(right, minsize=340, stretch='always')
                self._ai_results_max = False
                self._ai_max_btn.configure(text='⤢ Результати на весь розмір')
                self.after(30, self._ai_place_sash)
        except self.tk.TclError as exc:
            self.notify(f'Не вдалося змінити компонування: {exc}', 'warn')

    def _ai_relayout(self, event=None):
        """Вузьке вікно → панелі одна над одною; широке → поруч."""
        try:
            pane = self._ai_pane
            if not pane.winfo_exists():
                return
            w = self.content.winfo_width()
        except (AttributeError, self.tk.TclError):
            return
        want = 'vertical' if w < 980 else 'horizontal'
        if want != self._ai_orient:
            self._ai_orient = want
            pane.configure(orient=want)
            self.after(30, self._ai_place_sash)

    def _ai_build_left(self, left):
        tk = self.tk
        # Нижні елементи пакуються першими (side=bottom): поле введення й кнопки видно навіть у низькому вікні,
        # а історія діалогу займає решту місця.
        bar = tk.Frame(left, bg=BG)
        bar.pack(side='bottom', fill='x', pady=(4, 0))
        self._ai_send_btn = self.btn(bar, 'Надіслати', self._ai_send, primary=True, tooltip='Ctrl+Enter')
        self._ai_send_btn.pack(side='left')
        self.btn(bar, 'Додати документ', self._ai_attach, tooltip='TXT, DOCX, PDF, RTF, HTML — з попереднім переглядом').pack(side='left', padx=6)
        self.btn(bar, 'Копіювати відповідь', self._ai_copy_answer, small=True).pack(side='left')
        self.btn(bar, 'Зберегти звіт', self._ai_export, small=True).pack(side='right')
        self.btn(bar, 'До збереженого', self._ai_save_item, small=True).pack(side='right', padx=6)
        self._ai_rich = K.RichTextInput(left, self.life, height=4, max_chars=MAX_PROMPT, on_change=self._ai_draft_changed,
                                        on_submit=self._ai_send, on_large_paste=self._ai_large_paste,
                                        placeholder='Ctrl+Enter — надіслати · можна вставляти великі тексти рішень')
        self._ai_rich.pack(side='bottom', fill='x', pady=(4, 0))
        self._ai_input = self._ai_rich.text          # сумісність зі старими тестами/кодом
        self._ai_rich.set(self._ai_state().draft or '')
        self._ai_err_box = tk.Frame(left, bg=BG)
        self._ai_err_box.pack(side='bottom', fill='x')
        self._ai_status_row = tk.Frame(left, bg=BG)
        self._ai_status_row.pack(side='bottom', fill='x')
        self._ai_act = K.ActivityBar(self._ai_status_row, self.life, height=4, bg=BG, width=120)
        self._ai_act.pack(side='left', padx=(0, 8), pady=4)
        self._ai_stage = self.lbl(self._ai_status_row, '', size=9, fg=MUTED)
        self._ai_stage.pack(side='left')
        self._ai_cancel_btn = self.btn(self._ai_status_row, 'Не чекати результату', self._ai_cancel, small=True, kind='ghost',
                                       tooltip='Рушій не перериває розрахунок, але його результат не буде показано')
        self._ai_ctx_box = tk.Frame(left, bg=SURFACE, padx=10, pady=6)
        self._ai_ctx_box.pack(side='bottom', fill='x', pady=(6, 0))
        holder = tk.Frame(left, bg=PANEL)
        holder.pack(side='top', fill='both', expand=True)
        self._ai_log = tk.Text(holder, wrap='word', bg=PANEL, fg=INK, insertbackground=INK, relief='flat', borderwidth=0,
                               font=('Segoe UI', 10), padx=12, pady=10, state='disabled', cursor='arrow', height=5)
        sc = self.ttk.Scrollbar(holder, command=self._ai_log.yview)
        self._ai_log.configure(yscrollcommand=sc.set)
        sc.pack(side='right', fill='y')
        self._ai_log.pack(side='left', fill='both', expand=True)
        for tag, opts in {'user': dict(foreground=CYAN, font=('Segoe UI Semibold', 10), spacing1=6),
                          'h': dict(foreground=CYAN, font=('Segoe UI Semibold', 11), spacing1=8),
                          'warn': dict(foreground=ORANGE), 'muted': dict(foreground=MUTED), 'q': dict(foreground=GREEN),
                          'link': dict(foreground='#8fd0ff', underline=True), 'err': dict(foreground=RED),
                          'pending': dict(foreground=MUTED, font=('Segoe UI', 9, 'italic'))}.items():
            self._ai_log.tag_configure(tag, **opts)
        self._ai_log.tag_bind('link', '<Enter>', lambda e: self._ai_log.configure(cursor='hand2'))
        self._ai_log.tag_bind('link', '<Leave>', lambda e: self._ai_log.configure(cursor='arrow'))
        K.context_menu(self._ai_log, readonly=True, extra=[('Копіювати всю відповідь', self._ai_copy_answer)])
        self._ai_dnd = self._ai_enable_dnd(self._ai_rich.text)
        if self._ai_dnd:
            self._ai_rich.hint.configure(text='Ctrl+Enter — надіслати · можна перетягнути файл у поле')

    def _ai_build_right(self, right):
        tk = self.tk
        tools = tk.Frame(right, bg=BG)
        tools.pack(fill='x')
        self._ai_max_btn = self.btn(tools, '⤢ Результати на весь розмір', self._ai_toggle_results, small=True, kind='ghost',
                                    tooltip='Тимчасово сховати діалог, щоб читати таблиці й порівняння (ще раз — повернути)')
        self._ai_max_btn.pack(side='right')
        self._ai_results_max = False
        self._ai_nb = self.ttk.Notebook(right, style='JM.TNotebook')
        self._ai_nb.pack(fill='both', expand=True)
        self._ai_tabs = {}
        for key, title in (('facts', 'Розпізнані факти'), ('verify', 'Умови й перевірка'), ('cases', 'Знайдені рішення'),
                           ('compare', 'Порівняння'), ('stats', 'Статистика'), ('sources', 'Джерела')):
            f = tk.Frame(self._ai_nb, bg=BG)
            self._ai_nb.add(f, text=title)
            self._ai_tabs[key] = f
        self._ai_build_result_tabs()

    def _ai_enable_dnd(self, widget) -> bool:
        """Перетягування файлів — лише якщо встановлено необов’язковий пакет tkinterdnd2 (інакше кнопка «Додати документ»)."""
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore
            TkinterDnD._require(self.root)  # noqa: SLF001
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind('<<Drop>>', lambda e: self._ai_add_files(list(widget.tk.splitlist(e.data))))
            return True
        except Exception:  # noqa: BLE001
            return False

    def _ai_welcome(self):
        self._ai_write('Вітаю! Я — автономний юридичний AI JuriMetrics. Працюю лише локально, на рішеннях у вашій базі.\n', 'h')
        self._ai_write('Я використовую правила, онтологію юридичних понять, пошукові й статистичні алгоритми — '
                       'це не навчена велика мовна модель.\n', 'muted')
        self._ai_write('Приклади:\n', 'muted')
        for ex in ('Водій відмовився від проходження огляду, проте відеозапису відмови немає. Знайди справи за ч. 1 ст. 130 КУпАП.',
                   'Тепер лише ті, де немає відеозапису.', 'Порівняй рішення цих судів.'):
            tag = f'ex{abs(hash(ex)) % 10 ** 6}'
            self._ai_write('  «' + ex + '»\n', ('q', tag))
            self._ai_log.tag_bind(tag, '<Button-1>', lambda e, t=ex: self._ai_rich.set(t))
        n = 0
        try:
            n = self.ai_engine.storage.count_cases()
        except Exception:  # noqa: BLE001
            pass
        if n == 0:
            self._ai_write('\nЛокальна база рішень поки порожня. Імпортуйте рішення в розділі «Дані та імпорт» або увімкніть '
                           'ДЕМО-дані, щоб побачити роботу на синтетичних прикладах.\n', 'warn')

    # ───────────────────────────── діалоги / історія ─────────────────────────────
    def _ai_refresh_sessions(self):
        try:
            self._ai_sessions = self.ai_engine.storage.sessions(self.user_id)
        except Exception:  # noqa: BLE001
            self._ai_sessions = []
        values = [f'#{s["id"]} · {s["updated_at"][:16].replace("T", " ")} · {s["title"][:40]}' for s in self._ai_sessions]
        try:
            self._ai_session_box.configure(values=values)
            sid = self._ai_session
            if sid is not None:
                for v, s in zip(values, self._ai_sessions):
                    if s['id'] == sid:
                        self._ai_session_var.set(v)
        except (AttributeError, self.tk.TclError):
            pass

    def _ai_open_selected_session(self):
        idx = self._ai_session_box.current()
        if 0 <= idx < len(self._ai_sessions):
            st = self._ai_state()
            st.session_id = self._ai_sessions[idx]['id']
            st.last = None
            self._ai_load_session(st.session_id)
            self._ai_load_context()

    def _ai_load_session(self, sid: int):
        try:
            msgs = self.ai_engine.storage.messages(sid, self.user_id)
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Діалог недоступний: {exc}', 'warn')
            return
        self._ai_clear_log()
        last = None
        for m in msgs:
            if m['role'] == 'user':
                self._ai_write('\nВи: ' + m['content'] + '\n', 'user')
            else:
                self._ai_write_answer(_compact_chat_answer(m['payload']) if m.get('payload') else m['content'])
                last = m['payload']
        if last:
            self._ai_state().last = last
            self._ai_fill_results(last)
        # v20.5: відкритий діалог стає активним — наступні репліки продовжують його умови (і після перезапуску програми)
        if self._ai_state().session_id != sid:
            self._ai_state().session_id = sid
            self._ai_load_context()

    def _ai_load_context(self):
        st = self._ai_state()
        try:
            st.context = self.ai_engine.active_context(st.session_id, self.user_id)
        except Exception:  # noqa: BLE001
            st.context = None
        self._ai_render_context(st.context)

    def _ai_new_session(self):
        st = self._ai_state()
        st.session_id, st.last, st.context, st.error = None, None, None, ''
        self._ai_session_var.set('')
        self._ai_clear_log()
        self._ai_build_result_tabs()
        self._ai_render_context(None)
        self._ai_clear_error()
        self._ai_welcome()

    def _ai_update_info(self):
        try:
            d = self.ai_engine.storage.summary()
            sem = 'так' if self.ai_engine.indexer.ri and self.ai_engine.indexer.ri.ready else 'ні'
            nn = (self.ai_engine.storage.active_model() or {}).get('version') or 'не активна'
            self._ai_info.configure(text=f'База: {d["cases"]} рішень · семантика: {sem} · JM-PairNet: {nn}')
        except Exception as exc:  # noqa: BLE001
            self._ai_info.configure(text=f'Рушій недоступний: {exc}')

    # ───────────────────────────── введення, чернетки, документи ─────────────────────────────
    def _ai_draft_changed(self, text: str):
        st = self._ai_state()
        st.draft = text
        if not save_draft(self.user_id, text) and not getattr(self, '_draft_warned', False):
            self._draft_warned = True        # текст лишається в пам'яті; попереджаємо один раз, щоб не заважати введенню
            self.notify(LAST_DRAFT_ERROR + ' Текст у полі збережено лише до закриття програми.', 'warn')

    def _ai_leave(self):
        rich = getattr(self, '_ai_rich', None)
        try:
            if rich is not None and rich.winfo_exists():
                st = self._ai_state()
                st.draft = rich.get()
                save_draft(self.user_id, st.draft)
        except self.tk.TclError:
            pass

    def _ai_large_paste(self, data: str):
        """Вставлено більше, ніж уміщує поле: запропонувати додати як документ (з попереднім переглядом)."""
        self._ai_preview_document('Вставлений текст', data)

    def _ai_attach(self):
        names = self.filedialog.askopenfilenames(title='Документи справи',
                                                 filetypes=[('Документи', '*.txt *.docx *.pdf *.rtf *.html *.htm *.md'),
                                                            ('Усі файли', '*.*')])
        if names:
            self._ai_add_files(list(names))

    def _ai_add_files(self, names: list[str]):
        from jurimetrics_ai.autonomous_engine.importer import bytes_to_text
        texts = []
        for name in names[:10]:
            try:
                data = Path(name).read_bytes()
                if len(data) > 30 * 1024 * 1024:
                    raise ValueError('файл завеликий (> 30 МБ)')
                texts.append((Path(name).name, bytes_to_text(name, data)))
            except (OSError, ValueError) as exc:
                self.notify(f'{Path(name).name}: {exc}', 'error')
        for title, text in texts:
            self._ai_preview_document(title, text)

    def _ai_preview_document(self, title: str, text: str):
        tk = self.tk
        text = (text or '').strip()
        if not text:
            self.notify(f'{title}: текст не знайдено (можливо, скан без текстового шару).', 'warn')
            return
        top = tk.Toplevel(self.root)
        top.title('Попередній перегляд — ' + title)
        top.geometry('860x620')
        top.configure(bg=BG)
        room = MAX_PROMPT - len(self._ai_rich.get())
        info = f'{title}: {len(text):,} символів'.replace(',', ' ')
        if len(text) > room:
            info += f' · у поле поміститься {max(0, room):,}'.replace(',', ' ') + ' — решту буде відкинуто (скоротіть або залиште суть)'
        self.lbl(top, info, size=10, fg=ORANGE if len(text) > room else MUTED).pack(anchor='w', padx=12, pady=(10, 4))
        t = K.text_box(top)
        # Tk on Windows takes minutes to wrap a single 200k-character paragraph.
        # Edit the same preview in pages, keeping changes when moving between them.
        preview = text[:200000]
        pages = [preview[i:i + 4000] for i in range(0, len(preview), 4000)]
        page = 0
        t.insert('1.0', pages[page])
        bar = tk.Frame(top, bg=BG)
        bar.pack(fill='x', padx=12, pady=8)

        def add():
            pages[page] = t.get('1.0', 'end-1c')
            body = ''.join(pages).strip()
            self._ai_rich.insert_text(body[:max(0, MAX_PROMPT - len(self._ai_rich.get()) - 1)])
            self._ai_draft_changed(self._ai_rich.get())
            top.destroy()
        if len(pages) > 1:
            counter = tk.StringVar(value=f'1 / {len(pages)}')

            def turn(delta):
                nonlocal page
                pages[page] = t.get('1.0', 'end-1c')
                page = max(0, min(page + delta, len(pages) - 1))
                t.delete('1.0', 'end')
                t.insert('1.0', pages[page])
                counter.set(f'{page + 1} / {len(pages)}')

            self.btn(bar, '‹', lambda: turn(-1)).pack(side='left')
            tk.Label(bar, textvariable=counter, bg=BG, fg=MUTED).pack(side='left')
            self.btn(bar, '›', lambda: turn(1)).pack(side='left')
        self.btn(bar, 'Додати до запиту', add, primary=True).pack(side='left')
        self.btn(bar, 'Скасувати', top.destroy).pack(side='left', padx=6)
        self.lbl(bar, 'Текст можна відредагувати перед додаванням (наприклад, прибрати персональні дані).', size=9,
                 fg=MUTED).pack(side='left', padx=10)

    # ───────────────────────────── запит ─────────────────────────────
    def _ai_send(self):
        st = self._ai_state()
        prompt = self._ai_rich.get().strip()
        if not prompt:
            self.notify('Опишіть справу або поставте питання.', 'info')
            return
        if len(prompt) > MAX_PROMPT:
            self.notify(f'Запит задовгий (понад {MAX_PROMPT:,} символів). Скоротіть опис.'.replace(',', ' '), 'warn')
            return
        if self._ai_busy:
            self.notify('Зачекайте: попередній запит ще обробляється.', 'info')
            return
        self._ai_clear_error()
        uid, sid = self.user_id, st.session_id
        demo, incompat = False, self._ai_incompat.get()
        eng = self.ai_engine
        st.pending_prompt, st.started_at, st.error = prompt, time.time(), ''
        self._ai_rich.clear()
        st.draft = ''
        save_draft(uid, '')
        self._ai_write('\nВи: ' + prompt + '\n', 'user')

        def job():
            resp = eng.ask(prompt, user_id=uid, session_id=sid, demo=demo, include_incompatible=incompat)
            ctx = eng.active_context(resp.session_id, uid) if resp.session_id else None
            return resp, ctx
        self._ai_submit(uid, job, prompt, demo)

    def _ai_submit(self, uid: int, job, prompt: str, demo: bool):
        ctl = self._ai_ctl()
        st = ctl.state(uid)
        st.seq += 1
        my_seq = st.seq

        def done(res):
            resp, ctx = res
            s = ctl.state(uid)
            if s.seq != my_seq:          # користувач відмовився чекати або надіслав новий запит
                return
            s.session_id = resp.session_id
            s.last = resp.to_dict()
            s.context = ctx
            s.pending_prompt = ''
            if self._ai_visible(uid):
                self._ai_busy_ui(False)
                self._ai_render(s.last)
                self._ai_render_context(ctx)
                self._ai_refresh_sessions()
                n = len((s.last.get('search') or {}).get('hits', []))
                self.status.set(f'AI-аналітик: знайдено {n} рішень · {s.last["timings"].get("total", 0):.2f} с'
                                + (' · ДЕМО' if demo else ''))
            else:
                self.notify('AI завершив аналіз. Результат — у розділі «AI-аналітик».', 'ok',
                            action=('Відкрити', lambda: self.show('ai')))

        def fail(exc, tb):
            s = ctl.state(uid)
            if s.seq != my_seq:
                return
            self._log_error('ai_request', tb)
            s.error, s.error_details = str(exc) or exc.__class__.__name__, tb
            if not self._ai_rich_exists() or not self._ai_rich.get().strip():
                s.draft = s.pending_prompt
            s.pending_prompt = ''
            if self._ai_visible(uid):
                self._ai_busy_ui(False)
                if s.draft:
                    self._ai_rich.set(s.draft)
                self._ai_show_error(s.error, tb)
            else:
                self.notify(f'AI: помилка аналізу — {exc}', 'error', details=tb)
        self.jobs.submit('ai', job, done, fail, label='AI аналізує запит')
        self._ai_busy_ui(True)

    def _ai_visible(self, uid: int) -> bool:
        return (self.tab == 'ai' and uid == self.user_id and not self._closed and self._ai_rich_exists())

    def _ai_rich_exists(self) -> bool:
        try:
            return self._ai_rich.winfo_exists()
        except (AttributeError, self.tk.TclError):
            return False

    def _ai_cancel(self):
        st = self._ai_state()
        st.seq += 1                      # результат поточного запиту буде проігноровано
        prompt, st.pending_prompt = st.pending_prompt, ''
        self._ai_busy_ui(False)
        self._ai_write('Очікування скасовано: результат цього запиту не буде показано.\n', 'muted')
        if prompt and not self._ai_rich.get().strip():
            self._ai_rich.set(prompt)

    def _ai_busy_ui(self, busy: bool):
        try:
            if busy:
                self._ai_act.start()
                self._ai_send_btn.configure(state='disabled', text='Аналіз…')
                self._ai_cancel_btn.pack(side='left', padx=8, pady=2)
                self._ai_tick()
            else:
                self._ai_act.stop()
                self._ai_send_btn.configure(state='normal', text='Надіслати')
                self._ai_cancel_btn.pack_forget()
                self._ai_stage.configure(text='')
        except (AttributeError, self.tk.TclError):
            pass

    def _ai_tick(self):
        st = self._ai_state()
        if not self._ai_busy or not st.pending_prompt:
            return
        try:
            if not self._ai_stage.winfo_exists():
                return
            self._ai_stage.configure(text=f'AI аналізує запит · {time.time() - st.started_at:.0f} с')
        except self.tk.TclError:
            return
        self.after(500, self._ai_tick)

    def _ai_show_error(self, message: str, details: str = ''):
        self._ai_clear_error()
        box = self.tk.Frame(self._ai_err_box, bg='#4d2328', padx=10, pady=6)
        box.pack(fill='x', pady=(4, 0))
        self.lbl(box, f'✕ Помилка аналізу: {message}', size=10, fg='#ffd9dc', bg='#4d2328', wraplength=520,
                 justify='left').pack(side='left', fill='x', expand=True)
        self.btn(box, 'Повторити', self._ai_send, small=True).pack(side='right')
        if details:
            self.btn(box, 'Деталі', lambda: K.show_text_window(self.root, 'Деталі помилки', details), small=True,
                     kind='ghost').pack(side='right', padx=4)

    def _ai_clear_error(self):
        st = self._ai_state()
        st.error = ''
        try:
            for w in self._ai_err_box.winfo_children():
                w.destroy()
        except (AttributeError, self.tk.TclError):
            pass

    # ───────────────────────────── вивід у чат ─────────────────────────────
    def _ai_render(self, data: dict, append: bool = True):
        if not append:
            self._ai_clear_log()
            self._ai_write('Ви: ' + data.get('prompt', '') + '\n', 'user')
        self._ai_write_answer(_compact_chat_answer(data))
        self._ai_fill_results(data)
        if data.get('sample') and 'verify' in self._ai_tabs:
            self._ai_nb.select(self._ai_tabs['verify'])
        elif (data.get('stats') or {}).get('n', 0) > 0:
            self._ai_nb.select(self._ai_tabs['stats'])
        elif (data.get('search') or {}).get('hits'):
            self._ai_nb.select(self._ai_tabs['cases'])

    def _ai_write_answer(self, text: str):
        for line in (text or '').splitlines():
            if line.startswith('■ '):
                self._ai_write(line[2:] + '\n', 'h')
            elif line.startswith('⚠'):
                self._ai_write(line + '\n', 'warn')
            elif line.startswith('? ') or line.startswith('Уточнення:'):
                self._ai_write(line + '\n', 'q')
            else:
                m = re.search(r'(https?://\S+)', line)
                if m and _safe_url(m.group(1).rstrip('.,;)')):
                    url = m.group(1).rstrip('.,;)')
                    self._ai_write(line[:m.start()])
                    tag = f'url{abs(hash(url)) % 10 ** 9}'
                    self._ai_write(url, ('link', tag))
                    self._ai_log.tag_bind(tag, '<Button-1>', lambda e, u=url: webbrowser.open(u))
                    self._ai_write(line[m.start() + len(url):] + '\n')
                else:
                    self._ai_write(line + '\n', 'muted' if line.startswith('    ') else None)
        try:
            self._ai_log.see('end')
        except self.tk.TclError:
            pass

    def _ai_write(self, text: str, tags=None):
        try:
            self._ai_log.configure(state='normal')
            self._ai_log.insert('end', text, tags if tags else ())
            self._ai_log.configure(state='disabled')
            self._ai_log.see('end')
        except (AttributeError, self.tk.TclError):
            pass

    def _ai_clear_log(self):
        try:
            self._ai_log.configure(state='normal')
            self._ai_log.delete('1.0', 'end')
            self._ai_log.configure(state='disabled')
        except (AttributeError, self.tk.TclError):
            pass

    def _ai_copy_answer(self):
        data = self._ai_last
        text = (data or {}).get('text') or ''
        if not text:
            try:
                text = self._ai_log.get('1.0', 'end-1c')
            except self.tk.TclError:
                text = ''
        if not text.strip():
            self.notify('Немає відповіді для копіювання.', 'info')
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.notify('Повну відповідь скопійовано в буфер обміну.', 'ok')

    # ───────────────────────────── активний контекст ─────────────────────────────
    def _ai_render_context(self, ctx: dict | None):
        box = getattr(self, '_ai_ctx_box', None)
        if box is None:
            return
        try:
            for w in box.winfo_children():
                w.destroy()
        except self.tk.TclError:
            return
        head = self.tk.Frame(box, bg=SURFACE)
        head.pack(fill='x')
        self.lbl(head, 'Активні обставини справи', size=10, weight='bold', fg=CYAN, bg=SURFACE).pack(side='left')
        if not ctx:
            self.lbl(box, 'З’являться після першого запиту в діалозі. Їх можна буде переглянути, виправити й повторити аналіз '
                          '(нічого не вигадується — лише те, що ви написали або змінили).', size=9, fg=MUTED, bg=SURFACE,
                     wraplength=520, justify='left').pack(anchor='w')
            return
        self.btn(head, 'Редагувати', self._ai_edit_context, small=True).pack(side='right')
        self.btn(head, 'Повторний аналіз', lambda: self._ai_reanalyze(ctx), small=True, primary=True).pack(side='right', padx=6)
        pn = ctx.get('primary_norm') or {}
        norm = ((f'ч. {pn["part"]} ' if pn.get('part') else '') + f'ст. {pn.get("article")} {pn.get("code") or "(кодекс не визначено)"}') \
            if pn.get('article') else 'норму не визначено'
        per = ctx.get('period') or {}
        bits = [f'Норма: {norm}']
        if per:
            bits.append(f'період: {per.get("from") or "…"} — {per.get("to") or "…"}')
        if ctx.get('instances'):
            bits.append('інстанція: ' + ', '.join(ctx['instances']))
        self.lbl(box, ' · '.join(bits), size=9, fg=INK, bg=SURFACE, wraplength=540, justify='left').pack(anchor='w')
        items = [i for i in ctx.get('items', []) if i.get('status') in ('asserted', 'negated')]
        case_items = [i for i in items if i.get('origin') == 'case']
        crit = [i for i in items if i.get('origin') == 'criterion']
        if case_items:
            self.lbl(box, 'Обставини: ' + '; '.join(f'{i["label"]} — {_STATUS_UK.get(i.get("qualifier") or i["status"], i["status"])}'
                                                    for i in case_items[:10]), size=9, fg=INK, bg=SURFACE, wraplength=540,
                     justify='left').pack(anchor='w')
        if crit:
            self.lbl(box, 'Критерії відбору: ' + '; '.join(('лише ' if i.get('strict') else '') +
                                                          f'{i["label"]} — {_STATUS_UK.get(i.get("qualifier") or i["status"], i["status"])}'
                                                          for i in crit[:10]), size=9, fg=GREEN, bg=SURFACE, wraplength=540,
                     justify='left').pack(anchor='w')
        unknown = ctx.get('not_mentioned') or []
        if unknown:
            self.lbl(box, 'Не згадано (невідомо): ' + ', '.join(str(x) for x in unknown[:8]), size=8, fg=MUTED, bg=SURFACE,
                     wraplength=540, justify='left').pack(anchor='w')

    def _ai_edit_context(self):
        st = self._ai_state()
        ctx = json.loads(json.dumps(st.context or {}))
        if not ctx:
            return
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title('Активні обставини справи')
        top.geometry('900x620')
        top.configure(bg=BG)
        self.lbl(top, 'Змініть стан обставин або критерії відбору. Повторний аналіз використає лише ці дані — без '
                      'нового розбору тексту.', size=10, fg=MUTED, wraplength=860, justify='left').pack(anchor='w', padx=12, pady=8)
        nf = tk.Frame(top, bg=BG)
        nf.pack(fill='x', padx=12)
        pn = dict(ctx.get('primary_norm') or {})
        vars_ = {k: tk.StringVar(value=str(pn.get(k) or '')) for k in ('code', 'article', 'part')}
        for k, cap, w in (('part', 'Частина', 5), ('article', 'Стаття', 8), ('code', 'Кодекс', 10)):
            self.lbl(nf, cap, size=9, fg=MUTED).pack(side='left', padx=(0, 4))
            K.entry(nf, vars_[k], width=w).pack(side='left', padx=(0, 10), ipady=4)
        per = dict(ctx.get('period') or {})
        pv = {k: tk.StringVar(value=str(per.get(k) or '')) for k in ('from', 'to')}
        self.lbl(nf, 'Період з', size=9, fg=MUTED).pack(side='left')
        K.entry(nf, pv['from'], width=11).pack(side='left', padx=4, ipady=4)
        self.lbl(nf, 'до', size=9, fg=MUTED).pack(side='left')
        K.entry(nf, pv['to'], width=11).pack(side='left', padx=4, ipady=4)
        sf = K.ScrollFrame(top)
        sf.pack(fill='both', expand=True, padx=12, pady=8)
        rows = []
        items = [i for i in ctx.get('items', []) if i.get('status') in ('asserted', 'negated')]
        for it in items:
            r = tk.Frame(sf.body, bg=PANEL, padx=8, pady=4)
            r.pack(fill='x', pady=2)
            self.lbl(r, it['label'], size=10, bg=PANEL).pack(side='left')
            self.lbl(r, f'  «{(it.get("text") or "")[:60]}»', size=8, fg=MUTED, bg=PANEL).pack(side='left')
            state = it.get('qualifier') or it['status']
            var = tk.StringVar(value=dict(_EDIT_STATES).get(state, 'є'))
            cb = self.ttk.Combobox(r, textvariable=var, values=[t for _, t in _EDIT_STATES], state='readonly', width=24,
                                   style='JM.TCombobox')
            cb.pack(side='right')
            orig = tk.StringVar(value='критерій відбору' if it.get('origin') == 'criterion' else 'обставина моєї справи')
            self.ttk.Combobox(r, textvariable=orig, values=['обставина моєї справи', 'критерій відбору'], state='readonly',
                              width=22, style='JM.TCombobox').pack(side='right', padx=6)
            strict = tk.BooleanVar(value=bool(it.get('strict')))
            self.ttk.Checkbutton(r, text='лише такі справи', variable=strict, style='JMP.TCheckbutton').pack(side='right', padx=6)
            rows.append((it, var, orig, strict))
        # додавання обставини з онтології
        add = tk.Frame(top, bg=BG)
        add.pack(fill='x', padx=12)
        onto = self.ai_engine.onto
        options = sorted(((c.label, c.id, c.role) for c in onto.concepts.values() if c.role in ('fact', 'evidence', 'procedure')),
                         key=lambda x: x[0])
        add_var = tk.StringVar()
        add_state = tk.StringVar(value='є')
        self.lbl(add, 'Додати обставину:', size=9, fg=MUTED).pack(side='left')
        self.ttk.Combobox(add, textvariable=add_var, values=[o[0] for o in options], width=44, style='JM.TCombobox').pack(side='left', padx=6)
        self.ttk.Combobox(add, textvariable=add_state, values=['є', 'відсутнє'], state='readonly', width=10,
                          style='JM.TCombobox').pack(side='left')
        added = []

        def do_add():
            lab = add_var.get().strip()
            opt = next((o for o in options if o[0] == lab), None)
            if not opt:
                self.notify('Оберіть поняття зі списку.', 'info')
                return
            neg = add_state.get() == 'відсутнє'
            added.append({'concept': opt[1], 'label': opt[0], 'role': opt[2], 'status': 'negated' if neg else 'asserted',
                          'polarity': -1 if neg else 1, 'text': '(додано вручну в редакторі контексту)', 'origin': 'case',
                          'turn': int(ctx.get('dialog_turn') or 0) + 1})
            self.lbl(sf.body, f'+ {opt[0]} — {add_state.get()} (буде додано)', size=9, fg=GREEN).pack(anchor='w')
        self.btn(add, 'Додати', do_add, small=True).pack(side='left', padx=6)
        bar = tk.Frame(top, bg=BG)
        bar.pack(fill='x', padx=12, pady=10)

        def apply():
            new_items = []
            inv = {t: k for k, t in _EDIT_STATES}
            for it, var, orig, strict in rows:
                state = inv.get(var.get(), 'asserted')
                if state == 'remove':
                    continue
                it = dict(it)
                it['qualifier'] = state if state in ('not_examined', 'inadmissible') else ''
                it['status'] = 'negated' if state == 'negated' else 'asserted'
                it['polarity'] = -1 if state == 'negated' else 1
                it['origin'] = 'criterion' if orig.get() == 'критерій відбору' else 'case'
                it['strict'] = bool(strict.get()) and it['origin'] == 'criterion'
                new_items.append(it)
            keep = [i for i in ctx.get('items', []) if i.get('status') not in ('asserted', 'negated')]
            ctx['items'] = new_items + added + keep
            art = vars_['article'].get().strip()
            if art:
                ctx['primary_norm'] = dict(pn, code=vars_['code'].get().strip(), article=art, part=vars_['part'].get().strip())
                ctx['norms'] = [ctx['primary_norm']] + [n for n in ctx.get('norms', []) if n.get('article') != art]
            else:
                ctx['primary_norm'] = None
                ctx['norms'] = []
            f, t = pv['from'].get().strip(), pv['to'].get().strip()
            ctx['period'] = {'from': f, 'to': t, 'text': f'{f}—{t}', 'kind': 'explicit'} if (f or t) else None
            top.destroy()
            self._ai_reanalyze(ctx)
        self.btn(bar, 'Застосувати й повторити аналіз', apply, primary=True).pack(side='left')
        self.btn(bar, 'Скасувати', top.destroy).pack(side='left', padx=6)

    def _ai_reanalyze(self, ctx: dict):
        if self._ai_busy:
            self.notify('Зачекайте: попередній запит ще обробляється.', 'info')
            return
        st = self._ai_state()
        uid, sid = self.user_id, st.session_id
        demo, incompat = False, self._ai_incompat.get()
        eng = self.ai_engine
        note = 'Повторний аналіз зі зміненими обставинами справи'
        st.pending_prompt, st.started_at = note, time.time()
        self._ai_write('\nВи: ' + note + '\n', 'user')

        def job():
            resp = eng.reanalyze(ctx, user_id=uid, session_id=sid, demo=demo, include_incompatible=incompat)
            return resp, eng.active_context(resp.session_id, uid) if resp.session_id else ctx
        self._ai_submit(uid, job, note, demo)

    # ───────────────────────────── вкладки результатів ─────────────────────────────
    def _ai_tree(self, parent, cols, height=None, selectmode='browse'):
        return K.tree(parent, cols, height=height, selectmode=selectmode)

    def _ai_text(self, parent, height=None):
        return K.text_box(parent, height=height)

    def _ai_build_result_tabs(self):
        for f in self._ai_tabs.values():
            for w in f.winfo_children():
                w.destroy()
        tk = self.tk
        # факти
        self._ai_und = self._ai_text(self._ai_tabs['facts'])
        self._ai_und.insert('end', 'Тут з’явиться розбір вашого опису: норми, факти, учасники, докази (є / відсутні / не згадано / '
                                   'не досліджено / недопустимі), процесуальні дії, хронологія.\n', 'muted')
        # v20.4: умови запиту й доказова перевірка
        if 'verify' in self._ai_tabs:
            self._ai_verify = self._ai_text(self._ai_tabs['verify'])
            self._ai_verify.insert('end', 'Тут з’являться формалізовані умови запиту (MUST / MUST_NOT / SHOULD / UNKNOWN), активна '
                                          'вибірка і для кожного рішення — які умови виконано, не виконано чи невідомо, з дослівними '
                                          'фрагментами тексту рішення.\n', 'muted')
        else:
            self._ai_verify = None
        # знайдені рішення
        f = self._ai_tabs['cases']
        self._ai_cases_head = self.lbl(f, '', size=9, fg=MUTED, wraplength=560, justify='left')
        self._ai_cases_head.pack(anchor='w')
        self._ai_cases = self._ai_tree(f, [('rank', '#', 30), ('case', 'Справа', 110), ('court', 'Суд', 140), ('date', 'Дата', 80),
                                           ('cond', 'Умови', 90), ('score', 'Схожість', 62), ('norm', 'Норма', 60),
                                           ('facts', 'Факти', 50), ('ev', 'Докази', 52), ('outcome', 'Результат', 140),
                                           ('rel', 'Надійність', 70)],
                                       selectmode='extended')
        self._ai_cases.bind('<Double-1>', lambda e: self._ai_open_case())
        self._ai_cases.bind('<<TreeviewSelect>>', lambda e: self._ai_show_factors())
        self._ai_factor_lbl = self.lbl(f, 'Виберіть рішення, щоб побачити, з чого складається схожість.', size=9, fg=MUTED,
                                       wraplength=560, justify='left')
        self._ai_factor_lbl.pack(anchor='w', pady=(4, 0))
        bar = tk.Frame(f, bg=BG)
        bar.pack(fill='x', pady=4)
        self.btn(bar, 'Картка справи', self._ai_open_case, small=True).pack(side='left')
        self.btn(bar, 'Першоджерело', self._ai_open_source, small=True).pack(side='left', padx=4)
        self.btn(bar, 'Порівняти виділені', self._ai_compare_selected, small=True,
                 tooltip='Виділіть дві справи (Ctrl+клік)').pack(side='left')
        self.btn(bar, 'Зберегти справу', self._ai_save_selected_case, small=True).pack(side='left', padx=4)
        self.btn(bar, 'Відкинуті…', self._ai_show_excluded, small=True, kind='ghost').pack(side='right')
        # порівняння (v20.5): огляд критеріїв угорі, повний текст з переносом слів унизу; межу можна перетягувати
        f = self._ai_tabs['compare']
        pane = tk.PanedWindow(f, orient='vertical', bg=BG, sashwidth=7, sashrelief='flat', bd=0)
        pane.pack(fill='both', expand=True)
        top, bottom = tk.Frame(pane, bg=BG), tk.Frame(pane, bg=BG)
        pane.add(top, minsize=110, stretch='always')
        pane.add(bottom, minsize=140, stretch='always')
        self._ai_cmp_pane = pane
        self.lbl(top, 'Огляд: виберіть критерій, щоб побачити повний текст і пояснення нижче (Enter — розгорнути).', size=9,
                 fg=MUTED, wraplength=640, justify='left').pack(anchor='w')
        self._ai_cmp_tree = self._ai_tree(top, [('crit', 'Критерій', 190)], height=7)
        bar = tk.Frame(bottom, bg=BG)
        bar.pack(fill='x', pady=(4, 2))
        self.btn(bar, 'Показати всі критерії повністю', self._ai_cmp_expand_all, small=True,
                 tooltip='Усі критерії з повним текстом обох справ і поясненнями').pack(side='left')
        self.btn(bar, 'Огляд порівняння', self._ai_cmp_overview_show, small=True, kind='ghost').pack(side='left', padx=4)
        self.btn(bar, 'Копіювати текст порівняння', self._ai_cmp_copy, small=True, kind='ghost').pack(side='left')
        self._ai_cmp_detail = self._ai_text(bottom)
        self._ai_cmp_overview = []
        self._ai_cmp_tree.bind('<<TreeviewSelect>>', lambda e: self._ai_cmp_select())
        self._ai_cmp_tree.bind('<Return>', lambda e: self._ai_cmp_select())
        # статистика
        f = self._ai_tabs['stats']
        from .charts import ChartCanvas
        self._ai_chart = ChartCanvas(f, height=250, on_pick=self._ai_chart_pick)
        self._ai_chart.pack(fill='x')
        cb = tk.Frame(f, bg=BG)
        cb.pack(fill='x', pady=3)
        self.btn(cb, 'Експорт діаграми (PNG/SVG/CSV)', self._ai_export_chart, small=True).pack(side='left')
        self.btn(cb, 'Відкрити в «Статистиці»', self._ai_open_in_statistics, small=True, kind='ghost').pack(side='left', padx=4)
        self._ai_stats_text = self._ai_text(f)
        # джерела
        self._ai_claims = self._ai_text(self._ai_tabs['sources'])
        self._ai_claims.insert('end', 'Цитати з першоджерел і посилання з’являться після пошуку. AI не формулює тверджень без '
                                      'дослівної цитати з рішення.\n', 'muted')
        self._ai_hits, self._ai_excluded, self._ai_cmp_rows, self._ai_stats = [], [], [], None
        # для сумісності зі старим кодом
        self._ai_args = None

    def _ai_fill_results(self, data: dict):
        self._ai_build_result_tabs()
        self._ai_fill_facts(data)
        hits = (data.get('search') or {}).get('hits', [])
        self._ai_hits = hits
        for h in hits:
            r = h['row']
            fac = h.get('factors') or {}

            def sc(key):
                v = (fac.get(key) or {}).get('score')
                return '—' if v is None else f'{v:.2f}'
            rel = (h.get('extraction') or {}).get('level', '')
            ver = h.get('verification') or {}
            cond = {'confirmed': '✔ підтверджено', 'unverified': '⚠ не перевірено'}.get(ver.get('status'), '—')
            self._ai_cases.insert('', 'end', iid=str(h['case_id']), values=(
                h['rank'], r.get('case_number') or f'#{h["case_id"]}', (r.get('court') or '')[:40], r.get('decision_date', ''),
                cond, f'{h["score"]:.2f}', sc('norm'), sc('facts'), sc('evidence'), (h.get('outcome') or {}).get('label', '')[:60], rel))
        sm = data.get('sample')
        if sm:
            self._ai_cases_head.configure(
                text=f'Лише ПІДТВЕРДЖЕНІ збіги: {len(hits)} з {sm.get("n", 0)} рішень вибірки {sm.get("sample_id")} (топ-K за схожістю). '
                     f'Неперевірені кандидати ({sm.get("unverified", 0)}) — у вкладці «Умови й перевірка».')
        else:
            self._ai_cases_head.configure(text='')
        self._ai_excluded = (data.get('search') or {}).get('excluded', [])
        self._ai_fill_verify(data)
        self._ai_fill_compare(data)
        self._ai_stats = data.get('stats')
        self._ai_fill_stats(data)
        self._ai_fill_sources(data)

    def _ai_fill_facts(self, data: dict):
        u = self._ai_und
        u.delete('1.0', 'end')
        an = data.get('anatomy') or {}
        if an:
            from jurimetrics_ai.autonomous_engine.anatomy import QUALIFIER_UK
            if an.get('norms'):
                u.insert('end', 'Норми\n', 'h')
                for n in an['norms']:
                    u.insert('end', f'  {n.get("label")}\n')
            for key, title in (('facts', 'Факти'), ('reasoning', 'Мотивування')):
                if an.get(key):
                    u.insert('end', f'{title}\n', 'h')
                    for x in an[key][:12]:
                        u.insert('end', f'  • {x}\n')
            if an.get('participants'):
                u.insert('end', 'Учасники\n', 'h')
                u.insert('end', '  ' + ', '.join(f'{p["label"]} ({p["count"]})' for p in an['participants']) + '\n')
            if an.get('evidence'):
                u.insert('end', 'Докази\n', 'h')
                for e in an['evidence']:
                    tag = 'warn' if e['status'] in ('absent', 'inadmissible', 'not_examined', 'rejected') else None
                    u.insert('end', f'  {e["label"]}: {QUALIFIER_UK.get(e["status"], e["status"])}', tag)
                    if e.get('handling_label') and e.get('status') not in ('absent',):
                        u.insert('end', f' · {e["handling_label"]}', 'muted')
                    if e.get('quote'):
                        u.insert('end', f'  «{e["quote"][:90]}»', 'muted')
                    u.insert('end', '\n')
            if an.get('procedure'):
                u.insert('end', 'Процесуальні дії\n', 'h')
                u.insert('end', '  ' + ', '.join(p['label'] for p in an['procedure']) + '\n')
            if an.get('decision'):
                u.insert('end', 'Рішення суду\n', 'h')
                u.insert('end', '  ' + str(an['decision'].get('label', '')) + '\n')
            if an.get('chronology'):
                u.insert('end', 'Хронологія\n', 'h')
                for c in an['chronology'][:10]:
                    u.insert('end', f'  {c["date"]} — {c["text"][:80]}\n')
            if an.get('negations'):
                u.insert('end', 'Заперечено / відсутнє\n', 'h')
                u.insert('end', '  ' + ', '.join(n['label'] for n in an['negations']) + '\n')
            if an.get('unknowns'):
                u.insert('end', 'Не згадано (невідомо — не те саме, що «відсутнє»)\n', 'h')
                u.insert('end', '  ' + ', '.join(x['label'] for x in an['unknowns']) + '\n', 'muted')
            for n_ in an.get('notes', []):
                u.insert('end', '  ' + n_ + '\n', 'muted')
            claims = an.get('claims') or []
            if claims:
                u.insert('end', 'Твердження з посиланням на фрагмент вашого тексту\n', 'h')
                for c in claims[:40]:
                    if c.get('modality') == 'implied':
                        continue
                    val = c.get('value_uk') or {'TRUE': 'так', 'FALSE': 'ні', 'UNKNOWN': 'невідомо'}.get(c.get('value'), c.get('value'))
                    parts = [x for x in (f'суб’єкт: {c["subject"]}' if c.get('subject') else '',
                                         f'дія: {c["action"]}' if c.get('action') else '',
                                         f'об’єкт: {c["object"]}' if c.get('object') else '',
                                         'заперечення' if c.get('negated') else '',
                                         c.get('modality_uk') or c.get('modality') or '') if x]
                    tag = 'warn' if c.get('value') == 'FALSE' else ('q' if c.get('value') == 'UNKNOWN' else None)
                    u.insert('end', f'  {c.get("label") or c.get("predicate")}: {val}', tag)
                    u.insert('end', f'  ({"; ".join(parts)})\n', 'muted')
                    u.insert('end', f'      «{c.get("quote", "")[:220]}» [{c.get("start", 0)}–{c.get("end", 0)}]\n', 'muted')
                    if c.get('note'):
                        u.insert('end', f'      {c["note"]}\n', 'muted')
        lines = data.get('understood', [])
        if lines:
            u.insert('end', '\nЩо я зрозумів\n', 'h')
            for line in lines:
                u.insert('end', '• ' + line + '\n')
        if data.get('questions'):
            u.insert('end', '\nУточнювальні питання\n', 'h')
            for q in data['questions']:
                u.insert('end', '? ' + q + '\n', 'q')
        und = data.get('understanding') or {}
        if und.get('items'):
            u.insert('end', '\nВиявлені поняття (стан · звідки)\n', 'h')
            for it in und['items']:
                st = _STATUS_UK.get(it.get('qualifier') or it['status'], it['status'])
                origin = 'критерій відбору' + (' (лише такі)' if it.get('strict') else '') if it['origin'] == 'criterion' else 'ваша справа'
                u.insert('end', f'  {it["label"]}: {st} · {origin} · «{it["text"][:80]}»\n', 'muted')
        if not (an or lines):
            u.insert('end', 'Розбору ще немає.\n', 'muted')

    def _ai_fill_verify(self, data: dict):
        """v20.4: умови запиту → активна вибірка → доказова перевірка кожного рішення (з дослівними фрагментами)."""
        t = getattr(self, '_ai_verify', None)
        if t is None:
            return
        t.delete('1.0', 'end')
        q = data.get('query') or {}
        conds = q.get('conditions') or []
        if data.get('mode') == 'demo':
            t.insert('end', 'ДЕМО — синтетичні приклади для перевірки логіки програми, НЕ реальна судова практика.\n', 'warn')
        if conds:
            t.insert('end', 'Умови запиту (формалізовано)\n', 'h')
            for c in conds:
                if c.get('origin') == 'case' and c.get('modality') == 'SHOULD':
                    continue
                t.insert('end', f'  [{c["id"]}] {_MOD_UK.get(c["modality"], c["modality"])}: {c["label"]}\n')
                if c.get('quote'):
                    t.insert('end', f'      з вашого запиту: «{c["quote"][:200]}»\n', 'muted')
                if c.get('note'):
                    t.insert('end', f'      {c["note"]}\n', 'muted')
            case = [c for c in conds if c.get('origin') == 'case' and c.get('modality') == 'SHOULD']
            if case:
                t.insert('end', '  Ознаки вашої справи (лише для ранжування): ' + '; '.join(c['label'] for c in case[:10]) + '\n', 'muted')
        for n_ in q.get('notes') or []:
            t.insert('end', '  Не є умовою: ' + n_ + '\n', 'muted')
        for n_ in q.get('removed') or []:
            t.insert('end', '  Знято умову: ' + n_ + '\n', 'muted')
        sm = data.get('sample')
        if not sm:
            if conds and not q.get('strict'):
                t.insert('end', '\nОбов’язкових умов щодо фактів немає — звичайний пошук схожих справ (умови SHOULD впливають лише на '
                                'ранжування).\n', 'muted')
            elif not conds:
                t.insert('end', 'Умов пошуку не виявлено.\n', 'muted')
            return
        t.insert('end', f'\nАктивна вибірка {sm["sample_id"]}\n', 'h')
        t.insert('end', '  ' + sm.get('explanation', '') + '\n')
        t.insert('end', f'  Після фільтрів метаданих: {sm.get("candidates", 0)}; перевірено: {sm.get("evaluated", 0)}.\n', 'muted')
        from jurimetrics_ai.autonomous_engine.query_logic import condition_breakdown_lines
        for line in condition_breakdown_lines(sm, conds):
            t.insert('end', '  ' + line + '\n', 'muted')
        for n_ in sm.get('notes') or []:
            t.insert('end', '  ' + n_ + '\n', 'muted')

        def show(h, warn=False):
            ver = h.get('verification') or {}
            t.insert('end', f'\n{h["title"]}\n', 'warn' if warn else 'h')
            if warn:
                t.insert('end', '  ' + (h.get('warning') or '⚠ неперевірений кандидат') + '\n', 'warn')
            for c in ver.get('conditions', []):
                tag = None if c['status'] == 'met' else ('warn' if c['status'] == 'not_met' else 'q')
                t.insert('end', f'  {_COND_MARK.get(c["status"], c["status"])} [{c["id"]}] {c["modality"]} {c["label"]}\n', tag)
                if c.get('quote'):
                    t.insert('end', f'      «{c["quote"][:320]}»' + ('  (сторона)' if c.get('context') == 'party' else '') + '\n', 'muted')
                elif c.get('evidence') == 'metadata':
                    t.insert('end', '      підтверджено метаданими запису\n', 'muted')
                if c.get('note') and c['status'] != 'met':
                    t.insert('end', f'      {c["note"]}\n', 'muted')
            comp = ver.get('completeness') or {}
            src = ver.get('source') or {}
            from jurimetrics_ai.autonomous_engine.query_logic import provenance_lines
            for line in provenance_lines(src)[:-1]:
                t.insert('end', '  ' + line + '\n', 'muted')
            t.insert('end', f'  Повнота тексту: {comp.get("label", "?")} ({comp.get("text_len", 0)} симв.)' + '\n', 'muted')
            if src.get('link_status') in ('mismatch', 'invalid_url'):
                t.insert('end', f'  ⚠ {src.get("link_note")}\n', 'warn')
            url = _safe_url(src.get('url') or '')
            if url:
                tag = f'vsrc{abs(hash(url)) % 10 ** 9}'
                t.insert('end', '  Джерело: ')
                t.insert('end', url + '\n', ('link', tag))
                t.tag_bind(tag, '<Button-1>', lambda e, u=url: webbrowser.open(u))
            t.insert('end', '  ' + ver.get('reason', '') + '\n', 'muted')
        hits = (data.get('search') or {}).get('hits', [])
        t.insert('end', f'\nПідтверджені збіги ({len(hits)} з {sm.get("n", 0)})\n', 'h')
        if not hits:
            t.insert('end', '  Немає рішень із текстовим підтвердженням усіх обов’язкових умов.\n', 'muted')
        for h in hits:
            show(h)
        unv = data.get('unverified') or []
        if unv:
            t.insert('end', f'\n⚠ НЕПЕРЕВІРЕНІ КАНДИДАТИ ({sm.get("unverified", len(unv))}; показано {len(unv)}) — це НЕ збіги, '
                            'вони не входять до статистики\n', 'warn')
            for h in unv:
                show(h, warn=True)

    def _ai_show_factors(self):
        sel = self._ai_cases.selection()
        if not sel:
            return
        h = next((x for x in self._ai_hits if str(x['case_id']) == sel[0]), None)
        if not h:
            return
        fac = h.get('factors') or {}
        parts = []
        names = {'norm': 'норма', 'facts': 'факти', 'evidence': 'докази', 'procedure': 'процесуальний контекст',
                 'text': 'текст', 'completeness': 'повнота даних'}
        for k in ('norm', 'facts', 'evidence', 'procedure', 'text', 'completeness'):
            v = fac.get(k) or {}
            if v:
                sc = '—' if v.get('score') is None else f'{v["score"]:.2f}'
                parts.append(f'{names[k]}: {sc} ({v.get("label", "")})')
        ext = h.get('extraction') or {}
        txt = 'Складові схожості (0–1, це не ймовірність): ' + '; '.join(parts) if parts else 'Складові схожості недоступні.'
        if ext:
            txt += f'\nНадійність автоматичного розпізнавання цього рішення: {ext.get("level")} — ' + '; '.join(ext.get('reasons', [])[:3])
        prov = h.get('provenance') or {}
        if prov:
            from jurimetrics_ai.autonomous_engine.query_logic import provenance_lines
            txt += '\n' + ' · '.join(provenance_lines(prov)[1:4])
        ver = h.get('verification') or {}
        if ver:
            txt += '\nУмови: ' + '; '.join(f'[{c["id"]}] {_COND_MARK.get(c["status"], c["status"])}' for c in ver.get('conditions', [])
                                         if c['modality'] in ('MUST', 'MUST_NOT')) + ' — цитати у вкладці «Умови й перевірка».'
        self._ai_factor_lbl.configure(text=txt)

    def _ai_fill_compare(self, data: dict):
        table = data.get('comparison_table')
        self._ai_cmp_rows = []
        pairs = [c for c in data.get('comparisons', []) if c.get('a_key') != 'query']
        tv = self._ai_cmp_tree
        if table:
            cols = ['crit'] + [f'c{i}' for i in range(len(table['columns']))]
            tv.configure(columns=cols)
            tv.heading('crit', text='Критерій')
            tv.column('crit', width=160)
            for i, c in enumerate(table['columns']):
                tv.heading(f'c{i}', text=f'{c["title"]} ({c["level"]})')
                tv.column(f'c{i}', width=240, minwidth=160, stretch=True)
            for k, row in enumerate(table['rows']):
                vals = [row['title']] + [_short(f'{_VERDICT.get(cell["verdict"], cell["verdict"])}: {cell["case"]}', 90)
                                         for cell in row['cells']]
                tv.insert('', 'end', iid=f'r{k}', values=vals)
                self._ai_cmp_rows.append(row)
        elif pairs:
            c = pairs[0]
            tv.configure(columns=['crit', 'a', 'b', 'v'])
            for col, title, w in (('crit', 'Критерій', 170), ('a', c['a'], 240), ('b', c['b'], 240), ('v', 'Висновок', 100)):
                tv.heading(col, text=title)
                tv.column(col, width=w, minwidth=90, stretch=True)
            for k, cr in enumerate(c['criteria']):
                tv.insert('', 'end', iid=f'r{k}', values=(cr['title'], _short(cr['a'], 90), _short(cr['b'], 90),
                                                          _VERDICT.get(cr['verdict'], cr['verdict'])))
                self._ai_cmp_rows.append({'title': cr['title'], 'cells': [{'details': cr['details'], 'case': cr['b'], 'query': cr['a'],
                                                                           'verdict': cr['verdict']}]})
        d = self._ai_cmp_detail
        for c in pairs:
            d.insert('end', f'{c["a"]} ↔ {c["b"]}: {c["level"]} ({c["similarity"]:.2f}), {c["comparability"]}\n', 'h')
            if c.get('outcome_difference'):
                d.insert('end', c['outcome_difference'] + '\n')
            ctr = c.get('contradiction') or {}
            if ctr.get('label'):
                d.insert('end', ctr['label'] + '\n', 'warn' if ctr.get('status') == 'possible' else 'muted')
            for row in c.get('evidence_handling') or []:
                d.insert('end', f'  {row["label"]}: А — {row["a_label"]}; Б — {row["b_label"]} '
                                f'({_VERDICT.get(row["verdict"], row["verdict"])})\n', 'muted')
            for p in c.get('possible_reasons', []):
                d.insert('end', '• ' + p + '\n')
        args = data.get('arguments', [])
        if args:
            d.insert('end', '\nАргументи захисту в знайдених справах (описово, не прогноз)\n', 'h')
            for a in args:
                d.insert('end', f'  {a["label"]}: суд погодився — {len(a["accepted"])}, відхилив — {len(a["rejected"])}, '
                                f'не визначено — {len(a["unclear"])}, сприятливий результат — {len(a["favourable_outcome"])}\n')
        cc = data.get('court_comparison')
        if cc:
            d.insert('end', f'\nПорівняння судів · {cc.get("scope", "")} · n = {cc.get("n")}\n', 'h')
            for r in cc.get('rows', [])[:20]:
                extra = f'; p(Голм) = {r["p_holm"]}' + (' — кандидат для експертної перевірки' if r.get('candidate') else '') \
                    if 'p_holm' in r else ''
                if r.get('insufficient') or r.get('share') is None:
                    d.insert('end', f'  {r["court"][:60]}: сприятливих {r["favourable"]}/{r["n"]} — недостатньо даних\n')
                    continue
                d.insert('end', f'  {r["court"][:60]}: сприятливих {r["favourable"]}/{r["n"]} ({r["share"]:.0%}; 95% ДІ '
                                f'{r["ci"][0]:.0%}–{r["ci"][1]:.0%}){extra}\n')
            for n_ in cc.get('notes', []):
                d.insert('end', '  ' + n_ + '\n', 'muted')
        if not (table or pairs or args or cc):
            d.insert('end', 'Порівняння з’явиться після пошуку схожих справ або запиту «Порівняй рішення цих судів».\n', 'muted')
        self._ai_cmp_overview = _dump_text(d)

    def _ai_cmp_select(self):
        sel = self._ai_cmp_tree.selection()
        if not sel:
            return
        k = int(sel[0][1:])
        row = self._ai_cmp_rows[k] if k < len(self._ai_cmp_rows) else None
        if not row:
            return
        d = self._ai_cmp_detail
        d.delete('1.0', 'end')
        self._ai_cmp_write_row(d, row)

    def _ai_cmp_write_row(self, d, row):
        """Повний текст критерію: без обрізання, з переносом слів (v20.5)."""
        d.insert('end', row['title'] + '\n', 'h')
        for i, cell in enumerate(row['cells']):
            d.insert('end', f'Справа {i + 1}: {_VERDICT.get(cell["verdict"], cell["verdict"])}\n', 'h')
            d.insert('end', f'  ваша справа / А: {cell.get("query", "") or "—"}\n')
            d.insert('end', f'  знайдена / Б: {cell.get("case", "") or "—"}\n')
            for x in cell.get('details', []):
                d.insert('end', '  • ' + x + '\n', 'muted')
        d.insert('end', '\n')

    def _ai_cmp_expand_all(self):
        d = self._ai_cmp_detail
        d.delete('1.0', 'end')
        if not self._ai_cmp_rows:
            d.insert('end', 'Немає порівняння для показу.\n', 'muted')
            return
        for row in self._ai_cmp_rows:
            self._ai_cmp_write_row(d, row)

    def _ai_cmp_overview_show(self):
        d = self._ai_cmp_detail
        d.delete('1.0', 'end')
        for text, tags in self._ai_cmp_overview or [('Огляд порожній.\n', ('muted',))]:
            d.insert('end', text, tags)

    def _ai_cmp_copy(self):
        txt = self._ai_cmp_detail.get('1.0', 'end-1c')
        if txt.strip():
            self.root.clipboard_clear()
            self.root.clipboard_append(txt)
            self.notify('Текст порівняння скопійовано.', 'ok')

    def _ai_fill_stats(self, data: dict):
        from .charts import from_stats_section
        st = data.get('stats')
        t = self._ai_stats_text
        demo = data.get('mode') == 'demo'
        spec = None
        if st:
            sec = next((s for s in st.get('sections', []) if s['key'] == 'outcomes'), None)
            spec = from_stats_section(sec, scope=st.get('scope', ''), demo=demo, title='Результати рішень у групі') if sec else None
        self._ai_chart_spec = spec
        self._ai_chart.set(spec, empty_text='Діаграма з’явиться після запиту зі статистикою (лише з реальних даних групи).')
        hs = data.get('hit_stats')
        if hs:
            t.insert('end', f'Серед знайдених: «{", ".join(hs["labels"])}» — {hs["k"]} з {hs["n"]} (95% ДІ {hs["ci"][0]:.0%}–'
                            f'{hs["ci"][1]:.0%}).\n\n', 'h')
        if st and st.get('summary'):
            from jurimetrics_ai.autonomous_engine.search_service import summary_lines
            t.insert('end', 'Зведення вибірки\n', 'h')
            for line in summary_lines(st['summary']):
                t.insert('end', '  ' + line + '\n', 'muted' if line.startswith('Обмеження') else None)
            if data.get('sample'):
                t.insert('end', '  Та сама вибірка використана для «Знайдених рішень» і порівняння судів.\n', 'muted')
        if st and st.get('insufficient') and not st.get('sections'):
            t.insert('end', 'Недостатньо даних для статистики.\n', 'h')
            for w in st.get('warnings', []):
                t.insert('end', '⚠ ' + w + '\n', 'warn')
        elif st:
            t.insert('end', f'{st["scope"]}; n = {st["n"]}. Статус даних: ' +
                     ', '.join(f'{_VER_UK.get(k, k)}: {v}' for k, v in st['data_status'].items()) + '\n', 'h')
            for w in st['warnings']:
                t.insert('end', '⚠ ' + w + '\n', 'warn')
            for sec in st['sections']:
                t.insert('end', f'\n{sec["title"]} (n={sec["n"]})\n', 'h')
                for r in sec['rows'][:15]:
                    if 'share' in r:
                        from jurimetrics_ai.autonomous_engine.statistics import share_line
                        t.insert('end', '  ' + share_line(r) + '\n', 'muted' if r.get('insufficient') else None)
                    elif 'present' in r:
                        extra = ''
                        if r.get('not_examined') or r.get('inadmissible'):
                            extra = f', не досліджено — {r.get("not_examined", 0)}, недопустимо — {r.get("inadmissible", 0)}'
                        t.insert('end', f'  {r["label"]}: є — {r["present"]}, відсутнє — {r["absent"]}, не згадано — {r["not_mentioned"]}{extra}\n')
                    else:
                        t.insert('end', f'  {r["label"]}: n={r.get("n")} {json.dumps(r.get("outcomes") or r.get("groups") or {}, ensure_ascii=False)[:200]}\n')
                if (sec.get('missing') or {}).get('k'):
                    t.insert('end', f'  Відсутні дані — {sec["missing"].get("label", "")}: {sec["missing"]["k"]} (поза знаменником)\n', 'muted')
                for n_ in sec['notes']:
                    t.insert('end', '  ' + n_ + '\n', 'muted')
                if sec.get('sources'):
                    t.insert('end', f'  Джерела: {sec.get("sources_total", len(sec["sources"]))} рішень: ' +
                             ', '.join(str(s.get('case_number') or s.get('case_id')) for s in sec['sources'][:25]) + '\n', 'muted')
        elif not hs:
            t.insert('end', 'Статистику будую на запит: напишіть, наприклад, «покажи статистику за ст. 130 КУпАП».\n', 'muted')

    def _ai_fill_sources(self, data: dict):
        c_ = self._ai_claims
        c_.delete('1.0', 'end')
        claims = data.get('claims', [])
        for c in claims:
            c_.insert('end', '• ' + c['text'] + '\n', 'h')
            for cit in c['citations'][:3]:
                url = _safe_url(cit.get('url') or '')
                c_.insert('end', f'   [{cit["ref"]}] ')
                if url:
                    tag = f'src{abs(hash(url)) % 10 ** 9}'
                    c_.insert('end', url + '\n', ('link', tag))
                    c_.tag_bind(tag, '<Button-1>', lambda e, u=url: webbrowser.open(u))
                else:
                    c_.insert('end', 'посилання відсутнє (не вигадується)\n', 'muted')
                c_.insert('end', f'   «{cit["quote"]}»\n', 'q')
            if c.get('caveat'):
                c_.insert('end', '   ' + c['caveat'] + '\n', 'muted')
        hits = (data.get('search') or {}).get('hits', [])
        if hits:
            c_.insert('end', '\nПерелік джерел знайдених рішень\n', 'h')
            for h in hits:
                r = h['row']
                url = _safe_url(r.get('source_url') or '')
                c_.insert('end', f'  {h["title"]} · {_VER_UK.get(r.get("verification"), r.get("verification"))} · ')
                if url:
                    tag = f'hs{h["case_id"]}'
                    c_.insert('end', url + '\n', ('link', tag))
                    c_.tag_bind(tag, '<Button-1>', lambda e, u=url: webbrowser.open(u))
                else:
                    c_.insert('end', 'посилання відсутнє\n', 'muted')
        if not claims and not hits:
            c_.insert('end', 'Джерела з’являться після пошуку. AI не формулює тверджень без дослівної цитати з рішення.\n', 'muted')
        for w in (data.get('limitations') or []):
            c_.insert('end', '\nОбмеження: ' + w + '\n', 'muted')

    def _ai_chart_pick(self, datum):
        self.show_case_list(f'{datum.label}: {int(datum.value)} з {datum.n}', datum.case_ids,
                            demo=(self._ai_last or {}).get('mode') == 'demo',
                            note=f'Частка {datum.share:.0%}' + (f'; 95% ДІ {datum.ci[0]:.0%}–{datum.ci[1]:.0%}' if datum.ci and datum.ci[0] is not None else ''))

    def _ai_export_chart(self):
        spec = getattr(self, '_ai_chart_spec', None)
        if not spec:
            self.notify('Немає діаграми для експорту.', 'info')
            return
        self.export_chart_dialog(spec)

    def _ai_open_in_statistics(self):
        st = (self._ai_last or {}).get('stats')
        if not st:
            self.notify('Спершу отримайте статистику в діалозі.', 'info')
            return
        self.stats_preset_ids = (st.get('case_ids') or None, st.get('scope', ''), (self._ai_last or {}).get('mode') == 'demo')
        self.show('statistics')

    def _ai_show_excluded(self):
        ex = getattr(self, '_ai_excluded', [])
        if not ex:
            self.notify('Відкинутих (непорівнянних) рішень немає.', 'info')
            return
        lines = [f'{h["title"][:70]} — ' + '; '.join(h['incompatibility'])[:300] for h in ex]
        K.show_text_window(self.root, 'Відкинуті як непорівнянні', '\n'.join(lines))

    # ───────────────────────────── дії ─────────────────────────────
    def _ai_selected_hit(self, excluded=False):
        sel = self._ai_cases.selection()
        if not sel:
            self.notify('Спочатку виберіть рішення в таблиці.', 'info')
            return None
        return next((h for h in self._ai_hits if str(h['case_id']) == sel[0]), None)

    def _ai_open_source(self):
        h = self._ai_selected_hit()
        if h:
            url = _safe_url(h['row'].get('source_url', ''))
            if url:
                webbrowser.open(url)
            else:
                self.notify('Посилання на першоджерело в даних відсутнє (не вигадується).', 'info')

    def _ai_open_case(self, excluded=False):
        h = self._ai_selected_hit(excluded)
        if h:
            self.open_case_card(h['case_id'], demo=(self._ai_last or {}).get('mode') == 'demo', explanation=h.get('explanation'))

    def _ai_compare_selected(self):
        sel = list(self._ai_cases.selection())
        if len(sel) != 2:
            self.notify('Виділіть рівно дві справи (Ctrl+клік), щоб порівняти.', 'info')
            return
        demo = (self._ai_last or {}).get('mode') == 'demo'
        try:
            c = self.ai_engine.compare_ids(int(sel[0]), int(sel[1]), demo=demo)
        except ValueError as exc:
            self.notify(str(exc), 'warn')
            return
        data = dict(self._ai_last or {}, comparison_table=None, comparisons=[c])
        self._ai_fill_compare(data)
        self._ai_nb.select(self._ai_tabs['compare'])

    def _ai_compare_dialog(self):
        self._ai_compare_selected()

    def _ai_save_selected_case(self):
        h = self._ai_selected_hit()
        if h:
            self._ai_save_case(dict(h['row'], id=h['case_id']))

    def _ai_export(self):
        if not self._ai_last:
            self.notify('Спочатку виконайте запит.', 'info')
            return
        name = self.filedialog.asksaveasfilename(title='Зберегти звіт', defaultextension='.html',
                                                 filetypes=[('HTML (рекомендовано)', '*.html'), ('Markdown', '*.md'), ('CSV справ', '*.csv'),
                                                            ('JSON', '*.json'), ('Текст', '*.txt'), ('Word (python-docx)', '*.docx'),
                                                            ('PDF (reportlab)', '*.pdf')])
        if not name:
            return
        try:
            from jurimetrics_ai.autonomous_engine.reports import export
            export(self._ai_last, name)
            self.notify('Звіт збережено: ' + name, 'ok')
        except (OSError, ValueError, RuntimeError) as exc:
            self.notify(f'Звіт: {exc}', 'error')

    def _ai_save_item(self):
        if not self._ai_last:
            self.notify('Спочатку виконайте запит.', 'info')
            return
        if not self.user_id:
            self.notify('Щоб зберігати аналізи, увійдіть до локального акаунта.', 'info', action=('Увійти', lambda: self.show('account')))
            return
        title = (self._ai_last.get('prompt') or 'Аналіз')[:120]
        self.ai_engine.storage.save_item(self.user_id, 'analysis', title, str(self._ai_session or ''), self._ai_last)
        self.notify('Аналіз збережено («Мої матеріали → Збережені справи»).', 'ok')

    def _ai_save_case(self, row):
        if not self.user_id:
            self.notify('Увійдіть до локального акаунта, щоб зберігати справи.', 'info', action=('Увійти', lambda: self.show('account')))
            return
        self.ai_engine.storage.save_item(self.user_id, 'case', f'Справа № {row.get("case_number") or row.get("id")}', str(row.get('id')),
                                         {'case_id': row.get('id')})
        self.notify('Справу збережено.', 'ok')

    def _ai_mark_checked(self, row, win):
        if not self.user_id:
            self.notify('Позначати звірення можуть лише авторизовані користувачі.', 'info')
            return
        if not self.messagebox.askyesno('Перевірка джерела', 'Підтверджуєте, що звірили текст і реквізити цього рішення з офіційним '
                                                               'першоджерелом? Позначка буде записана в журнал.', parent=win):
            return
        self.ai_engine.storage.set_verification(int(row['id']), 'source_checked')
        self.ai_engine.search_service.invalidate()
        try:
            from datetime import datetime
            with transaction(self.store.local_db) as db:
                db.execute('INSERT INTO local_audit(user_id,action,detail,created_at) VALUES(?,?,?,?)',
                           (self.user_id, 'ai_source_checked', str(row.get('id')), datetime.now().isoformat(timespec='seconds')))
        except Exception:  # noqa: BLE001
            pass
        self.notify('Позначено як звірене з першоджерелом.', 'ok')

    # ───────────────────────────── картка справи (спільна для всіх розділів) ─────────────────────────────
    def open_case_card(self, case_id: int, *, demo: bool = False, explanation: list | None = None):
        try:
            det = self.ai_engine.case_details(int(case_id), demo=demo)
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Картка недоступна: {exc}', 'error')
            return
        if not det:
            self.notify('Справу не знайдено в базі.', 'warn')
            return
        tk = self.tk
        top = tk.Toplevel(self.root)
        r, prof = det['row'], det['profile']
        top.title('JuriMetrics · ' + (r.get('case_number') or f'#{case_id}'))
        top.geometry('980x740')
        top.configure(bg=BG)
        fr = tk.Frame(top, bg=BG)
        fr.pack(fill='both', expand=True, padx=18, pady=14)
        self.lbl(fr, (r.get('case_number') or 'Справа') + (' · ДЕМО (синтетичний приклад)' if demo else ''), size=17, weight='bold').pack(anchor='w')
        pn = prof.get('primary_norm') or {}
        norm = ((f'ч. {pn["part"]} ' if pn.get('part') else '') + f'ст. {pn.get("article")} {pn.get("code") or ""}') if pn.get('article') else 'норму не визначено'
        self.lbl(fr, f'{r.get("court") or "суд не вказано"} · {r.get("decision_date") or "дата невідома"} · {norm} · '
                     f'інстанція: {prof.get("instance") or "?"}', fg=CYAN, wraplength=920, justify='left').pack(anchor='w', pady=3)
        out = prof.get('outcome') or {}
        self.lbl(fr, f'Результат: {out.get("label", "")} (впевненість: {out.get("confidence")}) · Дані: '
                     f'{_VER_UK.get(r.get("verification"), r.get("verification"))}', fg=GREEN, wraplength=920, justify='left').pack(anchor='w')
        bar = tk.Frame(fr, bg=BG)
        bar.pack(fill='x', pady=6)
        url = _safe_url(r.get('source_url', ''))
        if url:
            self.btn(bar, 'Відкрити першоджерело', lambda: webbrowser.open(url), small=True).pack(side='left')
        if not demo:
            self.btn(bar, 'Зберегти справу', lambda: self._ai_save_case(dict(r, id=case_id)), small=True).pack(side='left', padx=5)
            self.btn(bar, 'Я звірив(ла) з першоджерелом', lambda: self._ai_mark_checked(dict(r, id=case_id), top), small=True).pack(side='left')
            self.btn(bar, 'Походження запису', lambda: self.show_provenance(case_id), small=True, kind='ghost').pack(side='left', padx=5)
        nb = self.ttk.Notebook(fr, style='JM.TNotebook')
        nb.pack(fill='both', expand=True)
        tabs = {}
        for key, title in (('anatomy', 'Розбір рішення'), ('why', 'Чому знайдено'), ('profile', 'Ознаки'), ('text', 'Повний текст'),
                           ('hist', 'Історія імпорту')):
            f = tk.Frame(nb, bg=BG)
            nb.add(f, text=title)
            tabs[key] = self._ai_text(f)
        try:
            from jurimetrics_ai.autonomous_engine.anatomy import QUALIFIER_UK, analyze_document
            an = analyze_document(det.get('text') or '', self.ai_engine.onto).to_dict()
            t = tabs['anatomy']
            for line in analyze_document(det.get('text') or '', self.ai_engine.onto).summary_lines():
                t.insert('end', '• ' + line + '\n')
            if an.get('evidence'):
                t.insert('end', '\nДокази (з цитатами)\n', 'h')
                for e in an['evidence']:
                    t.insert('end', f'  {e["label"]}: {QUALIFIER_UK.get(e["status"], e["status"])} ', None)
                    t.insert('end', f'«{(e.get("quote") or "")[:160]}»\n', 'muted')
        except Exception as exc:  # noqa: BLE001
            tabs['anatomy'].insert('end', f'Розбір недоступний: {exc}\n', 'muted')
        for line in explanation or ['Відкрито з переліку — пояснення схожості є лише для результатів AI-пошуку.']:
            tabs['why'].insert('end', '• ' + line + '\n')
        t = tabs['profile']
        t.insert('end', 'Поняття (стан · джерело):\n', 'h')
        for cid, st_ in prof.get('concepts', {}).items():
            q = st_.get('qualifier')
            t.insert('end', f'  {cid}: {_STATUS_UK.get(q or st_["status"], st_["status"])} · {st_["source"]} · «{st_["snippet"][:90]}»\n')
        t.insert('end', '\nАргументи сторін:\n', 'h')
        for a in prof.get('arguments', []):
            t.insert('end', f'  {a["label"]}: {a["claimed"]} → {a["court_response"]}\n')
        for wmsg in prof.get('warnings', []):
            t.insert('end', '⚠ ' + wmsg + '\n', 'warn')
        tabs['text'].insert('end', det.get('text') or 'Повний текст відсутній (лише метадані).')
        for ev in det.get('history', []):
            tabs['hist'].insert('end', f'{ev["created_at"][:16]} · {ev["action"]} · {ev.get("source") or ""} · {ev.get("detail") or ""}\n')
        for tw in tabs.values():
            tw.configure(state='disabled')
        return top

    def show_case_list(self, title: str, case_ids: list, *, demo: bool = False, note: str = ''):
        """Перелік рішень (наприклад, за кліком по стовпчику діаграми) з відкриттям картки."""
        tk = self.tk
        top = tk.Toplevel(self.root)
        top.title(title)
        top.geometry('900x520')
        top.configure(bg=BG)
        self.lbl(top, title, size=13, weight='bold').pack(anchor='w', padx=12, pady=(10, 0))
        if note:
            self.lbl(top, note, size=9, fg=MUTED).pack(anchor='w', padx=12)
        holder = tk.Frame(top, bg=BG)
        holder.pack(fill='both', expand=True, padx=12, pady=8)
        tv = K.tree(holder, [('num', 'Справа', 140), ('court', 'Суд', 260), ('date', 'Дата', 90), ('out', 'Результат', 200),
                             ('ver', 'Дані', 90)])
        ids = [int(x) for x in case_ids if x is not None][:2000]
        try:
            rows = self.ai_engine.corpus(demo).rows(ids)
        except Exception:  # noqa: BLE001
            rows = {}
        for cid in ids:
            r = rows.get(cid)
            if not r:
                continue
            prof = r.get('profile')
            lab = prof.outcome_obj.label if prof is not None and getattr(prof, 'outcome', None) else r.get('outcome_group', '')
            tv.insert('', 'end', iid=str(cid), values=(r.get('case_number') or f'#{cid}', (r.get('court') or '')[:60],
                                                       r.get('decision_date') or '', lab[:60],
                                                       _VER_UK.get(r.get('verification'), r.get('verification'))))
        self.lbl(top, f'Показано {len(tv.get_children())} з {len(case_ids)} · подвійний клік — картка рішення', size=9,
                 fg=MUTED).pack(anchor='w', padx=12, pady=(0, 8))
        tv.bind('<Double-1>', lambda e: tv.selection() and self.open_case_card(int(tv.selection()[0]), demo=demo))
        return top

    def show_provenance(self, case_id: int):
        try:
            from jurimetrics_ai.autonomous_engine.datasets import DatasetManager
            p = DatasetManager(self.ai_engine).provenance(int(case_id))
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Походження недоступне: {exc}', 'error')
            return
        K.show_text_window(self.root, f'Походження запису #{case_id}', json.dumps(p, ensure_ascii=False, indent=2, default=str))

    def export_chart_dialog(self, spec):
        name = self.filedialog.asksaveasfilename(title='Експорт діаграми', defaultextension='.png',
                                                 filetypes=[('PNG (потрібен Pillow)', '*.png'), ('SVG', '*.svg'), ('CSV (дані)', '*.csv'),
                                                            ('JSON (дані)', '*.json')])
        if not name:
            return
        try:
            from .charts import export_chart
            msg = export_chart(spec, name)
            self.notify(msg, 'ok' if 'збережено' in msg.lower() else 'warn')
        except (OSError, ValueError) as exc:
            self.notify(f'Експорт: {exc}', 'error')

    # ───────────────────────────── дані / імпорт у новий AI (сумісність v20) ─────────────────────────────
    def ai_sync_legacy(self):
        sc = self.shared
        self._ai_run_bg('Копіюю записи старої бази у спільний корпус', lambda: sc.sync(progress=self._ai_progress),
                        lambda res: (self.notify(res.summary, 'ok' if res.ran else 'info'), self.show(self.tab)))

    def ai_import(self, kind: str = 'file', official: bool = False):
        self.data_import(kind, official=official)

    def ai_train_semantic(self):
        eng = self.ai_engine
        self._ai_run_bg('Навчання семантичної моделі', lambda: eng.indexer.train_semantic(progress=self._ai_progress),
                        lambda r: K.show_text_window(self.root, 'Семантична модель', json.dumps(r, ensure_ascii=False, indent=1)))

    def ai_import_history(self):
        rows = self.ai_engine.storage.batches(200)
        top = self.tk.Toplevel(self.root)
        top.title('Історія імпорту')
        top.geometry('900x420')
        top.configure(bg=BG)
        tv = self._ai_tree(top, [('id', '#', 40), ('when', 'Початок', 140), ('kind', 'Тип', 90), ('src', 'Джерело', 300),
                                 ('add', '+', 50), ('upd', 'Оновл.', 55), ('dup', 'Дубл.', 55), ('err', 'Помилки', 60), ('st', 'Статус', 70)])
        for b in rows:
            tv.insert('', 'end', values=(b['id'], b['started_at'][:16], b['kind'], b['source'][-60:], b['added'], b['updated'],
                                         b['duplicates'], b['errors'], b['status']))
