"""JuriMetrics 21.0 · Research Intelligence Platform — нативний офлайн-застосунок для Windows (Tkinter, лише стандартна бібліотека).

Без Django-сервера, браузера, Java, pywebview, pip чи мережі. Автономний AI працює на правилах, онтології,
статистичних і пошукових алгоритмах (BM25, Random Indexing) та власній компактній моделі JM-PairNet для
оцінки порівнянності пар — це НЕ навчена велика мовна модель і НЕ зовнішній AI-сервіс.

Структура інтерфейсу v20.3:
  Огляд
  Дослідження:   AI-аналітик · Пошук рішень · Порівняння · Юриметрія · Статистика · Карта розбіжностей · Законодавство
  Мої матеріали: Збережені справи · Історія · Дослідницькі проєкти · Дані та імпорт
  Система:       Налаштування · Керування моделями · Діагностика · Допомога
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

from .ai_chat import AIChatMixin
from .ai_jobs import JobRunner
from .ai_lab import AILabMixin
from .claim_screen import ClaimScreenMixin
from .case_ai import CaseReport, analyze_case
from .native_exports import export_report, read_case_attachment
from .native_panels import NativePanels
from .native_store import Record, Store, outcome_distribution
from .page_materials import MaterialsPagesMixin
from .page_research import ResearchPagesMixin
from .page_search import SearchPageMixin
from .page_system import SystemPagesMixin
from .page_v21 import ResearchV21Mixin
from .page_v22 import V22PagesMixin
from .page_v221 import V221PagesMixin
from .page_v23 import V23PagesMixin
from .page_v24 import V24PagesMixin
from .page_v25 import FullTextCenterMixin, V25PagesMixin
from . import violet as VF
from . import violet_core as VC
from .runtime import profile_root
from . import ui_kit as K
from .ui_kit import ACCENT, BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, SURFACE
from .ui_kit import FAINT as FAINT_NAV
C_SURF = K.SURFACE2

APP_VERSION = '27.0.1-hf6'
APP_EDITION = 'Real AI'
APP_TITLE = 'JuriMetrics V27 · Native Legal Intelligence'

NAV = [
    ('', [('dashboard', '▦', 'Огляд')]),
    ('Дослідження', [('ai22', '◈', 'AI-аналітик'), ('corpus22', '▤', 'База судових рішень'), ('meta23', '▥', 'Аналітика метаданих'),
                     ('dbquality22', '✓', 'Якість бази даних'), ('sim22', '≈', 'Схожість і калібрування'),
                     ('semantic24', '✦', 'Розуміння запиту'), ('eval23', '✎', 'Навчання й оцінювання'), ('jui22', 'σ', 'Невизначеність (JUI)'),
                     ('science24', 'ƒ', 'Формули й розрахунки'), ('report23', '▧', 'Науковий звіт')]),
    ('AI', [('train24', '◉', 'AI Training Center')]),
    ('Дані', [('datacenter25', '▤', 'Data Center'), ('online23', '↗', 'ЄДРСР онлайн'), ('sources23', '◫', 'Джерела, лічильники й архів'), ('sources22', '⇆', 'Підключення ЄДРСР'), ('fulltext23', '¶', 'Повні тексти'),
              ('law23', '§', 'Нормативна база'), ('import22', '⇩', 'Імпорт ЄДРСР'), ('export22', '⇪', 'Таблиці та експорт')]),
    ('Мої матеріали', [('saved', '★', 'Збережені справи'), ('history', '◷', 'Історія'), ('projects', '⚗', 'Дослідницькі проєкти')]),
    ('Система', [('modes22', '◆', 'Режими й модулі'), ('settings', '⚙', 'Налаштування'), ('models', '◆', 'Керування моделями'),
                 ('diagnostics', '✚', 'Діагностика'), ('guide', '?', 'Допомога')]),
]
COLLAPSIBLE = {'Архів v20–v21 (legacy)'}
# ключ → (метод, прокручувана сторінка)
PAGES = {
    'dashboard': ('draw_dashboard', True), 'ai': ('draw_ai', False), 'search': ('draw_search', False),
    'compare': ('draw_compare', False), 'jurimetry': ('draw_jurimetry', True), 'statistics': ('draw_statistics', True),
    'explorer': ('draw_explorer', False), 'legislation': ('draw_legislation', False), 'saved': ('draw_saved', True),
    'history': ('draw_history', True), 'projects': ('draw_projects', True), 'data': ('draw_data', True),
    'settings': ('draw_settings', True), 'models': ('draw_models', True), 'diagnostics': ('draw_diagnostics', True),
    'guide': ('draw_guide', True), 'account': ('draw_account', True),
    'case_intel': ('draw_case_intel', False), 'rdialog': ('draw_rdialog', False), 'lab': ('draw_lab', False),
    'graph': ('draw_graph', False), 'contra2': ('draw_contra2', False), 'training': ('draw_training', False),
    # v22.0
    'ai22': ('draw_ai22', False), 'corpus22': ('draw_corpus22', True), 'dbquality22': ('draw_dbquality22', True),
    'import22': ('draw_import22', True), 'export22': ('draw_export22', True), 'sim22': ('draw_sim22', False),
    'jui22': ('draw_jui22', True), 'modes22': ('draw_modes22', True),
    # v22.1
    'sources22': ('draw_sources22', True),
    # v23.0
    'online23': ('draw_online23', True),
    'sources23': ('draw_sources23', True), 'fulltext23': ('draw_fulltext23', True), 'law23': ('draw_law23', True),
    'meta23': ('draw_meta23', True), 'eval23': ('draw_eval23', True), 'report23': ('draw_report23', True),
    # V24 Violet Flow
    'datacenter25': ('draw_datacenter25', True),
    'train24': ('draw_train24', True), 'semantic24': ('draw_semantic24', True), 'science24': ('draw_science24', True),
}
ALIASES = {'admin': 'diagnostics'}
TITLES = {k: t for _, items in NAV for k, _, t in items}
TITLES['account'] = 'Мій акаунт'
GROUP_OF = {k: g for g, items in NAV for k, _, _ in items}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='JuriMetrics native offline Windows application')
    parser.add_argument('--doctor', action='store_true', help='check local data without opening the GUI')
    parser.add_argument('--online', action='store_true', help='open the public EDRSR reader')
    args = parser.parse_args(argv)
    home = profile_root()
    recovery_notes = startup_recovery(home)
    if args.doctor:
        store = Store()
        print(f'JuriMetrics {APP_VERSION} native offline: OK')
        print('Existing desktop database:', store.django_db.is_file())
        print('Standalone records:', len(store._local_records()))
        print('Profile:', store.home)
        for n in recovery_notes:
            print('Recovery:', n)
        try:
            from jurimetrics_ai.legal22.corpus import LegalCorpus22
            corpus = LegalCorpus22(store.home)
            print('Corpus v22:', json.dumps(corpus.doctor(), ensure_ascii=False))
            mods = corpus.modules()
            print('Modes:', json.dumps({k: v['available'] for k, v in mods['modes'].items()}, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            print('Corpus v22: ERROR', exc)
            return 2
        # Рядок «Autonomous AI:» — останній (сумісність зі скриптами діагностики v20–v21)
        try:
            from jurimetrics_ai.autonomous_engine import AutonomousLegalAI
            from jurimetrics_ai.autonomous_engine.migration import migration_history
            print('Migrations journal entries:', len(migration_history(store.home)))
            ai = AutonomousLegalAI(store.home / 'autonomous_ai.sqlite3')
            print('Autonomous AI:', json.dumps(ai.diagnose(), ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            print('Autonomous AI: ERROR', exc)
            return 2

        return 0
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print('Tkinter is not available in this Python installation. Install official Python 3.13 with Tcl/Tk.', file=sys.stderr)
        return 3
    try:
        store = Store()
        app = App(tk, ttk, filedialog, messagebox, store)
        app.startup_notes = recovery_notes
        if args.online:
            app.show('online23')
        app.run()
        return 0
    except Exception:
        logs = home / 'logs'
        logs.mkdir(exist_ok=True, parents=True)
        logfile = logs / 'native_app_error.log'
        logfile.write_text(traceback.format_exc(), encoding='utf-8')
        print(traceback.format_exc(), file=sys.stderr)
        try:
            messagebox.showerror('JuriMetrics', 'Не вдалося відкрити вікно. Журнал: ' + str(logfile))
        except Exception:  # noqa: BLE001
            pass
        return 1


def startup_recovery(home: Path) -> list[str]:
    """ДО відкриття баз: запланове відновлення з резервної копії і відновлення після перерваної міграції."""
    notes: list[str] = []
    try:
        from .recovery_v20_2 import apply_pending_restore
        notes += apply_pending_restore(home)
    except Exception as exc:  # noqa: BLE001
        notes.append(f'Заплановане відновлення не виконано: {exc}')
    try:
        from jurimetrics_ai.autonomous_engine.migration import recover_after_crash
        for a in recover_after_crash(home):
            kind = a.get('kind') or 'міграція'
            if a.get('action') == 'resume':
                notes.append(f'Попередню операцію «{kind}» було перервано; база ціла — операцію буде продовжено автоматично.')
            elif a.get('action') == 'restored':
                notes.append(f'Після збою операції «{kind}» базу відновлено з перевіреної резервної копії: ' + ', '.join(a.get('restored', [])))
            else:
                notes.append(f'Після збою операції «{kind}» автоматичне відновлення не вдалося ({", ".join(a.get("failed", []))}). '
                             'Відкрийте «Система → Діагностика» → «Резервні копії».')
    except Exception as exc:  # noqa: BLE001
        notes.append(f'Перевірка перерваних міграцій не виконана: {exc}')
    return [str(n) for n in notes if n]


class App(ClaimScreenMixin, AIChatMixin, SearchPageMixin, ResearchPagesMixin, ResearchV21Mixin, V25PagesMixin, FullTextCenterMixin, V24PagesMixin, V23PagesMixin, V221PagesMixin, V22PagesMixin, MaterialsPagesMixin, SystemPagesMixin,
          AILabMixin, NativePanels):
    def __init__(self, tk, ttk, filedialog, messagebox, store, *, start_background: bool = True):
        self.tk, self.ttk, self.filedialog, self.messagebox = tk, ttk, filedialog, messagebox
        self.start_background = start_background      # v23: автоімпорт нормативної бази — лише у звичайному запуску
        self.store = store
        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self._fit_to_screen()
        self.root.configure(bg=BG)
        self._closed = False
        self.life = K.Lifecycle(self.root)
        self.jobs = JobRunner(self.life, on_state=self._on_jobs_state, on_progress=self._on_job_progress)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self._gc_start()
        self.root.bind('<Destroy>', self._on_root_destroy, add='+')
        self.settings = self._load_settings()
        VF.configure(self.settings)          # V24: анімації (системне налаштування Windows + власні перемикачі)
        self.rows: list[Record] = []
        self.tab = ''
        self.demo = tk.BooleanVar(value=False)
        self.article = tk.StringVar()
        self.court_filter = tk.StringVar()
        self.year_filter = tk.StringVar()
        self.outcome_filter = tk.StringVar()
        self.query = tk.StringVar()
        self.status = tk.StringVar(value='Готово · автономний режим (без мережі)')
        self.history_enabled = tk.BooleanVar(value=bool(self.settings.get('history_enabled', True)))
        self.case_description = ''
        self.ai_article = tk.StringVar()
        self.ai_report: CaseReport | None = None
        self.user_id = 0
        self.username = 'Гість'
        self.ai_ranked_rows: list[Record] = []
        self.startup_notes: list[str] = []
        self.page_errors: list[tuple[str, str]] = []
        self.nav_compact = bool(self.settings.get('nav_compact', False))
        K.configure_styles(self.root, scale=float(self.settings.get('font_scale', 1.0)))
        K.enable_clipboard(self.root)
        self._render_chrome()
        self.show('dashboard')
        self._bind_keys()
        if start_background:
            self.life.after(400, self._startup_tasks, owner='app')
            # No network until the user explicitly enables the persistent option.
            self.life.after(15_000, self._s221_online_tick, owner='app')

    # ───────────────────────────── життєвий цикл ─────────────────────────────
    def run(self):
        self.root.mainloop()

    def close(self):
        """Закриття без помилок Tcl: зберегти чернетки → зупинити анімації й таймери → зупинити потоки → знищити вікно."""
        if self._closed:
            return
        self._closed = True
        try:
            self._leave_page()
        except Exception:  # noqa: BLE001
            pass
        self.life.shutdown()
        self.jobs.shutdown(join_timeout=1.5)
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass
        self.jobs.dispatch_discard()
        if getattr(self, '_ai_engine', None) is not None:
            self._ai_engine.storage.close()
        self._gc_stop()

    # Автоматичне циклічне прибирання сміття вимкнено на час роботи вікна: інакше воно могло б запуститися в
    # робочому потоці й фіналізувати об'єкти Tk (Variable.__del__) не з головного потоку. Натомість збір сміття
    # виконується періодично в головному потоці. Звичайне звільнення пам'яті (лічильник посилань) не змінюється.
    def _gc_start(self):
        import gc
        self._gc_was_enabled = gc.isenabled()
        gc.disable()
        self._gc_tick = 0
        self.life.after(5000, self._gc_step, owner='app')

    def _gc_step(self):
        import gc
        self._gc_tick += 1
        gc.collect(2 if self._gc_tick % 12 == 0 else 1)
        self.life.after(5000, self._gc_step, owner='app')

    def _gc_stop(self):
        import gc
        try:
            gc.collect()
        finally:
            if getattr(self, '_gc_was_enabled', True):
                gc.enable()

    def _on_root_destroy(self, event):
        if event.widget is self.root and not self.life.closing:
            # вікно знищують напряму (не через close) — все одно скасувати таймери, поки інтерпретатор живий
            self._closed = True
            self.life.shutdown()
            self.jobs.shutdown(join_timeout=0.5)
            self.jobs.dispatch_discard()
            self._gc_stop()

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        """Детерміноване очікування завершення всіх фонових задач і відображення їх результатів (для тестів)."""
        return self.jobs.wait_idle(self.root, timeout)

    def after(self, ms, fn, *args):
        return self.life.after(ms, fn, *args, owner='page')

    # ───────────────────────────── налаштування ─────────────────────────────
    def _settings_path(self) -> Path:
        return profile_root() / 'settings_v20_3.json'

    def _load_settings(self) -> dict:
        try:
            return json.loads(self._settings_path().read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _fit_to_screen(self) -> None:
        """v20.5: розмір вікна за доступним екраном (1024×768, 1366×768, масштаб Windows 125–150 %) — вікно не виходить
        за межі екрана, мінімальний розмір не більший за екран; на великих екранах — 1360×860 по центру."""
        try:
            sw, sh = int(self.root.winfo_screenwidth()), int(self.root.winfo_screenheight())
        except self.tk.TclError:
            sw, sh = 1366, 768
        w, h = min(1360, max(640, sw - 40)), min(860, max(480, sh - 90))
        x, y = max(0, (sw - w) // 2), max(0, (sh - h) // 2 - 10)
        self.root.geometry(f'{w}x{h}+{x}+{y}')
        self.root.minsize(min(900, max(600, sw - 80)), min(600, max(420, sh - 120)))

    def save_settings(self) -> None:
        try:
            p = self._settings_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.settings, ensure_ascii=False, indent=1), encoding='utf-8')
            os.replace(tmp, p)
        except OSError as exc:
            # v20.5: не ковтаємо мовчки — журнал + одноразове повідомлення (налаштування діятимуть до закриття програми)
            import logging
            logging.getLogger('jurimetrics.desktop').warning('Налаштування не збережено: %s', exc)
            if not getattr(self, '_settings_warned', False):
                self._settings_warned = True
                try:
                    self.notify(f'Налаштування не збережено на диск: {exc}', 'warn')
                except Exception:  # noqa: BLE001 — сповіщення під час закриття вікна неможливе; запис уже в журналі
                    logging.getLogger('jurimetrics.desktop').debug('notify unavailable')

    # ───────────────────────────── оболонка ─────────────────────────────
    def lbl(self, parent, text, size=11, weight='normal', fg=INK, bg=BG, **kw):
        return self.tk.Label(parent, text=text, bg=bg, fg=fg, font=('Segoe UI', size, weight), **kw)

    def btn(self, parent, text, command, *, primary=False, width=None, small=False, kind=None, tooltip=''):
        return K.button(parent, text, command, kind=kind or ('primary' if primary else 'secondary'), small=small, width=width,
                        tooltip=tooltip, life=self.life)

    def _entry(self, parent, variable, *, width=40):
        return K.entry(parent, variable, width=width)

    def _table(self, parent, fields):
        return K.tree(parent, fields)

    def _configure_styles(self):
        K.configure_styles(self.root, scale=float(self.settings.get('font_scale', 1.0)))

    def _render_chrome(self):
        tk = self.tk
        self.nav = tk.Frame(self.root, bg=PANEL, width=232)
        self.nav.pack(side='left', fill='y')
        self.nav.pack_propagate(False)
        main = tk.Frame(self.root, bg=BG)
        main.pack(side='left', fill='both', expand=True)
        footer = tk.Frame(main, bg=PANEL, height=30)
        footer.pack(side='bottom', fill='x')
        self.activity = K.ActivityBar(footer, self.life, height=4, width=140)
        self.activity.pack(side='right', padx=12, pady=12)
        self._status_label = self.lbl(footer, '', size=9, fg=GREEN, bg=PANEL, textvariable=self.status, anchor='w')
        self._status_label.pack(side='left', padx=14, pady=6, fill='x', expand=True)
        self._mode_label = self.lbl(footer, '', size=9, fg=MUTED, bg=PANEL)
        self._mode_label.pack(side='right', padx=6)
        self.header = tk.Frame(main, bg=BG)
        self.header.pack(fill='x', padx=26, pady=(14, 0))
        self._crumb = self.lbl(self.header, '', size=9, fg=MUTED)
        self._crumb.pack(side='left')
        self._user_btn = self.btn(self.header, '♙ Гість', lambda: self.show('account'), small=True, kind='ghost',
                                  tooltip='Локальний акаунт: історія, збережене й розмітка окремо для кожного користувача')
        self._user_btn.pack(side='right')
        self.notifier = K.NotifyBar(main, self.life)
        self.notifier.pack(fill='x', padx=26, pady=(6, 0))
        self.page_host = tk.Frame(main, bg=BG)
        self.page_host.pack(fill='both', expand=True, padx=26, pady=(4, 10))
        self.content = tk.Frame(self.page_host, bg=BG)
        self.content.pack(fill='both', expand=True)
        self._build_nav()
        self.root.bind('<Configure>', self._on_resize, add='+')

    def _build_nav(self):
        tk = self.tk
        for w in self.nav.winfo_children():
            w.destroy()
        compact = self.nav_compact
        self.nav.configure(width=64 if compact else 232)
        top = tk.Frame(self.nav, bg=PANEL)
        top.pack(fill='x', padx=10 if compact else 18, pady=(14, 8))
        if compact:
            self.btn(top, '☰', self.toggle_nav, small=True, kind='ghost', tooltip='Розгорнути меню').pack(anchor='w')
        else:
            row = tk.Frame(top, bg=PANEL)
            row.pack(fill='x')
            tk.Label(row, text='JuriMetrics', font=('Georgia', 17), fg=CYAN, bg=PANEL).pack(side='left')
            self.btn(row, '☰', self.toggle_nav, small=True, kind='ghost', tooltip='Згорнути меню').pack(side='right')
            self.lbl(top, f'v{APP_VERSION} · {APP_EDITION}', size=8, fg=MUTED, bg=PANEL, anchor='w').pack(fill='x')
            self.lbl(top, 'локальна база · ЄДРСР онлайн', size=8, fg=MUTED, bg=PANEL, anchor='w').pack(fill='x')
        self.nav_buttons = {}
        self.nav_strips = {}
        # v22: меню прокручується (1366×768, масштаб 125–150 %), група старих інструментів згортається
        sf = K.ScrollFrame(self.nav, bg=PANEL)
        sf.pack(fill='both', expand=True)
        host = sf.body
        opened = set(self.settings.get('nav_open_groups', []))
        cur = ALIASES.get(self.tab, self.tab)
        for group, items in NAV:
            collapsed = group in COLLAPSIBLE and group not in opened and cur not in {k for k, _, _ in items}
            if group and not compact:
                if group in COLLAPSIBLE:
                    gl = tk.Button(host, text=('▸ ' if collapsed else '▾ ') + group.upper(), anchor='w', relief='flat', border=0, bg=PANEL,
                                   fg=FAINT_NAV, activebackground=PANEL, activeforeground=INK, font=('Segoe UI', 8), cursor='hand2',
                                   highlightthickness=0,
                                   command=lambda g=group: self._toggle_nav_group(g))
                    gl.pack(fill='x', padx=16, pady=(10, 2))
                else:
                    self.lbl(host, group.upper(), size=8, fg=FAINT_NAV, bg=PANEL).pack(anchor='w', padx=22, pady=(10, 2))
            elif group:
                tk.Frame(host, bg=K.BORDER, height=1).pack(fill='x', padx=12, pady=6)
            if collapsed and not compact:
                continue
            for key, icon, title in items:
                rowf = tk.Frame(host, bg=PANEL)
                rowf.pack(fill='x', padx=6 if compact else 9, pady=1)
                strip = tk.Frame(rowf, width=3, bg=PANEL)
                strip.pack(side='left', fill='y')
                b = tk.Button(rowf, text=icon if compact else f'{icon}   {title}', anchor='center' if compact else 'w',
                              relief='flat', border=0, bg=PANEL, fg=MUTED, activebackground=SURFACE, activeforeground=INK,
                              font=('Segoe UI', 11 if compact else 10), cursor='hand2', padx=8 if compact else 16, pady=4,
                              highlightthickness=0, command=lambda k=key: self.show(k))
                b.pack(side='left', fill='x', expand=True)
                self.nav_strips[key] = strip
                b.bind('<Enter>', lambda e, bb=b, k=key: self._nav_hover(bb, k, True), add='+')
                b.bind('<Leave>', lambda e, bb=b, k=key: self._nav_hover(bb, k, False), add='+')
                if compact:
                    K.Tooltip(b, title, self.life)
                self.nav_buttons[key] = b
        if not compact:
            self.lbl(host, 'Зовнішні AI-сервіси\nне використовуються.', size=8, fg=MUTED,
                     bg=PANEL, justify='left').pack(anchor='w', padx=20, pady=16)
        self._highlight_nav()

    def _toggle_nav_group(self, group):
        opened = set(self.settings.get('nav_open_groups', []))
        opened ^= {group}
        self.settings['nav_open_groups'] = sorted(opened)
        self.save_settings()
        self._build_nav()

    def toggle_nav(self):
        self.nav_compact = not self.nav_compact
        self.settings['nav_compact'] = self.nav_compact
        self.save_settings()
        self._build_nav()

    def _on_resize(self, event):
        if event.widget is not self.root:
            return
        auto = self.settings.get('nav_auto', True)
        if auto and not self.settings.get('nav_compact', False):
            want = event.width < 1080
            if want != self.nav_compact:
                self.nav_compact = want
                self._build_nav()

    def _nav_hover(self, b, key, inside):
        if key == ALIASES.get(self.tab, self.tab):
            return
        VF.animate_color(self.life, b, 'bg', C_SURF if inside else PANEL, ms=VC.D_FAST, owner='nav')
        VF.animate_color(self.life, b, 'fg', INK if inside else MUTED, ms=VC.D_FAST, owner='nav')

    def _highlight_nav(self):
        cur = ALIASES.get(self.tab, self.tab)
        for name, b in getattr(self, 'nav_buttons', {}).items():
            try:
                on = name == cur
                VF.animate_color(self.life, b, 'bg', SURFACE if on else PANEL, ms=VC.D_BASE, owner='nav')
                VF.animate_color(self.life, b, 'fg', CYAN if on else MUTED, ms=VC.D_BASE, owner='nav')
                st = getattr(self, 'nav_strips', {}).get(name)
                if st is not None:
                    VF.animate_color(self.life, st, 'bg', ACCENT if on else PANEL, ms=VC.D_BASE, owner='nav')
            except self.tk.TclError:
                pass

    def _update_header(self):
        key = ALIASES.get(self.tab, self.tab)
        group = GROUP_OF.get(key, '')
        self._crumb.configure(text=(group + '  ›  ' if group else '') + TITLES.get(key, key))
        self._user_btn.configure(text=('♙ ' + self.username) if self.user_id else '♙ Гість · увійти')
        self._mode_label.configure(text='Лише офіційні дані ЄДРСР')
        self.root.title(f'{TITLES.get(key, key)} — {APP_TITLE}')

    # ───────────────────────────── навігація ─────────────────────────────
    def show(self, tab):
        # Old v20-v21 screens read unverified legacy corpus; redirect to verified v23 tools.
        STRICT_ROUTES = {'ai': 'ai22', 'search': 'corpus22', 'compare': 'sim22', 'jurimetry': 'jui22',
                         'statistics': 'meta23', 'explorer': 'meta23', 'legislation': 'law23',
                         'case_intel': 'corpus22', 'rdialog': 'ai22', 'lab': 'eval23',
                         'graph': 'sim22', 'contra2': 'sim22', 'training': 'eval23', 'data': 'sources23'}
        tab = STRICT_ROUTES.get(tab, tab)
        tab = ALIASES.get(tab, tab)
        if tab not in PAGES:
            tab = 'dashboard'
        if self._closed:
            return
        try:
            self._leave_page()
        except Exception:  # noqa: BLE001
            pass
        self.life.cancel_owner('page')
        self.tab = tab
        self._highlight_nav()
        for w in self.page_host.winfo_children():
            w.destroy()
        method, scroll = PAGES[tab]
        if scroll:
            sf = K.ScrollFrame(self.page_host)
            sf.pack(fill='both', expand=True)
            self.content = sf.body
            self._scroll = sf
        else:
            self.content = self.tk.Frame(self.page_host, bg=BG)
            self.content.pack(fill='both', expand=True)
            self._scroll = None
        self._update_header()
        if GROUP_OF.get(tab) == 'Архів v20–v21 (legacy)':
            self.lbl(self.content, '⚠ Архівний розділ v20–v21. Тут використовуються дані попередніх версій (LEGACY); вони не входять до '
                     'офіційних розрахунків v23. Для досліджень — «AI-аналітик», «База судових рішень», «Аналітика метаданих».',
                     size=9, fg=ORANGE, wraplength=1000, justify='left').pack(anchor='w', fill='x', pady=(0, 6))
        try:
            getattr(self, method)()
            VF.page_enter(self.life, self.content)       # V24: м'який вхід розділу
        except Exception as exc:  # noqa: BLE001 — сторінка не повинна «вбивати» застосунок
            tb = traceback.format_exc()
            self.page_errors.append((tab, tb))
            self._log_error('page_' + tab, tb)
            K.state_panel(self.content, 'error', 'Не вдалося відкрити розділ',
                          f'{exc}. Решта програми працює. Журнал: {profile_root() / "logs" / "ui_errors.log"}',
                          [('Спробувати ще раз', lambda: self.show(tab)), ('Огляд', lambda: self.show('dashboard'))])

    def _leave_page(self):
        """Зберегти стан сторінки (чернетки, поля) перед переходом."""
        if self.tab == 'ai':
            self._ai_leave()
        elif self.tab == 'ai22':
            self._a22_leave()
        elif self.tab == 'search':
            self._search_leave()

    def heading(self, name, description=''):
        self.lbl(self.content, name, size=21, weight='bold').pack(anchor='w')
        if description:
            self.lbl(self.content, description, size=10, fg=MUTED, wraplength=900, justify='left').pack(anchor='w', pady=(4, 14))

    # ───────────────────────────── сповіщення, стан, помилки ─────────────────────────────
    def notify(self, message: str, kind: str = 'info', **kw):
        try:
            self.notifier.show(message, kind, **kw)
        except self.tk.TclError:
            pass
        if kind in ('ok', 'info'):
            self.status.set(message[:160])

    def _on_jobs_state(self, busy: bool, label: str):
        try:
            if busy:
                self.activity.start()
                if label:
                    self._busy_status = label + '…'
                    self.status.set(self._busy_status)
            else:
                self.activity.stop()
                if self.status.get() == getattr(self, '_busy_status', None):
                    self.status.set('Готово')          # фонова задача завершилась, інших повідомлень немає
        except self.tk.TclError:
            pass

    def _on_job_progress(self, lane: str, message: str):
        try:
            self.status.set(str(message)[:180])
        except self.tk.TclError:
            pass
        hook = getattr(self, f'_progress_{lane}', None)
        if hook:
            hook(message)

    def _log_error(self, name: str, tb: str):
        try:
            logs = profile_root() / 'logs'
            logs.mkdir(parents=True, exist_ok=True)
            with open(logs / 'ui_errors.log', 'a', encoding='utf-8') as fh:
                fh.write(f'--- {name}\n{tb}\n')
        except OSError:
            pass

    def job_error(self, title: str):
        """Типовий обробник помилки фонової задачі: зрозуміле повідомлення + деталі в журналі."""
        def handler(exc, tb):
            self._log_error(title, tb)
            self.notify(f'{title}: {exc}', 'error', details=tb)
        return handler

    # ───────────────────────────── клавіатура ─────────────────────────────
    def _bind_keys(self):
        r = self.root
        r.bind('<Control-f>', self._focus_search)
        r.bind('<Control-o>', lambda e: self.import_file())
        r.bind('<Control-e>', lambda e: self.export_csv())
        r.bind('<F1>', lambda e: self.show('guide'))
        r.bind('<Escape>', lambda e: self.root.focus_set())
        for i, key in enumerate(('ai22', 'corpus22', 'import22', 'export22', 'sim22', 'jui22', 'search'), start=1):
            r.bind(f'<Control-Key-{i}>', lambda e, k=key: self.show(k))
        # v21.0: дослідницька платформа
        for seq, key in (('<Control-Shift-I>', 'case_intel'), ('<Control-Shift-D>', 'rdialog'), ('<Control-Shift-L>', 'lab'),
                         ('<Control-Shift-G>', 'graph'), ('<Control-Shift-K>', 'contra2'), ('<Control-Shift-T>', 'training')):
            r.bind(seq, lambda e, k=key: self.show(k))

    def _focus_search(self, event=None):
        self.show('search')
        inp = getattr(self, 'search_input', None)
        if inp is not None:
            try:
                inp.focus_set()
            except self.tk.TclError:
                pass

    # ───────────────────────────── фонові задачі запуску ─────────────────────────────
    def _startup_tasks(self):
        for n in self.startup_notes:
            self.notify(n, 'warn', seconds=0)
        try:
            sc = self.shared
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Рушій AI недоступний: {exc}', 'error')
            return

        def job():
            return sc.upgrade(progress=self.jobs.progress_cb('maintenance'))

        def done(msgs):
            for m in msgs or []:
                self.notify(m, 'ok' if 'не' not in m[:3] else 'info')
            if msgs and self.tab in ('dashboard', 'data'):
                self.show(self.tab)

        def fail(exc, tb):
            self._log_error('startup_upgrade', tb)
            self.notify(f'Оновлення бази не виконано: {exc}', 'error', details=tb, seconds=0)
        self.jobs.submit('maintenance', job, done, fail, label='Перевірка й оновлення бази рішень')

    @property
    def shared(self):
        sc = getattr(self, '_shared', None)
        if sc is None:
            from .shared_corpus import SharedCorpus
            sc = SharedCorpus(self.store, self.ai_engine)
            self._shared = sc
        return sc

    # ───────────────────────────── огляд ─────────────────────────────
    def draw_dashboard(self):
        """Strict home: only the official source corpus, no archive/seed metrics."""
        hero = VF.HeroBand(self.content, self.life, height=185)
        hero.pack(fill='x', pady=(0, 10))
        hero.add_text('JuriMetrics', 'Аналіз судової практики України на даних ЄДРСР')
        quick = self.tk.Frame(self.content, bg=BG)
        quick.pack(fill='x', pady=(2, 12))
        self._home_pdf_btn = self.btn(quick, 'Аналіз PDF', self.claim_open, primary=True,
                                      tooltip='Аналіз позовної заяви (PDF): документ не зберігається в історії чи корпусі')
        self._home_pdf_btn.grid(row=0, column=0, sticky='w', padx=(0, 8), pady=(0, 6))
        for index, (caption, page) in enumerate((
            ('Аналіз офіційних справ', 'ai22'),
            ('Судова практика', 'corpus22'),
            ('Аналіз невизначеності', 'jui22'),
            ('Підключення ЄДРСР', 'online23'),
        ), start=1):
            self.btn(quick, caption, lambda key=page: self.show(key)).grid(
                row=index // 3, column=index % 3, sticky='w', padx=(0, 8), pady=(0, 6))
        self.heading('Огляд перевірених даних', 'Усі показники з офіційних метаданих ЄДРСР.')
        self._dash22()
        self.lbl(self.content,
                 'Для аналізу обставин потрібен повний текст з підтвердженою прив’язкою до рішення. '
                 'Автоматичне визначення результату не замінює експертну перевірку.',
                 size=10, fg=MUTED).pack(anchor='w', pady=(12, 8))

    def draw_ai_legacy_v19(self):
        """Стара (v19) панель аналізу — збережена для сумісності; не підключена до навігації."""
        self.heading('ШІ-аналіз судової справи (v19)', 'Стара панель. Новий шлях — «AI-аналітик».')
        self.case_input = self.tk.Text(self.content, height=5, bg=SURFACE, fg=INK, insertbackground=INK, wrap='word',
                                       font=('Segoe UI', 11), relief='flat', padx=12, pady=10, undo=True)
        self.case_input.pack(fill='x', pady=(7, 9))
        self.case_input.insert('1.0', self.case_description)
        bar = self.tk.Frame(self.content, bg=BG)
        bar.pack(fill='x')
        self._entry(bar, self.ai_article, width=12).pack(side='left', ipady=6)
        self.btn(bar, 'Аналізувати справу', self.run_ai_analysis, primary=True).pack(side='left', padx=6)
        self.ai_body = self.tk.Frame(self.content, bg=BG)
        self.ai_body.pack(fill='both', expand=True)

    def run_ai_analysis(self):
        self.case_description = self.case_input.get('1.0', 'end-1c')
        try:
            records = self.store.search('', demo=True, limit=350) if self.demo.get() else self.store.all_records()
            report = analyze_case(self.case_description, records, article=self.ai_article.get(), demo=self.demo.get())
        except (RuntimeError, OSError, ValueError) as exc:
            self.notify(str(exc), 'error')
            return
        self.ai_report = report
        self.status.set(f'ШІ-аналіз (v19) · {report.matched_count} схожих')

    def load_case_attachment(self):
        filename = self.filedialog.askopenfilename(title='Імпорт тексту справи', filetypes=[('Документи', '*.txt *.pdf *.docx')])
        if not filename:
            return
        try:
            text = read_case_attachment(Path(filename))
            self.case_input.delete('1.0', 'end')
            self.case_input.insert('1.0', text)
        except (ValueError, RuntimeError, OSError) as exc:
            self.notify(str(exc), 'error')

    def export_ai_report(self):
        if not self.ai_report:
            self.notify('Спочатку виконайте аналіз.', 'info')
            return
        filename = self.filedialog.asksaveasfilename(title='Експорт звіту', defaultextension='.html',
                                                     filetypes=[('HTML', '*.html'), ('CSV', '*.csv')])
        if filename:
            try:
                export_report(self.ai_report, Path(filename))
                self.notify('Звіт збережено: ' + filename, 'ok')
            except (OSError, ValueError, RuntimeError) as exc:
                self.notify(str(exc), 'error')

    def open_record(self, record):
        """Картка запису: для записів спільного корпусу — повна картка AI, інакше — картка v19."""
        cid = getattr(record, 'case_id', 0)
        if cid:
            self.open_case_card(int(cid), demo=getattr(record, 'kind', '') == 'DEMO')
            return
        popup = self.tk.Toplevel(self.root)
        popup.title('JuriMetrics · ' + (record.case_number or 'рішення'))
        popup.geometry('780x550')
        popup.configure(bg=BG)
        frame = self.tk.Frame(popup, bg=BG)
        frame.pack(fill='both', expand=True, padx=24, pady=20)
        self.lbl(frame, record.case_number or 'Судове рішення', size=18, weight='bold').pack(anchor='w')
        self.lbl(frame, f'Стаття: {record.article} · Частина: {record.part} · Дата: {record.date}', fg=CYAN).pack(anchor='w', pady=4)
        self.lbl(frame, f'Суд: {record.court or "не вказано"}', fg=MUTED).pack(anchor='w')
        self.lbl(frame, f'Результат: {record.outcome or "не вказано"}', fg=GREEN).pack(anchor='w', pady=6)
        t = K.text_box(frame)
        t.insert('1.0', record.circumstances or 'Обставини не заповнені.')
        t.configure(state='disabled')
        bottom = self.tk.Frame(frame, bg=BG)
        bottom.pack(fill='x', pady=(10, 0))
        if record.kind != 'DEMO':
            self.btn(bottom, 'До обраного / нотатка', lambda: self.add_record_favorite(record)).pack(side='right', padx=6)
            from .shared_corpus import MANUAL_PREFIX
            if record.uid.startswith(MANUAL_PREFIX):
                self.btn(bottom, 'Редагувати', lambda: self.edit_manual_record(record)).pack(side='right', padx=6)
        if record.url:
            import webbrowser
            self.btn(bottom, 'Відкрити оригінал', lambda: webbrowser.open(record.url)).pack(side='right')

    def add_record_favorite(self, record):
        from tkinter import simpledialog
        note = simpledialog.askstring('Обране', 'Додай нотатку до обраного:', parent=self.root)
        if note is None:
            return
        self.store.add_favorite(self.user_id, record.uid, note)
        self.notify('Рішення додано до обраного' + (' гостьового профілю' if not self.user_id else ''), 'ok')

    def clear_history(self):
        if self.messagebox.askyesno('Історія', 'Назавжди видалити локальну історію пошуку?'):
            self.store.clear_history(self.user_id)
            self.show('history')

    def open_advanced(self):
        if not self.messagebox.askyesno('Повний режим', 'Розширений режим потребує Django, pywebview і встановлення '
                                                        'залежностей. Запустити його окремо?'):
            return
        script = self.store.root / 'START_JURIMETRICS_ADVANCED.bat'
        try:
            os.startfile(str(script))  # noqa: S606 — лише Windows, явна дія користувача
        except (OSError, AttributeError) as exc:
            self.notify(str(exc), 'error')

    def import_seed(self):
        seed = self.store.root / 'data' / 'legal_ai_seed' / 'cases.jsonl'
        if not seed.is_file():
            self.notify('Немає файла з метаданими кандидатів.', 'warn')
            return
        if not self.messagebox.askyesno('Неповна база', 'Імпортувати 100 неповних реєстрових записів? Їхні обставини — '
                                                        'заглушки, джерела й результати не перевірені.'):
            return
        try:
            n = self.store.import_records(seed)
            self.notify(f'Додано {n} реєстрових кандидатів без перевірених результатів.', 'ok')
            self.after_legacy_change()
        except (OSError, ValueError) as exc:
            self.notify(str(exc), 'error')

    def import_file(self):
        """Ctrl+O: імпорт до спільного корпусу (через менеджер наборів даних)."""
        self.data_import('file')

    def export_csv(self):
        """Ctrl+E: експорт поточних результатів пошуку."""
        self.search_export_csv()

    def after_legacy_change(self, uids: list[str] | None = None):
        """Стара база змінилась (ручний запис / імпорт) — оновити копії в спільному корпусі без повної міграції."""
        sc = self.shared

        def job():
            return sc.upsert_legacy(uids) if uids else sc.sync()

        def done(res):
            self.notify(res.summary, 'ok' if res.ran else 'info')
            if self.tab in ('data', 'diagnostics', 'search', 'dashboard'):
                self.show(self.tab)
        self.jobs.submit('io', job, done, self.job_error('Синхронізація зі старою базою'), label='Оновлення спільного корпусу')


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()   # v22: паралельна обробка текстів (процеси spawn на Windows)
    raise SystemExit(main())
