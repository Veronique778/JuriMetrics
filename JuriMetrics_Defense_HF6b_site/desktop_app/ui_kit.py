"""Спільні елементи інтерфейсу JuriMetrics v20.3 (лише Tkinter зі стандартної бібліотеки).

Тут зосереджено те, що раніше дублювалося в кількох модулях: тема, кнопки, підказки, прокрутка, поле введення
з гарячими клавішами, незалежними від розкладки, панель сповіщень і стани «порожньо / завантаження / помилка».

Життєвий цикл (виправлення v20.3 для помилки ``can't invoke "winfo" command: application has been destroyed``
з ``ttk::progressbar::Autoincrement``): індикатори активності більше НЕ використовують ttk.Progressbar.start()
(внутрішній таймер Tcl, який переживав знищення вікна). Анімації — власні, на Canvas, і кожен їх крок
запускається через ``Lifecycle.after``; під час закриття всі зареєстровані виклики й решта подій ``after``
інтерпретатора скасовуються ДО знищення вікна, тож жоден колбек не звертається до знищеного застосунку.
"""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

# Спільні кольори темної теми; світла тема перевизначає їх нижче.
from .violet_core import (BACKGROUND as _VBG, SURFACE as _VSF, ELEVATED as _VEL, ELEVATED2 as _VEL2, PURPLE as _VP, PURPLE_HI as _VPH,
                          SOFT_VIOLET as _VSV, TEXT as _VTX, MUTED_TEXT as _VMT, FAINT_TEXT as _VFT, BORDER as _VBD)
BG = _VBG
PANEL = _VSF
SURFACE = _VEL
SURFACE2 = _VEL2
INK = _VTX
MUTED = _VMT
FAINT = _VFT
CYAN = _VSV          # акцент для тексту, чисел і фокуса
ACCENT = _VP
ACCENT_HI = _VPH
ACCENT_TEXT = _VBG
GREEN = '#86D9B5'
ORANGE = '#E8BC78'
RED = '#F09AAB'
BORDER = _VBD
FONT = 'Segoe UI'
KIND_COLORS = {'info': (SURFACE2, INK), 'ok': ('#1E3A35', '#D9F5EA'), 'warn': ('#42361F', '#FBE8C6'),
               'error': ('#46242E', '#FBDADD')}

# v21.0: світла тема. Кольори — константи модуля, які інші модулі імпортують під час завантаження, тому тема
# застосовується ДО створення вікна (зчитується з налаштувань профілю); зміна теми діє після перезапуску.
LIGHT = {'BG': '#F6F0E7', 'PANEL': '#FFFCF7', 'SURFACE': '#F0E8DB', 'SURFACE2': '#E8DCC8',
         'INK': '#1F2A44', 'MUTED': '#504B44', 'FAINT': '#61564A', 'CYAN': '#715019',
         'ACCENT': '#1F2A44', 'ACCENT_HI': '#334261', 'ACCENT_TEXT': '#FFFCF7', 'GREEN': '#25725a',
         'ORANGE': '#875800', 'RED': '#ad2f3a', 'BORDER': '#D1C2AF'}
LIGHT_KIND = {'info': ('#E8DCC8', '#1F2A44'), 'ok': ('#d9efe6', '#123f31'), 'warn': ('#f6ead3', '#583a00'),
              'error': ('#f5dcde', '#651820')}


def _initial_theme() -> str:
    import json
    import os
    env = os.environ.get('JURIMETRICS_THEME', '').strip().lower()
    if env in ('light', 'dark'):
        return env
    try:
        from .runtime import profile_root
        return str(json.loads((profile_root() / 'settings_v20_3.json').read_text(encoding='utf-8')).get('theme', 'dark'))
    except Exception:  # noqa: BLE001 — немає налаштувань → темна тема за замовчуванням
        return 'dark'


THEME = _initial_theme()
if THEME == 'light':
    globals().update(LIGHT)
    KIND_COLORS = dict(LIGHT_KIND)


# ───────────────────────────── життєвий цикл ─────────────────────────────
class Lifecycle:
    """Реєстр усіх відкладених викликів (after), анімацій і функцій завершення.

    * ``after(ms, fn, owner=...)`` — виклик виконується лише якщо застосунок не закривається; власник
      (``'page'``, ``'app'``, ``'anim'``…) дозволяє скасувати всі виклики сторінки під час переходу.
    * ``shutdown()`` — зупиняє анімації, скасовує зареєстровані й УСІ інші події ``after`` інтерпретатора.
    """

    def __init__(self, root: tk.Misc):
        self.root = root
        self.closing = False
        self._after: dict[str, str] = {}
        self._animations: set = set()
        self._closers: list = []

    def after(self, ms: int, fn, *args, owner: str = 'app'):
        if self.closing:
            return None
        holder: dict = {}

        def run():
            self._after.pop(holder.get('id'), None)
            if self.closing:
                return
            try:
                fn(*args)
            except tk.TclError:
                if self.closing:
                    return
                raise
        try:
            aid = self.root.after(ms, run)
        except tk.TclError:
            return None
        holder['id'] = aid
        self._after[aid] = owner
        return aid

    def after_idle(self, fn, *args, owner: str = 'app'):
        return self.after(1, fn, *args, owner=owner)

    def cancel(self, aid) -> None:
        if not aid:
            return
        self._after.pop(aid, None)
        try:
            self.root.after_cancel(aid)
        except (tk.TclError, ValueError):
            pass

    def cancel_owner(self, owner: str) -> int:
        ids = [a for a, o in self._after.items() if o == owner]
        for a in ids:
            self.cancel(a)
        return len(ids)

    def pending(self, owner: str | None = None) -> int:
        return sum(1 for o in self._after.values() if owner is None or o == owner)

    def register_animation(self, anim) -> None:
        self._animations.add(anim)

    def unregister_animation(self, anim) -> None:
        self._animations.discard(anim)

    def running_animations(self) -> int:
        return sum(1 for a in self._animations if getattr(a, 'running', False))

    def add_closer(self, fn) -> None:
        self._closers.append(fn)

    def shutdown(self) -> None:
        if self.closing:
            return
        self.closing = True
        for anim in list(self._animations):
            try:
                anim.stop()
            except tk.TclError:
                pass
        for aid in list(self._after):
            self.cancel(aid)
        for fn in self._closers:
            try:
                fn()
            except Exception:  # noqa: BLE001 — завершення не повинно падати
                pass
        cancel_all_tcl_after(self.root)


def cancel_all_tcl_after(root: tk.Misc) -> int:
    """Скасувати всі заплановані події ``after`` інтерпретатора (включно з внутрішніми подіями віджетів ttk)."""
    n = 0
    try:
        events = root.tk.splitlist(root.tk.call('after', 'info'))
    except tk.TclError:
        return 0
    for ev in events:
        try:
            root.tk.call('after', 'cancel', ev)
            n += 1
        except tk.TclError:
            pass
    return n


# ───────────────────────────── індикатори без внутрішніх таймерів Tcl ─────────────────────────────
class ActivityBar(tk.Canvas):
    """Невизначений індикатор активності: сегмент, що рухається. Кожен крок — через Lifecycle.after."""

    def __init__(self, parent, life: Lifecycle, *, height: int = 4, bg: str = PANEL, color: str = CYAN, width: int = 160):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0, width=width)
        self.life, self.color = life, color
        self.running = False
        self._pos = 0.0
        self._aid = None
        life.register_animation(self)
        self.bind('<Destroy>', lambda e: (e.widget is self) and self._on_destroy())

    def start(self) -> None:
        if self.running or self.life.closing:
            return
        self.running = True
        self._tick()

    def stop(self) -> None:
        self.running = False
        self.life.cancel(self._aid)
        self._aid = None
        try:
            if self.winfo_exists():
                self.delete('all')
        except tk.TclError:
            pass

    def _tick(self) -> None:
        if not self.running or self.life.closing:
            return
        try:
            if not self.winfo_exists():
                self.running = False
                return
            w = max(40, self.winfo_width())
            h = max(2, self.winfo_height())
            seg = max(30, w // 4)
            self._pos = (self._pos + w / 45) % (w + seg)
            self.delete('all')
            self.create_rectangle(self._pos - seg, 0, self._pos, h, fill=self.color, outline='')
        except tk.TclError:
            self.running = False
            return
        self._aid = self.life.after(30, self._tick, owner='anim')

    def _on_destroy(self) -> None:
        self.running = False
        self.life.cancel(self._aid)
        self.life.unregister_animation(self)


class ProgressMeter(tk.Canvas):
    """Визначений прогрес 0…1 (без таймерів)."""

    def __init__(self, parent, *, height: int = 6, bg: str = SURFACE, color: str = ACCENT, width: int = 200):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0, width=width)
        self.color = color
        self.value = 0.0
        self.bind('<Configure>', lambda e: self._paint())

    def set(self, fraction: float) -> None:
        self.value = max(0.0, min(1.0, float(fraction or 0)))
        self._paint()

    def _paint(self) -> None:
        try:
            self.delete('all')
            w, h = self.winfo_width(), self.winfo_height()
            self.create_rectangle(0, 0, w * self.value, h, fill=self.color, outline='')
        except tk.TclError:
            pass


# ───────────────────────────── прості віджети ─────────────────────────────
def label(parent, text='', *, size: int = 11, weight: str = 'normal', fg: str = INK, bg: str = BG, **kw) -> tk.Label:
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=(FONT, size, weight), **kw)


def button(parent, text, command, *, kind: str = 'secondary', small: bool = False, width=None, tooltip: str = '',
           life: Lifecycle | None = None) -> tk.Button:
    bg, fg, pressed = {
        'primary': (ACCENT, ACCENT_TEXT, ACCENT_HI),
        'secondary': (SURFACE, INK, SURFACE2),
        'ghost': (BG, CYAN, SURFACE),
        'danger': ('#5a2a32', '#ffe3e6', '#7a3540'),
    }[kind]
    opts = dict(bg=bg, fg=fg, activebackground=pressed, activeforeground=fg, border=0,
                highlightthickness=1, highlightbackground=bg, highlightcolor=CYAN,
                relief='flat', cursor='hand2', font=(FONT + ' Semibold', 9 if small else 10),
                padx=9 if small else 14, pady=4 if small else 8, command=command)
    if width:
        opts['width'] = width
    b = tk.Button(parent, text=text, **opts)
    if tooltip and life is not None:
        Tooltip(b, tooltip, life)
    return b


def entry(parent, variable, *, width: int = 40, bg: str = SURFACE) -> tk.Entry:
    return tk.Entry(parent, textvariable=variable, font=(FONT, 11), bg=bg, fg=INK, insertbackground=INK, borderwidth=0,
                    highlightbackground=BORDER, highlightcolor=CYAN, highlightthickness=1, relief='flat', width=width)


class Tooltip:
    def __init__(self, widget, text: str, life: Lifecycle, delay: int = 550):
        self.widget, self.text, self.life, self.delay = widget, text, life, delay
        self.tip = None
        self._aid = None
        widget.bind('<Enter>', self._schedule, add='+')
        widget.bind('<Leave>', self._hide, add='+')
        widget.bind('<ButtonPress>', self._hide, add='+')
        widget.bind('<Destroy>', self._hide, add='+')

    def _schedule(self, _=None):
        self.life.cancel(self._aid)
        self._aid = self.life.after(self.delay, self._show, owner='tooltip')

    def _show(self):
        if self.tip is not None or self.life.closing:
            return
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
            self.tip = tk.Toplevel(self.widget)
            self.tip.wm_overrideredirect(True)
            self.tip.wm_geometry(f'+{x}+{y}')
            tk.Label(self.tip, text=self.text, bg=PANEL, fg=INK, font=(FONT, 9), justify='left', wraplength=420,
                     padx=8, pady=5, relief='solid', bd=1).pack()
        except tk.TclError:
            self.tip = None

    def _hide(self, _=None):
        self.life.cancel(self._aid)
        self._aid = None
        if self.tip is not None:
            try:
                self.tip.destroy()
            except tk.TclError:
                pass
            self.tip = None


class ScrollFrame(tk.Frame):
    """Вертикальна прокрутка для довгих сторінок; коліщатко миші працює, коли курсор над сторінкою."""

    def __init__(self, parent, *, bg: str = BG):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor='nw')
        self.body.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.bind('<Enter>', self._bind_wheel)
        self.bind('<Leave>', self._unbind_wheel)
        self.bind('<Destroy>', self._unbind_wheel)

    def _bind_wheel(self, _=None):
        root = self.winfo_toplevel()
        root.bind_all('<MouseWheel>', self._wheel, add='')
        root.bind_all('<Button-4>', self._wheel, add='')
        root.bind_all('<Button-5>', self._wheel, add='')

    def _unbind_wheel(self, _=None):
        try:
            root = self.winfo_toplevel()
            for ev in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                root.unbind_all(ev)
        except tk.TclError:
            pass

    def _wheel(self, event):
        w = event.widget
        # Текстові поля й таблиці прокручуються самі
        try:
            if isinstance(w, (tk.Text, ttk.Treeview, tk.Listbox)):
                return None
        except tk.TclError:
            return None
        if getattr(event, 'num', 0) == 4:
            delta = -1
        elif getattr(event, 'num', 0) == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        try:
            self.canvas.yview_scroll(delta * 3, 'units')
        except tk.TclError:
            pass
        return 'break'


# ───────────────────────────── буфер обміну: гарячі клавіші незалежно від розкладки ─────────────────────────────
_KEYCODES_WIN = {65: 'a', 67: 'c', 86: 'v', 88: 'x', 90: 'z', 89: 'y'}
_KEYCODES_X11 = {38: 'a', 54: 'c', 55: 'v', 53: 'x', 52: 'z', 29: 'y'}
_KEYCODES_MAC = {0: 'a', 8: 'c', 9: 'v', 7: 'x', 6: 'z', 16: 'y'}


def ctrl_letter(event) -> str:
    """Латинська літера комбінації Ctrl+<літера> незалежно від розкладки (укр./рос. «м» = V тощо)."""
    ks = (getattr(event, 'keysym', '') or '').lower()
    if len(ks) == 1 and 'a' <= ks <= 'z':
        return ks
    code = getattr(event, 'keycode', None)
    table = _KEYCODES_WIN if sys.platform.startswith('win') else _KEYCODES_MAC if sys.platform == 'darwin' else _KEYCODES_X11
    return table.get(code, '')


_ENTRY_HISTORY: dict = {}          # v20.5: Ctrl+Z / Ctrl+Y для однорядкових полів (у Tk Entry немає власного undo)


def _is_entry(w) -> bool:
    return isinstance(w, (tk.Entry, ttk.Entry, tk.Spinbox)) and not isinstance(w, tk.Text)


def _entry_snapshot(event):
    w = event.widget
    if not _is_entry(w):
        return None
    try:
        val = w.get()
    except tk.TclError:
        return None
    h = _ENTRY_HISTORY.setdefault(str(w), {'undo': [''], 'redo': []})
    if h['undo'][-1] != val:
        h['undo'].append(val)
        del h['undo'][:-200]
        h['redo'].clear()
    return None


def _entry_undo(w, redo: bool = False) -> None:
    h = _ENTRY_HISTORY.setdefault(str(w), {'undo': [w.get()], 'redo': []})
    if redo:
        if not h['redo']:
            return
        val = h['redo'].pop()
        h['undo'].append(val)
    else:
        if len(h['undo']) < 2:
            if h['undo'] and h['undo'][-1] != w.get():
                h['undo'].append(w.get())
            if len(h['undo']) < 2:
                return
        h['redo'].append(h['undo'].pop())
        val = h['undo'][-1]
    state = str(w.cget('state'))
    if state == 'disabled':
        return
    w.delete(0, 'end')
    w.insert(0, val)


def _ctrl_handler(event):
    w = event.widget
    letter = ctrl_letter(event)
    ks = (getattr(event, 'keysym', '') or '').lower()
    if _is_entry(w) and letter in ('z', 'y'):
        try:
            _entry_undo(w, redo=letter == 'y')
        except tk.TclError:
            return None
        return 'break'
    if len(ks) == 1 and 'a' <= ks <= 'z' and letter not in ('a', 'y'):
        return None                     # латинська розкладка — стандартні прив'язки Tk спрацюють самі
    try:
        if letter == 'v':
            w.event_generate('<<Paste>>')
        elif letter == 'c':
            w.event_generate('<<Copy>>')
        elif letter == 'x':
            w.event_generate('<<Cut>>')
        elif letter == 'z':
            w.event_generate('<<Undo>>')
        elif letter == 'y':
            w.event_generate('<<Redo>>')
        elif letter == 'a':
            if isinstance(w, tk.Text):
                w.tag_add('sel', '1.0', 'end-1c')
                w.mark_set('insert', 'end-1c')
            else:
                w.select_range(0, 'end')
                w.icursor('end')
        else:
            return None
    except tk.TclError:
        return None
    return 'break'


def _class_popup(event):
    """Контекстне меню редагування для будь-якого поля, якщо в нього немає власного меню (v20.5)."""
    w = event.widget
    if getattr(w, '_jm_menu', None) is not None:
        return None
    try:
        readonly = str(w.cget('state')) in ('disabled', 'readonly')
    except tk.TclError:
        readonly = False
    menu = context_menu(w, readonly=readonly, bind=False)
    try:
        menu.tk_popup(event.x_root, event.y_root)
    finally:
        menu.grab_release()
    return 'break'


def enable_clipboard(root: tk.Misc) -> None:
    for cls in ('Text', 'Entry', 'TEntry', 'TCombobox', 'Spinbox'):
        root.bind_class(cls, '<Control-KeyPress>', _ctrl_handler, add='+')
        root.bind_class(cls, '<Button-3>', _class_popup, add='+')
    for cls in ('Entry', 'TEntry', 'Spinbox', 'TCombobox'):
        root.bind_class(cls, '<KeyRelease>', _entry_snapshot, add='+')
        root.bind_class(cls, '<<Paste>>', lambda e: e.widget.after_idle(lambda: _entry_snapshot(e)), add='+')


def context_menu(widget, *, readonly: bool = False, extra: list | None = None, bind: bool = True) -> tk.Menu:
    m = tk.Menu(widget, tearoff=0, bg=SURFACE, fg=INK, activebackground=ACCENT, activeforeground=ACCENT_TEXT)
    if not readonly:
        if isinstance(widget, tk.Text) or _is_entry(widget):
            def undo(redo=False):
                if _is_entry(widget):
                    _entry_undo(widget, redo)
                else:
                    try:
                        widget.edit_redo() if redo else widget.edit_undo()
                    except tk.TclError:
                        return      # порожня історія змін — нічого скасовувати
            m.add_command(label='Скасувати (Ctrl+Z)', command=undo)
            m.add_command(label='Повторити (Ctrl+Y)', command=lambda: undo(True))
            m.add_separator()
        m.add_command(label='Вирізати', command=lambda: widget.event_generate('<<Cut>>'))
    m.add_command(label='Копіювати', command=lambda: widget.event_generate('<<Copy>>'))
    if not readonly:
        m.add_command(label='Вставити', command=lambda: widget.event_generate('<<Paste>>'))
    m.add_separator()

    def select_all():
        if isinstance(widget, tk.Text):
            widget.tag_add('sel', '1.0', 'end-1c')
        else:
            widget.select_range(0, 'end')
    m.add_command(label='Виділити все', command=select_all)
    for lbl, fn in extra or []:
        m.add_command(label=lbl, command=fn)

    def popup(e):
        try:
            m.tk_popup(e.x_root, e.y_root)
        finally:
            m.grab_release()
        return 'break'
    if bind:
        widget._jm_menu = m
        widget.bind('<Button-3>', popup, add='+')
        widget.bind('<Button-2>', popup, add='+')
    return m


class RichTextInput(tk.Frame):
    """Багаторядкове поле: undo/redo, контекстне меню, лічильник символів, великі вставки, чернетка."""

    def __init__(self, parent, life: Lifecycle, *, height: int = 5, max_chars: int = 60000, on_change=None,
                 on_submit=None, on_large_paste=None, placeholder: str = ''):
        super().__init__(parent, bg=BG)
        self.life, self.max_chars = life, max_chars
        self.on_change, self.on_submit, self.on_large_paste = on_change, on_submit, on_large_paste
        holder = tk.Frame(self, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER, highlightcolor=CYAN)
        holder.pack(fill='both', expand=True)
        self.text = tk.Text(holder, height=height, wrap='word', bg=SURFACE, fg=INK, insertbackground=INK, relief='flat',
                            font=(FONT, 11), padx=10, pady=8, undo=True, maxundo=200, autoseparators=True, bd=0)
        sb = ttk.Scrollbar(holder, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.text.pack(side='left', fill='both', expand=True)
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill='x')
        self.counter = label(bar, '', size=8, fg=FAINT)
        self.counter.pack(side='right')
        self.hint = label(bar, placeholder, size=8, fg=FAINT)
        self.hint.pack(side='left')
        context_menu(self.text, extra=[('Очистити', self.clear)])
        self.text.bind('<<Paste>>', self._paste)
        self.text.bind('<<Modified>>', self._modified)
        self.text.bind('<Control-Return>', self._submit)
        self.text.bind('<Control-KP_Enter>', self._submit)
        self._debounce = None
        self._update_counter()

    # API
    def get(self) -> str:
        return self.text.get('1.0', 'end-1c')

    def set(self, value: str) -> None:
        self.text.delete('1.0', 'end')
        if value:
            self.text.insert('1.0', value)
        self.text.edit_reset()
        self._update_counter()

    def insert_text(self, value: str) -> None:
        cur = self.get()
        sep = '\n' if cur.strip() and not cur.endswith('\n') else ''
        self.text.insert('end', sep + value)
        self._update_counter()

    def clear(self) -> None:
        self.set('')
        self._fire_change()

    def focus(self) -> None:
        self.text.focus_set()

    # події
    def _submit(self, _=None):
        if self.on_submit:
            self.on_submit()
        return 'break'

    def _paste(self, _=None):
        try:
            data = self.text.clipboard_get()
        except tk.TclError:
            return 'break'
        if not data:
            return 'break'
        if str(self.text.cget('state')) != 'normal':
            return 'break'
        # Pasting over a selection REPLACES its content, so make room for that
        # selected text. The old implementation could truncate or misroute an
        # otherwise valid paste to the document-import dialog.
        try:
            selected_length = len(self.text.get('sel.first', 'sel.last'))
        except tk.TclError:
            selected_length = 0
        room = self.max_chars - len(self.get()) + selected_length
        if len(data) > room:
            if self.on_large_paste is not None:
                self.on_large_paste(data)
            else:
                # Never silently discard part of a court decision.
                self.text.bell()
            return 'break'
        try:
            self.text.delete('sel.first', 'sel.last')
        except tk.TclError:
            pass
        self.text.insert('insert', data)
        self.text.see('insert')
        self._update_counter()
        return 'break'

    def _modified(self, _=None):
        try:
            if not self.text.edit_modified():
                return
            self.text.edit_modified(False)
        except tk.TclError:
            return
        self._update_counter()
        self.life.cancel(self._debounce)
        self._debounce = self.life.after(600, self._fire_change, owner='page')

    def _fire_change(self):
        if self.on_change:
            self.on_change(self.get())

    def _update_counter(self):
        n = len(self.get())
        try:
            self.counter.configure(text=f'{n:,} / {self.max_chars:,} символів'.replace(',', ' '),
                                   fg=RED if n > self.max_chars else FAINT)
        except tk.TclError:
            pass


# ───────────────────────────── сповіщення і стани ─────────────────────────────
class NotifyBar(tk.Frame):
    """Неблокуюче повідомлення над сторінкою (замість модальних вікон для звичайних подій)."""

    def __init__(self, parent, life: Lifecycle):
        super().__init__(parent, bg=BG)
        self.life = life
        self._aid = None
        self.last = ('', '')
        self.history: list[tuple[str, str]] = []

    def show(self, message: str, kind: str = 'info', *, seconds: float = 7.0, details: str = '', action=None) -> None:
        self.last = (kind, message)
        self.history.append((kind, message))
        del self.history[:-50]
        for w in self.winfo_children():
            w.destroy()
        bg, fg = KIND_COLORS.get(kind, KIND_COLORS['info'])
        box = tk.Frame(self, bg=bg, padx=12, pady=6)
        box.pack(fill='x', pady=(0, 8))
        icon = {'info': 'ℹ', 'ok': '✓', 'warn': '⚠', 'error': '✕'}.get(kind, 'ℹ')
        tk.Label(box, text=f'{icon}  {message}', bg=bg, fg=fg, font=(FONT, 10), justify='left', anchor='w',
                 wraplength=900).pack(side='left', fill='x', expand=True)
        tk.Button(box, text='✕', command=self.hide, bg=bg, fg=fg, border=0, relief='flat', cursor='hand2',
                  activebackground=bg).pack(side='right')
        if action:
            tk.Button(box, text=action[0], command=action[1], bg=bg, fg=CYAN, border=0, relief='flat', cursor='hand2',
                      font=(FONT + ' Semibold', 9), activebackground=bg).pack(side='right', padx=6)
        if details:
            tk.Button(box, text='Деталі', command=lambda: show_text_window(self, 'Деталі', details), bg=bg, fg=CYAN,
                      border=0, relief='flat', cursor='hand2', activebackground=bg).pack(side='right', padx=6)
        self.life.cancel(self._aid)
        if seconds and kind in ('info', 'ok'):
            self._aid = self.life.after(int(seconds * 1000), self.hide, owner='notify')

    def hide(self) -> None:
        self.life.cancel(self._aid)
        self._aid = None
        for w in self.winfo_children():
            try:
                w.destroy()
            except tk.TclError:
                pass


def state_panel(parent, kind: str, title: str, text: str = '', actions: list | None = None, *, bg: str = PANEL) -> tk.Frame:
    """Порожній стан / завантаження / помилка з поясненням і діями."""
    icon = {'empty': '○', 'loading': '…', 'error': '✕', 'info': 'ℹ', 'warn': '⚠'}.get(kind, 'ℹ')
    color = {'error': RED, 'warn': ORANGE, 'loading': CYAN}.get(kind, MUTED)
    box = tk.Frame(parent, bg=bg, padx=18, pady=14)
    box.pack(fill='x', pady=8)
    label(box, f'{icon}  {title}', size=12, weight='bold', fg=color, bg=bg).pack(anchor='w')
    if text:
        label(box, text, size=10, fg=MUTED, bg=bg, wraplength=820, justify='left').pack(anchor='w', pady=(4, 0))
    if actions:
        row = tk.Frame(box, bg=bg)
        row.pack(anchor='w', pady=(8, 0))
        for i, (cap, fn) in enumerate(actions):
            button(row, cap, fn, kind='primary' if i == 0 else 'secondary', small=True).pack(side='left', padx=(0, 6))
    return box


def show_text_window(parent, title: str, text: str, *, size: str = '820x560') -> tk.Toplevel:
    top = tk.Toplevel(parent)
    top.title(title)
    top.geometry(size)
    top.configure(bg=BG)
    holder = tk.Frame(top, bg=PANEL)
    holder.pack(fill='both', expand=True, padx=10, pady=10)
    t = tk.Text(holder, wrap='word', bg=PANEL, fg=INK, relief='flat', font=(FONT, 10), padx=10, pady=8)
    sb = ttk.Scrollbar(holder, command=t.yview)
    t.configure(yscrollcommand=sb.set)
    sb.pack(side='right', fill='y')
    t.pack(side='left', fill='both', expand=True)
    t.insert('1.0', text)
    t.configure(state='disabled')
    context_menu(t, readonly=True)
    return top


def text_box(parent, *, height=None, bg: str = PANEL, font_size: int = 10) -> tk.Text:
    holder = tk.Frame(parent, bg=bg)
    holder.pack(fill='both', expand=True)
    t = tk.Text(holder, wrap='word', bg=bg, fg=INK, relief='flat', borderwidth=0, font=(FONT, font_size), padx=10, pady=8,
                **({'height': height} if height else {}))
    sc = ttk.Scrollbar(holder, command=t.yview)
    t.configure(yscrollcommand=sc.set)
    sc.pack(side='right', fill='y')
    t.pack(side='left', fill='both', expand=True)
    for tag, opts in {'h': dict(foreground=CYAN, font=(FONT + ' Semibold', font_size)), 'muted': dict(foreground=MUTED),
                      'q': dict(foreground=GREEN), 'warn': dict(foreground=ORANGE), 'err': dict(foreground=RED),
                      'link': dict(foreground=CYAN, underline=True)}.items():
        t.tag_configure(tag, **opts)
    context_menu(t, readonly=True)
    return t


def tree(parent, cols, *, height=None, selectmode: str = 'browse', style: str = 'JM.Treeview') -> ttk.Treeview:
    holder = tk.Frame(parent, bg=PANEL)
    holder.pack(fill='both', expand=True)
    tv = ttk.Treeview(holder, columns=[c for c, _, _ in cols], show='headings', style=style, selectmode=selectmode,
                      **({'height': height} if height else {}))
    for c, t, w in cols:
        tv.heading(c, text=t)
        tv.column(c, width=w, minwidth=40, anchor='w', stretch=True)
    sc = ttk.Scrollbar(holder, command=tv.yview)
    hs = ttk.Scrollbar(holder, orient='horizontal', command=tv.xview)   # v20.5: широкі таблиці не обрізаються
    tv.configure(yscrollcommand=sc.set, xscrollcommand=hs.set)
    hs.pack(side='bottom', fill='x')
    sc.pack(side='right', fill='y')
    tv.pack(side='left', fill='both', expand=True)
    return tv


def configure_styles(root: tk.Misc, *, scale: float = 1.0) -> None:
    st = ttk.Style(root)
    if 'clam' in st.theme_names():
        st.theme_use('clam')
    fs = max(8, int(round(10 * scale)))
    st.configure('JM.Treeview', background=PANEL, foreground=INK, fieldbackground=PANEL, rowheight=int(30 * scale),
                 borderwidth=0, font=(FONT, fs))
    st.configure('JM.Treeview.Heading', background=SURFACE, foreground=INK, font=(FONT + ' Semibold', fs), borderwidth=0,
                 padding=6)
    st.map('JM.Treeview', background=[('selected', ACCENT)], foreground=[('selected', ACCENT_TEXT)])
    st.configure('JM.Vertical.TScrollbar', background=SURFACE, troughcolor=PANEL)
    st.configure('JM.TCheckbutton', background=BG, foreground=MUTED, font=(FONT, fs))
    st.map('JM.TCheckbutton', background=[('active', BG)], foreground=[('active', INK)])
    st.configure('JMP.TCheckbutton', background=PANEL, foreground=MUTED, font=(FONT, fs))
    st.map('JMP.TCheckbutton', background=[('active', PANEL)], foreground=[('active', INK)])
    st.configure('JM.TNotebook', background=BG, borderwidth=0)
    st.configure('JM.TNotebook.Tab', background=SURFACE, foreground=MUTED, padding=(10, 5), font=(FONT, max(8, fs - 1)))
    st.map('JM.TNotebook.Tab', background=[('selected', ACCENT)], foreground=[('selected', ACCENT_TEXT)])
    st.configure('JM.TCombobox', fieldbackground=SURFACE, background=SURFACE, foreground=INK, arrowcolor=INK)
    st.map('JM.TCombobox', fieldbackground=[('readonly', SURFACE)], foreground=[('readonly', INK)])


__all__ = ['Lifecycle', 'ActivityBar', 'ProgressMeter', 'Tooltip', 'ScrollFrame', 'RichTextInput', 'NotifyBar',
           'state_panel', 'show_text_window', 'text_box', 'tree', 'label', 'button', 'entry', 'enable_clipboard',
           'context_menu', 'ctrl_letter', 'cancel_all_tcl_after', 'configure_styles']
