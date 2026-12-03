"""JuriMetrics V24 — Violet Flow: віджети й анімації на чистому Tkinter (без сторонніх залежностей).

Усі анімації:
  * кадровані через ``Lifecycle.after`` (скасовуються при закритті застосунку / зміні сторінки) — жодних ``time.sleep``;
  * залежать від ЧАСУ, а не від кількості кадрів (на слабкому ПК просто менше кадрів, тривалість та сама);
  * вимикаються налаштуванням «decor_anim» (декоративні) і системною настройкою Windows «показувати анімацію»;
  * змінюють лише кольори / координати кількох елементів — без важких ефектів.
Статус перевірки: код написано й синтаксично перевірено; візуальна перевірка на Windows — потрібна (див. REMAINING_BLOCKERS).
"""
from __future__ import annotations

import sys
import time
import tkinter as tk

from . import violet_core as C
from .violet_core import blend, ease_in_out_cubic, ease_out_cubic

_ANIM_ON = {'decor': True, 'ui': True}


def system_animations_enabled() -> bool:
    """Windows: SPI_GETCLIENTAREAANIMATION. На інших системах/за помилки — True."""
    if not sys.platform.startswith('win'):
        return True
    try:
        import ctypes
        flag = ctypes.c_int(1)
        ok = ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(flag), 0)
        return bool(flag.value) if ok else True
    except Exception:  # noqa: BLE001
        return True


def configure(settings: dict) -> None:
    sysok = system_animations_enabled()
    _ANIM_ON['ui'] = bool(sysok and settings.get('ui_anim', True))
    _ANIM_ON['decor'] = bool(sysok and settings.get('decor_anim', True))


def animations_enabled(kind: str = 'ui') -> bool:
    return _ANIM_ON.get(kind, True)


# ───────────────────────── універсальний аніматор ─────────────────────────
def animate(life, duration_ms: int, step, *, easing=ease_in_out_cubic, on_done=None, owner: str = 'anim', kind: str = 'ui'):
    """Запускає анімацію: ``step(p)`` викликається з p ∈ [0, 1] (після easing). Повертає об'єкт з ``cancel()``."""
    state = {'stop': False}

    class _Handle:
        def cancel(self_inner):
            state['stop'] = True

    if not animations_enabled(kind) or duration_ms <= 0:
        try:
            step(1.0)
            if on_done:
                on_done()
        except tk.TclError:
            pass
        return _Handle()
    t0 = time.perf_counter()

    def tick():
        if state['stop']:
            return
        t = (time.perf_counter() - t0) * 1000 / duration_ms
        try:
            step(easing(min(1.0, t)))
        except tk.TclError:          # віджет знищено під час переходу
            return
        if t >= 1.0:
            if on_done:
                try:
                    on_done()
                except tk.TclError:
                    pass
            return
        life.after(C.FRAME_MS, tick, owner=owner)

    tick()
    return _Handle()


def animate_color(life, widget, option: str, to: str, *, ms: int = C.D_FAST, owner: str = 'anim'):
    """Плавна зміна кольору опції віджета (bg / fg / activebackground)."""
    try:
        start = str(widget.cget(option))
        if not start.startswith('#'):
            start = tuple(v // 257 for v in widget.winfo_rgb(start))
            start = C.rgb_to_hex(start)
    except tk.TclError:
        return None
    prev = getattr(widget, '_vf_anim', None)
    if prev is not None:
        prev.cancel()

    def step(p):
        widget.configure(**{option: blend(start, to, p)})
    h = animate(life, ms, step, easing=ease_out_cubic, owner=owner)
    widget._vf_anim = h
    return h


def animate_number(life, label: tk.Label, target: float, *, digits: int = 0, ms: int = C.D_SLOW, suffix: str = '', owner: str = 'page'):
    """Плавне оновлення показника (лише реальне значення; проміжні кадри — інтерполяція до нього)."""
    try:
        cur = float(getattr(label, '_vf_value', 0.0))
    except (TypeError, ValueError):
        cur = 0.0

    def step(p):
        v = C.lerp(cur, target, p)
        label.configure(text=C.format_number(v, digits) + suffix)
        label._vf_value = v
    return animate(life, ms, step, easing=ease_out_cubic, owner=owner)


def fade_in_label(life, label: tk.Label, *, delay_ms: int = 0, ms: int = C.D_BASE, owner: str = 'page'):
    """Поява тексту: колір від фону до свого."""
    try:
        target = str(label.cget('fg'))
        bg = str(label.cget('bg'))
        if not (target.startswith('#') and bg.startswith('#')):
            return
    except tk.TclError:
        return
    if not animations_enabled():
        return
    label.configure(fg=bg)

    def start():
        animate(life, ms, lambda p: label.configure(fg=blend(bg, target, p)), easing=ease_out_cubic, owner=owner)
    if delay_ms:
        life.after(delay_ms, start, owner=owner)
    else:
        start()


def page_enter(life, container: tk.Misc, *, max_items: int = 14, stagger_ms: int = 22) -> None:
    """М'який вхід розділу: перші підписи по черзі проявляються (fade-in) — швидко, без блокування."""
    if not animations_enabled():
        return
    n = 0
    try:
        children = container.winfo_children()
    except tk.TclError:
        return
    for w in children:
        if n >= max_items:
            break
        if isinstance(w, tk.Label):
            fade_in_label(life, w, delay_ms=n * stagger_ms, owner='page')
            n += 1


def reveal_height(life, frame: tk.Frame, target: int, *, ms: int = C.D_SLOW, owner: str = 'page'):
    """Плавне розгортання панелі до висоти ``target`` (px); 0 — згортання."""
    frame.pack_propagate(False)
    try:
        start = frame.winfo_height()
    except tk.TclError:
        return None
    return animate(life, ms, lambda p: frame.configure(height=max(0, int(C.lerp(start, target, p)))), owner=owner)


# ───────────────────────── прогрес реального процесу ─────────────────────────
class FlowProgress(tk.Canvas):
    """Тонкий прогрес-індикатор. Значення — ЛИШЕ реальна частка (0..1) від процесу; між оновленнями рух до неї згладжується.
    Якщо частка невідома (``set(None)``) — показується «невизначений» стан зі спокійним рухом і підписом, без вигаданого відсотка."""

    def __init__(self, parent, life, *, height: int = 6, bg: str = C.SURFACE, color: str = C.PURPLE, width: int = 240):
        super().__init__(parent, height=height, width=width, bg=bg, highlightthickness=0, bd=0)
        self.life, self._color, self._shown, self._target, self._anim, self._busy = life, color, 0.0, 0.0, None, False
        self._phase = 0.0
        self.bind('<Configure>', lambda e: self._paint())
        self.bind('<Destroy>', lambda e: setattr(self, '_busy', False))

    def set(self, fraction):
        if fraction is None:
            self._busy = True
            self._tick_busy()
            return
        self._busy = False
        self._target = max(0.0, min(1.0, float(fraction)))
        start = self._shown
        if self._anim is not None:
            self._anim.cancel()

        def step(p):
            self._shown = C.lerp(start, self._target, p)
            self._paint()
        self._anim = animate(self.life, C.D_BASE, step, easing=ease_out_cubic, owner='page')

    def _tick_busy(self):
        if not self._busy:
            return
        self._phase = (self._phase + 0.02) % 1.0
        self._paint()
        self.life.after(40, self._tick_busy, owner='page')

    def _paint(self):
        try:
            w, h = max(2, self.winfo_width()), max(2, self.winfo_height())
            self.delete('all')
            self.create_rectangle(0, 0, w, h, fill=C.ELEVATED2, outline='')
            if self._busy:
                x0 = (self._phase * 1.6 - 0.3) * w
                self.create_rectangle(max(0, x0), 0, min(w, x0 + w * 0.3), h, fill=self._color, outline='')
            else:
                self.create_rectangle(0, 0, w * self._shown, h, fill=self._color, outline='')
        except tk.TclError:
            pass


# ───────────────────────── фірмові судові терези ─────────────────────────
class ScalesCanvas(tk.Canvas):
    """Судові терези JuriMetrics: тонкі контури, м’яке золоте світіння (змішування кольорів із фоном), повільне гойдання.
    Відтворюється з чистої геометрії ``violet_core.scales_geometry``. Анімація — лише якщо ввімкнено ``decor_anim``."""

    def __init__(self, parent, life, *, width: int = 340, height: int = 300, bg: str = C.BACKGROUND):
        super().__init__(parent, width=width, height=height, bg=bg, highlightthickness=0, bd=0)
        self.life, self._bg, self._t0, self._running = life, bg, time.perf_counter(), False
        self.bind('<Configure>', lambda e: self.render(0.0))
        self.bind('<Destroy>', lambda e: setattr(self, '_running', False))
        self.after_idle(self.start)

    def start(self):
        if self._running:
            return
        self._running = True
        self._loop()

    def _loop(self):
        if not self._running:
            return
        t = time.perf_counter() - self._t0
        self.render(t if animations_enabled('decor') else 0.0)
        if animations_enabled('decor'):
            self.life.after(48, self._loop, owner='page')      # ≈ 20 кадрів/с: достатньо для повільного руху
        else:
            self._running = False

    def render(self, t: float):
        try:
            w, h = max(120, self.winfo_width()), max(120, self.winfo_height())
        except tk.TclError:
            return
        g = C.scales_geometry(w, h, C.scales_tilt(t))
        self.delete('all')
        px, py = g['pivot']
        for i, r in enumerate((0.55, 0.42, 0.30, 0.20, 0.12)):   # розсіяне світіння: кола, змішані з фоном
            rad = min(w, h) * r
            self.create_oval(px - rad, py - rad, px + rad, py + rad, fill=blend(self._bg, C.PURPLE, 0.035 + 0.02 * i), outline='')
        line, soft = C.SOFT_VIOLET, blend(self._bg, C.SOFT_VIOLET, 0.55)
        self.create_line(*g['post'], fill=soft, width=1)
        self.create_line(*g['base'], fill=soft, width=1)
        self.create_line(*g['beam'], fill=line, width=2, capstyle='round')
        self.create_oval(px - 4, py - 4, px + 4, py + 4, outline=C.LAVENDER, fill=self._bg, width=1)
        for key in ('left', 'right'):
            ax, ay = g[key]
            cx, cy, r = g[key + '_pan']
            for dx in (-r, 0, r):
                self.create_line(ax, ay, cx + dx, cy, fill=soft, width=1)
            self.create_arc(cx - r, cy - r * 0.55, cx + r, cy + r * 0.55, start=180, extent=180, style='chord',
                            outline=line, fill=blend(self._bg, C.PURPLE, 0.18), width=1)
            self.create_oval(ax - 2, ay - 2, ax + 2, ay + 2, outline=C.LAVENDER, fill=self._bg)


class HeroBand(tk.Canvas):
    """Верхня смуга головного екрана: дуже м'який вертикальний градієнт (майже непомітний) + ``ScalesCanvas`` праворуч."""

    def __init__(self, parent, life, *, height: int = 230):
        super().__init__(parent, height=height, bg=C.BACKGROUND, highlightthickness=0, bd=0)
        self.life = life
        self._scales = ScalesCanvas(self, life, width=300, height=height - 10)
        self._win = self.create_window(0, 0, window=self._scales, anchor='ne')
        self._subtitle = None
        self.bind('<Configure>', self._paint)

    def _paint(self, _e=None):
        try:
            w, h = self.winfo_width(), self.winfo_height()
        except tk.TclError:
            return
        self.delete('grad')
        cols = C.vertical_gradient(C.SURFACE, C.BACKGROUND, 28)
        for i, col in enumerate(cols):
            self.create_rectangle(0, i * h / len(cols), w, (i + 1) * h / len(cols) + 1,
                                  fill=col, outline='', tags='grad')
        self.create_line(30, h - 25, w - 30, h - 25, fill=C.PURPLE, tags='grad')
        self.tag_lower('grad')
        show_scales = w >= 570
        self.itemconfigure(self._win, state='normal' if show_scales else 'hidden')
        self.coords(self._win, w - 12, 4)
        if self._subtitle is not None:
            self.itemconfigure(self._subtitle, width=max(210, min(510, w - (335 if show_scales else 60))))

    def add_text(self, title: str, subtitle: str):
        self.create_text(30, 63, anchor='w', text=title, fill=C.TEXT, font=('Georgia', 34))
        self._subtitle = self.create_text(32, 100, anchor='nw', text=subtitle, fill=C.MUTED_TEXT,
                                          font=('Segoe UI', 11), width=510)


# ───────────────────────── графік втрат (реальні дані) ─────────────────────────
class LossChart(tk.Canvas):
    """Лінійний графік train/val loss. Приймає ЛИШЕ реальні точки; порожній ряд → «Немає даних»."""

    def __init__(self, parent, life, *, height: int = 190, bg: str = C.SURFACE):
        super().__init__(parent, height=height, bg=bg, highlightthickness=0, bd=0)
        self.life, self._bg, self._series, self._progress = life, bg, {}, 1.0
        self.bind('<Configure>', lambda e: self._paint())

    def set(self, series: dict[str, list[float]], *, animated: bool = True):
        self._series = {k: [float(x) for x in v] for k, v in (series or {}).items() if v}
        if not animated:
            self._progress = 1.0
            self._paint()
            return
        self._progress = 0.0
        animate(self.life, C.D_SLOW + 120, lambda p: (setattr(self, '_progress', p), self._paint()), easing=ease_in_out_cubic, owner='page')

    def _paint(self):
        try:
            w, h = max(200, self.winfo_width()), max(80, self.winfo_height())
        except tk.TclError:
            return
        self.delete('all')
        if not self._series:
            self.create_text(w / 2, h / 2, text='Немає даних', fill=C.MUTED_TEXT, font=('Segoe UI', 11))
            return
        pad_l, pad_r, pad_t, pad_b = 46, 14, 14, 24
        allv = [x for v in self._series.values() for x in v]
        lo, hi = min(allv), max(allv)
        if hi - lo < 1e-9:
            hi = lo + 1.0
        n = max(len(v) for v in self._series.values())
        for i in range(4):
            y = pad_t + (h - pad_t - pad_b) * i / 3
            self.create_line(pad_l, y, w - pad_r, y, fill=C.BORDER)
            self.create_text(pad_l - 6, y, anchor='e', text=f'{hi - (hi - lo) * i / 3:.2f}', fill=C.FAINT_TEXT, font=('Segoe UI', 8))
        colors = {'train': C.SOFT_VIOLET, 'val': C.LAVENDER}
        for name, vals in self._series.items():
            pts = []
            shown = max(1, int(round(len(vals) * self._progress)))
            for i, v in enumerate(vals[:shown]):
                x = pad_l + (w - pad_l - pad_r) * (i / max(1, n - 1))
                y = pad_t + (h - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))
                pts += [x, y]
            if len(pts) >= 4:
                self.create_line(*pts, fill=colors.get(name, C.PURPLE), width=2, smooth=True)
            elif len(pts) == 2:
                self.create_oval(pts[0] - 3, pts[1] - 3, pts[0] + 3, pts[1] + 3, fill=colors.get(name, C.PURPLE), outline='')
        self.create_text(pad_l, h - 8, anchor='w', text='епоха 1', fill=C.FAINT_TEXT, font=('Segoe UI', 8))
        self.create_text(w - pad_r, h - 8, anchor='e', text=f'епоха {n}', fill=C.FAINT_TEXT, font=('Segoe UI', 8))
        lx = pad_l + 10
        for name, label in (('train', 'training loss'), ('val', 'validation loss')):
            if name in self._series:
                self.create_line(lx, pad_t - 2, lx + 16, pad_t - 2, fill=colors[name], width=2)
                self.create_text(lx + 22, pad_t - 2, anchor='w', text=label, fill=C.MUTED_TEXT, font=('Segoe UI', 8))
                lx += 130
