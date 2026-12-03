"""JuriMetrics — ядро дизайн-системи БЕЗ залежності від Tk (тестується на будь-якій ОС).

Палітра, функції пом'якшення (easing), змішування кольорів і геометрія терезів. Візуальні віджети — у ``violet.py``.
"""
from __future__ import annotations

import math

# Темно-синя палітра з теплим золотим акцентом.
BACKGROUND = '#141E30'
SURFACE = '#1F2A44'
ELEVATED = '#27344D'
ELEVATED2 = '#35445D'
PURPLE = '#C6A75E'
PURPLE_HI = '#DAC18A'
SOFT_VIOLET = '#DDC38D'
LAVENDER = '#E8DCC8'
TEXT = '#F8F4EB'
MUTED_TEXT = '#D2C7B8'
FAINT_TEXT = '#BFB6AA'
BORDER = '#495A73'

# тривалості (мс): коротка / стандартна / довга — єдина система
D_FAST, D_BASE, D_SLOW = 140, 220, 340
FRAME_MS = 16


# ── easing: t ∈ [0, 1] → [0, 1] ──
def ease_linear(t: float) -> float:
    return min(1.0, max(0.0, t))


def ease_in_out_cubic(t: float) -> float:
    t = ease_linear(t)
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def ease_out_cubic(t: float) -> float:
    t = ease_linear(t)
    return 1 - pow(1 - t, 3)


def ease_in_out_sine(t: float) -> float:
    return -(math.cos(math.pi * ease_linear(t)) - 1) / 2


EASINGS = {'linear': ease_linear, 'in_out_cubic': ease_in_out_cubic, 'out_cubic': ease_out_cubic, 'in_out_sine': ease_in_out_sine}


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def hex_to_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip('#')
    if len(c) == 3:
        c = ''.join(ch * 2 for ch in c)
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def rgb_to_hex(rgb) -> str:
    return '#%02x%02x%02x' % tuple(max(0, min(255, int(round(v)))) for v in rgb)


def blend(c1: str, c2: str, t: float) -> str:
    """Лінійне змішування двох кольорів; t=0 → c1, t=1 → c2. Емулює прозорість над відомим фоном (Tk не має альфа-каналу)."""
    t = ease_linear(t)
    a, b = hex_to_rgb(c1), hex_to_rgb(c2)
    return rgb_to_hex([lerp(x, y, t) for x, y in zip(a, b)])


def vertical_gradient(top: str, bottom: str, steps: int) -> list[str]:
    steps = max(2, int(steps))
    return [blend(top, bottom, i / (steps - 1)) for i in range(steps)]


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 2.x: коефіцієнт контрасту (для перевірки читабельності палітри)."""
    def lum(c):
        out = []
        for v in hex_to_rgb(c):
            v /= 255
            out.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
        return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2]
    l1, l2 = sorted((lum(fg), lum(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def format_number(v, digits: int = 0) -> str:
    return f'{v:,.{digits}f}'.replace(',', ' ')


# ── геометрія терезів: чиста функція кута нахилу → координати (тестується без Tk) ──
def scales_tilt(t_seconds: float, *, period: float = 9.0, amplitude_deg: float = 2.4) -> float:
    """Кут нахилу коромисла (рад): повільне гойдання, сума двох синусоїд (без різких рухів)."""
    ph = 2 * math.pi * t_seconds / period
    return math.radians(amplitude_deg) * (0.8 * math.sin(ph) + 0.2 * math.sin(2.3 * ph + 1.1))


def scales_geometry(w: float, h: float, angle: float) -> dict:
    """Координати елементів терезів у прямокутнику w×h. Центр — верх стійки; ``angle`` — нахил коромисла."""
    cx = w / 2
    unit = min(w, h * 1.25)
    beam_half = unit * 0.30
    top_y = h * 0.20
    base_y = h * 0.93
    ca, sa = math.cos(angle), math.sin(angle)
    lx, ly = cx - beam_half * ca, top_y - beam_half * sa
    rx, ry = cx + beam_half * ca, top_y + beam_half * sa
    chain = unit * 0.34
    pan_r = unit * 0.15
    return {
        'post': (cx, top_y, cx, base_y), 'base': (cx - unit * 0.17, base_y, cx + unit * 0.17, base_y),
        'beam': (lx, ly, rx, ry), 'pivot': (cx, top_y), 'left': (lx, ly), 'right': (rx, ry),
        'left_pan': (lx, ly + chain, pan_r), 'right_pan': (rx, ry + chain, pan_r),
    }
