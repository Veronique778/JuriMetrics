"""Діаграми з реальних чисел (v20.3): назви осей, одиниці, n, дата побудови, перелік рішень за кліком
по категорії; експорт SVG/CSV/PNG і дослідницький HTML-звіт без важких залежностей.

Правила: діаграма будується ЛИШЕ з переданих даних (кількостей і часток, обчислених у рушії);
нічого не «домальовується»; ДЕМО-дані позначаються на самій діаграмі; якщо даних немає — показується
порожній стан, а не умовна картинка.
"""
from __future__ import annotations

import csv
import html
import json
import tkinter as tk
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .ui_kit import ACCENT, BORDER, CYAN, FONT, GREEN, INK, MUTED, ORANGE, PANEL, SURFACE

PALETTE = ['#7950D8', '#A78BFA', '#86D9B5', '#E8BC78', '#D4C5FF', '#F09AAB', '#6FB7D9', '#C79BE6']   # V24 Violet Flow


@dataclass
class Datum:
    label: str
    value: float                      # кількість (k)
    n: int = 0                        # знаменник для частки
    ci: tuple | None = None           # 95% ДІ частки
    case_ids: list = field(default_factory=list)
    key: str = ''

    @property
    def share(self) -> float | None:
        return self.value / self.n if self.n else None


@dataclass
class ChartSpec:
    title: str
    x_title: str
    y_title: str
    unit: str
    n: int
    data: list
    scope: str = ''
    generated_at: str = field(default_factory=lambda: datetime.now().strftime('%Y-%m-%d %H:%M'))
    demo: bool = False
    mode: str = 'share'               # share — горизонтальні смуги частки з ДІ; count — кількість
    notes: list = field(default_factory=list)

    def caption(self) -> str:
        bits = [f'n = {self.n}']
        if self.scope:
            bits.append(self.scope)
        bits.append(f'побудовано {self.generated_at}')
        if self.demo:
            bits.append('ДЕМО: синтетичні дані')
        return ' · '.join(bits)

    def to_dict(self) -> dict:
        d = asdict(self)
        for x in d['data']:
            x['share'] = round(x['value'] / x['n'], 4) if x['n'] else None
        return d


# ───────────────────────────── побудова специфікацій з даних рушія ─────────────────────────────
def from_stats_section(sec: dict, *, scope: str = '', demo: bool = False, title: str = '') -> ChartSpec | None:
    rows = [r for r in (sec or {}).get('rows', []) if 'share' in r]
    if not rows:
        return None
    data = [Datum(r['label'], r['k'], r['n'], (r.get('ci_low'), r.get('ci_high')) if r.get('ci_low') is not None else None,
                  [c.get('case_id') for c in r.get('cases', []) if c.get('case_id') is not None], r.get('key', r['label']))
            for r in rows]
    return ChartSpec(title=title or sec.get('title', 'Розподіл'), x_title='Частка рішень, % (лінія — 95% ДІ Вілсона)',
                     y_title='Категорія', unit='%', n=sec.get('n', rows[0]['n']), data=data, scope=scope, demo=demo)


def from_counts(title: str, counts: list[tuple[str, int]], *, x_title: str, y_title: str, unit: str = 'рішень',
                scope: str = '', demo: bool = False, case_ids: dict | None = None) -> ChartSpec:
    total = sum(v for _, v in counts)
    data = [Datum(str(k), v, total, None, list((case_ids or {}).get(k, [])), str(k)) for k, v in counts]
    return ChartSpec(title=title, x_title=x_title, y_title=y_title, unit=unit, n=total, data=data, scope=scope, demo=demo,
                     mode='count')


def from_outcomes(outcomes: list[dict], *, title: str, scope: str = '', demo: bool = False) -> ChartSpec | None:
    """outcomes: [{'label','k','n','ci_wilson':[lo,hi],'case_ids':[...]}] — з конструктора когорт."""
    if not outcomes:
        return None
    data = [Datum(o['label'], o['k'], o['n'], tuple(o.get('ci_wilson') or ()) or None, list(o.get('case_ids') or []),
                  o.get('group', '')) for o in outcomes]
    return ChartSpec(title=title, x_title='Частка рішень, % (лінія — 95% ДІ Вілсона)', y_title='Тип результату', unit='%',
                     n=outcomes[0]['n'], data=data, scope=scope, demo=demo)


# ───────────────────────────── відображення на Canvas ─────────────────────────────
class ChartCanvas(tk.Canvas):
    """Горизонтальна стовпчикова діаграма з осями, підписами, n і датою. Клік по смузі → on_pick(datum)."""

    def __init__(self, parent, *, height: int = 280, on_pick=None, bg: str = PANEL):
        super().__init__(parent, bg=bg, highlightthickness=0, height=height, cursor='arrow')
        self.spec: ChartSpec | None = None
        self.on_pick = on_pick
        self.empty_text = 'Діаграма з’явиться після обчислення (лише з реальних даних вибірки).'
        self._hits: list[tuple[float, float, Datum]] = []
        self.bind('<Configure>', lambda e: self.redraw())
        self.bind('<Button-1>', self._click)
        self.bind('<Motion>', self._motion)

    def set(self, spec: ChartSpec | None, *, empty_text: str = '') -> None:
        self.spec = spec
        if empty_text:
            self.empty_text = empty_text
        self.redraw()

    def redraw(self) -> None:
        try:
            self.delete('all')
            w = max(320, self.winfo_width())
            h = max(160, self.winfo_height())
        except tk.TclError:
            return
        self._hits = []
        s = self.spec
        if not s or not s.data:
            self.create_text(16, 24, anchor='w', fill=MUTED, font=(FONT, 10), text=self.empty_text, width=w - 30)
            return
        self.create_text(14, 14, anchor='w', fill=CYAN, font=(FONT + ' Semibold', 10), text=s.title)
        self.create_text(14, 32, anchor='w', fill=MUTED, font=(FONT, 8), text=s.caption(), width=w - 28)
        left = min(260, max(140, int(w * 0.32)))
        right = 110
        top = 66
        bottom = 50
        rows = s.data[:12]
        avail = h - top - bottom
        bh = max(12, min(26, avail / max(1, len(rows)) - 8))
        gap = max(4, min(10, (avail - bh * len(rows)) / max(1, len(rows))))
        span = max(60, w - left - right)
        if s.mode == 'share':
            vmax = 1.0
            ticks = [0, 0.25, 0.5, 0.75, 1.0]
        else:
            vmax = max((d.value for d in rows), default=1) or 1
            step = _nice_step(vmax)
            ticks = [i * step for i in range(int(vmax // step) + 2) if i * step <= vmax * 1.0001 or i == 0]
            vmax = max(ticks[-1], vmax)
        axis_y = top + len(rows) * (bh + gap)
        for t in ticks:
            x = left + span * (t / vmax if vmax else 0)
            self.create_line(x, top - 4, x, axis_y, fill=BORDER)
            self.create_text(x, axis_y + 10, text=(f'{t * 100:.0f}' if s.mode == 'share' else f'{t:g}'), fill=MUTED,
                             font=(FONT, 8))
        self.create_line(left, axis_y, left + span, axis_y, fill=MUTED)
        self.create_line(left, top - 4, left, axis_y, fill=MUTED)
        self.create_text(left + span / 2, axis_y + 26, text=s.x_title, fill=MUTED, font=(FONT, 8))
        self.create_text(12, top - 14, anchor='w', text=s.y_title, fill=MUTED, font=(FONT, 8))
        for i, d in enumerate(rows):
            y = top + i * (bh + gap)
            val = (d.share or 0.0) if s.mode == 'share' else d.value
            color = PALETTE[i % len(PALETTE)]
            self.create_text(left - 8, y + bh / 2, anchor='e', fill=INK, font=(FONT, 9),
                             text=_short(d.label, max(10, int((left - 16) / 6.6))))   # v22: підпис не виходить за межі
            x1 = left + span * (val / vmax if vmax else 0)
            self.create_rectangle(left, y, max(left + 2, x1), y + bh, fill=color, outline='')
            if s.mode == 'share' and d.ci and d.ci[0] is not None:
                xa, xb = left + span * d.ci[0], left + span * d.ci[1]
                self.create_line(xa, y + bh / 2, xb, y + bh / 2, fill='#ffffff', width=2)
                self.create_line(xa, y + 3, xa, y + bh - 3, fill='#ffffff')
                self.create_line(xb, y + 3, xb, y + bh - 3, fill='#ffffff')
            txt = f'{int(d.value)}/{d.n} ({(d.share or 0):.0%})' if s.mode == 'share' else f'{d.value:g} {s.unit}'
            self.create_text(left + span + 8, y + bh / 2, anchor='w', fill=GREEN, font=(FONT, 9), text=txt)
            self._hits.append((y, y + bh, d))
        if s.demo:
            self.create_text(w - 12, 14, anchor='e', fill=ORANGE, font=(FONT + ' Semibold', 9), text='ДЕМО')
        if self.on_pick:
            self.create_text(w - 12, top - 14, anchor='e', fill=MUTED, font=(FONT, 8), text='клік по смузі — перелік рішень')

    def _pick(self, y):
        for y0, y1, d in self._hits:
            if y0 - 3 <= y <= y1 + 3:
                return d
        return None

    def _click(self, e):
        d = self._pick(e.y)
        if d is not None and self.on_pick:
            self.on_pick(d)

    def _motion(self, e):
        try:
            self.configure(cursor='hand2' if self.on_pick and self._pick(e.y) is not None else 'arrow')
        except tk.TclError:
            pass


def _short(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n - 1] + '…'


def _nice_step(vmax: float) -> float:
    import math
    raw = vmax / 4 if vmax > 0 else 1
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


# ───────────────────────────── експорт ─────────────────────────────
def to_svg(s: ChartSpec, *, width: int = 900) -> str:
    rows = s.data[:20]
    left, right, top, bh, gap = 300, 140, 74, 22, 10
    h = top + len(rows) * (bh + gap) + 70
    span = width - left - right
    vmax = 1.0 if s.mode == 'share' else (max((d.value for d in rows), default=1) or 1)
    e = html.escape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}" '
           f'font-family="Segoe UI, Arial, sans-serif">',
           f'<rect width="{width}" height="{h}" fill="#ffffff"/>',
           f'<text x="16" y="26" font-size="16" font-weight="600" fill="#1d2a44">{e(s.title)}</text>',
           f'<text x="16" y="46" font-size="11" fill="#5b6780">{e(s.caption())}</text>',
           f'<text x="16" y="{top - 8}" font-size="11" fill="#5b6780">{e(s.y_title)}</text>']
    axis_y = top + len(rows) * (bh + gap)
    ticks = [0, 0.25, 0.5, 0.75, 1.0] if s.mode == 'share' else [vmax * i / 4 for i in range(5)]
    for t in ticks:
        x = left + span * (t / vmax)
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{axis_y}" stroke="#dde3ee"/>')
        lab = f'{t * 100:.0f}' if s.mode == 'share' else f'{t:.3g}'
        out.append(f'<text x="{x:.1f}" y="{axis_y + 16}" font-size="10" text-anchor="middle" fill="#5b6780">{lab}</text>')
    out.append(f'<line x1="{left}" y1="{axis_y}" x2="{left + span}" y2="{axis_y}" stroke="#5b6780"/>')
    out.append(f'<text x="{left + span / 2:.1f}" y="{axis_y + 36}" font-size="11" text-anchor="middle" fill="#5b6780">'
               f'{e(s.x_title)}</text>')
    for i, d in enumerate(rows):
        y = top + i * (bh + gap)
        val = (d.share or 0) if s.mode == 'share' else d.value
        x1 = left + span * (val / vmax)
        out.append(f'<text x="{left - 8}" y="{y + bh * 0.7:.1f}" font-size="11" text-anchor="end" fill="#1d2a44">'
                   f'{e(_short(d.label, 48))}</text>')
        out.append(f'<rect x="{left}" y="{y}" width="{max(2.0, x1 - left):.1f}" height="{bh}" fill="{PALETTE[i % len(PALETTE)]}"/>')
        if s.mode == 'share' and d.ci and d.ci[0] is not None:
            xa, xb = left + span * d.ci[0], left + span * d.ci[1]
            out.append(f'<line x1="{xa:.1f}" y1="{y + bh / 2}" x2="{xb:.1f}" y2="{y + bh / 2}" stroke="#1d2a44" stroke-width="2"/>')
        txt = f'{int(d.value)}/{d.n} ({(d.share or 0):.0%})' if s.mode == 'share' else f'{d.value:g} {s.unit}'
        out.append(f'<text x="{left + span + 8}" y="{y + bh * 0.7:.1f}" font-size="11" fill="#1d2a44">{e(txt)}</text>')
    if s.demo:
        out.append(f'<text x="{width - 16}" y="26" font-size="13" text-anchor="end" fill="#c27b00" font-weight="600">ДЕМО</text>')
    out.append('</svg>')
    return '\n'.join(out)


def to_csv(s: ChartSpec, path) -> None:
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['title', ("'" + s.title) if str(s.title)[:1] in ('=', '+', '-', '@') else s.title])
        w.writerow(['scope', s.scope])
        w.writerow(['n', s.n])
        w.writerow(['generated_at', s.generated_at])
        w.writerow(['demo', 'yes' if s.demo else 'no'])
        w.writerow([])
        w.writerow(['category', 'count', 'denominator', 'share', 'ci95_low', 'ci95_high', 'case_ids'])
        for d in s.data:
            from jurimetrics_ai.legal22.export import csv_safe     # фінальний аудит 2026-11-09 (D5)
            w.writerow([csv_safe(d.label), d.value, d.n, f'{d.share:.4f}' if d.share is not None else '',
                        f'{d.ci[0]:.4f}' if d.ci and d.ci[0] is not None else '', f'{d.ci[1]:.4f}' if d.ci and d.ci[1] is not None else '',
                        ' '.join(str(x) for x in d.case_ids)])


def _find_font(size: int):
    from PIL import ImageFont  # noqa: WPS433
    for name in ('segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf', 'C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None


def to_png(s: ChartSpec, path) -> tuple[bool, str]:
    """PNG через Pillow (якщо встановлено). Без Pillow — зберігається SVG поруч і повертається пояснення."""
    try:
        from PIL import Image, ImageDraw  # noqa: WPS433
    except ImportError:
        svg = Path(path).with_suffix('.svg')
        svg.write_text(to_svg(s), encoding='utf-8')
        return False, f'Для PNG потрібен необов’язковий пакет Pillow. Збережено SVG: {svg}'
    font, small, big = _find_font(13), _find_font(11), _find_font(17)
    if font is None:
        svg = Path(path).with_suffix('.svg')
        svg.write_text(to_svg(s), encoding='utf-8')
        return False, f'Не знайдено шрифту з кирилицею для PNG. Збережено SVG: {svg}'
    rows = s.data[:20]
    width, left, right, top, bh, gap = 1000, 330, 150, 86, 24, 10
    h = top + len(rows) * (bh + gap) + 80
    span = width - left - right
    img = Image.new('RGB', (width, h), 'white')
    dr = ImageDraw.Draw(img)
    dr.text((16, 12), s.title, fill='#1d2a44', font=big)
    dr.text((16, 40), s.caption(), fill='#5b6780', font=small)
    dr.text((16, top - 22), s.y_title, fill='#5b6780', font=small)
    vmax = 1.0 if s.mode == 'share' else (max((d.value for d in rows), default=1) or 1)
    axis_y = top + len(rows) * (bh + gap)
    for t in ([0, 0.25, 0.5, 0.75, 1.0] if s.mode == 'share' else [vmax * i / 4 for i in range(5)]):
        x = left + span * (t / vmax)
        dr.line([(x, top - 4), (x, axis_y)], fill='#dde3ee')
        lab = f'{t * 100:.0f}' if s.mode == 'share' else f'{t:.3g}'
        dr.text((x - 8, axis_y + 6), lab, fill='#5b6780', font=small)
    dr.line([(left, axis_y), (left + span, axis_y)], fill='#5b6780')
    dr.text((left + span / 2 - 160, axis_y + 28), s.x_title, fill='#5b6780', font=small)
    for i, d in enumerate(rows):
        y = top + i * (bh + gap)
        val = (d.share or 0) if s.mode == 'share' else d.value
        x1 = left + span * (val / vmax)
        lab = _short(d.label, 44)
        tw = dr.textlength(lab, font=font)
        dr.text((left - 8 - tw, y + 4), lab, fill='#1d2a44', font=font)
        dr.rectangle([left, y, max(left + 2, x1), y + bh], fill=PALETTE[i % len(PALETTE)])
        if s.mode == 'share' and d.ci and d.ci[0] is not None:
            dr.line([(left + span * d.ci[0], y + bh / 2), (left + span * d.ci[1], y + bh / 2)], fill='#1d2a44', width=2)
        txt = f'{int(d.value)}/{d.n} ({(d.share or 0):.0%})' if s.mode == 'share' else f'{d.value:g} {s.unit}'
        dr.text((left + span + 8, y + 4), txt, fill='#1d2a44', font=font)
    if s.demo:
        dr.text((width - 80, 12), 'ДЕМО', fill='#c27b00', font=big)
    img.save(path, 'PNG')
    return True, f'PNG збережено: {path}'


def export_chart(s: ChartSpec, path) -> str:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == '.svg':
        p.write_text(to_svg(s), encoding='utf-8')
        return f'SVG збережено: {p}'
    if ext == '.csv':
        to_csv(s, p)
        return f'CSV збережено: {p}'
    if ext == '.png':
        return to_png(s, p)[1]
    if ext == '.json':
        p.write_text(json.dumps(s.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
        return f'JSON збережено: {p}'
    raise ValueError('Підтримуються формати PNG, SVG, CSV, JSON.')


# ───────────────────────────── дослідницький звіт (HTML) ─────────────────────────────
_CSS = """body{font-family:'Segoe UI',Arial,sans-serif;max-width:1020px;margin:24px auto;color:#1d2a44;line-height:1.5;padding:0 16px}
h1{font-size:24px;margin-bottom:4px}h2{font-size:18px;margin-top:28px;border-bottom:1px solid #dde3ee;padding-bottom:4px}
.meta{color:#5b6780;font-size:13px}.warn{background:#fff4dd;border-left:4px solid #e0a400;padding:8px 12px;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{border:1px solid #dde3ee;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#f2f5fb}code,pre{background:#f6f8fc;padding:2px 4px;font-size:12px}pre{padding:10px;overflow:auto;white-space:pre-wrap}
.small{font-size:12px;color:#5b6780}svg{max-width:100%;height:auto}"""


def research_report_html(title: str, sections: list[dict], *, subtitle: str = '', reproducibility: dict | None = None) -> str:
    """sections: {'h': заголовок, 'text': абзац} | {'chart': ChartSpec} | {'table': {'cols': [...], 'rows': [[...]]}}
    | {'warn': [...]} | {'kv': {...}} | {'list': [...]}"""
    e = html.escape
    out = [f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>{e(title)}</title><style>{_CSS}</style></head><body>',
           f'<h1>{e(title)}</h1>', f'<div class="meta">{e(subtitle)} · JuriMetrics 21.0 · сформовано '
           f'{datetime.now().strftime("%Y-%m-%d %H:%M")}</div>']
    for s in sections:
        if 'h' in s:
            out.append(f'<h2>{e(s["h"])}</h2>')
        if 'text' in s:
            out.append(f'<p>{e(s["text"])}</p>')
        if 'warn' in s and s['warn']:
            out.append('<div class="warn">' + '<br>'.join(e(w) for w in s['warn']) + '</div>')
        if 'list' in s:
            out.append('<ul>' + ''.join(f'<li>{e(str(x))}</li>' for x in s['list']) + '</ul>')
        if 'kv' in s:
            out.append('<table>' + ''.join(f'<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>' for k, v in s['kv'].items()) + '</table>')
        if 'chart' in s and s['chart'] is not None:
            out.append(to_svg(s['chart']))
        if 'table' in s:
            t = s['table']
            out.append('<table><tr>' + ''.join(f'<th>{e(str(c))}</th>' for c in t['cols']) + '</tr>' +
                       ''.join('<tr>' + ''.join(f'<td>{e("" if v is None else str(v))}</td>' for v in row) + '</tr>' for row in t['rows'])
                       + '</table>')
    if reproducibility:
        out.append('<h2>Відтворюваність</h2><p class="small">Параметри, seed, відбиток даних і перелік ідентифікаторів рішень. '
                   'Повторне обчислення: «Юриметрія → Перевірити відтворюваність».</p>')
        out.append('<details><summary>JSON</summary><pre>' + e(json.dumps(reproducibility, ensure_ascii=False, indent=1)) +
                   '</pre></details>')
    out.append('<p class="small">Аналітична довідка, не юридична консультація. Розбіжності результатів у схожих справах — '
               'кандидати для експертної перевірки, а не докази незаконності чи корупції.</p></body></html>')
    return '\n'.join(out)


__all__ = ['ChartSpec', 'Datum', 'ChartCanvas', 'from_stats_section', 'from_counts', 'from_outcomes', 'to_svg', 'to_csv',
           'to_png', 'export_chart', 'research_report_html']
