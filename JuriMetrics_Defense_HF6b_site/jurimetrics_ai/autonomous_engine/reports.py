"""Збереження відповіді AI у звіт: HTML (з графіками SVG), Markdown, CSV, JSON; DOCX/PDF — якщо встановлено
python-docx / reportlab. Кожен графік містить n і перелік джерел; ДЕМО позначається водяним знаком.
"""
from __future__ import annotations

import csv
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path

_SAFE_URL = re.compile(r'^https?://[A-Za-z0-9.-]+(?::\d+)?(?:/[^\s"<>]*)?$')


def _e(x) -> str:
    return html.escape(str(x if x is not None else ''))


def _link(url: str, label: str = '') -> str:
    if url and _SAFE_URL.match(url):
        return f'<a href="{_e(url)}" target="_blank" rel="noopener noreferrer">{_e(label or url)}</a>'
    return _e(label) if label else '<i>посилання відсутнє</i>'


def _ci(r: dict) -> str:
    if 'ci_low' not in r:
        return ''
    return f"{r['ci_low']:.0%}–{r['ci_high']:.0%}"


def svg_bar(labels: list[str], values: list[float], *, n: int, title: str = '', pct: bool = False, ci=None, width: int = 640) -> str:
    if not values:
        return ''
    bar_h, gap, left = 22, 8, 230
    height = len(values) * (bar_h + gap) + 50
    vmax = max(max(values), 1e-9) if not pct else 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{_e(title)}">',
             f'<text x="0" y="16" font-size="13" font-weight="600">{_e(title)} (n={n})</text>']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 30 + i * (bar_h + gap)
        w = int((width - left - 80) * (v / vmax)) if vmax else 0
        parts.append(f'<text x="0" y="{y + 15}" font-size="12">{_e(str(lab)[:34])}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{max(1, w)}" height="{bar_h}" fill="#3b6ea8"/>')
        txt = f'{v:.0%}' if pct else (f'{v:g}')
        if ci and i < len(ci) and ci[i]:
            lo, hi = ci[i]
            x1 = left + int((width - left - 80) * lo / (1.0 if pct else vmax)) if pct else None
            if pct:
                x2 = left + int((width - left - 80) * hi)
                parts.append(f'<line x1="{x1}" y1="{y + bar_h // 2}" x2="{x2}" y2="{y + bar_h // 2}" stroke="#111" stroke-width="2"/>')
                txt += f' (ДІ {lo:.0%}–{hi:.0%})'
        parts.append(f'<text x="{left + max(1, w) + 6}" y="{y + 15}" font-size="12">{_e(txt)}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def response_to_html(resp: dict, *, title: str = 'Звіт JuriMetrics — автономний юридичний AI') -> str:
    demo = resp.get('mode') == 'demo'
    css = ('body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d1d1f;line-height:1.45}'
           'h1{font-size:22px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ccc;padding-bottom:4px}'
           'table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #bbb;padding:5px;vertical-align:top}'
           'th{background:#eef2f7}.warn{background:#fff4e5;border-left:4px solid #e69500;padding:8px;margin:8px 0}'
           '.demo{position:fixed;top:40%;left:10%;font-size:90px;color:rgba(200,0,0,.12);transform:rotate(-25deg);pointer-events:none}'
           '.q{color:#444;font-style:italic;margin-left:18px}.small{font-size:12px;color:#555}')
    h = [f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>{_e(title)}</title><style>{css}</style></head><body>']
    if demo:
        h.append('<div class="demo">ДЕМО</div>')
    h.append(f'<h1>{_e(title)}</h1><p class="small">Сформовано: {_e(datetime.now().strftime("%d.%m.%Y %H:%M"))}. '
             f'Режим: {"ДЕМО (синтетичні приклади)" if demo else "реальна локальна база"}. Версія рушія: {_e(resp.get("engine_version", ""))}. '
             'Усі обчислення локальні; зовнішні AI-сервіси не використовувались. Це аналітична довідка, не юридична консультація.</p>')
    h.append(f'<h2>Запит</h2><p>{_e(resp.get("prompt", ""))}</p>')
    for w in resp.get('warnings', []):
        h.append(f'<div class="warn">{_e(w)}</div>')
    h.append('<h2>Що зрозумів AI</h2><ul>' + ''.join(f'<li>{_e(x)}</li>' for x in resp.get('understood', [])) + '</ul>')
    if resp.get('questions'):
        h.append('<h2>Уточнювальні питання</h2><ul>' + ''.join(f'<li>{_e(x)}</li>' for x in resp['questions']) + '</ul>')
    lk = resp.get('lookup')
    if lk:
        h.append('<h2>Пошук за номером / ID</h2><ul>')
        for f in lk.get('found', []):
            h.append(f'<li>{_e(f["title"])} — {_e(f.get("court"))}, {_e(f.get("date"))}; {_e(f.get("outcome"))}; {_link(f.get("url", ""), "першоджерело")}</li>')
        if lk.get('message'):
            h.append(f'<li>{_e(lk["message"])}</li>')
        h.append('</ul>')
    s = resp.get('search')
    if s:
        h.append(f'<h2>Знайдені справи ({len(s["hits"])})</h2><p class="small">Корпус: {_e(s["corpus_label"])}, записів: {s["corpus_size"]}, '
                 f'кандидатів: {s["candidates"]}. Семантичний канал: {"так" if s["semantic_used"] else "ні"}. '
                 f'Навчена модель: {_e(s["ranker_used"] or "не використано")}.</p>')
        h.append('<table><tr><th>#</th><th>Справа</th><th>Схожість</th><th>Пояснення</th><th>Джерело</th></tr>')
        for hit in s['hits']:
            ch = ', '.join(f'{k}: {v:.2f}' for k, v in hit['channels'].items())
            h.append(f'<tr><td>{hit["rank"]}</td><td>{_e(hit["title"])}</td><td>{hit["score"]:.2f}<br><span class="small">{_e(ch)}</span></td>'
                     f'<td>{"<br>".join(_e(x) for x in hit["explanation"])}</td><td>{_link(hit["row"].get("source_url", ""), "відкрити")}</td></tr>')
        h.append('</table>')
        if s.get('excluded'):
            h.append('<p class="small">Відкинуто як юридично непорівнянні: ' + '; '.join(
                f'{_e(x["title"])} — {_e(", ".join(x["incompatibility"]))}' for x in s['excluded'][:15]) + '</p>')
        for n in s.get('notes', []):
            h.append(f'<p class="small">{_e(n)}</p>')
    t = resp.get('comparison_table')
    if t:
        h.append('<h2>Порівняння за 12 критеріями (ваша справа ↔ знайдені)</h2><table><tr><th>Критерій</th>' +
                 ''.join(f'<th>{_e(c["title"])}<br><span class="small">{_e(c["level"])} ({c["similarity"]:.2f}); {_e(c["comparability"])}</span></th>'
                         for c in t['columns']) + '</tr>')
        for row in t['rows']:
            h.append(f'<tr><td><b>{_e(row["title"])}</b></td>' + ''.join(
                f'<td>{_e(cell["case"])}<br><span class="small">[{_e(cell["verdict"])}] {"; ".join(_e(d) for d in cell["details"][:3])}</span></td>'
                for cell in row['cells']) + '</tr>')
        h.append('</table>')
    pairs = [c for c in resp.get('comparisons', []) if c.get('a_key') != 'query']
    for c in pairs:
        h.append(f'<h2>{_e(c["a"])} ↔ {_e(c["b"])}</h2><p>Схожість: {_e(c["level"])} ({c["similarity"]:.2f}); {_e(c["comparability"])}. {_e(c["outcome_difference"])}</p>')
        h.append('<table><tr><th>Критерій</th><th>А</th><th>Б</th><th>Висновок</th></tr>' + ''.join(
            f'<tr><td>{_e(cr["title"])}</td><td>{_e(cr["a"])}</td><td>{_e(cr["b"])}</td><td>{_e(cr["verdict"])}<br><span class="small">'
            f'{"; ".join(_e(d) for d in cr["details"][:4])}</span></td></tr>' for cr in c['criteria']) + '</table>')
        for cv in c.get('caveats', []):
            h.append(f'<p class="small">{_e(cv)}</p>')
    if resp.get('arguments'):
        h.append('<h2>Аргументи захисту у знайдених справах (описово)</h2><table><tr><th>Аргумент</th><th>Суд погодився</th><th>Відхилив</th><th>Не визначено</th></tr>')
        for a in resp['arguments']:
            h.append(f'<tr><td>{_e(a["label"])}</td><td>{len(a["accepted"])}<br><span class="small">{_e("; ".join(a["accepted"][:4]))}</span></td>'
                     f'<td>{len(a["rejected"])}</td><td>{len(a["unclear"])}</td></tr>')
        h.append('</table>')
    if resp.get('claims'):
        h.append('<h2>Твердження з посиланнями на рішення</h2><ol>')
        for c in resp['claims']:
            refs = '; '.join(_link(x.get('url', ''), x['ref']) for x in c['citations'])
            h.append(f'<li>{_e(c["text"])} <span class="small">[{refs}]</span><div class="q">«{_e(c["citations"][0]["quote"])}»</div>'
                     + (f'<div class="small">{_e(c["caveat"])}</div>' if c.get('caveat') else '') + '</li>')
        h.append('</ol>')
    st = resp.get('stats')
    if st:
        h.append(f'<h2>Юриметрія</h2><p class="small">{_e(st["scope"])}; n={st["n"]}; статус даних: {_e(json.dumps(st["data_status"], ensure_ascii=False))}</p>')
        for w in st.get('warnings', []):
            h.append(f'<div class="warn">{_e(w)}</div>')
        for sec in st['sections']:
            if sec.get('chart') and sec['chart'].get('type') == 'bar' and sec['key'] == 'outcomes':
                h.append(svg_bar(sec['chart']['labels'], [r['share'] for r in sec['rows']], n=sec['n'], title=sec['title'], pct=True,
                                 ci=[(r['ci_low'], r['ci_high']) for r in sec['rows']]))
            h.append(f'<h3>{_e(sec["title"])} (n={sec["n"]})</h3><table><tr><th>Показник</th><th>k</th><th>n</th><th>Частка</th><th>95% ДІ</th><th>Інше</th></tr>')
            for r in sec['rows'][:40]:
                extra = {k: v for k, v in r.items() if k not in ('label', 'k', 'n', 'share', 'ci_low', 'ci_high', 'display', 'insufficient')}
                h.append(f'<tr><td>{_e(r.get("label"))}</td><td>{_e(r.get("k", ""))}</td><td>{_e(r.get("n", ""))}</td>'
                         f'<td>{("Недостатньо даних" if (r.get("insufficient") or not r.get("n")) else str(round(r["share"] * 100)) + "%") if "share" in r else ""}</td>'
                         f'<td>{_ci(r)}</td>'
                         f'<td class="small">{_e(json.dumps(extra, ensure_ascii=False)[:300]) if extra else ""}</td></tr>')
            h.append('</table>')
            for n in sec.get('notes', []):
                h.append(f'<p class="small">{_e(n)}</p>')
            if sec.get('sources'):
                h.append('<p class="small">Джерела (' + str(sec.get('sources_total', len(sec['sources']))) + '): ' + ', '.join(
                    _link(x.get('url', ''), x.get('case_number') or f'#{x.get("case_id")}') for x in sec['sources'][:60]) + '</p>')
    if resp.get('hit_stats'):
        hs = resp['hit_stats']
        h.append(f'<p>Частка «{_e(", ".join(hs["labels"]))}» серед знайдених: {hs["k"]} з {hs["n"]} (95% ДІ {hs["ci"][0]:.0%}–{hs["ci"][1]:.0%}).</p>')
    if resp.get('limitations'):
        h.append('<h2>Обмеження</h2><ul>' + ''.join(f'<li>{_e(x)}</li>' for x in resp['limitations']) + '</ul>')
    h.append('</body></html>')
    return ''.join(h)


def response_to_markdown(resp: dict) -> str:
    return '# Звіт JuriMetrics — автономний юридичний AI\n\n' + f'**Запит:** {resp.get("prompt", "")}\n\n```\n{resp.get("text", "")}\n```\n'


def hits_to_csv(resp: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=';')
    w.writerow(['rank', 'case_number', 'court', 'date', 'score', 'lexical', 'semantic', 'concepts', 'norm', 'outcome', 'verification', 'url'])
    for hit in (resp.get('search') or {}).get('hits', []):
        r = hit['row']
        ch = hit['channels']
        from jurimetrics_ai.legal22.export import csv_safe     # фінальний аудит 2026-11-09 (D5)
        w.writerow([csv_safe(x) for x in (
                    hit['rank'], r.get('case_number'), r.get('court'), r.get('decision_date'), f'{hit["score"]:.4f}',
                    f'{ch.get("lexical", 0):.3f}', f'{ch.get("semantic", 0):.3f}', f'{ch.get("concepts", 0):.3f}', f'{ch.get("norm", 0):.3f}',
                    (hit.get('outcome') or {}).get('label', ''), r.get('verification'), r.get('source_url'))])
    return buf.getvalue()


def export(resp: dict, path: str | Path) -> Path:
    path = Path(path)
    ext = path.suffix.casefold()
    if ext in ('.html', '.htm'):
        path.write_text(response_to_html(resp), encoding='utf-8')
    elif ext == '.md':
        path.write_text(response_to_markdown(resp), encoding='utf-8')
    elif ext == '.csv':
        path.write_text('\ufeff' + hits_to_csv(resp), encoding='utf-8')
    elif ext == '.json':
        path.write_text(json.dumps(resp, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    elif ext == '.txt':
        path.write_text(resp.get('text', ''), encoding='utf-8')
    elif ext == '.docx':
        _docx(resp, path)
    elif ext == '.pdf':
        _pdf(resp, path)
    else:
        raise ValueError('Підтримувані формати: .html .md .csv .json .txt (а також .docx/.pdf за наявності бібліотек).')
    return path


def _docx(resp: dict, path: Path) -> None:
    try:
        import docx  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ValueError('Для DOCX потрібен пакет python-docx. Збережіть звіт як HTML і відкрийте у Word.') from exc
    d = docx.Document()
    d.add_heading('Звіт JuriMetrics — автономний юридичний AI', 1)
    if resp.get('mode') == 'demo':
        d.add_paragraph('ДЕМО-РЕЖИМ: синтетичні приклади, не реальні рішення.')
    for line in (resp.get('text') or '').splitlines():
        if line.startswith('■ '):
            d.add_heading(line[2:], 2)
        else:
            d.add_paragraph(line)
    d.save(str(path))


def _pdf(resp: dict, path: Path) -> None:
    try:
        from reportlab.lib.pagesizes import A4  # type: ignore
        from reportlab.pdfbase import pdfmetrics  # type: ignore
        from reportlab.pdfbase.ttfonts import TTFont  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ValueError('Для PDF потрібен пакет reportlab. Збережіть звіт як HTML і надрукуйте у PDF з браузера.') from exc
    font = None
    for cand in (r'C:\Windows\Fonts\arial.ttf', r'C:\Windows\Fonts\segoeui.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                 '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        if Path(cand).is_file():
            pdfmetrics.registerFont(TTFont('JMFont', cand))
            font = 'JMFont'
            break
    if not font:
        raise ValueError('Не знайдено шрифт з кирилицею (Arial/DejaVu). Збережіть звіт як HTML.')
    c = canvas.Canvas(str(path), pagesize=A4)
    w, hgt = A4
    y = hgt - 40
    c.setFont(font, 10)
    for raw in (resp.get('text') or '').splitlines():
        line = raw
        while line:
            chunk, line = line[:105], line[105:]
            if y < 40:
                c.showPage()
                c.setFont(font, 10)
                y = hgt - 40
            c.drawString(36, y, chunk)
            y -= 13
    c.save()
