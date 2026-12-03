"""JuriMetrics 23.0 — автоматичний науковий звіт (Markdown + HTML) за поточною базою.

Розділи: 1) основа даних і походження; 2) нормативна база; 3) аналітика метаданих (усі офіційні записи та за видами
судочинства); 4) повні тексти: результати й невизначеність (JUI з поясненням і чутливістю) — лише якщо є оброблені тексти;
5) оцінювання алгоритмів пошуку схожих рішень (якщо є розмітка); 6) кластери мотивувальних частин; 7) контрольні
тести методів; 8) методи; 9) обмеження. Кожне число береться з бази в момент створення звіту; синтетичні дані до звіту
не входять, якщо їх не ввімкнено явно (і тоді звіт має позначку «ДЕМО»).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from . import VERSION
from .lawbase import now

KIND_UK = {'admin_offence': 'Справи про адміністративні правопорушення', 'criminal': 'Кримінальне судочинство',
           'civil': 'Цивільне судочинство', 'commercial': 'Господарське судочинство', 'administrative': 'Адміністративне судочинство'}


def build(corpus, *, owner_id: int = 1, include_synthetic: bool = False, out_dir=None, sections=None) -> dict:
    from . import cluster, experiments, metastats, sources, uncertainty
    from .lawbase import coverage
    db = corpus.db
    include_synthetic = False
    levels = ('official_metadata',)
    md = [f'# Науковий звіт JuriMetrics {VERSION}', '', f'Створено: {now()}. Рівні даних у звіті: {", ".join(levels)}.']
    if include_synthetic:
        md.append('\n> **ДЕМО:** у звіт увімкнено СИНТЕТИЧНІ тестові дані — це не реальна судова практика.')
    c = sources.counters(corpus)
    md += ['', '## 1. Основа даних', '',
           '| Показник | Значення |', '|---|---:|']
    for k, lbl in sources.COUNTER_LABELS:
        if c.get(k) is not None:
            md.append(f'| {lbl} | {c[k]} |')
    md.append(f'| Синтетичні записи (не входять до розрахунків) | {c["synthetic"]} |')
    cov = coverage(db)
    md += ['', '## 2. Нормативна база', '',
           f'Актів з текстом: {cov["acts_with_text"]}; статей: {cov["articles"]}; положень (частин / пунктів): {cov["provisions"]}; '
           f'записів про зміни: {cov["amendments"]}; зв\'язків між нормами: {cov["relationships"]}. {cov.get("note", "")}']
    md += ['', '## 3. Аналітика офіційних метаданих', '']
    overall = metastats.analyze(db, levels=levels, min_court_n=30)
    md.append(overall.get('interpretation') or overall.get('status', ''))
    if overall.get('forms'):
        md += ['', '| Форма документа | n | частка | 95% ДІ |', '|---|---:|---:|---|']
        md += [f'| {f["form"]} | {f["n"]} | {f["share"]:.1%} | {f["ci95"][0]:.1%}–{f["ci95"][1]:.1%} |' for f in overall['forms'][:8]]
    per_kind = {}
    for kind, title in KIND_UK.items():
        r = metastats.analyze(db, categories=[kind], levels=levels, min_court_n=30)
        if r['n']:
            per_kind[kind] = r
            md += ['', f'### {title}', '', r.get('interpretation', '')]
            for a in r.get('anomalies', [])[:5]:
                md.append(f'- {a["court"]}: {a["what"]} = {a["value"]} (решта — {a["rest"]}; n={a["n"]}; p(Холм)={a["p_holm"]}) — {a["label"]}')
    md += ['', '> ' + metastats.CAVEAT]
    md += ['', '## 4. Повні тексти: результати й невизначеність', '']
    jui_block = None
    if c['processed_texts'] or include_synthetic:
        from jurimetrics_ai.legal22.jui import analyze as jui_analyze
        from jurimetrics_ai.legal22.search import Filters
        f = Filters(owner_id=owner_id, levels=list(levels), include_synthetic=include_synthetic, text_only=True)
        try:
            j = jui_analyze(db, filters=f, min_court_n=10)
            jui_block = uncertainty.explain(j)
            md.append(f'JUI = {jui_block["value"]} ({jui_block["band"]}); формула: {jui_block["formula"]}.')
            for k, v in jui_block['variables'].items():
                md.append(f'- {k}: {v["label"]} = {v["value"]}')
            if jui_block['missing_components']:
                md.append('- не обчислено: ' + '; '.join(jui_block['missing_components']))
            if jui_block.get('sensitivity'):
                s = jui_block['sensitivity']
                md.append(f'- чутливість до ваг: діапазон {s["range"]}; {s["conclusion"]}')
            md.append(f'- статус: {jui_block["status"]}')
        except Exception as exc:  # noqa: BLE001
            md.append(f'Розрахунок JUI не виконано: {exc}')
    else:
        md.append('Оброблених повних текстів немає — результати справ, факти й невизначеність результатів не оцінюються. '
                  'Імпортуйте повні тексти (сторінка «Повні тексти»).')
    md += ['', '## 5. Оцінювання алгоритмів пошуку схожих рішень', '']
    ev = experiments.evaluate(corpus, owner_id)
    md.append(experiments.report_text(ev).replace('\n', '  \n'))
    md += ['', '## 6. Кластери мотивувальних частин', '']
    cl = cluster.run(db) if c['processed_texts'] or include_synthetic else {'status': 'оброблених текстів немає'}
    if cl.get('clusters'):
        md.append(f'k = {cl["k"]}, силует = {cl["silhouette"]} ({cl["method"]}). {cl["note"]}.')
        md += [f'- кластер {x["cluster"]} (n={x["n"]}): {", ".join(x["top_terms"][:8])}; види: {x["categories"]}' for x in cl['clusters']]
    else:
        md.append(cl.get('status', ''))
    md += ['', '## 7. Тестування методів', '',
           'Штучні контрольні розподіли не включаються до наукового звіту про реальний корпус.']
    md += ['', '## 8. Методи', '',
           '- Нормативна база: офіційні тексти ВР (data.rada.gov.ua, CC BY 4.0), структура «акт → стаття → частина → пункт», редакції за SHA-256.',
           '- Посилання на норми: універсальний парсер (скорочення, назви кодексів і законів, діапазони статей, «цього Кодексу»).',
           '- Метадані: форми документів (ДІ Вілсона), тривалість (медіана, IQR, бутстреп-ДІ), χ² однорідності, V Крамера, '
           'нормована ентропія, дивергенція Єнсена — Шеннона, аномалії — z-тест часток і тест медіан Муда з поправкою Холма.',
           '- Схожість: BM25, TF-IDF, JM-S (v22), логістична регресія; крос-валідація з поділом за запитами.',
           '- Невизначеність: JUI = середнє {H_MM, Ṽ, C}; чутливість до ваг; криві малих вибірок; перестановочний тест.']
    md += ['', '## 9. Обмеження', '',
           '- Метадані ЄДРСР не містять результату справи; форма документа ≠ результат.',
           '- Автоматичне визначення фактів і результатів потребує вибіркової експертної перевірки перед науковими висновками.',
           '- Статистична аномалія не є доказом порушення; можливі пояснення — склад справ, спеціалізація, інстанція, якість даних.',
           '- Нормативна база — знімок чинних редакцій; застосовність редакції на дату рішення позначається явно (exact / unknown).']
    text = '\n'.join(md)
    out = Path(out_dir or (Path(corpus.profile_dir) / 'reports'))
    out.mkdir(parents=True, exist_ok=True)
    stamp = now().replace(':', '').replace('-', '')[:15]
    p_md = out / f'JuriMetrics_naukovyi_zvit_{stamp}.md'
    p_md.write_text(text, encoding='utf-8')
    p_html = out / f'JuriMetrics_naukovyi_zvit_{stamp}.html'
    p_html.write_text(to_html(text), encoding='utf-8')
    data = {'counters': c, 'coverage': cov, 'metadata_overall': overall, 'metadata_by_kind': per_kind, 'jui': jui_block,
            'evaluation': ev, 'clusters': cl}
    p_json = out / f'JuriMetrics_naukovyi_zvit_{stamp}.json'
    p_json.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return {'markdown': str(p_md), 'html': str(p_html), 'json': str(p_json), 'text': text}


def to_html(md: str) -> str:
    """Мінімальне перетворення Markdown → HTML (заголовки, таблиці, списки, цитати, жирний)."""
    import re
    out, in_table, in_list = [], False, False
    for line in md.split('\n'):
        esc = html.escape(line)
        esc = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', esc)
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-{3,}:?', c) for c in cells):
                continue
            if not in_table:
                out.append('<table>')
                in_table = True
                out.append('<tr>' + ''.join(f'<th>{html.escape(c)}</th>' for c in cells) + '</tr>')
            else:
                out.append('<tr>' + ''.join(f'<td>{html.escape(c)}</td>' for c in cells) + '</tr>')
            continue
        if in_table:
            out.append('</table>')
            in_table = False
        if line.startswith('- '):
            if not in_list:
                out.append('<ul>')
                in_list = True
            out.append(f'<li>{esc[2:]}</li>')
            continue
        if in_list:
            out.append('</ul>')
            in_list = False
        if line.startswith('### '):
            out.append(f'<h3>{esc[4:]}</h3>')
        elif line.startswith('## '):
            out.append(f'<h2>{esc[3:]}</h2>')
        elif line.startswith('# '):
            out.append(f'<h1>{esc[2:]}</h1>')
        elif line.startswith('&gt; '):
            out.append(f'<blockquote>{esc[5:]}</blockquote>')
        elif line.strip():
            out.append(f'<p>{esc}</p>')
    if in_table:
        out.append('</table>')
    if in_list:
        out.append('</ul>')
    css = ('body{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1d2430;line-height:1.5}'
           'table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9d1dc;padding:4px 8px}th{background:#eef2f7}'
           'blockquote{border-left:4px solid #e0a43b;margin:8px 0;padding:4px 12px;background:#fff8ec}')
    return f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>Науковий звіт JuriMetrics</title><style>{css}</style>' \
           f'</head><body>{"".join(out)}</body></html>'
