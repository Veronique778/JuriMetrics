"""Research Report Generator (v21.0): науковий звіт ЛИШЕ з фактично обчислених показників збереженого експерименту.

Розділи: тема · дослідницьке питання · гіпотеза · характеристики корпусу · критерії вибірки · методологія ·
формули · статистичні результати · візуалізації · інтерпретація · обмеження · перелік рішень · параметри відтворення.
Текст розділів «інтерпретація», «питання», «гіпотеза» користувач може відредагувати перед експортом — редагування
зберігається окремо від автоматично згенерованого (нова версія звіту), обчислені числа не редагуються.
Експорт: JSON, CSV, HTML (з SVG-діаграмами), Markdown — завжди; DOCX (python-docx), XLSX (openpyxl), PDF (reportlab) —
якщо ці необов'язкові бібліотеки встановлено."""
from __future__ import annotations

import csv
import html
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from jurimetrics_ai.autonomous_engine.reports import svg_bar

from .uncertainty import INTERPRETATION_LIMITS

RG_VERSION = 'rg-21.0.1'
EDITABLE = ('topic', 'question', 'hypothesis', 'interpretation_note', 'limitations_note')
FORMULAS = {
    'uncertainty': ['H(Y) = −Σ_y p(y)·log₂ p(y)', 'H(Y|X) = Σ_x p(x)·H(Y|X=x), лише страти з n_x ≥ m',
                    'I(Y;X) = H(Y) − H(Y|X)', 'Ĥ_MM = Ĥ + (K̂ − 1)/(2·n·ln 2) (поправка Міллера–Медоу)',
                    'Інтервал Вілсона для частки; 95 % перцентильний бутстреп-інтервал H(Y|X) (перевибірка в стратах)'],
    'hypothesis_groups': ['T = Σ_страти G², G² = 2·Σ O·ln(O/E)', 'p = (1 + #{T* ≥ T}) / (B + 1), мітки груп переставляються в межах страт',
                          'I(Y;G|X) = T / (2·N·ln 2) біт', 'Пряма стандартизація: r_g = Σ_x w_x·p̂_{g,x}, w_x = n_x / Σ n_x',
                          '95 % ДІ: r̃_g ± 1.96·√(Σ_x w_x²·p̃(1 − p̃)/(n_{g,x} + 4)), p̃ = (k + 2)/(n + 4) (Агресті–Коул)',
                          'Повна варіація розподілу фактора між групами: TV = ½·Σ|p_a − p_b| (індикатор змішування, поріг 0.2)'],
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


class ReportGenerator:
    def __init__(self, platform):
        self.p = platform
        self.storage = platform.engine.storage

    def build(self, experiment_id: int, *, user_id: int | None = None) -> dict:
        self.p.lab._require_owner('rx_experiments', experiment_id, user_id)
        lab = self.p.lab
        e = lab.experiment(experiment_id)
        res = e['result']
        coh = lab.cohort(e['cohort_id'])
        proj = lab.project(e['project_id']) if e.get('project_id') else {}
        rows = self.storage.get_cases(coh['case_ids'], with_text=False)
        cases = [rows[i] for i in coh['case_ids'] if i in rows]
        ver = Counter(r.get('verification') or 'unverified' for r in cases)
        dates = sorted(r.get('decision_date') for r in cases if r.get('decision_date'))
        corpus = {'cohort_n': len(cases), 'corpus_total': self.storage.count_cases(include_demo=True),
                  'demo_in_cohort': sum(1 for r in cases if r.get('is_demo')), 'verification': dict(ver),
                  'courts': len({r.get('court') for r in cases}), 'period': [dates[0], dates[-1]] if dates else None,
                  'outcomes': dict(Counter(r.get('outcome_group') or 'unknown' for r in cases))}
        report = {
            'version': RG_VERSION, 'created_at': now(), 'experiment_id': experiment_id, 'kind': e['kind'],
            'topic': proj.get('title') or coh['name'], 'question': proj.get('question', ''), 'hypothesis': proj.get('hypothesis', ''),
            'corpus': corpus,
            'sample_criteria': {'spec': coh['spec'], 'flow': coh.get('flow', []), 'excluded': coh.get('excluded', {}),
                                'warnings': coh.get('warnings', [])},
            'methodology': res.get('method_notes') or [
                'Три аспекти невизначеності обчислюються окремо (A — неоднорідність результатів у зіставних стратах, '
                'B — неповнота даних, C — нестабільність через обсяг вибірки) і не зводяться в один індекс.'],
            'formulas': FORMULAS.get(e['kind'], []),
            'results': _results(res),
            'figures': _figures(res),
            'interpretation': list(res.get('explanation') or []),
            'limitations': list(INTERPRETATION_LIMITS) + list(coh.get('warnings', [])) + list(res.get('warnings', [])),
            'decisions': [{'id': r['id'], 'case_number': r.get('case_number', ''), 'court': r.get('court', ''),
                           'date': r.get('decision_date', ''), 'outcome': r.get('outcome_group', ''),
                           'verification': r.get('verification', ''), 'is_demo': bool(r.get('is_demo')),
                           'source_url': r.get('source_url', '')} for r in cases],
            'reproducibility': {'experiment_id': experiment_id, 'cohort_id': e['cohort_id'], 'kind': e['kind'],
                                'params': e['params'], 'seed': e['seed'], 'algo_version': e['algo_version'],
                                'data_hash': e['data_hash'], 'result_hash': e['result_hash'], 'created_at': e['created_at']},
        }
        if corpus['demo_in_cohort']:
            report['limitations'].insert(0, 'УВАГА: когорта містить ДЕМО (синтетичні) записи — звіт не описує реальну практику.')
        return report

    # --- версії та редагування ---
    def save(self, report: dict, *, edits: dict | None = None, user_id: int = 0) -> int:
        edits = {k: v for k, v in (edits or {}).items() if k in EDITABLE}
        exp = report['experiment_id']
        self.p.lab._require_owner('rx_experiments', exp, user_id)
        r = self.storage.read().execute('SELECT MAX(version) FROM rx_reports WHERE experiment_id=?', (exp,)).fetchone()
        ver = (r[0] or 0) + 1
        with self.storage.tx() as db:
            return db.execute('INSERT INTO rx_reports(project_id,experiment_id,user_id,version,title,report_json,edited_json,created_at) '
                              'VALUES(?,?,?,?,?,?,?,?)', (None, exp, user_id, ver, report['topic'][:200],
                                                          json.dumps(report, ensure_ascii=False, default=str),
                                                          json.dumps(edits, ensure_ascii=False), now())).lastrowid

    def versions(self, experiment_id: int, *, user_id: int | None = None) -> list[dict]:
        self.p.lab._require_owner('rx_experiments', experiment_id, user_id)
        return [dict(r) for r in self.storage.read().execute(
            'SELECT id,version,title,created_at FROM rx_reports WHERE experiment_id=? ORDER BY version', (experiment_id,))]

    def load(self, report_id: int, *, user_id: int | None = None) -> dict:
        if user_id is not None:
            row = self.storage.read().execute('SELECT user_id FROM rx_reports WHERE id=?', (report_id,)).fetchone()
            if row is None:
                raise KeyError(report_id)
            if int(row[0]) != int(user_id):
                raise PermissionError('Звіт належить іншому користувачу.')
        r = self.storage.read().execute('SELECT * FROM rx_reports WHERE id=?', (report_id,)).fetchone()
        if r is None:
            raise KeyError(report_id)
        rep = json.loads(r['report_json'])
        rep['_edits'] = json.loads(r['edited_json'] or '{}')
        rep['_version'] = r['version']
        return rep

    @staticmethod
    def effective(report: dict) -> dict:
        """Звіт з людськими редагуваннями текстових полів (обчислені результати — без змін)."""
        out = dict(report)
        ed = report.get('_edits') or {}
        for k in ('topic', 'question', 'hypothesis'):
            if ed.get(k):
                out[k] = ed[k]
        if ed.get('interpretation_note'):
            out['interpretation'] = list(report['interpretation']) + ['Коментар дослідника: ' + ed['interpretation_note']]
        if ed.get('limitations_note'):
            out['limitations'] = list(report['limitations']) + ['Коментар дослідника: ' + ed['limitations_note']]
        return out

    # --- експорт ---
    def export(self, report: dict, path: str | Path) -> Path:
        rep = self.effective(report)
        path = Path(path)
        ext = path.suffix.casefold()
        if ext == '.json':
            path.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        elif ext == '.csv':
            path.write_text(_csv(rep), encoding='utf-8-sig')
        elif ext in ('.html', '.htm'):
            path.write_text(to_html(rep), encoding='utf-8')
        elif ext == '.md':
            path.write_text(to_markdown(rep), encoding='utf-8')
        elif ext == '.docx':
            _docx(rep, path)
        elif ext == '.xlsx':
            _xlsx(rep, path)
        elif ext == '.pdf':
            from jurimetrics_ai.autonomous_engine.reports import _pdf  # noqa: PLC2701 — спільний PDF-рендер з кирилицею
            _pdf({'text': to_markdown(rep)}, path)
        else:
            raise ValueError('Формати: .json .csv .html .md (завжди), .docx .xlsx .pdf (за наявності бібліотек).')
        return path


def _results(res: dict) -> dict:
    if res.get('kind') == 'uncertainty':
        A, B, C = res['A_heterogeneity'], res['B_incompleteness'], res['C_instability']
        return {'A': {k: A.get(k) for k in ('N', 'N_covered', 'coverage', 'H_Y_covered', 'H_Y_given_X', 'H_Y_given_X_mm', 'I_Y_X',
                                            'K', 'H_max', 'strata_used', 'strata_total', 'min_n')},
                'strata': [{k: s.get(k) for k in ('label', 'n', 'counts', 'H', 'H_mm', 'used')} for s in A['strata']],
                'B': {k: B.get(k) for k in ('n', 'u_out', 'u_out_ci95', 'unknown_outcomes', 'u_text', 'u_feat')},
                'C': {k: C.get(k) for k in ('B', 'seed', 'ci95', 'width', 'se', 'unstable', 'flags')},
                'sensitivity': res.get('sensitivity'), 'meaningful': res.get('meaningful'),
                'meaningful_reasons': res.get('meaningful_reasons')}
    if res.get('kind') == 'hypothesis_groups':
        return {'test': res['test'], 'standardized_rates': res['standardized_rates'], 'distributions': res['distributions'],
                'confounders': [{k: c[k] for k in ('factor', 'max_total_variation', 'flag')} for c in res['confounders']],
                'adequacy': res['adequacy'], 'positive': res['positive_label'], 'group_by': res['group_by'],
                'features': res.get('feature_labels')}
    return {}


def _figures(res: dict) -> list[dict]:
    figs = []
    if res.get('kind') == 'hypothesis_groups':
        rr = [r for r in res['standardized_rates'] if r.get('rate') is not None]
        if rr:
            figs.append({'title': f'Стандартизована частка «{res["positive_label"]}» за групами', 'svg':
                         svg_bar([r['group'] for r in rr], [r['rate'] for r in rr], n=sum(r['n_in_strata'] for r in rr),
                                 title=f'Стандартизована частка «{res["positive_label"]}»', pct=True,
                                 ci=[tuple(r['ci95']) for r in rr])})
    if res.get('kind') == 'uncertainty':
        st = [s for s in res['A_heterogeneity']['strata'] if s['used']]
        if st:
            figs.append({'title': 'Ентропія результатів у стратах (біти)', 'svg':
                         svg_bar([s['label'][:34] for s in st], [s['H'] for s in st], n=sum(s['n'] for s in st),
                                 title='H(Y|X=x), біти')})
    return figs


def _csv(rep: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(['id', 'case_number', 'court', 'date', 'outcome', 'verification', 'is_demo', 'source_url'])
    for d in rep['decisions']:
        w.writerow([d['id'], d['case_number'], d['court'], d['date'], d['outcome'], d['verification'], int(d['is_demo']),
                    d['source_url']])
    return buf.getvalue()


def _sections(rep: dict) -> list[tuple[str, list[str]]]:
    c = rep['corpus']
    crit = rep['sample_criteria']
    out = [('Дослідницьке питання', [rep.get('question') or '—']), ('Гіпотеза', [rep.get('hypothesis') or '—']),
           ('Характеристики корпусу', [f'Рішень у когорті: {c["cohort_n"]} (усього в базі {c["corpus_total"]}); судів: {c["courts"]}; '
                                       f'період: {" — ".join(c["period"]) if c["period"] else "невідомо"}; ДЕМО: {c["demo_in_cohort"]}.',
                                       'Рівні перевірки: ' + ', '.join(f'{k}: {v}' for k, v in c['verification'].items()),
                                       'Результати: ' + ', '.join(f'{k}: {v}' for k, v in c['outcomes'].items())]),
           ('Критерії формування вибірки', [f'{s["step"]}: {s["n"]}' for s in crit['flow']] +
            [f'виключено — {k}: {v}' for k, v in crit['excluded'].items()] +
            ['Специфікація: ' + json.dumps({k: v for k, v in crit['spec'].items() if v}, ensure_ascii=False)]),
           ('Методологія', rep['methodology']), ('Формули', rep['formulas']),
           ('Статистичні результати', [json.dumps(rep['results'], ensure_ascii=False, default=str, indent=1)]),
           ('Інтерпретація', rep['interpretation']), ('Обмеження', rep['limitations']),
           ('Параметри для відтворення', [json.dumps(rep['reproducibility'], ensure_ascii=False, indent=1)])]
    return out


def to_markdown(rep: dict) -> str:
    lines = [f'# {rep["topic"]}', '', f'_Звіт JuriMetrics 21.0 ({rep["version"]}), {rep["created_at"]}. Лише фактично обчислені показники._', '']
    for title, body in _sections(rep):
        lines += [f'## {title}', ''] + [('```\n' + b + '\n```' if b.startswith('{') or b.startswith('[') else f'- {b}') for b in body] + ['']
    lines += ['## Перелік використаних рішень', '', '| № справи | Суд | Дата | Результат | Перевірка |', '|---|---|---|---|---|']
    lines += [f'| {d["case_number"]} | {d["court"]} | {d["date"]} | {d["outcome"]} | {d["verification"]}{" · ДЕМО" if d["is_demo"] else ""} |'
              for d in rep['decisions']]
    return '\n'.join(lines) + '\n'


def to_html(rep: dict) -> str:
    e = html.escape
    parts = ['<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>' + e(rep['topic']) + '</title>',
             '<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#111}'
             'pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 6px}'
             '</style></head><body>', f'<h1>{e(rep["topic"])}</h1>',
             f'<p><em>Звіт JuriMetrics 21.0 ({e(rep["version"])}), {e(rep["created_at"])}. Лише фактично обчислені показники.</em></p>']
    for title, body in _sections(rep):
        parts.append(f'<h2>{e(title)}</h2>')
        for b in body:
            parts.append(f'<pre>{e(b)}</pre>' if b.startswith(('{', '[')) else f'<p>{e(b)}</p>')
        if title == 'Статистичні результати':
            for f in rep['figures']:
                parts.append(f'<h3>{e(f["title"])}</h3>{f["svg"]}')
    parts.append('<h2>Перелік використаних рішень</h2><table><tr><th>№ справи</th><th>Суд</th><th>Дата</th><th>Результат</th>'
                 '<th>Перевірка</th></tr>')
    for d in rep['decisions']:
        parts.append(f'<tr><td>{e(d["case_number"])}</td><td>{e(d["court"])}</td><td>{e(d["date"])}</td><td>{e(d["outcome"])}</td>'
                     f'<td>{e(d["verification"])}{" · ДЕМО" if d["is_demo"] else ""}</td></tr>')
    parts.append('</table></body></html>')
    return ''.join(parts)


def _docx(rep: dict, path: Path) -> None:
    try:
        import docx  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ValueError('Для DOCX потрібен необов\'язковий пакет python-docx. Збережіть звіт як HTML або Markdown.') from exc
    d = docx.Document()
    d.add_heading(rep['topic'], 0)
    d.add_paragraph(f'Звіт JuriMetrics 21.0 ({rep["version"]}), {rep["created_at"]}. Лише фактично обчислені показники.')
    for title, body in _sections(rep):
        d.add_heading(title, 1)
        for b in body:
            d.add_paragraph(b)
    d.add_heading('Перелік використаних рішень', 1)
    t = d.add_table(rows=1, cols=5)
    for i, h in enumerate(('№ справи', 'Суд', 'Дата', 'Результат', 'Перевірка')):
        t.rows[0].cells[i].text = h
    for x in rep['decisions']:
        row = t.add_row().cells
        for i, v in enumerate((x['case_number'], x['court'], x['date'], x['outcome'], x['verification'] + (' · ДЕМО' if x['is_demo'] else ''))):
            row[i].text = str(v)
    d.save(str(path))


def _xlsx(rep: dict, path: Path) -> None:
    try:
        import openpyxl  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ValueError('Для XLSX потрібен необов\'язковий пакет openpyxl. Збережіть перелік як CSV.') from exc
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Рішення'
    ws.append(['id', 'case_number', 'court', 'date', 'outcome', 'verification', 'is_demo', 'source_url'])
    for d in rep['decisions']:
        ws.append([d['id'], d['case_number'], d['court'], d['date'], d['outcome'], d['verification'], int(d['is_demo']), d['source_url']])
    ws2 = wb.create_sheet('Звіт')
    for title, body in _sections(rep):
        ws2.append([title])
        for b in body:
            ws2.append(['', b[:32000]])
    wb.save(str(path))
