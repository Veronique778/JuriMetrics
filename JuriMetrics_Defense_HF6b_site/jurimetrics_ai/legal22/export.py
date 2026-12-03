"""JuriMetrics 22.1 — «Таблиці та експорт»: дослідницька вибірка → Excel (15 листів) / CSV / Parquet.

Обов'язкові листи v22.1: Decisions, Courts, Norms, Facts, Evidence, Outcomes, Sources, Statistics; далі — дослідницькі
листи за категоріями, Contradictions і Research Metadata.

Excel — це експорт для дослідження й перевірки, а не основне сховище (основне — SQLite). Ліміт Excel — 1 048 576 рядків
на лист; якщо лист більший — у XLSX потрапляє перша частина з позначкою, а повний лист записується в CSV поруч
(і це зазначено на листі «Research Metadata»). Parquet — лише якщо встановлено pyarrow (не обов'язкова залежність).
Листи мають автофільтр, закріплений заголовок, зрозумілі назви колонок, гіперпосилання на першоджерело і дати як дати.
"""
from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path

from . import categories as cats
from .opendata import review_url
from .schema import DATA_LEVELS, TEXT_LEVELS, now

EXCEL_MAX_ROWS = 1_048_576
SHEETS = ['Decisions', 'Courts', 'Norms', 'Facts', 'Evidence', 'Outcomes', 'Sources', 'Statistics',
          'Criminal', 'Civil', 'Administrative', 'Commercial', 'Administrative Offences', 'Contradictions', 'Research Metadata']
REQUIRED_SHEETS = SHEETS[:8]      # v22.1: обов'язкові листи технічного завдання
SHEET_CAT = {'Criminal': 'criminal', 'Civil': 'civil', 'Administrative': 'administrative', 'Commercial': 'commercial',
             'Administrative Offences': 'admin_offence'}
DECISION_COLS = [
    ('id', 'ID у базі'), ('doc_id', 'ID документа ЄДРСР'), ('cause_num', 'Номер справи'), ('court', 'Суд'), ('region', 'Регіон'),
    ('instance', 'Інстанція'), ('adjudication_date', 'Дата рішення'), ('judge', 'Суддя'), ('form', 'Форма рішення'),
    ('justice_kind', 'Вид судочинства'), ('category', 'Категорія (модуль)'), ('category_name', 'Категорія справи (довідник)'),
    ('norms', 'Статті законів'), ('legislation_version', 'Редакція законодавства (згадана)'), ('facts_summary', 'Фактичні обставини'),
    ('position_accusation', 'Позиція позивача / обвинувачення'), ('position_defense', 'Позиція відповідача / захисту'),
    ('court_established', 'Визнані судом факти'), ('disputed', 'Оспорювані обставини'), ('evidence', 'Докази'),
    ('evidence_assessment', 'Оцінка доказів'), ('procedural_violations', 'Процесуальні порушення'),
    ('legal_reasoning', 'Правова аргументація'), ('court_motivation', 'Мотивування суду'), ('dispositive', 'Резолютивна частина'),
    ('outcome', 'Результат'), ('outcome_group', 'Група результату'), ('outcome_reasons', 'Причини результату'),
    ('outcome_quote', 'Фрагмент, що обґрунтовує результат'), ('outcome_confidence', 'Достовірність класифікації (евристична)'),
    ('outcome_verified', 'Статус людської перевірки результату'), ('source_url', 'Посилання на першоджерело'),
    ('doc_url', 'Файл тексту (відкриті дані)'), ('data_level', 'Походження метаданих'), ('text_level', 'Походження тексту'),
    ('verification', 'Статус перевірки запису'), ('imported_at', 'Дата імпорту')]
INSTANCE_UK = {'first': 'перша', 'appeal': 'апеляційна', 'cassation': 'касаційна'}


def _date(v):
    if not v:
        return None
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return str(v)


def collect(db, ids: list[int]) -> dict[str, list[dict]]:
    """Рядки для всіх листів (лише вибрана вибірка)."""
    sheets = {s: [] for s in SHEETS}
    with db.read() as c:
        names = {(r['kind'], r['code']): r['name'] for r in c.execute('SELECT kind, code, name FROM dictionaries')}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ','.join('?' * len(part))
            feats: dict[int, dict] = {}
            for r in c.execute(f'SELECT decision_id, feature, value FROM extracted_features WHERE decision_id IN ({q})', part):
                feats.setdefault(r[0], {})[r[1]] = r[2]
            norms: dict[int, list] = {}
            for r in c.execute(f'SELECT dn.decision_id, n.code, n.article, n.part, dn.role, dn.mentions, dn.quote FROM decision_norms dn '
                               f'JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id IN ({q})', part):
                lab = (f'ч. {r[3]} ' if r[3] else '') + f'ст. {r[2]} {r[1]}'.strip()
                norms.setdefault(r[0], []).append(lab + (' (основна)' if r[4] == 'primary' else ''))
                sheets['Norms'].append({'Рішення (ID у базі)': r[0], 'Кодекс': r[1], 'Стаття': r[2], 'Частина': r[3],
                                              'Роль': 'основна' if r[4] == 'primary' else 'згадана', 'Згадок': r[5],
                                              'Фрагмент': r[6]})
            evid: dict[int, list] = {}
            for r in c.execute(f'SELECT decision_id, evidence_type, label, state, quote, verified FROM evidence_items '
                               f'WHERE decision_id IN ({q})', part):
                evid.setdefault(r[0], []).append(f'{r[2]}: {r[3]}')
                sheets['Evidence'].append({'Рішення (ID у базі)': r[0], 'Доказ': r[2], 'Код': r[1], 'Стан': r[3], 'Фрагмент': r[4],
                                           'Перевірка': r[5]})
            for r in c.execute(f'SELECT decision_id, proposition, label, subject, action, object, negated, source, procedural_role, '
                               f'kind, modality, temporal, legal_significance, proof_status, quote, confidence, confidence_label, via, '
                               f'verified FROM factual_assertions WHERE decision_id IN ({q})', part):
                sheets['Facts'].append({
                    'Рішення (ID у базі)': r[0], 'Положення': r[2], 'Код положення': r[1], 'Суб\'єкт': r[3], 'Дія': r[4],
                    'Об\'єкт': r[5], 'Заперечення': 'так' if r[6] else 'ні', 'Джерело твердження': r[7],
                    'Процесуальна роль': r[8], 'Вид': r[9], 'Модальність': r[10], 'Часовий контекст': r[11],
                    'Правове значення': r[12], 'Статус доведеності': r[13], 'Дослівний фрагмент': r[14],
                    'Упевненість правил (евристика)': r[15], 'Рівень': r[16], 'Спосіб виведення': r[17], 'Перевірка': r[18]})
            for r in c.execute(f'SELECT s.*, d.doc_id FROM source_documents s JOIN decisions d ON d.id=s.decision_id '
                               f'WHERE s.decision_id IN ({q})', part):
                prov = json.loads(r['provenance'] or '{}')
                sheets['Sources'].append({
                    'Рішення (ID у базі)': r['decision_id'], 'ID документа': r['doc_id'], 'Вид документа': r['kind'],
                    'Походження': r['origin'], 'SHA-256 оригіналу': r['sha256'], 'Розмір, байт': r['size'], 'Кодування': r['encoding'],
                    'Отримано': r['retrieved_at'], 'Завантажено програмою': 'так' if prov.get('downloaded_by_program') else 'ні',
                    'Примітка': prov.get('note', '')})
            for r in c.execute(
                    f'SELECT d.*, ct.name AS court, ct.region_code, o.code AS ocode, o.label AS olabel, o.group_code, o.quote AS oquote, '
                    f'o.confidence AS oconf, o.verified AS over, o.details AS odetails, o.basis AS obasis FROM decisions d '
                    f'LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN outcomes o ON o.decision_id=d.id WHERE d.id IN ({q})', part):
                f = feats.get(r['id'], {})
                row = {
                    'id': r['id'], 'doc_id': r['doc_id'], 'cause_num': r['cause_num'], 'court': r['court'],
                    'region': names.get(('regions', r['region_code'] or ''), r['region_code']),
                    'instance': INSTANCE_UK.get(r['instance'] or '', r['instance']), 'adjudication_date': _date(r['adjudication_date']),
                    'judge': r['judge'], 'form': names.get(('judgment_forms', r['judgment_code'] or ''), r['judgment_code']),
                    'justice_kind': names.get(('justice_kinds', r['justice_kind_code'] or ''), r['justice_kind_code']),
                    'category': (cats.get(r['category']).title if cats.get(r['category'] or '') else r['category']),
                    'category_name': names.get(('cause_categories', r['category_code'] or ''), r['category_code']),
                    'norms': '; '.join(norms.get(r['id'], [])), 'evidence': '; '.join(evid.get(r['id'], [])),
                    'outcome': r['olabel'] or 'не визначено', 'outcome_group': r['group_code'], 'outcome_quote': r['oquote'],
                    'outcome_confidence': r['oconf'], 'outcome_verified': r['over'], 'source_url': review_url(r['doc_id'], r['data_level']),
                    'doc_url': r['doc_url'], 'data_level': r['data_level'], 'text_level': r['text_level'],
                    'verification': r['verification'], 'imported_at': _date(r['imported_at'])}
                for k in ('legislation_version', 'facts_summary', 'position_accusation', 'position_defense', 'court_established',
                          'disputed', 'evidence_assessment', 'procedural_violations', 'legal_reasoning', 'court_motivation',
                          'dispositive', 'outcome_reasons'):
                    row[k] = f.get(k)
                labeled = {lab: row.get(k) for k, lab in DECISION_COLS}
                sheets['Decisions'].append(labeled)
                for sname, ck in SHEET_CAT.items():
                    if r['category'] == ck:
                        extra = {('Деталь: ' + k.split('.', 1)[1]): v for k, v in f.items() if k.startswith('outcome_detail.')}
                        sheets[sname].append({**labeled, **extra})
                if r['ocode']:
                    sheets['Outcomes'].append({'Рішення (ID у базі)': r['id'], 'ID документа': r['doc_id'], 'Категорія': r['category'],
                                               'Код результату': r['ocode'], 'Результат': r['olabel'], 'Група': r['group_code'],
                                               'Підстава класифікації': r['obasis'], 'Фрагмент': r['oquote'],
                                               'Достовірність (евристична)': r['oconf'], 'Перевірка': r['over'],
                                               'Деталі': r['odetails']})
    return sheets


def _courts_rows(db, ids: list[int]) -> list[dict]:
    """Лист Courts: суди вибірки з кількістю рішень і розподілом визначених результатів (невідомі — окремо)."""
    agg: dict = {}
    for i in range(0, len(ids), 800):
        part = ids[i:i + 800]
        for r in db.rows(f"SELECT coalesce(c.name, d.court_code, '—') AS court, d.court_code, c.instance_code, "
                         f"(SELECT name FROM dictionaries k WHERE k.kind='regions' AND k.code=c.region_code) AS region, d.instance, "
                         f"o.code, o.label FROM decisions d LEFT JOIN courts c ON c.id=d.court_id LEFT JOIN outcomes o "
                         f"ON o.decision_id=d.id WHERE d.id IN ({','.join('?' * len(part))})", part):
            a = agg.setdefault(r['court'], {'Суд': r['court'], 'Код суду': r['court_code'], 'Регіон': r['region'] or '',
                                            'Інстанція': INSTANCE_UK.get(r['instance'] or '', r['instance'] or ''), 'Рішень у вибірці': 0,
                                            'З визначеним результатом': 0, '_dist': {}})
            a['Рішень у вибірці'] += 1
            if r['code'] and r['code'] not in ('unknown', 'interim'):
                a['З визначеним результатом'] += 1
                a['_dist'][r['label']] = a['_dist'].get(r['label'], 0) + 1
    out = []
    for a in sorted(agg.values(), key=lambda x: -x['Рішень у вибірці']):
        d = a.pop('_dist')
        a['Невідомий результат'] = a['Рішень у вибірці'] - a['З визначеним результатом']
        a['Розподіл результатів'] = '; '.join(f'{k}: {v}' for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
        out.append(a)
    return out


def export(db, ids: list[int], path, *, stats: dict | None = None, contradictions: list[dict] | None = None, meta: dict | None = None,
           fmt: str = 'xlsx', max_rows: int = EXCEL_MAX_ROWS) -> dict:
    # Mandatory source barrier for all callers, not only UI-generated samples.
    verified = []
    for off in range(0, len(ids), 800):
        part = [int(x) for x in ids[off:off + 800]]
        verified += [int(r['id']) for r in db.rows(
            "SELECT id FROM decisions WHERE data_level='official_metadata' "
            "AND coalesce(reg_status,'active')!='removed' "
            f"AND id IN ({','.join('?' * len(part))})", part)]
    ids = sorted(set(verified))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheets = collect(db, ids)
    sheets['Courts'] = _courts_rows(db, ids)
    sheets['Contradictions'] = contradictions or []
    sheets['Statistics'] = _stats_rows(stats or {})
    md = {'Створено': now(), 'Програма': 'JuriMetrics 22.1', 'Кількість рішень у вибірці': len(ids),
          'Версія даних корпусу': db.data_version(), **{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                                                         for k, v in (meta or {}).items()},
          'Рівні походження': '; '.join(f'{k} — {v}' for k, v in DATA_LEVELS.items()),
          'Походження текстів': '; '.join(f'{k} — {v}' for k, v in TEXT_LEVELS.items()),
          'Застереження': 'Автоматично витягнуті ознаки позначено «auto»; перевірені експертом — «expert_*». Достовірність — '
                          'евристична оцінка правил, а не ймовірність. Статистична аномалія не доводить порушень.'}
    split = {}
    if fmt == 'csv':
        folder = path if path.suffix == '' else path.with_suffix('')
        folder.mkdir(parents=True, exist_ok=True)
        for name, rows in sheets.items():
            _write_csv(folder / (name.replace(' ', '_') + '.csv'), rows)
        _write_csv(folder / 'Research_Metadata.csv', [{'Поле': k, 'Значення': v} for k, v in md.items()])
        return {'path': str(folder), 'format': 'csv', 'rows': {k: len(v) for k, v in sheets.items()}}
    if fmt == 'parquet':
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            return {'error': 'Parquet недоступний: модуль pyarrow не встановлено (необов\'язкова залежність). Використайте CSV.'}
        folder = path if path.suffix == '' else path.with_suffix('')
        folder.mkdir(parents=True, exist_ok=True)
        for name, rows in sheets.items():
            if rows:
                cols = list(dict.fromkeys(k for r in rows for k in r))
                tbl = pa.table({k: [None if r.get(k) is None else str(r.get(k)) for r in rows] for k in cols})
                pq.write_table(tbl, folder / (name.replace(' ', '_') + '.parquet'))
        return {'path': str(folder), 'format': 'parquet', 'rows': {k: len(v) for k, v in sheets.items()}}
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        return {'error': 'Excel недоступний: модуль openpyxl не встановлено. Встановіть requirements-desktop-export.txt або '
                         'експортуйте CSV.'}
    wb = Workbook(write_only=False)
    wb.remove(wb.active)
    head_font = Font(bold=True, color='FFFFFF')
    head_fill = PatternFill('solid', fgColor='2F3640')
    for name in SHEETS:
        rows = sheets[name] if name != 'Research Metadata' else [{'Поле': k, 'Значення': v} for k, v in md.items()]
        ws = wb.create_sheet(name[:31])
        cols = list(dict.fromkeys(k for r in rows for k in r)) or ['(немає даних у вибірці)']
        ws.append(cols)
        for j in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=j)
            cell.font, cell.fill = head_font, head_fill
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        limit = max_rows - 1
        if len(rows) > limit:
            csv_path = path.with_name(path.stem + '_' + name.replace(' ', '_') + '_FULL.csv')
            _write_csv(csv_path, rows)
            split[name] = {'rows': len(rows), 'in_xlsx': limit, 'csv': str(csv_path)}
        url_cols = {j for j, k in enumerate(cols, 1) if k in ('Посилання на першоджерело', 'Файл тексту (відкриті дані)')}
        for i, r in enumerate(rows[:limit], start=2):
            ws.append([_cell(r.get(k)) for k in cols])
            # D5: openpyxl зберігає рядок, що починається з «=», як ФОРМУЛУ — позначаємо такі клітинки як текст (вміст не змінюється)
            for cell in ws[i]:
                if cell.data_type == 'f':
                    cell.data_type = 's'
            for j in url_cols:
                v = r.get(cols[j - 1])
                if v and str(v).startswith('http'):
                    ws.cell(row=i, column=j).hyperlink = str(v)
                    ws.cell(row=i, column=j).style = 'Hyperlink'
        for j, k in enumerate(cols, 1):
            sample = [len(str(r.get(k) or '')) for r in rows[:200]]
            ws.column_dimensions[get_column_letter(j)].width = max(10, min(60, max([len(k)] + sample) + 2))
            if any(isinstance(r.get(k), (date, datetime)) for r in rows[:50]):
                for cell in ws.iter_cols(min_col=j, max_col=j, min_row=2, max_row=min(len(rows), limit) + 1):
                    for x in cell:
                        x.number_format = 'DD.MM.YYYY'
        ws.freeze_panes = 'A2'
        if rows:
            ws.auto_filter.ref = f'A1:{get_column_letter(len(cols))}{min(len(rows), limit) + 1}'
    if split:
        ws = wb['Research Metadata']
        ws.append(['Розділені листи (ліміт Excel)', json.dumps(split, ensure_ascii=False)])
    tmp = path.with_suffix('.partial.xlsx')
    wb.save(tmp)
    tmp.replace(path)       # закритий файл XLSX (не SQLite) — заміна безпечна
    return {'path': str(path), 'format': 'xlsx', 'rows': {k: len(v) for k, v in sheets.items()}, 'split': split}


_FORMULA_START = ('=', '+', '-', '@', '\t', '\r')


def csv_safe(v):
    """Фінальний аудит 2026-11-09 (D5): текст із даних (номер справи, суд, суддя, фрагменти), що починається з = + - @,
    табуляції чи CR, табличні програми виконують як формулу (CWE-1236). Такий рядок отримує префікс-апостроф; числа не змінюються."""
    if isinstance(v, str) and v[:1] in _FORMULA_START:
        return "'" + v
    return v


def _cell(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, str) and len(v) > 32000:
        return v[:32000] + ' …[обрізано: ліміт клітинки Excel]'
    return v


def _write_csv(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=cols or ['(немає даних)'])
        w.writeheader()
        for r in rows:
            w.writerow({k: csv_safe(v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in r.items()})


def _stats_rows(stats: dict) -> list[dict]:
    rows = []
    q = stats.get('quality') or {}
    for k, v in q.items():
        if not isinstance(v, (dict, list)):
            rows.append({'Розділ': 'Якість вибірки', 'Показник': k, 'Значення': v, 'ДІ 95 %': None, 'Примітка': ''})
    for cat, blk in (stats.get('per_category') or {}).items():
        for d in blk.get('distribution', []):
            rows.append({'Розділ': f'Розподіл результатів · {blk.get("title", cat)}', 'Показник': d['label'], 'Значення': d['share'],
                         'ДІ 95 %': json.dumps(d['ci95']), 'Примітка': f'k={d["k"]}, n={d["n"]}'})
        e = blk.get('entropy') or {}
        rows.append({'Розділ': f'Ентропія · {blk.get("title", cat)}', 'Показник': 'H (Міллер — Медов)', 'Значення': e.get('H_mm'),
                     'ДІ 95 %': json.dumps(e.get('ci95')), 'Примітка': e.get('status') or e.get('formula')})
        ct = blk.get('courts') or {}
        rows.append({'Розділ': f'Неоднорідність судів · {blk.get("title", cat)}', 'Показник': 'V Крамера (з поправкою)',
                     'Значення': ct.get('cramers_v_corrected'), 'ДІ 95 %': None,
                     'Примітка': ct.get('status') or f'χ²={ct.get("chi2")}, df={ct.get("df")}, p={ct.get("p_value")}'})
    j = stats.get('JUI') or {}
    rows.append({'Розділ': 'JUI', 'Показник': 'JUI (експериментальний)', 'Значення': j.get('value'), 'ДІ 95 %': None,
                 'Примітка': j.get('formula') or j.get('status')})
    if stats.get('disclaimer'):
        rows.append({'Розділ': 'Застереження', 'Показник': '', 'Значення': stats['disclaimer'], 'ДІ 95 %': None, 'Примітка': ''})
    return rows
