"""Real offline report exporters with explicit optional dependencies."""
from __future__ import annotations
from datetime import datetime
from html import escape
from pathlib import Path
import csv
import json


def export_report(report, path: str | Path):
    from .case_ai import render_html_report
    from .native_science import analyze_cohort
    scientific=analyze_cohort([m.record for m in report.matches])
    jstar=f'{scientific.exploratory_index:.2f}/100 (експериментально)' if scientific.exploratory_index is not None else 'недоступно'
    destination=Path(path)
    ext=destination.suffix.casefold()
    if ext=='.html':
        destination.write_text(render_html_report(report),encoding='utf-8')
    elif ext=='.csv':
        with destination.open('w',encoding='utf-8-sig',newline='') as file:
            wr=csv.writer(file)
            wr.writerow(('case_number','article','part','date','court','outcome','url','verification','similarity_reason'))
            for m in report.matches:
                r=m.record
                wr.writerow([escape_formula(x) for x in [r.case_number,r.article,r.part,r.date,r.court,r.outcome,
                            r.url,r.verification,'; '.join(m.reasons)]])
    elif ext=='.xlsx':
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font,PatternFill
        except ImportError as exc:
            raise RuntimeError('Для Excel потрібен openpyxl (requirements-desktop-export.txt).') from exc
        wb=Workbook(); overview=wb.active;overview.title='Методика'
        for line in [('JuriMetrics — відтворюваний звіт',),('Час створення',datetime.now().astimezone().isoformat()),
                     ('Запит',report.narrative),('Стаття',report.article),('Усього кандидатів',report.corpus_count),
                     ('Схожих справ',report.matched_count),('З результатом',report.labelled_count),
                     ('З перевіреним джерелом',report.verified_count),('Режим',report.mode),('J* (невалідаційний індекс)',jstar),
                     ('Методика','J*=100*(0.50Hnorm+0.35D+0.15A); H=ентропія, D=частка розбіжностей, A=аномальні кандидати'),
                     ('Обмеження','Описові показники не доводять правову невизначеність або корупцію.')]:overview.append(line)
        sheet=wb.create_sheet('Рішення')
        sheet.append(['Номер','Стаття','Частина','Дата','Суд','Результат','Джерело','Верифікація','Пояснення'])
        for m in report.matches:
            r=m.record
            sheet.append([escape_formula(v) for v in [r.case_number,r.article,r.part,r.date,r.court,
                      r.outcome,r.url,r.verification,'; '.join(m.reasons)]])
        distribution=wb.create_sheet('Розподіл');distribution.append(['Категорія','Кількість'])
        for row in report.distribution:distribution.append(row)
        if report.distribution:
            from openpyxl.chart import BarChart,Reference
            chart=BarChart();chart.title='Розподіл результатів';chart.y_axis.title='Кількість'
            chart.add_data(Reference(distribution,min_col=2,min_row=1,max_row=1+len(report.distribution)),titles_from_data=True)
            chart.set_categories(Reference(distribution,min_col=1,min_row=2,max_row=1+len(report.distribution)))
            distribution.add_chart(chart,'D3')
        for tab in wb:
            tab.freeze_panes='A2'
            for cell in tab[1]:
                cell.fill=PatternFill('solid',fgColor='183A68');cell.font=Font(color='FFFFFF',bold=True)
            for col,width in [('A',28),('B',27),('C',15),('D',16),('E',30),('F',32),('G',56),('H',21),('I',55)]:
                tab.column_dimensions[col].width=width
        wb.save(destination)
    elif ext=='.docx':
        try: from docx import Document
        except ImportError as exc: raise RuntimeError('Для DOCX потрібен python-docx.') from exc
        doc=Document();doc.add_heading('JuriMetrics — звіт аналізу',0)
        doc.add_paragraph('Час: '+datetime.now().astimezone().isoformat())
        doc.add_heading('Запит',1);doc.add_paragraph(report.narrative)
        doc.add_paragraph(f'Стаття: {report.article or "не зазначена"}; режим: {report.mode}')
        doc.add_heading('Дані',1)
        doc.add_paragraph(f'Кандидатів: {report.corpus_count}; схожих: {report.matched_count}; '
                          f'для статистики: {report.labelled_count}; верифіковано: {report.verified_count}')
        tb=doc.add_table(rows=1,cols=2);tb.style='Light Shading Accent 1'
        tb.rows[0].cells[0].text='Категорія';tb.rows[0].cells[1].text='Кількість'
        for name,n in report.distribution:
            c=tb.add_row().cells;c[0].text=name;c[1].text=str(n)
        doc.add_paragraph('J* (експериментальний): '+jstar)
        doc.add_paragraph('J*=100×(0.50·Hnorm+0.35·D+0.15·A). '+scientific.caution)
        doc.add_heading('Знайдені рішення',1)
        for match in report.matches[:75]:
            r=match.record
            doc.add_paragraph(f'{r.case_number or r.uid} · {r.article} · {r.court} · {r.date}\n'
                              f'Результат: {r.outcome}\nДжерело: {r.url or "відсутнє"}\n'
                              f'Ознаки: {"; ".join(match.reasons)}',style=None)
        doc.add_heading('Обмеження',1)
        for note in report.warnings:doc.add_paragraph(note,style='List Bullet')
        doc.save(destination)
    elif ext=='.pdf':
        try:
            from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether
            from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            from reportlab.lib import colors
            from reportlab.graphics.shapes import Drawing,Rect,String
        except ImportError as exc: raise RuntimeError('Для PDF потрібен reportlab.') from exc
        options=['C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/segoeui.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
        font=next((p for p in options if Path(p).is_file()),None)
        if not font: raise RuntimeError('Для кириличного PDF потрібен шрифт Arial/Segoe UI/DejaVu Sans.')
        pdfmetrics.registerFont(TTFont('JMUnicode',font))
        from reportlab.lib.enums import TA_LEFT
        styles=getSampleStyleSheet()
        normal=ParagraphStyle('JM',parent=styles['Normal'],fontName='JMUnicode',fontSize=9,leading=14,spaceAfter=7)
        title=ParagraphStyle('JMTitle',parent=normal,fontSize=17,leading=22,spaceAfter=14)
        label=ParagraphStyle('JMSub',parent=normal,fontSize=12,leading=18,spaceBefore=12)
        def p(txt,style=normal):return Paragraph(escape(str(txt)).replace('\n','<br/>'),style)
        story=[p('JuriMetrics — дослідницький звіт',title),p('Час: '+datetime.now().astimezone().isoformat()),
               p('Запит',label),p(report.narrative),p(f'Режим: {report.mode}; стаття: {report.article or "не вказана"}'),
               p(f'Кандидатів: {report.corpus_count}; схожих: {report.matched_count}; '
                 f'із результатом: {report.labelled_count}; верифіковано: {report.verified_count}'),
               p('Розподіл результатів',label)]
        for label_text,num in report.distribution:story.append(p(f'• {label_text}: {num}'))
        if report.distribution:
            drawing=Drawing(510,min(255,36+len(report.distribution[:8])*26))
            largest=max(n for _,n in report.distribution)
            for i,(name,n) in enumerate(report.distribution[:8]):
                y=drawing.height-25-i*26
                drawing.add(String(2,y,name[:28],fontName='JMUnicode',fontSize=8))
                drawing.add(Rect(235,y-2,220*n/max(1,largest),12,fillColor=colors.HexColor('#54bffa'),strokeColor=None))
                drawing.add(String(466,y,str(n),fontName='JMUnicode',fontSize=8))
            story.append(drawing)
        story.append(p('J* (експериментальний): '+jstar))
        story.append(p('J*=100×(0.50Hnorm + 0.35D + 0.15A). '+scientific.caution))
        story.append(p('Схожі рішення та джерела',label))
        for m in report.matches[:75]:
            r=m.record
            story.append(p(f'{r.case_number} | ст. {r.article} | {r.date} | {r.court}\n'
                           f'Результат: {r.outcome}\nДжерело: {r.url or "не вказане"}'))
        story.append(p('Методика й обмеження',label))
        for warning in report.warnings:story.append(p(warning))
        SimpleDocTemplate(str(destination),pagesize=(595,842),leftMargin=39,rightMargin=39,
                 topMargin=42,bottomMargin=42).build(story)
    else: raise ValueError('Підтримуються HTML, PDF, DOCX, XLSX і CSV.')
    return destination


def escape_formula(value):
    value=str(value or '')
    return "'"+value if value.lstrip().startswith(('=','+','-','@')) else value


def read_case_attachment(path: Path) -> str:
    """Extract text without OCR; limit untrusted attachments and report missing support."""
    path=Path(path)
    if not path.is_file() or path.stat().st_size>15*1024*1024:
        raise ValueError('Файл не знайдено або розмір понад 15 МБ.')
    ext=path.suffix.lower()
    if ext=='.txt': text=path.read_text(encoding='utf-8-sig')
    elif ext=='.docx':
        try: from docx import Document
        except ImportError as exc: raise RuntimeError('Потрібен python-docx.') from exc
        doc=Document(path)
        text='\n'.join(p.text for p in doc.paragraphs)
    elif ext=='.pdf':
        try: from pypdf import PdfReader
        except ImportError as exc: raise RuntimeError('Потрібен pypdf.') from exc
        doc=PdfReader(path)
        if len(doc.pages)>100: raise ValueError('Максимально 100 сторінок PDF.')
        text='\n'.join(p.extract_text() or '' for p in doc.pages)
    else: raise ValueError('Підтримуються TXT, DOCX, PDF.')
    if len(text.strip())<10:raise ValueError('У документі не знайдено тексту; скановані PDF без OCR не підтримуються.')
    if len(text)>5000:raise ValueError('Опис понад 5000 символів. Скороти документ перед аналізом.')
    return text
