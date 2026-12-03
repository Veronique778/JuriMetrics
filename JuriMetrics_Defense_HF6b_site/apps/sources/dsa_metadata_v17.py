"""Map official DSA EDSSR OPEN-DATA METADATA to a CourtDecision row.

The annual published ZIP is a *metadata dataset* (doc_id, cause_num, doc_url,
...) and is NOT a source of full judgment text for us. Mapping preserves that
limitation, never invents an article, verdict or factual circumstances.
"""
from __future__ import annotations
import csv
import io
from pathlib import Path
from datetime import date
import re
import zipfile
from urllib.parse import urlparse

DSA_2026='https://dsa.court.gov.ua/dsa/inshe/oddata/7636/'
DSA_2025='https://dsa.court.gov.ua/dsa/inshe/oddata/879/'
EDRSR='https://reyestr.court.gov.ua/'


def looks_like_dsa_row(row):
    keys={str(k).strip().lower() for k in row if k is not None}
    return bool(({'doc_id','cause_num'} & keys) and ('doc_url' in keys or 'adjudication_date' in keys))


def _text(value, limit):
    return str(value or '').strip()[:limit]


def _safe_url(raw):
    value=_text(raw,1000)
    if not value:
        return ''
    parsed=urlparse(value)
    if parsed.scheme not in ('https','http') or not parsed.netloc or parsed.username or parsed.password:
        return ''
    # Only original court-system URLs are accepted in this DSA-specific adapter.
    host=(parsed.hostname or '').lower()
    if host != 'court.gov.ua' and not host.endswith('.court.gov.ua'):
        return ''
    return value


def _date(raw):
    raw=_text(raw,50)
    if not raw:
        return ''
    first=re.search(r'(\d{4}-\d{2}-\d{2})',raw)
    if first:
        try:return date.fromisoformat(first.group(1)).isoformat()
        except ValueError:return ''
    match=re.search(r'(\d{2})\.(\d{2})\.(\d{4})',raw)
    if match:
        try:return date.fromisoformat(f'{match.group(3)}-{match.group(2)}-{match.group(1)}').isoformat()
        except ValueError:return ''
    return ''


def map_dsa_row(raw):
    """Metadata only: empty article/outcome/circumstances and UNVERIFIED."""
    row={str(k).strip().lower():v for k,v in raw.items() if k is not None}
    if not looks_like_dsa_row(row):
        raise ValueError('Файл не схожий на метадані ЄДРСР від ДСА')
    doc_id=_text(row.get('doc_id'),160)
    case=_text(row.get('cause_num'),120)
    if not doc_id or not case:
        raise ValueError('Відсутній doc_id або cause_num')
    result={
        'source_identifier':doc_id,
        'case_number':case,
        'article':'', 'article_part':'',
        'category':'',
        'decision_date':_date(row.get('adjudication_date')),
        'court_name':'',  # court_code is not a court name!
        'judge_name':_text(row.get('judge'),255),
        'procedural_context':'',
        'circumstances':'', 'full_text':'', 'outcome':'', 'features':{},
        'source_url':_safe_url(row.get('doc_url')),
        '_dsa_metadata_only':True,
    }
    return result


def safe_csv_rows(stream):
    # DictReader + csv.Sniffer: DSA files may use semicolon or comma.
    sample=stream.read(4096)
    stream.seek(0)
    try:
        delimiter=csv.Sniffer().sniff(sample,delimiters=',;\t').delimiter
    except csv.Error:
        delimiter=';' if sample.count(';')>sample.count(',') else ','
    reader=csv.DictReader(stream,delimiter=delimiter)
    for row in reader:
        if row:
            yield row


def iter_metadata(path, max_rows=10000):
    """Iterate approved local CSV/TSV/ZIP inputs; no scraping or network.

    ZIP members are streamed without extraction; dangerous member paths ignored.
    The limit prevents a user's laptop from freezing on full annual archives.
    """
    path=Path(path)
    if max_rows<1 or max_rows>100_000:
        raise ValueError('max_rows має бути 1..100000')
    read=0
    def mapped(source):
        nonlocal read
        for row in safe_csv_rows(source):
            try:
                mapped_row=map_dsa_row(row)
            except ValueError:
                continue
            yield mapped_row
            read+=1
            if read>=max_rows:
                return
    if path.suffix.lower() in ('.csv','.tsv'):
        with path.open('r',encoding='utf-8-sig',newline='') as stream:
            yield from mapped(stream)
        return
    if path.suffix.lower()!='.zip':
        raise ValueError('Лише CSV, TSV або ZIP із таблицями метаданих')
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name=member.filename.replace('\\','/')
            if read>=max_rows:break
            if member.is_dir() or member.file_size>500_000_000:
                continue
            if name.startswith('/') or '..' in name.split('/') or not name.lower().endswith(('.csv','.tsv')):
                continue
            with archive.open(member) as binary:
                # TextIOWrapper inside ZIP stream may not seek; csv reader
                # only needs a delimiter. Read header/first line from bounded stream.
                with io.TextIOWrapper(binary,encoding='utf-8-sig',errors='replace',newline='') as text:
                    first=text.readline()
                    delim='\t' if first.count('\t')>max(first.count(';'),first.count(',')) else ';' if first.count(';')>first.count(',') else ','
                    # Use chain to stream the rest without loading huge members.
                    import itertools
                    reader=csv.DictReader(itertools.chain([first],text),delimiter=delim)
                    for row in reader:
                        try: result=map_dsa_row(row)
                        except ValueError:continue
                        yield result
                        read+=1
                        if read>=max_rows:break
