#!/usr/bin/env python3
"""Read-only local diagnostics. Never displays credentials, history or case text."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def run(*, check_java=True):
    packages = {n:importlib.util.find_spec(n) is not None for n in ('django','dotenv','requests','numpy','sklearn','torch','pytest')}
    db=ROOT/'data'/'db.sqlite3'
    database={'present':db.is_file(),'tables':{},'integrity':'not_checked'}
    if db.is_file():
        try:
            conn=sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True,timeout=2)
            with conn:
                found={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                for table in ('decisions_courtdecision','legal_ai_legalrecord','workspace_savedactivity','auth_user'):
                    if table in found:
                        database['tables'][table]=int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                database['integrity']=conn.execute('PRAGMA quick_check').fetchone()[0]
            conn.close()
        except (OSError,sqlite3.Error) as exc:
            database['integrity']='error: '+type(exc).__name__
    java = 'not_checked'
    if check_java:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8081/api/v1/health',timeout=0.75) as resp:
                body=json.load(resp)
                java='ok' if body.get('status')=='ok' else 'unexpected_response'
        except Exception:
            java='offline_optional'
    primary=database['tables'].get('decisions_courtdecision',0)
    prelim=database['tables'].get('legal_ai_legalrecord',0)
    notes=[]
    if not packages['django']:notes.append('Django не встановлено для цього інтерпретатора. Запусти START_STABLE_V14_WINDOWS.bat.')
    if not database['present']:notes.append('SQLite відсутня в поточній папці. Новий ZIP НЕ переносить стару базу автоматично.')
    elif primary==0: notes.append('Основний корпус рішень порожній. Без імпорту пошук не знайде жодного основного рішення.')
    if prelim==0: notes.append('Попередні картки відсутні; вони НЕ імпортуються автоматично як перевірені рішення.')
    if java!='ok' and check_java: notes.append('Java-аналітика недоступна (для текстового пошуку необов’язкова).')
    if not (ROOT/'models/semantic_e5').is_dir():notes.append('Локальна E5 відсутня; семантична E5-функція недоступна, базовий пошук працює без неї.')
    report={'version':'14.0.0','python':sys.version.split()[0], 'packages':packages,
            'environment_python_present':(ROOT/'.venv/Scripts/python.exe').is_file() if sys.platform=='win32' else None,
            'database':database,'java':java,
            'e5_model_present':(ROOT/'models/semantic_e5').is_dir(),
            'synthetic_training_report':(ROOT/'examples/v14/SYNTHETIC_LANGUAGE_LAB/summary.json').is_file(),
            'next_steps':notes, 'privacy':'No queries, history rows, passwords or full texts included.'}
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-java',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    report=run(check_java=not args.no_java)
    blob=json.dumps(report,ensure_ascii=False,indent=2)
    print(blob)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(blob+'\n',encoding='utf-8')

if __name__=='__main__': main()
