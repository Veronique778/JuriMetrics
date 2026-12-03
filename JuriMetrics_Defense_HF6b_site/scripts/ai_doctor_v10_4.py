#!/usr/bin/env python3
"""Safe read-only diagnostics. No network, model inference, migrations or DB writes."""
from __future__ import annotations
from pathlib import Path
from importlib.util import find_spec
import argparse
import json
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]


def _sqlite_status(path: Path) -> dict:
    if not path.is_file():
        return {'state':'missing','primary':None,'preliminary':None,'hint':'Run START_AI_V10_4_WINDOWS.bat'}
    counts = {}
    # Never create a missing DB just to inspect it.
    try:
        with sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True, timeout=3) as conn:
            tables = {x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table, key in [('decisions_courtdecision','primary'),('legal_ai_legalrecord','preliminary')]:
                counts[key] = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]) if table in tables else None
        return {'state':'read_only_ok', **counts}
    except sqlite3.Error as exc:
        return {'state':'unreadable','error':str(exc)[:180]}


def _index_status(folder: Path) -> dict:
    p = folder/'index.json'
    if not p.is_file(): return {'state':'missing'}
    try:
        if p.stat().st_size > 96*1024*1024: return {'state':'oversized'}
        data=json.loads(p.read_text(encoding='utf-8'))
        from jurimetrics_ai.retrieval_v10 import VERSION
        version=data.get('version')
        return {'state': 'ready_version_only' if version==VERSION else 'rebuild_required',
                'index_version': version, 'required_version':VERSION,
                'backend':data.get('backend'), 'indexed_rows':len(data.get('rows',[]))}
    except (ValueError, OSError, TypeError) as exc:
        return {'state':'invalid_metadata','error':str(exc)[:140]}


def inspect(root: Path) -> dict:
    indices=root/'data'/'semantic_v10'
    installed={name:bool(find_spec(name)) for name in ('django','numpy','sklearn','torch','sentence_transformers')}
    result={'tool':'JuriMetrics doctor v10.4','python':sys.version.split()[0],
            'python_executable':str(Path(sys.executable)),
            'virtual_env_used':sys.prefix != sys.base_prefix,
            'dependencies':installed,
            'database':_sqlite_status(root/'data'/'db.sqlite3'),
            'e5_model_files_present':(root/'models'/'semantic_e5').is_dir(),
            'indices':{scope:_index_status(indices/scope) for scope in ('preliminary','verified','synthetic')}}
    suggestions=[]
    if not installed['django']:
        suggestions.append('Install requirements.txt or run START_AI_V10_4_WINDOWS.bat')
    if result['database']['state']=='missing':
        suggestions.append('Create database via Django migrations; do not invent court decisions')
    if result['database'].get('primary')==0:
        suggestions.append('Primary court corpus is empty. Import genuine decisions or explicitly seed SYNTHETIC demo')
    if any(i['state'] in ('rebuild_required','invalid_metadata') for i in result['indices'].values()):
        suggestions.append('Run REBUILD_INDEX_V10_4_WINDOWS.bat (an index version changed)')
    if not result['e5_model_files_present']:
        suggestions.append('E5 is optional and NOT installed; INSTALL_E5_V10_WINDOWS.bat downloads public model')
    result['next_steps']=suggestions
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--json',type=Path)
    args=p.parse_args()
    report=inspect(ROOT)
    rendered=json.dumps(report,ensure_ascii=False,indent=2)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True)
        args.json.write_text(rendered,encoding='utf-8')

if __name__=='__main__':main()
