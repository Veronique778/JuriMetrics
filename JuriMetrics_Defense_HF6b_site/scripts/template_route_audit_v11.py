#!/usr/bin/env python3
"""Static lint for Django URL tag targets / static paths.

Not a substitute for Django reverse() and HTTP integration tests.
"""
from __future__ import annotations
from pathlib import Path
import json
import re
ROOT=Path(__file__).resolve().parents[1]


def scan(root=ROOT):
    registered=set()
    for path in list((root/'apps').rglob('urls.py')) + [root/'config'/'urls.py']:
        registered.update(re.findall(r'\bname\s*=\s*[\'\"]([^\'\"]+)[\'\"]',path.read_text(encoding='utf-8')))
    registered.update(('admin:index','admin:login','admin:auth_user_changelist','logout'))
    missing=[]
    scanned=0
    for folder in (root/'templates',root/'apps'):
        for path in folder.rglob('*.html'):
            scanned+=1
            body=path.read_text(encoding='utf-8')
            for name in re.findall(r'{%\s*url\s+[\'\"]([^\'\"]+)',body):
                if name not in registered and name.split(':')[-1] not in registered:
                    missing.append({'file':str(path.relative_to(root)),'route':name})
            for name in re.findall(r'{%\s*static\s+[\'\"]([^\'\"]+)[\'\"]',body):
                if not (root/'static'/name).exists():
                    missing.append({'file':str(path.relative_to(root)),'static':name})
    return {'templates_scanned':scanned,'registered_named_routes':len(registered),
            'problems':missing,'caution':'Static lint only; run Django URL resolver + HTTP tests on Windows.'}

if __name__=='__main__':
    result=scan()
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(1 if result['problems'] else 0)
