#!/usr/bin/env python3
"""Opt-in smoke test against ONLY the local running Java analytics service.

Uses clearly synthetic observations and does not write to database.
"""
import json
import sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE='http://127.0.0.1:8081'


def run():
    with urlopen(BASE+'/api/v1/health', timeout=3) as resp:
        data=json.load(resp)
    if data.get('status') != 'ok' or data.get('methodologyVersion') != '1.0.0':
        raise RuntimeError(f'Incompatible Java health response: {data}')
    cases=[]
    for i,outcome in enumerate(('SYNTHETIC 3 years','SYNTHETIC 2 years'),1):
        cases.append({'id':f'SYN-V11-{i}','article':'TEST-ROAD','articlePart':'1',
                      'category':'fictional collision','proceduralContext':'fictional first instance',
                      'circumstances':{'event':'collision_person','crosswalk':'yes'},
                      'outcome':outcome,'isSynthetic':True})
    body={'methodologyVersion':'1.0.0','similarityThreshold':0.8,'cases':cases}
    req=Request(BASE+'/api/v1/analytics/analyze',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json'},method='POST')
    with urlopen(req, timeout=7) as resp:
        result=json.load(resp)
    if result.get('sampleSize')!=2 or result.get('status')!='completed':
        raise RuntimeError(f'Java analysis invalid: {result}')
    print(json.dumps({'health':data,'analysis_status':result['status'],
                      'sampleSize':result['sampleSize'],
                      'eligibleSampleSize':result.get('eligibleSampleSize'),
                      'methodologyVersion':result['methodologyVersion'],
                      'note':'Synthetic HTTP integration test, NOT real legal validation.'},
                      ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':
    try:
        sys.exit(run())
    except (OSError, ValueError, RuntimeError, HTTPError, URLError) as exc:
        print('Java smoke FAILED:', exc, file=sys.stderr)
        print('Run START_JAVA_WINDOWS.bat in another terminal.', file=sys.stderr)
        sys.exit(2)
