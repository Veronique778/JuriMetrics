#!/usr/bin/env python3
"""Read-only audit of official, nonofficial, synthetic, and unverified records."""
from __future__ import annotations
import argparse, json, sqlite3
from pathlib import Path

def audit(dbfile):
    p = Path(dbfile).resolve()
    if not p.is_file():
        return {'status':'missing','path':str(p),'message':'Підключіть офіційні дані ЄДРСР; нічого не створено.'}
    db = sqlite3.connect(p.as_uri()+'?mode=ro', uri=True)
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decisions'").fetchone():
            return {'status':'not_v22_corpus','path':str(p)}
        counts={level: n for level,n in db.execute('SELECT data_level, count(*) FROM decisions GROUP BY data_level')}
        valid = db.execute("SELECT count(*) FROM decisions WHERE data_level='official_metadata' AND coalesce(reg_status,'active') != 'removed'").fetchone()[0]
        verified_txt = db.execute("SELECT count(*) FROM decisions d WHERE d.data_level='official_metadata' AND d.has_text=1 "
            "AND (d.text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id AND t.status='verified'))").fetchone()[0]
        return {'status':'ok','path':str(p), 'levels':counts,'eligible_official_metadata':valid,
                'eligible_verified_text':verified_txt,'used_in_analysis':'official_metadata only; unverified texts blocked',
                'notice':'Metadata provenance is validated by local download manifest; publisher digital signature is not available.'}
    finally: db.close()

def main():
    ap=argparse.ArgumentParser(description='Read-only source audit')
    ap.add_argument('database', help='Path to corpus_v22.sqlite3')
    args=ap.parse_args()
    print(json.dumps(audit(args.database),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
