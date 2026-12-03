"""JuriMetrics V27 — дослідницькі команди (база лише читається; нічого не активується; нічого не завантажується).

  extract      --export E --out O                       результати / норми / обставини з повних текстів (правила legal22)
  jui          --analysis O/analysis_v27.jsonl --out O   JUI-27: чотири величини окремо, межі Манскі, аудит JUI v22
  reasoning    --analysis … --manifest M --out O         JM-Reasoning: наївний Байєс P(норма | обставини), калібрування, тест
  factlaw-ml   --export E --manifest M --out O           багатоміткова FactLaw + конформне утримання (лише DEV / val)
  corpus-plan  --profile P --out O                       план масштабування корпусу (лише підрахунок)
  multitask    --lm L --export E --manifest M --out O [--hours 1]     MLM + InfoNCE з енкодера L
  generator    --lm L --out O [--hours 1]                  дослідницький генератор (перплексія), не для відповідей
  lm-eval      --lm L --export E --manifest M --out O --enc назва=шлях …   набір оцінювання енкодерів
  retrieval    --lm L --encoder шлях --analysis … --export E --manifest M --out O [--hours 0.75]
Коди виходу: 0 — виконано; 1 — помилка; 20 — передумова не виконана; 30 — навчено (нічого не активовано).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _log(s):
    print(s, flush=True)


def _docs(lm: Path, export: Path, man: dict, cache: Path):
    from jurimetrics_ai.legal26 import semantic_study as SS
    if cache.is_file():
        return pickle.loads(cache.read_bytes())
    tok, docs = SS.prepare(lm, export, man, log=_log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps((tok, docs)))
    return tok, docs


def extract(export: Path, out: Path) -> int:
    import gzip
    from jurimetrics_ai.legal22.pipeline import Pipeline
    p = Pipeline(None)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(export, 'rt', encoding='utf-8') as f, open(out / 'analysis_v27.jsonl', 'w', encoding='utf-8') as g:
        for line in f:
            r = json.loads(line)
            o = p.analyze(r['text'], meta={'court_name': r.get('court')})
            oc = o['outcome']
            g.write(json.dumps({'id': r['id'], 'doc_id': r['doc_id'], 'case': r['case'], 'category_code': r['category'],
                                'justice_kind': r['justice_kind'], 'form': r['form'], 'court': r['court'], 'date': r['date'],
                                'text_sha256': r['text_sha256'], 'jm_category': o.get('category'), 'instance': o.get('instance'),
                                'outcome_code': oc.get('code'), 'outcome_group': oc.get('group'), 'outcome_final': oc.get('final'),
                                'norms': [[x['code'], x['article'], x['part'], x['role']] for x in o['norms']][:20],
                                'states': {k: v.get('status') for k, v in (o.get('states') or {}).items()}}, ensure_ascii=False) + '\n')
            n += 1
            if n % 1000 == 0:
                _log(f'  витяг: {n}')
    _log(f'  витяг завершено: {n} документів')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['extract', 'jui', 'reasoning', 'factlaw-ml', 'corpus-plan', 'multitask', 'generator', 'lm-eval',
                                    'retrieval'])
    for k in ('export', 'out', 'analysis', 'manifest', 'profile', 'lm', 'encoder'):
        ap.add_argument(f'--{k}', type=Path)
    ap.add_argument('--hours', type=float, default=1.0)
    ap.add_argument('--enc', action='append', default=[])
    a = ap.parse_args(argv)
    man = json.loads(a.manifest.read_text(encoding='utf-8')) if a.manifest else None
    if a.cmd == 'extract':
        return extract(a.export, a.out)
    if a.cmd == 'jui':
        from jurimetrics_ai.legal27 import jui_study as J
        J.run(a.analysis, a.out, B=500)
        return 0
    if a.cmd == 'reasoning':
        import numpy as np
        from jurimetrics_ai.legal27 import jui_study as J
        from jurimetrics_ai.legal27 import reasoning as R
        from jurimetrics_ai.legal27 import uncertainty_core as U
        rows = J.load(a.analysis)
        sp = {str(x['doc_id']): p for p in ('train', 'val', 'test') for x in man[p]}
        part = {p: [r for r in rows if sp.get(str(r['doc_id'])) == p] for p in ('train', 'val', 'test')}
        m = R.NormModel().fit(part['train'])
        T = m.calibrate(part['val'])
        names = list(m.norms)
        P, Y = [], []
        for r in part['test']:
            nm = J.primary_norm(r)
            fy = {k for k, v in J.facts_of(r).items() if v == 'так'}
            if r.get('instance') != 'first' or nm not in m.norms or not fy:
                continue
            p = m.log_post(fy)
            P.append([p.get(n, 0) for n in names])
            Y.append(names.index(nm))
        P, Y = np.array(P), np.array(Y)
        top3 = float((np.argsort(-P, 1)[:, :3] == Y[:, None]).any(1).mean()) if len(Y) else None
        from collections import Counter
        c = Counter(J.primary_norm(r) for r in part['train'] if r.get('instance') == 'first' and J.primary_norm(r) in m.norms)
        res = {'norms': len(m.norms), 'fitted_on': m.N, 'temperature_from_val': T, 'calibrated_on_val': m.calibrated_on,
               'test_docs_with_facts': int(len(Y)), 'test': U.model_uncertainty(P, Y) if len(Y) else None, 'test_top3': round(top3, 4) if top3 else None,
               'majority_baseline_test': round(float((Y == names.index(c.most_common(1)[0][0])).mean()), 4) if len(Y) else None,
               'note': 'статистична асоціація норми з обставинами (правиловий витяг), не юридична кваліфікація'}
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'reasoning_eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
        _log(json.dumps(res, ensure_ascii=False, default=float))
        return 0
    if a.cmd == 'factlaw-ml':
        from jurimetrics_ai.legal26.factlaw_study import article_titles
        from jurimetrics_ai.legal27 import factlaw_ml as F
        docs = F.build(a.export, man, titles=article_titles(), log=_log)
        F.run(docs, a.out, log=_log)
        return 0
    if a.cmd == 'corpus-plan':
        from jurimetrics_ai.legal27 import corpus_scale as C
        import sqlite3
        db = a.profile / 'corpus_v22.sqlite3'
        con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        from jurimetrics_ai.legal24.provenance import VERIFIED_TEXT_WHERE
        n = con.execute(f'SELECT count(DISTINCT d.id) FROM decisions d JOIN source_documents s ON s.decision_id=d.id WHERE {VERIFIED_TEXT_WHERE}').fetchone()[0]
        r = C.plan(a.out, db, current_verified=int(n))
        _log(json.dumps(r['targets'], ensure_ascii=False))
        return 0
    if a.cmd == 'multitask':
        from jurimetrics_ai.legal27 import language_v2 as L
        import shutil
        tok, docs = _docs(a.lm, a.export, man, a.out.parent / 'docs_prepared.pkl')
        a.out.mkdir(parents=True, exist_ok=True)
        for n in ('tokenizer.json', 'pretrain.json'):
            if (a.lm / n).is_file():
                shutil.copy2(a.lm / n, a.out / n)
        if not (a.out / 'tokens').exists():
            shutil.copytree(a.lm / 'tokens', a.out / 'tokens')
        r = L.multitask_train(a.lm / 'encoder.pt', a.out, [d['tokens'] for d in docs if d['split'] == 'train'],
                              time_budget_s=a.hours * 3600, log=_log)
        (a.out / 'multitask.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
        return 30
    if a.cmd == 'generator':
        from jurimetrics_ai.legal27 import generator as G
        r = G.train(a.lm, a.out, time_budget_s=a.hours * 3600, log=_log)
        r['evaluation'] = G.evaluate(a.lm, a.out)
        (a.out / 'generator_result.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
        _log(json.dumps(r['evaluation'], ensure_ascii=False))
        return 30
    if a.cmd == 'lm-eval':
        from jurimetrics_ai.legal27 import language_v2 as L
        tok, docs = _docs(a.lm, a.export, man, a.out.parent / 'docs_prepared.pkl')
        encs = dict(x.split('=', 1) for x in a.enc)
        L.evaluate_suite(encs, docs, tok, a.out, log=_log)
        return 0
    if a.cmd == 'retrieval':
        from jurimetrics_ai.legal27 import jui_study as J
        from jurimetrics_ai.legal27 import retrieval_study as RS
        tok, docs = _docs(a.lm, a.export, man, a.out.parent / 'docs_prepared.pkl')
        an = {str(r['doc_id']): r for r in J.load(a.analysis)}
        RS.run(docs, an, a.encoder, a.out, tok=tok, bi_budget_s=a.hours * 3600, cross_budget_s=a.hours * 3600 * 0.8, log=_log)
        return 30
    return 1


if __name__ == '__main__':
    sys.exit(main())
