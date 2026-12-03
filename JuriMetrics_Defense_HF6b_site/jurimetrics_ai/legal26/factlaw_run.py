"""V26.2 P2: запуск дослідження JM-FactLaw на вивантаженому чистому корпусі (лише читання)."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import factlaw_study as FS


def paired_from_candidate(export_path: Path, candidate_dir: Path) -> dict:
    """Парні коректності кандидата й TF-IDF-центроїда на ТОМУ САМОМУ тесті кандидата (для розрахунку розміру тесту;
    цей тест уже використано — для нової перевірки потрібні нові документи)."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.deep_kinds import Loaded
    meta = json.loads((candidate_dir / 'meta.json').read_text(encoding='utf-8'))
    man = json.loads((candidate_dir / 'dataset_manifest.json').read_text(encoding='utf-8'))
    m = Loaded(candidate_dir, meta)
    want = {p: {str(x['doc_id']): x['label'] for x in man[p]} for p in ('train', 'test')}
    st = {}
    for r in FS.read_export(export_path):
        d = str(r['doc_id'])
        if d in want['train'] or d in want['test']:
            st[d] = nn.stems_of(factlaw.facts_of(r['text']))
    classes = m.classes
    cidx = {c: i for i, c in enumerate(classes)}
    idf = nn._idf([st[d] for d in want['train'] if d in st])
    cent = defaultdict(lambda: defaultdict(float))
    for d, lb in want['train'].items():
        if d in st:
            for t, x in nn._tfidf_vec(st[d], idf).items():
                cent[lb][t] += x
    for v in cent.values():
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in v:
            v[t] /= n
    cm, cb, has_title = [], [], []
    titles = FS.article_titles()
    for d, lb in want['test'].items():
        if d not in st or lb not in cidx:
            continue
        p = m.proba(st[d])
        cm.append(int(classes[int(np.argmax(p))] == lb))
        ts = set(FS._content(nn.stems_of(titles.get(lb, ''))))
        has_title.append(int(len(ts) >= 2 and ts <= set(st[d])))
        q = nn._tfidf_vec(st[d], idf)
        best = max(cent, key=lambda c: sum(x * cent[c].get(t, 0.0) for t, x in q.items()))
        cb.append(int(best == lb))
    ht = np.array(has_title, bool)
    cmn, cbn = np.array(cm), np.array(cb)
    eff = {'with_target_title_words': {'n': int(ht.sum()), 'acc_model': round(float(cmn[ht].mean()), 4) if ht.any() else None,
                                       'acc_tfidf': round(float(cbn[ht].mean()), 4) if ht.any() else None},
           'without': {'n': int((~ht).sum()), 'acc_model': round(float(cmn[~ht].mean()), 4) if (~ht).any() else None,
                       'acc_tfidf': round(float(cbn[~ht].mean()), 4) if (~ht).any() else None}}
    return {'model': cm, 'base': cb, 'n': len(cm), 'acc_model': round(float(np.mean(cm)), 4), 'acc_base': round(float(np.mean(cb)), 4),
            'title_words_effect': eff}


def run(export_path: Path, out: Path, *, candidate_dir: Path | None = None, categories: dict | None = None, log=print) -> dict:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recs = list(FS.read_export(export_path))
    log(f'FactLaw-дослідження: {len(recs)} документів у корпусі')
    titles = FS.article_titles()
    leak_prod = FS.leakage_audit(recs, titles=titles, categories=categories, prep='production')
    leak_new = FS.leakage_audit(recs, titles=titles, categories=categories, prep=FS.PREP_VERSION)
    log(f'  витік (production): {leak_prod["counts"]}')
    log(f'  витік (v262): {leak_new["counts"]}')
    bias = FS.bias_audit(recs, candidate_dir=candidate_dir)
    log(f'  результати справ: {bias["outcomes"]}')
    power, paired = None, None
    if candidate_dir is not None:
        paired = paired_from_candidate(export_path, candidate_dir)
        power = FS.paired_power(paired['model'], paired['base'])
        log(f'  парні дані: n={paired["n"]}, acc {paired["acc_model"]} vs TF-IDF {paired["acc_base"]}; потрібний n: {power["required_n"]}')
    elig = (bias['outcomes'] or {}).get('conviction_single', 0)
    target = None
    if power:
        r = power['required_n']['power_0.8']['if_true_delta_0.01']
        target = int(r) if r != math.inf else None
    res = {'leakage_production': leak_prod, 'leakage_v262': leak_new, 'bias': bias, 'paired_current_test': (
        {k: v for k, v in paired.items() if k not in ('model', 'base')} if paired else None), 'power': power,
        'eligible_single_conviction_docs_now': elig,
        'corpus_needed_note': (None if not target else
                               f'для тесту ≥ {target} документів (20 % вибірки) потрібно ≈ {target * 5} придатних документів; '
                               f'зараз їх {elig} (до вилучення малих класів і дублікатів)'),
        'seconds': round(time.time() - t0, 1)}
    if target:
        import hashlib
        res['protocol'] = FS.protocol(out, power=power, leakage=leak_new, bias=bias, target_test_n=target,
                                      corpus_sha256=hashlib.sha256(Path(export_path).read_bytes()).hexdigest())
    (out / 'factlaw_study.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    log(f'FactLaw-дослідження завершено за {res["seconds"]} с → {out}')
    return res
