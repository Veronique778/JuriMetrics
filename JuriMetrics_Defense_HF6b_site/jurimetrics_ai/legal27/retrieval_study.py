"""V27 · Дослідження JM-Retrieval на реальних документах (протокол — legal27.retrieval). Вибір — лише за валідацією."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import semantic as S
from jurimetrics_ai.legal27 import retrieval as R


def run(docs: list[dict], analysis: dict, encoder_path: Path, out: Path, *, tok, bi_steps: int = 2000, bi_budget_s: float = 2700,
        cross_steps: int = 1500, cross_budget_s: float = 2400, log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    R.attach_meta(docs, analysis)
    split = np.array([d['split'] for d in docs])
    is_test = split == 'test'
    qv = np.array([i for i in np.flatnonzero(split == 'val') if docs[i].get('norm')])
    qt = np.array([i for i in np.flatnonzero(split == 'test') if docs[i].get('norm')])
    tr = np.flatnonzero(split == 'train')
    res = {'queries': {'val': int(len(qv)), 'test': int(len(qt))}, 'corpus': len(docs), 'encoder_base': str(encoder_path),
           'relevance': '3 — та сама норма і результат; 2 — та сама норма; 1 — та сама категорія; 0 — інше (з текстів, правила)',
           'methods': {}, 'speed_ms_per_query': {}, 'selection': {}}
    per, sc, rk_all = {}, {}, {}

    def ev(name, Sv, St, **extra):
        v = R.graded_metrics(Sv, qv, docs, exclude_mask=is_test)
        t = R.graded_metrics(St, qt, docs)
        res['methods'][name] = {'val': v['mean'], 'test': t['mean'], **extra}
        # top-10 тестових запитів — для експертної оцінки пар (legal27.pair_judgments, pooling)
        top = np.argsort(-St, axis=1)[:, :11]
        rk_all[name] = {str(docs[qi]['doc_id']): [str(docs[j]['doc_id']) for j in top[r] if j != qi][:10]
                        for r, qi in enumerate(qt)}
        (out / 'rankings_test_top10.json').write_text(json.dumps(rk_all, ensure_ascii=False), encoding='utf-8')
        per[name] = t['_per']
        sc[name] = (Sv, St)
        log(f'  {name:<34} val nDCG@10g {v["mean"].get("nDCG@10_graded")}  test nDCG@10g {t["mean"].get("nDCG@10_graded")}  '
            f'P@10(норма) {t["mean"].get("P@10_norm")}  збіг обставин {t["mean"].get("facts_jaccard@10")}')
        (out / 'retrieval27.json').write_text(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1, default=float),
                                              encoding='utf-8')
    bm = S.LexicalIndex('bm25').fit([d['stems'] for d in docs])
    t0 = time.time()
    Sv = np.vstack([bm.scores(docs[i]['qstems']) for i in qv])
    St = np.vstack([bm.scores(docs[i]['qstems']) for i in qt])
    res['speed_ms_per_query']['bm25'] = round((time.time() - t0) * 1000 / (len(qv) + len(qt)), 2)
    ev('bm25', Sv, St, family='математичний алгоритм')

    def dense(model, tag):
        t0 = time.time()
        E = S.embed_docs(model, [d['wins'] for d in docs])
        t1 = time.time()
        Qv = S.embed_docs(model, [[docs[i]['qwin']] for i in qv])
        Qt = S.embed_docs(model, [[docs[i]['qwin']] for i in qt])
        res['speed_ms_per_query'][tag] = round((time.time() - t1) * 1000 / (len(qv) + len(qt)), 2)
        res.setdefault('index_build_s', {})[tag] = round(t1 - t0, 1)
        return E, Qv @ E.T, Qt @ E.T
    import torch
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    base, _ = S.load_encoder(encoder_path)
    torch.manual_seed(1)
    rnd = JMEncoder(**base.cfg)
    _, Sv, St = dense(rnd, 'random_init')
    ev('dense_random_init', Sv, St, family='КОНТРОЛЬ: випадкові ваги')
    _, Sv, St = dense(base, 'dense_base')
    ev('dense_base', Sv, St, family='енкодер JM-Language (база)')
    trip = R.hard_negatives(docs, tr, bm)
    res['hard_negative_anchors'] = len(trip)
    vset = qv[:300]

    def val_fn(m):
        E = S.embed_docs(m, [d['wins'][:4] for d in docs])
        Q = S.embed_docs(m, [[docs[i]['qwin']] for i in vset])
        return R.graded_metrics(Q @ E.T, vset, docs, exclude_mask=is_test)['mean'].get('nDCG@10_graded', 0.0)
    bi = R.train_biencoder(encoder_path, docs, trip, out / 'bi', val_fn=val_fn, steps=bi_steps, time_budget_s=bi_budget_s, log=log)
    res['biencoder_training'] = {k: v for k, v in bi.items()}
    bim, _ = S.load_encoder(out / 'bi' / 'bi_best.pt')
    Ebi, Sv, St = dense(bim, 'biencoder')
    ev('biencoder_hardneg', Sv, St, family='bi-encoder: та сама норма + жорсткі негативи BM25')
    np.save(out / 'bi' / 'corpus_embeddings.npy', Ebi.astype(np.float16))
    neural = max(('dense_base', 'biencoder_hardneg'), key=lambda m: res['methods'][m]['val'].get('nDCG@10_graded', 0))
    best_w = None
    for w in (0.5, 1.0, 2.0):
        v = R.graded_metrics(S.rrf(sc['bm25'][0], sc[neural][0], weights=[1.0, w]), qv, docs, exclude_mask=is_test)['mean'].get('nDCG@10_graded', 0)
        res['selection'].setdefault('hybrid_weight_val', {})[str(w)] = round(v, 4)
        best_w = (v, w) if best_w is None or v > best_w[0] else best_w
    w = best_w[1]
    Hv = S.rrf(sc['bm25'][0], sc[neural][0], weights=[1.0, w])
    Ht = S.rrf(sc['bm25'][1], sc[neural][1], weights=[1.0, w])
    ev(f'hybrid_bm25+{neural}', Hv, Ht, family='гібрид RRF', weight=w)
    ev('hybrid_bm25+random_init', S.rrf(sc['bm25'][0], sc['dense_random_init'][0], weights=[1.0, w]),
       S.rrf(sc['bm25'][1], sc['dense_random_init'][1], weights=[1.0, w]), family='КОНТРОЛЬ: гібрид з випадковими вагами', control=True)
    cr = R.train_cross(out / 'bi' / 'bi_best.pt' if neural == 'biencoder_hardneg' else encoder_path, docs, trip, out / 'cross',
                       steps=cross_steps, time_budget_s=cross_budget_s, log=log)
    res['cross_training'] = cr
    import torch as T
    st = T.load(out / 'cross' / 'cross.pt', map_location='cpu', weights_only=False)
    cm = R.CrossEncoder(JMEncoder(**st['cfg']))
    cm.load_state_dict(st['state_dict'])
    t0 = time.time()
    Rv = R.rerank(cm, docs, qv, Hv, exclude_mask=is_test)
    Rt = R.rerank(cm, docs, qt, Ht)
    res['speed_ms_per_query']['cross_rerank_top30'] = round((time.time() - t0) * 1000 / (len(qv) + len(qt)), 2)
    ev(f'hybrid+cross_rerank', Rv, Rt, family='гібрид + cross-encoder (top-30)')
    cands = [m for m in res['methods'] if not res['methods'][m].get('control') and m not in ('bm25', 'dense_random_init')]
    chosen = max(cands, key=lambda m: res['methods'][m]['val'].get('nDCG@10_graded', 0))
    res['chosen_by_validation'] = chosen
    ctrl = 'hybrid_bm25+random_init' if chosen.startswith('hybrid') else 'dense_random_init'
    a = per[chosen]['nDCG@10_graded']
    res['test_comparison'] = {'chosen': chosen, 'vs_bm25': S.paired_ci(a, per['bm25']['nDCG@10_graded']),
                              'vs_random_weights_control': S.paired_ci(a, per[ctrl]['nDCG@10_graded']), 'control': ctrl,
                              'biencoder_vs_base': S.paired_ci(per['biencoder_hardneg']['nDCG@10_graded'], per['dense_base']['nDCG@10_graded'])}
    # стабільність: той самий документ-запит, інший реальний фрагмент (друге вікно)
    alt = [docs[i]['wins'][1] if len(docs[i]['wins']) > 1 else docs[i]['qwin'] for i in qt]
    Qa = S.embed_docs(bim, [[w_] for w_ in alt])
    res['stability_jaccard@10_two_fragments'] = {'biencoder': R.stability(sc['biencoder_hardneg'][1], Qa @ Ebi.T)}
    from jurimetrics_ai.legal23.neural23 import stems_of
    alt_st = np.vstack([bm.scores(stems_of(tok.decode(w_))) for w_ in alt])
    res['stability_jaccard@10_two_fragments']['bm25'] = R.stability(sc['bm25'][1], alt_st)
    # суперечливі позиції серед top-20 обраного методу
    Sel = sc[chosen][1]
    found, ex = 0, []
    for k, qi in enumerate(qt):
        c = R.contradictions(int(qi), np.argsort(-np.where(np.arange(len(docs)) == qi, -np.inf, Sel[k])), docs)
        if c:
            found += 1
            if len(ex) < 10:
                ex.append({'query': docs[qi]['doc_id'], 'pairs': c[:3]})
    res['contradictions'] = {'queries_with_contradiction_in_top20': found, 'share': round(found / max(1, len(qt)), 4), 'examples': ex,
                             'note': 'пари рішень з тією самою основною нормою і протилежними результатами (правилова розмітка) — '
                                     'кандидати для експертного аналізу, не доведена суперечність практики'}
    (out / 'retrieval27.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    return res
