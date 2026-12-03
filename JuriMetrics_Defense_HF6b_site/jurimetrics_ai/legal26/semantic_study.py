"""V26.3 · Дослідження семантичного пошуку L4: BM25 / TF-IDF / випадкові ваги / MLM-енкодер / контрастно донавчений
енкодер / гібрид (RRF) на тих самих підтверджених документах і тих самих запитах. Протокол — legal26.semantic.

Запит = вікно ≈126 підслів з початку мотивувальної частини документа (обставини), маскування neural23.mask_text.
Корпус пошуку = усі документи чистого поділу JM-Category (train ∪ val ∪ test) без самого запиту.
Валідація: запити val, корпус без тестових документів. Тест: запити test, повний корпус. Вибір — лише за валідацією.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import semantic as S

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None


def _load(export_path, manifest):
    want = {}
    for p in ('train', 'val', 'test'):
        for x in manifest[p]:
            want[str(x['doc_id'])] = (p, x['label'], x.get('text_sha256'))
    docs = {}
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            d = str(r['doc_id'])
            if d in want:
                docs[d] = {'doc_id': d, 'split': want[d][0], 'label': want[d][1], 'text': r['text'],
                           'sha_ok': (want[d][2] is None or want[d][2] == r.get('text_sha256'))}
    order = [d for p in ('train', 'val', 'test') for d in (str(x['doc_id']) for x in manifest[p]) if d in docs]
    return [docs[d] for d in order]


def prepare(work_lm: Path, export_path: Path, manifest: dict, *, log=print):
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.language.probe_study import windows_of
    from jurimetrics_ai.legal26.language.tokenizer import BPE
    tok = BPE.load(Path(work_lm) / 'tokenizer.json')
    docs = _load(export_path, manifest)
    bad_sha = [d['doc_id'] for d in docs if not d['sha_ok']]
    if bad_sha:
        raise ValueError(f'хеш тексту не збігається з маніфестом: {len(bad_sha)} документів')
    t0 = time.time()
    for i, d in enumerate(docs):
        w = windows_of(d['text'], tok)
        d['wins'] = w['spread8']
        d['qwin'] = w['motive'][0]
        d['tokens'] = w['_all']
        d['stems'] = nn.stems_of(d['text'])
        d['qstems'] = nn.stems_of(tok.decode(d['qwin']))
        d.pop('text')
        if (i + 1) % 1000 == 0:
            log(f'  підготовлено {i + 1}/{len(docs)} документів ({time.time() - t0:.0f} с)')
    return tok, docs


def _sel(docs, split):
    return np.array([i for i, d in enumerate(docs) if d['split'] == split])


def _qvecs(model, docs, idx, layer=-1):
    return S.embed_docs(model, [[docs[i]['qwin']] for i in idx], layer=layer)


def run(work_lm: Path, export_path: Path, manifest: dict, out: Path, *, steps: int = 3000, time_budget_s: float = 3600,
        batch: int = 32, resume: bool = True, contrastive_from_random: bool = False, log=print) -> dict:
    """contrastive_from_random=True — додатковий контроль: те саме контрастне навчання з ВИПАДКОВОЇ ініціалізації (без MLM),
    той самий бюджет; показує, чи потрібне самокероване передтренування MLM."""
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    from jurimetrics_ai.legal26.language.probe_study import layer_means
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok, docs = prepare(work_lm, export_path, manifest, log=log)
    labels = np.array([d['label'] for d in docs])
    is_test = np.array([d['split'] == 'test' for d in docs])
    q_val, q_test = _sel(docs, 'val'), _sel(docs, 'test')
    res = {'version': S.VERSION, 'protocol': S.CRITERIA, 'corpus_docs': len(docs), 'queries': {'val': len(q_val), 'test': len(q_test)},
           'relevance': 'та сама офіційна категорія ЄДРСР (проксі з метаданих, не експертні судження)',
           'query': 'вікно ≈126 підслів з початку мотивувальної частини (маскування як у JM-Category)',
           'methods': {}, 'selection': {}}

    def save():
        (out / 'semantic_study.json').write_text(json.dumps({k: v for k, v in res.items() if not k.startswith('_')},
                                                            ensure_ascii=False, indent=1), encoding='utf-8')

    def ev(Sm_val, Sm_test, name, **extra):
        v = S.rank_metrics(Sm_val, labels[q_val], labels, self_idx=q_val, exclude_mask=is_test)
        t = S.rank_metrics(Sm_test, labels[q_test], labels, self_idx=q_test)
        res['methods'][name] = {'val': v['mean'], 'test': t['mean'], 'n_queries': {'val': v['n_queries'], 'test': t['n_queries']}, **extra}
        per[name] = (v['_per'], t['_per'])
        log(f'  {name:<45} val nDCG@10 {v["mean"]["nDCG@10"]:.4f}   test nDCG@10 {t["mean"]["nDCG@10"]:.4f}  P@10 {t["mean"]["P@10"]:.4f}  MRR {t["mean"]["MRR@100"]:.4f}')
        save()
    per, scores = {}, {}
    # лексичні
    for kind in ('bm25', 'tfidf'):
        ix = S.LexicalIndex(kind).fit([d['stems'] for d in docs])
        Sv = np.vstack([ix.scores(docs[i]['qstems']) for i in q_val])
        St = np.vstack([ix.scores(docs[i]['qstems']) for i in q_test])
        scores[kind] = (Sv, St)
        ev(Sv, St, kind, family='лексичний (математичний алгоритм)')
    # енкодери: випадкові ваги і MLM (вибір шару за валідацією)
    mlm, st = S.load_encoder(Path(work_lm) / 'encoder.pt')
    torch.manual_seed(1)
    rnd = JMEncoder(**mlm.cfg)
    for name, model in (('random_init', rnd), ('mlm', mlm)):
        flat, owner = [], []
        for i, d in enumerate(docs):
            for w in d['wins']:
                flat.append(w)
                owner.append(i)
        H = layer_means(model, flat)
        owner = np.asarray(owner)
        A = np.zeros((len(docs),) + H.shape[1:], dtype=np.float32)
        np.add.at(A, owner, H)
        A /= np.bincount(owner, minlength=len(docs))[:, None, None]
        Qv = layer_means(model, [docs[i]['qwin'] for i in q_val])
        Qt = layer_means(model, [docs[i]['qwin'] for i in q_test])
        best = None
        for li in range(A.shape[1]):
            def nz(X):
                return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
            E, qv, qt = nz(A[:, li]), nz(Qv[:, li]), nz(Qt[:, li])
            Sv, St = qv @ E.T, qt @ E.T
            v = S.rank_metrics(Sv, labels[q_val], labels, self_idx=q_val, exclude_mask=is_test)['mean']['nDCG@10']
            res['selection'].setdefault(f'{name}_layer_val_ndcg10', {})[str(li)] = round(v, 4)
            if best is None or v > best[0]:
                best = (v, li, Sv, St)
        v, li, Sv, St = best
        scores[name] = (Sv, St)
        ev(Sv, St, name, family='енкодер JM-Language', layer=int(li), step=int(st.get('step') or 0) if name == 'mlm' else 0)
        res['selection'][f'{name}_layer'] = int(li)
    # контрастне донавчення (лише train), вибір контрольної точки за валідацією
    tr = _sel(docs, 'train')
    val_corpus = np.concatenate([_sel(docs, 'val'), tr[np.random.default_rng(3).permutation(len(tr))[:2000]]])
    vc_labels = labels[val_corpus]
    vc_self = {int(j): k for k, j in enumerate(val_corpus)}

    def val_fn(model):
        E = S.embed_docs(model, [docs[i]['wins'][:4] for i in val_corpus])
        Q = _qvecs(model, docs, q_val)
        return S.rank_metrics(Q @ E.T, labels[q_val], vc_labels, self_idx=[vc_self.get(int(i), -1) for i in q_val])['mean']['nDCG@10']
    model, _ = S.load_encoder(Path(work_lm) / 'encoder.pt')
    ct = S.contrastive_train(model, [docs[i]['tokens'] for i in tr], out / 'contrastive', val_fn=val_fn, steps=steps,
                             batch=batch, time_budget_s=time_budget_s, resume=resume, log=log)
    res['contrastive_training'] = ct
    best_p = out / 'contrastive' / 'best.pt'
    if best_p.is_file():
        model, bst = S.load_encoder(best_p)
        E = S.embed_docs(model, [d['wins'] for d in docs])
        Sv, St = _qvecs(model, docs, q_val) @ E.T, _qvecs(model, docs, q_test) @ E.T
        scores['contrastive'] = (Sv, St)
        ev(Sv, St, 'contrastive', family='енкодер JM-Language + контрастне донавчення', step=int(bst.get('step') or 0))
        np.save(out / 'contrastive' / 'corpus_embeddings.npy', E.astype(np.float16))
    if contrastive_from_random:
        torch.manual_seed(1)
        rmodel = JMEncoder(**mlm.cfg)
        ctr = S.contrastive_train(rmodel, [docs[i]['tokens'] for i in tr], out / 'contrastive_random_init', val_fn=val_fn,
                                  steps=steps, batch=batch, time_budget_s=time_budget_s, resume=resume, log=log)
        res['contrastive_from_random_training'] = ctr
        bp = out / 'contrastive_random_init' / 'best.pt'
        if bp.is_file():
            rm, rst = S.load_encoder(bp)
            E = S.embed_docs(rm, [d['wins'] for d in docs])
            Sv, St = _qvecs(rm, docs, q_val) @ E.T, _qvecs(rm, docs, q_test) @ E.T
            ev(Sv, St, 'contrastive_from_random_init', family='КОНТРОЛЬ: контрастне навчання без MLM-передтренування',
               step=int(rst.get('step') or 0), control=True)
    # гібриди: вага за валідацією
    neural = max([m for m in ('mlm', 'contrastive') if m in scores], key=lambda m: res['methods'][m]['val']['nDCG@10'])
    best = None
    for w in (0.5, 1.0, 2.0):
        Hv = S.rrf(scores['bm25'][0], scores[neural][0], weights=[1.0, w])
        v = S.rank_metrics(Hv, labels[q_val], labels, self_idx=q_val, exclude_mask=is_test)['mean']['nDCG@10']
        res['selection'].setdefault('hybrid_weight_val_ndcg10', {})[str(w)] = round(v, 4)
        if best is None or v > best[0]:
            best = (v, w)
    w = best[1]
    ev(S.rrf(scores['bm25'][0], scores[neural][0], weights=[1.0, w]), S.rrf(scores['bm25'][1], scores[neural][1], weights=[1.0, w]),
       f'hybrid_bm25+{neural}', family='гібрид RRF (математичне поєднання рангів)', weight=w)
    # КОНТРОЛЬ для гібрида: той самий гібрид із ВИПАДКОВИМИ вагами енкодера (інакше «перевагу над випадковими вагами»
    # давав би сам BM25 у складі гібрида)
    ev(S.rrf(scores['bm25'][0], scores['random_init'][0], weights=[1.0, w]),
       S.rrf(scores['bm25'][1], scores['random_init'][1], weights=[1.0, w]),
       'hybrid_bm25+random_init', family='КОНТРОЛЬ: гібрид з випадковими вагами енкодера', weight=w, control=True)
    # вибір кандидата за валідацією; тест — лише звітування з ДІ
    cands = [m for m in res['methods'] if m not in ('bm25', 'tfidf', 'random_init') and not res['methods'][m].get('control')]
    chosen = max(cands, key=lambda m: res['methods'][m]['val']['nDCG@10'])
    res['chosen_by_validation'] = chosen
    t_ch = per[chosen][1]['nDCG@10']
    ctrl = 'hybrid_bm25+random_init' if chosen.startswith('hybrid') else 'random_init'
    res['test_comparison'] = {
        'chosen': chosen, 'random_weights_control': ctrl,
        'vs_bm25': S.paired_ci(t_ch, per['bm25'][1]['nDCG@10']),
        'vs_tfidf': S.paired_ci(t_ch, per['tfidf'][1]['nDCG@10']),
        'vs_random_init': S.paired_ci(t_ch, per[ctrl][1]['nDCG@10']),
        'mlm_vs_random_init': S.paired_ci(per['mlm'][1]['nDCG@10'], per['random_init'][1]['nDCG@10']),
    }
    if 'contrastive' in per:
        res['test_comparison']['contrastive_vs_mlm'] = S.paired_ci(per['contrastive'][1]['nDCG@10'], per['mlm'][1]['nDCG@10'])
    if 'contrastive' in per and 'contrastive_from_random_init' in per:
        res['test_comparison']['mlm_pretraining_effect'] = S.paired_ci(per['contrastive'][1]['nDCG@10'],
                                                                       per['contrastive_from_random_init'][1]['nDCG@10'])
    res['decision'] = S.decide(res['test_comparison'])
    res['seconds'] = round(time.time() - t0, 1)
    save()
    (out / 'semantic_study.md').write_text(to_md(res), encoding='utf-8')
    return res


def to_md(res: dict) -> str:
    L = ['# JM-Semantic · дослідження семантичного пошуку L4 (V26.3)', '',
         f'Корпус: {res["corpus_docs"]} підтверджених документів; запитів: {res["queries"]}.',
         f'Релевантність: {res["relevance"]}. Запит: {res["query"]}.', '',
         '| Метод | тип | val nDCG@10 | test nDCG@10 | test P@1 | test P@10 | test R@100 | test MRR@100 | test MAP@100 |',
         '|---|---|---|---|---|---|---|---|---|']
    for n, m in res['methods'].items():
        t = m['test']
        L.append(f'| {n} | {m.get("family", "")} | {m["val"]["nDCG@10"]} | {t["nDCG@10"]} | {t["P@1"]} | {t["P@10"]} | '
                 f'{t["R@100"]} | {t["MRR@100"]} | {t["MAP@100"]} |')
    L += ['', f'Обрано за валідацією: **{res.get("chosen_by_validation")}**', '', '## Порівняння на тесті (парний бутстреп, nDCG@10)', '']
    for k, v in (res.get('test_comparison') or {}).items():
        if isinstance(v, dict):
            L.append(f'- {k}: різниця {v["diff"]}, 95 % ДІ {v["ci95"]}')
    d = res.get('decision') or {}
    L += ['', f'## Рішення за критеріями: {"АКТИВУВАННЯ ДОПУСТИМЕ" if d.get("activate") else "НЕ АКТИВУВАТИ"}',
          f'{d.get("reason") or ""}', '', f'Контрастне навчання: {json.dumps({k: v for k, v in (res.get("contrastive_training") or {}).items() if k != "history"}, ensure_ascii=False)}',
          '', f'Вибори за валідацією: {json.dumps(res.get("selection"), ensure_ascii=False)}']
    return '\n'.join(L) + '\n'
