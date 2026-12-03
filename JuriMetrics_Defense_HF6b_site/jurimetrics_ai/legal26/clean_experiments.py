"""V26.1 P0/P2/P3: чисте навчання й контрольоване порівняння архітектур на ВИВАНТАЖЕНОМУ чистому корпусі.

Вхід — verified_corpus_v261.jsonl.gz (scripts/v26_models.py export): ЛИШЕ документи, що зараз проходять правило
походження. Два окремі завдання:
  * category — офіційна категорія справи за текстом рішення (як JM-Neural; ті самі правила відбору neural23.build_dataset);
  * norm     — стаття КК / КУпАП за описом обставин (як JM-FactLaw; ті самі правила відбору factlaw.build_dataset).

Протокол (зафіксовано ДО запуску):
  1. Новий незалежний поділ: одиниця — група = справа ∪ майже-дублікати (MinHash/LSH, Jaccard ≥ 0.8 на 5-шинглах основ);
     точні дублікати вилучаються. Тест не містить спільних справ / текстів / майже-дублікатів з train і val.
     category: у тест потрапляють лише групи, жоден документ яких не був у train/val активної JM-Neural (чесне порівняння з
     нею); norm: старий тест JM-FactLaw (224 документи) і їхні групи вилучено з нового поділу — лише історичне порівняння.
  2. Перевірка витоку на ВСІХ входах: посилання на статті, назви кодексів, резолютивна частина.
  3. Усі архітектури — на тих самих поділах; гіперпараметри / архітектура / ваги гібрида обираються ЛИШЕ за validation;
     вибір записується у selection.json ДО першого обчислення на тесті.
  4. Тест — одноразово; бутстреп-ДІ; рішення — тими самими критеріями neural23.decide / factlaw.decide (пороги не
     змінюються). Синтетики немає; сторонніх ваг немає.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D
from jurimetrics_ai.legal26.factlaw_experiments import (MLP, SoftmaxLR, Tfidf, _softmax, calibrate_T, ece,
                                                        full_eval, macro_f1)

SEED = 2611
SPLIT = {'category': {'test': 0.15, 'val': 0.15}, 'norm': {'test': 0.20, 'val': 0.15}}
NEAR_DUP_JACCARD = 0.8
_ART_REF = re.compile(r'\bст(?:атт[яіею]|\.)\s*\d', re.I)


# ───────────────────────── дані ─────────────────────────
def read_export(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def prepare(records, task: str, *, active_manifests: dict | None = None) -> dict:
    """Ті самі правила відбору, що в production (див. neural23.build_dataset / factlaw.build_dataset)."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    st = Counter()
    docs = []
    for r in records:
        st['exported_verified'] += 1
        if task == 'category':
            if not r.get('category'):
                st['no_category'] += 1
                continue
            if not r.get('final_form', True):
                st['procedural_excluded'] += 1
                continue
            stems = nn.stems_of(r['text'])
            if len(stems) < nn.MIN_STEMS:
                st['too_short'] += 1
                continue
            label = str(r['category'])
            inp = None
        else:
            if str(r.get('justice_kind')) not in ('2', '5'):
                st['not_criminal_or_admin'] += 1
                continue
            lab = factlaw.label_of(r['text'])
            if not lab:
                st['no_conviction_label'] += 1
                continue
            if lab['multi']:
                st['multi_article'] += 1
                continue
            inp = factlaw.facts_of(r['text'])
            stems = nn.stems_of(inp)
            if len(stems) < 15:
                st['facts_too_short'] += 1
                continue
            label = lab['label']
        # V26.1 (після реального прогону): маскування production не прибирає, напр., «КПК України» чи окремі форми «КК» —
        # такі документи не потрапляють у вибірку (виняток з даних, а не зміна ознак активних моделей)
        from jurimetrics_ai.legal24.realcheck import _CODE_REF
        if _CODE_REF.search(nn.mask_text(inp if inp is not None else r['text'])):
            st['input_code_names_excluded'] += 1
            continue
        fp = hashlib.sha256(' '.join(stems).encode('utf-8')).hexdigest()
        docs.append({'id': r['id'], 'doc_id': str(r['doc_id']), 'case': r['case'], 'label': label, 'stems': stems, 'fp': fp,
                     'sha': r.get('text_sha256'), 'input': inp, 'splits_current': r.get('splits_current') or {}})
    seen, uniq = set(), []
    for d in sorted(docs, key=lambda d: d['id']):
        if d['fp'] in seen:
            st['exact_duplicates'] += 1
            continue
        seen.add(d['fp'])
        uniq.append(d)
    from jurimetrics_ai.legal23 import factlaw as _fl
    from jurimetrics_ai.legal23 import neural23 as _nn
    crit = _nn.CRITERIA if task == 'category' else _fl.CRITERIA
    max_pc = _nn.TRAIN['max_per_class'] if task == 'category' else _fl.TRAIN['max_per_class']
    cnt = Counter(d['label'] for d in uniq)
    classes = sorted(c for c, n in cnt.items() if n >= crit['min_per_class'])
    small = {c: n for c, n in cnt.items() if n < crit['min_per_class']}
    by = defaultdict(list)
    for d in uniq:
        if d['label'] in classes:
            by[d['label']].append(d)
    final = []
    capped = 0
    for c, v in by.items():
        v = sorted(v, key=lambda d: _nn._h(_nn.SEED, d['id']))
        capped += max(0, len(v) - max_pc)
        final += v[:max_pc]
    st['small_classes_excluded_docs'] = sum(small.values())
    st['capped_by_max_per_class'] = capped
    return {'task': task, 'docs': final, 'classes': classes, 'small_classes': small, 'stats': dict(st), 'synthetic_docs': 0}


# ───────────────────────── майже-дублікати ─────────────────────────
def _shingles(stems, n=5, limit=600):
    s = stems[:limit]
    return {' '.join(s[i:i + n]) for i in range(max(1, len(s) - n + 1))}


def near_duplicate_pairs(docs, *, perms=64, bands=16, threshold=NEAR_DUP_JACCARD) -> list[tuple[int, int, float]]:
    rows = perms // bands
    rng = np.random.RandomState(SEED)
    P = (1 << 61) - 1
    a = rng.randint(1, 1 << 30, size=perms).astype(np.uint64)
    b = rng.randint(0, 1 << 30, size=perms).astype(np.uint64)
    sh = [_shingles(d['stems']) for d in docs]
    sig = np.empty((len(docs), perms), dtype=np.uint64)
    for i, s in enumerate(sh):
        h = np.array([int.from_bytes(hashlib.blake2b(x.encode('utf-8'), digest_size=7).digest(), 'big') for x in s],
                     dtype=np.uint64)
        sig[i] = ((np.outer(h, a) + b) % np.uint64(P)).min(axis=0) if len(h) else np.uint64(0)
    cand = set()
    for bnd in range(bands):
        buckets = defaultdict(list)
        for i in range(len(docs)):
            buckets[sig[i, bnd * rows:(bnd + 1) * rows].tobytes()].append(i)
        for v in buckets.values():
            if 1 < len(v) <= 200:
                for x in range(len(v)):
                    for y in range(x + 1, len(v)):
                        cand.add((v[x], v[y]))
    out = []
    for i, j in cand:
        inter = len(sh[i] & sh[j])
        jac = inter / max(1, len(sh[i] | sh[j]))
        if jac >= threshold:
            out.append((i, j, round(jac, 3)))
    return sorted(out)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def make_split(ds: dict, *, active_model: str | None = None, old_test_model: str | None = None, seed: int = SEED) -> dict:
    """Груповий стратифікований поділ (див. протокол). ``active_model`` — ключ 'neural:<id>' у splits_current;
    ``old_test_model`` — ключ 'factlaw:<id>' (його тест іде лише в історичне порівняння)."""
    docs = ds['docs']
    task = ds['task']
    n = len(docs)
    uf = _UF(n)
    by_case = defaultdict(list)
    for i, d in enumerate(docs):
        by_case[d['case']].append(i)
    for v in by_case.values():
        for j in v[1:]:
            uf.union(v[0], j)
    nd = near_duplicate_pairs(docs)
    for i, j, _ in nd:
        uf.union(i, j)
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    hist, no_test = set(), set()
    for g, members in groups.items():
        cur = [docs[i]['splits_current'] for i in members]
        if old_test_model and any(c.get(old_test_model) == 'test' for c in cur):
            hist.add(g)
        if active_model and any(c.get(active_model) in ('train', 'val') for c in cur):
            no_test.add(g)
    frac = SPLIT[task]
    lab_n = Counter(docs[i]['label'] for g in groups if g not in hist for i in groups[g])
    q_test = {c: max(1, int(round(frac['test'] * v))) for c, v in lab_n.items()}
    q_val = {c: max(1, int(round(frac['val'] * v))) for c, v in lab_n.items()}
    got = {'test': Counter(), 'val': Counter()}
    assign = {}
    order = sorted((g for g in groups if g not in hist),
                   key=lambda g: hashlib.blake2b(f'{seed}:{min(docs[i]["doc_id"] for i in groups[g])}'.encode(), digest_size=8).digest())
    for part, quota in (('test', q_test), ('val', q_val)):
        for g in order:
            if g in assign or (part == 'test' and g in no_test):
                continue
            lab = Counter(docs[i]['label'] for i in groups[g]).most_common(1)[0][0]
            if got[part][lab] + len(groups[g]) <= quota[lab] or got[part][lab] == 0:
                if got[part][lab] >= quota[lab]:
                    continue
                assign[g] = part
                got[part].update(docs[i]['label'] for i in groups[g])
    parts = {'train': [], 'val': [], 'test': [], 'historical_test': []}
    for g, members in groups.items():
        p = 'historical_test' if g in hist else assign.get(g, 'train')
        parts[p] += [docs[i] for i in members]
    tr = {d['label'] for d in parts['train']}
    dropped = sorted({d['label'] for p in ('val', 'test') for d in parts[p]} - tr)
    for p in parts:
        parts[p] = [d for d in parts[p] if d['label'] in tr]
    lk = leakage_report(parts, nd, docs)
    return {'parts': parts, 'groups': len(groups), 'near_duplicate_pairs': len(nd), 'classes_without_train': dropped,
            'test_excluded_groups_seen_by_active': len(no_test), 'historical_groups': len(hist), 'leakage': lk,
            'classes': sorted(tr)}


def leakage_report(parts, nd_pairs, docs) -> dict:
    where = {}
    for p in ('train', 'val', 'test'):
        for d in parts[p]:
            where[d['doc_id']] = p
    res = {'shared_cases': 0, 'identical_texts': 0, 'near_duplicates_across': 0}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        res['shared_cases'] += len({d['case'] for d in parts[a]} & {d['case'] for d in parts[b]})
        res['identical_texts'] += len({d['fp'] for d in parts[a]} & {d['fp'] for d in parts[b]}) + \
            len({d['sha'] for d in parts[a] if d['sha']} & {d['sha'] for d in parts[b] if d['sha']})
    for i, j, _ in nd_pairs:
        pa, pb = where.get(docs[i]['doc_id']), where.get(docs[j]['doc_id'])
        if pa and pb and pa != pb:
            res['near_duplicates_across'] += 1
    return res


def input_leakage(ds: dict) -> dict:
    """Чи містить ВХІД моделі кваліфікацію: на ВСІХ документах (не вибірка)."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    res = {'checked': 0, 'article_refs': 0, 'code_names': 0, 'operative_part': 0}
    from jurimetrics_ai.legal24.realcheck import _CODE_REF as code_re   # те саме правило, що в незалежній перевірці
    for d in ds['docs']:
        res['checked'] += 1
        joined = ' '.join(d['stems'])
        hit_art = bool(_ART_REF.search(joined))
        hit_code = False
        if d.get('input') is not None:
            # V26.1 (після реального прогону): назви кодексів шукаються в ТЕКСТІ входу, а не в основах слів (основи
            # переведено в нижній регістр, тож «КК» / «КУпАП» там не знаходилися) — так само, як у realcheck.verify_training
            res['operative_part'] += bool(factlaw._OPERATIVE.search(d['input']))
            m = nn.mask_text(d['input'])
            hit_art |= bool(_ART_REF.search(m))
            hit_code = bool(code_re.search(m))
        res['article_refs'] += hit_art
        res['code_names'] += hit_code
    return res


# ───────────────────────── експеримент ─────────────────────────
def _centroid_baseline(P, cidx, k):
    from jurimetrics_ai.legal23 import neural23 as nn
    idf = nn._idf([d['stems'] for d in P['train']])
    cent = defaultdict(lambda: defaultdict(float))
    for d in P['train']:
        for t, x in nn._tfidf_vec(d['stems'], idf).items():
            cent[cidx[d['label']]][t] += x
    for v in cent.values():
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in v:
            v[t] /= nrm

    def pred(part):
        out = []
        for d in P[part]:
            q = nn._tfidf_vec(d['stems'], idf)
            sc = [sum(x * cent[c].get(t, 0.0) for t, x in q.items()) if c in cent else -1.0 for c in range(k)]
            out.append(int(np.argmax(sc)))
        return np.array(out, dtype=np.int64)
    return pred


def default_grid(quick: bool = False) -> list[dict]:
    """Невелика сітка — щоб на CPU ноутбука вкластися в розумний час. Обирається ЛИШЕ за validation."""
    g = [{'family': 'LR', 'features': 'word12', 'l2': 1e-4, 'cw': False},
         {'family': 'LR', 'features': 'word12', 'l2': 1e-4, 'cw': True},
         {'family': 'LR', 'features': 'char35', 'l2': 1e-4, 'cw': False},
         {'family': 'JM', 'features': 'hash'},
         {'family': 'torch', 'arch': 'mlp', 'features': 'word12', 'hp': {'hidden': 192, 'dropout': 0.4}, 'lr': 1e-3},
         {'family': 'torch', 'arch': 'textcnn', 'hp': {'emb': 128, 'channels': 128, 'dropout': 0.4}, 'lr': 2e-3, 'max_len': 512},
         {'family': 'torch', 'arch': 'textcnn', 'hp': {'emb': 96, 'channels': 96, 'dropout': 0.5}, 'lr': 2e-3, 'max_len': 512,
          'cw': 'inv'},
         {'family': 'torch', 'arch': 'bilstm', 'hp': {'emb': 96, 'hidden': 96, 'dropout': 0.4}, 'lr': 2e-3, 'max_len': 320},
         {'family': 'torch', 'arch': 'transformer', 'hp': {'d': 128, 'heads': 4, 'layers': 2, 'ff': 256, 'max_len': 320,
                                                            'dropout': 0.2}, 'lr': 5e-4, 'max_len': 320}]
    if quick:
        g = [x for x in g if x['family'] != 'torch' or x['arch'] in ('mlp', 'textcnn')][:6]
    return g


def _name(c):
    if c['family'] == 'LR':
        return f'LR · {c["features"]} · l2={c["l2"]}{" · зважені класи" if c.get("cw") else ""}'
    if c['family'] == 'JM':
        return 'Поточна архітектура JM (хешовані n-грами → вкладення → softmax)'
    return f'{c["arch"]} · ' + ', '.join(f'{k}={v}' for k, v in c['hp'].items()) + f' · lr={c["lr"]}' + \
        (f' · cw={c["cw"]}' if c.get('cw') else '')


ARCH_BUDGET_S = {'mlp': 900, 'textcnn': 2400, 'bilstm': 7200, 'transformer': 7200}   # V26.2 P6: окремі бюджети (активний час)


def run(export_path: Path, out: Path, task: str, *, profile: Path | None = None, grid: list[dict] | None = None,
        epochs: int = 25, time_budget_s: int | None = None, log=print, save_candidate: bool = True,
        budgets: dict | None = None, resume: bool = True) -> dict:
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    export_sha = hashlib.sha256(Path(export_path).read_bytes()).hexdigest()
    ds = prepare(read_export(Path(export_path)), task)
    keys = Counter(k for d in ds['docs'] for k in d['splits_current'])
    active_key = old_key = None
    if profile is not None:
        from jurimetrics_ai.legal24.model_registry import active_id
        a = active_id(profile, 'neural')
        active_key = f'neural:{a}' if a else None
        fl = sorted(k for k in keys if k.startswith('factlaw:'))
        old_key = fl[-1] if fl else None
    else:
        nk = sorted(k for k in keys if k.startswith('neural:'))
        fl = sorted(k for k in keys if k.startswith('factlaw:'))
        active_key, old_key = (nk[-1] if nk else None), (fl[-1] if fl else None)
    sp = make_split(ds, active_model=active_key if task == 'category' else None,
                    old_test_model=old_key if task == 'norm' else None)
    P = {p: sp['parts'][p] for p in ('train', 'val', 'test')}
    H = sp['parts']['historical_test']
    classes = sp['classes']
    cidx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    y = {p: np.array([cidx[d['label']] for d in P[p]], dtype=np.int64) for p in P}
    leak_in = input_leakage(ds)
    res = {'task': task, 'protocol': [x.strip() for x in __doc__.splitlines()[8:20] if x.strip()], 'seed': SEED,
           'export_sha256': export_sha, 'selection_chain': ds['stats'], 'classes': k,
           'small_classes_excluded': len(ds['small_classes']), 'sizes': {p: len(v) for p, v in sp['parts'].items()},
           'split': {kk: v for kk, v in sp.items() if kk != 'parts'}, 'input_leakage': leak_in, 'validation': [],
           'torch': (D.torch.__version__ if D.available() else None), 'reference_model_keys': {'active': active_key, 'old': old_key}}
    log(f'[{task}] документів {len(ds["docs"])}, класів {k}, поділ {res["sizes"]}, майже-дублікатів {sp["near_duplicate_pairs"]}')
    crit = nn.CRITERIA if task == 'category' else factlaw.CRITERIA
    short = []
    if k < 2:
        short.append(f'класів з ≥ {crit["min_per_class"]} документами: {k}')
    short += [f'частина {p_} порожня' for p_ in ('train', 'val', 'test') if not P[p_]]
    if short:
        res.update(insufficient=True, decision={'activate': False, 'reasons': ['недостатньо даних: ' + '; '.join(short)]},
                   test={}, selection={'chosen': None}, seconds=round(time.time() - t0, 1))
        (out / f'{task}_experiments.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        log(f'[{task}] НЕДОСТАТНЬО ДАНИХ: ' + '; '.join(short))
        return res
    (out / f'{task}_split_manifest.json').write_text(json.dumps(
        {p: [{'doc_id': d['doc_id'], 'text_sha256': d['sha'], 'case': d['case'], 'label': d['label']} for d in v]
         for p, v in sp['parts'].items()} | {'seed': SEED, 'export_sha256': export_sha}, ensure_ascii=False), encoding='utf-8')
    # ознаки
    feats = {'word12': Tfidf('word', 2, 15000), 'char35': Tfidf('char', max_features=20000)}
    X = {}
    for fname, tf in feats.items():
        if any(c.get('features') == fname for c in (grid or default_grid())):
            tf.fit(P['train'])
            X[fname] = {p: tf.transform(P[p] if p != 'hist' else H) for p in ('train', 'val', 'test', 'hist')}
    vocab = D.build_vocab([d['stems'] for d in P['train']])
    S = {p: [D.encode(d['stems'], vocab, 512) for d in (P[p] if p != 'hist' else H)] for p in ('train', 'val', 'test', 'hist')}
    base_pred = _centroid_baseline({**P, 'hist': H}, cidx, k)
    bv = base_pred('val')
    res['validation'].append({'model': 'TF-IDF центроїд (базовий у критерії)', 'val_accuracy': round(float((bv == y['val']).mean()), 4),
                              'val_macro_f1': round(macro_f1(y['val'], bv, k), 4)})
    cands = {}
    for c in (grid or default_grid()):
        name = _name(c)
        t1 = time.time()
        try:
            if c['family'] == 'LR':
                m = SoftmaxLR(l2=c['l2'], class_weight=c.get('cw', False))
                m.fit(X[c['features']]['train'], y['train'], k, X[c['features']]['val'], y['val'])
                sc = (lambda part, m=m, f=c['features']: m.scores(X[f][part]))
                info = {'epochs': getattr(m, 'epochs_run', None)}
                obj = m
            elif c['family'] == 'JM':
                split = {p: [{'label': d['label'], 'stems': d['stems'], 'group': d['case'], 'doc_id': d['doc_id']} for d in P[p]]
                         for p in P}
                best = None
                for lr in nn.TRAIN['lr_grid']:
                    m_, ti = nn.train_model(split, classes, lr=lr, use_numpy=True)
                    if best is None or ti['best_val_loss'] < best[1]['best_val_loss']:
                        best = (m_, ti, lr)
                jm = best[0]
                parts_docs = {**P, 'hist': H}
                sc = (lambda part, jm=jm: np.log(np.maximum(np.array(
                    [jm.proba(nn.features_from_stems(d['stems'], jm.buckets)) for d in parts_docs[part]]), 1e-12)))
                info = {'lr': best[2]}
                obj = jm
            else:
                if not D.available():
                    res['validation'].append({'model': name, 'skipped': 'PyTorch не встановлено'})
                    continue
                seq = c['arch'] != 'mlp'
                ml = c.get('max_len', 512)
                if seq:
                    m = D.build(c['arch'], k=k, vocab_size=len(vocab) + 2, **c['hp'])
                    Xtr, Xva = S['train'], S['val']
                else:
                    m = D.build('mlp', k=k, n_in=X[c['features']]['train'].shape[1], **c['hp'])
                    Xtr, Xva = X[c['features']]['train'], X[c['features']]['val']
                log(f'  {name}: {D.n_params(m):,} параметрів')
                bud = (budgets or {}).get(c['arch']) or (time_budget_s if time_budget_s else ARCH_BUDGET_S.get(c['arch'], 1800))
                ck = out / 'ckpt' / task / hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
                info = D.train(m, Xtr, y['train'], Xva, y['val'], k, seq=seq, max_len=ml, epochs=epochs, lr=c['lr'],
                               class_weight=c.get('cw', 'sqrt'), time_budget_s=bud, log=log, ckpt_dir=ck, resume=resume)
                info['budget_s'] = bud
                info['params'] = D.n_params(m)
                src = S if seq else X[c['features']]
                sc = (lambda part, m=m, seq=seq, ml=ml, src=src: D.logits(m, src[part], seq=seq, max_len=ml))
                obj = m
            zv = sc('val')
            T = calibrate_T(zv, y['val'])
            pv = _softmax(zv / T)
            pred = pv.argmax(1)
            row = {'model': name, 'config': c, 'temperature': T, 'val_accuracy': round(float((pred == y['val']).mean()), 4),
                   'val_macro_f1': round(macro_f1(y['val'], pred, k), 4), 'val_ece': round(ece(pv, y['val']), 4),
                   'seconds': round(time.time() - t1, 1),
                   **{kk: v for kk, v in info.items() if kk in ('epochs', 'lr', 'best_epoch', 'params', 'history', 'stopped',
                                                                 'undertrained', 'budget_s', 'resumed')}}
            res['validation'].append(row)
            cands[name] = (c, sc, T, obj)
            log(f'  val: {name}: macro-F1 {row["val_macro_f1"]}, acc {row["val_accuracy"]}, ECE {row["val_ece"]} ({row["seconds"]} с)')
        except Exception as e:  # noqa: BLE001
            res['validation'].append({'model': name, 'config': c, 'error': f'{type(e).__name__}: {e}'})
            log(f'  ПОМИЛКА {name}: {e}')
    # гібрид: найкраща лінійна (LR) + найкраща глибока; вага — лише за validation
    rows = [r for r in res['validation'] if r.get('model') in cands]
    lin = max((r for r in rows if r['config']['family'] == 'LR'), key=lambda r: r['val_macro_f1'], default=None)
    dp = max((r for r in rows if r['config']['family'] == 'torch'), key=lambda r: r['val_macro_f1'], default=None)
    hybrid = None
    if lin and dp:
        pa = _softmax(cands[lin['model']][1]('val') / cands[lin['model']][2])
        pb = _softmax(cands[dp['model']][1]('val') / cands[dp['model']][2])
        best = max(((macro_f1(y['val'], (w * pa + (1 - w) * pb).argmax(1), k), w) for w in np.linspace(0.1, 0.9, 9)))
        w = float(best[1])
        hv = w * pa + (1 - w) * pb
        hybrid = {'linear': lin['model'], 'deep': dp['model'], 'w_linear': round(w, 2)}
        res['validation'].append({'model': f'Гібрид: {lin["model"]} ⊕ {dp["model"]} (w={w:.1f})', 'config': {'family': 'hybrid', **hybrid},
                                  'val_accuracy': round(float((hv.argmax(1) == y['val']).mean()), 4),
                                  'val_macro_f1': round(macro_f1(y['val'], hv.argmax(1), k), 4), 'val_ece': round(ece(hv, y['val']), 4)})
    pool = [r for r in res['validation'] if r.get('config') and 'val_macro_f1' in r]
    chosen = max(pool, key=lambda r: (r['val_macro_f1'], r['val_accuracy']))
    sel = {'chosen': chosen['model'], 'config': chosen['config'], 'val_macro_f1': chosen['val_macro_f1'],
           'selected_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'test_not_yet_computed': True}
    stxt = json.dumps(sel, ensure_ascii=False, indent=1, default=str)
    (out / f'{task}_selection.json').write_text(stxt, encoding='utf-8')
    res['selection'] = dict(sel, sha256=hashlib.sha256(stxt.encode('utf-8')).hexdigest())
    log(f'[{task}] ОБРАНО за validation: {chosen["model"]}')

    def probs(name, part):
        if name.startswith('Гібрид'):
            a = _softmax(cands[hybrid['linear']][1](part) / cands[hybrid['linear']][2])
            b = _softmax(cands[hybrid['deep']][1](part) / cands[hybrid['deep']][2])
            return hybrid['w_linear'] * a + (1 - hybrid['w_linear']) * b
        return _softmax(cands[name][1](part) / cands[name][2])
    # ОДНОРАЗОВИЙ тест (усі архітектури — для таблиці порівняння; вибір уже зафіксовано)
    bt = base_pred('test')
    maj = Counter(y['train'].tolist()).most_common(1)[0][0]
    res['test'] = {}
    for r in pool:
        ev = full_eval(probs(r['model'], 'test'), y['test'], k, bt)
        ev['baselines'] = {'majority': {'accuracy': round(float((y['test'] == maj).mean()), 4)}}
        ev['n_test'] = ev['n']
        res['test'][r['model']] = ev
    ev = res['test'][chosen['model']]
    # V26.2: «тест — один раз». Повторне обчислення на ТОМУ САМОМУ тестовому наборі (той самий поділ) не може бути
    # підставою для активації: інакше перезапуски з недетермінованим навчанням «дотягують» до порогу.
    test_sha = hashlib.sha256(','.join(sorted(d['doc_id'] for d in P['test'])).encode()).hexdigest()
    res['test_set_sha256'] = test_sha
    reused = None
    if profile is not None:
        reg_p = Path(profile) / 'v26_run' / 'test_registry.json'
        try:
            reg = json.loads(reg_p.read_text(encoding='utf-8')) if reg_p.is_file() else {}
        except ValueError:
            reg = {}
        key = f'{task}:{test_sha}'
        reused = reg.get(key)
        if not reused:      # прогони до появи реєстру: тест уже використано, якщо є кандидат з тим самим тестом
            from jurimetrics_ai.legal26 import deep_kinds as _DK
            kroot = _DK.KINDS['deep_category' if task == 'category' else 'deep_norm'].models_root(profile)
            for md in sorted(kroot.iterdir()) if kroot.is_dir() else []:
                mp = md / 'dataset_manifest.json'
                try:
                    tids = sorted(str(x['doc_id']) for x in json.loads(mp.read_text(encoding='utf-8')).get('test') or [])
                except (OSError, ValueError):
                    continue
                if hashlib.sha256(','.join(tids).encode()).hexdigest() == test_sha:
                    reused = {'first_evaluated_at': f'кандидат {md.name}', 'chosen': None}
                    break
        if not reused:
            reg[key] = {'first_evaluated_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'chosen': chosen['model'],
                        'accuracy': ev['accuracy'], 'out': str(out)}
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            reg_p.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding='utf-8')
    res['test_reused'] = reused
    ds_dec = {'docs': ds['docs'], 'classes': classes, 'synthetic_docs': 0}
    lk = {'shared_cases': sp['leakage']['shared_cases'], 'identical_texts': sp['leakage']['identical_texts']}
    if task == 'category':
        dec = nn.decide(ds_dec, {'leakage': lk}, ev, {'n_queries': 0})
        decision = {'activate': dec['classify'], 'reasons': dec['reasons']}
    else:
        decision = factlaw.decide(ds_dec, {'leakage': lk}, ev)
    extra = []
    if sp['leakage']['near_duplicates_across']:
        extra.append(f'майже-дублікати між частинами: {sp["leakage"]["near_duplicates_across"]}')
    if leak_in['article_refs'] or leak_in['code_names'] or leak_in['operative_part']:
        extra.append(f'витік кваліфікації у вхід: {leak_in}')
    if reused:
        extra.append(f'тестовий набір уже використано {reused["first_evaluated_at"]} — повторна оцінка не є підтвердженням; '
                     'потрібен новий протокол і нові, ще не бачені тестові документи')
    if extra:
        decision = {'activate': False, 'reasons': decision['reasons'] + extra}
    res['decision'] = decision
    pt = probs(chosen['model'], 'test')
    cm = np.zeros((k, k), dtype=np.int64)
    for a, b in zip(y['test'], pt.argmax(1)):
        cm[a, b] += 1
    with open(out / f'{task}_confusion_matrix.csv', 'w', encoding='utf-8') as f:
        f.write('true\\pred,' + ','.join(classes) + '\n')
        for i, c in enumerate(classes):
            f.write(c + ',' + ','.join(map(str, cm[i])) + '\n')
    per = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        per.append({'class': c, 'support': int(cm[i].sum()), 'precision': round(tp / (tp + fp), 3) if tp + fp else None,
                    'recall': round(tp / (tp + fn), 3) if tp + fn else None})
    res['per_class_test'] = per
    res['top_confusions'] = sorted(({'true': classes[a], 'pred': classes[b], 'n': int(cm[a, b])} for a in range(k) for b in range(k)
                                    if a != b and cm[a, b]), key=lambda x: -x['n'])[:20]
    if H:
        yh = np.array([cidx.get(d['label'], -1) for d in H])
        mk = yh >= 0
        if mk.any():
            ph = probs(chosen['model'], 'hist')[mk]
            res['historical_test'] = {'n': int(mk.sum()), 'accuracy': round(float((ph.argmax(1) == yh[mk]).mean()), 4),
                                      'macro_f1': round(macro_f1(yh[mk], ph.argmax(1), k), 4),
                                      'note': 'старий тестовий набір JM-FactLaw — лише історичне порівняння, у новий поділ не входить'}
    if profile is not None and task == 'category':
        res['active_model_on_new_test'] = _active_on_test(profile, P['test'], classes)
    res['seconds'] = round(time.time() - t0, 1)
    if save_candidate:
        res['candidate'] = save_candidate_model(profile, out, task, chosen, cands, hybrid, vocab, feats, classes, sp, res, ds)
    (out / f'{task}_experiments.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    log(f'[{task}] ТЕСТ обраного: acc {ev["accuracy"]} {ev["accuracy_ci95"]}, macro-F1 {ev["macro_f1"]}, ECE {ev["ece"]}; '
        f'рішення: {"проходить критерії" if decision["activate"] else "НЕ проходить: " + "; ".join(decision["reasons"])}')
    return res


def _active_on_test(profile, test_docs, classes) -> dict:
    """Активна JM-Neural на новому тесті (вона не бачила цих документів у train/val)."""
    from jurimetrics_ai.legal23 import neural23 as nn
    m, st = nn.load_active(profile, allow_unverified=True)
    if m is None:
        return {'skipped': st.get('note')}
    hit = n = 0
    for d in test_docs:
        p = m.proba(nn.features_from_stems(d['stems'], m.buckets))
        pred = m.classes[int(np.argmax(p))]
        hit += pred == d['label']
        n += 1
    return {'model_id': st.get('model_id'), 'n': n, 'accuracy': round(hit / n, 4) if n else None,
            'note': 'класи активної моделі можуть відрізнятися від нового набору; документи тесту не входили в її train/val'}


# ───────────────────────── збереження кандидата ─────────────────────────
def save_candidate_model(profile, out, task, chosen, cands, hybrid, vocab, feats, classes, sp, res, ds) -> dict:
    """Кандидат зберігається в <профіль>/models/<kind>/<id>/ (або в out/, якщо профілю немає). active.json НЕ пишеться:
    підвищення — лише `v26_models.py promote <kind> <id> --confirm` після всіх перевірок реєстру."""
    from jurimetrics_ai.legal26 import deep_kinds as DK
    kind = 'deep_category' if task == 'category' else 'deep_norm'
    K = DK.KINDS[kind]
    root = K.models_root(profile) if profile is not None else Path(out) / 'models' / K.DIR_NAME
    mid = time.strftime(('jdc' if task == 'category' else 'jdn') + '_%Y%m%d_%H%M%S')
    d = root / mid
    d.mkdir(parents=True, exist_ok=False)
    cfg = chosen['config']
    payload = {'family': cfg['family'], 'classes': classes, 'task': task}
    blobs = {}

    def lin_blob(name):
        c, _, T, m = cands[name]
        tf = feats[c['features']]
        return {'W': m.W, 'b': m.b, 'T': T, 'features': c['features'], 'idf': tf.idf, 'vocab': tf.vocab, 'tf_kind': tf.kind,
                'n_max': tf.n_max}

    def deep_blob(name):
        c, _, T, m = cands[name]
        return {'model': m, 'T': T, 'config': c}
    if cfg['family'] == 'LR':
        blobs['linear'] = lin_blob(chosen['model'])
    elif cfg['family'] == 'torch':
        blobs['deep'] = deep_blob(chosen['model'])
    elif cfg['family'] == 'hybrid':
        blobs['linear'] = lin_blob(hybrid['linear'])
        blobs['deep'] = deep_blob(hybrid['deep'])
        payload['w_linear'] = hybrid['w_linear']
    elif cfg['family'] == 'JM':
        c, _, T, jm = cands[chosen['model']]
        blobs['jm'] = {'model': jm, 'T': T}
    if 'deep' in blobs and blobs['deep']['config'].get('features'):
        tf = feats[blobs['deep']['config']['features']]
        blobs['deep']['tfidf'] = {'idf': tf.idf, 'vocab': tf.vocab, 'tf_kind': tf.kind, 'n_max': tf.n_max}
    data, files = DK.serialize(payload, blobs, vocab)
    (d / 'weights.bin').write_bytes(data)
    for n_, txt in files.items():
        (d / n_).write_text(txt, encoding='utf-8')
    man = {'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'split_unit': 'справа ∪ майже-дублікати (MinHash, J ≥ 0.8)',
           'leakage': sp['leakage'], 'source_policy': 'official_fulltext_verified_v1', 'seed': SEED,
           'export_sha256': res['export_sha256']}
    for p in ('train', 'val', 'test'):
        man[p] = [{'doc_id': x['doc_id'], 'text_sha256': x['sha'], 'case': x['case'], 'label': x['label']} for x in sp['parts'][p]]
    mtxt = json.dumps(man, ensure_ascii=False)
    (d / 'dataset_manifest.json').write_text(mtxt, encoding='utf-8')
    ev = res['test'][chosen['model']]
    passed = bool(res['decision']['activate'])
    meta = {'model_id': mid, 'kind': kind, 'task': task, 'family': cfg['family'], 'chosen': chosen['model'], 'config': cfg,
            'classes': classes, 'weights_sha256': hashlib.sha256(data).hexdigest(),
            'dataset_manifest': {'file': 'dataset_manifest.json', 'sha256': hashlib.sha256(mtxt.encode('utf-8')).hexdigest()},
            'status': 'active' if passed else 'rejected', 'capabilities': {'classify': passed},
            'decision': res['decision'], 'evaluation': ev, 'selection': res['selection'],
            'source_policy': 'official_fulltext_verified_v1', 'synthetic_data': False, 'pretrained_weights': False,
            'data': {'n_docs': len(ds['docs']), 'classes': len(classes), 'stats': ds['stats'], 'synthetic_docs': 0},
            'torch': res.get('torch'), 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'version': K.VERSION,
            'names': K.class_names(profile, classes)}
    (d / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}
    (d / 'SHA256SUMS.json').write_text(json.dumps(sums, ensure_ascii=False, indent=1), encoding='utf-8')
    if profile is not None:
        from jurimetrics_ai.legal24.model_registry import _record_candidate
        _record_candidate(root, mid, 'кандидат V26.1 (чисте навчання); підвищення — лише promote --confirm'
                          + ('' if passed else '; критерії НЕ пройдено — підвищення неможливе'))
    return {'saved': True, 'kind': kind, 'model_id': mid, 'path': str(d), 'criteria_passed': passed}
