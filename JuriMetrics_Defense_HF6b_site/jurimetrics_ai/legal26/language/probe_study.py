"""V26.3 · Дослідження причин слабкої лінійної проби JM-Language (V26.2: навчений 0.277 < випадковий 0.348).

Гіпотези, які перевіряються окремо (кожна — окремим рядком таблиці, на одному й тому самому чистому поділі JM-Category):
  H1  Фрагмент: перші 128 токенів — це «шапка» (суд, дата, сторони), а не зміст. Порівнюються фрагменти: шапка,
      вікно з початку мотивувальної частини («встановив…»), 8 послідовних вікон, 8 вікон рівномірно по всьому документу.
  H2  Шар і усереднення: вихід останнього шару MLM-енкодера спеціалізований на передбаченні токенів; порівнюються
      мішок вкладень (без контексту) і виходи кожного шару; анізотропія (середня косинусна подібність випадкових пар).
  H3  Випадковий енкодер ≈ випадкова проєкція мішка слів (лексична інформація зберігається); контроль — TF-IDF і
      випадкова проєкція TF-IDF у ту саму розмірність (192), мішок підслів тих самих вікон.
  H4  Недонавченість (≈1 епоха): порівнюються контрольні точки, якщо їх кілька (параметр ``encoders``).

Вхідний текст — ``neural23.mask_text`` (те саме маскування, що в JM-Category): номери, статті, назви кодексів прибрані.
Класифікатор — однаковий для всіх ознак: SoftmaxLR з вибором L2 за ВАЛІДАЦІЄЮ; тест — лише фінальне звітування.
Тестові документи не використовувались у самокерованому навчанні енкодера (heldout у tokenize_corpus).
"""
from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26.language.tokenizer import BPE, CLS, PAD, SEP

try:
    import torch
except Exception:  # noqa: BLE001
    torch = None

_MOTIVE = re.compile(r'(встановив|встановила|встановило|установив|установила|встановив:|у\s?с\s?т\s?а\s?н\s?о\s?в\s?и\s?в|'
                     r'в\s?с\s?т\s?а\s?н\s?о\s?в\s?и\s?в|обставини справи|суть справи)', re.I)
WIN = 126          # токенів змісту у вікні (+ CLS + SEP = 128)
SEGMENTS = ('head', 'motive', 'multi8', 'spread8')


def load_texts(export_path: Path, ids: set) -> dict:
    out = {}
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            d = str(r['doc_id'])
            if d in ids:
                out[d] = r['text']
    return out


def windows_of(text: str, tok: BPE, *, max_tokens: int = 6000) -> dict:
    """Фрагменти документа для кожної стратегії (списки вікон по WIN токенів)."""
    from jurimetrics_ai.legal23 import neural23 as nn
    t = nn.mask_text(text)
    ids = tok.encode(t, max_len=max_tokens)[:max_tokens]
    m = _MOTIVE.search(t[200:])
    if m:
        mot = tok.encode(t[200 + m.start():], max_len=WIN)[:WIN]
    else:                                   # немає маркера — середина документа (позначається)
        mid = max(0, len(ids) // 2 - WIN // 2)
        mot = ids[mid:mid + WIN]
    n = len(ids)
    multi = [ids[i:i + WIN] for i in range(0, min(n, 8 * WIN), WIN)]
    if n <= 8 * WIN:
        spread = multi
    else:
        starts = np.linspace(0, n - WIN, 8).astype(int)
        spread = [ids[s:s + WIN] for s in starts]
    return {'head': [ids[:WIN]], 'motive': [mot], 'multi8': multi, 'spread8': spread,
            '_motive_found': bool(m), '_n_tokens': n, '_all': ids}


def _batch(wins):
    L = WIN + 2
    X = np.full((len(wins), L), PAD, dtype=np.int64)
    for i, w in enumerate(wins):
        s = [CLS] + list(w)[:WIN] + [SEP]
        X[i, :len(s)] = s
    return X


def layer_means(model, wins, *, bs: int = 64) -> np.ndarray:
    """Для кожного вікна: [мішок вкладень, шар1..шарN (останній з out_ln)] — усереднення без PAD. Форма (n, N+1, d)."""
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(wins), bs):
            x = torch.from_numpy(_batch(wins[i:i + bs]))
            pad = x == PAD
            m = (~pad).unsqueeze(2).float()
            den = m.sum(1).clamp(min=1)
            reps = [(model.tok(x) * m).sum(1) / den]
            p = torch.arange(x.shape[1]).unsqueeze(0)
            h = model.ln(model.tok(x) + model.pos(p))
            layers = list(model.enc.layers)
            for j, lay in enumerate(layers):
                h = lay(h, src_key_padding_mask=pad)
                hh = model.out_ln(h) if j == len(layers) - 1 else h
                reps.append((hh * m).sum(1) / den)
            outs.append(torch.stack(reps, 1).numpy())
    return np.concatenate(outs, 0)


def anisotropy(E: np.ndarray, *, pairs: int = 3000, seed: int = 5) -> float:
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(E), pairs), rng.integers(0, len(E), pairs)
    keep = a != b
    A, B = E[a[keep]], E[b[keep]]
    c = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9)
    return round(float(c.mean()), 4)


def probe(Etr, ytr, Eva, yva, Ete, yte, k, *, l2s=(1e-4, 1e-3, 1e-2), standardize: bool = True) -> dict:
    """standardize=True — для щільних векторів енкодера; для розріджених TF-IDF / мішків слів — False (нормовані рядки,
    як у production-LR): стандартизація розріджених ознак роздуває рідкісні слова й штучно занижує лексичний контроль."""
    from jurimetrics_ai.legal26.factlaw_experiments import SoftmaxLR, macro_f1
    if standardize:
        mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
        Etr, Eva, Ete = [((E - mu) / sd).astype(np.float32) for E in (Etr, Eva, Ete)]
    else:
        Etr, Eva, Ete = [E.astype(np.float32) for E in (Etr, Eva, Ete)]
    best = None
    for l2 in l2s:
        lr = SoftmaxLR(l2=l2, class_weight=True).fit(Etr, ytr, k, Eva, yva)
        va = float((lr.scores(Eva).argmax(1) == yva).mean())
        if best is None or va > best[0]:
            best = (va, l2, lr)
    va, l2, lr = best
    pt = lr.scores(Ete).argmax(1)
    return {'val_accuracy': round(va, 4), 'l2': l2, 'test_accuracy': round(float((pt == yte).mean()), 4),
            'test_macro_f1': round(macro_f1(yte, pt, k), 4), 'dim': int(Etr.shape[1])}


def run(work: Path, export_path: Path, manifest: dict, out: Path, *, encoders: dict | None = None,
        max_docs_train: int = 4000, lex_features: int = 8000, log=print) -> dict:
    """``encoders`` = {назва: шлях до encoder.pt або checkpoint.pt}; за замовчуванням — work/encoder.pt.
    Додається той самий енкодер з випадковими вагами (torch.manual_seed(1)) — контроль."""
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.factlaw_experiments import Tfidf
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPE.load(Path(work) / 'tokenizer.json')
    want = {p: {str(x['doc_id']): x['label'] for x in manifest[p]} for p in ('train', 'val', 'test')}
    texts = load_texts(export_path, set().union(*[set(v) for v in want.values()]))
    parts = {p: [d for d in want[p] if d in texts] for p in want}
    parts['train'] = parts['train'][:max_docs_train]
    classes = sorted({lb for p in want for lb in want[p].values()})
    cidx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    y = {p: np.array([cidx[want[p][d]] for d in parts[p]]) for p in parts}
    import pickle
    cache = out / '_prepared.pkl'
    if cache.is_file():
        W, stems_cache = pickle.loads(cache.read_bytes())
    else:
        W = {p: [windows_of(texts[d], tok) for d in parts[p]] for p in parts}
        stems_cache = {p: [nn.stems_of(texts[d]) for d in parts[p]] for p in parts}
        cache.write_bytes(pickle.dumps((W, stems_cache)))
    seg_stats = {'motive_marker_found_share': round(float(np.mean([w['_motive_found'] for p in W for w in W[p]])), 4),
                 'tokens_per_doc_median': int(np.median([w['_n_tokens'] for p in W for w in W[p]])),
                 'head_share_of_doc_median': round(float(np.median([min(1.0, WIN / max(1, w['_n_tokens'])) for p in W for w in W[p]])), 4)}
    log(f'  документи: {", ".join(f"{p} {len(v)}" for p, v in parts.items())}; класів {k}; {seg_stats}')
    res = {'docs': {p: len(v) for p, v in parts.items()}, 'classes': k, 'segments': seg_stats, 'rows': [],
           'input_text': 'neural23.mask_text (як у JM-Category)', 'selection': 'L2 за валідацією; тест — лише звітування'}

    def add(row):
        res['rows'].append(row)
        log(f'  {row["features"]:<55} test acc {row["test_accuracy"]:.4f}  F1 {row["test_macro_f1"]:.4f}  (val {row["val_accuracy"]:.4f})')
        (out / 'probe_study.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')

    # ── лексичні контролі ──
    docs = {p: [{'stems': st} for st in stems_cache[p]] for p in parts}
    tf = Tfidf('word', n_max=2, max_features=lex_features).fit(docs['train'])
    T = {p: tf.transform(docs[p]) for p in parts}
    add({'features': f'TF-IDF слова+біграми ({lex_features} ознак), увесь текст', 'family': 'lexical', **probe(T['train'], y['train'], T['val'], y['val'], T['test'], y['test'], k, l2s=(1e-5, 1e-4), standardize=False)})
    R = np.random.default_rng(0).normal(0, 1 / np.sqrt(192), (T['train'].shape[1], 192)).astype(np.float32)
    add({'features': 'TF-IDF → випадкова проєкція 192 (та сама розмірність)', 'family': 'lexical', **probe(T['train'] @ R, y['train'], T['val'] @ R, y['val'], T['test'] @ R, y['test'], k)})
    V = len(tok.vocab)
    for seg in ('head', 'spread8'):
        B = {}
        for p in parts:
            M = np.zeros((len(parts[p]), V), dtype=np.float32)
            for i, w in enumerate(W[p]):
                for win in w[seg]:
                    np.add.at(M[i], np.asarray(win, dtype=np.int64), 1.0)
            B[p] = M
        df = (B['train'] > 0).sum(0)
        idf = np.log((1 + len(B['train'])) / (1 + df)) + 1
        keep = np.argsort(-df)[:lex_features]
        B = {p: (np.log1p(M[:, keep]) * idf[keep]) for p, M in B.items()}
        B = {p: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9) for p, M in B.items()}
        add({'features': f'мішок підслів BPE ({lex_features} ознак), фрагмент {seg}', 'family': 'lexical', 'segment': seg,
             **probe(B['train'], y['train'], B['val'], y['val'], B['test'], y['test'], k, l2s=(1e-5, 1e-4), standardize=False)})

    # ── енкодери ──
    encs = dict(encoders or {'trained': str(Path(work) / 'encoder.pt')})
    loaded = {}
    for name, path in encs.items():
        st = torch.load(path, map_location='cpu', weights_only=False)
        cfg = st.get('cfg')
        sd = st.get('state_dict') or st.get('model')
        m = JMEncoder(**cfg)
        m.load_state_dict(sd)
        loaded[name] = (m, st.get('step'))
    cfg0 = next(iter(loaded.values()))[0].cfg
    torch.manual_seed(1)
    loaded['random_init'] = (JMEncoder(**cfg0), 0)
    res['anisotropy'] = {}
    for name, (model, step) in loaded.items():
        for seg in SEGMENTS:
            ts = time.time()
            reps = {}
            for p in parts:
                flat, owner = [], []
                for i, w in enumerate(W[p]):
                    for win in w[seg]:
                        flat.append(win)
                        owner.append(i)
                H = layer_means(model, flat)                       # (n_win, N+1, d)
                owner = np.asarray(owner)
                agg = np.zeros((len(parts[p]),) + H.shape[1:], dtype=np.float32)
                np.add.at(agg, owner, H)
                agg /= np.bincount(owner, minlength=len(parts[p]))[:, None, None]
                reps[p] = agg
            nl = reps['train'].shape[1]
            for li in range(nl):
                lname = 'мішок вкладень' if li == 0 else f'шар {li}'
                E = {p: reps[p][:, li, :] for p in parts}
                if seg == 'spread8':
                    res['anisotropy'][f'{name}/{lname}'] = anisotropy(E['test'])
                add({'features': f'{name} (крок {step}) · {seg} · {lname}', 'family': 'encoder', 'encoder': name,
                     'step': step, 'segment': seg, 'layer': li,
                     **probe(E['train'], y['train'], E['val'], y['val'], E['test'], y['test'], k)})
            # конкатенація всіх шарів — верхня межа лінійної інформації в енкодері
            E = {p: reps[p].reshape(len(reps[p]), -1) for p in parts}
            add({'features': f'{name} (крок {step}) · {seg} · усі шари разом', 'family': 'encoder', 'encoder': name,
                 'step': step, 'segment': seg, 'layer': 'all',
                 **probe(E['train'], y['train'], E['val'], y['val'], E['test'], y['test'], k)})
            log(f'    ({name}/{seg}: {time.time() - ts:.0f} с)')
    res['seconds'] = round(time.time() - t0, 1)
    res['conclusions'] = conclusions(res)
    (out / 'probe_study.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'probe_study.md').write_text(to_md(res), encoding='utf-8')
    return res


def conclusions(res: dict) -> list[str]:
    """Висновки виводяться з таблиці правилами (за валідацією), а не дописуються вручну."""
    rows = [r for r in res['rows'] if r.get('family') == 'encoder']
    out = []

    def best(**kw):
        c = [r for r in rows if all(r.get(a) == b for a, b in kw.items())]
        return max(c, key=lambda r: r['val_accuracy']) if c else None
    for enc in sorted({r['encoder'] for r in rows}):
        h = best(encoder=enc, segment='head', layer=len([1 for r in rows if r['encoder'] == enc and r['segment'] == 'head' and r['layer'] != 'all']) - 1)
        s8 = [r for r in rows if r['encoder'] == enc and r['segment'] in ('multi8', 'spread8')]
        s = max(s8, key=lambda r: r['val_accuracy']) if s8 else None
        if h and s:
            out.append(f'{enc}: останній шар, шапка — val {h["val_accuracy"]}; найкращий варіант з 8 вікон (multi8 / spread8) — '
                       f'val {s["val_accuracy"]} ({s["features"]}).')
    tr = best(encoder='trained')
    rn = best(encoder='random_init')
    if tr and rn:
        out.append(('навчений енкодер кращий за випадковий' if tr['val_accuracy'] > rn['val_accuracy'] else
                    'навчений енкодер НЕ кращий за випадковий') + f' за найкращими варіантами: val {tr["val_accuracy"]} vs {rn["val_accuracy"]}.')
    lex = [r for r in res['rows'] if r.get('family') == 'lexical']
    if lex and tr:
        bl = max(lex, key=lambda r: r['val_accuracy'])
        out.append(f'найкращий лексичний контроль: {bl["features"]} — val {bl["val_accuracy"]}, test {bl["test_accuracy"]}; '
                   f'найкращий енкодер — val {tr["val_accuracy"]}, test {tr["test_accuracy"]}.')
    an = res.get('anisotropy') or {}
    if an:
        tl = [v for k, v in an.items() if k.startswith('trained/шар')]
        rl = [v for k, v in an.items() if k.startswith('random_init/шар')]
        if tl and rl:
            out.append(f'анізотропія останнього шару: навчений {tl[-1]}, випадковий {rl[-1]} (1.0 — усі вектори однаково спрямовані; '
                       'вища анізотропія погіршує лінійну роздільність середніх векторів)')
    return out


def to_md(res: dict) -> str:
    L = ['# JM-Language · дослідження лінійної проби (V26.3)', '',
         f'Документи: {res["docs"]}; класів: {res["classes"]}; вхід: {res["input_text"]}; {res["selection"]}.', '',
         f'Фрагменти: {res["segments"]}', '', '| Ознаки | розмірність | val acc | test acc | test macro-F1 |', '|---|---|---|---|---|']
    for r in res['rows']:
        L.append(f'| {r["features"]} | {r["dim"]} | {r["val_accuracy"]} | {r["test_accuracy"]} | {r["test_macro_f1"]} |')
    L += ['', '## Анізотропія (середня косинусна подібність випадкових пар, test, spread8)', '']
    L += [f'- {k}: {v}' for k, v in res.get('anisotropy', {}).items()]
    L += ['', '## Висновки (виведені з таблиці за валідацією)', ''] + [f'- {c}' for c in res.get('conclusions', [])]
    return '\n'.join(L) + '\n'
