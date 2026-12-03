"""V27 · JM-Language V2 — розвиток ТОГО САМОГО енкодера (не нова оболонка): багатозадачне навчання, безперервне
донавчання без забування і набір перевірок «чи покращуються саме контекстні представлення».

Багатозадачне навчання (самокероване, лише реальні тексти навчальної частини):
    L = L_MLM + λ · L_InfoNCE
    L_MLM — відновлення 15 % замаскованих підслів (80/10/10); L_InfoNCE — два різні фрагменти одного документа як
    позитивна пара, інші документи пакета — негативи (симетрично, температура τ). Міток немає.

Безперервне навчання на нових офіційних документах без втрати знань:
    • повторення (rehearsal): кожен пакет = нові документи + частка ρ старих;
    • L2-SP (Li et al. 2018): λ_sp · ‖θ − θ₀‖² до ваг попередньої версії;
    • вимірювання забування: MLM-точність на СТАРИХ відкладених документах до і після; приріст — на НОВИХ відкладених.

Набір оцінювання (однаковий для всіх версій енкодера, випадкових ваг і лексичних методів):
    • MLM: точність / перплексія на відкладених документах (те, що оптимізується);
    • лінійна проба категорії на 8 вікнах — середнє, увага-пулінг (навчена на train, вибір за val), відбілювання;
    • щільний пошук nDCG@10 (запит — вікно мотивувальної частини) — та сама процедура, що в legal26.semantic;
    • анізотропія і контекстність (Ethayarajh 2019): самоподібність того самого підслова в різних контекстах
      (1 — вектор не залежить від контексту, як у статичних вкладень; менше — більш контекстні представлення).
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None


def _load(path):
    from jurimetrics_ai.legal26.semantic import load_encoder
    return load_encoder(path)


def multitask_train(init_path: Path, work: Path, doc_tokens: list[list[int]], *, lam: float = 1.0, temp: float = 0.05,
                    batch: int = 32, cbatch: int = 32, lr: float = 2e-4, warmup: int = 200, max_steps: int = 20000,
                    time_budget_s: float = 3600, ckpt_every: int = 200, seed: int = 27, l2sp: float = 0.0,
                    rehearsal: dict | None = None, log=print) -> dict:
    """MLM на послідовностях з work/tokens/train.npy + InfoNCE на doc_tokens (документи навчальної частини).
    rehearsal = {'old_train': np.ndarray, 'share': 0.5} — для безперервного навчання; l2sp > 0 — тяжіння до θ₀."""
    from jurimetrics_ai.legal26.language.encoder import _sequences, mask_batch
    from jurimetrics_ai.legal26.semantic import _crop, window_vectors
    work = Path(work)
    model, st0 = _load(init_path)
    V = model.cfg['vocab_size']
    L = model.cfg['max_len']
    X = _sequences(np.load(work / 'tokens' / 'train.npy'), L)
    Xold = _sequences(rehearsal['old_train'], L) if rehearsal else None
    theta0 = [p.detach().clone() for p in model.parameters()] if l2sp > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    rng = np.random.RandomState(seed)
    nrng = np.random.default_rng(seed)
    usable = [i for i, t in enumerate(doc_tokens) if len(t) >= 96]
    step, active0 = 0, 0.0
    ck = work / 'mt_checkpoint.pt'
    if ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        rng.set_state(st['np_rng'])
        nrng = st['nrng']
        step, active0 = st['step'], st['active_s']
        log(f'  продовжую багатозадачне навчання з кроку {step}')
    clock = D.ActiveClock(active0)

    def lr_at(s):
        return lr * min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max_steps))))

    def save():
        D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'np_rng': rng.get_state(), 'nrng': nrng,
                              'step': step, 'active_s': clock.total, 'cfg': model.cfg}, ck)
    stopped = None
    ema = {}
    while step < max_steps:
        if Xold is not None and rng.random_sample() < rehearsal.get('share', 0.5):
            idx = rng.randint(0, len(Xold), batch)
            xb, yb = mask_batch(Xold[idx], V, rng)
        else:
            idx = rng.randint(0, len(X), batch)
            xb, yb = mask_batch(X[idx], V, rng)
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        model.train()
        logits = model(torch.from_numpy(xb))
        l_mlm = F.cross_entropy(logits.view(-1, V), torch.from_numpy(yb).view(-1), ignore_index=-100)
        loss = l_mlm
        l_nce = torch.tensor(0.0)
        if lam > 0 and usable:
            di = nrng.choice(usable, size=min(cbatch, len(usable)), replace=False)
            za = F.normalize(window_vectors(model, [_crop(doc_tokens[i], nrng) for i in di], train=True), dim=1)
            zb = F.normalize(window_vectors(model, [_crop(doc_tokens[i], nrng) for i in di], train=True), dim=1)
            lg = za @ zb.t() / temp
            t = torch.arange(len(di))
            l_nce = 0.5 * (F.cross_entropy(lg, t) + F.cross_entropy(lg.t(), t))
            loss = loss + lam * l_nce
        if theta0 is not None:
            loss = loss + l2sp * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), theta0))
        opt.zero_grad()
        loss.backward()
        tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        act = clock.tick()
        for k, v in (('mlm', float(l_mlm.detach())), ('nce', float(l_nce.detach()))):
            ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
        if step % 50 == 0:
            fr = D.available_ram_mb()
            with open(work / 'mt_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'mlm_ema': round(ema['mlm'], 4), 'nce_ema': round(ema['nce'], 4),
                                    'lr': round(lr_at(step), 7), 'active_h': round(act / 3600, 3),
                                    'free_ram_mb': round(fr) if fr else None}) + '\n')
            if step % 200 == 0:
                log(f'  крок {step}: MLM {ema["mlm"]:.3f}, InfoNCE {ema["nce"]:.3f}, {act / 3600:.2f} год')
            if fr is not None and fr < 600:
                stopped = 'low_memory'
        if step % ckpt_every == 0:
            save()
        if act > time_budget_s:
            stopped = stopped or 'time_budget'
        if stopped:
            break
    save()
    torch.save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'step': (st0.get('step') or 0) + step,
                'init_from': str(init_path), 'objective': f'MLM + {lam}·InfoNCE' + (f' + {l2sp}·L2-SP' if l2sp else '')},
               work / 'encoder.pt')
    return {'steps': step, 'stopped': stopped or 'max_steps', 'active_hours': round(clock.total / 3600, 3),
            'final_mlm_ema': round(ema.get('mlm', float('nan')), 4), 'final_nce_ema': round(ema.get('nce', float('nan')), 4),
            'undertrained': (stopped or 'max_steps') != 'max_steps'}


# ───────────────────────── оцінювання ─────────────────────────
def whiten_fit(E: np.ndarray, eps: float = 1e-5):
    mu = E.mean(0)
    C = np.cov((E - mu).T)
    w, Vv = np.linalg.eigh(C)
    W = Vv @ np.diag(1.0 / np.sqrt(np.maximum(w, eps))) @ Vv.T
    return mu, W


def anisotropy(E: np.ndarray, pairs: int = 3000, seed: int = 5) -> float:
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(E), pairs), rng.integers(0, len(E), pairs)
    k = a != b
    A, B = E[a[k]], E[b[k]]
    return round(float(((A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9)).mean()), 4)


def contextuality(model, wins: list[list[int]], *, min_occ: int = 5, max_types: int = 300, seed: int = 3) -> dict:
    """Самоподібність (Ethayarajh 2019) останнього шару: для підслова, що трапляється в ≥ min_occ різних вікнах, —
    середня косинусна подібність його контекстних векторів; поправка на анізотропію — мінус середня подібність
    випадкових токенів. Менше = більш контекстні представлення."""
    from jurimetrics_ai.legal26.language.probe_study import _batch
    from jurimetrics_ai.legal26.language.tokenizer import PAD
    occ = defaultdict(list)
    for wi, w in enumerate(wins):
        for pi, t in enumerate(w):
            occ[t].append((wi, pi + 1))
    rng = np.random.default_rng(seed)
    types = [t for t, v in occ.items() if len({a for a, _ in v}) >= min_occ and t > 10]
    rng.shuffle(types)
    types = types[:max_types]
    need = sorted({wi for t in types for wi, _ in occ[t][:min_occ * 2]})
    pos = {wi: k for k, wi in enumerate(need)}
    model.eval()
    H = []
    with torch.no_grad():
        for i in range(0, len(need), 64):
            x = torch.from_numpy(_batch([wins[j] for j in need[i:i + 64]]))
            h, _ = model.hidden(x)
            H.append(h.numpy())
    H = np.concatenate(H, 0) if H else np.zeros((0, 128, model.cfg['d']))
    sims = []
    allv = []
    for t in types:
        vs = [H[pos[wi], p] for wi, p in occ[t][:min_occ * 2] if wi in pos]
        V = np.array(vs)
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
        S = V @ V.T
        n = len(V)
        sims.append((S.sum() - n) / (n * (n - 1)))
        allv.append(V[0])
    A = np.array(allv)
    base = anisotropy(A) if len(A) > 2 else 0.0
    return {'self_similarity': round(float(np.mean(sims)), 4) if sims else None, 'random_token_similarity': base,
            'adjusted': round(float(np.mean(sims)) - base, 4) if sims else None, 'types': len(types)}


def attention_probe(Htr, ytr, Hva, yva, Hte, yte, k: int, *, epochs: int = 60, seed: int = 27) -> dict:
    """Навчений увага-пулінг над векторами вікон (заморожений енкодер): q·h → softmax по вікнах → лінійна голова.
    H*: (n, K_win, d) з маскою нульових рядків. Вибір епохи — за val."""
    from jurimetrics_ai.legal26.deep import macro_f1
    torch.manual_seed(seed)
    d = Htr.shape[2]
    mu, sd = Htr.reshape(-1, d).mean(0), Htr.reshape(-1, d).std(0) + 1e-6
    T = lambda H: torch.from_numpy(((H - mu) / sd).astype(np.float32))  # noqa: E731
    Xtr, Xva, Xte = T(Htr), T(Hva), T(Hte)
    q = tnn.Linear(d, 1)
    head = tnn.Linear(d, k)
    opt = torch.optim.Adam(list(q.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=1e-4)
    ytr_t = torch.from_numpy(np.asarray(ytr))

    def fwd(X):
        a = torch.softmax(q(X).squeeze(2), 1).unsqueeze(2)
        return head((X * a).sum(1))
    best = (-1, None, None)
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 128):
            j = perm[i:i + 128]
            loss = F.cross_entropy(fwd(Xtr[j]), ytr_t[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = float((fwd(Xva).argmax(1).numpy() == np.asarray(yva)).mean())
            if va > best[0]:
                best = (va, ep, fwd(Xte).argmax(1).numpy())
    va, ep, pt = best
    return {'val_accuracy': round(va, 4), 'epoch': ep, 'test_accuracy': round(float((pt == np.asarray(yte)).mean()), 4),
            'test_macro_f1': round(macro_f1(np.asarray(yte), pt, k), 4)}


def evaluate_suite(encoders: dict, docs: list[dict], tok, out: Path, *, log=print, retrieval: bool = True) -> dict:
    """encoders = {назва: шлях або 'random'}; docs — з legal26.semantic_study.prepare (split, label, wins, qwin, qstems)."""
    from jurimetrics_ai.legal26 import semantic as S
    from jurimetrics_ai.legal26.language.encoder import JMEncoder, _sequences, evaluate
    from jurimetrics_ai.legal26.language.probe_study import layer_means, probe
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.array([d['label'] for d in docs])
    classes = sorted(set(labels))
    ci = {c: i for i, c in enumerate(classes)}
    yall = np.array([ci[c] for c in labels])
    split = np.array([d['split'] for d in docs])
    tr, va, te = (np.flatnonzero(split == s) for s in ('train', 'val', 'test'))
    is_test = split == 'test'
    res = {'docs': {'train': len(tr), 'val': len(va), 'test': len(te)}, 'classes': len(classes), 'encoders': {}}
    held = None
    work_lm = None
    for name, path in encoders.items():
        t0 = time.time()
        if path == 'random':
            base = next(p for p in encoders.values() if p != 'random')
            m0, _ = _load(base)
            torch.manual_seed(1)
            model, step = JMEncoder(**m0.cfg), 0
        else:
            model, st = _load(path)
            step = st.get('step')
            work_lm = work_lm or Path(path).parent
        r = {'step': step}
        if held is None:
            for cand in [Path(p).parent for p in encoders.values() if p != 'random']:
                if (cand / 'tokens' / 'heldout.npy').is_file():
                    held = _sequences(np.load(cand / 'tokens' / 'heldout.npy'), model.cfg['max_len'])[:1000]
                    break
        if held is not None:
            r['mlm_heldout'] = evaluate(model, held, model.cfg['vocab_size'], n=1000)
        flat, owner = [], []
        for i, d in enumerate(docs):
            for w in d['wins']:
                flat.append(w)
                owner.append(i)
        Hl = layer_means(model, flat)                             # (n_win, layers+1, d)
        owner = np.asarray(owner)
        nl = Hl.shape[1]
        A = np.zeros((len(docs), nl, Hl.shape[2]), np.float32)
        np.add.at(A, owner, Hl)
        A /= np.bincount(owner, minlength=len(docs))[:, None, None]
        last = A[:, -1]
        r['anisotropy_last'] = anisotropy(last[te])
        r['probe_mean_last'] = probe(last[tr], yall[tr], last[va], yall[va], last[te], yall[te], len(classes))
        r['probe_mean_all_layers'] = probe(A[tr].reshape(len(tr), -1), yall[tr], A[va].reshape(len(va), -1), yall[va],
                                           A[te].reshape(len(te), -1), yall[te], len(classes))
        mu, W = whiten_fit(last[tr])
        Wt = (last - mu) @ W
        r['anisotropy_whitened'] = anisotropy(Wt[te])
        r['probe_whitened_last'] = probe(Wt[tr], yall[tr], Wt[va], yall[va], Wt[te], yall[te], len(classes))
        Kw = max(len(d['wins']) for d in docs)
        Hw = np.zeros((len(docs), Kw, Hl.shape[2]), np.float32)
        cnt = np.zeros(len(docs), int)
        for (i, h) in zip(owner, Hl[:, -1]):
            Hw[i, cnt[i]] = h
            cnt[i] += 1
        r['probe_attention_pool'] = attention_probe(Hw[tr], yall[tr], Hw[va], yall[va], Hw[te], yall[te], len(classes))
        r['contextuality'] = contextuality(model, [d['wins'][0] for d in docs[:1500]])
        if retrieval:
            def emb(X):
                return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
            Q = layer_means(model, [docs[i]['qwin'] for i in te])[:, -1]
            Qv = layer_means(model, [docs[i]['qwin'] for i in va])[:, -1]
            for tag, E, Qt, Qvv in (('mean', emb(last), emb(Q), emb(Qv)),
                                    ('whitened', emb((last - mu) @ W), emb((Q - mu) @ W), emb((Qv - mu) @ W))):
                mt = S.rank_metrics(Qt @ E.T, labels[te], labels, self_idx=te)
                mv = S.rank_metrics(Qvv @ E.T, labels[va], labels, self_idx=va, exclude_mask=is_test)
                r[f'retrieval_{tag}'] = {'val': mv['mean'], 'test': mt['mean']}
        r['seconds'] = round(time.time() - t0, 1)
        res['encoders'][name] = r
        log(f'  {name}: MLM {r.get("mlm_heldout", {}).get("masked_accuracy")}, проба {r["probe_mean_last"]["test_accuracy"]} / '
            f'увага {r["probe_attention_pool"]["test_accuracy"]} / відбілена {r["probe_whitened_last"]["test_accuracy"]}, '
            f'пошук {r.get("retrieval_mean", {}).get("test", {}).get("nDCG@10")} / відбілений '
            f'{r.get("retrieval_whitened", {}).get("test", {}).get("nDCG@10")}, контекстність {r["contextuality"]["adjusted"]}')
        (out / 'lm_v2_eval.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    return res


def _seq_from_docs(doc_tokens: list[list[int]], L: int = 128) -> np.ndarray:
    from jurimetrics_ai.legal26.language.tokenizer import CLS, SEP
    flat = []
    for t in doc_tokens:
        flat.extend(t)
        flat.append(SEP)
    arr = np.asarray(flat, dtype=np.int64)
    n = arr.size // (L - 2)
    X = np.empty((n, L), dtype=np.int64)
    X[:, 0] = CLS
    X[:, 1:-1] = arr[:n * (L - 2)].reshape(n, L - 2)
    X[:, -1] = SEP
    return X


def continual_experiment(init_path: Path, old_docs: list[list[int]], new_docs: list[list[int]], out: Path, *,
                         steps: int = 600, batch: int = 32, lr: float = 2e-4, l2sp: float = 1e-3, share: float = 0.5,
                         seed: int = 27, log=print) -> dict:
    """Безперервне донавчання на НОВИХ реальних документах (яких енкодер не бачив; у пілоті — відкладена частина) трьома способами з однаковим бюджетом
    кроків: (a) просте донавчання; (b) повторення ρ старих послідовностей; (c) L2-SP до попередніх ваг.
    Забування = зміна MLM-точності на ВІДКЛАДЕНИХ старих документах; приріст — на відкладених нових."""
    from jurimetrics_ai.legal26.language.encoder import evaluate, mask_batch
    rng = np.random.default_rng(seed)
    def split(docs):
        idx = rng.permutation(len(docs))
        k = max(1, len(docs) // 10)
        return [docs[i] for i in idx[k:]], [docs[i] for i in idx[:k]]
    old_tr, old_ho = split(old_docs)
    new_tr, new_ho = split(new_docs)
    Xo, Xn = _seq_from_docs(old_tr), _seq_from_docs(new_tr)
    Ho, Hn = _seq_from_docs(old_ho)[:600], _seq_from_docs(new_ho)[:600]
    base, _ = _load(init_path)
    V = base.cfg['vocab_size']
    before = {'old_heldout': evaluate(base, Ho, V, n=600), 'new_heldout': evaluate(base, Hn, V, n=600)}
    res = {'docs': {'old_train': len(old_tr), 'old_heldout': len(old_ho), 'new_train': len(new_tr), 'new_heldout': len(new_ho)},
           'steps': steps, 'before': before, 'variants': {}}
    for name in ('naive', 'rehearsal', 'l2sp'):
        model, _ = _load(init_path)
        theta0 = [p.detach().clone() for p in model.parameters()]
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        r2 = np.random.RandomState(seed)
        t0 = time.time()
        for s in range(steps):
            src = Xo if (name == 'rehearsal' and r2.random_sample() < share) else Xn
            xb, yb = mask_batch(src[r2.randint(0, len(src), batch)], V, r2)
            model.train()
            lg = model(torch.from_numpy(xb))
            loss = F.cross_entropy(lg.view(-1, V), torch.from_numpy(yb).view(-1), ignore_index=-100)
            if name == 'l2sp':
                loss = loss + l2sp * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), theta0))
            opt.zero_grad()
            loss.backward()
            tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        after = {'old_heldout': evaluate(model, Ho, V, n=600), 'new_heldout': evaluate(model, Hn, V, n=600)}
        res['variants'][name] = {'after': after, 'seconds': round(time.time() - t0, 1),
                                 'forgetting_old_acc': round(after['old_heldout']['masked_accuracy'] - before['old_heldout']['masked_accuracy'], 4),
                                 'gain_new_acc': round(after['new_heldout']['masked_accuracy'] - before['new_heldout']['masked_accuracy'], 4)}
        log(f'  безперервне навчання [{name}]: старі {res["variants"][name]["forgetting_old_acc"]:+.4f}, нові {res["variants"][name]["gain_new_acc"]:+.4f}')
        Path(out).mkdir(parents=True, exist_ok=True)                 # проміжне збереження після кожного варіанта
        (Path(out) / 'continual_partial.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'continual.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    return res
