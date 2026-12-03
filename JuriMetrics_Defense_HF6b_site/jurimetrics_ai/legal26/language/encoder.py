"""JM-Language: компактний мовний енкодер (Transformer), навчений З НУЛЯ самокерованим методом (masked language modelling)
на реальних офіційних текстах ЄДРСР підтвердженого походження. Жодних сторонніх ваг, ембедингів чи LLM API.

Що є: токенізатор BPE (tokenizer.py) → послідовності по ``max_len`` токенів → енкодер (d, шари, голови) → MLM-голова зі
спільною матрицею вкладень. Навчання — AdamW, прогрів + косинусне згасання, контрольні точки (атомарно) кожні N кроків і
наприкінці, продовження після переривання, бюджет активного часу, контроль оперативної пам'яті, метрики в metrics.jsonl.
Оцінка — на ВІДКЛАДЕНИХ документах (не бачених при навчанні): точність відновлення замаскованих токенів і перплексія
порівняно з (а) частотною моделлю токенів і (б) тією самою мережею з випадковими вагами. Окремо — лінійна проба
представлень на офіційних категоріях справ (той самий чистий поділ, що в JM-Category) проти випадкового енкодера.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D
from jurimetrics_ai.legal26.language.tokenizer import BPE, CLS, MASK, PAD, SEP

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None

CONFIGS = {   # кандидати розміру; вибір — estimate_resources (дані × час × пам'ять), не «чим більше, тим краще»
    'xs': {'d': 128, 'layers': 2, 'heads': 4, 'ff': 512, 'max_len': 128},
    's': {'d': 192, 'layers': 4, 'heads': 4, 'ff': 768, 'max_len': 128},
    'm': {'d': 256, 'layers': 4, 'heads': 4, 'ff': 1024, 'max_len': 256},
    # V26.3: довший контекст — та сама модель «s», позиції розширено до 512 (продовження MLM з init_from)
    's512': {'d': 192, 'layers': 4, 'heads': 4, 'ff': 768, 'max_len': 512},
}


if torch is not None:
    class JMEncoder(tnn.Module):
        def __init__(self, vocab_size: int, d=192, layers=4, heads=4, ff=768, max_len=128, dropout=0.1):
            super().__init__()
            self.cfg = {'vocab_size': vocab_size, 'd': d, 'layers': layers, 'heads': heads, 'ff': ff, 'max_len': max_len,
                        'dropout': dropout}
            self.tok = tnn.Embedding(vocab_size, d, padding_idx=PAD)
            self.pos = tnn.Embedding(max_len, d)
            self.ln = tnn.LayerNorm(d)
            self.drop = tnn.Dropout(dropout)
            layer = tnn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation='gelu')
            self.enc = tnn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out_ln = tnn.LayerNorm(d)
            self.mlm_dense = tnn.Linear(d, d)
            self.mlm_ln = tnn.LayerNorm(d)
            self.mlm_bias = tnn.Parameter(torch.zeros(vocab_size))
            self.apply(self._init)
            with torch.no_grad():
                self.tok.weight[PAD].zero_()

        @staticmethod
        def _init(m):
            # як у BERT: N(0, 0.02) для вкладень і лінійних шарів — інакше спільна матриця виходу дає завеликі логіти
            if isinstance(m, (tnn.Linear, tnn.Embedding)):
                tnn.init.normal_(m.weight, std=0.02)
                if isinstance(m, tnn.Linear) and m.bias is not None:
                    tnn.init.zeros_(m.bias)

        def hidden(self, x):
            pad = x == PAD
            p = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            h = self.drop(self.ln(self.tok(x) + self.pos(p)))
            return self.out_ln(self.enc(h, src_key_padding_mask=pad)), pad

        def mlm_logits(self, h):
            z = self.mlm_ln(F.gelu(self.mlm_dense(h)))
            return z @ self.tok.weight.t() + self.mlm_bias

        def forward(self, x):
            h, _ = self.hidden(x)
            return self.mlm_logits(h)

        def embed_docs(self, X):
            """Середнє контекстних векторів (без PAD) — представлення документа для проб."""
            h, pad = self.hidden(X)
            m = (~pad).unsqueeze(2).float()
            return (h * m).sum(1) / m.sum(1).clamp(min=1)


def n_params(model, *, non_embedding=False) -> int:
    n = sum(p.numel() for p in model.parameters())
    if non_embedding:
        n -= model.tok.weight.numel() + model.pos.weight.numel()
    return int(n)


# ───────────────────────── дані ─────────────────────────
def tokenize_corpus(texts_with_ids, tok: BPE, out_dir: Path, *, holdout_ids: set, log=None) -> dict:
    """Увесь корпус → два плоскі масиви uint16 (train / held-out) з межами документів (SEP між документами)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bufs = {'train': [], 'heldout': []}
    nd = {'train': 0, 'heldout': 0}
    t0 = time.time()
    for i, (did, text) in enumerate(texts_with_ids):
        part = 'heldout' if str(did) in holdout_ids else 'train'
        ids = tok.encode(text)
        bufs[part].append(np.asarray(ids + [SEP], dtype=np.uint16))
        nd[part] += 1
        if log and (i + 1) % 1000 == 0:
            log(f'  токенізовано {i + 1} документів ({time.time() - t0:.0f} с)')
    res = {}
    for part, b in bufs.items():
        arr = np.concatenate(b) if b else np.zeros(0, dtype=np.uint16)
        np.save(out_dir / f'{part}.npy', arr)
        res[part] = {'docs': nd[part], 'tokens': int(arr.size)}
    (out_dir / 'tokens_meta.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    return res


def _sequences(arr: np.ndarray, L: int, offset: int = 0) -> np.ndarray:
    n = (arr.size - offset) // (L - 2)
    body = arr[offset:offset + n * (L - 2)].astype(np.int64).reshape(n, L - 2)
    X = np.empty((n, L), dtype=np.int64)
    X[:, 0] = CLS
    X[:, 1:-1] = body
    X[:, -1] = SEP
    return X


def mask_batch(X: np.ndarray, vocab_size: int, rng: np.random.RandomState, p=0.15):
    # V27.0.1: завжди int64. На Windows RandomState.randint і масиви з int за замовчуванням — 32-бітні (C long), а
    # F.cross_entropy вимагає цілі мітки типу Long → «expected scalar type Long but found Int» у benchmark()/estimate.
    X = np.array(X, dtype=np.int64, copy=True)
    y = np.full_like(X, -100)
    special = (X == PAD) | (X == CLS) | (X == SEP)
    m = (rng.random_sample(X.shape) < p) & ~special
    y[m] = X[m]
    r = rng.random_sample(X.shape)
    X[m & (r < 0.8)] = MASK
    rnd = m & (r >= 0.8) & (r < 0.9)
    X[rnd] = rng.randint(5 + 256, vocab_size, size=int(rnd.sum()))
    return X, y


# ───────────────────────── навчання ─────────────────────────
def pretrain(work: Path, *, size: str = 's', batch: int = 32, lr: float = 5e-4, warmup: int = 300, max_steps: int = 20000,
             time_budget_s: float = 4 * 3600, ckpt_every: int = 200, eval_every: int = 1000, seed: int = 2611,
             min_free_ram_mb: float = 600.0, init_from: Path | None = None, ckpt_name: str = 'checkpoint.pt',
             out_name: str = 'encoder.pt', log=print) -> dict:
    """Самокероване навчання з продовженням: якщо в ``work`` є checkpoint.pt — навчання продовжується з того кроку.
    V26.3: ``init_from`` — почати з навченого енкодера (напр. 128 → 512 позицій: інтерполяція позиційних вкладень)."""
    work = Path(work)
    meta_tok = json.loads((work / 'tokens' / 'tokens_meta.json').read_text(encoding='utf-8'))
    tok = BPE.load(work / 'tokenizer.json')
    V = len(tok.vocab)
    cfg = dict(CONFIGS[size])
    L = cfg['max_len']
    train_arr = np.load(work / 'tokens' / 'train.npy')
    held = np.load(work / 'tokens' / 'heldout.npy')
    Xtr = _sequences(train_arr, L)
    Xho = _sequences(held, L)[:2000]
    torch.manual_seed(seed)
    model = JMEncoder(V, **cfg)
    if init_from is not None and not (work / ckpt_name).is_file():
        st0 = torch.load(init_from, map_location='cpu', weights_only=False)
        base = JMEncoder(**st0['cfg'])
        base.load_state_dict(st0['state_dict'])
        if base.cfg['max_len'] != L:
            from jurimetrics_ai.legal26.language.finetune import extend_positions
            base = extend_positions(base, L)
        model.load_state_dict(base.state_dict())
        log(f'  ініціалізовано з {init_from} (крок {st0.get("step")}), позицій {L}')
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    total = max_steps

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        q = min(1.0, (step - warmup) / max(1, total - warmup))
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))
    rng = np.random.RandomState(seed)
    step, epoch, pos, active0 = 0, 0, 0, 0.0
    order = rng.permutation(len(Xtr))
    ck = work / ckpt_name
    if ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        rng.set_state(st['np_rng'])
        torch.set_rng_state(st['torch_rng'])
        step, epoch, pos, active0, order = st['step'], st['epoch'], st['pos'], st['active_s'], st['order']
        log(f'  продовжую з кроку {step} (епоха {epoch}, {active0 / 3600:.2f} год активного навчання)')
    clock = D.ActiveClock(active0)
    stopped = None
    ema = None
    t_last = time.time()

    def save(final=False):
        D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'np_rng': rng.get_state(),
                              'torch_rng': torch.get_rng_state(), 'step': step, 'epoch': epoch, 'pos': pos,
                              'active_s': clock.total, 'order': order, 'cfg': model.cfg, 'size': size, 'final': final}, ck)
    while step < max_steps:
        if pos >= len(order):
            epoch += 1
            pos = 0
            order = rng.permutation(len(Xtr))
        idx = order[pos:pos + batch]
        pos += batch
        xb, yb = mask_batch(Xtr[idx], V, rng)
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        model.train()
        logits = model(torch.from_numpy(xb))
        loss = F.cross_entropy(logits.view(-1, V), torch.from_numpy(yb).view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        lv = float(loss.detach())
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        act = clock.tick()
        if step % 50 == 0:
            rate = 50 * batch * L / max(time.time() - t_last, 1e-6)
            t_last = time.time()
            fr = D.available_ram_mb()
            rec = {'step': step, 'epoch': epoch, 'loss': round(lv, 4), 'loss_ema': round(ema, 4), 'lr': round(lr_at(step), 6),
                   'active_h': round(act / 3600, 3), 'tokens_per_s': round(rate), 'free_ram_mb': round(fr) if fr else None}
            with open(work / 'metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if step % 200 == 0:
                log(f'  крок {step}: loss {lv:.3f} (EMA {ema:.3f}), {rate:.0f} токенів/с, {act / 3600:.2f} год')
            if fr is not None and fr < min_free_ram_mb:
                stopped = 'low_memory'
        if eval_every and step % eval_every == 0:
            ev = evaluate(model, Xho, V, n=512)
            with open(work / 'metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'heldout': ev}, ensure_ascii=False) + '\n')
            log(f'  відкладені документи: точність MLM {ev["masked_accuracy"]:.3f}, перплексія {ev["perplexity"]:.1f}')
        if step % ckpt_every == 0:
            save()
        if act > time_budget_s:
            stopped = stopped or 'time_budget'
        if stopped:
            break
    stopped = stopped or 'max_steps'
    save(final=stopped == 'max_steps')
    torch.save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'size': size, 'step': step,
                'init_from': str(init_from) if init_from else None}, work / out_name)
    return {'steps': step, 'epochs_completed': epoch, 'stopped': stopped, 'active_hours': round(clock.total / 3600, 3),
            'sequences_train': int(len(Xtr)), 'tokens_train': meta_tok['train']['tokens'], 'params': n_params(model),
            'params_non_embedding': n_params(model, non_embedding=True), 'config': model.cfg}


def evaluate(model, X: np.ndarray, V: int, *, n: int = 2000, seed: int = 7, batch: int = 32) -> dict:
    """Точність і перплексія відновлення замаскованих токенів на ВІДКЛАДЕНИХ послідовностях (фіксоване маскування)."""
    rng = np.random.RandomState(seed)
    X = X[:n]
    tot_loss, tot_n, hit = 0.0, 0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb, yb = mask_batch(X[i:i + batch], V, rng)
            z = model(torch.from_numpy(xb))
            yt = torch.from_numpy(yb)
            m = yt != -100
            if not m.any():
                continue
            tot_loss += float(F.cross_entropy(z[m], yt[m], reduction='sum'))
            hit += int((z[m].argmax(-1) == yt[m]).sum())
            tot_n += int(m.sum())
    return {'masked_tokens': tot_n, 'masked_accuracy': round(hit / max(tot_n, 1), 4),
            'perplexity': round(math.exp(tot_loss / max(tot_n, 1)), 2)}


def unigram_baseline(train_arr: np.ndarray, X: np.ndarray, V: int, *, n: int = 2000, seed: int = 7) -> dict:
    cnt = np.bincount(train_arr.astype(np.int64), minlength=V).astype(np.float64) + 1.0
    cnt[:5] = 1.0
    p = cnt / cnt.sum()
    rng = np.random.RandomState(seed)
    _, y = mask_batch(X[:n], V, rng)
    t = y[y != -100]
    return {'masked_tokens': int(t.size), 'masked_accuracy': round(float((t == int(np.argmax(p))).mean()), 4),
            'perplexity': round(float(math.exp(-np.log(p[t]).mean())), 2)}


def full_eval(work: Path, *, size: str | None = None, log=print) -> dict:
    tok = BPE.load(work / 'tokenizer.json')
    V = len(tok.vocab)
    st = torch.load(work / 'encoder.pt', map_location='cpu', weights_only=False)
    cfg = st['cfg']
    model = JMEncoder(**cfg)
    model.load_state_dict(st['state_dict'])
    L = cfg['max_len']
    held = np.load(work / 'tokens' / 'heldout.npy')
    tr = np.load(work / 'tokens' / 'train.npy')
    Xho = _sequences(held, L)
    torch.manual_seed(1)
    rnd = JMEncoder(**cfg)
    res = {'trained': evaluate(model, Xho, V), 'random_init_same_arch': evaluate(rnd, Xho, V),
           'unigram_frequency': unigram_baseline(tr, Xho, V), 'heldout_sequences': int(min(len(Xho), 2000)),
           'steps': st.get('step'), 'config': cfg}
    log(f'  MLM на відкладених: навчена {res["trained"]}, випадкова {res["random_init_same_arch"]}, частотна {res["unigram_frequency"]}')
    return res


def probe_category(work: Path, export_path: Path, manifest: dict, *, log=print, max_docs_train: int = 4000) -> dict:
    """Лінійна проба: представлення документа (середнє контекстних векторів перших max_len токенів) → офіційна категорія.
    Поділ — той самий чистий, що в JM-Category; ваги енкодера заморожені. Порівняння: навчений vs випадковий енкодер."""
    import gzip
    from jurimetrics_ai.legal26.factlaw_experiments import SoftmaxLR, macro_f1
    tok = BPE.load(work / 'tokenizer.json')
    st = torch.load(work / 'encoder.pt', map_location='cpu', weights_only=False)
    cfg = st['cfg']
    enc = JMEncoder(**cfg)
    enc.load_state_dict(st['state_dict'])
    torch.manual_seed(1)
    rnd = JMEncoder(**cfg)
    want = {p: {str(x['doc_id']): x['label'] for x in manifest[p]} for p in ('train', 'val', 'test')}
    texts = {}
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            d = str(r['doc_id'])
            if any(d in want[p] for p in want):
                texts[d] = r['text']
    classes = sorted({lb for p in want for lb in want[p].values()})
    cidx = {c: i for i, c in enumerate(classes)}
    L = cfg['max_len']

    def emb(model, ids):
        out = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(ids), 64):
                X = D.pad_batch([tok.encode(texts[d], max_len=L - 1, add_special=False)[:L - 1] + [SEP] for d in ids[i:i + 64]], L)
                X = np.concatenate([np.full((len(X), 1), CLS), X[:, :L - 1]], 1)
                out.append(model.embed_docs(torch.from_numpy(X)).numpy())
        return np.vstack(out)
    parts = {p: [d for d in want[p] if d in texts][: (max_docs_train if p == 'train' else None)] for p in want}
    y = {p: np.array([cidx[want[p][d]] for d in parts[p]]) for p in parts}
    res = {'docs': {p: len(v) for p, v in parts.items()}, 'classes': len(classes)}
    for name, model in (('pretrained_encoder', enc), ('random_init_encoder', rnd)):
        E = {p: emb(model, parts[p]) for p in parts}
        mu, sd = E['train'].mean(0), E['train'].std(0) + 1e-6
        E = {p: ((v - mu) / sd).astype(np.float32) for p, v in E.items()}
        lr = SoftmaxLR(l2=1e-3, class_weight=True)
        lr.fit(E['train'], y['train'], len(classes), E['val'], y['val'])
        pt = lr.scores(E['test']).argmax(1)
        pv = lr.scores(E['val']).argmax(1)
        res[name] = {'val_accuracy': round(float((pv == y['val']).mean()), 4), 'test_accuracy': round(float((pt == y['test']).mean()), 4),
                     'test_macro_f1': round(macro_f1(y['test'], pt, len(classes)), 4)}
        log(f'  проба категорії ({name}): test acc {res[name]["test_accuracy"]}, macro-F1 {res[name]["test_macro_f1"]}')
    return res


def benchmark(V: int, size: str, *, batch: int = 32, steps: int = 6) -> dict:
    """Фактична швидкість навчання на цьому комп'ютері (токенів/с) для оцінки доцільного розміру."""
    cfg = CONFIGS[size]
    # V27.0.1: однакова кількість токенів на крок для всіх розмірів (≤ 4096). Раніше s512 з batch=32 давав логіти
    # 32×512×V float32 (> 1 ГБ) і процес оцінки завершувався через нестачу пам'яті (OOM, код -9) до запису resources.json.
    batch = max(1, min(batch, 4096 // cfg['max_len']))
    m = JMEncoder(V, **cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    rng = np.random.RandomState(0)
    X = rng.randint(300, V, size=(batch, cfg['max_len'])).astype(np.int64)      # явний int64 (Windows: C long = 32 біти)
    t = None
    for i in range(steps):
        if i == 1:
            t = time.time()
        xb, yb = mask_batch(X, V, rng)
        loss = F.cross_entropy(m(torch.from_numpy(xb).long()).view(-1, V), torch.from_numpy(yb).long().view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = (time.time() - t) / (steps - 1)
    return {'size': size, 'params': n_params(m), 'params_non_embedding': n_params(m, non_embedding=True), 'batch': batch,
            'sec_per_step': round(dt, 3), 'tokens_per_s': round(batch * cfg['max_len'] / dt)}


def estimate_resources(work: Path, *, hours: float = 6.0, log=print) -> dict:
    """Обсяг корпусу в токенах, ресурси комп'ютера, швидкість і ДОЦІЛЬНИЙ розмір моделі (без обіцянок рівня ChatGPT)."""
    meta = json.loads((work / 'tokens' / 'tokens_meta.json').read_text(encoding='utf-8'))
    tok = BPE.load(work / 'tokenizer.json')
    V = len(tok.vocab)
    T = meta['train']['tokens']
    res = {'corpus_tokens_train': T, 'corpus_tokens_heldout': meta['heldout']['tokens'], 'docs': meta, 'vocab': V,
           'cpu_threads': torch.get_num_threads(), 'cuda': bool(torch.cuda.is_available()),
           'ram_total_mb': D.total_ram_mb(), 'ram_free_mb': D.available_ram_mb(), 'budget_hours': hours, 'sizes': {}}
    for s in CONFIGS:
        need_mb = 4096 * V * 4 * 4 / 2**20 + 200                 # логіти + softmax + градієнт + запас
        free = D.available_ram_mb()
        if free and need_mb > free * 0.8:
            res['sizes'][s] = {'size': s, 'skipped': f'недостатньо вільної пам\'яті: потрібно ≈ {need_mb:.0f} МБ, вільно {free:.0f} МБ'}
            log(f'  розмір {s}: пропущено — {res["sizes"][s]["skipped"]}')
            continue
        try:
            b = benchmark(V, s)
        except (MemoryError, RuntimeError) as e:                  # нестача пам'яті / збій одного розміру не зриває оцінку
            res['sizes'][s] = {'size': s, 'error': f'{type(e).__name__}: {str(e)[:200]}'}
            log(f'  розмір {s}: помилка — {res["sizes"][s]["error"]}')
            continue
        tok_budget = b['tokens_per_s'] * hours * 3600
        b['tokens_in_budget'] = int(tok_budget)
        b['epochs_in_budget'] = round(tok_budget / max(T, 1), 2)
        b['tokens_per_nonemb_param'] = round(T / max(b['params_non_embedding'], 1), 1)
        res['sizes'][s] = b
        log(f'  розмір {s}: {b["params"]:,} параметрів ({b["params_non_embedding"]:,} без вкладень), {b["tokens_per_s"]} токенів/с, '
            f'за {hours} год ≈ {b["epochs_in_budget"]} епох')
    ok = [s for s, b in res['sizes'].items() if b.get('epochs_in_budget', 0) >= 1.0 and b.get('tokens_per_nonemb_param', 0) >= 10]
    res['recommended'] = ok[-1] if ok else 'xs'
    res['honest_scope'] = (f'корпус ≈ {T / 1e6:.1f} млн токенів — це в тисячі разів менше, ніж для великих мовних моделей; '
                           'реалістична мета — компактний енкодер юридичної мови (представлення слів у контексті, '
                           'основа для класифікації / вилучення), а не генеративний діалоговий ШІ рівня ChatGPT')
    return res
