"""V27 · JM-Generator — ДОСЛІДНИЦЬКИЙ напрям власної генеративної мовної моделі з нуля (НЕ інтегрується в продукт).

Що є: компактний decoder-only Transformer (каузальна маска, той самий токенізатор BPE JM-Language), авторегресивне
навчання на реальних текстах НАВЧАЛЬНОЇ частини, контрольні точки з продовженням, незалежне оцінювання перплексії на
ВІДКЛАДЕНИХ документах проти частотної (unigram) моделі і тієї самої мережі з випадковими вагами, генерація з
обмеженням на джерела (copy-constrained: на кожному кроці дозволені лише підслова, що є у витягнутих фрагментах
підтверджених рішень) і вимірювання дослівності (частка згенерованих 4-грам, наявних у джерелах).

Чого немає і чому: реальних пар «запит → перевірена відповідь» — 0 (генерувати їх заборонено). Тому модель навчається
лише ПРОДОВЖУВАТИ тексти рішень і НЕ вважається навченою відповідати на юридичні запитання; її вихід не показується
користувачеві і не подається в Cognitive Engine. Encoder-decoder і pointer-generator потребують пар вхід → вихід —
підготовлено лише обмежене декодування з копіюванням (без навчання на парах).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None

CONFIGS = {'tiny': {'d': 128, 'layers': 2, 'heads': 4, 'ff': 512, 'max_len': 128},
           'small': {'d': 192, 'layers': 4, 'heads': 4, 'ff': 768, 'max_len': 128}}

if torch is not None:
    class JMCausal(tnn.Module):
        def __init__(self, vocab_size: int, d=128, layers=2, heads=4, ff=512, max_len=128, dropout=0.1):
            super().__init__()
            self.cfg = {'vocab_size': vocab_size, 'd': d, 'layers': layers, 'heads': heads, 'ff': ff, 'max_len': max_len,
                        'dropout': dropout}
            self.tok = tnn.Embedding(vocab_size, d)
            self.pos = tnn.Embedding(max_len, d)
            lay = tnn.TransformerEncoderLayer(d, heads, ff, dropout, activation='gelu', batch_first=True, norm_first=True)
            self.blocks = tnn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
            self.ln = tnn.LayerNorm(d)
            self.apply(self._init)

        @staticmethod
        def _init(m):
            if isinstance(m, (tnn.Linear, tnn.Embedding)):
                tnn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, tnn.Linear) and m.bias is not None:
                tnn.init.zeros_(m.bias)

        def forward(self, x):
            L = x.shape[1]
            mask = torch.triu(torch.full((L, L), float('-inf')), diagonal=1)
            h = self.tok(x) + self.pos(torch.arange(L).unsqueeze(0))
            h = self.ln(self.blocks(h, mask=mask, is_causal=True))
            return h @ self.tok.weight.t()                  # спільні вагові вхідних і вихідних вкладень


def _seqs(arr: np.ndarray, L: int) -> np.ndarray:
    n = arr.size // L
    return arr[:n * L].astype(np.int64).reshape(n, L)


def train(work_lm: Path, out: Path, *, size: str = 'tiny', batch: int = 32, lr: float = 1e-3, warmup: int = 200,
          max_steps: int = 20000, time_budget_s: float = 3600, ckpt_every: int = 200, seed: int = 27, log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(work_lm) / 'tokens' / 'tokens_meta.json').read_text(encoding='utf-8'))
    V = meta.get('vocab_size') or json.loads((Path(work_lm) / 'pretrain.json').read_text())['config']['vocab_size']
    cfg = CONFIGS[size]
    X = _seqs(np.load(Path(work_lm) / 'tokens' / 'train.npy'), cfg['max_len'])
    torch.manual_seed(seed)
    model = JMCausal(V, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    rng = np.random.RandomState(seed)
    step, active0 = 0, 0.0
    ck = out / 'gen_checkpoint.pt'
    if ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        rng.set_state(st['np_rng'])
        step, active0 = st['step'], st['active_s']
        log(f'  продовжую навчання генератора з кроку {step}')
    clock = D.ActiveClock(active0)

    def lr_at(s):
        return lr * min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max_steps))))

    def save():
        D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'np_rng': rng.get_state(), 'step': step,
                              'active_s': clock.total, 'cfg': model.cfg}, ck)
    stopped, ema = None, None
    while step < max_steps:
        idx = rng.randint(0, len(X), batch)
        xb = torch.from_numpy(X[idx])
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        model.train()
        logits = model(xb[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), xb[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        lv = float(loss.detach())
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        act = clock.tick()
        if step % 50 == 0:
            with open(out / 'gen_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'loss_ema': round(ema, 4), 'ppl_ema': round(math.exp(ema), 1),
                                    'lr': round(lr_at(step), 7), 'active_h': round(act / 3600, 3)}) + '\n')
            if step % 200 == 0:
                log(f'  генератор: крок {step}, перплексія (EMA) {math.exp(ema):.1f}, {act / 3600:.2f} год')
        if step % ckpt_every == 0:
            save()
        if act > time_budget_s:
            stopped = 'time_budget'
            break
    save()
    torch.save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'step': step}, out / 'generator.pt')
    return {'steps': step, 'stopped': stopped or 'max_steps', 'active_hours': round(clock.total / 3600, 3),
            'params': sum(p.numel() for p in model.parameters()), 'tokens_seen': step * batch * (cfg['max_len'] - 1),
            'train_tokens': int(X.size), 'undertrained': (stopped or 'max_steps') != 'max_steps'}


def perplexity(model, X: np.ndarray, *, n: int = 600, batch: int = 32) -> float:
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, min(n, len(X)), batch):
            xb = torch.from_numpy(X[i:i + batch])
            lg = model(xb[:, :-1])
            V = lg.shape[-1]
            tot += float(F.cross_entropy(lg.reshape(-1, V), xb[:, 1:].reshape(-1), reduction='sum'))
            cnt += xb[:, 1:].numel()
    return math.exp(tot / cnt)


def evaluate(work_lm: Path, out: Path, *, n: int = 600) -> dict:
    """Перплексія на ВІДКЛАДЕНИХ документах: навчений генератор / та сама мережа з випадковими вагами / unigram."""
    st = torch.load(Path(out) / 'generator.pt', map_location='cpu', weights_only=False)
    m = JMCausal(**st['cfg'])
    m.load_state_dict(st['state_dict'])
    L = st['cfg']['max_len']
    Xh = _seqs(np.load(Path(work_lm) / 'tokens' / 'heldout.npy'), L)
    tr = np.load(Path(work_lm) / 'tokens' / 'train.npy')
    V = st['cfg']['vocab_size']
    freq = np.bincount(tr.astype(np.int64), minlength=V).astype(np.float64) + 1.0
    lp = np.log(freq / freq.sum())
    tgt = Xh[:n, 1:].ravel()
    uni = math.exp(-lp[tgt].mean())
    torch.manual_seed(1)
    rnd = JMCausal(**st['cfg'])
    return {'step': st['step'], 'heldout_sequences': int(min(n, len(Xh))), 'ppl_trained': round(perplexity(m, Xh, n=n), 2),
            'ppl_random_init': round(perplexity(rnd, Xh, n=n), 1), 'ppl_unigram': round(uni, 1),
            'note': 'перплексія продовження реальних текстів; НЕ міра здатності відповідати на юридичні запитання'}


def constrained_generate(model, tok, prompt: str, sources: list[str], *, max_new: int = 40, ngram_block: int = 3) -> dict:
    """Жадібна генерація, обмежена підсловами з джерел (copy-constrained), з блокуванням повторів n-грам.
    Повертає текст і частку згенерованих 4-грам підслів, що дослівно є в джерелах (дослівність / faithfulness proxy)."""
    src_ids = [tok.encode(s, max_len=4000) for s in sources]
    allowed = sorted({t for s in src_ids for t in s})
    allow = torch.full((model.cfg['vocab_size'],), float('-inf'))
    allow[allowed] = 0.0
    ids = tok.encode(prompt, max_len=model.cfg['max_len'] // 2)[-(model.cfg['max_len'] // 2):]
    gen = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([(ids + gen)[-model.cfg['max_len']:]])
            lg = model(x)[0, -1] + allow
            seq = ids + gen
            if len(seq) >= ngram_block - 1:
                pref = tuple(seq[-(ngram_block - 1):])
                for i in range(len(seq) - ngram_block + 1):
                    if tuple(seq[i:i + ngram_block - 1]) == pref:
                        lg[seq[i + ngram_block - 1]] = float('-inf')
            nxt = int(torch.argmax(lg))
            if not math.isfinite(float(lg[nxt])):
                break
            gen.append(nxt)
    src4 = {tuple(s[i:i + 4]) for s in src_ids for i in range(len(s) - 3)}
    g4 = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
    return {'text': tok.decode(gen), 'tokens': len(gen), 'ids': gen, 'copied_4gram_share': round(sum(g in src4 for g in g4) / len(g4), 4) if g4 else None,
            'status': 'дослідницький вихід — НЕ відповідь системи'}
