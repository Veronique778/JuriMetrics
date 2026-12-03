"""V26.3 · JM-Language: довший контекст і донавчення (fine-tuning) енкодера на офіційних категоріях.

Довший контекст. Енкодер V26.2 має 128 позицій. Варіанти, що порівнюються на одному протоколі:
  (а) ієрархічний: документ = K вікон по 128, вектор документа — усереднення / увага над векторами вікон (позиції не
      змінюються; контекст усередині вікна 128, але покривається весь документ);
  (б) розширення позицій до 512 (лінійна інтерполяція наявних позиційних вкладень, Chen et al. 2023 «position
      interpolation») + коротке продовження MLM на послідовностях 512 — справжній довший контекст уваги.
Обчислення уваги зростає квадратично (512² / 128² = 16× на шар на вікно; на токен — 4×), тому (б) запускається лише з
окремим бюджетом часу.

Донавчення. Енкодер + пулінг вікон + лінійна голова, усі ваги навчаються на мітках ОФІЦІЙНИХ категорій ЄДРСР (train),
рання зупинка й вибір епохи — за validation; тест — один раз. Контрольні точки щоепохи, продовження після переривання,
бюджет активного часу, контроль пам'яті. Порівняння: та сама архітектура з випадкових ваг (без MLM), заморожена проба,
TF-IDF, гібрид JM-Category. Жодних сторонніх ваг чи синтетичних прикладів.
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


def extend_positions(model, new_len: int):
    """Нова модель з max_len = new_len; позиційні вкладення — лінійна інтерполяція старих (без випадкових нових)."""
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    cfg = dict(model.cfg, max_len=new_len)
    m = JMEncoder(**cfg)
    sd = {k: v for k, v in model.state_dict().items() if k != 'pos.weight'}
    m.load_state_dict(sd, strict=False)
    old = model.pos.weight.detach()
    with torch.no_grad():
        src = torch.linspace(0, old.shape[0] - 1, new_len)
        lo = src.floor().long().clamp(max=old.shape[0] - 1)
        hi = (lo + 1).clamp(max=old.shape[0] - 1)
        w = (src - lo.float()).unsqueeze(1)
        m.pos.weight.copy_(old[lo] * (1 - w) + old[hi] * w)
    return m


if torch is not None:
    class DocClassifier(tnn.Module):
        """Енкодер JM-Language над K вікнами документа → увага-пулінг вікон → лінійна голова."""

        def __init__(self, encoder, k: int, *, dropout: float = 0.1):
            super().__init__()
            self.encoder = encoder
            d = encoder.cfg['d']
            self.att = tnn.Linear(d, 1)
            self.drop = tnn.Dropout(dropout)
            self.head = tnn.Linear(d, k)

        def window_vecs(self, X):                      # X: (B*K, L)
            h, pad = self.encoder.hidden(X)
            m = (~pad).unsqueeze(2).float()
            return (h * m).sum(1) / m.sum(1).clamp(min=1)

        def forward(self, X, n_win):                  # X: (B, K, L), n_win: (B,)
            B, K, L = X.shape
            v = self.window_vecs(X.view(B * K, L)).view(B, K, -1)
            mask = torch.arange(K).unsqueeze(0) < n_win.unsqueeze(1)
            a = self.att(v).squeeze(2).masked_fill(~mask, -1e9)
            p = torch.softmax(a, 1).unsqueeze(2)
            return self.head(self.drop((v * p).sum(1)))


def _pack(win_lists, K: int, L: int):
    from jurimetrics_ai.legal26.language.tokenizer import CLS, PAD, SEP
    X = np.full((len(win_lists), K, L), PAD, dtype=np.int64)
    n = np.zeros(len(win_lists), dtype=np.int64)
    for i, ws in enumerate(win_lists):
        ws = [w for w in ws if len(w)][:K] or [[]]
        n[i] = max(1, len(ws))
        for j, w in enumerate(ws):
            s = [CLS] + list(w)[:L - 2] + [SEP]
            X[i, j, :len(s)] = s
    return X, n


def finetune(encoder, train, val, k: int, work: Path, *, K: int = 8, L: int = 128, epochs: int = 6, batch: int = 8,
             lr: float = 5e-5, head_lr: float = 1e-3, time_budget_s: float = 4 * 3600, min_free_ram_mb: float = 600.0,
             seed: int = 263, resume: bool = True, log=print) -> dict:
    """train / val = (списки вікон документів, мітки np.array). Вибір епохи — за macro-F1 на validation."""
    from jurimetrics_ai.legal26.deep import macro_f1
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = DocClassifier(encoder, k)
    enc_p = list(model.encoder.parameters())
    head_p = [p for n, p in model.named_parameters() if not n.startswith('encoder.')]
    opt = torch.optim.AdamW([{'params': enc_p, 'lr': lr}, {'params': head_p, 'lr': head_lr}], weight_decay=0.01)
    Xtr, ntr = _pack(train[0], K, L)
    Xva, nva = _pack(val[0], K, L)
    ytr, yva = np.asarray(train[1]), np.asarray(val[1])
    cnt = np.bincount(ytr, minlength=k).astype(np.float32)
    cw = torch.tensor(len(ytr) / (k * np.maximum(cnt, 1)), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    ep, pos, active0, best, best_ep, hist = 0, 0, 0.0, -1.0, -1, []
    order = rng.permutation(len(ytr))
    ck = work / 'finetune_checkpoint.pt'
    if resume and ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        ep, pos, active0, best, best_ep, hist, order, rng = (st['epoch'], st['pos'], st['active_s'], st['best'], st['best_ep'],
                                                              st['hist'], st['order'], st['rng'])
        log(f'  продовжую донавчення: епоха {ep}, позиція {pos}')
    clock = D.ActiveClock(active0)
    steps_per_ep = math.ceil(len(ytr) / batch)
    total = steps_per_ep * epochs
    base = [lr, head_lr]

    def save():
        D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'epoch': ep, 'pos': pos,
                              'active_s': clock.total, 'best': best, 'best_ep': best_ep, 'hist': hist, 'order': order,
                              'rng': rng, 'cfg': encoder.cfg, 'k': k, 'K': K, 'L': L}, ck)

    def predict(X, n):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 16):
                out.append(model(torch.from_numpy(X[i:i + 16]), torch.from_numpy(n[i:i + 16])).numpy())
        return np.vstack(out)
    stopped = None
    while ep < epochs and not stopped:
        model.train()
        while pos < len(order):
            idx = order[pos:pos + batch]
            pos += batch
            step = ep * steps_per_ep + pos // batch
            q = min(1.0, step / max(1, total))
            for g, b0 in zip(opt.param_groups, base):
                g['lr'] = b0 * min(1.0, (step + 1) / 50) * (0.5 * (1 + math.cos(math.pi * q)))
            z = model(torch.from_numpy(Xtr[idx]), torch.from_numpy(ntr[idx]))
            loss = F.cross_entropy(z, torch.from_numpy(ytr[idx]), weight=cw)
            opt.zero_grad()
            loss.backward()
            tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            act = clock.tick()
            if (pos // batch) % 50 == 0:
                fr = D.available_ram_mb()
                with open(work / 'finetune_metrics.jsonl', 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'epoch': ep, 'pos': int(pos), 'loss': round(float(loss.detach()), 4),
                                        'active_h': round(act / 3600, 3), 'free_ram_mb': round(fr) if fr else None}) + '\n')
                if fr is not None and fr < min_free_ram_mb:
                    stopped = 'low_memory'
                if (pos // batch) % 200 == 0:
                    save()
            if act > time_budget_s:
                stopped = stopped or 'time_budget'
            if stopped:
                break
        if stopped and pos < len(order):
            break
        Z = predict(Xva, nva)
        pv = Z.argmax(1)
        f1 = macro_f1(yva, pv, k)
        acc = float((pv == yva).mean())
        hist.append({'epoch': ep + 1, 'val_acc': round(acc, 4), 'val_macro_f1': round(f1, 4), 'active_h': round(clock.total / 3600, 3)})
        log(f'  епоха {ep + 1}: val acc {acc:.4f}, macro-F1 {f1:.4f}')
        with open(work / 'finetune_metrics.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(hist[-1]) + '\n')
        if f1 > best:
            best, best_ep = f1, ep + 1
            D._atomic_torch_save({'state_dict': model.state_dict(), 'cfg': encoder.cfg, 'k': k, 'K': K, 'L': L, 'epoch': ep + 1},
                                 work / 'finetune_best.pt')
        ep += 1
        pos = 0
        order = rng.permutation(len(ytr))
        save()
    stopped = stopped or 'epochs_done'
    save()
    return {'epochs_completed': ep, 'stopped': stopped, 'best_epoch': best_ep, 'best_val_macro_f1': round(best, 4),
            'history': hist, 'active_hours': round(clock.total / 3600, 3), 'undertrained': stopped != 'epochs_done',
            'note': ('зупинено до завершення запланованих епох — модель може бути недонавченою; це не доказ неефективності')
            if stopped != 'epochs_done' else None}


def evaluate_test(work: Path, test, k: int, *, log=print) -> dict:
    """Один раз: найкраща за validation епоха → тест."""
    from jurimetrics_ai.legal26.deep import macro_f1
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    st = torch.load(Path(work) / 'finetune_best.pt', map_location='cpu', weights_only=False)
    model = DocClassifier(JMEncoder(**st['cfg']), k)
    model.load_state_dict(st['state_dict'])
    model.eval()
    X, n = _pack(test[0], st['K'], st['L'])
    y = np.asarray(test[1])
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            out.append(model(torch.from_numpy(X[i:i + 16]), torch.from_numpy(n[i:i + 16])).numpy())
    Z = np.vstack(out)
    p = Z.argmax(1)
    top3 = np.argsort(-Z, 1)[:, :3]
    res = {'epoch': st['epoch'], 'n': int(len(y)), 'accuracy': round(float((p == y).mean()), 4),
           'macro_f1': round(macro_f1(y, p, k), 4), 'top3': round(float((top3 == y[:, None]).any(1).mean()), 4)}
    log(f'  тест (один раз): {res}')
    return res
