"""V26.1 P2: власні нейромережі JM на PyTorch (PyTorch — лише математичний фреймворк).

* Ваги ініціалізуються ВИПАДКОВО (фіксований seed); жодних сторонніх попередньо навчених ваг, ембедингів чи токенізаторів.
* Токенізація — власна: основи слів neural23.stems_of (з маскуванням статей / кодексів / чисел, з урахуванням української
  морфології через стемер JuriMetrics); словник будується ЛИШЕ з навчальної частини.
* Архітектури навмисно компактні (≤ ~3 млн параметрів), бо даних — тисячі, а не мільйони документів:
    TorchMLP        — TF-IDF → прихований шар → класи;
    TextCNN         — вкладення → згортки 2/3/4 → max-pool → класи;
    BiLSTM          — вкладення → двонапрямлений LSTM → mean+max pool → класи;
    TinyTransformer — вкладення + позиції → 2 шари Transformer-енкодера (4 голови) → mean-pool → класи.
* Навчання: AdamW, зважена крос-ентропія (дисбаланс класів), dropout, weight decay, рання зупинка за macro-F1 НА VALIDATION,
  ліміт часу; калібрування — температура на validation.
* Збереження: weights.bin = torch.save({'state_dict': …, 'extra': …}) у байтах; конфігурація / словник — JSON; завантаження з
  ``weights_only=True`` (лише тензори й прості типи — жодного довільного коду).
"""
from __future__ import annotations

import io
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

try:  # torch потрібен лише для глибоких архітектур; без нього решта JuriMetrics працює
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None
    tnn = None
    F = None

PAD, UNK = 0, 1
MAX_PARAMS = 3_500_000


def available() -> bool:
    return torch is not None


# ───────────────────────── словник ─────────────────────────
def build_vocab(stem_lists, *, min_df: int = 2, max_size: int = 30000) -> dict:
    df = Counter()
    for st in stem_lists:
        df.update(set(st))
    voc = [t for t, c in sorted(df.items(), key=lambda x: (-x[1], x[0])) if c >= min_df][:max_size]
    return {t: i + 2 for i, t in enumerate(voc)}


def encode(stems, vocab: dict, max_len: int) -> list[int]:
    ids = [vocab.get(s, UNK) for s in stems[:max_len]]
    return ids or [UNK]


def pad_batch(seqs, max_len: int):
    n = min(max(len(s) for s in seqs), max_len)
    X = np.zeros((len(seqs), n), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[:n]
        X[i, :len(s)] = s
    return X


# ───────────────────────── архітектури ─────────────────────────
if torch is not None:
    class TorchMLP(tnn.Module):
        def __init__(self, n_in, k, hidden=256, dropout=0.3, **_):
            super().__init__()
            self.l1 = tnn.Linear(n_in, hidden)
            self.drop = tnn.Dropout(dropout)
            self.l2 = tnn.Linear(hidden, k)

        def forward(self, x):
            return self.l2(self.drop(F.relu(self.l1(self.drop(x)))))

    class TextCNN(tnn.Module):
        def __init__(self, vocab_size, k, emb=128, channels=128, widths=(2, 3, 4), dropout=0.4, **_):
            super().__init__()
            self.emb = tnn.Embedding(vocab_size, emb, padding_idx=PAD)
            self.convs = tnn.ModuleList(tnn.Conv1d(emb, channels, w, padding=w // 2) for w in widths)
            self.drop = tnn.Dropout(dropout)
            self.out = tnn.Linear(channels * len(widths), k)

        def forward(self, x):
            mask = (x != PAD).unsqueeze(1)
            e = self.drop(self.emb(x)).transpose(1, 2)
            hs = []
            for c in self.convs:
                h = F.relu(c(e))[:, :, :x.shape[1]]
                h = h.masked_fill(~mask, -1e4)
                hs.append(h.max(dim=2).values)
            return self.out(self.drop(torch.cat(hs, dim=1)))

    class BiLSTM(tnn.Module):
        def __init__(self, vocab_size, k, emb=96, hidden=96, dropout=0.4, **_):
            super().__init__()
            self.emb = tnn.Embedding(vocab_size, emb, padding_idx=PAD)
            self.lstm = tnn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
            self.drop = tnn.Dropout(dropout)
            self.out = tnn.Linear(4 * hidden, k)

        def forward(self, x):
            lens = (x != PAD).sum(1).clamp(min=1)
            e = self.drop(self.emb(x))
            packed = tnn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.lstm(packed)
            h, _ = tnn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
            m = (x != PAD).unsqueeze(2).float()
            mean = (h * m).sum(1) / lens.unsqueeze(1).float()
            mx = h.masked_fill(m == 0, -1e4).max(1).values
            return self.out(self.drop(torch.cat([mean, mx], 1)))

    class TinyTransformer(tnn.Module):
        def __init__(self, vocab_size, k, d=128, heads=4, layers=2, ff=256, max_len=512, dropout=0.2, **_):
            super().__init__()
            self.emb = tnn.Embedding(vocab_size, d, padding_idx=PAD)
            self.pos = tnn.Embedding(max_len, d)
            layer = tnn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
            self.enc = tnn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = tnn.LayerNorm(d)
            self.drop = tnn.Dropout(dropout)
            self.out = tnn.Linear(d, k)

        def forward(self, x):
            pad = x == PAD
            p = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            h = self.drop(self.emb(x) + self.pos(p))
            h = self.enc(h, src_key_padding_mask=pad)
            m = (~pad).unsqueeze(2).float()
            h = self.norm((h * m).sum(1) / m.sum(1).clamp(min=1))
            return self.out(self.drop(h))

    ARCHS = {'mlp': TorchMLP, 'textcnn': TextCNN, 'bilstm': BiLSTM, 'transformer': TinyTransformer}
else:  # pragma: no cover
    ARCHS = {}


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def build(arch: str, *, k: int, vocab_size: int = 0, n_in: int = 0, **hp):
    cls = ARCHS[arch]
    m = cls(n_in, k, **hp) if arch == 'mlp' else cls(vocab_size, k, **hp)
    if n_params(m) > MAX_PARAMS:
        raise ValueError(f'{arch}: {n_params(m)} параметрів > {MAX_PARAMS} — надто велика модель для обсягу даних')
    return m


# ───────────────────────── метрики (дзеркало factlaw_experiments) ─────────────────────────
def macro_f1(y, pred, k) -> float:
    f1s = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _to_input(X, idx, seq: bool, max_len: int):
    if seq:
        return torch.from_numpy(pad_batch([X[i] for i in idx], max_len))
    return torch.from_numpy(np.ascontiguousarray(X[idx]))


def logits(model, X, *, seq: bool, max_len: int = 512, bs: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        order = np.argsort([len(x) for x in X]) if seq else np.arange(len(X))
        res = [None] * len(X)
        for i in range(0, len(X), bs):
            idx = order[i:i + bs]
            z = model(_to_input(X, idx, seq, max_len)).float().numpy()
            for j, r in zip(idx, z):
                res[j] = r
        out = np.stack(res)
    return out


def available_ram_mb() -> float | None:
    """Вільна оперативна пам'ять (МБ): psutil → Windows GlobalMemoryStatusEx → /proc/meminfo; None, якщо невідомо."""
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 20
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        import sys as _sys
        if _sys.platform == 'win32':
            class MS(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                            ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong),
                            ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong),
                            ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 2 ** 20
    except Exception:  # noqa: BLE001
        pass
    try:
        for line in open('/proc/meminfo', encoding='ascii'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def total_ram_mb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 20
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        import sys as _sys
        if _sys.platform == 'win32':
            kb = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
            return kb.value / 1024
    except Exception:  # noqa: BLE001
        pass
    try:
        for line in open('/proc/meminfo', encoding='ascii'):
            if line.startswith('MemTotal:'):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


class ActiveClock:
    """Час активного навчання: проміжки > ``gap_s`` між кроками (сон / пауза ноутбука) не зараховуються в бюджет."""

    def __init__(self, start: float = 0.0, gap_s: float = 300.0):
        self.total, self.gap, self._last = float(start), gap_s, time.time()

    def tick(self) -> float:
        now = time.time()
        d = now - self._last
        self._last = now
        if d <= self.gap:
            self.total += d
        return self.total


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    import os as _os
    _os.replace(tmp, path)


def train(model, Xtr, ytr, Xva, yva, k, *, seq: bool, max_len=512, epochs=30, lr=2e-3, wd=1e-4, batch=32,
          class_weight: str | None = 'sqrt', patience=4, seed=2611, time_budget_s=1800, log=None,
          ckpt_dir: Path | None = None, resume: bool = True, min_free_ram_mb: float = 600.0) -> dict:
    """Рання зупинка за macro-F1 на validation; найкращий стан відновлюється.

    V26.2 P6: контрольна точка після КОЖНОЇ епохи (модель, оптимізатор, стани ГВЧ, найкращий стан, історія) — атомарно;
    ``resume`` продовжує з останньої епохи без повного перезапуску; проміжні метрики — metrics.jsonl; бюджет — у
    секундах АКТИВНОГО навчання (сон ноутбука не зараховується); зупинка за браком оперативної пам'яті. Причина зупинки
    записується (``stopped``); ``undertrained`` = True, якщо модель зупинено бюджетом / пам'яттю до ранньої зупинки."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    ytr_t = torch.as_tensor(np.asarray(ytr), dtype=torch.long)
    cnt = np.bincount(np.asarray(ytr), minlength=k).astype(np.float64)
    if class_weight == 'sqrt':
        w = 1.0 / np.sqrt(np.maximum(cnt, 1))
    elif class_weight == 'inv':
        w = 1.0 / np.maximum(cnt, 1)
    else:
        w = np.ones(k)
    w = torch.as_tensor(w / w[cnt > 0].mean(), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best = (-1.0, None, 0)
    hist, bad, start_ep, active0, stopped = [], 0, 1, 0.0, None
    ck = Path(ckpt_dir) / 'checkpoint.pt' if ckpt_dir else None
    if ck is not None:
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        if resume and ck.is_file():
            st = torch.load(ck, map_location='cpu', weights_only=False)
            model.load_state_dict(st['model'])
            opt.load_state_dict(st['opt'])
            torch.set_rng_state(st['torch_rng'])
            rng.set_state(st['np_rng'])
            best = (st['best_f1'], st['best_state'], st['best_ep'])
            hist, bad, start_ep, active0 = st['hist'], st['bad'], st['epoch'] + 1, st['active_s']
            stopped = st.get('final_stopped')
            if log:
                log(f'      відновлено з епохи {st["epoch"]} ({active0:.0f} с активного навчання)')
            if st.get('finished'):
                if best[1] is not None:
                    model.load_state_dict(best[1])
                return {'history': hist, 'best_epoch': best[2], 'best_val_macro_f1': round(best[0], 4), 'seconds': round(active0, 1),
                        'resumed': True, 'stopped': stopped, 'undertrained': stopped in ('time_budget', 'low_memory')}
    clock = ActiveClock(active0)
    finished_reason = None
    for ep in range(start_ep, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for idx in _batches(len(Xtr), batch, rng):
            xb = _to_input(Xtr, idx, seq, max_len)
            loss = F.cross_entropy(model(xb), ytr_t[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            tnn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
            if clock.tick() > time_budget_s * 1.5:      # ліміт часу діє й усередині епохи (дуже повільні епохи)
                break
            if nb % 50 == 0:
                fr = available_ram_mb()
                if fr is not None and fr < min_free_ram_mb:
                    finished_reason = 'low_memory'
                    break
        zv = logits(model, Xva, seq=seq, max_len=max_len)
        f1 = macro_f1(np.asarray(yva), zv.argmax(1), k)
        acc = float((zv.argmax(1) == np.asarray(yva)).mean())
        act = clock.tick()
        fr = available_ram_mb()
        hist.append({'epoch': ep, 'train_loss': round(tot / max(nb, 1), 4), 'val_macro_f1': round(f1, 4), 'val_acc': round(acc, 4),
                     'sec': round(act, 1), 'batches': nb, 'free_ram_mb': round(fr) if fr is not None else None})
        if log:
            log(f'      епоха {ep}: loss {tot / max(nb, 1):.4f}  val macro-F1 {f1:.4f}  acc {acc:.4f}  ({act:.0f} с активних)')
        if f1 > best[0] + 1e-4:
            best = (f1, {kk: v.detach().clone() for kk, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                finished_reason = finished_reason or 'early_stopping'
        if finished_reason is None and act > time_budget_s:
            finished_reason = 'time_budget'
        if finished_reason is None and ep == epochs:
            finished_reason = 'max_epochs'
        if finished_reason:
            hist[-1]['stopped'] = finished_reason
        if ck is not None:
            _atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'torch_rng': torch.get_rng_state(),
                                'np_rng': rng.get_state(), 'best_f1': best[0], 'best_state': best[1], 'best_ep': best[2],
                                'hist': hist, 'bad': bad, 'epoch': ep, 'active_s': act,
                                'finished': finished_reason in ('early_stopping', 'max_epochs'),
                                'final_stopped': finished_reason}, ck)
            with open(Path(ckpt_dir) / 'metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(hist[-1], ensure_ascii=False) + '\n')
        if finished_reason:
            break
    if best[1] is not None:
        model.load_state_dict(best[1])
    return {'history': hist, 'best_epoch': best[2], 'best_val_macro_f1': round(best[0], 4), 'seconds': round(clock.total, 1),
            'stopped': finished_reason, 'undertrained': finished_reason in ('time_budget', 'low_memory')}


# ───────────────────────── серіалізація ─────────────────────────
def state_bytes(model, extra: dict | None = None) -> bytes:
    buf = io.BytesIO()
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'extra': extra or {}}, buf)
    return buf.getvalue()


def load_state(data: bytes) -> dict:
    return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def calibrate_T(z, y) -> float:
    best = (1e18, 1.0)
    for T in (0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0):
        P = softmax(z, T)
        ll = float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())
        if math.isfinite(ll):
            best = min(best, (ll, T))
    return best[1]


def config_json(arch, hp, *, k, vocab_size, n_in, max_len) -> str:
    return json.dumps({'arch': arch, 'hp': hp, 'k': k, 'vocab_size': vocab_size, 'n_in': n_in, 'max_len': max_len},
                      ensure_ascii=False, sort_keys=True)
