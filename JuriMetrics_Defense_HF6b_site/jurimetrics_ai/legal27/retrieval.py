"""V27 · JM-Retrieval — пошук за юридичними обставинами: bi-encoder з жорсткими негативами, cross-encoder для
переранжування, гібрид з BM25, пошук суперечливих правових позицій, швидкість і стабільність.

Однакова категорія ≠ юридична релевантність. Тому релевантність оцінюється ГРАДУЙОВАНО з різних реальних ознак
(усі — з офіційних метаданих або з правилового витягу з тексту, не експертні; експертна оцінка пар — legal27.pair_judgments):
    3 — та сама основна норма (кодекс + стаття) І той самий відомий результат;
    2 — та сама основна норма;
    1 — та сама офіційна категорія справи;
    0 — інше.
Окремо: «збіг обставин» — частка спільних встановлених обставин (Жаккар множин «так»-обставин) у top-K.

Bi-encoder (JM-Language + контрастне навчання): позитив — інший документ навчальної частини з тією самою основною
нормою (дистанційна розмітка з тексту) або інший фрагмент того самого документа; жорсткий негатив — документ, який
BM25 вважає близьким, але з ІНШОЮ основною нормою (реальні документи, не згенеровані).
Cross-encoder: [CLS] запит (62 підслова) [SEP] документ (63) → оцінка «та сама норма»; переранжує top-N гібрида.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D
from jurimetrics_ai.legal26 import semantic as S

try:
    import torch
    import torch.nn as tnn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None

OPPOSITE = {frozenset(x) for x in (('accusation_upheld', 'accusation_not_upheld'), ('claim_granted', 'claim_refused'),
                                   ('appeal_upheld', 'appeal_overturned'))}


def attach_meta(docs: list[dict], analysis: dict) -> None:
    """Додати до документів основну норму, відомий результат і встановлені обставини (з analysis_v27)."""
    from jurimetrics_ai.legal27.jui_study import UNKNOWN, facts_of, primary_norm
    for d in docs:
        a = analysis.get(str(d['doc_id'])) or {}
        d['norm'] = primary_norm(a) if a else None
        g = a.get('outcome_group')
        d['outcome'] = None if (g in UNKNOWN or str(g).startswith('appeal_') and a.get('instance') == 'first') else g
        d['facts_yes'] = {k for k, v in facts_of(a).items() if v == 'так'} if a else set()


def graded_relevance(q: dict, d: dict) -> int:
    if q.get('norm') and q['norm'] == d.get('norm'):
        return 3 if (q.get('outcome') and q['outcome'] == d.get('outcome')) else 2
    return 1 if q['label'] == d['label'] else 0


def graded_metrics(S_: np.ndarray, qidx, docs, *, exclude_mask=None, top: int = 10) -> dict:
    """nDCG@10 з градуйованою релевантністю (gain 2^rel − 1), P@10(rel ≥ 2), MRR(rel ≥ 2), збіг обставин@10."""
    S_ = S_.astype(np.float32, copy=True)
    if exclude_mask is not None:
        S_[:, exclude_mask] = -np.inf
    per = defaultdict(list)
    norms = np.array([d.get('norm') or '' for d in docs], dtype=object)
    outs = np.array([d.get('outcome') or '' for d in docs], dtype=object)
    labs = np.array([d['label'] for d in docs], dtype=object)
    for i, qi in enumerate(qidx):
        S_[i, qi] = -np.inf
        q = docs[qi]
        rel = np.where((norms == q.get('norm')) & (norms != ''), np.where((outs == q.get('outcome')) & (outs != ''), 3, 2),
                       np.where(labs == q['label'], 1, 0))
        rel = np.where(np.isfinite(S_[i]), rel, 0)
        if not q.get('norm') or (rel >= 2).sum() == 0:
            continue
        order = np.argsort(-S_[i])[:top]
        g = (2.0 ** rel[order] - 1) / np.log2(np.arange(2, 2 + len(order)))
        ideal = np.sort(rel)[::-1][:top]
        ig = ((2.0 ** ideal - 1) / np.log2(np.arange(2, 2 + len(ideal)))).sum()
        per['nDCG@10_graded'].append(g.sum() / ig if ig > 0 else 0.0)
        hit = rel[order] >= 2
        per['P@10_norm'].append(hit.mean())
        h = np.flatnonzero(hit)
        per['MRR_norm'].append(1.0 / (h[0] + 1) if len(h) else 0.0)
        per['P@10_category_only'].append((rel[order] == 1).mean())
        fq = q.get('facts_yes') or set()
        if fq:
            per['facts_jaccard@10'].append(float(np.mean([len(fq & docs[j]['facts_yes']) / max(1, len(fq | docs[j]['facts_yes']))
                                                          for j in order])))
    per = {k: np.asarray(v) for k, v in per.items()}
    return {'mean': {k: round(float(v.mean()), 4) for k, v in per.items()}, 'n_queries': int(len(per.get('nDCG@10_graded', []))),
            '_per': per}


def hard_negatives(docs, train_idx, bm25: S.LexicalIndex, *, k: int = 30, seed: int = 27) -> dict:
    """Для кожного документа навчальної частини з нормою: позитиви (та сама норма, інший документ) і жорсткі
    негативи (top-k BM25 серед навчальних з ІНШОЮ нормою)."""
    rng = np.random.default_rng(seed)
    tr = set(int(i) for i in train_idx)
    by_norm = defaultdict(list)
    for i in tr:
        if docs[i].get('norm'):
            by_norm[docs[i]['norm']].append(i)
    out = {}
    for i in tr:
        nm = docs[i].get('norm')
        if not nm or len(by_norm[nm]) < 2:
            continue
        sc = bm25.scores(docs[i]['qstems'] or docs[i]['stems'][:80])
        order = np.argsort(-sc)
        neg = [int(j) for j in order[:k * 3] if int(j) in tr and docs[int(j)].get('norm') and docs[int(j)]['norm'] != nm][:k]
        pos = [j for j in by_norm[nm] if j != i]
        if neg:
            out[i] = {'pos': pos, 'neg': neg}
    return out


def train_biencoder(init_path, docs, triples: dict, work: Path, *, val_fn=None, steps: int = 2000, batch: int = 24,
                    lr: float = 5e-5, temp: float = 0.05, time_budget_s: float = 2700, eval_every: int = 250, seed: int = 27,
                    log=print) -> dict:
    """InfoNCE: якір (вікно мотивувальної частини) → позитив (вікно документа з тією самою нормою або інший фрагмент
    того самого) проти негативів пакета + по одному жорсткому негативу на якір."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    model, _ = S.load_encoder(init_path)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    keys = list(triples)
    step, best, best_step, hist = 0, -1.0, 0, []
    ck = work / 'bi_checkpoint.pt'
    active0 = 0.0
    if ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        rng, step, best, best_step, hist, active0 = st['rng'], st['step'], st['best'], st['best_step'], st['hist'], st['active_s']
    clock = D.ActiveClock(active0)
    stopped = None
    while step < steps:
        a_idx = rng.choice(keys, size=min(batch, len(keys)), replace=False)
        anc, pos, neg = [], [], []
        for i in a_idx:
            t = triples[int(i)]
            anc.append(docs[int(i)]['qwin'])
            if rng.random() < 0.5:
                pos.append(S._crop(docs[int(rng.choice(t['pos']))]['tokens'], rng))
            else:
                pos.append(S._crop(docs[int(i)]['tokens'], rng))
            neg.append(S._crop(docs[int(rng.choice(t['neg']))]['tokens'], rng))
        model.train()
        za = F.normalize(S.window_vectors(model, anc, train=True), dim=1)
        zp = F.normalize(S.window_vectors(model, pos + neg, train=True), dim=1)
        lg = za @ zp.t() / temp
        loss = F.cross_entropy(lg, torch.arange(len(anc)))
        for g in opt.param_groups:
            g['lr'] = lr * min(1.0, (step + 1) / 100)
        opt.zero_grad()
        loss.backward()
        tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        act = clock.tick()
        if step % 50 == 0:
            with open(work / 'bi_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'loss': round(float(loss.detach()), 4), 'active_h': round(act / 3600, 3)}) + '\n')
        if val_fn is not None and (step % eval_every == 0 or step == steps):
            v = float(val_fn(model))
            hist.append({'step': step, 'val_ndcg10_graded': round(v, 4)})
            log(f'  bi-encoder: крок {step}, val nDCG@10 (градуйована) {v:.4f}')
            if v > best:
                best, best_step = v, step
                D._atomic_torch_save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'step': step}, work / 'bi_best.pt')
            D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng, 'step': step, 'best': best,
                                  'best_step': best_step, 'hist': hist, 'active_s': clock.total}, ck)
        if act > time_budget_s:
            stopped = 'time_budget'
            break
    return {'steps': step, 'stopped': stopped or 'max_steps', 'best_val': round(best, 4), 'best_step': best_step, 'history': hist,
            'active_hours': round(clock.total / 3600, 3)}


if torch is not None:
    class CrossEncoder(tnn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.head = tnn.Linear(encoder.cfg['d'], 1)

        def forward(self, X):
            h, pad = self.encoder.hidden(X)
            return self.head(h[:, 0]).squeeze(1)


def _pair_batch(qs, ds):
    from jurimetrics_ai.legal26.language.tokenizer import CLS, PAD, SEP
    X = np.full((len(qs), 128), PAD, dtype=np.int64)
    for i, (q, d) in enumerate(zip(qs, ds)):
        s = [CLS] + list(q)[:62] + [SEP] + list(d)[:63] + [SEP]
        X[i, :len(s)] = s
    return torch.from_numpy(X)


def train_cross(init_path, docs, triples: dict, work: Path, *, steps: int = 1500, batch: int = 16, lr: float = 5e-5,
                time_budget_s: float = 2400, seed: int = 27, log=print) -> dict:
    """Бінарна задача «та сама основна норма?» на реальних парах: (якір, позитив з тією самою нормою) = 1,
    (якір, жорсткий негатив BM25 з іншою нормою) = 0. Лише навчальна частина."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    enc, _ = S.load_encoder(init_path)
    model = CrossEncoder(enc)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    keys = list(triples)
    clock = D.ActiveClock(0.0)
    step = 0
    while step < steps:
        a = rng.choice(keys, size=min(batch, len(keys)), replace=False)
        qs, ds, ys = [], [], []
        for i in a:
            t = triples[int(i)]
            qs += [docs[int(i)]['qwin']] * 2
            ds += [S._crop(docs[int(rng.choice(t['pos']))]['tokens'], rng, 48, 63),
                   S._crop(docs[int(rng.choice(t['neg']))]['tokens'], rng, 48, 63)]
            ys += [1.0, 0.0]
        model.train()
        loss = F.binary_cross_entropy_with_logits(model(_pair_batch(qs, ds)), torch.tensor(ys))
        opt.zero_grad()
        loss.backward()
        tnn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        act = clock.tick()
        if step % 100 == 0:
            log(f'  cross-encoder: крок {step}, loss {float(loss.detach()):.3f}, {act / 3600:.2f} год')
            with open(work / 'cross_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'loss': round(float(loss.detach()), 4)}) + '\n')
        if act > time_budget_s:
            break
    torch.save({'state_dict': model.state_dict(), 'cfg': enc.cfg, 'step': step}, work / 'cross.pt')
    return {'steps': step, 'active_hours': round(clock.total / 3600, 3)}


def rerank(model, docs, qidx, S_base: np.ndarray, *, top: int = 30, exclude_mask=None) -> np.ndarray:
    """Нові оцінки: top-N за базовою оцінкою переранжовано cross-encoder (документне вікно — перший фрагмент
    мотивувальної частини документа-кандидата); решта — нижче."""
    out = np.full_like(S_base, -1e9, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i, qi in enumerate(qidx):
            s = S_base[i].astype(np.float32, copy=True)
            s[qi] = -np.inf
            if exclude_mask is not None:
                s[exclude_mask] = -np.inf
            cand = np.argsort(-s)[:top]
            sc = model(_pair_batch([docs[qi]['qwin']] * len(cand), [docs[j]['qwin'] for j in cand])).numpy()
            out[i, cand] = sc + 1000.0
    return out


def contradictions(qi: int, ranked: np.ndarray, docs, *, top: int = 20) -> list[dict]:
    """Суперечливі правові позиції серед top-K: пари з ТІЄЮ САМОЮ нормою, що й запит, і протилежними результатами."""
    q = docs[qi]
    same = [int(j) for j in ranked[:top] if docs[int(j)].get('norm') == q.get('norm') and docs[int(j)].get('outcome')]
    out = []
    for a in range(len(same)):
        for b in range(a + 1, len(same)):
            da, db = docs[same[a]], docs[same[b]]
            if frozenset((da['outcome'], db['outcome'])) in OPPOSITE:
                out.append({'a': da['doc_id'], 'b': db['doc_id'], 'norm': q.get('norm'), 'a_outcome': da['outcome'],
                            'b_outcome': db['outcome'], 'shared_facts': sorted(da['facts_yes'] & db['facts_yes'])[:8]})
    return out


def stability(S1: np.ndarray, S2: np.ndarray, *, k: int = 10) -> float:
    """Середній Жаккар top-k для двох різних РЕАЛЬНИХ фрагментів того самого документа-запиту."""
    out = []
    for a, b in zip(S1, S2):
        A, B = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        out.append(len(A & B) / len(A | B))
    return round(float(np.mean(out)), 4)
