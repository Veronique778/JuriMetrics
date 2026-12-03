"""V26.3 · JM-Semantic — чиста модель текстових представлень для семантичного пошуку (рівень L4).

Замість старої JM-Neural (213 документів непідтвердженого походження — заблокована в режимі verified-only) — енкодер
JM-Language (навчений з нуля, MLM) донавчається САМОКЕРОВАНО контрастним методом лише на підтверджених документах
навчальної частини: позитивна пара — два різні фрагменти ОДНОГО реального документа, негативи — фрагменти інших
документів у пакеті (InfoNCE). Міток, згенерованих запитів, перефразувань чи сторонніх ваг немає.

Оцінювання (незалежне від навчання): запит — фрагмент мотивувальної частини документа відкладеної частини (опис
обставин, маскування як у JM-Category), корпус пошуку — усі підтверджені документи без самого запиту. Релевантність —
ПРОКСІ з офіційних метаданих: та сама офіційна категорія справи ЄДРСР. Це не експертні судження про релевантність;
експертний набір запитів збирається окремо (legal26.annotation, після схвалення протоколу). Метрики: Precision@K,
Recall@K, MRR, nDCG@10, MAP@100 з парним бутстреп-ДІ різниць. Усі вибори (шар, контрольна точка, вага гібрида) — за
валідаційними запитами; тестові — лише фінальне звітування, один раз.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D

try:
    import torch
    import torch.nn.functional as F
except Exception:  # noqa: BLE001
    torch = None

VERSION = 'jm-semantic-26.3.0'
DIR_NAME = 'jm_semantic26'
KS = (1, 5, 10, 100)
CRITERIA = {
    'primary_metric': 'nDCG@10 на тестових запитах (релевантність = та сама офіційна категорія)',
    'non_inferiority_vs': 'BM25 (лексичний пошук)', 'margin': 0.02,
    'superiority_vs': ('та сама конфігурація з ВИПАДКОВИМИ вагами енкодера (для гібрида — гібрид BM25 + випадковий енкодер); '
                       'нижня межа 95 % ДІ різниці > 0'),
    'selection': 'лише за валідаційними запитами', 'data': 'лише документи підтвердженого походження (official_fulltext_verified_v1)',
}
_CACHE: dict = {}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def models_root(profile_dir) -> Path:
    return Path(profile_dir) / 'models' / DIR_NAME


# ───────────────────────── лексичні базові методи ─────────────────────────
class LexicalIndex:
    """BM25 (k1 = 1.2, b = 0.75) або TF-IDF-косинус на тих самих основах слів, що в JM-Category (neural23.stems_of)."""

    def __init__(self, kind: str = 'bm25', k1: float = 1.2, b: float = 0.75):
        self.kind, self.k1, self.b = kind, k1, b

    def fit(self, stem_lists):
        self.N = len(stem_lists)
        self.post = defaultdict(list)
        self.dl = np.array([len(s) for s in stem_lists], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.N else 1.0
        for i, s in enumerate(stem_lists):
            for t, c in Counter(s).items():
                self.post[t].append((i, c))
        self.post = {t: (np.array([i for i, _ in v], dtype=np.int32), np.array([c for _, c in v], dtype=np.float32))
                     for t, v in self.post.items()}
        self.idf = {t: math.log(1 + (self.N - len(v[0]) + 0.5) / (len(v[0]) + 0.5)) for t, v in self.post.items()}
        if self.kind == 'tfidf':
            norm = np.zeros(self.N, dtype=np.float64)
            for t, (ii, cc) in self.post.items():
                w = (1 + np.log(cc)) * self.idf[t]
                np.add.at(norm, ii, w * w)
            self.norm = np.sqrt(np.maximum(norm, 1e-12)).astype(np.float32)
        return self

    def scores(self, stems) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        qc = Counter(stems)
        for t, qn in qc.items():
            if t not in self.post:
                continue
            ii, cc = self.post[t]
            idf = self.idf[t]
            if self.kind == 'bm25':
                s[ii] += idf * cc * (self.k1 + 1) / (cc + self.k1 * (1 - self.b + self.b * self.dl[ii] / self.avgdl))
            else:
                s[ii] += ((1 + np.log(cc)) * idf) * ((1 + math.log(qn)) * idf)
        if self.kind == 'tfidf':
            s /= self.norm
        return s


# ───────────────────────── енкодер ─────────────────────────
def load_encoder(path):
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    st = torch.load(path, map_location='cpu', weights_only=False)
    m = JMEncoder(**st['cfg'])
    m.load_state_dict(st.get('state_dict') or st.get('model'))
    return m, st


def window_vectors(model, wins, *, layer: int = -1, bs: int = 64, train: bool = False):
    """Усереднення контекстних векторів обраного шару (без PAD) для кожного вікна. layer=-1 — останній (з out_ln)."""
    from jurimetrics_ai.legal26.language.probe_study import _batch
    from jurimetrics_ai.legal26.language.tokenizer import PAD
    outs = []
    for i in range(0, len(wins), bs):
        x = torch.from_numpy(_batch(wins[i:i + bs]))
        pad = x == PAD
        p = torch.arange(x.shape[1]).unsqueeze(0)
        h = model.drop(model.ln(model.tok(x) + model.pos(p)))
        layers = list(model.enc.layers)
        stop = len(layers) if layer == -1 else layer
        for j, lay in enumerate(layers[:stop]):
            h = lay(h, src_key_padding_mask=pad)
        if layer == -1:
            h = model.out_ln(h)
        m = (~pad).unsqueeze(2).float()
        outs.append((h * m).sum(1) / m.sum(1).clamp(min=1))
    return torch.cat(outs, 0) if train else torch.cat(outs, 0).detach().numpy()


def embed_docs(model, win_lists, *, layer: int = -1) -> np.ndarray:
    """Вектор документа = середнє векторів його вікон, нормоване (косинусна подібність = скалярний добуток)."""
    model.eval()
    flat, owner = [], []
    for i, ws in enumerate(win_lists):
        for w in ws:
            flat.append(w)
            owner.append(i)
    with torch.no_grad():
        H = window_vectors(model, flat, layer=layer)
    owner = np.asarray(owner)
    E = np.zeros((len(win_lists), H.shape[1]), dtype=np.float32)
    np.add.at(E, owner, H)
    E /= np.maximum(np.bincount(owner, minlength=len(win_lists)), 1)[:, None]
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)


def _crop(ids, rng, lo=48, hi=126):
    n = len(ids)
    L = int(rng.integers(lo, hi + 1))
    if n <= L:
        return list(ids)
    s = int(rng.integers(0, n - L + 1))
    return list(ids[s:s + L])


def contrastive_train(model, docs_tokens, work: Path, *, val_fn=None, steps: int = 3000, batch: int = 32, lr: float = 1e-4,
                      temp: float = 0.05, warmup: int = 100, time_budget_s: float = 3600, ckpt_every: int = 100,
                      eval_every: int = 250, seed: int = 263, min_free_ram_mb: float = 600.0, resume: bool = True, log=print) -> dict:
    """InfoNCE на парах «два різні фрагменти одного документа» (самокероване; лише навчальна частина).
    ``val_fn(model) -> float`` — метрика на ВАЛІДАЦІЙНИХ запитах; найкраща контрольна точка зберігається як best.pt."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    step, active0, best, best_step, hist = 0, 0.0, -1.0, 0, []
    ck = work / 'contrastive_checkpoint.pt'
    if resume and ck.is_file():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        rng = st['rng']
        step, active0, best, best_step, hist = st['step'], st['active_s'], st['best'], st['best_step'], st['hist']
        log(f'  продовжую контрастне навчання з кроку {step}')
    clock = D.ActiveClock(active0)
    usable = [i for i, t in enumerate(docs_tokens) if len(t) >= 96]

    def lr_at(s):
        return lr * min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))

    def save():
        D._atomic_torch_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng, 'step': step,
                              'active_s': clock.total, 'best': best, 'best_step': best_step, 'hist': hist,
                              'cfg': model.cfg}, ck)
    stopped = None
    while step < steps:
        idx = rng.choice(usable, size=min(batch, len(usable)), replace=False)
        a = [_crop(docs_tokens[i], rng) for i in idx]
        b = [_crop(docs_tokens[i], rng) for i in idx]
        model.train()
        za = F.normalize(window_vectors(model, a, train=True), dim=1)
        zb = F.normalize(window_vectors(model, b, train=True), dim=1)
        logits = za @ zb.t() / temp
        tgt = torch.arange(len(idx))
        loss = 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        act = clock.tick()
        if step % 25 == 0:
            fr = D.available_ram_mb()
            rec = {'step': step, 'loss': round(float(loss.detach()), 4), 'lr': round(lr_at(step), 7),
                   'active_h': round(act / 3600, 3), 'free_ram_mb': round(fr) if fr else None}
            with open(work / 'contrastive_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if step % 100 == 0:
                log(f'  контрастне навчання: крок {step}, loss {rec["loss"]}, {act / 3600:.2f} год')
            if fr is not None and fr < min_free_ram_mb:
                stopped = 'low_memory'
        if val_fn is not None and (step % eval_every == 0 or step == steps):
            v = float(val_fn(model))
            hist.append({'step': step, 'val_ndcg10': round(v, 4)})
            with open(work / 'contrastive_metrics.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': step, 'val_ndcg10': round(v, 4)}) + '\n')
            log(f'  валідація: nDCG@10 = {v:.4f} (крок {step})')
            if v > best:
                best, best_step = v, step
                D._atomic_torch_save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'step': step}, work / 'best.pt')
        if step % ckpt_every == 0:
            save()
        if act > time_budget_s:
            stopped = stopped or 'time_budget'
        if stopped:
            break
    stopped = stopped or 'max_steps'
    save()
    return {'steps': step, 'stopped': stopped, 'best_val_ndcg10': round(best, 4), 'best_step': best_step, 'history': hist,
            'active_hours': round(clock.total / 3600, 3), 'undertrained': stopped != 'max_steps',
            'note': ('зупинено до завершення запланованих кроків — модель може бути недонавченою; це не доказ '
                     'неефективності архітектури') if stopped != 'max_steps' else None}


# ───────────────────────── метрики ─────────────────────────
def rank_metrics(S: np.ndarray, q_labels, d_labels, *, self_idx=None, exclude_mask=None, top: int = 100) -> dict:
    """S — (запити × документи) оцінки. Повертає середні й ПО-ЗАПИТНІ масиви (для парного бутстрепу).
    self_idx[i] — індекс самого запиту в корпусі (виключається); exclude_mask — документи поза корпусом цієї оцінки."""
    S = S.astype(np.float32, copy=True)
    d_labels = np.asarray(d_labels)
    if exclude_mask is not None:
        S[:, exclude_mask] = -np.inf
    if self_idx is not None:
        for i, j in enumerate(self_idx):
            if j is not None and j >= 0:
                S[i, j] = -np.inf
    valid = np.isfinite(S)
    per = defaultdict(list)
    for i in range(len(S)):
        rel_all = (d_labels == q_labels[i]) & valid[i]
        R = int(rel_all.sum())
        if R == 0:
            continue
        nv = int(valid[i].sum())
        t = min(top, nv)
        order = np.argpartition(-S[i], t - 1)[:t] if t < len(S[i]) else np.arange(len(S[i]))
        order = order[np.argsort(-S[i][order])][:t]
        rel = np.zeros(top, dtype=bool)                 # позиції поза корпусом — нерелевантні (P@k ділиться на k)
        rel[:t] = rel_all[order]
        for k in KS:
            per[f'P@{k}'].append(rel[:k].sum() / k)
            per[f'R@{k}'].append(rel[:k].sum() / R)
        hits = np.flatnonzero(rel)
        per['MRR@100'].append(1.0 / (hits[0] + 1) if len(hits) else 0.0)
        r10 = rel[:10]
        g = r10 / np.log2(np.arange(2, 2 + len(r10)))
        ideal = (1.0 / np.log2(np.arange(2, 2 + min(10, R)))).sum()
        per['nDCG@10'].append(g.sum() / ideal)
        prec = np.cumsum(rel) / np.arange(1, len(rel) + 1)
        per['MAP@100'].append(float((prec * rel).sum() / min(R, top)))
    per = {k: np.asarray(v, dtype=np.float64) for k, v in per.items()}
    return {'mean': {k: round(float(v.mean()), 4) for k, v in per.items()}, 'n_queries': int(len(per.get('nDCG@10', []))),
            '_per': per}


def paired_ci(a: np.ndarray, b: np.ndarray, *, B: int = 2000, seed: int = 263) -> dict:
    rng = np.random.default_rng(seed)
    d = a - b
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    return {'diff': round(float(d.mean()), 4), 'ci95': [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]}


def rrf(*score_mats, k: int = 60, weights=None) -> np.ndarray:
    """Reciprocal Rank Fusion: Σ w / (k + ранг) — математичне поєднання рангів, без навчання."""
    weights = weights or [1.0] * len(score_mats)
    out = np.zeros_like(score_mats[0], dtype=np.float32)
    for w, S in zip(weights, score_mats):
        S = np.where(np.isfinite(S), S, -1e30)
        ranks = np.argsort(np.argsort(-S, axis=1), axis=1)
        out += w / (k + ranks + 1)
    return out


def decide(test: dict, *, margin: float = CRITERIA['margin']) -> dict:
    """Критерії активації (не знижуються): неінфериорність до BM25 за nDCG@10 (нижня межа ДІ ≥ −margin) І
    перевага над випадковими вагами (нижня межа ДІ > 0)."""
    vb = test.get('vs_bm25') or {}
    vr = test.get('vs_random_init') or {}
    ok_b = bool(vb) and vb['ci95'][0] >= -margin
    ok_r = bool(vr) and vr['ci95'][0] > 0
    return {'activate': ok_b and ok_r, 'non_inferior_to_bm25': ok_b, 'better_than_random_weights': ok_r,
            'reason': None if (ok_b and ok_r) else
            ('не досягнуто неінфериорності до BM25' if not ok_b else '') + ('; ' if not ok_b and not ok_r else '') +
            ('не доведено перевагу над випадковими вагами' if not ok_r else '')}


# ───────────────────────── кандидат, індекс, використання в програмі ─────────────────────────
def build_index(model, tok, export_path: Path, *, log=print) -> tuple[np.ndarray, list]:
    """Вектори всіх документів експорту підтвердженого походження (той самий експорт, що для навчання)."""
    import gzip
    from jurimetrics_ai.legal26.language.probe_study import windows_of
    ids, wins = [], []
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ids.append({'decision_id': int(r['id']), 'doc_id': str(r['doc_id']), 'text_sha256': r.get('text_sha256')})
            wins.append(windows_of(r['text'], tok)['spread8'])
            if len(ids) % 1000 == 0:
                log(f'  індекс: {len(ids)} документів')
    E = np.vstack([embed_docs(model, wins[i:i + 256]) for i in range(0, len(wins), 256)]) if wins else np.zeros((0, 1), np.float32)
    return E.astype(np.float16), ids


def save_candidate(profile_dir, model, tok, study: dict, manifest: dict, export_path: Path, *, lm_encoder_path: Path,
                   log=print) -> Path:
    """Зберегти кандидата (НЕ активує). status = 'active' лише якщо decide() пройдено; інакше 'rejected'."""
    import io
    mid = time.strftime('jsm_%Y%m%d_%H%M%S')
    d = models_root(profile_dir) / mid
    d.mkdir(parents=True, exist_ok=False)
    buf = io.BytesIO()
    torch.save({'state_dict': model.state_dict(), 'cfg': model.cfg, 'tokenizer_json': (Path(lm_encoder_path).parent / 'tokenizer.json').read_text(encoding='utf-8')}, buf)
    wb = buf.getvalue()
    (d / 'weights.bin').write_bytes(wb)
    E, ids = build_index(model, tok, export_path, log=log)
    np.save(d / 'index.npy', E)
    (d / 'index_ids.json').write_text(json.dumps(ids, ensure_ascii=False), encoding='utf-8')
    (d / 'dataset_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    dec = study.get('decision') or {}
    meta = {'model_id': mid, 'version': VERSION, 'kind': 'semantic', 'status': 'active' if dec.get('activate') else 'rejected',
            'capabilities': {'search': bool(dec.get('activate'))}, 'decision': dec, 'criteria': CRITERIA,
            'weights_sha256': _sha(wb), 'synthetic_data': False, 'pretrained_weights': None,
            'source_policy': 'official_fulltext_verified_v1', 'lm_base': {'path': str(lm_encoder_path),
                                                                         'sha256': _sha(Path(lm_encoder_path).read_bytes())},
            'evaluation': {'test': (study.get('methods') or {}).get(study.get('chosen_by_validation') or '', {}).get('test'),
                           'comparison': study.get('test_comparison'), 'chosen': study.get('chosen_by_validation')},
            'training': {k: v for k, v in (study.get('contrastive_training') or {}).items() if k != 'history'},
            'index': {'docs': len(ids), 'export_sha256': _sha(Path(export_path).read_bytes())},
            'data': {'n_docs': len(ids)}, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'hybrid': ({'with': 'BM25 (лексичний ранг у програмі)', 'method': 'RRF k=60',
                        'weight': float(max((study.get('selection') or {}).get('hybrid_weight_val_ndcg10') or {'0.5': 0},
                                            key=lambda k: (study.get('selection') or {})['hybrid_weight_val_ndcg10'][k]))}
                       if str(study.get('chosen_by_validation') or '').startswith('hybrid') else None),
            'test_used_for_selection': False}
    (d / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    sums = {n: _sha((d / n).read_bytes()) for n in ('weights.bin', 'index.npy', 'index_ids.json', 'dataset_manifest.json', 'meta.json')}
    (d / 'SHA256SUMS.json').write_text(json.dumps(sums, indent=1), encoding='utf-8')
    return d


def status(profile_dir, *, allow_unverified: bool = False) -> dict:
    from jurimetrics_ai.legal23.neural23 import _safe_child, verification_blocked
    if not profile_dir:
        return {'active': False, 'search_active': False, 'note': 'профіль невідомий'}
    root = models_root(profile_dir)
    p = root / 'active.json'
    if not p.is_file():
        n = len([x for x in root.iterdir() if x.is_dir()]) if root.is_dir() else 0
        return {'active': False, 'search_active': False,
                'note': f'кандидатів JM-Semantic: {n}; жоден не підвищено' if n else 'JM-Semantic не навчено'}
    try:
        act = json.loads(p.read_text(encoding='utf-8'))
        d = _safe_child(root, str(act.get('model_id', '')))
        if d is None:
            raise ValueError('неприпустима назва моделі')
        mtxt = (d / 'meta.json').read_text(encoding='utf-8')
        if _sha(mtxt.encode('utf-8')) != act.get('meta_sha256'):
            raise ValueError('meta.json змінено після підвищення')
        meta = json.loads(mtxt)
    except Exception as e:  # noqa: BLE001
        return {'active': False, 'search_active': False, 'note': f'JM-Semantic не використовується: {e}'}
    ok = (meta.get('status') == 'active' and (meta.get('capabilities') or {}).get('search') and not meta.get('synthetic_data')
          and not meta.get('pretrained_weights') and meta.get('source_policy') == 'official_fulltext_verified_v1')
    blocked = verification_blocked(root, meta.get('model_id'))
    if ok and blocked and not allow_unverified:
        return {'active': False, 'search_active': False, 'model_id': meta.get('model_id'), 'verified_only_blocked': True, 'note': blocked}
    return {'active': bool(ok), 'search_active': bool(ok), 'model_id': meta.get('model_id'), 'meta': meta,
            'note': f'JM-Semantic {meta.get("model_id")}: test nDCG@10 {((meta.get("evaluation") or {}).get("test") or {}).get("nDCG@10")}'}


class _Loaded:
    def __init__(self, d: Path, meta: dict):
        import io
        from jurimetrics_ai.legal26.language.encoder import JMEncoder
        from jurimetrics_ai.legal26.language.tokenizer import BPE
        st = torch.load(io.BytesIO((d / 'weights.bin').read_bytes()), map_location='cpu', weights_only=True)
        self.model = JMEncoder(**st['cfg'])
        self.model.load_state_dict(st['state_dict'])
        self.model.eval()
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / 't.json').write_text(st['tokenizer_json'], encoding='utf-8')
            self.tok = BPE.load(Path(td) / 't.json')
        self.E = np.load(d / 'index.npy').astype(np.float32)
        self.ids = json.loads((d / 'index_ids.json').read_text(encoding='utf-8'))
        self.weights_sha256 = meta.get('weights_sha256')


def load_active(profile_dir, *, allow_unverified: bool = False):
    st = status(profile_dir, allow_unverified=allow_unverified)
    if not st.get('active'):
        return None, st
    meta = st['meta']
    d = models_root(profile_dir) / meta['model_id']
    key = (str(d), meta.get('weights_sha256'))
    if key in _CACHE:
        return _CACHE[key], st
    if _sha((d / 'weights.bin').read_bytes()) != meta.get('weights_sha256'):
        return None, dict(st, active=False, search_active=False, note='ваги JM-Semantic змінено (SHA-256)')
    sums = json.loads((d / 'SHA256SUMS.json').read_text(encoding='utf-8')) if (d / 'SHA256SUMS.json').is_file() else {}
    bad = [n for n, h in sums.items() if n != 'meta.json' and (not (d / n).is_file() or _sha((d / n).read_bytes()) != h)]
    if bad or not sums:
        return None, dict(st, active=False, search_active=False, note='змінено / бракує файлів JM-Semantic: ' + ', '.join(bad or ['SHA256SUMS.json']))
    try:
        m = _Loaded(d, meta)
    except Exception as e:  # noqa: BLE001
        return None, dict(st, active=False, search_active=False, note=f'JM-Semantic не завантажується: {e}')
    _CACHE.clear()
    _CACHE[key] = m
    return m, st


def search(profile_dir, query: str, *, k: int = 20, allow_unverified: bool = False) -> dict | None:
    """Семантичний пошук: вектор запиту (усі вікна запиту) · індекс підтверджених документів."""
    from jurimetrics_ai.legal26.language.probe_study import windows_of
    m, st = load_active(profile_dir, allow_unverified=allow_unverified)
    if m is None:
        return None
    w = windows_of(query, m.tok)
    wins = w['multi8'] or [w['head'][0]]
    if not any(len(x) for x in wins):
        return {'status': 'запит закороткий', 'candidates': [], 'model_id': st['model_id']}
    q = embed_docs(m.model, [wins])[0]
    s = m.E @ q
    top = np.argsort(-s)[:k]
    return {'model_id': st['model_id'], 'weights_sha256': m.weights_sha256, 'type': 'навчена модель (JM-Semantic)',
            'candidates': [dict(m.ids[int(i)], p=round(float(s[i]), 4)) for i in top]}


def predict(profile_dir, text: str, *, top: int = 5, allow_unverified: bool = False):
    """Сумісний інтерфейс для model_state / реєстру (пробний inference): кандидати з оцінкою подібності."""
    return search(profile_dir, text, k=top, allow_unverified=allow_unverified)


def scores_for(profile_dir, text: str, decision_ids) -> tuple[dict, str]:
    """L4 для research.py: косинусна подібність запиту до вже відібраних кандидатів (0…1). Змінює лише порядок."""
    from jurimetrics_ai.legal26.language.probe_study import windows_of
    m, st = load_active(profile_dir)
    if m is None:
        return {}, 'етап пропущено: ' + str(st.get('note'))
    w = windows_of(text, m.tok)
    wins = w['multi8'] or [w['head'][0]]
    q = embed_docs(m.model, [wins])[0]
    pos = {int(r['decision_id']): i for i, r in enumerate(m.ids)}
    out, miss = {}, 0
    for did in decision_ids:
        i = pos.get(int(did))
        if i is None:
            miss += 1
            continue
        out[int(did)] = round(max(0.0, float(m.E[i] @ q)), 4)
    return out, (f'JM-Semantic {st["model_id"]} (навчена модель представлень, лише підтверджені документи): оцінено {len(out)}'
                 + (f'; {miss} кандидатів поза індексом (не оцінювалися)' if miss else ''))
