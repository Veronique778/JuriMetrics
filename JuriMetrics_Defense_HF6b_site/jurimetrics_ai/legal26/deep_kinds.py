"""V26.1 P3: кандидати чистого навчання (JM-Deep) як повноцінні «види» моделей для реєстру, model_state і inference.

Два види (окремі завдання, окремі активні моделі):
  deep_category — офіційна категорія справи за текстом (альтернатива JM-Neural);
  deep_norm     — стаття КК / КУпАП за описом обставин (альтернатива JM-FactLaw).
Інтерфейс — той самий, що в neural23 / factlaw (models_root, DIR_NAME, VERSION, CRITERIA, status, load_active, predict,
_CACHE), тож model_registry (SHA, архів, атомарний active.json, відкат), model_state і realcheck.verify_training працюють з
ними без окремих шляхів. Активною модель стає ЛИШЕ через promote --confirm.

Файли моделі: weights.bin (torch.save / npz — числа), config.json, vocab.json, tfidf_*.json, meta.json,
dataset_manifest.json, SHA256SUMS.json (контроль усіх файлів під час завантаження).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

VERSION = 'jm-deep-26.1.0'


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def serialize(payload: dict, blobs: dict, vocab: dict) -> tuple[bytes, dict]:
    """Числа — у weights.bin; словники й конфігурація — у JSON (читаються без виконання коду)."""
    from jurimetrics_ai.legal26 import deep as D
    cfg = dict(payload)
    files = {}
    arrays = {}
    if 'linear' in blobs:
        L = blobs['linear']
        arrays.update(lin_W=np.asarray(L['W'], dtype=np.float32), lin_b=np.asarray(L['b'], dtype=np.float32),
                      lin_idf=np.asarray(L['idf'], dtype=np.float32))
        cfg['linear'] = {'T': L['T'], 'features': L['features'], 'tf_kind': L['tf_kind'], 'n_max': L['n_max']}
        files['tfidf_linear.json'] = json.dumps(sorted(L['vocab'], key=L['vocab'].get), ensure_ascii=False)
    if 'deep' in blobs:
        Dp = blobs['deep']
        c = Dp['config']
        m = Dp['model']
        cfg['deep'] = {'T': Dp['T'], 'arch': c['arch'], 'hp': c['hp'], 'max_len': c.get('max_len', 512),
                       'features': c.get('features'), 'k': len(payload['classes'])}
        if c['arch'] == 'mlp':
            cfg['deep']['n_in'] = int(m.l1.in_features)
            tf = Dp['tfidf']
            arrays['deep_idf'] = np.asarray(tf['idf'], dtype=np.float32)
            cfg['deep']['tf_kind'], cfg['deep']['n_max'] = tf['tf_kind'], tf['n_max']
            files['tfidf_deep.json'] = json.dumps(sorted(tf['vocab'], key=tf['vocab'].get), ensure_ascii=False)
        else:
            cfg['deep']['vocab_size'] = int(m.emb.num_embeddings)
            files['vocab.json'] = json.dumps(sorted(vocab, key=vocab.get), ensure_ascii=False)
    if 'jm' in blobs:
        jm = blobs['jm']['model']
        cfg['jm'] = {'T': blobs['jm']['T'], 'dim': jm.dim, 'buckets': jm.buckets,
                     'temperature': float(getattr(jm, 'temperature', 1.0) or 1.0)}
        cfg['format'] = 'jm'
        files['config.json'] = json.dumps(cfg, ensure_ascii=False, indent=1, sort_keys=True)
        return jm.state_bytes(), files
    if 'deep' in blobs:
        import torch
        state = {f'deep.{k}': v.detach().cpu() for k, v in blobs['deep']['model'].state_dict().items()}
        state.update({k: torch.from_numpy(v) for k, v in arrays.items()})
        buf = io.BytesIO()
        torch.save(state, buf)
        cfg['format'] = 'torch'
        data = buf.getvalue()
    else:
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        cfg['format'] = 'npz'
        data = buf.getvalue()
    files['config.json'] = json.dumps(cfg, ensure_ascii=False, indent=1, sort_keys=True)
    _ = D  # (deep імпортовано для перевірки доступності torch при збереженні глибоких моделей)
    return data, files


class _Tf:
    """Відновлений TF-IDF (той самий код ознак, що в навчанні: factlaw_experiments.Tfidf)."""

    def __init__(self, vocab_list, idf, kind, n_max):
        from jurimetrics_ai.legal26.factlaw_experiments import Tfidf
        self.t = Tfidf(kind, n_max)
        self.t.vocab = {w: i for i, w in enumerate(vocab_list)}
        self.t.idf = np.asarray(idf, dtype=np.float32)

    def __call__(self, stems):
        return self.t.transform([{'stems': stems}])


class Loaded:
    def __init__(self, d: Path, meta: dict):
        cfg = json.loads((d / 'config.json').read_text(encoding='utf-8'))
        self.cfg, self.meta, self.classes = cfg, meta, list(cfg['classes'])
        data = (d / 'weights.bin').read_bytes()
        self.jm = None
        if cfg['format'] == 'jm':
            from jurimetrics_ai.legal23 import neural23 as nn
            j = cfg['jm']
            self.jm = (nn.JMNeural.from_state(self.classes, data, dim=j['dim'], buckets=j['buckets'],
                                              temperature=j.get('temperature', 1.0)), float(j['T']))
            self.lin = self.deep = None
            return
        if cfg['format'] == 'torch':
            import torch
            st = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
            arr = {k: v.numpy() for k, v in st.items() if not k.startswith('deep.')}
        else:
            st = {}
            z = np.load(io.BytesIO(data), allow_pickle=False)
            arr = {k: z[k] for k in z.files}
        self.lin = self.deep = None
        if 'linear' in cfg:
            L = cfg['linear']
            self.lin = (_Tf(json.loads((d / 'tfidf_linear.json').read_text(encoding='utf-8')), arr['lin_idf'], L['tf_kind'],
                            L['n_max']), arr['lin_W'], arr['lin_b'], float(L['T']))
        if 'deep' in cfg:
            from jurimetrics_ai.legal26 import deep as D
            if not D.available():
                raise RuntimeError('для цієї моделі потрібен PyTorch (не встановлено)')
            c = cfg['deep']
            if c['arch'] == 'mlp':
                m = D.build('mlp', k=c['k'], n_in=c['n_in'], **c['hp'])
                feat = _Tf(json.loads((d / 'tfidf_deep.json').read_text(encoding='utf-8')), arr['deep_idf'], c['tf_kind'], c['n_max'])
            else:
                m = D.build(c['arch'], k=c['k'], vocab_size=c['vocab_size'], **c['hp'])
                voc = {w: i + 2 for i, w in enumerate(json.loads((d / 'vocab.json').read_text(encoding='utf-8')))}
                feat = voc
            m.load_state_dict({k[5:]: v for k, v in st.items() if k.startswith('deep.')})
            m.eval()
            self.deep = (m, feat, float(c['T']), c)

    def proba(self, stems) -> np.ndarray:
        from jurimetrics_ai.legal26 import deep as D
        if self.jm:
            from jurimetrics_ai.legal23 import neural23 as nn
            m, T = self.jm
            p = np.asarray(m.proba(nn.features_from_stems(stems, m.buckets)), dtype=np.float64)
            return D.softmax(np.log(np.maximum(p, 1e-12)), T)
        ps = []
        if self.lin:
            tf, W, b, T = self.lin
            ps.append(D.softmax((tf(stems) @ W + b)[0], T))
        if self.deep:
            m, feat, T, c = self.deep
            if c['arch'] == 'mlp':
                z = D.logits(m, feat(stems), seq=False)
            else:
                z = D.logits(m, [D.encode(stems, feat, c.get('max_len', 512))], seq=True, max_len=c.get('max_len', 512))
            ps.append(D.softmax(z[0], T))
        if len(ps) == 2:
            w = float(self.cfg.get('w_linear', 0.5))
            return w * ps[0] + (1 - w) * ps[1]
        return ps[0]


class DeepKind:
    def __init__(self, kind: str, dir_name: str, task: str):
        self.kind, self.DIR_NAME, self.task, self.VERSION = kind, dir_name, task, VERSION
        self._CACHE: dict = {}

    @property
    def CRITERIA(self):
        from jurimetrics_ai.legal23 import factlaw, neural23
        return neural23.CRITERIA if self.task == 'category' else factlaw.CRITERIA

    def models_root(self, profile_dir) -> Path:
        return Path(profile_dir) / 'models' / self.DIR_NAME

    def class_names(self, profile, classes) -> dict:
        if self.task != 'category' or profile is None:
            return {}
        try:
            from jurimetrics_ai.legal24.realcheck import RODB
            from jurimetrics_ai.legal23.neural23 import category_names
            return category_names(RODB(Path(profile) / 'corpus_v22.sqlite3'), classes)
        except Exception:  # noqa: BLE001
            return {}

    def status(self, profile_dir, *, allow_unverified: bool = False) -> dict:
        from jurimetrics_ai.legal23.neural23 import _safe_child
        if not profile_dir:
            return {'active': False, 'classify_active': False, 'note': 'профіль невідомий'}
        root = self.models_root(profile_dir)
        p = root / 'active.json'
        if not p.is_file():
            n = len([x for x in root.iterdir() if x.is_dir()]) if root.is_dir() else 0
            return {'active': False, 'classify_active': False,
                    'note': (f'кандидатів: {n}; жоден не підвищено (лише promote --confirm)' if n else 'кандидатів немає')}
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
            return {'active': False, 'classify_active': False, 'note': f'модель не використовується: {e}'}
        ok = (meta.get('status') == 'active' and not meta.get('synthetic_data') and not meta.get('pretrained_weights')
              and meta.get('source_policy') == 'official_fulltext_verified_v1')
        from jurimetrics_ai.legal23.neural23 import verification_blocked
        blocked = verification_blocked(root, meta.get('model_id'))
        if ok and blocked and not allow_unverified:
            return {'active': False, 'classify_active': False, 'model_id': meta.get('model_id'), 'verified_only_blocked': True,
                    'note': blocked}
        ev = meta.get('evaluation') or {}
        return {'active': ok, 'classify_active': ok, 'model_id': meta.get('model_id'), 'meta': meta,
                'note': (f'{meta.get("model_id")} ({meta.get("chosen")}): тест acc {ev.get("accuracy", 0):.1%}, '
                         f'macro-F1 {ev.get("macro_f1", 0):.3f}, n = {ev.get("n", "?")}')}

    def load_active(self, profile_dir, *, allow_unverified: bool = False):
        st = self.status(profile_dir, allow_unverified=allow_unverified)
        if not st.get('active'):
            return None, st
        meta = st['meta']
        d = self.models_root(profile_dir) / meta['model_id']
        key = (str(d), meta.get('weights_sha256'))
        if key in self._CACHE:
            return self._CACHE[key], st
        data = (d / 'weights.bin').read_bytes()
        if _sha(data) != meta.get('weights_sha256'):
            return None, dict(st, active=False, classify_active=False, note='ваги змінено (SHA-256)')
        sums_p = d / 'SHA256SUMS.json'
        if sums_p.is_file():
            sums = json.loads(sums_p.read_text(encoding='utf-8'))
            bad = [n for n, h in sums.items() if not (d / n).is_file() or _sha((d / n).read_bytes()) != h]
            if bad:
                return None, dict(st, active=False, classify_active=False, note='змінено файли моделі: ' + ', '.join(bad))
        try:
            m = Loaded(d, meta)
        except Exception as e:  # noqa: BLE001
            return None, dict(st, active=False, classify_active=False, note=f'модель не завантажується: {e}')
        self._CACHE.clear()
        self._CACHE[key] = m
        return m, st

    def predict(self, profile_dir, text: str, *, top: int = 3, min_stems: int = 5, allow_unverified: bool = False) -> dict | None:
        from jurimetrics_ai.legal23 import neural23 as nn
        m, st = self.load_active(profile_dir, allow_unverified=allow_unverified)
        if m is None:
            return None
        stems = nn.stems_of(text)
        if len(stems) < min_stems:
            return {'status': 'опис закороткий', 'candidates': []}
        p = m.proba(stems)
        order = np.argsort(-p)[:top]
        names = st['meta'].get('names') or {}
        cands = []
        for j in order:
            c = m.classes[int(j)]
            if self.task == 'category':
                cands.append({'category_code': c, 'name': names.get(c, ''), 'p': round(float(p[j]), 3)})
            else:
                code, art = c.split(':', 1)
                cands.append({'code': code, 'article': art, 'p': round(float(p[j]), 3)})
        return {'model_id': st['model_id'], 'model': st['meta'].get('chosen'), 'family': st['meta'].get('family'),
                'candidates': cands, 'evaluation': {k: st['meta'].get('evaluation', {}).get(k)
                                                    for k in ('accuracy', 'accuracy_ci95', 'macro_f1', 'n')},
                'n_docs': (st['meta'].get('data') or {}).get('n_docs')}


KINDS = {'deep_category': DeepKind('deep_category', 'jm_deep26_category', 'category'),
         'deep_norm': DeepKind('deep_norm', 'jm_deep26_norm', 'norm')}
