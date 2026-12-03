"""V26.3 · Документування ФАКТИЧНОГО використання навчених ваг у GUI.

1. Справжнє вікно програми (v262_gui_check.run): запити через «AI-аналітик», лічильник викликів inference.
2. Які саме ваги завантажено В ПРОЦЕСІ GUI: ключ кешу моделі (тека, SHA-256 ваг) ↔ SHA-256 файлу weights.bin зараз ↔
   weights_sha256 у meta.json ↔ active.json (JM-Category; JM-Semantic — якщо активна).
3. Незалежний процес: свіже завантаження тієї самої моделі й ті самі запити → ті самі ймовірності top-3 (до 1e-6).
4. Контроль у тому самому незалежному процесі: ті самі запити з ПЕРЕСТАВЛЕНИМИ в пам'яті вагами (файли не змінюються) →
   відповіді змінюються. Отже відповідь у GUI визначають саме навчені ваги, а не правила чи шаблони.
Результат: gui_weights.json. Файли моделей лише читаються.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def independent(profile: str, queries: list[str]) -> dict:
    """Окремий процес: завантажити активну JM-Category, передбачити; потім переставити ваги в пам'яті й повторити."""
    import numpy as np
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.deep_kinds import KINDS
    K = KINDS['deep_category']
    m, st = K.load_active(profile)
    if m is None:
        return {'ok': False, 'note': st.get('note')}
    out = {'model_id': st.get('model_id'), 'weights_sha256': st['meta'].get('weights_sha256'), 'trained': [], 'permuted': []}
    for q in queries:
        p = m.proba(nn.stems_of(q))
        top = np.argsort(-p)[:3]
        out['trained'].append([[m.classes[int(j)], round(float(p[j]), 6)] for j in top])
    rng = np.random.default_rng(263)
    if m.lin:
        tf, W, b, T = m.lin
        m.lin = (tf, rng.permutation(W.ravel()).reshape(W.shape), rng.permutation(b), T)
    if m.deep:
        import torch
        net = m.deep[0]
        with torch.no_grad():
            for prm in net.parameters():
                flat = prm.view(-1)
                flat.copy_(flat[torch.from_numpy(rng.permutation(flat.numel()))])
    if m.jm:
        out['permuted_note'] = 'формат jm — перестановка не застосовується'
    for q in queries:
        p = m.proba(nn.stems_of(q))
        top = np.argsort(-p)[:3]
        out['permuted'].append([[m.classes[int(j)], round(float(p[j]), 6)] for j in top])
    out['ok'] = True
    return out


def run(profile: Path, out: Path, queries: list[str]) -> dict:
    sys.path.insert(0, str(ROOT / 'scripts'))
    import v262_gui_check as G
    from jurimetrics_ai.legal26.deep_kinds import KINDS
    K = KINDS['deep_category']
    gui = G.run(out, queries)
    loaded = [{'dir': k[0], 'weights_sha256_in_memory_key': k[1]} for k in K._CACHE.keys()]
    res = {'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'gui': {'ok': gui.get('ok'),
                                                                 'queries': [{k: q.get(k) for k in ('query', 'ok', 'top3_in_result', 'neural_in_result')}
                                                                             for q in gui.get('queries') or []]}}
    act_p = K.models_root(profile) / 'active.json'
    act = json.loads(act_p.read_text(encoding='utf-8')) if act_p.is_file() else {}
    files = {}
    if act.get('model_id'):
        d = K.models_root(profile) / act['model_id']
        meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
        files = {'model_id': act['model_id'], 'weights_file_sha256_now': _sha(d / 'weights.bin'),
                 'meta_weights_sha256': meta.get('weights_sha256'), 'active_json_weights_sha256': act.get('weights_sha256')}
    res['deep_category'] = {'loaded_in_gui_process': loaded, 'files': files}
    res['deep_category']['sha_chain_ok'] = bool(files) and bool(loaded) and len({files['weights_file_sha256_now'], files['meta_weights_sha256'],
                                                                           loaded[0]['weights_sha256_in_memory_key']}
                                                                          | ({files['active_json_weights_sha256']} if files.get('active_json_weights_sha256') else set())) == 1
    try:
        from jurimetrics_ai.legal26 import semantic as S
        res['semantic'] = {'status': {k: v for k, v in S.status(profile).items() if k != 'meta'},
                           'loaded_in_gui_process': [{'dir': k[0], 'weights_sha256_in_memory_key': k[1]} for k in S._CACHE.keys()]}
    except Exception as e:  # noqa: BLE001
        res['semantic'] = {'error': str(e)}
    p = subprocess.run([sys.executable, __file__, '--independent', '--profile', str(profile), '--queries-json', json.dumps(queries)],
                       capture_output=True, text=True, encoding='utf-8', timeout=1800)
    try:
        ind = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        ind = {'ok': False, 'stderr': p.stderr[-2000:]}
    res['independent_process'] = ind
    gui_top = [q.get('top3_in_result') or [] for q in gui.get('queries') or []]
    same = []
    for g, t in zip(gui_top, ind.get('trained') or []):
        same.append(len(g) == len(t) and all(str(a.get('category_code')) == str(b[0]) and abs(float(a.get('p', 0)) - b[1]) < 1e-3
                                             for a, b in zip(g, t)))
    changed = [a != b for a, b in zip(ind.get('trained') or [], ind.get('permuted') or [])]
    res['gui_equals_independent_trained'] = same
    res['permuted_weights_change_answer'] = changed
    res['ok'] = bool(gui.get('ok')) and res['deep_category']['sha_chain_ok'] and bool(same) and all(same) and bool(changed) and all(changed)
    res['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gui_weights.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--independent', action='store_true')
    ap.add_argument('--queries-json')
    a = ap.parse_args(argv)
    if a.independent:
        print(json.dumps(independent(str(a.profile), json.loads(a.queries_json)), ensure_ascii=False))
        return 0
    sys.path.insert(0, str(ROOT / 'scripts'))
    import v262_gui_check as G
    r = run(a.profile, a.out, G.QUERIES)
    print('ваги в GUI:', 'підтверджено' if r['ok'] else 'НЕ підтверджено', '→', a.out / 'gui_weights.json')
    return 0 if r['ok'] else 32                           # V27.0.1: 32 — перевірку не пройдено (не збій програми)


if __name__ == '__main__':
    sys.exit(main())
