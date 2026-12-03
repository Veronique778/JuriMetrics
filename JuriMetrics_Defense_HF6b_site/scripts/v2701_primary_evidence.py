"""V27.0.1 · звірка A2 / A3 / A4 / A7 з ПЕРВИННИМИ артефактами профілю (файли ваг, SHA256SUMS, active.json,
журнали навчання, абляція, протокол GUI-перевірки). Нічого не змінює. Кожна перевірка: PASS / FAIL / NOT_RUN + причина.

  python scripts/v2701_primary_evidence.py --profile <профіль або копія його файлів> --out <тека>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JDC = 'jdc_20261127_172347'


def sha(p: Path) -> str | None:
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def jload(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def a2_jdc(prof: Path) -> dict:
    d = prof / 'models' / 'jm_deep26_category' / JDC
    w = sha(d / 'weights.bin')
    sums = jload(d / 'SHA256SUMS.json') or {}
    meta = jload(d / 'meta.json') or {}
    act = jload(prof / 'models' / 'jm_deep26_category' / 'active.json') or {}
    prom = jload(prof / 'v26_run' / 'v262' / 'promote.json') or {}
    now = jload(prof / 'v26_run' / 'v262' / 'evidence_v262' / '3_checksums_now.json') or {}
    rec = {'weights_file_sha256': w, 'SHA256SUMS': sums.get('weights.bin'), 'meta.weights_sha256': meta.get('weights_sha256'),
           'active.json.weights_sha256': act.get('weights_sha256'), 'promote.json.integrity': (prom.get('integrity') or {}).get('weights_sha256'),
           'evidence_checksums_now': now.get(f'jm_deep26_category/{JDC}/weights.bin'),
           'pretrained_weights_flag': meta.get('pretrained_weights'), 'synthetic_data_flag': meta.get('synthetic_data')}
    vals = {v for k, v in rec.items() if k not in ('pretrained_weights_flag', 'synthetic_data_flag') and v}
    if w is None:
        return {'status': 'NOT_RUN', 'reason': 'файлу ваг немає в цьому профілі', 'artifacts': rec}
    ok = len(vals) == 1 and rec['pretrained_weights_flag'] is False and rec['synthetic_data_flag'] is False
    return {'status': 'PASS' if ok else 'FAIL', 'artifacts': rec,
            'init_comparison': {'status': 'NOT_RUN', 'reason': 'початкові ваги jdc не зберігалися під час навчання V26.1 '
                                'і зерно ініціалізації не записано в config.json — порівняти «до / після» неможливо; '
                                'залежність від навчених ваг доведено абляцією (A3)'},
            'meaning': 'один і той самий SHA-256 ваг у файлі, SHA256SUMS, meta, active.json, протоколі підвищення та знімку '
                       'доказів: у GUI використовуються саме ці ваги; прапорці pretrained=False, synthetic=False'}


def a2_encoder(prof: Path) -> dict:
    L = prof / 'v26_run' / 'v262' / 'language'
    p = L / 'encoder.pt'
    if not p.is_file():
        return {'status': 'NOT_RUN', 'reason': 'немає encoder.pt V26.2'}
    import torch
    from jurimetrics_ai.legal26.language.encoder import JMEncoder
    st = torch.load(p, map_location='cpu', weights_only=False)
    cfg = st['cfg']
    pre = jload(L / 'pretrain.json') or {}
    seed = int(pre.get('seed') or 2611)
    torch.manual_seed(seed)
    sd0 = JMEncoder(**cfg).state_dict()
    torch.manual_seed(seed + 1)
    sd1 = JMEncoder(**cfg).state_dict()
    sd = st['state_dict']
    num = den = ref = 0.0
    changed = total = 0
    for k, v0 in sd0.items():
        if not v0.is_floating_point() or k not in sd:
            continue
        v = sd[k].float()
        num += float(((v - v0) ** 2).sum())
        den += float((v0 ** 2).sum())
        ref += float(((sd1[k] - v0) ** 2).sum())
        changed += int((v != v0).sum())
        total += v0.numel()
    met = [json.loads(x) for x in (L / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()] \
        if (L / 'metrics.jsonl').is_file() else []
    last = max((m.get('step', 0) for m in met), default=None)
    ev = jload(L / 'evaluation.json') or {}
    rel = (num ** 0.5) / max(den ** 0.5, 1e-12)
    refd = (ref ** 0.5) / max(den ** 0.5, 1e-12)
    mlm = (ev.get('mlm') or {})
    ok = changed / max(total, 1) > 0.9 and rel > 0.05 and (mlm.get('trained') or {}).get('masked_accuracy', 0) > \
        (mlm.get('random_init_same_arch') or {}).get('masked_accuracy', 1) + 0.1
    return {'status': 'PASS' if ok else 'FAIL', 'weights_sha256': sha(p), 'init': f'відтворено з зерна {seed} (pretrain V26.2)',
            'params_compared': total, 'changed_share': round(changed / max(total, 1), 4), 'relative_distance_from_init': round(rel, 4),
            'reference_two_independent_inits': round(refd, 4), 'steps_pretrain_json': pre.get('steps'), 'last_step_in_metrics_log': last,
            'heldout_masked_accuracy_trained_vs_random': [(mlm.get('trained') or {}).get('masked_accuracy'),
                                                         (mlm.get('random_init_same_arch') or {}).get('masked_accuracy')],
            'note': 'довідка: відносна відстань між ДВОМА незалежними ініціалізаціями тієї самої архітектури; відстань ваг від '
                    'відтвореної ініціалізації порівнюється з нею. Сама відстань не доводить, що ініціалізацію відтворено '
                    'точно — доказ навченості дає різниця MLM-точності на відкладених текстах (навчені vs випадкові ваги)'}


def a3(prof: Path) -> dict:
    ab = jload(prof / 'v26_run' / 'v262' / 'ablation' / 'ablation.json')
    if not ab:
        return {'status': 'NOT_RUN', 'reason': 'немає ablation.json'}
    rows = ab.get('rows') or []
    full = next((r for r in rows if str(r.get('model', '')).startswith('1.')), None)
    ctrl = [r for r in rows if any(w in r['model'].lower() for w in ('випадков', 'переставл', 'перемішаних мітк'))
            and 'слова документа' not in r['model'].lower()]
    base = next((r for r in rows if 'tf-idf' in r['model'].lower()), None)
    gap = min(full['accuracy'] - c['accuracy'] for c in ctrl) if full and ctrl else None
    return {'status': 'PASS' if gap is not None and gap > 0.1 else ('NOT_RUN' if gap is None else 'FAIL'),
            'trained': full and full['accuracy'], 'controls': {c['model']: c['accuracy'] for c in ctrl},
            'tfidf_baseline': base and base['accuracy'], 'min_gap_vs_controls': gap and round(gap, 4),
            'gain_vs_tfidf': (full and base) and round(full['accuracy'] - base['accuracy'], 4),
            'test_docs': ab.get('test_docs'), 'weights_sha256': ab.get('weights_sha256')}


def a4_a7(prof: Path) -> tuple[dict, dict]:
    g = jload(prof / 'v26_run' / 'v262' / 'gui' / 'gui_check.json')
    if not g:
        r = {'status': 'NOT_RUN', 'reason': 'немає протоколу GUI-перевірки'}
        return r, r
    qs = g.get('queries') or []
    tops = [tuple(c.get('category_code') for c in (q.get('top3_in_result') or [])) for q in qs]
    calls = [q.get('deep_predict_calls_during_answer') or [] for q in qs]
    # рядки демонстраційних запитів не повинні траплятися в коді продукту (лише в тестовому скрипті перевірки)
    hits = []
    for q in qs:
        frag = q['query'][:40]
        for base in ('jurimetrics_ai', 'desktop_app', 'apps'):
            for f in (ROOT / base).rglob('*.py'):
                try:
                    if frag in f.read_text(encoding='utf-8', errors='ignore'):
                        hits.append(str(f.relative_to(ROOT)))
                except OSError:
                    pass
    a4 = {'status': 'PASS' if len(set(tops)) == len(tops) and not hits and len(qs) >= 3 else 'FAIL',
          'queries': len(qs), 'distinct_top3': len(set(tops)), 'demo_query_strings_in_product_code': sorted(set(hits)),
          'engine': 'V26.2 (протокол ноутбука від 28.11.2026); перевірка V27 — у BAT A V27.0.1',
          'note': 'різні запити → різні гіпотези моделі, обчислені під час відповіді; заготовлених відповідей у коді немає'}
    act = jload(prof / 'models' / 'jm_deep26_category' / 'active.json') or {}
    used = {c.get('model_id') for cl in calls for c in cl if c.get('returned')}
    a7 = {'status': 'PASS' if used == {act.get('model_id')} and all(calls) and g.get('ok') else 'FAIL',
          'models_called_during_gui_answers': sorted(x for x in used if x), 'active_model': act.get('model_id'),
          'active_weights_sha256': act.get('weights_sha256'), 'calls_per_query': [len(c) for c in calls],
          'engine': 'V26.2 GUI (ноутбук). У V27 модель використовується лише з позитивним записом перевірки — '
                    'стан запису для jdc: див. A7_v27',
          'A7_v27': {'status': 'NOT_RUN', 'reason': 'BAT A V27.0.1 на ноутбуці ще не запускався (аудит запише verification.json)'}}
    return a4, a7


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    a4, a7 = a4_a7(a.profile)
    res = {'profile': str(a.profile), 'A2_weights_jdc': a2_jdc(a.profile), 'A2_weights_encoder_v262': a2_encoder(a.profile),
           'A3_dependence_on_weights_laptop': a3(a.profile), 'A4_no_hidden_answers': a4, 'A7_gui_uses_trained_weights': a7}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'primary_evidence.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps({k: (v.get('status') if isinstance(v, dict) else v) for k, v in res.items()}, ensure_ascii=False))
    flat = [v.get('status') for v in res.values() if isinstance(v, dict)]
    return 32 if 'FAIL' in flat else 0


if __name__ == '__main__':
    sys.exit(main())
