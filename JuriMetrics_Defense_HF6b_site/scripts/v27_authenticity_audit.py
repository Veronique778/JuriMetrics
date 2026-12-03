"""V27 · AI Authenticity Audit — незалежна перевірка, що «інтелект» — це справді навчені на реальних рішеннях ваги.

Перевірки (кожна PASS / FAIL / NOT_RUN; компонент «готовий» лише якщо всі його перевірки PASS):
  A1  походження: кожен документ маніфестів навчання — у підтвердженому експорті, SHA-256 тексту збігається;
      train / val / test не перетинаються (за doc_id і за SHA тексту);
  A2  ваги: навчені ваги ВІДРІЗНЯЮТЬСЯ від початкових (відтворена ініціалізація з того самого зерна) — відносна
      зміна ‖θ − θ₀‖ / ‖θ₀‖ і частка змінених параметрів по групах;
  A3  залежність від ваг: абляція (навчені / випадкові / переставлені ваги) з попередніх звітів + контроль
      «випадкові ваги» в кожному дослідженні V27 (MLM, пошук);
  A4  прихованих відповідей немає: відповіді на РІЗНІ реальні запити різні; у коді немає рядків демонстраційних
      запитів GUI-перевірки (спеціальних гілок); немає словників «запит → відповідь»;
  A5  сторонніх моделей і пакетів немає (аудит синтетики V26.3, частини A/B);
  A6  мережевих AI-викликів немає: увесь конвеєр відповіді виконується із ЗАБЛОКОВАНИМИ сокетами;
  A7  GUI справді викликає нейромережу (v263_gui_weights: ланцюжок SHA, лічильник викликів, перестановка ваг);
  A8  робота на раніше невідомих документах: тест чистого поділу (не брав участі в навчанні й виборі).
Результат: authenticity_audit.json + .md. Пісочниця і ноутбук звітують окремо (поле environment).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _st(ok):
    return 'PASS' if ok is True else 'FAIL' if ok is False else 'NOT_RUN'


def a1_provenance(manifests: dict, export_path: Path) -> dict:
    sha = {}
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            sha[str(r['doc_id'])] = r.get('text_sha256')
    out = {}
    for name, mp in manifests.items():
        m = json.loads(Path(mp).read_text(encoding='utf-8'))
        parts = {p: [x for x in m.get(p) or []] for p in ('train', 'val', 'test')}
        missing = [x['doc_id'] for p in parts.values() for x in p if str(x['doc_id']) not in sha]
        bad = [x['doc_id'] for p in parts.values() for x in p if x.get('text_sha256') and sha.get(str(x['doc_id'])) not in (None, x['text_sha256'])]
        ids = {p: {str(x['doc_id']) for x in v} for p, v in parts.items()}
        shs = {p: {x.get('text_sha256') for x in v if x.get('text_sha256')} for p, v in parts.items()}
        inter = {f'{a}∩{b}': len(ids[a] & ids[b]) + len(shs[a] & shs[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
        ok = not missing and not bad and not any(inter.values())
        out[name] = {'docs': sum(len(v) for v in parts.values()), 'not_in_verified_export': len(missing), 'sha_mismatch': len(bad),
                     'split_overlap': inter, 'status': _st(ok)}
    return out


def a2_weights(models: dict) -> dict:
    """models = {назва: {'path': encoder.pt, 'init': 'seed:<n>' | шлях до початкових ваг, 'builder': 'encoder'|'causal'}}"""
    import torch
    out = {}
    for name, spec in models.items():
        p = Path(spec['path'])
        if not p.is_file():
            out[name] = {'status': 'NOT_RUN', 'note': f'немає {p}'}
            continue
        st = torch.load(p, map_location='cpu', weights_only=False)
        sd = st.get('state_dict') or st.get('model')
        cfg = st['cfg']
        init = spec['init']
        if str(init).startswith('seed:'):
            torch.manual_seed(int(str(init)[5:]))
            if spec.get('builder') == 'causal':
                from jurimetrics_ai.legal27.generator import JMCausal
                m0 = JMCausal(**cfg)
            else:
                from jurimetrics_ai.legal26.language.encoder import JMEncoder
                m0 = JMEncoder(**cfg)
            sd0 = m0.state_dict()
        else:
            s0 = torch.load(init, map_location='cpu', weights_only=False)
            sd0 = s0.get('state_dict') or s0.get('model')
        groups = {}
        tot_n = tot_c = 0
        for k, v in sd.items():
            if k not in sd0 or v.shape != sd0[k].shape or not v.is_floating_point():
                continue
            g = k.split('.')[0]
            d = (v - sd0[k]).float()
            changed = int((d.abs() > 1e-7).sum())
            gr = groups.setdefault(g, {'params': 0, 'changed': 0, 'num': 0.0, 'den': 0.0})
            gr['params'] += v.numel()
            gr['changed'] += changed
            gr['num'] += float((d * d).sum())
            gr['den'] += float((sd0[k].float() ** 2).sum())
            tot_n += v.numel()
            tot_c += changed
        ref = None
        if str(init).startswith('seed:'):                     # довідка: відстань між ДВОМА незалежними ініціалізаціями
            torch.manual_seed(int(str(init)[5:]) + 1)
            if spec.get('builder') == 'causal':
                from jurimetrics_ai.legal27.generator import JMCausal
                sd1 = JMCausal(**cfg).state_dict()
            else:
                from jurimetrics_ai.legal26.language.encoder import JMEncoder
                sd1 = JMEncoder(**cfg).state_dict()
            num = sum(float(((sd1[k] - sd0[k]).float() ** 2).sum()) for k in sd0 if sd0[k].is_floating_point())
            den = sum(float((sd0[k].float() ** 2).sum()) for k in sd0 if sd0[k].is_floating_point())
            ref = round((num ** 0.5) / max(1e-12, den ** 0.5), 4)
        unused = set(spec.get('unused_groups') or [])          # групи, яких ціль навчання не торкається (напр. MLM-голова у контрастному)
        rows = {}
        for g, x in groups.items():
            r = {'params': x['params'], 'changed_share': round(x['changed'] / max(1, x['params']), 4)}
            if x['den'] < 1e-12:
                r['relative_change'] = None
                r['abs_change_l2'] = round(x['num'] ** 0.5, 4)
                r['note'] = 'початкові значення нульові — відносна зміна не визначена'
            else:
                r['relative_change'] = round((x['num'] ** 0.5) / (x['den'] ** 0.5), 4)
            if g in unused:
                r['not_used_by_objective'] = True
            rows[g] = r
        used = {g: r for g, r in rows.items() if g not in unused}
        n_used = sum(r['params'] for r in used.values())
        c_used = sum(r['params'] * r['changed_share'] for r in used.values())
        ok = n_used > 0 and c_used / n_used > 0.5 and all(
            (r['relative_change'] or 0) > 1e-3 or (r.get('abs_change_l2') or 0) > 1e-3 for r in used.values() if r['params'] > 1000)
        out[name] = {'init': init, 'params_compared': tot_n, 'changed_share': round(tot_c / max(1, tot_n), 4), 'groups': rows,
                     'unused_groups_excluded': sorted(unused),
                     'reference_two_independent_inits_relative_distance': ref, 'step': st.get('step'), 'status': _st(ok)}
    return out


def a4_hidden_answers(answers: list[dict], code_roots=('jurimetrics_ai', 'desktop_app')) -> dict:
    sys.path.insert(0, str(ROOT / 'scripts'))
    try:
        import v262_gui_check as G
        demo = list(G.QUERIES)
    except Exception:  # noqa: BLE001
        demo = []
    hits = []
    for d in code_roots:
        for p in (ROOT / d).rglob('*.py'):
            t = p.read_text(encoding='utf-8', errors='replace')
            for q in demo:
                if q[:40] in t:
                    hits.append(f'{p.relative_to(ROOT)}: містить демонстраційний запит «{q[:40]}…»')
    # Відмова з однаковою причиною — не «заготовлена відповідь»; перевіряються лише змістовні відповіді
    real = [a for a in answers if a.get('answer') and not str(a['answer']).startswith('REFUSED:')]
    texts = [a['answer'] for a in real]
    dup = len(texts) - len(set(texts))
    cited = [tuple(a.get('cited') or []) for a in real if a.get('cited')]
    dup_cited = len(cited) - len(set(cited))
    out = {'demo_query_strings_in_code': hits, 'answers_checked': len(answers), 'substantive_answers': len(real),
           'refusals': len(answers) - len(real), 'identical_substantive_answers': dup, 'identical_cited_sets': dup_cited}
    if hits or dup or dup_cited:
        out['status'] = 'FAIL'
    elif len(real) >= 2:
        out['status'] = 'PASS'
    else:
        out['status'] = 'NOT_RUN'
        out['note'] = ('код не містить демонстраційних запитів, але змістовних відповідей < 2 (у цьому профілі — відмови), '
                       'тому незалежність відповідей від заготовок тут не перевірено; перевірка — на ноутбуці')
    return out


class _NoNet:
    def __enter__(self):
        self.calls = []
        self._orig = socket.socket.connect
        me = self

        def blocked(sock, addr, *a, **kw):
            me.calls.append(str(addr))
            raise OSError('мережу заблоковано аудитом A6')
        socket.socket.connect = blocked
        self._orig_cc = socket.create_connection

        def blocked_cc(addr, *a, **kw):
            me.calls.append(str(addr))
            raise OSError('мережу заблоковано аудитом A6')
        socket.create_connection = blocked_cc
        return self

    def __exit__(self, *a):
        socket.socket.connect = self._orig
        socket.create_connection = self._orig_cc


def a6_offline(profile: Path, queries: list[str]) -> tuple[dict, list[dict]]:
    """Повний конвеєр відповіді (analyst23.ask + Cognitive Engine) із заблокованою мережею."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal23 import analyst23
    c = LegalCorpus22(profile)
    answers = []
    with _NoNet() as nn:
        for q in queries:
            t0 = time.time()
            r = analyst23.ask(c, q, owner_id=900 + len(answers))
            cg = r.get('cognitive') or {}
            ea = cg.get('evidence_answer') or {}
            answers.append({'query': q, 'seconds': round(time.time() - t0, 2),
                            'answer': json.dumps([s.get('text') for s in ea.get('statements') or []], ensure_ascii=False)
                            if not ea.get('refused') else 'REFUSED:' + str(ea.get('reason')),
                            'cited': [h.get('id') for h in (r.get('hits') or [])[:10]],
                            'stages': {s['stage']: s['status'] for s in cg.get('stages') or []},
                            'trained_components': (cg.get('trace') or {}).get('trained_components')})
    return {'queries': len(queries), 'network_attempts': nn.calls, 'status': _st(not nn.calls and bool(answers))}, answers


def _inside(p: Path, root: Path) -> bool:
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--environment', choices=['sandbox', 'laptop'], required=True)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--config', type=Path, help='JSON: {"manifests": {}, "weights": {}, "queries": [], "ablation": шлях, "gui_weights": шлях}')
    ap.add_argument('--run-dir', type=Path, help='V27.0.1-hf2: тека ПОТОЧНОГО запуску SELFTEST ({RUN} у конфігурації; run_meta.json '
                                                  '— час старту: доказ A7, старший за запуск, не приймається)')
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding='utf-8')) if a.config else {}

    def _subst(x):
        if isinstance(x, str):
            return x.replace('{PROF}', str(a.profile or '')).replace('{ROOT}', str(ROOT)).replace('{RUN}', str(a.run_dir or ''))
        if isinstance(x, dict):
            return {k: _subst(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_subst(v) for v in x]
        return x
    cfg = _subst(cfg)
    res = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'environment': a.environment, 'checks': {}}
    if a.export and cfg.get('manifests'):
        res['checks']['A1_provenance'] = a1_provenance(cfg['manifests'], a.export)
    if cfg.get('weights'):
        res['checks']['A2_weights_changed'] = a2_weights(cfg['weights'])
    abl = {}
    for k, p in (cfg.get('ablation') or {}).items():
        if Path(p).is_file():
            abl[k] = json.loads(Path(p).read_text(encoding='utf-8'))
    if abl:
        ev = {}
        ok_all = True
        for k, r in abl.items():
            rows = r.get('rows') or []
            full = next((x for x in rows if str(x.get('model', '')).startswith('1.')), None)
            # контролі «без навченого знання»: випадкові ваги, переставлені ваги, навчання на перемішаних МІТКАХ.
            # «Слова документа перемішано» — перевірка чутливості до порядку слів, а не контроль ваг (не враховується)
            ctrl = [x for x in rows if any(w in str(x.get('model', '')).lower() for w in ('випадков', 'переставл', 'перемішаних мітк'))
                    and 'слова документа' not in str(x.get('model', '')).lower()]
            if not full or not ctrl:
                ok_all = False
                ev[k] = 'немає повної моделі або контролів у таблиці'
                continue
            worst_gap = min(full['accuracy'] - c['accuracy'] for c in ctrl)
            ev[k] = {'trained': full['accuracy'], 'controls': {c['model']: c['accuracy'] for c in ctrl}, 'min_gap': round(worst_gap, 4)}
            ok_all = ok_all and worst_gap > 0.1
        res['checks']['A3_dependence_on_weights'] = {'evidence': ev, 'status': _st(ok_all)}
    answers = []
    if a.profile and cfg.get('queries'):
        res['checks']['A6_no_network'], answers = a6_offline(a.profile, cfg['queries'])
        res['answers'] = answers
    res['checks']['A4_no_hidden_answers'] = a4_hidden_answers(answers)
    a5 = ROOT / 'scripts' / 'v263_synthetic_audit.py'
    if a5.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location('aud', a5)
        aud = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aud)
        ca, pk = aud.scan_code(), aud.scan_packages()
        res['checks']['A5_no_foreign_models'] = {'code': {k: v for k, v in ca.items() if k != 'capability_checks_only'},
                                                 'packages': pk, 'status': _st(ca['ok'] and pk['ok'])}
    gw = cfg.get('gui_weights')
    not_before = None
    if a.run_dir:
        try:
            not_before = float(json.loads((a.run_dir / 'run_meta.json').read_text(encoding='utf-8'))['started'])
        except (OSError, ValueError, KeyError, TypeError):
            not_before = None
    if gw and a.run_dir and not _inside(Path(gw), a.run_dir):
        res['checks']['A7_gui_uses_trained_weights'] = {'status': 'FAIL', 'source': gw,
                                                        'note': 'доказ A7 не з теки поточного запуску — не приймається'}
    elif gw and Path(gw).is_file():
        mt = Path(gw).stat().st_mtime
        if a.run_dir and (not_before is None or mt < not_before - 2):
            res['checks']['A7_gui_uses_trained_weights'] = {
                'status': 'FAIL', 'source': gw, 'source_mtime': mt, 'run_started': not_before,
                'note': 'gui_weights.json старший за поточний запуск (або немає run_meta.json) — доказ не приймається'}
        else:
            g = json.loads(Path(gw).read_text(encoding='utf-8'))
            res['checks']['A7_gui_uses_trained_weights'] = {'source': gw, 'source_mtime': mt, 'run_started': not_before,
                                                            'sha_chain_ok': (g.get('deep_category') or {}).get('sha_chain_ok'),
                                                            'permuted_change_answer': g.get('permuted_weights_change_answer'),
                                                            'status': _st(bool(g.get('ok')))}
    else:
        res['checks']['A7_gui_uses_trained_weights'] = {'status': 'NOT_RUN', 'source': gw,
                                                        'note': ('gui_weights.json поточного запуску немає (крок A7 не виконано '
                                                                 'або впав)') if a.run_dir else
                                                        'потрібен gui_weights.json з ноутбука (V26.3 BAT A)'}
    if cfg.get('unseen'):
        res['checks']['A8_unseen_documents'] = dict(cfg['unseen'], status=_st(bool(cfg['unseen'].get('ok'))))
    flat = {}
    for k, v in res['checks'].items():
        if isinstance(v, dict) and 'status' in v:
            flat[k] = v['status']
        elif isinstance(v, dict):
            sts = [x.get('status') for x in v.values() if isinstance(x, dict)]
            flat[k] = 'FAIL' if 'FAIL' in sts else 'NOT_RUN' if not sts or 'NOT_RUN' in sts else 'PASS'
    res['summary'] = flat
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'authenticity_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    L = ['# AI Authenticity Audit (V27)', '', f'Середовище: **{a.environment}**; час: {res["at"]}', '', '| Перевірка | Статус |', '|---|---|']
    L += [f'| {k} | {v} |' for k, v in flat.items()]
    (a.out / 'authenticity_audit.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(json.dumps(flat, ensure_ascii=False))
    return 32 if 'FAIL' in flat.values() else (20 if 'NOT_RUN' in flat.values() else 0)   # V27.0.1: 32 — перевірку не пройдено


if __name__ == '__main__':
    sys.exit(main())
