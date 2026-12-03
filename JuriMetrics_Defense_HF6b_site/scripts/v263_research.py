"""JuriMetrics V26.3 — дослідницькі команди (запускати ЛИШЕ після завершення V26.2; база лише читається).

  python scripts/v263_research.py probe     --lm <тека JM-Language> --export <експорт> --manifest <dataset_manifest.json> --out <тека>
  python scripts/v263_research.py semantic  --lm … --export … --manifest … --out … [--hours 2] [--steps 4000]
  python scripts/v263_research.py semantic-save --profile … --lm … --export … --manifest … --study <тека semantic>
  python scripts/v263_research.py finetune  --lm … --export … --manifest … --out … [--hours 3] [--epochs 6]
  python scripts/v263_research.py longctx   --lm … --out … [--hours 2]            (MLM на 512 позиціях з init_from)
  python scripts/v263_research.py generation --lm … --out …
  python scripts/v263_research.py factlaw   --profile … --export … --out …        (витік до/після v263, план корпусу, протокол)

Коди виходу: 0 — виконано; 1 — помилка; 20 — недостатньо даних / передумова не виконана; 30 — навчено (кандидат не
активовано). Нічого не активується автоматично; JM-Semantic підвищується лише командою v26_models.py promote semantic
<id> --confirm після рішення користувача.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _log(s):
    print(s, flush=True)


def _guard_v262(profile: Path | None) -> str | None:
    """Не запускати паралельно з V26.2: її exit_codes.txt має містити language_eval, а пакет доказів — існувати."""
    if not profile:
        return None
    run = profile / 'v26_run' / 'v262'
    ec = run / 'exit_codes.txt'
    if run.is_dir() and (not ec.is_file() or 'language_eval=' not in ec.read_text(encoding='utf-8', errors='replace')):
        return 'V26.2 ще виконується або перервана (немає language_eval у exit_codes.txt) — V26.3 не запускається паралельно'
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['probe', 'semantic', 'semantic-save', 'finetune', 'longctx', 'generation', 'factlaw'])
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--lm', type=Path)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--study', type=Path)
    ap.add_argument('--hours', type=float, default=2.0)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--with-random-init-contrastive', action='store_true')
    a = ap.parse_args(argv)
    g = _guard_v262(a.profile)
    if g:
        _log(g)
        return 20
    man = json.loads(a.manifest.read_text(encoding='utf-8')) if a.manifest else None
    if a.cmd == 'probe':
        from jurimetrics_ai.legal26.language import probe_study as P
        r = P.run(a.lm, a.export, man, a.out, log=_log)
        _log('\n'.join(r['conclusions']))
        return 0
    if a.cmd == 'semantic':
        from jurimetrics_ai.legal26 import semantic_study as SS
        r = SS.run(a.lm, a.export, man, a.out, steps=a.steps, time_budget_s=a.hours * 3600, resume=not a.no_resume,
                   contrastive_from_random=a.with_random_init_contrastive, log=_log)
        _log(json.dumps(r['decision'], ensure_ascii=False))
        return 0
    if a.cmd == 'semantic-save':
        from jurimetrics_ai.legal26 import semantic as S
        from jurimetrics_ai.legal26.language.tokenizer import BPE
        study = json.loads((a.study / 'semantic_study.json').read_text(encoding='utf-8'))
        ch = study.get('chosen_by_validation') or ''
        src = a.study / 'contrastive' / 'best.pt' if 'contrastive' in ch else a.lm / 'encoder.pt'
        model, _ = S.load_encoder(src)
        if ch.startswith('hybrid'):
            study.setdefault('decision', {})['hybrid_note'] = ('обрано гібрид BM25 + енкодер: у програмі L4 змінює лише порядок '
                                                               'кандидатів, відібраних BM25 (research.py, вага SEM_WEIGHT)')
        d = S.save_candidate(a.profile, model, BPE.load(a.lm / 'tokenizer.json'), study, man, a.export, lm_encoder_path=a.lm / 'encoder.pt', log=_log)
        _log(f'кандидат JM-Semantic: {d} (НЕ активовано; статус {json.loads((d / "meta.json").read_text(encoding="utf-8"))["status"]})')
        return 30
    if a.cmd == 'finetune':
        from jurimetrics_ai.legal26 import semantic_study as SS
        from jurimetrics_ai.legal26.language import finetune as FT
        from jurimetrics_ai.legal26.semantic import load_encoder
        tok, docs = SS.prepare(a.lm, a.export, man, log=_log)
        classes = sorted({d['label'] for d in docs})
        ci = {c: i for i, c in enumerate(classes)}
        part = {p: ([d['wins'] for d in docs if d['split'] == p], [ci[d['label']] for d in docs if d['split'] == p]) for p in ('train', 'val', 'test')}
        enc, st = load_encoder(a.lm / 'encoder.pt')
        r = FT.finetune(enc, part['train'], part['val'], len(classes), a.out, epochs=a.epochs, time_budget_s=a.hours * 3600,
                        resume=not a.no_resume, log=_log)
        from jurimetrics_ai.legal26.language.encoder import JMEncoder
        import torch
        torch.manual_seed(1)
        rnd = JMEncoder(**enc.cfg)
        r_rnd = FT.finetune(rnd, part['train'], part['val'], len(classes), a.out / 'random_init_control', epochs=a.epochs,
                            time_budget_s=a.hours * 3600, resume=not a.no_resume, log=_log)
        res = {'pretrained_init': r, 'random_init_control': r_rnd, 'lm_step': st.get('step'), 'classes': len(classes),
               'docs': {p: len(v[1]) for p, v in part.items()}}
        res['test_once'] = {'pretrained_init': FT.evaluate_test(a.out, part['test'], len(classes), log=_log),
                            'random_init_control': FT.evaluate_test(a.out / 'random_init_control', part['test'], len(classes), log=_log)}
        (a.out / 'finetune_result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        return 30
    if a.cmd == 'longctx':
        import shutil
        from jurimetrics_ai.legal26.language import encoder as E
        a.out.mkdir(parents=True, exist_ok=True)
        for n in ('tokenizer.json',):
            shutil.copy2(a.lm / n, a.out / n)
        if not (a.out / 'tokens').exists():
            shutil.copytree(a.lm / 'tokens', a.out / 'tokens')
        r = E.pretrain(a.out, size='s512', batch=8, lr=2e-4, warmup=100, max_steps=a.steps, time_budget_s=a.hours * 3600,
                       init_from=a.lm / 'encoder.pt', log=_log)
        ev = E.full_eval(a.out, log=_log)
        (a.out / 'longctx_result.json').write_text(json.dumps({'pretrain': r, 'evaluation': ev}, ensure_ascii=False, indent=1), encoding='utf-8')
        return 30
    if a.cmd == 'generation':
        from jurimetrics_ai.legal26.language.generation_feasibility import run as G
        r = G(a.lm, a.out)
        _log('\n'.join(r['conclusion']))
        return 0
    if a.cmd == 'factlaw':
        from jurimetrics_ai.legal24.realcheck import RODB
        from jurimetrics_ai.legal26 import factlaw_study as FS
        from jurimetrics_ai.legal26 import factlaw_v263 as F
        titles = FS.article_titles()
        recs = list(FS.read_export(a.export))
        lk = F.leakage_compare(recs, titles=titles)
        db = RODB(a.profile / 'corpus_v22.sqlite3')
        crim = [r for r in recs if str(r.get('justice_kind')) in ('2', '5')]
        hist = {'usable': lk['docs'], 'verified_criminal_admin': len(crim)}
        plan = F.corpus_plan(db, test_n=706, history=hist)
        prev = a.profile / 'v26_run' / 'v262' / 'factlaw' / 'factlaw_study.json'
        power = (json.loads(prev.read_text(encoding='utf-8')).get('power') if prev.is_file() else None)
        import hashlib
        pr = F.protocol_v263(a.out, test_n=706, power=power, leakage=lk, plan=plan,
                             corpus_sha256=hashlib.sha256(a.export.read_bytes()).hexdigest(), frozen_before=time.strftime('%Y-%m-%dT%H:%M:%S'))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'factlaw_v263.json').write_text(json.dumps({'leakage': lk, 'corpus_plan': plan, 'protocol': pr}, ensure_ascii=False, indent=1),
                                                 encoding='utf-8')
        _log(json.dumps(lk['rates'], ensure_ascii=False))
        _log(json.dumps({k: plan[k] for k in ('need_usable_docs', 'estimated_texts_to_fetch', 'stages_of_500', 'candidates_in_metadata_without_text')}, ensure_ascii=False))
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
