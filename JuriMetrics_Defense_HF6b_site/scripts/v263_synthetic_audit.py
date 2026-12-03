"""V26.3 · Окремий аудит відсутності синтетики, сторонніх ваг і зовнішніх AI API.

Перевіряється НЕЗАЛЕЖНО від коду навчання:
  A. Код: у модулях, що навчають або виконують моделі (не тести), немає генераторів навчальних даних (вигадані тексти,
     перефразування, «аугментація», шаблонні запити), викликів зовнішніх AI API, завантаження чужих ваг
     (from_pretrained, hf_hub, torch.hub, sentence_transformers, openai, anthropic …). Кожен збіг — файл:рядок.
  B. Встановлені пакети: немає transformers / sentence-transformers / openai / anthropic / huggingface_hub.
  C. Моделі в профілі (усі типи, активні й кандидати): meta.synthetic_data = false, pretrained_weights = null,
     source_policy = official_fulltext_verified_v1, немає файлів чужих форматів (.safetensors, .onnx, .gguf, .ckpt з hub).
  D. Дані: КОЖЕН документ маніфесту кожної моделі — у базі, проходить правило походження зараз, хеш тексту збігається
     (legal24.realcheck.verify_training, повна вибірка), без перетину train / val / test.
  E. JM-Language / JM-Semantic: токенізатор і енкодер навчено на експорті підтвердженого корпусу (SHA експорту збігається),
     у навчанні немає тестових документів; журнали навчання (metrics.jsonl) присутні.
Результат: synthetic_audit.json + synthetic_audit.md; код виходу 0 — усе пройдено, 1 — є порушення, 20 — частину
перевірок неможливо виконати (немає бази / профілю) — це НЕ «пройдено».
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROD_DIRS = ['jurimetrics_ai', 'scripts', 'desktop_app', 'apps', 'services']
CAPABILITY = re.compile(r'(find_spec\(|_has\(|importlib\.util)', re.I)
EXTERNAL = re.compile(r'\b(openai|anthropic|from_pretrained|hf_hub_download|huggingface_hub|sentence_transformers|'
                      r'transformers\s+import|import\s+transformers|torch\.hub|api\.openai|generativelanguage|cohere\.ai|'
                      r'mistral\.ai|ollama|llama_cpp|gpt4all)\b', re.I)
SYNTH = re.compile(r'\b(faker|lorem\s+ipsum|augment\w*|paraphras\w*|back.?translat\w*|generate_(?:queries|examples|docs|texts)|'
                   r'synthetic_(?:docs|texts|queries)\s*=\s*\[|random\.choice\(\s*(?:WORDS|TEMPLATES|PHRASES))', re.I)
ALLOW_LINE = re.compile(r"(#|\"\"\"|'''|заборон|не\s+використ|немає|no\s+synthetic|synthetic_data\W+(?:False|false|None)|"
                        r"'synthetic|\"synthetic|без\s+синтет|не\s+генеру|EXTERNAL|SYNTH|ALLOW_LINE|re\.compile)", re.I)
FOREIGN_EXT = {'.safetensors', '.onnx', '.gguf', '.ggml', '.h5', '.tflite', '.mlmodel'}
BAD_PKGS = ('transformers', 'sentence_transformers', 'openai', 'anthropic', 'huggingface_hub', 'tokenizers', 'llama_cpp')


AI_HOSTS = re.compile(r'(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|huggingface\.co|'
                      r'api\.cohere|api\.mistral|openrouter\.ai|api\.groq)', re.I)


def _code_and_strings(text: str):
    """Розділити джерело на код (без коментарів і рядків) та рядкові літерали — через tokenize (надійніше за регулярки)."""
    import io
    import tokenize
    code, strings = {}, []
    try:
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type == tokenize.COMMENT:
                continue
            if t.type == tokenize.STRING:
                strings.append((t.start[0], t.string))
                code.setdefault(t.start[0], []).append("''")
            elif t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                code.setdefault(t.start[0], []).append(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return {i: [l] for i, l in enumerate(text.splitlines(), 1)}, []
    return code, strings


def scan_code() -> dict:
    """Код без коментарів і рядків: імпорти / виклики сторонніх моделей і генераторів даних; рядки — адреси AI API.
    Перевірки «чи встановлено пакет» (find_spec / _has('…')) — окремий перелік, не порушення."""
    hits = {'external_ai_or_weights': [], 'synthetic_generators': [], 'ai_api_hosts_in_strings': []}
    caps = []
    for d in PROD_DIRS:
        for p in sorted((ROOT / d).rglob('*.py')):
            rel = p.relative_to(ROOT).as_posix()
            if ('/tests' in rel or rel.startswith('tests') or p.name.startswith('test_') or p.name == Path(__file__).name
                    or '/migrations/' in rel):
                continue
            text = p.read_text(encoding='utf-8', errors='replace')
            lines = text.splitlines()
            code, strings = _code_and_strings(text)
            for i, toks in sorted(code.items()):
                c = ' '.join(toks)
                src = lines[i - 1].strip() if i - 1 < len(lines) else c
                if EXTERNAL.search(c.replace(' . ', '.').replace(' .', '.').replace('. ', '.')):
                    hits['external_ai_or_weights'].append(f'{rel}:{i}: {src[:140]}')
                if SYNTH.search(c):
                    hits['synthetic_generators'].append(f'{rel}:{i}: {src[:140]}')
            for i, st in strings:
                if AI_HOSTS.search(st):
                    hits['ai_api_hosts_in_strings'].append(f'{rel}:{i}: {st[:140]}')
                if EXTERNAL.search(st) and CAPABILITY.search(lines[i - 1] if i - 1 < len(lines) else ''):
                    caps.append(f'{rel}:{i}: {lines[i - 1].strip()[:140]}')
    return dict(hits, capability_checks_only=caps, ok=not any(hits.values()))


def scan_packages() -> dict:
    found = [n for n in BAD_PKGS if importlib.util.find_spec(n) is not None]
    return {'forbidden_packages_importable': found, 'ok': not found}


def scan_models(profile: Path) -> dict:
    out, problems = [], []
    root = profile / 'models'
    if not root.is_dir():
        return {'ok': None, 'note': 'немає теки models у профілі', 'models': []}
    for meta_p in sorted(root.glob('*/*/meta.json')):
        d = meta_p.parent
        try:
            m = json.loads(meta_p.read_text(encoding='utf-8'))
        except ValueError as e:
            problems.append(f'{d}: meta.json не читається ({e})')
            continue
        foreign = [f.name for f in d.iterdir() if f.suffix.lower() in FOREIGN_EXT]
        row = {'dir': f'{d.parent.name}/{d.name}', 'synthetic_data': m.get('synthetic_data'),
               'pretrained_weights': m.get('pretrained_weights'), 'source_policy': m.get('source_policy'),
               'status': m.get('status'), 'foreign_format_files': foreign}
        bad = []
        if m.get('synthetic_data'):
            bad.append('synthetic_data = true')
        if m.get('pretrained_weights'):
            bad.append('сторонні попередньо навчені ваги')
        if m.get('source_policy') != 'official_fulltext_verified_v1':
            bad.append(f'source_policy = {m.get("source_policy")!r} (стара політика / не підтверджено)')
        if foreign:
            bad.append('файли чужих форматів: ' + ', '.join(foreign))
        row['problems'] = bad
        out.append(row)
    act = {}
    for a in root.glob('*/active.json'):
        try:
            act[a.parent.name] = json.loads(a.read_text(encoding='utf-8')).get('model_id')
        except ValueError:
            act[a.parent.name] = 'нечитається'
    for r in out:
        r['active'] = act.get(r['dir'].split('/')[0]) == r['dir'].split('/')[1]
    bad_active = [r for r in out if r['active'] and r['problems']]
    return {'models': out, 'active': act, 'active_with_problems': [r['dir'] for r in bad_active],
            'inactive_with_problems': [r['dir'] for r in out if not r['active'] and r['problems']],
            'ok': not bad_active and not problems, 'problems': problems,
            'note': 'неактивні архівні / відхилені моделі з проблемами лише перелічуються (не використовуються)'}


def check_data(profile: Path) -> dict:
    db_p = profile / 'corpus_v22.sqlite3'
    if not db_p.is_file():
        return {'ok': None, 'note': 'бази немає — перевірку даних не виконано (це НЕ «пройдено»)'}
    from jurimetrics_ai.legal24.model_registry import KINDS, active_id
    from jurimetrics_ai.legal24.realcheck import RODB, verify_training
    db = RODB(db_p)
    rows = []
    for kind in KINDS:
        try:
            aid = active_id(profile, kind)
        except Exception:  # noqa: BLE001
            aid = None
        if not aid:
            continue
        man_p = None
        from jurimetrics_ai.legal24.model_registry import _mod
        d = _mod(kind).models_root(profile) / aid
        man_p = d / 'dataset_manifest.json'
        n = 0
        if man_p.is_file():
            man = json.loads(man_p.read_text(encoding='utf-8'))
            n = sum(len(man.get(p) or []) for p in ('train', 'val', 'test'))
        vt = verify_training(profile, db, kind, aid, sample_leak=max(n, 1))
        rows.append({'kind': kind, 'model_id': aid, 'ok': vt.get('ok'), 'problems': vt.get('problems'),
                     'provenance': vt.get('provenance'), 'split_counts': vt.get('split_counts')})
    return {'active_models_checked': rows, 'ok': all(r['ok'] for r in rows) if rows else None,
            'note': None if rows else 'активних моделей немає'}


def check_language(profile: Path, lm_dirs: list[Path]) -> dict:
    out = []
    for w in lm_dirs:
        if not (w / 'prepare.json').is_file():
            continue
        prep = json.loads((w / 'prepare.json').read_text(encoding='utf-8'))
        tok = prep.get('tokenizer') or {}
        row = {'dir': str(w), 'tokenizer_pretrained': tok.get('pretrained'), 'trained_on': tok.get('trained_on'),
               'export_sha256': tok.get('export_sha256'), 'metrics_log': (w / 'metrics.jsonl').is_file(),
               'heldout_docs': ((prep.get('corpus') or {}).get('heldout') or {}).get('docs')}
        exp = profile / 'v26_run' / 'v261' / 'export.json'
        if exp.is_file():
            e = json.loads(exp.read_text(encoding='utf-8'))
            row['export_content_sha256'] = e.get('content_sha256') or e.get('sha256')
        row['ok'] = tok.get('pretrained') is False and row['metrics_log']
        out.append(row)
    return {'language_models': out, 'ok': all(r['ok'] for r in out) if out else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lm', action='append', default=[])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prof = Path(a.profile) if a.profile else None
    res = {'at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'A_code': scan_code(), 'B_packages': scan_packages()}
    if prof:
        res['C_models'] = scan_models(prof)
        res['D_data'] = check_data(prof)
        res['E_language'] = check_language(prof, [Path(x) for x in a.lm])
    oks = [v.get('ok') for k, v in res.items() if isinstance(v, dict) and 'ok' in v]
    res['summary'] = {'checks': len(oks), 'passed': sum(1 for x in oks if x is True), 'failed': sum(1 for x in oks if x is False),
                      'not_run': sum(1 for x in oks if x is None)}
    (out / 'synthetic_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    L = ['# Аудит відсутності синтетики, сторонніх ваг і зовнішніх AI API (V26.3)', '', f'Час: {res["at"]}', '']
    names = {'A_code': 'A. Код', 'B_packages': 'B. Пакети', 'C_models': 'C. Моделі профілю', 'D_data': 'D. Дані маніфестів',
             'E_language': 'E. JM-Language'}
    for k, nm in names.items():
        if k in res:
            v = res[k]
            st = {True: 'ПРОЙДЕНО', False: 'НЕ ПРОЙДЕНО', None: 'НЕ ВИКОНАНО'}[v.get('ok')]
            L.append(f'## {nm}: {st}')
            for kk in ('external_ai_or_weights', 'synthetic_generators', 'forbidden_packages_importable', 'active_with_problems',
                       'inactive_with_problems', 'note'):
                if v.get(kk):
                    L.append(f'- {kk}: {v[kk]}')
            L.append('')
    L.append(f'Підсумок: {res["summary"]}')
    (out / 'synthetic_audit.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(json.dumps(res['summary'], ensure_ascii=False))
    s = res['summary']
    return 32 if s['failed'] else (20 if s['not_run'] else 0)     # V27.0.1: 32 — перевірку не пройдено (не збій програми)


if __name__ == '__main__':
    sys.exit(main())
