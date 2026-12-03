"""V26.2 P2: JM-FactLaw — витік міток, упередження вибірки, потрібний розмір тесту, попередньо зафіксований протокол.

* textprep v262: перед маскуванням production (neural23.mask_text) злиті «381КПК», «337КК» розділяються пробілом, а
  залишкові назви кодексів (те саме правило, що в незалежній перевірці: realcheck._CODE_REF) вилучаються.
* leakage_audit: на ВСІХ входах — резолютивна частина, заголовки документа, назви офіційних категорій, метадані, назва
  ЦІЛЬОВОЇ статті з тексту кодексу (знімок LawCodex у legal_base), злиті номери статей і кодексів.
* bias_audit: які рішення кримінальних / адмінсправ не потрапляють у вибірку (виправдувальні, закриті, звільнення від
  відповідальності, кілька статей) і що модель робить на них — щоб НЕ поширювати результати на всі справи.
* power: потрібний розмір незалежного тесту для перевірки не меншої ефективності (margin 0.02) за парними даними.
* protocol: протокол фіксується ДО навчання (SHA-256); фінальний тест обчислюється один раз.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PREP_VERSION = 'v262'
_GLUE_DL = re.compile(r'(\d)([A-Za-zА-ЯІЇЄҐа-яіїєґ])')
_GLUE_LD = re.compile(r'([A-Za-zА-ЯІЇЄҐа-яіїєґ])(\d)')
_HEADER = re.compile(r'\b(ВИРОК|ПОСТАНОВА|УХВАЛА|ІМЕНЕМ\s+УКРАЇНИ|Справа\s+№|Провадження\s+№)\b')
_OUTCOME = [
    ('acquittal', re.compile(r'виправда|невинуват', re.I)),
    ('closed', re.compile(r'закри\w+\s+(?:\S+\s+){0,3}(?:провадженн|справ)|(?:провадженн|справ)\w*\s+(?:\S+\s+){0,3}закри', re.I)),
    ('released', re.compile(r'звільни\w+\s+(?:\S+\s+){0,3}від\s+(?:кримінальної|адміністративної)\s+відповідальн', re.I)),
    ('returned', re.compile(r'повернути\s+(?:прокурору|на\s+доопрацювання)|передати\s+(?:на\s+розгляд|керівнику|прокурору)', re.I)),
]


def prep_v262(text: str) -> str:
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.realcheck import _CODE_REF
    t = _GLUE_LD.sub(r'\1 \2', _GLUE_DL.sub(r'\1 \2', text or ''))
    t = nn.mask_text(t)
    return _CODE_REF.sub(' ', t)


def stems_v262(text: str) -> list[str]:
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.autonomous_engine.text import content_stems
    return content_stems(prep_v262(text), keep_numbers=False)[:nn.MAX_STEMS]


def article_titles(root: Path | None = None) -> dict:
    """{'КК:185': 'Крадіжка', 'КУпАП:130': '…'} зі знімка кодексів (legal_base/lawcodex_codes.zip)."""
    from jurimetrics_ai.legal23.lawbase import parse_act_text
    root = root or Path(__file__).resolve().parents[2] / 'legal_base' / 'lawcodex_codes.zip'
    out = {}
    if not Path(root).is_file():
        return out
    z = zipfile.ZipFile(root)
    for code, name in (('КК', 'kodeksy/2341-14-kryminalnyi-kodeks-ukrainy.md'),
                       ('КУпАП', 'kodeksy/8073-10-kodeks-ukrainy-pro-administratyvni-pravoporushennia.md')):
        try:
            a = parse_act_text(z.read(name).decode('utf-8'))
        except KeyError:
            continue
        for x in a.articles:
            if x.article and x.title:
                out[f'{code}:{x.article}'] = x.title
    return out


def outcome_of(text: str) -> str:
    from jurimetrics_ai.legal23 import factlaw
    lab = factlaw.label_of(text)
    if lab:
        return 'conviction_multi' if lab['multi'] else 'conviction_single'
    ops = list(factlaw._OPERATIVE.finditer(text or ''))
    op = (text[ops[-1].end():] if ops else (text or '')[-6000:])[:4000]
    for name, rx in _OUTCOME:
        if rx.search(op):
            return name
    return 'other_or_unparsed'


def _content(stems):
    return [s for s in stems if len(s) > 3]


def leakage_audit(records, *, titles: dict, categories: dict | None = None, prep: str = 'production') -> dict:
    """Перевірка входу (обставини справи) на ВСІХ документах вибірки JM-FactLaw."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.realcheck import _ART_REF, _CODE_REF
    res = Counter()
    per_label = defaultdict(lambda: [0, 0])
    examples = defaultdict(list)
    cat_stems = {c: set(_content(nn.stems_of(n))) for c, n in (categories or {}).items() if n}
    for r in records:
        if str(r.get('justice_kind')) not in ('2', '5'):
            continue
        lab = factlaw.label_of(r['text'])
        if not lab or lab['multi']:
            continue
        inp = factlaw.facts_of(r['text'])
        if not inp:
            continue
        res['checked'] += 1
        masked = prep_v262(inp) if prep == PREP_VERSION else nn.mask_text(inp)
        stems = stems_v262(inp) if prep == PREP_VERSION else nn.stems_of(inp)
        if len(stems) < 15:
            continue
        res['in_dataset'] += 1
        checks = {
            'operative_part': bool(factlaw._OPERATIVE.search(inp)),
            'glued_article_code': bool(re.search(r'\d\s?(?:КК|КУпАП|КПК|КоАП)', inp)) and bool(_CODE_REF.search(masked)),
            'code_names_after_mask': bool(_CODE_REF.search(masked)),
            'article_refs_after_mask': bool(_ART_REF.search(masked)),
            'document_header': bool(_HEADER.search(inp)),
            'metadata_case_number': bool(re.search(r'\d{1,4}/\d{2,7}/\d{2,4}', inp)),
        }
        title = titles.get(lab['label'])
        if title:
            ts = set(_content(nn.stems_of(title)))
            ok_title = bool(ts) and len(ts) >= 1 and ts <= set(stems) and len(ts) >= 2
            checks['target_article_title_all_words'] = ok_title
            per_label[lab['label']][1] += 1
            if ok_title:
                per_label[lab['label']][0] += 1
        cat = str(r.get('category') or '')
        if cat in cat_stems and len(cat_stems[cat]) >= 2:
            checks['category_name_all_words'] = cat_stems[cat] <= set(stems)
        for kk, v in checks.items():
            if v:
                res[kk] += 1
                if len(examples[kk]) < 5:
                    examples[kk].append(str(r['doc_id']))
    top_title = sorted(((lb, a, n) for lb, (a, n) in per_label.items() if n >= 5), key=lambda x: -x[1] / x[2])[:15]
    return {'prep': prep, 'counts': dict(res), 'examples_doc_ids': dict(examples),
            'target_title_rate_by_article': [{'label': lb, 'title': titles.get(lb), 'docs': n, 'with_all_title_words': a,
                                              'rate': round(a / n, 3)} for lb, a, n in top_title],
            'model_input': 'лише текст обставин facts_of(text); метадані (суд, дата, категорія, вид судочинства) у вхід не подаються'}


def bias_audit(records, *, candidate_dir: Path | None = None, sample_per_outcome: int = 300) -> dict:
    """Розподіл результатів у кримінальних / адмінсправах і поведінка моделі на виключених типах."""
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    out = Counter()
    by_kind = defaultdict(Counter)
    by_year = defaultdict(Counter)
    samples = defaultdict(list)
    lens = defaultdict(list)
    for r in records:
        jk = str(r.get('justice_kind'))
        if jk not in ('2', '5'):
            continue
        o = outcome_of(r['text'])
        out[o] += 1
        by_kind[jk][o] += 1
        by_year[str(r.get('date') or '')[:4]][o] += 1
        lens[o].append(len(r['text']))
        if len(samples[o]) < sample_per_outcome:
            samples[o].append(r)
    total = sum(out.values())
    res = {'total_criminal_admin': total, 'outcomes': dict(out),
           'share': {k: round(v / total, 4) for k, v in out.items()} if total else {},
           'by_justice_kind': {k: dict(v) for k, v in by_kind.items()},
           'by_year': {k: dict(v) for k, v in sorted(by_year.items())},
           'median_text_chars': {k: int(np.median(v)) for k, v in lens.items() if v},
           'scope': ('JM-FactLaw навчається й оцінюється ЛИШЕ на обвинувальних вироках / постановах про накладення стягнення '
                     'з ОДНІЄЮ статтею; на виправдувальні, закриті справи, звільнення від відповідальності й справи з кількома '
                     'статтями результати не поширюються')}
    if candidate_dir is not None and Path(candidate_dir).is_dir():
        from jurimetrics_ai.legal26.deep_kinds import Loaded
        meta = json.loads((Path(candidate_dir) / 'meta.json').read_text(encoding='utf-8'))
        m = Loaded(Path(candidate_dir), meta)
        prep = json.loads((Path(candidate_dir) / 'config.json').read_text(encoding='utf-8')).get('preprocess')
        beh = {}
        for o, docs in samples.items():
            ps, hit_any, hit3_any, n_multi = [], 0, 0, 0
            for r in docs:
                f = factlaw.facts_of(r['text'])
                st = stems_v262(f) if prep == PREP_VERSION else nn.stems_of(f)
                if len(st) < 15:
                    continue
                p = m.proba(st)
                ps.append(float(p.max()))
                if o == 'conviction_multi':
                    lab = factlaw.label_of(r['text'])
                    gold = {f'{lab["code"]}:{a}' for a in lab['all']}
                    order = [m.classes[i] for i in np.argsort(-p)[:3]]
                    n_multi += 1
                    hit_any += order[0] in gold
                    hit3_any += bool(set(order) & gold)
            if ps:
                beh[o] = {'n': len(ps), 'mean_max_p': round(float(np.mean(ps)), 3),
                          'share_confident_p_ge_0_5': round(float(np.mean([x >= 0.5 for x in ps])), 3)}
                if n_multi:
                    beh[o].update(top1_is_one_of_true=round(hit_any / n_multi, 3), top3_contains_true=round(hit3_any / n_multi, 3))
        res['model_behaviour_on_types'] = beh
        res['model_behaviour_note'] = ('на виправдувальних / закритих справах модель однаково пропонує статтю — це не означає '
                                       'правопорушення; тому в програмі гіпотеза статті є лише гіпотезою за описом обставин')
    return res


def paired_power(c_model: list[int], c_base: list[int], *, margin: float = 0.02, alpha_one_sided: float = 0.025,
                 powers=(0.8, 0.9), B: int = 2000, seed: int = 5) -> dict:
    """Потрібний n незалежного тесту для не меншої ефективності: H0 Δ ≤ −margin, де Δ = acc(model) − acc(TF-IDF).
    Аналітично: n = (z_α + z_β)² · σ_d² / (Δ + margin)², σ_d² — дисперсія парної різниці коректностей; плюс
    бутстреп-перевірка (повторна вибірка пар з поточного тесту до розміру n)."""
    a, b = np.asarray(c_model, float), np.asarray(c_base, float)
    d = a - b
    n0 = len(d)
    sd = float(d.std(ddof=1))
    delta = float(d.mean())
    z = {0.8: 0.8416, 0.9: 1.2816}
    za = 1.96 if abs(alpha_one_sided - 0.025) < 1e-9 else 1.6449

    def n_for(true_delta, pw):
        eff = true_delta + margin
        return math.inf if eff <= 0 else math.ceil(((za + z[pw]) * sd / eff) ** 2)
    res = {'n_current_test': n0, 'observed_delta': round(delta, 4), 'sd_paired': round(sd, 4),
           'discordant': {'model_only': int(((a == 1) & (b == 0)).sum()), 'base_only': int(((a == 0) & (b == 1)).sum())},
           'margin': margin, 'alpha_one_sided': alpha_one_sided, 'required_n': {}}
    for pw in powers:
        res['required_n'][f'power_{pw}'] = {'if_true_delta_observed': n_for(delta, pw), 'if_true_delta_0': n_for(0.0, pw),
                                            'if_true_delta_0.01': n_for(0.01, pw)}
    rng = random.Random(seed)
    sim = {}
    for n in (300, 500, 750, 1000, 1500, 2000):
        ok = 0
        for _ in range(300):
            idx = [rng.randrange(n0) for _ in range(n)]
            dd = d[idx]
            se = dd.std(ddof=1) / math.sqrt(n)
            ok += (dd.mean() - 1.96 * se) > -margin
        sim[n] = round(ok / 300, 3)
    res['bootstrap_power_if_true_delta_observed'] = sim
    return res


def protocol(out: Path, *, power: dict, leakage: dict, bias: dict, target_test_n: int, corpus_sha256: str | None) -> dict:
    """Попередньо зафіксований протокол (до нового навчання / тестування). Змінювати після запису не можна: зміна → новий
    протокол з новою датою і новими, ще не баченими тестовими документами."""
    from jurimetrics_ai.legal23 import factlaw
    p = {'name': 'JM-FactLaw — протокол перевірки не меншої ефективності відносно TF-IDF', 'version': 'v26.2-1',
         'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
         'population': bias['scope'],
         'data': {'source': 'ЄДРСР, лише повні тексти підтвердженого походження + свіжа офлайн-переперевірка (v26_models export)',
                  'corpus_sha256_at_registration': corpus_sha256,
                  'labels': 'стаття з резолютивної частини (factlaw.label_of), одна стаття; КК або КУпАП',
                  'input': 'обставини facts_of(text), передобробка ' + PREP_VERSION + ' (розділення злитих номерів і кодексів, '
                           'вилучення залишкових назв кодексів); документи з залишками кваліфікації після передобробки вилучаються'},
         'split': {'unit': 'справа ∪ майже-дублікати (MinHash, Jaccard ≥ 0.8)', 'seed': 2611,
                   'test': f'НЕЗАЛЕЖНИЙ тест ≥ {target_test_n} документів; документи, що вже були в будь-якому тесті / валідації '
                           'попередніх запусків (V26.1, 224 історичних), у новий тест не потрапляють',
                   'val': '15 %'},
         'models': ['TF-IDF-центроїд (базовий)', 'LR word 1–2 (зважені класи)', 'LR char 3–5', 'поточна архітектура JM', 'MLP',
                    'TextCNN', 'BiLSTM', 'Transformer', 'гібрид найкращої лінійної й найкращої глибокої (вага — за validation)'],
         'selection': 'лише macro-F1 на validation; selection.json записується до обчислення тесту',
         'primary_endpoint': 'точність обраної моделі на незалежному тесті; парна бутстреп-різниця з TF-IDF-центроїдом',
         'secondary_endpoints': ['та сама різниця на підмножині тесту БЕЗ усіх слів назви цільової статті (перевірка, чи модель '
                                 'спирається на юридичні формулювання)', 'macro-F1, ECE, top-3',
                                 'поведінка на виправдувальних / закритих справах (частка впевнених прогнозів) — лише опис'],
         'decision': {'criteria': factlaw.CRITERIA, 'non_inferiority_margin': 0.02,
                      'rule': 'нижня межа 95 % ДІ різниці > −0.02 ТА усі інші критерії factlaw.decide'},
         'test_once': 'тест обчислюється один раз; при невдачі наступна спроба лише з новим протоколом і новими документами',
         'power_basis': power, 'leakage_baseline': leakage.get('counts'),
         'not_generalized_to': ['виправдувальні вироки', 'закриті провадження', 'звільнення від відповідальності',
                                'справи з кількома статтями', 'цивільні / господарські / адміністративні (КАС) справи']}
    txt = json.dumps(p, ensure_ascii=False, indent=1, sort_keys=True, default=str)
    p_sha = hashlib.sha256(txt.encode('utf-8')).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'factlaw_protocol_v262.json').write_text(txt, encoding='utf-8')
    (out / 'factlaw_protocol_v262.sha256').write_text(p_sha + '  factlaw_protocol_v262.json\n', encoding='utf-8')
    return {'path': str(out / 'factlaw_protocol_v262.json'), 'sha256': p_sha}


def read_export(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
