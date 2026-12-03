"""V27 · Експериментальна перевірка математичного ядра на РЕАЛЬНИХ рішеннях (корпус підтвердженого походження).

Дані: результати, норми й стани обставин витягнуто з повних текстів правилами конвеєра legal22 (класифікатор
результату за резолютивною частиною, онтологія тверджень). Це ПРАВИЛОВА розмітка, а не експертна: її покриття й
узгодженість вимірюються тут же (частка «невідомо», суперечності форми і результату), а вплив невідомих результатів —
межами Манскі (найменша / найбільша можлива невизначеність за будь-якого розподілу невідомих).
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal27 import uncertainty_core as U

FACT_VALUE = {'ESTABLISHED_BY_COURT': 'так', 'SUPPORTED': 'так', 'DENIED': 'ні', 'NOT_ESTABLISHED': 'ні'}
# обставини, що є самим результатом або процесуальними діями / аргументами сторін — до аналізу обставин не беруться
EXCLUDE_FACT = ('pr_', 'arg_')
EXCLUDE_EXACT = {'guilt', 'accusation', 'claim_recognized'}
UNKNOWN = {'unknown', 'interim', None, ''}


def is_label_conflict(r: dict) -> bool:
    """ЄДИНЕ визначення конфлікту мітки (для звіту про якість розмітки, блоків JUI і конвеєра): рішення ПЕРШОЇ інстанції
    з результатом апеляційного типу (appeal_*). До hf1 звіт рахував «вирок з апеляційним результатом» (за формою
    документа, будь-яка інстанція), а блоки — за інстанцією; числа не збігалися (244 проти 301 у пісочниці)."""
    return r.get('instance') == 'first' and str(r.get('outcome_group') or '').startswith('appeal_')


def sample_accounting(rows: list[dict]) -> tuple[list, list, list, dict]:
    """V27.0.1-hf1: ЄДИНИЙ облік вибірки для дослідницького звіту (jui_study) і для конвеєра (core.uncertainty_stage).

    • конфлікт мітки — рішення ПЕРШОЇ інстанції з результатом апеляційного типу (помилка правилової розмітки): до
      відомих не входить і рахується окремо;
    • для меж Манскі й частки невідомих конфлікти вважаються НЕВІДОМИМИ результатами (справжній результат невідомий);
    • unknown_share = (невідомі + конфлікти) / усього."""
    conflict, unknown, known = [], [], []
    for r in rows:
        g = r.get('outcome_group')
        if is_label_conflict(r):
            conflict.append(r)
        elif g in UNKNOWN:
            unknown.append(r)
        else:
            known.append(r)
    n = len(rows)
    acc = {'n_total': n, 'n_known': len(known), 'n_unknown': len(unknown), 'n_label_conflicts_excluded': len(conflict),
           'n_unknown_for_bounds': len(unknown) + len(conflict),
           'unknown_share': round((len(unknown) + len(conflict)) / n, 4) if n else None,
           'accounting': 'конфлікти мітки (апеляційний результат у I інстанції) — поза відомими; у межах Манскі й частці '
                         'невідомих рахуються як невідомі'}
    return known, unknown, conflict, acc


def outcome_space(known: list[dict], categories: list[str] | None = None) -> tuple[list[str], str]:
    """Простір результатів K для нормування ентропії. Як і в дослідницькому звіті — результати, що трапилися серед відомих.
    Якщо відомий лише ОДИН результат, K береться із заздалегідь визначеної таксономії категорії (K ≥ 2): інакше ln(K) = 0
    і нормована ентропія / межі Манскі не визначені (до hf1 — ділення на нуль або хибне «невизначеність ≈ 0»)."""
    obs = sorted({r['outcome_group'] for r in known})
    if len(obs) >= 2:
        return obs, 'результати, що трапилися серед відомих (як у jui27_study)'
    from jurimetrics_ai.legal22 import categories as cats
    pre = set(obs)
    for c in categories or []:
        m = cats.get(c) if c else None
        if m:
            pre |= {g for g in m.groups.values() if g not in UNKNOWN and g != 'interim' and not str(g).startswith('appeal_')}
    if len(pre) < 2:
        pre |= {'інший результат'}
    return sorted(pre), 'відомий лише один результат — K із заздалегідь визначеної таксономії категорії'


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def facts_of(r: dict) -> dict:
    out = {}
    for k, st in (r.get('states') or {}).items():
        if k.startswith(EXCLUDE_FACT) or k in EXCLUDE_EXACT:
            continue
        v = FACT_VALUE.get(st)
        if v:
            out[k] = v
    return out


def primary_norm(r: dict) -> str | None:
    for code, art, part, role in r.get('norms') or []:
        if role == 'primary' and code and art:
            return f'{art} {code}'
    return None


CONFLICT_LABEL = 'апеляційний результат у рішенні I інстанції (конфлікт мітки)'


def label_quality(rows: list[dict]) -> dict:
    by = defaultdict(Counter)
    incons = Counter()
    conflict_forms = Counter()
    for r in rows:
        key = f'{r.get("jm_category")}/{r.get("instance")}'
        g = r.get('outcome_group')
        # той самий поділ, що й у sample_accounting: конфлікт / невідомо / відомо
        by[key]['conflict' if is_label_conflict(r) else ('unknown' if g in UNKNOWN else 'known')] += 1
        if is_label_conflict(r):
            incons[CONFLICT_LABEL] += 1
            conflict_forms[r.get('form') or 'форму не вказано'] += 1
        if r.get('jm_category') is None:
            incons['категорію не визначено'] += 1
    return {'by_block': {k: {'n': sum(v.values()), 'n_label_conflicts': v['conflict'],
                             'unknown_share': round((v['unknown'] + v['conflict']) / sum(v.values()), 4)} for k, v in
                         sorted(by.items(), key=lambda kv: -sum(kv[1].values()))},
            'inconsistencies': dict(incons), 'label_conflicts_by_form': dict(conflict_forms), 'n': len(rows),
            'accounting': 'частка «невідомо» = (невідомі + конфлікти мітки) / n — так само, як у блоках JUI і конвеєрі'}


def manski_bounds(n: np.ndarray, n_unknown: int) -> dict:
    """Межі нормованої ентропії, якщо n_unknown невідомих результатів розподілено БУДЬ-ЯК між K групами."""
    K = len(n)
    lo = n.copy()
    lo[int(np.argmax(n))] += n_unknown                         # мінімум: усі невідомі — у найчастішу групу
    hi = n.astype(np.float64).copy()
    r = float(n_unknown)                                       # максимум: «доливання» до вирівнювання
    while r > 1e-9:
        mn = hi.min()
        idx = np.flatnonzero(hi <= mn + 1e-12)
        nxt = np.partition(np.unique(hi), 1)[1] if len(np.unique(hi)) > 1 else mn + r / len(idx)
        add = min(r, (nxt - mn) * len(idx))
        hi[idx] += add / len(idx)
        r -= add
    f = lambda v: max(0.0, U._H(v / v.sum()) / math.log(K)) + 0.0   # noqa: E731  (без «-0.0» від похибки округлення)
    return {'H_known_only': round(f(n), 4), 'H_min': round(f(lo), 4), 'H_max': round(f(hi), 4), 'n_unknown': int(n_unknown),
            'note': 'межі Манскі: без припущення про механізм пропусків; вузький інтервал — висновок стійкий до невідомих результатів'}


def blocks(rows: list[dict], *, min_n: int = U.MIN_N, by_norm_top: int = 6) -> list[tuple[str, list, list]]:
    out = []
    first = defaultdict(list)
    for r in rows:
        if r.get('jm_category') and r.get('instance') == 'first':
            first[r['jm_category']].append(r)
    for cat, rr in first.items():
        out.append((f'{cat}/first', rr, None))
        norms = Counter(primary_norm(r) for r in rr if r.get('outcome_group') not in UNKNOWN)
        for nm, c in norms.most_common(by_norm_top):
            if nm and c >= min_n:
                out.append((f'{cat}/first · {nm}', [r for r in rr if primary_norm(r) == nm], nm))
    return out


def run(analysis_path: Path, out: Path, *, B: int = 300) -> dict:
    from jurimetrics_ai.legal22 import categories as cats
    rows = load(analysis_path)
    res = {'version': U.VERSION, 'source': str(analysis_path), 'n_docs': len(rows), 'labels': label_quality(rows), 'blocks': {}}
    samples: dict[str, list[str]] = {}
    for name, rr, nm in blocks(rows):
        # результат апеляційного типу в рішенні ПЕРШОЇ інстанції — помилка правилової розмітки (напр. «запобіжний захід
        # залишити без змін»): такі мітки не використовуються і рахуються окремо
        known, unknown, conflict, acc = sample_accounting(rr)
        cat = name.split('/')[0]
        mod = cats.get(cat)
        groups, k_source = outcome_space(known, [cat])
        if len(known) < U.MIN_N:
            res['blocks'][name] = {'n_known': len(known), 'sample_accounting': acc,
                                   'status': f'недостатньо відомих результатів (n={len(known)} < {U.MIN_N}) — оцінки немає'}
            continue
        data = [{'y': r['outcome_group'], 'court': r.get('court'), 'date': r.get('date'), 'case': r.get('case'), 'facts': facts_of(r)}
                for r in known]
        blk = U.analyze_block(data, groups, B=B)
        blk['n_total'] = len(rr)
        blk['unknown_outcome_share'] = acc['unknown_share']
        blk['label_conflicts_excluded'] = len(conflict)
        blk['sample_accounting'] = acc
        blk['K'], blk['K_source'] = len(groups), k_source
        blk['manski'] = manski_bounds(U.counts_vec([d['y'] for d in data], groups), acc['n_unknown_for_bounds'])
        # V27.0.1: ЯВНЕ визначення вибірки блоку + контрольна сума складу (повний перелік — у jui27_samples.json)
        ids = sorted(f'{r["doc_id"]}:{r.get("text_sha256") or ""}' for r in rr)
        blk['sample'] = {'definition': (f'рішення ПЕРШОЇ інстанції категорії «{cat}»' + (f', основна норма {nm}' if nm else '') +
                                        ' з експорту повних текстів підтвердженого походження (verified_corpus); результат '
                                        '— правиловий витяг з резолютивної частини'),
                         **acc,
                         'n_eff_kish': blk['data_insufficiency'].get('n_eff_kish'), 'n_eff_icc': blk['data_insufficiency'].get('n_eff_icc'),
                         'doc_ids_sha256': hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()}
        samples[name] = ids
        blk['sensitivity'] = U.sensitivity(data, groups)
        blk['jui_v22_audit'] = U.audit_jui_v22(data, sorted(g for g in (mod.groups.values() if mod else []) if g != 'interim') or groups)
        res['blocks'][name] = blk
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'jui27_study.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
    (out / 'jui27_samples.json').write_text(json.dumps({'format': 'doc_id:text_sha256', 'blocks': samples}, ensure_ascii=False),
                                            encoding='utf-8')
    (out / 'jui27_study.md').write_text(to_md(res), encoding='utf-8')
    return res


def to_md(res: dict) -> str:
    L = ['# JUI-27 · експериментальна перевірка на реальних рішеннях', '',
         f'Документів: {res["n_docs"]}. Розмітка результатів — правилова (legal22), не експертна.', '',
         '## Якість розмітки результатів', '', '| Блок | n | конфлікти мітки | частка «невідомо» (невідомі + конфлікти) |',
         '|---|---|---|---|']
    for k, v in list(res['labels']['by_block'].items())[:12]:
        L.append(f'| {k} | {v["n"]} | {v.get("n_label_conflicts", 0)} | {v["unknown_share"]} |')
    L += ['', f'Неузгодженості: {res["labels"]["inconsistencies"]}; конфлікти за формою документа: '
              f'{res["labels"].get("label_conflicts_by_form")}.',
          'Конфлікт мітки визначено однаково для цього розділу, блоків нижче й конвеєра (legal27.jui_study.is_label_conflict): '
          'до відомих не входить, у частці невідомих і межах Манскі рахується як невідомий результат.', '',
          '## Чотири величини окремо (блоки з n ≥ 30 відомих результатів)', '',
          '| Блок | n усього | n відомих | невідомі + конфлікти | n_eff (Kish / ICC) | U_P (95 % ДІ) | U_D | R_суд (p) | R_час (p) | Манскі [min; max] |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k, b in res['blocks'].items():
        if 'practice' not in b:
            continue
        p = b['practice']
        c = b.get('between_courts') or {}
        t = (b.get('temporal') or {}).get('share_explained_by_time') or {}
        m = b['manski']
        sm = b.get('sample') or {}
        L.append(f'| {k} | {sm.get("n_total", "—")} | {b["n"]} | {sm.get("unknown_share", "—")} | '
                 f'{b["data_insufficiency"].get("n_eff_kish")} / {b["data_insufficiency"].get("n_eff_icc")} | '
                 f'{p["U_P"]} [{p["U_P_cri95"][0]}; {p["U_P_cri95"][1]}] | {p["U_D"]} | '
                 f'{c.get("R_debiased", "—")} ({c.get("p_value_permutation", "—")}) | '
                 f'{t.get("R_debiased", "—")} ({t.get("p_value_permutation", "—")}) | [{m["H_min"]}; {m["H_max"]}] |')
    L += ['', '## Найінформативніші обставини (IG — очікуване зменшення U_P)', '']
    for k, b in res['blocks'].items():
        cg = (b.get('circumstances') or {}).get('unknown_circumstances') or []
        if cg:
            L.append(f'- **{k}**: ' + '; '.join(f'{c["circumstance"]} IG={c["IG"]} (покриття {c["coverage"]})' for c in cg[:4]))
    L += ['', '## Аудит JUI v22', '']
    for k, b in res['blocks'].items():
        a = b.get('jui_v22_audit')
        if a:
            L.append(f'- {k}: H_MM з K модуля ({a["K_module"]}) = {a["H_mm_K_module"]}, з K наявних ({a["K_present"]}) = '
                     f'{a["H_mm_K_present"]}; Ṽ за порогом суду: ' + ', '.join(f'{m}: {v["V_corrected"]} ({v["courts"]} судів)'
                                                                          for m, v in a['V_by_min_court_n'].items()))
    return '\n'.join(L) + '\n'
