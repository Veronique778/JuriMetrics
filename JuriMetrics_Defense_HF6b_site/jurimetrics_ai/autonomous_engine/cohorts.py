"""Конструктор когорт (v20.3): формування зіставних груп рішень, перевірка однорідності, пошук розбіжностей
результатів і перевірка змішувальних чинників.

Когорта визначається явно: кодекс, стаття, частина, редакція закону (за внесеними редакціями), період, тип
справи, суд, інстанція, стан доказів. Зіставна група (страта) — рішення з тією самою нормою, тією самою
інстанцією і (якщо редакції відомі) тією самою редакцією закону.

Розбіжності між судами — це КАНДИДАТИ для експертної перевірки. Вони не доводять незаконності чи корупції:
різниця може пояснюватися періодом, зміною закону, складом справ, процедурою, неповнотою даних. Тому для
кожного кандидата виконуються перевірки змішувальних чинників (рік — тест Кокрана — Мантеля — Хенцеля,
редакція, процесуальні обставини, повнота даних).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from .outcomes import OUTCOME_LABELS
from .statistics import (FAVOURABLE, MIN_N, benjamini_hochberg, clopper_pearson, cochran_mantel_haenszel,
                         fisher_exact, holm, wilson)

PROCEEDING_UK = {'admin': 'адміністративне правопорушення', 'criminal': 'кримінальне', 'civil': 'цивільне',
                 'administrative_court': 'адміністративне судочинство', 'unknown': 'тип не визначено', '': 'тип не визначено'}
INSTANCE_UK = {'first': 'перша інстанція', 'appeal': 'апеляція', 'cassation': 'касація', '': 'інстанцію не визначено'}
FULL_TEXT_MIN = 600


@dataclass
class CohortSpec:
    code: str = ''
    article: str = ''
    part: str = ''
    date_from: str = ''
    date_to: str = ''
    case_type: str = ''              # admin | criminal | civil | administrative_court
    court: str = ''
    instance: str = ''               # first | appeal | cassation
    evidence: dict = field(default_factory=dict)   # поняття → present/absent/not_mentioned/not_examined/inadmissible
    law_edition: str = ''            # '' — усі; інакше дата початку редакції (valid_from) для відбору
    verified_only: bool = False
    full_text_only: bool = False
    demo: bool = False

    def describe(self) -> list[str]:
        out = []
        if self.article:
            out.append(('ч. ' + self.part + ' ' if self.part else '') + f'ст. {self.article} {self.code}'.strip())
        if self.date_from or self.date_to:
            out.append(f'період {self.date_from or "…"} — {self.date_to or "…"}')
        if self.case_type:
            out.append(PROCEEDING_UK.get(self.case_type, self.case_type))
        if self.court:
            out.append(f'суд: {self.court}')
        if self.instance:
            out.append(INSTANCE_UK.get(self.instance, self.instance))
        for c, st in self.evidence.items():
            out.append(f'{c}: {st}')
        if self.law_edition:
            out.append(f'редакція з {self.law_edition}')
        if self.verified_only:
            out.append('лише звірені')
        if self.full_text_only:
            out.append('лише повні тексти')
        return out


_EVIDENCE_MAP = {'present': 'asserted', 'absent': 'negated', 'not_mentioned': 'unknown', 'not_examined': 'not_examined',
                 'inadmissible': 'inadmissible', 'asserted': 'asserted', 'negated': 'negated', 'unknown': 'unknown'}


def _filters(spec: CohortSpec):
    from .search_service import SearchFilters
    return SearchFilters(code=spec.code, article=spec.article, part=spec.part, strict_norm=bool(spec.article),
                         court=spec.court, instance=spec.instance, date_from=spec.date_from, date_to=spec.date_to,
                         evidence={c: _EVIDENCE_MAP.get(v, v) for c, v in spec.evidence.items()},
                         verified_only=spec.verified_only, full_text_only=spec.full_text_only)


def _edition_for(date: str, editions: list[dict]) -> str:
    for e in editions:
        if (not e['from'] or e['from'] <= date) and (not e['to'] or date <= e['to']):
            return e['from'] or 'невідомо'
    return ''


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    out = {'k': k, 'n': n, 'share': round(k / n, 4) if n else 0.0, 'ci_wilson': [round(lo, 4), round(hi, 4)]}
    if 0 < n < 30:
        cl, ch = clopper_pearson(k, n)
        out['ci_exact'] = [round(cl, 4), round(ch, 4)]
    return out


@dataclass
class Stratum:
    key: str
    label: str
    instance: str
    edition: str
    n: int
    n_labelled: int
    outcomes: list
    completeness: dict
    homogeneity: dict
    comparable: bool
    reasons: list
    courts: list
    divergences: list
    case_ids: list


@dataclass
class CohortReport:
    spec: dict
    scope: str
    n_candidates: int
    n: int
    excluded: dict
    strata: list
    editions_known: bool
    warnings: list
    notes: list
    case_ids: list

    def to_dict(self) -> dict:
        return asdict(self)


def _proc_concepts(onto) -> set:
    try:
        return {c.id for c in onto.concepts.values() if getattr(c, 'role', '') == 'procedure'}
    except Exception:  # noqa: BLE001
        return set()


def build(engine, spec: CohortSpec, *, law_lookup=None, min_group: int = MIN_N) -> CohortReport:
    """Формує когорту і зіставні групи. ``law_lookup(code, article, date) -> [(title, from, to, url), …]``."""
    svc = engine.search_service
    demo = spec.demo
    f = _filters(spec)
    ids = svc.filter_ids(f, demo=demo)
    light = {r['id']: r for r in svc.light_rows(demo)} if not demo else {}
    corpus = engine.corpus(demo)
    rows = corpus.rows(ids)
    excluded = Counter()
    keep = []
    for cid in ids:
        r = rows.get(cid)
        if r is None:
            continue
        if spec.case_type and (getattr(r.get('profile'), 'proceeding', '') or '') != spec.case_type:
            excluded['інший тип справи'] += 1
            continue
        keep.append(cid)
    # редакції закону (лише внесені користувачем у каталог «Законодавство»; програма їх не вигадує)
    editions = []
    if law_lookup and spec.article:
        try:
            seen = set()
            for title, start, end, url in law_lookup(spec.code, spec.article, ''):
                if (start, end) not in seen:
                    seen.add((start, end))
                    editions.append({'title': title, 'from': start or '', 'to': end or '', 'url': url})
        except Exception:  # noqa: BLE001
            editions = []
    editions.sort(key=lambda e: e['from'])
    proc = _proc_concepts(engine.onto)
    cmap = corpus.concept_map(keep)
    strata: dict[tuple, list[int]] = defaultdict(list)
    for cid in keep:
        r = rows[cid]
        ed = _edition_for(r.get('decision_date') or '', editions) if editions else ''
        if spec.law_edition and ed != spec.law_edition:
            excluded['інша редакція закону'] += 1
            continue
        strata[(r.get('instance') or '', ed)].append(cid)
    out = []
    final_ids = []
    for (inst, ed), cids in sorted(strata.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        final_ids += cids
        out.append(_stratum(rows, cids, inst, ed, editions, cmap, proc, min_group, spec))
    warnings = []
    if not editions and spec.article:
        warnings.append('Редакції норми не внесено в каталог «Законодавство»: зміни закону в межах періоду не контролюються. '
                        'Додайте редакції (дата початку/кінця, джерело), щоб когорти поділялися за редакціями.')
    if not spec.article:
        warnings.append('Норму не задано: когорта може містити різні правопорушення — групи незіставні за нормою.')
    if not spec.instance and len({k[0] for k in strata}) > 1:
        warnings.append('Когорта містить різні інстанції — вони розділені на окремі групи (результати перегляду і першої '
                        'інстанції не порівнюються між собою).')
    unknown_out = sum(1 for cid in final_ids if (rows[cid].get('outcome_group') or 'unknown') == 'unknown')
    if final_ids and unknown_out / len(final_ids) > 0.2:
        warnings.append(f'Результат не визначено у {unknown_out} з {len(final_ids)} рішень — частки рахуються лише за '
                        'рішеннями з визначеним результатом.')
    notes = ['Зіставна група = та сама норма (кодекс, стаття, частина) + та сама інстанція + та сама редакція закону '
             '(якщо редакції внесено) + n ≥ %d.' % min_group,
             'Розбіжності між судами — кандидати для експертної перевірки, а не встановлені порушення.',
             'Поправки на множинні порівняння: Голма (контроль FWER) і Бенджаміні — Хохберга (контроль FDR).']
    return CohortReport(spec=asdict(spec), scope='Когорта: ' + ('; '.join(spec.describe()) or 'усі рішення бази'),
                        n_candidates=len(ids), n=len(final_ids), excluded=dict(excluded), strata=[asdict(s) for s in out],
                        editions_known=bool(editions), warnings=warnings, notes=notes, case_ids=final_ids)


def _stratum(rows, cids, inst, ed, editions, cmap, proc, min_group, spec) -> Stratum:
    n = len(cids)
    lab = [c for c in cids if (rows[c].get('outcome_group') or 'unknown') != 'unknown']
    cnt = Counter(rows[c]['outcome_group'] for c in lab)
    outcomes = [{'group': g, 'label': OUTCOME_LABELS.get(g, g), **_rate(k, len(lab)),
                 'case_ids': [c for c in lab if rows[c]['outcome_group'] == g][:300]} for g, k in cnt.most_common()]
    full = sum(1 for c in cids if int(rows[c].get('text_len') or 0) >= FULL_TEXT_MIN)
    ver = sum(1 for c in cids if rows[c].get('verification') in ('source_checked', 'expert_verified'))
    norms = Counter((rows[c].get('primary_code') or '?', rows[c].get('primary_article') or '?', rows[c].get('primary_part') or '?')
                    for c in cids)
    exact = sum(v for (code, art, part), v in norms.items() if code != '?' and art != '?' and part != '?')
    procs = Counter(getattr(rows[c].get('profile'), 'proceeding', '') or 'unknown' for c in cids)
    years = Counter((rows[c].get('decision_date') or '')[:4] for c in cids if rows[c].get('decision_date'))
    completeness = {'full_text_share': round(full / n, 3) if n else 0.0, 'verified_share': round(ver / n, 3) if n else 0.0,
                    'outcome_known_share': round(len(lab) / n, 3) if n else 0.0,
                    'exact_norm_share': round(exact / n, 3) if n else 0.0}
    homogeneity = {'norms': len(norms), 'norm_list': [f'{a} ч.{p} {c}' for (c, a, p), _ in norms.most_common(5)],
                   'proceedings': dict(procs), 'years': dict(sorted(years.items())), 'single_instance': bool(inst),
                   'single_norm': len(norms) == 1, 'single_proceeding': len(procs) == 1}
    reasons = []
    if not inst:
        reasons.append('інстанцію не визначено')
    if len(norms) > 1:
        reasons.append(f'кілька норм у групі ({len(norms)}) — уточніть кодекс/частину')
    if exact < n:
        reasons.append(f'неповна норма у {n - exact} рішень')
    if len(lab) < min_group:
        reasons.append(f'рішень з визначеним результатом {len(lab)} < {min_group}')
    comparable = not reasons
    label = (INSTANCE_UK.get(inst, inst) + (f' · редакція з {ed}' if ed else '') +
             (f' · {norms.most_common(1)[0][0][1]} ч.{norms.most_common(1)[0][0][2]} {norms.most_common(1)[0][0][0]}' if norms else ''))
    courts, divergences = _courts(rows, lab, cmap, proc, min_group, editions)
    return Stratum(key=f'{inst or "?"}|{ed or "-"}', label=label, instance=inst, edition=ed, n=n, n_labelled=len(lab),
                   outcomes=outcomes, completeness=completeness, homogeneity=homogeneity, comparable=comparable,
                   reasons=reasons, courts=courts, divergences=divergences, case_ids=cids)


def _courts(rows, lab, cmap, proc, min_group, editions):
    by = defaultdict(list)
    for c in lab:
        by[rows[c].get('court') or 'суд не вказано'].append(c)
    n = len(lab)
    fav_all = sum(1 for c in lab if rows[c]['outcome_group'] in FAVOURABLE)
    courts, tested = [], []
    for court, cs in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        m = len(cs)
        k = sum(1 for c in cs if rows[c]['outcome_group'] in FAVOURABLE)
        row = {'court': court, **_rate(k, m), 'outcomes': dict(Counter(rows[c]['outcome_group'] for c in cs)), 'case_ids': cs[:300]}
        if m >= min_group and n - m >= min_group:
            row['p_fisher'] = round(fisher_exact(k, m - k, fav_all - k, (n - m) - (fav_all - k)), 6)
            tested.append(row)
        courts.append(row)
    if tested:
        ps = [r['p_fisher'] for r in tested]
        for r, h, q in zip(tested, holm(ps), benjamini_hochberg(ps)):
            r['p_holm'], r['q_bh'] = round(h, 6), round(q, 6)
    divergences = []
    for r in tested:
        if r['q_bh'] < 0.05:
            rest = [c for c in lab if (rows[c].get('court') or 'суд не вказано') != r['court']]
            mine = [c for c in lab if (rows[c].get('court') or 'суд не вказано') == r['court']]
            conf = confounders(rows, mine, rest, cmap, proc, editions)
            divergences.append({'court': r['court'], 'share': r['share'], 'rest_share': round((fav_all - r['k']) / max(1, n - r['n']), 4),
                                'p_fisher': r['p_fisher'], 'p_holm': r['p_holm'], 'q_bh': r['q_bh'],
                                'status': 'кандидат для експертної перевірки', 'confounders': conf,
                                'explained_by_year': conf.get('year', {}).get('explains', False)})
    return courts, divergences


def confounders(rows, mine, rest, cmap, proc, editions) -> dict:
    """Перевірка змішувальних чинників для різниці «суд проти решти групи»."""
    out = {}
    # рік: CMH, стратифікований за роком
    tables = []
    years = sorted({(rows[c].get('decision_date') or '')[:4] for c in mine + rest})
    for y in years:
        a = sum(1 for c in mine if (rows[c].get('decision_date') or '')[:4] == y and rows[c]['outcome_group'] in FAVOURABLE)
        b = sum(1 for c in mine if (rows[c].get('decision_date') or '')[:4] == y) - a
        cc = sum(1 for c in rest if (rows[c].get('decision_date') or '')[:4] == y and rows[c]['outcome_group'] in FAVOURABLE)
        d = sum(1 for c in rest if (rows[c].get('decision_date') or '')[:4] == y) - cc
        tables.append((a, b, cc, d))
    cmh = cochran_mantel_haenszel(tables)
    my_years = Counter((rows[c].get('decision_date') or '')[:4] for c in mine)
    rest_years = Counter((rows[c].get('decision_date') or '')[:4] for c in rest)
    out['year'] = {'cmh': cmh, 'court_years': dict(sorted(my_years.items())), 'rest_years': dict(sorted(rest_years.items())),
                   'explains': cmh['p_value'] is not None and cmh['p_value'] >= 0.05,
                   'note': ('Після стратифікації за роком різниця не є статистично значущою — її може пояснювати період.'
                            if cmh['p_value'] is not None and cmh['p_value'] >= 0.05 else
                            'Різниця зберігається після стратифікації за роком.' if cmh['p_value'] is not None else cmh.get('note', ''))}
    # редакція закону
    if editions:
        def ed(c):
            return _edition_for(rows[c].get('decision_date') or '', editions)
        out['edition'] = {'court': dict(Counter(ed(c) for c in mine)), 'rest': dict(Counter(ed(c) for c in rest))}
    # процесуальні та доказові обставини: різниця поширеності ≥ 25 п.п.
    diffs = []
    concepts = {k for c in mine + rest for k in cmap.get(c, {})}
    for k in sorted(concepts):
        pm = sum(1 for c in mine if cmap.get(c, {}).get(k) == 1) / max(1, len(mine))
        pr = sum(1 for c in rest if cmap.get(c, {}).get(k) == 1) / max(1, len(rest))
        if abs(pm - pr) >= 0.25:
            diffs.append({'concept': k, 'court_share': round(pm, 3), 'rest_share': round(pr, 3),
                          'kind': 'процесуальна обставина' if k in proc else 'факт / доказ'})
    out['case_mix'] = {'differences': diffs[:15],
                       'note': ('Склад справ у суді відрізняється (поширеність ознак ≥ 25 п.п.) — різницю результатів може '
                                'пояснювати фактична чи доказова база.' if diffs else 'Суттєвих відмінностей у складі ознак не виявлено.')}
    # повнота даних
    def share(cs, fn):
        return round(sum(1 for c in cs if fn(rows[c])) / max(1, len(cs)), 3)
    out['completeness'] = {'court_full_text': share(mine, lambda r: int(r.get('text_len') or 0) >= FULL_TEXT_MIN),
                           'rest_full_text': share(rest, lambda r: int(r.get('text_len') or 0) >= FULL_TEXT_MIN),
                           'court_low_conf': share(mine, lambda r: r.get('outcome_confidence') == 'low'),
                           'rest_low_conf': share(rest, lambda r: r.get('outcome_confidence') == 'low')}
    return out


__all__ = ['CohortSpec', 'CohortReport', 'build', 'confounders', 'PROCEEDING_UK', 'INSTANCE_UK']
