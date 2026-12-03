"""V27 · JM-Reasoning — аналіз правових гіпотез (не видача номера статті).

Для кожної гіпотези «до ситуації застосовна норма N» будується:
  • встановлені факти (зі слів користувача — онтологія тверджень, правила) і НЕвстановлені (що потрібно з'ясувати);
  • елементи складу з ОФІЦІЙНОГО тексту статті (zakon.rada.gov.ua, знімок у legal_base) — частини диспозиції ч. 1,
    збіг з фактами за основами слів (правила, не розуміння);
  • статистична оцінка асоціації P(N | факти) — наївний Байєс, параметри ПОРАХОВАНІ на реальних рішеннях першої
    інстанції (основна норма + встановлені обставини з текстів), згладжування Лапласа. Це не юридичний висновок;
  • докази «за» (рішення з тією самою нормою і обвинувальним результатом, близькі за обставинами) і «проти»
    (та сама норма, виправдання / закриття), суперечливі пари;
  • граф аргументації (Dung 1995): аргумент «N застосовна» атакують «бракує елемента», «є протилежне рішення»,
    «невідомий факт»; атаки знімаються підтвердженими фактами. Статус — ґрунтована (grounded) семантика:
    IN / OUT / UNDEC. UNDEC — чесне «недостатньо даних», а не «так».
  • межі застосовності: сукупність (категорія, інстанція), n, частка невідомих результатів, період.
Кожне твердження має поле source (звідки воно) і kind (правило / статистика / навчена модель / офіційний текст).
"""
from __future__ import annotations

import math
import re
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

RULE, STAT, OFFICIAL, MODEL = 'система правил', 'статистика (пораховано на рішеннях)', 'офіційний текст закону', 'навчена модель'
CONVICT = {'accusation_upheld'}
AGAINST = {'accusation_not_upheld', 'not_on_merits', 'released_from_liability'}
CODES = {'КК': 'kodeksy/2341-14-kryminalnyi-kodeks-ukrainy.md',
         'КУпАП': 'kodeksy/8073-10-kodeks-ukrainy-pro-administratyvni-pravoporushennia.md'}
QUERY_YES = {'ESTABLISHED_BY_COURT', 'SUPPORTED', 'ALLEGED'}
QUERY_NO = {'DENIED', 'NOT_ESTABLISHED'}


@lru_cache(maxsize=1)
def articles(root: str | None = None) -> dict:
    """{'130 КУпАП': {'title', 'part1', 'source'}} з офіційних текстів кодексів."""
    from jurimetrics_ai.legal23.lawbase import parse_act_text
    root = Path(root) if root else Path(__file__).resolve().parents[2] / 'legal_base' / 'lawcodex_codes.zip'
    out = {}
    if not root.is_file():
        return out
    z = zipfile.ZipFile(root)
    for code, name in CODES.items():
        try:
            act = parse_act_text(z.read(name).decode('utf-8'))
        except KeyError:
            continue
        for a in act.articles:
            if not a.article:
                continue
            p1 = next((p.text for p in a.provisions if p.part in ('1', '')), '') or ' '.join(a.lines[1:4])
            out[f'{a.article} {code}'] = {'title': a.title, 'part1': p1[:1500], 'source': f'legal_base/lawcodex_codes.zip:{name}'}
    return out


def _pref(stems, k: int = 5) -> set:
    return {x[:k] for x in stems if len(x) > 3}


def elements(part1: str) -> list[dict]:
    """Елементи диспозиції ч. 1 (до санкції «караються…»): кон'юнктивні частини — між комами / «;»; усередині частини
    альтернативи («або», «чи») — елемент виконано, якщо збігається БУДЬ-ЯКА альтернатива."""
    from jurimetrics_ai.legal23 import neural23 as nn
    disp = re.split(r'\b(караю\w*|тягн\w*\s+за\s+собою|карається)\b', part1, maxsplit=1)[0]
    parts = [x.strip() for x in re.split(r',|;|\s—\s', disp) if len(x.strip()) > 8]
    out = []
    for p in parts:
        alts = [a.strip() for a in re.split(r'\bабо\b|\bчи\b', p) if len(a.strip()) > 3]
        alt_stems = [sorted(_pref(nn.stems_of(a))) for a in alts]
        alt_stems = [a for a in alt_stems if a]
        if alt_stems:
            out.append({'text': p[:160], 'alternatives': alt_stems})
    return out[:8]


def element_status(e: dict, qpref: set, denied_pref: set) -> tuple[str, list]:
    best, hit_best = 0.0, []
    for alt in e['alternatives']:
        hit = sorted(set(alt) & qpref)
        r = len(hit) / len(alt)
        if r > best:
            best, hit_best = r, hit
    if any(set(alt) & denied_pref and len(set(alt) & denied_pref) / len(alt) >= 0.5 for alt in e['alternatives']):
        return 'заперечено користувачем', hit_best
    return ('є в описі' if best >= 0.4 else 'не встановлено'), hit_best


def fact_label(fact: str | None) -> str | None:
    """Людська назва обставини з онтології (для екрана «Що варто уточнити»)."""
    if not fact:
        return None
    from jurimetrics_ai.legal22.assertions import default_ontology
    try:
        return default_ontology().label(fact) or None
    except Exception:  # noqa: BLE001
        return None


def query_facts(text: str) -> dict:
    from jurimetrics_ai.legal22.assertions import AssertionEngine
    fa = AssertionEngine().analyze(text, kind='query')
    yes = {k: v.label for k, v in fa.states.items() if v.status in QUERY_YES}
    no = {k: v.label for k, v in fa.states.items() if v.status in QUERY_NO}
    return {'yes': yes, 'no': no, 'all': {k: (v.status, v.label) for k, v in fa.states.items()}}


class NormModel:
    """Наївний Байєс P(N | факти) ∝ P(N) Π P(f | N): параметри — частоти на реальних рішеннях (не вигадані)."""

    def __init__(self, a: float = 1.0):
        self.a = a

    def fit(self, rows: list[dict], *, min_n: int = 20):
        from jurimetrics_ai.legal27.jui_study import facts_of, primary_norm
        cnt, fc = Counter(), defaultdict(Counter)
        for r in rows:
            if r.get('instance') != 'first':
                continue
            nm = primary_norm(r)
            if not nm:
                continue
            fy = [k for k, v in facts_of(r).items() if v == 'так']
            cnt[nm] += 1
            fc[nm].update(fy)
        self.norms = {n: c for n, c in cnt.items() if c >= min_n}
        self.N = sum(self.norms.values())
        self.fc = {n: fc[n] for n in self.norms}
        self.vocab = sorted({f for n in self.fc for f in self.fc[n]})
        return self

    def log_post(self, facts_yes: set, facts_no: set = frozenset(), candidates=None, *, temperature: float | None = None,
                 raw: bool = False) -> dict:
        cands = [n for n in (candidates or self.norms) if n in self.norms]
        lp = {}
        for n in cands:
            c = self.norms[n]
            s = math.log(c / self.N)
            for f in facts_yes:
                if f in self.vocab:
                    s += math.log((self.fc[n][f] + self.a) / (c + 2 * self.a))
            for f in facts_no:
                if f in self.vocab:
                    s += math.log(1 - (self.fc[n][f] + self.a) / (c + 2 * self.a))
            lp[n] = s
        if not lp:
            return {}
        if raw:
            return lp
        T = temperature or getattr(self, 'T', 1.0)
        lp = {n: v / T for n, v in lp.items()}
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        return {n: math.exp(v - m) / z for n, v in sorted(lp.items(), key=lambda kv: -kv[1])}

    def calibrate(self, rows: list[dict]) -> float:
        """Температура T для P(N|факти)^(1/T) — мінімум від'ємної лог-правдоподібності на ВАЛІДАЦІЙНИХ рішеннях
        (наївний Байєс систематично надто впевнений). Тест цим не використовується."""
        from jurimetrics_ai.legal27.jui_study import facts_of, primary_norm
        items = []
        for r in rows:
            nm = primary_norm(r)
            fy = {k for k, v in facts_of(r).items() if v == 'так'}
            if r.get('instance') == 'first' and nm in self.norms and fy:
                items.append((nm, self.log_post(fy, temperature=1.0, raw=True)))
        best = (float('inf'), 1.0)
        for T in (0.35, 0.5, 0.65, 0.8, 1, 1.5, 2, 3, 4, 6, 8, 12, 16):
            nll = 0.0
            for nm, lp in items:
                m = max(v / T for v in lp.values())
                z = sum(math.exp(v / T - m) for v in lp.values())
                nll -= lp[nm] / T - m - math.log(z)
            if nll < best[0]:
                best = (nll, T)
        self.T = best[1]
        self.calibrated_on = len(items)
        return self.T

    def discriminative_unknowns(self, post: dict, known: set, *, top: int = 5) -> list[dict]:
        """Які невідомі факти найбільше змінили б розподіл гіпотез (очікуване зменшення ентропії P(N|факти))."""
        cands = list(post)[:6]
        if len(cands) < 2:
            return []
        H0 = -sum(p * math.log(p) for p in (post[n] for n in cands) if p > 0)
        out = []
        for f in self.vocab:
            if f in known:
                continue
            pf = {n: (self.fc[n][f] + self.a) / (self.norms[n] + 2 * self.a) for n in cands}
            P1 = sum(post[n] * pf[n] for n in cands)
            if not 0 < P1 < 1:
                continue
            def H(w):
                z = sum(w.values())
                return -sum(v / z * math.log(v / z) for v in w.values() if v > 0)
            Hy = H({n: post[n] * pf[n] for n in cands})
            Hn = H({n: post[n] * (1 - pf[n]) for n in cands})
            ig = H0 - (P1 * Hy + (1 - P1) * Hn)
            out.append({'fact': f, 'expected_entropy_reduction': round(ig, 4), 'p_yes': round(P1, 3)})
        out.sort(key=lambda r: -r['expected_entropy_reduction'])
        return out[:top]


def grounded(args: list[str], attacks: list[tuple[str, str]]) -> dict:
    """Ґрунтована семантика Dung: IN — не атаковані або атаковані лише OUT; OUT — атаковані IN; решта — UNDEC."""
    status = {a: None for a in args}
    att = defaultdict(set)
    for x, y in attacks:
        att[y].add(x)
    changed = True
    while changed:
        changed = False
        for a in args:
            if status[a] is not None:
                continue
            if all(status[b] == 'OUT' for b in att[a]):
                status[a] = 'IN'
                changed = True
            elif any(status[b] == 'IN' for b in att[a]):
                status[a] = 'OUT'
                changed = True
    return {a: (s or 'UNDEC') for a, s in status.items()}


def subject_supported_unknowns(unknown: list[dict], ret: list[dict], *, strict: bool, top: int = 5) -> tuple[list[dict], list[dict]]:
    """V27.0.1-hf5: «Що варто уточнити» з урахуванням ПРЕДМЕТА. Обставина лишається, лише якщо вона трапляється
    («так» в analysis_v27) хоча б в одному рішенні, знайденому пошуком за предметом позову / запиту. Інакше її
    «очікуване зменшення невизначеності» — артефакт згладжування наївного Байєса (у рішеннях кандидатних норм цієї
    обставини немає), і для розірвання шлюбу з'являлися ДТП, алкоголь чи хабар.
    strict=True (документ): без знайдених рішень — нічого не показувати; strict=False (чат): без знайдених рішень
    перелік не змінюється (поведінка до hf5). Повертає (показані, відсіяні)."""
    from jurimetrics_ai.legal27.jui_study import facts_of
    if not ret and not strict:
        return unknown[:top], []
    fy = [{k for k, v in facts_of(r).items() if v == 'так'} for r in ret]
    keep, drop = [], []
    for u in unknown:
        k = sum(1 for s in fy if u['fact'] in s)
        x = dict(u, subject_support=k, subject_n=len(ret))
        (keep if k > 0 else drop).append(x)
    return keep[:top], drop


def analyze(text: str, *, model: NormModel, analysis_by_id: dict, retrieved_ids: list[str], candidates: list[str] | None = None,
            top_h: int = 3, facts_override: tuple[dict, dict] | None = None, subject_strict: bool = False) -> dict:
    """retrieved_ids — doc_id рішень, знайдених пошуком (їхні норми / результати / обставини — з analysis_v27)."""
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal27.jui_study import facts_of, primary_norm
    qf = query_facts(text)
    if facts_override is not None:                       # стан діалогу (з виправленнями) замість повторного витягу з тексту
        qf = {'yes': dict(facts_override[0]), 'no': dict(facts_override[1]), 'all': qf['all'], 'from_dialogue_state': True}
    yes, no = set(qf['yes']), set(qf['no'])
    # опис користувача + нормовані назви встановлених онтологією обставин («керував автомобілем» → «Керування
    # транспортним засобом») — правила, не розуміння
    qpref = _pref(nn.stems_of(text)) | _pref([x for lbl in qf['yes'].values() for x in nn.stems_of(lbl)])
    denied_pref = _pref([x for lbl in qf['no'].values() for x in nn.stems_of(lbl)])
    ret = [analysis_by_id[d] for d in retrieved_ids if d in analysis_by_id]
    rnorms = Counter(primary_norm(r) for r in ret if primary_norm(r))
    cands = candidates or [n for n, _ in rnorms.most_common(6)] or list(model.norms)[:6]
    post = model.log_post(yes, no, cands)
    arts = articles()
    hyps, nodes, edges = [], [], []
    for n in list(post)[:top_h]:
        art = arts.get(n) or {}
        els = elements(art.get('part1', '')) if art else []
        cov = []
        for e in els:
            stt, hit = element_status(e, qpref, denied_pref)
            cov.append({'element': e['text'], 'status': stt, 'matched_stems': hit[:6],
                        'kind': RULE + ' (збіг основ слів з офіційним текстом; не юридичне тлумачення)'})
        same = [r for r in ret if primary_norm(r) == n]
        sup = [r for r in same if r.get('outcome_group') in CONVICT]
        con = [r for r in same if r.get('outcome_group') in AGAINST]

        def brief(r):
            fy = {k for k, v in facts_of(r).items() if v == 'так'}
            return {'doc_id': r['doc_id'], 'outcome': r.get('outcome_group'), 'shared_facts': sorted(fy & yes)[:6],
                    'source': f'ЄДРСР doc_id {r["doc_id"]} (повний текст підтвердженого походження)'}
        h = {'norm': n, 'title': art.get('title'), 'official_text_source': art.get('source'),
             'p_association': round(post[n], 4),
             'p_kind': STAT + f': наївний Байєс за встановленими обставинами, температура T={getattr(model, "T", 1.0)} (валідація)',
             'elements': cov, 'supporting_decisions': [brief(r) for r in sup[:5]], 'contrary_decisions': [brief(r) for r in con[:5]],
             'n_same_norm_retrieved': len(same), 'contradiction': bool(sup and con)}
        # граф аргументації
        A = f'H:{n}'
        args, atk = [A], []
        for i, c in enumerate(cov):
            if c['status'] == 'не встановлено':
                # «елемент не підтверджено» ↔ «опис неповний»: взаємна атака → обидва UNDEC (недостатньо даних, а не «ні»)
                a, u = f'missing:{n}:{i}', f'incomplete:{n}:{i}'
                args += [a, u]
                atk += [(a, A), (u, a), (a, u)]
            elif c['status'] == 'заперечено користувачем':
                a = f'denied:{n}:{i}'
                args.append(a)
                atk.append((a, A))
        for r in con[:3]:
            a = f'contrary:{r["doc_id"]}'
            args.append(a)
            atk.append((a, A))
            if sup:                                   # обвинувальні рішення з тією самою нормою атакують протилежний аргумент
                s = f'support:{sup[0]["doc_id"]}'
                if s not in args:
                    args.append(s)
                atk.append((s, a))
        st = grounded(args, atk)
        h['argumentation'] = {'status': st[A], 'arguments': len(args), 'attacks': len(atk),
                              'meaning': {'IN': 'гіпотеза не спростована наявними аргументами',
                                          'OUT': 'гіпотезу спростовано непереможеною атакою',
                                          'UNDEC': 'недостатньо даних: атаки (бракує елементів / протилежні рішення) не зняті'}[st[A]]}
        hyps.append(h)
        nodes.append({'id': A, 'kind': 'норма', 'label': f'{n} — {art.get("title") or ""}'})
        for c in cov:
            nodes.append({'id': f'E:{n}:{c["element"][:30]}', 'kind': 'елемент складу', 'label': c['element']})
            edges.append({'from': f'E:{n}:{c["element"][:30]}', 'to': A, 'rel': 'вимагає', 'status': c['status']})
        for r in sup[:5]:
            edges.append({'from': f'D:{r["doc_id"]}', 'to': A, 'rel': 'підтримує'})
        for r in con[:5]:
            edges.append({'from': f'D:{r["doc_id"]}', 'to': A, 'rel': 'суперечить'})
    for f, lbl in qf['yes'].items():
        nodes.append({'id': f'F:{f}', 'kind': 'факт (зі слів користувача)', 'label': lbl})
    unknown, unknown_dropped = subject_supported_unknowns(model.discriminative_unknowns(post, yes | no, top=60), ret,
                                                          strict=subject_strict)
    first = [r for r in ret]
    lim = {'population': 'рішення першої інстанції з повним текстом підтвердженого походження у локальному корпусі',
           'retrieved': len(ret), 'unknown_outcome_share_retrieved': round(sum(1 for r in first if r.get('outcome_group') in
                                                                              ('unknown', 'interim', None)) / max(1, len(first)), 3),
           'note': 'асоціації з корпусом рішень; не прогноз конкретної справи і не юридична консультація'}
    return {'facts': {'established_by_user': qf['yes'], 'denied_by_user': qf['no'], 'kind': RULE},
            'hypotheses': hyps, 'unknown_facts_to_clarify': unknown,
            'clarify_filter': {'basis': 'обставина трапляється хоча б в одному рішенні, знайденому за предметом',
                               'retrieved': len(ret), 'strict': subject_strict,
                               'excluded_without_subject_support': len(unknown_dropped)},
            'graph': {'nodes': nodes, 'edges': edges},
            'applicability': lim, 'model': {'kind': STAT, 'norms': len(model.norms), 'fitted_on_decisions': model.N}}
