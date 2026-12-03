"""Компонент C — порівняння справ за 12 критеріями.

Головне правило: різний результат НЕ є доказом непослідовності суду. Спершу перевіряється
порівнянність (норма, склад, ключові факти, докази, процедура, редакція закону, інстанція), і лише
для порівнянних справ різний результат позначається як «потребує експертної перевірки» — не як висновок.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from . import outcomes as oc
from .ontology import Ontology
from .ontology_data import NORM_CONCEPT_HINTS
from .profile import CaseProfile
from .text import content_stems, sentences
from .understanding import Understanding

CRITERIA = [
    ('facts', 'Фактичні обставини'), ('elements', 'Елементи складу правопорушення'), ('evidence', 'Наявність доказів'),
    ('admissibility', 'Допустимість доказів'), ('procedure', 'Процесуальні дії'), ('prosecution', 'Позиція обвинувачення / поліції'),
    ('defense', 'Позиція захисту'), ('norms', 'Застосовані норми'), ('edition', 'Редакція закону на дату'),
    ('reasoning', 'Мотивування суду'), ('decision', 'Остаточне рішення'), ('differences', 'Причини відмінностей'),
]
_ADMISSIBILITY = ('arg_inadmissible', 'pr_rights_explained', 'pr_protocol_defect', 'arg_instrument', 'pr_exam_instruction',
                  'arg_unlawful_stop')
_FAVOURABLE = ('closed', 'acquittal', 'released', 'returned')


@dataclass
class CaseView:
    """Справа для порівняння: профіль з бази або «ваша справа» з запиту."""
    key: str
    title: str
    profile: CaseProfile
    row: dict = field(default_factory=dict)
    is_query: bool = False

    @classmethod
    def from_row(cls, row: dict) -> 'CaseView':
        prof = row['profile'] if isinstance(row.get('profile'), CaseProfile) else CaseProfile.from_json(row.get('profile_json') or '{}')
        num = row.get('case_number') or f'ID {row.get("doc_id") or row.get("id")}'
        return cls(key=str(row.get('id')), title=f'№ {num}', profile=prof, row=row)

    @classmethod
    def from_understanding(cls, u: Understanding) -> 'CaseView':
        prof = CaseProfile()
        for it in u.case_items():
            if it.status in ('asserted', 'negated'):
                prof.concepts[it.concept] = {'concept': it.concept, 'status': it.status, 'polarity': it.polarity,
                                             'source': 'party' if it.attribution == 'party' else 'fact', 'count': 1,
                                             'snippet': it.text, 'party_status': '', 'court_status': '', 'section': 'facts'}
        prof.norms = [n.to_dict() for n in u.norms]
        prof.primary_norm = u.primary_norm.to_dict() if u.primary_norm else None
        prof.fact_text = u.fact_text
        prof.event_dates = list(u.event_dates)
        prof.outcome = oc.Outcome().to_dict()
        claims = list(getattr(u, 'claims', None) or [])
        return cls(key='query', title='Ваша справа (з опису)', profile=prof, is_query=True, row={'_claims': claims})


@dataclass
class Criterion:
    key: str
    title: str
    a: str
    b: str
    verdict: str          # same | partial | different | unknown
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {'key': self.key, 'title': self.title, 'a': self.a, 'b': self.b, 'verdict': self.verdict, 'details': self.details}


@dataclass
class Comparison:
    a: CaseView
    b: CaseView
    criteria: list[Criterion]
    similarity: float
    level: str
    comparability: str     # порівнянні | частково порівнянні | непорівнянні
    shared_facts: list[str]
    different_facts: list[str]
    shared_evidence: list[str]
    different_evidence: list[str]
    procedural_differences: list[str]
    reasoning_difference: list[str]
    outcome_difference: str
    possible_reasons: list[str]
    caveats: list[str]
    evidence_handling: list = field(default_factory=list)   # v20.4: стан кожного доказу в обох справах (структуровано)
    contradiction: dict = field(default_factory=dict)       # v20.4: чи можна говорити про суперечність (зазвичай — ні)

    def to_dict(self) -> dict:
        return {'a': self.a.title, 'b': self.b.title, 'a_key': self.a.key, 'b_key': self.b.key,
                'criteria': [c.to_dict() for c in self.criteria], 'similarity': round(self.similarity, 3), 'level': self.level,
                'comparability': self.comparability, 'shared_facts': self.shared_facts, 'different_facts': self.different_facts,
                'shared_evidence': self.shared_evidence, 'different_evidence': self.different_evidence,
                'procedural_differences': self.procedural_differences, 'reasoning_difference': self.reasoning_difference,
                'outcome_difference': self.outcome_difference, 'possible_reasons': self.possible_reasons, 'caveats': self.caveats,
                'evidence_handling': self.evidence_handling, 'contradiction': self.contradiction}


def _st(prof: CaseProfile, cid: str) -> str:
    st = prof.concepts.get(cid)
    return st['status'] if st else 'unknown'


def _claimed(prof: CaseProfile, cid: str) -> bool:
    """Статус відомий лише зі слів сторони (суд його не встановлював)."""
    st = prof.concepts.get(cid)
    return bool(st and st.get('source') == 'party' and not st.get('court_status'))


def _fmt(status: str) -> str:
    return {'asserted': 'є', 'negated': 'відсутнє / заперечено', 'unknown': 'не згадано'}.get(status, status)


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class CaseComparator:
    def __init__(self, onto: Ontology | None = None, law_lookup: Callable[[str, str, str], list] | None = None):
        """law_lookup(code, article, date_iso) → список редакцій [(назва, діє_з, діє_до, джерело)] (за наявності)."""
        self.onto = onto or Ontology.default()
        self.law_lookup = law_lookup

    def compare(self, a: CaseView, b: CaseView) -> Comparison:
        pa, pb = a.profile, b.profile
        onto = self.onto
        crit: list[Criterion] = []
        roles = {cid: onto.role(cid) for cid in set(pa.concepts) | set(pb.concepts)}

        def split(role: str):
            same, diff, unk = [], [], []
            for cid in sorted(c for c, r in roles.items() if r == role):
                sa, sb = _st(pa, cid), _st(pb, cid)
                ca, cb = _claimed(pa, cid), _claimed(pb, cid)
                label = onto.label(cid) + (' [зі слів сторони]' if ca or cb else '')
                if sa == 'unknown' or sb == 'unknown':
                    unk.append(f'{label}: {_fmt(sa)} / {_fmt(sb)}')
                elif sa == sb:
                    same.append(f'{label} ({_fmt(sa)})')
                else:
                    diff.append(f'{label}: {_fmt(sa)} / {_fmt(sb)}')
            # протилежні поняття (відмова ↔ огляд пройдено)
            for cid in [c for c, r in roles.items() if r == role]:
                if _st(pa, cid) == 'asserted':
                    for o in onto.get(cid).opposes if onto.get(cid) else []:
                        if _st(pb, o) == 'asserted':
                            diff.append(f'{onto.label(cid)} / {onto.label(o)}')
            return same, diff, unk

        # 1. факти
        f_same, f_diff, f_unk = split('fact')
        ta = Counter(content_stems(pa.fact_text[:30000]))
        tb = Counter(content_stems(pb.fact_text[:30000]))
        text_sim = _cos(ta, tb)
        crit.append(Criterion('facts', 'Фактичні обставини', '; '.join(f_same + [x.split(':')[0] for x in f_diff])[:300] or '—', '',
                              'different' if f_diff else ('same' if f_same else 'unknown'),
                              (['Спільне: ' + '; '.join(f_same)] if f_same else []) + (['Відмінне: ' + '; '.join(f_diff)] if f_diff else [])
                              + (['Невідомо в одній зі справ: ' + '; '.join(f_unk)] if f_unk else []) + [f'Текстова близькість фактів: {text_sim:.2f}']))
        crit[-1].a, crit[-1].b = self._concept_list(pa, 'fact'), self._concept_list(pb, 'fact')
        # 2. склад
        na, nb = pa.primary_norm or {}, pb.primary_norm or {}
        key = (na.get('code') or nb.get('code') or '', na.get('article') or nb.get('article') or '')
        elements = NORM_CONCEPT_HINTS.get(key, [])
        el_rows = [f'{onto.label(c)}: {_fmt(_st(pa, c))} / {_fmt(_st(pb, c))}' for c in elements]
        el_diff = [c for c in elements if _st(pa, c) != _st(pb, c) and 'unknown' not in (_st(pa, c), _st(pb, c))]
        crit.append(Criterion('elements', 'Елементи складу правопорушення', self._norm_label(na), self._norm_label(nb),
                              'unknown' if not elements else ('different' if el_diff or na.get('article') != nb.get('article') else 'same'),
                              el_rows or ['Ключові елементи для цієї норми не описані в онтології — порівняно лише норму.']))
        # 3. докази — v20.4: структуровані стани (є / відсутній / не згадано / суд дослідив / відхилив / не дослідив /
        # інформація про дослідження відсутня), а не збіг слів
        sa_, sb_ = self._sheet(a), self._sheet(b)
        if sa_ is not None and sb_ is not None:
            e_same, e_diff, e_unk, handling_rows = self._evidence_structured(sa_, sb_)
        else:
            e_same, e_diff, e_unk = split('evidence')
            handling_rows = []
        crit.append(Criterion('evidence', 'Наявність доказів', self._concept_list(pa, 'evidence'), self._concept_list(pb, 'evidence'),
                              'different' if e_diff else ('same' if e_same else 'unknown'),
                              (['Спільне: ' + '; '.join(e_same)] if e_same else []) + (['Відмінне: ' + '; '.join(e_diff)] if e_diff else [])
                              + (['Невідомо в одній зі справ: ' + '; '.join(e_unk)] if e_unk else [])))
        # 4. допустимість
        adm_a = self._list_status(pa, _ADMISSIBILITY)
        adm_b = self._list_status(pb, _ADMISSIBILITY)
        if sa_ is not None and sb_ is not None:
            ra_ = '; '.join(f'{self.onto.label(r["concept"])} — {r["a_label"]}' for r in handling_rows if r['a_state'] == 'rejected')
            rb_ = '; '.join(f'{self.onto.label(r["concept"])} — {r["b_label"]}' for r in handling_rows if r['b_state'] == 'rejected')
            adm_a = '; '.join(x for x in (adm_a, ra_) if x)
            adm_b = '; '.join(x for x in (adm_b, rb_) if x)
        crit.append(Criterion('admissibility', 'Допустимість доказів', adm_a or 'питання не порушувалося', adm_b or 'питання не порушувалося',
                              'same' if adm_a == adm_b else ('unknown' if not adm_a or not adm_b else 'different')))
        # 5. процедура
        p_same, p_diff, p_unk = split('procedure')
        crit.append(Criterion('procedure', 'Процесуальні дії', self._concept_list(pa, 'procedure'), self._concept_list(pb, 'procedure'),
                              'different' if p_diff else ('same' if p_same else 'unknown'),
                              (['Відмінне: ' + '; '.join(p_diff)] if p_diff else []) + (['Невідомо: ' + '; '.join(p_unk)] if p_unk else [])))
        # 6–7. позиції сторін
        crit.append(Criterion('prosecution', 'Позиція обвинувачення / поліції', self._prosecution(a), self._prosecution(b), 'unknown'))
        crit.append(Criterion('defense', 'Позиція захисту', self._defense(pa), self._defense(pb),
                              'same' if self._defense(pa) == self._defense(pb) else 'different'))
        # 8. норми
        crit.append(Criterion('norms', 'Застосовані норми', self._norms(pa), self._norms(pb),
                              'same' if (na.get('article'), na.get('part')) == (nb.get('article'), nb.get('part')) and na.get('article')
                              else ('partial' if na.get('article') == nb.get('article') and na.get('article') else 'different')))
        # 9. редакція
        ed_a, ed_b, ed_verdict, ed_details = self._editions(pa, pb, key)
        crit.append(Criterion('edition', 'Редакція закону на дату', ed_a, ed_b, ed_verdict, ed_details))
        # 10. мотивування
        ra, rb = self._reasoning(pa), self._reasoning(pb)
        crit.append(Criterion('reasoning', 'Мотивування суду', ra, rb, 'unknown' if not pa.reasoning_text or not pb.reasoning_text else
                              ('same' if ra == rb else 'different')))
        # 11. рішення
        oa, ob = pa.outcome_obj, pb.outcome_obj
        crit.append(Criterion('decision', 'Остаточне рішення', oa.label if not a.is_query else 'ще не ухвалено',
                              ob.label if not b.is_query else 'ще не ухвалено',
                              'unknown' if a.is_query or b.is_query or 'unknown' in (oa.code, ob.code) else
                              ('same' if oa.stat_group == ob.stat_group else 'different'),
                              ([f'Покарання: {", ".join(oa.penalties)}'] if oa.penalties else []) + ([f'Покарання (Б): {", ".join(ob.penalties)}'] if ob.penalties else [])))
        # порівнянність і схожість
        concept_agree = len(f_same) + len(e_same) + len(p_same)
        concept_diff = len(f_diff) + len(e_diff) + len(p_diff)
        concept_sim = concept_agree / (concept_agree + concept_diff) if (concept_agree + concept_diff) else 0.5
        norm_sim = 1.0 if (na.get('article') and na.get('article') == nb.get('article')) else (0.5 if not na.get('article') or not nb.get('article') else 0.0)
        similarity = 0.5 * concept_sim + 0.3 * text_sim + 0.2 * norm_sim
        reasons_incomp = []
        if na.get('article') and nb.get('article') and na.get('article') != nb.get('article'):
            reasons_incomp.append('різні основні норми')
        if el_diff:
            reasons_incomp.append('відрізняються ключові елементи складу: ' + ', '.join(onto.label(c).lower() for c in el_diff))
        if pa.proceeding and pb.proceeding and 'unknown' not in (pa.proceeding, pb.proceeding) and pa.proceeding != pb.proceeding:
            reasons_incomp.append('різні види провадження')
        if reasons_incomp:
            comparability = 'непорівнянні'
        elif e_diff or p_diff or (na.get('part') and nb.get('part') and na.get('part') != nb.get('part')) or ed_verdict == 'different':
            comparability = 'частково порівнянні'
        else:
            comparability = 'порівнянні'
        level = 'висока' if similarity >= 0.75 else ('середня' if similarity >= 0.5 else 'низька')
        # 12. причини відмінностей
        possible = []
        outcome_diff = ''
        caveats = ['Порівняння автоматичне: статуси фактів і доказів визначено з тексту за прозорими правилами; перевірте їх за першоджерелом.']
        if a.is_query or b.is_query:
            outcome_diff = 'Ваша справа ще не має результату — порівнюються лише обставини, докази й процедура.'
        elif oa.stat_group != ob.stat_group and 'unknown' not in (oa.code, ob.code):
            outcome_diff = f'Різні результати: «{oa.label}» / «{ob.label}».'
            if e_diff:
                possible.append('різний набір доказів: ' + '; '.join(e_diff[:4]))
            if p_diff:
                possible.append('різні процесуальні обставини: ' + '; '.join(p_diff[:4]))
            if adm_a != adm_b and (adm_a or adm_b):
                possible.append('по-різному вирішено питання допустимості доказів')
            if ra != rb:
                possible.append('різні мотиви суду (див. критерій «Мотивування»)')
            if (na.get('part') or '') != (nb.get('part') or ''):
                possible.append('різні частини статті')
            if pa.instance != pb.instance and pa.instance and pb.instance:
                possible.append('різні інстанції')
            if ed_verdict == 'different':
                possible.append('різні редакції закону на дату події')
            if oa.ground and oa.ground == 'limitation' or ob.ground == 'limitation':
                possible.append('закриття через строки (ст. 38 КУпАП) не пов’язане з оцінкою доказів')
            if comparability == 'непорівнянні':
                possible.insert(0, 'справи юридично непорівнянні: ' + '; '.join(reasons_incomp))
            if not possible:
                possible.append('Автоматично помітних відмінностей у фактах, доказах і процедурі не знайдено. Це НЕ доводить '
                                'непослідовність практики — потрібна експертна перевірка повних текстів.')
                caveats.append('Висновок про непослідовність судової практики не робиться лише на підставі різних результатів.')
        elif not (a.is_query or b.is_query):
            outcome_diff = 'Результати однакові.' if oa.code != 'unknown' else 'Результат однієї зі справ не визначено.'
        contradiction = self._contradiction(a, b, oa, ob, comparability, f_diff, e_diff, p_diff, f_unk, e_unk, el_rows, elements,
                                            na, nb, handling_rows)
        if contradiction.get('status') == 'not_established' and outcome_diff.startswith('Різні результати'):
            caveats.append('Не стверджується, що рішення суперечать одне одному: ' + '; '.join(contradiction['reasons'][:4]) + '.')
        crit.append(Criterion('differences', 'Причини відмінностей', '', '', 'unknown' if not possible else 'different', possible))
        return Comparison(a, b, crit, similarity, level, comparability, f_same, f_diff, e_same, e_diff, p_diff,
                          [] if ra == rb else [f'А: {ra}', f'Б: {rb}'], outcome_diff, possible, caveats, handling_rows,
                          contradiction)

    # --- v20.4: структуровані факти ------------------------------------------------------------------
    def _sheet(self, v: CaseView):
        from .legal_facts import FACTS_VERSION, FactSheet, LegalClaim
        if v.is_query:
            claims = [LegalClaim(**{k: x for k, x in c.items() if k in LegalClaim.__dataclass_fields__})
                      for c in (v.row.get('_claims') or [])]
            return FactSheet(claims, self.onto, kind='prompt') if claims else None
        data = getattr(v.profile, 'facts', None)
        if isinstance(data, dict) and data.get('v') == FACTS_VERSION:
            return FactSheet.from_compact(data, self.onto)
        return None

    def _evidence_structured(self, sa_, sb_):
        """Порівняння доказів за станом, а не за словами. «Однаково» — лише коли обидва стани ВІДОМІ й збігаються."""
        from .legal_facts import EVIDENCE_STATE_UK
        concepts = []
        for c in sa_.evidence_concepts() + sb_.evidence_concepts():
            if c not in concepts:
                concepts.append(c)
        rows, same, diff, unk = [], [], [], []
        handled = {'examined', 'rejected', 'not_examined'}
        for cid in concepts:
            ea, eb = sa_.evidence_state(cid, allow_party=True), sb_.evidence_state(cid, allow_party=True)
            label = self.onto.label(cid)
            xa, xb = ea['existence'], eb['existence']
            if 'UNKNOWN' in (xa, xb):
                verdict = 'unknown'                 # «не згадано» / «лише згадка» ≠ «однаково» і ≠ «відмінно»
            elif xa != xb:
                verdict = 'different'               # є / відсутній
            elif xa == 'FALSE':
                verdict = 'same'                    # відсутній в обох
            elif ea['state'] in handled and eb['state'] in handled:
                verdict = 'same' if ea['state'] == eb['state'] else 'different'
            else:
                verdict = 'partial'                 # є в обох, але як суд поводився з доказом — невідомо хоча б в одній
            pa_ = ' [зі слів сторони]' if ea.get('party_only') else ''
            pb_ = ' [зі слів сторони]' if eb.get('party_only') else ''
            row = {'concept': cid, 'label': label, 'a_state': ea['state'], 'b_state': eb['state'],
                   'a_label': EVIDENCE_STATE_UK.get(ea['state'], ea['state']) + pa_,
                   'b_label': EVIDENCE_STATE_UK.get(eb['state'], eb['state']) + pb_,
                   'a_handling': ea['handling'], 'b_handling': eb['handling'], 'verdict': verdict,
                   'party': bool(pa_ or pb_),
                   'a_quote': (ea['claims'][0]['quote'] if ea['claims'] else '')[:200],
                   'b_quote': (eb['claims'][0]['quote'] if eb['claims'] else '')[:200]}
            rows.append(row)
            text = f'{label}{" [зі слів сторони]" if row["party"] else ""}: {row["a_label"]} / {row["b_label"]}'
            if verdict == 'same':
                same.append(f'{label} ({row["a_label"]})')
            elif verdict == 'different':
                diff.append(text)
            elif verdict == 'partial':
                same.append(f'{label} (є в обох; поводження суду з доказом відоме не в обох справах)')
                unk.append(f'{label}: {row["a_label"]} / {row["b_label"]}')
            else:
                unk.append(text)
        return same, diff, unk, rows

    def _contradiction(self, a, b, oa, ob, comparability, f_diff, e_diff, p_diff, f_unk, e_unk, el_rows, elements, na, nb,
                       handling_rows) -> dict:
        """Суперечність можна припускати ЛИШЕ для порівнянних справ з однаковими відомими істотними обставинами."""
        if a.is_query or b.is_query:
            return {'status': 'not_applicable', 'reasons': ['одна зі справ — ваш опис без рішення суду'],
                    'label': 'Питання суперечності не постає: одна зі справ — ваш опис без рішення суду.'}
        if 'unknown' in (oa.code, ob.code) or oa.stat_group == ob.stat_group:
            return {'status': 'not_applicable', 'reasons': ['результати однакові або один із них не визначено'],
                    'label': 'Питання суперечності не постає: результати однакові або один із них не визначено.'}
        reasons = []
        if comparability != 'порівнянні':
            reasons.append(f'справи {comparability}')
        if f_diff:
            reasons.append('різні фактичні обставини: ' + '; '.join(f_diff[:3]))
        if e_diff:
            reasons.append('різний стан доказів: ' + '; '.join(e_diff[:3]))
        if p_diff:
            reasons.append('різні процесуальні обставини: ' + '; '.join(p_diff[:3]))
        unknown_key = [c for c in elements if 'unknown' in (_st(a.profile, c), _st(b.profile, c))]
        if unknown_key:
            reasons.append('невідомі ключові елементи складу: ' + ', '.join(self.onto.label(c).lower() for c in unknown_key))
        if any(r['verdict'] in ('unknown', 'partial') for r in handling_rows):
            reasons.append('не встановлено, як суд поводився з доказами: ' + ', '.join(
                r['label'].lower() for r in handling_rows if r['verdict'] in ('unknown', 'partial')))
        if (na.get('part') or '') != (nb.get('part') or ''):
            reasons.append('різні або невідомі частини статті')
        if a.profile.instance != b.profile.instance:
            reasons.append('різні інстанції')
        if f_unk or e_unk:
            reasons.append('частину обставин в одній зі справ не згадано (невідомо ≠ однаково)')
        if reasons:
            return {'status': 'not_established', 'reasons': reasons,
                    'label': 'Суперечність НЕ встановлено: істотні фактичні й процесуальні відмінності не виключено.'}
        return {'status': 'possible', 'reasons': ['справи порівнянні, відомі істотні обставини збігаються, результати різні'],
                'label': 'Можлива розбіжність практики — кандидат для експертної перевірки повних текстів (НЕ висновок).'}

    # --- допоміжне ------------------------------------------------------------------------------------
    def _concept_list(self, prof: CaseProfile, role: str) -> str:
        items = [f'{self.onto.label(c)} — {_fmt(st["status"])}' for c, st in prof.concepts.items()
                 if self.onto.role(c) == role and not st.get('subsumed_by')]
        return '; '.join(items[:10]) or 'не згадано'

    def _list_status(self, prof: CaseProfile, cids) -> str:
        return '; '.join(f'{self.onto.label(c)} — {_fmt(prof.concepts[c]["status"])}' for c in cids if c in prof.concepts)

    @staticmethod
    def _norm_label(n: dict) -> str:
        if not n or not n.get('article'):
            return 'норму не визначено'
        return (f'ч. {n["part"]} ' if n.get('part') else '') + f'ст. {n["article"]} {n.get("code") or ""}'.strip()

    def _norms(self, prof: CaseProfile) -> str:
        seen = [self._norm_label(prof.primary_norm)] if prof.primary_norm and prof.primary_norm.get('article') else []
        from .norms import norm_kind
        ordered = sorted(prof.norms[:20], key=lambda n: norm_kind(n.get('code', ''), n.get('article', '')) == 'procedural')
        for n in ordered:
            lab = self._norm_label(n)
            if lab not in seen:
                seen.append(lab)
        return ', '.join(seen) or 'не визначено'

    def _defense(self, prof: CaseProfile) -> str:
        if not prof.arguments:
            return 'доводів захисту в тексті не виявлено'
        resp = {'accepted': 'суд погодився', 'rejected': 'суд відхилив', 'unclear': 'реакція суду не визначена'}
        return '; '.join(f'{a["label"]} ({"стверджувалось" if a["claimed"] == "asserted" else "відсутність"}; {resp[a["court_response"]]})'
                         for a in prof.arguments[:6])

    def _prosecution(self, v: CaseView) -> str:
        if v.is_query:
            return 'з опису користувача'
        sents = [s for s in sentences(v.profile.fact_text[:6000]) if re.search(r'протокол|поліцейськ|прокурор|обвинувач|інспектор', s, re.I)]
        return (sents[0][:260] + ('…' if len(sents[0]) > 260 else '')) if sents else 'не виявлено в тексті'

    def _reasoning(self, prof: CaseProfile) -> str:
        if not prof.reasoning_text:
            return 'мотивувальну частину не виявлено'
        relied = [self.onto.label(c).lower() for c, st in prof.concepts.items()
                  if st.get('source') == 'court' and self.onto.role(c) == 'evidence' and st['status'] == 'asserted']
        rejected = [self.onto.label(c).lower() for c, st in prof.concepts.items()
                    if st.get('source') == 'court' and self.onto.role(c) == 'evidence' and st['status'] == 'negated']
        parts = []
        if relied:
            parts.append('суд спирався на: ' + ', '.join(relied[:5]))
        if rejected:
            parts.append('суд констатував відсутність / неналежність: ' + ', '.join(rejected[:5]))
        acc = [a['label'].lower() for a in prof.arguments if a['court_response'] == 'accepted']
        rej = [a['label'].lower() for a in prof.arguments if a['court_response'] == 'rejected']
        if acc:
            parts.append('прийняті доводи: ' + ', '.join(acc[:4]))
        if rej:
            parts.append('відхилені доводи: ' + ', '.join(rej[:4]))
        return '; '.join(parts) or 'ключових мотивів автоматично не виділено'

    def _editions(self, pa: CaseProfile, pb: CaseProfile, key: tuple[str, str]):
        da = (pa.event_dates or [pa.decision_date or ''])[0]
        db = (pb.event_dates or [pb.decision_date or ''])[0]
        a_txt = f'дата події/рішення: {da or "невідома"}'
        b_txt = f'дата події/рішення: {db or "невідома"}'
        if not self.law_lookup or not key[1]:
            return a_txt, b_txt, 'unknown', ['Редакції норми не завантажено — додайте їх у вкладці «Дані» (редакції закону), щоб '
                                              'перевірити, яка редакція діяла на дату події.']
        ea = self.law_lookup(key[0], key[1], da) if da else []
        eb = self.law_lookup(key[0], key[1], db) if db else []
        la = ea[0][0] if ea else 'редакцію не знайдено'
        lb = eb[0][0] if eb else 'редакцію не знайдено'
        verdict = 'unknown' if not ea or not eb else ('same' if la == lb else 'different')
        return f'{a_txt}; {la}', f'{b_txt}; {lb}', verdict, []


def arguments_effect(hits_profiles: list[tuple[str, CaseProfile]], onto: Ontology | None = None) -> list[dict]:
    """Описово: які доводи захисту суди приймали/відхиляли у знайдених справах (з номерами справ, без прогнозу)."""
    onto = onto or Ontology.default()
    table: dict[str, dict] = {}
    for title, prof in hits_profiles:
        o = prof.outcome_obj
        unknown = o.stat_group == 'unknown' or o.code == 'unknown'
        fav = o.stat_group in _FAVOURABLE or o.code == 'overturned'
        for a in prof.arguments:
            row = table.setdefault(a['concept'], {'concept': a['concept'], 'label': a['label'], 'accepted': [], 'rejected': [],
                                                  'unclear': [], 'favourable_outcome': [], 'unfavourable_outcome': [],
                                                  'unknown_outcome': []})
            row[a['court_response']].append(title)
            # v20.5: невизначений результат — окремо (раніше рахувався як несприятливий)
            row['unknown_outcome' if unknown else ('favourable_outcome' if fav else 'unfavourable_outcome')].append(title)
    out = sorted(table.values(), key=lambda r: (-len(r['accepted']), -len(r['favourable_outcome']), r['label']))
    return out
