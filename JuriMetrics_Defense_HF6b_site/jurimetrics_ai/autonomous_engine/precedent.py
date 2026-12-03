"""Компонент D — твердження про практику, кожне прив'язане до конкретної справи і першоджерела.

Інваріант: твердження без жодного цитування не існує (validate() його відкидає). Цитата —
це дослівний фрагмент тексту рішення з локальної бази, який перевіряється на наявність у тексті.
Посилання на першоджерело показується лише якщо воно є в даних (ніколи не вигадується).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .ontology import Ontology
from .profile import CaseProfile
from .text import clean_text, sentences


@dataclass
class Citation:
    case_id: int
    case_number: str
    doc_id: str
    court: str
    date: str
    url: str
    quote: str
    verification: str

    def ref(self) -> str:
        bits = [f'справа № {self.case_number}' if self.case_number else f'запис #{self.case_id}']
        if self.court:
            bits.append(self.court)
        if self.date:
            bits.append(self.date)
        if self.doc_id:
            bits.append(f'ID ЄДРСР {self.doc_id}')
        return ', '.join(bits)

    def to_dict(self) -> dict:
        return {'case_id': self.case_id, 'case_number': self.case_number, 'doc_id': self.doc_id, 'court': self.court,
                'date': self.date, 'url': self.url, 'quote': self.quote, 'verification': self.verification, 'ref': self.ref()}


@dataclass
class Claim:
    text: str
    kind: str                      # case_fact | court_reasoning | pattern | cited_precedent
    citations: list[Citation] = field(default_factory=list)
    caveat: str = ''

    def to_dict(self) -> dict:
        return {'text': self.text, 'kind': self.kind, 'citations': [c.to_dict() for c in self.citations], 'caveat': self.caveat}


def validate(claims: list[Claim], texts: dict[int, str]) -> list[Claim]:
    """Лишає лише твердження, де КОЖНА цитата дослівно є в тексті відповідного рішення."""
    good = []
    for cl in claims:
        if not cl.citations:
            continue
        ok = True
        for c in cl.citations:
            body = clean_text(texts.get(c.case_id, ''))
            if not c.quote or c.quote not in body:
                ok = False
                break
        if ok:
            good.append(cl)
    return good


class PrecedentIntelligence:
    def __init__(self, onto: Ontology | None = None):
        self.onto = onto or Ontology.default()

    @staticmethod
    def _citation(row: dict, quote: str) -> Citation:
        return Citation(int(row.get('id') or row.get('case_id') or 0), row.get('case_number', ''), row.get('doc_id') or '',
                        row.get('court', ''), row.get('decision_date', ''), row.get('source_url', ''), quote,
                        row.get('verification', 'unverified'))

    def _quote_for(self, text: str, snippet: str, prefer: tuple[str, ...] = ()) -> str:
        """Речення з тексту рішення, що містить фрагмент (дослівно)."""
        clean = clean_text(text)
        if not snippet:
            return ''
        cands = [s for s in sentences(clean) if snippet in s]
        if prefer:
            pref = [s for s in cands if any(p in s.casefold() for p in prefer)]
            cands = pref or cands
        if not cands:
            return snippet if snippet in clean else ''
        s = min(cands, key=len)
        return s if len(s) <= 420 else s[:400].rsplit(' ', 1)[0]

    def claims_for_case(self, row: dict, prof: CaseProfile, text: str, focus: set[str] | None = None) -> list[Claim]:
        out: list[Claim] = []
        o = prof.outcome_obj
        if o.evidence:
            q = self._quote_for(text, o.evidence)
            if q:
                out.append(Claim(f'Результат: {o.label.lower()}.', 'case_fact', [self._citation(row, q)]))
        sheet = None
        try:
            from .legal_facts import FACTS_VERSION, FactSheet
            if isinstance(prof.facts, dict) and prof.facts.get('v') == FACTS_VERSION:
                sheet = FactSheet.from_compact(prof.facts, self.onto)
        except Exception:  # noqa: BLE001
            sheet = None
        for cid, st in prof.concepts.items():
            if focus and cid not in focus:
                continue
            if st.get('source') != 'court' or self.onto.role(cid) not in ('evidence', 'procedure', 'argument'):
                continue
            if sheet is not None and self.onto.role(cid) == 'evidence':
                # v20.4: цитата — лише з твердження, яке справді зробив СУД (не зі слів сторони), і з точним станом доказу
                es = sheet.evidence_state(cid)
                court = [c for c in sheet.claims if c.context == 'court' and
                         (c.concept == cid or cid in self.onto.ancestors(c.concept))]
                if not court:
                    continue
                from .legal_facts import EVIDENCE_STATE_UK
                q = court[0].quote
                out.append(Claim(f'Суд установив щодо доказу «{self.onto.label(cid).lower()}»: {EVIDENCE_STATE_UK.get(es["state"], es["state"])}.',
                                 'court_reasoning', [self._citation(row, q)]))
                continue
            q = self._quote_for(text, st.get('snippet', ''), ('суд', 'встановлено', 'вбачається', 'досліджен'))
            if q:
                verb = 'наявність' if st['status'] == 'asserted' else 'відсутність / неналежність'
                out.append(Claim(f'Суд констатував {verb}: {self.onto.label(cid).lower()}.', 'court_reasoning', [self._citation(row, q)]))
        for a in prof.arguments:
            if a['court_response'] in ('accepted', 'rejected') and (not focus or a['concept'] in focus):
                q = self._quote_for(text, a.get('snippet', ''))
                if q:
                    resp = 'суд погодився' if a['court_response'] == 'accepted' else 'суд відхилив'
                    out.append(Claim(f'Довід захисту «{a["label"].lower()}» — {resp} (автоматична оцінка).', 'court_reasoning',
                                     [self._citation(row, q)], caveat='Реакцію суду визначено евристично — перевірте за текстом.'))
        for cited in prof.cited_cases[:5]:
            q = self._quote_for(text, cited)
            if q:
                out.append(Claim(f'Рішення посилається на практику Верховного Суду у справі № {cited}.', 'cited_precedent',
                                 [self._citation(row, q)],
                                 caveat='Зміст цитованої постанови ВС тут не відтворюється — відкрийте її в реєстрі.'))
        return out

    def pattern_claims(self, items: list[tuple[dict, CaseProfile, str]], concept: str, polarity: int) -> list[Claim]:
        """«У k з n порівнянних справ, де <поняття>, результат …» — з цитатами з кожної врахованої справи."""
        group = [(r, p, t) for r, p, t in items if p.concept_vector().get(concept) == polarity]
        if len(group) < 2:
            return []
        by_out: dict[str, list] = {}
        for r, p, t in group:
            by_out.setdefault(p.outcome_obj.stat_group, []).append((r, p, t))
        label = self.onto.label(concept).lower()
        state = 'є' if polarity == 1 else 'відсутнє'
        claims = []
        for group_code, members in sorted(by_out.items(), key=lambda kv: -len(kv[1])):
            cits = []
            for r, p, t in members:
                st = p.concepts.get(concept, {})
                q = self._quote_for(t, st.get('snippet', ''))
                if q:
                    cits.append(self._citation(r, q))
            if cits:
                from .outcomes import OUTCOME_LABELS
                claims.append(Claim(f'Серед знайдених справ, де «{label}» — {state}: {len(members)} з {len(group)} мають результат '
                                    f'«{OUTCOME_LABELS.get(group_code, group_code).lower()}».', 'pattern', cits,
                                    caveat=f'Описова частота на вибірці n={len(group)}; не є прогнозом і не доводить причинності.'))
        return claims
