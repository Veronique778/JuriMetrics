"""Компонент B — гібридний юридичний пошук з поясненням кожного збігу.

Канали (кожен показується користувачу окремо):
  lexical   — BM25 за власним інвертованим індексом (лише фактична частина рішень)
  semantic  — власна модель Random Indexing (якщо навчена на вашому корпусі)
  concepts  — збіг юридичних понять З УРАХУВАННЯМ статусу (є / відсутнє); невідоме не штрафується
  norm      — сумісність норми (стаття, частина)
  ranker    — навчена модель JM-PairNet, лише якщо пройшла перевірку готовності
Результат справи НІКОЛИ не входить у жоден канал схожості: він лише фільтр (якщо користувач просив).
Юридично несумісні справи відфільтровуються з поясненням причини (їх можна переглянути окремо).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .corpus import Corpus
from .norms import NormRef
from .ontology import Ontology
from .ontology_data import NORM_CONCEPT_HINTS
from .profile import CaseProfile
from .text import content_stems
from .understanding import Understanding

WEIGHTS = {'lexical': 0.30, 'semantic': 0.20, 'concepts': 0.40, 'norm': 0.10}
WEIGHTS_NO_SEM = {'lexical': 0.40, 'semantic': 0.0, 'concepts': 0.50, 'norm': 0.10}
RANKER_SHARE = 0.30
EXHAUSTIVE_LIMIT = 4000


@dataclass
class Hit:
    case_id: int
    score: float
    channels: dict
    row: dict
    profile: CaseProfile
    agree: list[dict] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    unknown: list[dict] = field(default_factory=list)
    norm_status: str = ''
    compatible: bool = True
    incompatibility: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)
    rank: int = 0
    factors: dict = field(default_factory=dict)       # v20.3: складники схожості (0–1, не ймовірність)
    extraction: dict = field(default_factory=dict)    # v20.3: надійність автоматичного розбору справи (окремо від схожості)

    @property
    def title(self) -> str:
        r = self.row
        num = r.get('case_number') or f'ID {r.get("doc_id") or self.case_id}'
        return f'Справа № {num}' + (f' — {r.get("court")}' if r.get('court') else '') + (f', {r.get("decision_date")}' if r.get('decision_date') else '')

    def to_dict(self) -> dict:
        r = {k: v for k, v in self.row.items() if k not in ('profile', 'text', '_text')}
        return {'case_id': self.case_id, 'score': round(self.score, 4), 'channels': {k: round(v, 4) for k, v in self.channels.items()},
                'row': r, 'agree': self.agree, 'conflicts': self.conflicts, 'unknown': self.unknown,
                'norm_status': self.norm_status, 'compatible': self.compatible, 'incompatibility': self.incompatibility,
                'terms': self.terms, 'explanation': self.explanation, 'rank': self.rank, 'title': self.title,
                'outcome': self.profile.outcome, 'primary_norm': self.profile.primary_norm, 'factors': self.factors,
                'extraction': self.extraction}


@dataclass
class SearchResult:
    hits: list[Hit]
    excluded: list[Hit]
    filtered_out: dict
    candidates: int
    corpus_size: int
    corpus_label: str
    semantic_used: bool
    ranker_used: str
    notes: list[str]
    query_terms: list[str]

    def to_dict(self) -> dict:
        return {'hits': [h.to_dict() for h in self.hits], 'excluded': [h.to_dict() for h in self.excluded[:50]],
                'filtered_out': self.filtered_out, 'candidates': self.candidates, 'corpus_size': self.corpus_size,
                'corpus_label': self.corpus_label, 'semantic_used': self.semantic_used, 'ranker_used': self.ranker_used,
                'notes': self.notes, 'query_terms': self.query_terms}


_NORM_STATUS_UK = {
    'same_part': 'та сама стаття і частина', 'part_unknown': 'та сама стаття (частину в справі не визначено)',
    'other_part': 'та сама стаття, ІНША частина', 'other_article': 'інша стаття', 'no_query_norm': 'норму у запиті не задано',
    'case_norm_unknown': 'норму справи не визначено', 'other_code': 'та сама стаття, ІНШИЙ кодекс',
    'code_unknown': 'та сама стаття (кодекс у справі не визначено)',
}


def strict_requirements(u: Understanding) -> dict[str, int]:
    """Жорсткі критерії «лише ті, де …»: поняття → потрібна полярність (+1 є / −1 відсутнє)."""
    return {i.concept: (1 if i.status == 'asserted' else -1) for i in u.items if getattr(i, 'strict', False)
            and i.status in ('asserted', 'negated')}


def strict_check(onto: Ontology, required: dict[str, int], doc: dict[str, int]) -> str:
    """'ok' | 'conflict' | 'unknown'. Ознака справи шукається точно або через батьківське/дочірнє поняття."""
    verdict = 'ok'
    for cid, pol in required.items():
        have = doc.get(cid)
        if have is None:
            related = [doc[d] for d in doc if cid in onto.ancestors(d) or d in onto.ancestors(cid)]
            if related:
                have = 1 if 1 in related else -1
        if have is None:
            verdict = 'unknown'
        elif have != pol:
            return 'conflict'
    return verdict


def extraction_reliability(row: dict, prof: CaseProfile) -> dict:
    """Наскільки можна покладатися на автоматичне витягування даних зі справи (окремо від оцінки схожості)."""
    reasons, points = [], 0
    o = prof.outcome_obj
    if o.confidence == 'high':
        points += 2
    elif o.confidence == 'medium':
        points += 1
    else:
        reasons.append('результат визначено з низькою впевненістю')
    pn = prof.primary_norm or {}
    if pn.get('article') and pn.get('code') and pn.get('explicit', True) is not False:
        points += 1
    else:
        reasons.append('норму або кодекс визначено неповно / автоматично')
    if prof.sections_found:
        points += 1
    else:
        reasons.append('структуру рішення (резолютивну частину) не розпізнано')
    if int(row.get('text_len') or 0) < 600:
        reasons.append('немає повного тексту')
        points = min(points, 1)
    level = 'висока' if points >= 4 else ('середня' if points >= 2 else 'низька')
    return {'level': level, 'reasons': reasons}


def _surface_map(text: str) -> dict[str, str]:
    from .text import tokenize, stem, STOPWORDS
    out: dict[str, str] = {}
    for t in tokenize(text):
        if len(t.norm) >= 3 and t.norm not in STOPWORDS and t.norm[0].isalpha():
            out.setdefault(stem(t.norm), t.text.lower())
    return out


class HybridSearch:
    def __init__(self, onto: Ontology | None = None, ranker: Callable | None = None, ranker_name: str = ''):
        self.onto = onto or Ontology.default()
        self.ranker = ranker
        self.ranker_name = ranker_name

    # --- головний метод -------------------------------------------------------------------------
    def search(self, u: Understanding, corpus: Corpus, *, limit: int = 20, include_incompatible: bool = False,
               apply_outcome_filter: bool = True, term_rewrite: dict | None = None,
               explain_top: int | None = None, strict_override: bool = False) -> SearchResult:
        """strict_override=True (v20.4): обов'язкові умови вже перевірено доказово (query_logic) — корпус обмежено
        підтвердженими рішеннями, тож старий фільтр «лише ті, де …» за індексом понять не застосовується вдруге."""
        notes: list[str] = []
        size = corpus.size()
        terms = content_stems(' '.join(x for x in (u.fact_text, u.criteria_text) if x)) or content_stems(u.prompt)
        if term_rewrite:
            # v20.2: стійкість до описок — невідома основа замінюється найближчою відомою основою корпусу
            terms = [term_rewrite.get(t, t) for t in terms]
        q_concepts = self._query_concepts(u)
        norm = u.primary_norm
        # 1) фільтри метаданих (жорсткі, явно задані користувачем)
        kw = {}
        if norm and norm.article:
            kw['article'] = norm.article
            if norm.code:
                kw['code'] = norm.code
            if norm.part:
                kw['part'] = norm.part
        if u.period:
            kw['date_from'] = u.period.date_from.isoformat() if u.period.date_from else ''
            kw['date_to'] = u.period.date_to.isoformat() if u.period.date_to else ''
        if u.instances:
            kw['instances'] = u.instances
        if u.verified_only:
            kw['verified_only'] = True
        filtered_ids = corpus.filter_ids(**kw) if kw else None
        filtered_out = {}
        if filtered_ids is not None:
            filtered_out['metadata'] = size - len(filtered_ids)
        allowed = set(filtered_ids) if filtered_ids is not None else None
        # 2) кандидати
        lex, used_idf = corpus.bm25(terms, restrict=allowed)
        if allowed is not None and len(allowed) <= EXHAUSTIVE_LIMIT:
            cand = set(allowed)
        elif allowed is None and size <= EXHAUSTIVE_LIMIT:
            cand = set(corpus.filter_ids())
        else:
            cand = set(sorted(lex, key=lex.get, reverse=True)[:1500])
            strong = sorted(q_concepts.items(), key=lambda kv: -kv[1][1])[:3]
            for cid, (pol, w) in strong:
                if w >= 0.8:
                    extra = corpus.concept_candidates(cid, pol, 2000)
                    cand.update(extra if allowed is None else [i for i in extra if i in allowed])
        if not cand:
            notes.append('За заданими фільтрами в корпусі немає жодної справи.')
            return SearchResult([], [], filtered_out, 0, size, corpus.label, False, '', notes, list(used_idf))
        cand_list = sorted(cand)
        rows = corpus.rows(cand_list)
        cmap = corpus.concept_map(cand_list)
        sem = corpus.semantic(terms, cand_list) if corpus.semantic_ready() else {}
        semantic_used = bool(sem)
        if not semantic_used:
            notes.append('Семантичний канал вимкнено: власну модель ще не навчено на вашому корпусі (потрібно ≥ 50 рішень з текстом).')
        # нормування каналів
        max_lex = max((lex.get(i, 0.0) for i in cand_list), default=0.0) or 1.0
        if sem:
            vals = sorted(sem.values())
            lo, hi = vals[len(vals) // 2] if len(vals) > 4 else min(vals), max(vals)
            span = (hi - lo) or 1.0
        hits: list[Hit] = []
        excluded: list[Hit] = []
        outcome_filtered = 0
        strict_req = {} if strict_override else strict_requirements(u)
        strict_counts = {'conflict': 0, 'unknown': 0}
        for cid in cand_list:
            row = rows.get(cid)
            if row is None:
                continue
            prof: CaseProfile = row['profile']
            if strict_req:
                verdict = strict_check(self.onto, strict_req, cmap.get(cid, {}))
                if verdict != 'ok':
                    strict_counts[verdict] += 1
                    continue
            ch = {'lexical': lex.get(cid, 0.0) / max_lex}
            ch['semantic'] = max(0.0, min(1.0, (sem[cid] - lo) / span)) if sem and cid in sem else 0.0
            agree, conflicts, unknown, cscore = self._concept_score(q_concepts, cmap.get(cid, {}))
            ch['concepts'] = (cscore + 1) / 2
            nstatus, nscore = self._norm(norm, prof)
            ch['norm'] = nscore
            w = WEIGHTS if semantic_used else WEIGHTS_NO_SEM
            score = sum(w[k] * ch[k] for k in w)
            hit = Hit(cid, score, ch, row, prof, agree, conflicts, unknown, nstatus)
            hit.factors = self._factors(q_concepts, cmap.get(cid, {}), ch, nstatus, row, prof, semantic_used)
            hit.extraction = extraction_reliability(row, prof)
            self._compatibility(hit, u, norm, q_concepts)
            # фільтр результату (лише якщо користувач явно просив певний результат)
            if apply_outcome_filter and u.desired_outcomes:
                o = prof.outcome_obj
                groups = {o.code, o.effect, o.stat_group}
                if not groups & set(u.desired_outcomes):
                    outcome_filtered += 1
                    continue
                if u.desired_grounds and o.ground:
                    accepted = set(u.desired_grounds) | ({'no_corpus'} if 'evidence' in u.desired_grounds else set())
                    if o.ground not in accepted:
                        outcome_filtered += 1
                        continue
            if not hit.compatible and not include_incompatible:
                excluded.append(hit)
                continue
            hits.append(hit)
        if outcome_filtered:
            filtered_out['outcome'] = outcome_filtered
        if strict_req:
            filtered_out['criteria_conflict'] = strict_counts['conflict']
            filtered_out['criteria_unknown'] = strict_counts['unknown']
            labels = ', '.join(f'{self.onto.label(c).lower()} — {"є" if p == 1 else "відсутнє"}' for c, p in strict_req.items())
            notes.append(f'Жорсткий критерій ({labels}): відкинуто {strict_counts["conflict"]} справ із протилежною ознакою; '
                         f'{strict_counts["unknown"]} справ, де ознаку не згадано, НЕ включено (невідомо ≠ відсутнє).')
        if self.ranker is not None and hits:
            hits.sort(key=lambda h: -h.score)
            top = hits[:60]
            try:
                probs = self.ranker(u, top)
                for h, p in zip(top, probs):
                    h.channels['ranker'] = float(p)
                    h.score = (1 - RANKER_SHARE) * h.score + RANKER_SHARE * float(p)
                ranker_used = self.ranker_name
            except Exception as exc:  # noqa: BLE001 — модель не повинна ламати пошук
                notes.append(f'Навчена модель не застосована: {exc}')
                ranker_used = ''
        else:
            ranker_used = ''
        hits.sort(key=lambda h: (-h.score, h.case_id))
        excluded.sort(key=lambda h: (-h.score, h.case_id))
        top_terms = sorted(used_idf, key=lambda t: -used_idf[t])[:15]
        self._top_terms = top_terms
        self._surface = _surface_map(' '.join((u.fact_text, u.criteria_text, u.prompt)))
        n_explain = limit if explain_top is None else explain_top
        for i, h in enumerate(hits[:limit], start=1):
            h.rank = i
            if i <= n_explain:
                h.terms = self._shared_terms(top_terms, h)
                h.explanation = self._explain(h, u, semantic_used)
        for h in excluded[:min(30, n_explain or 0) if explain_top is not None else 30]:
            h.terms = self._shared_terms(top_terms, h)
            h.explanation = self._explain(h, u, semantic_used)
        if u.desired_outcomes and outcome_filtered and not hits:
            notes.append('Справ із бажаним результатом серед порівнянних не знайдено — це не означає, що їх немає в реєстрі.')
        return SearchResult(hits[:limit], excluded, filtered_out, len(cand_list), size, corpus.label, semantic_used,
                            ranker_used, notes, top_terms)

    # --- v20.3: прозорі складники схожості -------------------------------------------------------
    def _factors(self, q: dict, doc: dict, ch: dict, nstatus: str, row: dict, prof: CaseProfile, semantic_used: bool) -> dict:
        """Окремі складники: норма, факти, доказові обставини, процесуальний контекст, текст, повнота даних.
        Кожен — евристична оцінка 0–1 (None — у запиті немає ознак цієї групи). Не ймовірність і не прогноз."""
        out = {}
        out['norm'] = {'score': round(ch.get('norm', 0.0), 3), 'label': _NORM_STATUS_UK.get(nstatus, nstatus)}
        groups = {'facts': ('fact',), 'evidence': ('evidence',), 'procedure': ('procedure', 'argument')}
        for key, roles in groups.items():
            sub = {c: v for c, v in q.items() if self.onto.role(c) in roles}
            if not sub:
                out[key] = {'score': None, 'label': 'у запиті немає таких ознак'}
                continue
            agree, conflicts, unknown, sc = self._concept_score(sub, doc)
            out[key] = {'score': round((sc + 1) / 2, 3),
                        'label': f'збігів {len(agree)}, розбіжностей {len(conflicts)}, не видно з тексту {len(unknown)}'}
        txt = ch.get('lexical', 0.0) if not semantic_used else 0.5 * ch.get('lexical', 0.0) + 0.5 * ch.get('semantic', 0.0)
        out['text'] = {'score': round(txt, 3), 'label': 'словесна схожість фактичної частини' + (' + семантика' if semantic_used else '')}
        tl = int(row.get('text_len') or 0)
        comp = 1.0 if tl >= 600 else (0.5 if tl > 0 else 0.0)
        if tl and not prof.sections_found:
            comp -= 0.2
        out['completeness'] = {'score': round(max(0.0, comp), 2),
                               'label': 'повний текст' if tl >= 600 else ('короткий опис' if tl else 'лише метадані')}
        return out

    # --- складові --------------------------------------------------------------------------------
    def _query_concepts(self, u: Understanding) -> dict[str, tuple[int, float]]:
        out: dict[str, tuple[int, float]] = {}
        for it in u.items:
            if it.status not in ('asserted', 'negated'):
                continue
            c = self.onto.get(it.concept)
            if c is None or c.role == 'reasoning':
                continue
            pol = 1 if it.status == 'asserted' else -1
            w = c.weight * (1.5 if it.origin == 'criterion' else 1.0)
            prev = out.get(it.concept)
            if prev is None or w > prev[1]:
                out[it.concept] = (pol, w)
        # підпорядковане поняття («відеозапис» поруч із «нагрудна камера») важить менше
        for cid in list(out):
            for anc in self.onto.ancestors(cid):
                if anc in out:
                    pol, w = out[anc]
                    out[anc] = (pol, w * 0.5)
        return out

    def _concept_score(self, q: dict[str, tuple[int, float]], doc: dict[str, int]):
        agree, conflicts, unknown = [], [], []
        total = sum(w for _, w in q.values()) or 1.0
        acc = 0.0
        for cid, (pol, w) in q.items():
            best = None
            if cid in doc:
                best = (1.0, cid, doc[cid])
            else:
                for dc, dpol in doc.items():
                    s = self.onto.similarity(cid, dc)
                    if s >= 0.45 and (best is None or s > best[0]):
                        best = (s, dc, dpol)
            opposed = [dc for dc, dpol in doc.items() if dpol == 1 and pol == 1 and self.onto.opposed(cid, dc)]
            label = self.onto.label(cid)
            if opposed:
                acc -= w
                conflicts.append({'concept': cid, 'label': label, 'query': pol, 'case': 'opposite',
                                  'detail': f'у справі: {self.onto.label(opposed[0]).lower()}'})
            elif best is None:
                unknown.append({'concept': cid, 'label': label, 'query': pol})
            else:
                s, dc, dpol = best
                if dpol == pol:
                    acc += w * s
                    agree.append({'concept': cid, 'label': label, 'polarity': pol, 'via': dc if dc != cid else '',
                                  'strength': round(s, 2)})
                else:
                    acc -= w * s
                    conflicts.append({'concept': cid, 'label': label, 'query': pol, 'case': dpol,
                                      'detail': 'у справі ' + ('є' if dpol == 1 else 'відсутнє / заперечено')})
        return agree, conflicts, unknown, max(-1.0, min(1.0, acc / total))

    @staticmethod
    def _norm(norm: NormRef | None, prof: CaseProfile) -> tuple[str, float]:
        """Сумісність норми з урахуванням КОДЕКСУ і частини (v20.2, BUG-02): ст. 130 КК ≠ ст. 130 КУпАП."""
        if not norm or not norm.article:
            return 'no_query_norm', 0.5
        p = prof.primary_norm or {}
        if not p.get('article'):
            same = [n for n in prof.norms if n.get('article') == norm.article and
                    (not norm.code or not n.get('code') or n.get('code') == norm.code)]
            if same:
                return 'part_unknown', 0.7
            return 'case_norm_unknown', 0.3
        if p.get('article') != norm.article:
            arts = {n.get('article') for n in prof.norms}
            return ('other_article', 0.2) if norm.article in arts else ('other_article', 0.0)
        if norm.code and p.get('code') and p.get('code') != norm.code:
            return 'other_code', 0.0
        if norm.code and not p.get('code'):
            base = 'code_unknown'
        else:
            base = ''
        if not norm.part or not p.get('part'):
            return (base or 'part_unknown'), (0.6 if base else 0.8)
        if p.get('part') != norm.part:
            return 'other_part', 0.3
        return (base or 'same_part'), (0.8 if base else 1.0)

    def _compatibility(self, hit: Hit, u: Understanding, norm: NormRef | None, q: dict) -> None:
        prof = hit.profile
        reasons = []
        if norm and norm.article and hit.norm_status == 'other_article':
            reasons.append(f'інша основна норма: ст. {prof.primary_norm.get("article")} {prof.primary_norm.get("code") or ""}'.strip())
        if norm and norm.article and hit.norm_status == 'other_code':
            reasons.append(f'інший кодекс: ст. {prof.primary_norm.get("article")} {prof.primary_norm.get("code")} ≠ {norm.label()}')
        if norm and norm.part and hit.norm_status == 'other_part':
            reasons.append(f'інша частина статті: ч. {prof.primary_norm.get("part")} ≠ ч. {norm.part}')
        if norm and norm.code:
            expected = {'КУпАП': 'admin', 'КК': 'criminal', 'ЦК': 'civil', 'КАС': 'administrative_court'}.get(norm.code)
            if expected and prof.proceeding not in ('unknown', '', expected):
                reasons.append('інший вид провадження (' + {'admin': 'адміністративне правопорушення', 'criminal': 'кримінальне',
                                                             'civil': 'цивільне', 'administrative_court': 'адміністративне судочинство'
                                                             }.get(prof.proceeding, prof.proceeding) + ')')
        key = None
        if norm:
            key = (norm.code, norm.article)
        elif u.inferred_norms:
            key = (u.inferred_norms[0][0], u.inferred_norms[0][1])
        key_concepts = set(NORM_CONCEPT_HINTS.get(key, [])) if key else set()
        for c in hit.conflicts:
            cid = c['concept']
            if cid in key_concepts or (c['case'] == 'opposite' and self.onto.weight(cid) >= 0.8):
                reasons.append(f'інший ключовий факт: «{c["label"].lower()}» — {c["detail"]}')
        hit.incompatibility = reasons
        hit.compatible = not reasons

    @staticmethod
    def _shared_terms(top_terms: list[str], hit: Hit) -> list[str]:
        doc_terms = set(content_stems(hit.profile.fact_text[:20000]))
        return [t for t in top_terms if t in doc_terms][:8]

    def surface(self, stem: str) -> str:
        return getattr(self, '_surface', {}).get(stem, stem)

    def _explain(self, h: Hit, u: Understanding, semantic_used: bool) -> list[str]:
        lines = []
        pn = h.profile.primary_norm or {}
        nlabel = (f'ч. {pn["part"]} ' if pn.get('part') else '') + (f'ст. {pn["article"]} {pn.get("code") or ""}'.strip() if pn.get('article') else 'норму не визначено')
        lines.append(f'Норма справи: {nlabel} — {_NORM_STATUS_UK.get(h.norm_status, h.norm_status)}.')
        if h.agree:
            lines.append('Спільне: ' + '; '.join(
                f'{a["label"].lower()} ({"є" if a["polarity"] == 1 else "відсутнє"} в обох' +
                (f', через «{self.onto.label(a["via"]).lower()}»' if a.get('via') else '') + ')' for a in h.agree[:8]) + '.')
        if h.conflicts:
            lines.append('Відмінне: ' + '; '.join(f'{c["label"].lower()} — {c["detail"]}' for c in h.conflicts[:6]) + '.')
        if h.unknown:
            lines.append('Не видно з тексту справи (не вважається відмінністю): ' + ', '.join(x['label'].lower() for x in h.unknown[:6]) + '.')
        if h.terms:
            lines.append('Збіг слів у фактах: ' + ', '.join(self.surface(t) for t in h.terms) + f' (лексичний канал {h.channels["lexical"]:.2f}).')
        if semantic_used:
            lines.append(f'Семантична близькість (власна модель): {h.channels["semantic"]:.2f}.')
        if 'ranker' in h.channels:
            lines.append(f'Навчена модель JM-PairNet: {h.channels["ranker"]:.2f}.')
        o = h.profile.outcome_obj
        lines.append(f'Результат справи (НЕ впливав на оцінку схожості): {o.label.lower()}.')
        if h.incompatibility:
            lines.append('Юридично непорівнянна: ' + '; '.join(h.incompatibility) + '.')
        if h.row.get('verification') in ('unverified', 'demo'):
            lines.append('Статус даних: ' + ('ДЕМО (синтетичний приклад)' if h.row.get('verification') == 'demo' else 'не перевірено з першоджерелом') + '.')
        return lines
