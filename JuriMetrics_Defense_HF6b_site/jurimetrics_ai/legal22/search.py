"""JuriMetrics 22.0 — багаторівневий пошук у корпусі.

Рівень 1 — юридично обов'язкові фільтри (SQL): вид судочинства, правовий інститут (категорія справи), норма
(кодекс / стаття / частина), редакція норми (період дії), процесуальна стадія (інстанція), суд, роки, рівень даних
(синтетичні дані виключено за замовчуванням), наявність тексту.
Рівень 2 — умови щодо фактів зі статусами доведеності (MUST / MUST_NOT / SHOULD): рішення з НЕВІДОМИМ станом
обов'язкової умови не потрапляє до підтверджених результатів (показується окремо як неперевірений кандидат).
Рівень 3 — ранжування: FTS5 (BM25) з виправленням помилок і синонімами з онтології; для пошуку схожих справ —
метрика S (similarity.py). Міжкатегорійний режим — окремий прапорець, а не змішування зі звичайним пошуком.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from jurimetrics_ai.autonomous_engine.norms import parse_norm
from jurimetrics_ai.autonomous_engine.text import TOKEN_RE, content_stems, fold_word

from .similarity import CaseVec, SimilarityModel, compute_idf, load_vectors

STATUS_SETS = {
    'pos': {'ESTABLISHED_BY_COURT', 'SUPPORTED', 'ALLEGED'},
    'established': {'ESTABLISHED_BY_COURT'},
    'not_established': {'NOT_ESTABLISHED'},
    'neg': {'NOT_ESTABLISHED', 'DENIED'},
    'disputed': {'DISPUTED'},
    'claimed': {'ALLEGED', 'DISPUTED', 'SUPPORTED', 'DENIED', 'ESTABLISHED_BY_COURT', 'NOT_ESTABLISHED'},   # «звинувачували у…»
    'unproven': {'NOT_ESTABLISHED', 'DISPUTED', 'DENIED', 'ALLEGED'},
    'contested': {'DISPUTED', 'DENIED', 'NOT_ESTABLISHED'},
    # докази (п'ять станів v20.4)
    'ev_exists': {'present', 'examined', 'not_examined', 'rejected'}, 'ev_examined': {'examined'},
    'ev_not_examined': {'not_examined'}, 'ev_rejected': {'rejected'}, 'ev_absent': {'absent'},
}


_EV_RANK = {'mentioned': 1, 'present': 2, 'absent': 2, 'examined': 3, 'not_examined': 3, 'rejected': 4, 'conflict': 0}


@dataclass
class Filters:
    categories: list = field(default_factory=list)     # ключі модулів; порожньо — будь-яка
    cross_category: bool = False
    category_codes: list = field(default_factory=list)
    norm: str = ''                                      # «ч. 1 ст. 130 КУпАП»
    norm_role: str = 'primary'                          # primary | any
    date_from: str = ''
    date_to: str = ''
    edition: tuple | None = None                        # (valid_from, valid_to) редакції норми
    instances: list = field(default_factory=list)
    court_ids: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)
    levels: list = field(default_factory=lambda: ['official_metadata'])
    include_synthetic: bool = False
    text_only: bool = False
    exclude_removed: bool = True
    owner_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Condition:
    prop: str
    want: str = 'pos'           # ключ STATUS_SETS
    mode: str = 'MUST'          # MUST | MUST_NOT | SHOULD
    label: str = ''
    evidence_state: str = ''    # для доказів: present / examined / not_examined / rejected / absent

    def allowed(self) -> set:
        return STATUS_SETS.get(self.want, {self.want})


def build_where(f: Filters, alias: str = 'd') -> tuple[str, list]:
    w, a = [], []
    # Production source firewall: not even an explicit include_synthetic or legacy filter
    # may admit nonofficial records to search, AI, JUI, or research statistics.
    w.append(f"{alias}.data_level='official_metadata'")
    if f.owner_id is None:
        w.append(f'{alias}.owner_id IS NULL')
    else:
        w.append(f'({alias}.owner_id IS NULL OR {alias}.owner_id=?)')
        a.append(f.owner_id)
    if f.categories and not f.cross_category:
        w.append(f'{alias}.category IN ({",".join("?" * len(f.categories))})')
        a += list(f.categories)
    if f.category_codes:
        w.append(f'{alias}.category_code IN ({",".join("?" * len(f.category_codes))})')
        a += list(f.category_codes)
    df, dt = f.date_from, f.date_to
    if f.edition:
        df = max(df or '', f.edition[0] or '') or df
        dt = min(dt or '9999', f.edition[1] or '9999') if (dt or f.edition[1]) else dt
    if df:
        w.append(f'{alias}.adjudication_date >= ?')
        a.append(df)
    if dt and dt != '9999':
        w.append(f'{alias}.adjudication_date <= ?')
        a.append(dt)
    if f.instances:
        w.append(f'{alias}.instance IN ({",".join("?" * len(f.instances))})')
        a += list(f.instances)
    if f.court_ids:
        w.append(f'{alias}.court_id IN ({",".join("?" * len(f.court_ids))})')
        a += list(f.court_ids)
    # Old attachments can be unverified even when their metadata are official.
    # Treat such rows as awaiting review, rather than extracting facts from them.
    w.append(f"({alias}.has_text=0 OR ({alias}.has_text=1 AND ("
             f"{alias}.text_level='official_text' OR EXISTS ("
             f"SELECT 1 FROM text_link_checks t WHERE t.decision_id={alias}.id AND t.status='verified'"
             f"))))")
    if f.text_only:
        w.append(f'{alias}.has_text=1')
    if f.exclude_removed:
        w.append(f"coalesce({alias}.reg_status,'active') != 'removed'")
    if f.outcomes:
        w.append(f'{alias}.id IN (SELECT decision_id FROM outcomes WHERE code IN ({",".join("?" * len(f.outcomes))}))')
        a += list(f.outcomes)
    if f.norm:
        spec = parse_norm(f.norm)
        if spec.article:
            sub = 'SELECT dn.decision_id FROM decision_norms dn JOIN legal_norms n ON n.id=dn.norm_id WHERE n.article=?'
            args = [spec.article]
            if spec.code:
                sub += ' AND n.code=?'
                args.append(spec.code)
            if spec.part:
                sub += ' AND n.part=?'
                args.append(spec.part)
            if f.norm_role == 'primary':
                sub += " AND dn.role='primary'"
            w.append(f'{alias}.id IN ({sub})')
            a += args
    return (' AND '.join(w) or '1=1'), a


# ───────────────────────────── виправлення помилок ─────────────────────────────
def damerau(a: str, b: str, limit: int = 2) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class QueryCorrector:
    """Виправлення одруківок за словником основ онтології (+ словник FTS корпусу). Кожне виправлення показується."""

    def __init__(self, onto, vocab: set | None = None, known: set | None = None):
        # known — основи слів, що трапляються в корпусі (словник FTS). Фінальний аудит 2026-11-09 (D7): слово, основа
        # якого є в корпусі, не «виправляється», а виправлення не може створити основу, якої в корпусі немає
        # (раніше «Позивач» → «Позовач», «передав» → «перехав», «договором» → «договиром»).
        self.known = set(known or ())
        atoms = set()
        for c in onto.concepts.values():
            for p in c.patterns:
                for tok in p.split():
                    if tok.startswith('~'):
                        continue
                    for alt in tok.split('|'):
                        s = fold_word(alt.rstrip('*'))
                        if len(s) >= 4 and s.isalpha():
                            atoms.add(s)
        extra = {fold_word(w) for w in ('виправдувальний', 'обвинувальний', 'закрито', 'закриття', 'провадження', 'позов',
                                        'задоволено', 'відмовлено', 'аліменти', 'стягнення', 'штраф', 'позбавлення', 'покарання',
                                        'апеляційний', 'касаційний', 'статистика', 'частка', 'відсоток', 'суди', 'практика',
                                        'докази', 'достатніх', 'недостатньо', 'водіїв', 'звинувачували')}
        # v23: назви нормативних актів і загальні юридичні слова ніколи не «виправляються» («України» ≠ «Укрални»)
        legal = ('України', 'Україна', 'Україні', 'Конституція', 'Конституції', 'кодекс', 'кодексу', 'закон', 'закону', 'стаття',
                 'статті', 'статей', 'частина', 'частини', 'пункт', 'підпункт', 'постанова', 'ухвала', 'рішення', 'вирок',
                 'кримінальний', 'цивільний', 'господарський', 'адміністративний', 'процесуальний', 'сімейний', 'земельний',
                 'податковий', 'митний', 'житловий', 'трудовий', 'праці', 'правопорушення', 'судочинства', 'позичальник',
                 'постачальник', 'покупець', 'пішохода', 'потерпілий', 'зіткнення', 'заволодів', 'обману', 'шахрайство',
                 # D7: поширені процесуальні слова, які без словника корпусу «виправлялися» на неіснуючі
                 'позивач', 'позивачка', 'відповідач', 'відповідачка', 'договір', 'договору', 'договором', 'передав',
                 'передала', 'передали', 'передано', 'просить', 'просив', 'просила', 'задоволенні', 'задоволення',
                 'позики', 'позику', 'розписка', 'розпискою', 'стягнути', 'стягувач', 'боржник', 'кредитор')
        try:
            from jurimetrics_ai.legal23.lawbase import REGISTRY_TITLES
            legal += tuple(w for t in REGISTRY_TITLES.values() for w in t.split())
        except Exception:  # noqa: BLE001
            pass
        extra |= {fold_word(w) for w in legal if len(w) >= 4}
        self.atoms = sorted(atoms | extra | (vocab or set()), key=len, reverse=True)
        self.by_first: dict[str, list[str]] = {}
        for a in self.atoms:
            self.by_first.setdefault(a[:1], []).append(a)

    def correct(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        out, fixes, last = [], [], 0
        for m in TOKEN_RE.finditer(text):
            w = m.group(0)
            f = fold_word(w)
            out.append(text[last:m.start()])
            last = m.end()
            if len(f) < 5 or not f.isalpha() or any(f.startswith(a) for a in self.atoms if len(a) <= len(f)) \
                    or _PROTECTED.fullmatch(w) or self._is_known(w):
                # доопрацювання 2026-11-09: слова мовленнєвих рамок, заперечення й суперечності не «виправляються»
                # (раніше «протилежному» → «промилежному», «повідомив» → «повідомлв» — суперечність у запиті зникала)
                out.append(w)
                continue
            best = None
            for a in self.by_first.get(f[:1], []) + [x for k, v in self.by_first.items() if k != f[:1] for x in v if len(x) >= 6]:
                if len(a) < 5:
                    continue
                d = damerau(f[:len(a)], a, 1)
                if d <= 1 and (best is None or (d, -len(a)) < (best[0], -len(best[1]))):
                    best = (d, a)
                    if d == 0:
                        break
            if best and len(f) - len(best[1]) > 4:
                best = None                 # «основа + довгий хвіст» — це інше слово, а не одруківка в основі
            if best and self.known and not self._is_known(best[1] + f[len(best[1]):]):
                best = None                 # D7: виправлення не повинно створювати слово, якого в корпусі немає
            if best:
                fixed = _restore_case(w, best[1] + f[len(best[1]):])
                fixes.append((w, fixed))
                out.append(fixed)
            else:
                out.append(w)
        out.append(text[last:])
        return ''.join(out), fixes


def _known_stem(self, word: str) -> bool:
    if not self.known:
        return False
    st = content_stems(word, drop_stop=False)
    return bool(st) and st[0] in self.known


QueryCorrector._is_known = _known_stem


def _protected_re():
    from .assertions import ACCUSE, CONDITIONAL, DENY, HEDGE, SPEECH, _OPPOSITE
    extra = (r"погоджу\w*|погоди\w*|згод\w*|свідч\w*|запевня\w*|перекону\w*|відмовля\w*|відмови\w*|відмовив\w*|"
             r"встанови\w*|встановл\w*|доведен\w*|недоведен\w*|підтвердж\w*|спростов\w*|визна\w*|навпаки|інакше|інше")
    return re.compile(r"(?:" + '|'.join((SPEECH, DENY, ACCUSE, CONDITIONAL, HEDGE, _OPPOSITE, extra)) + r")", re.I | re.U)


_PROTECTED = _protected_re()


def _restore_case(orig: str, folded: str) -> str:
    # згорнута форма (і→и, ї→и) — повертаємо українські літери за оригіналом там, де можливо
    res = []
    for i, ch in enumerate(folded):
        o = orig[i] if i < len(orig) else ''
        res.append(o if o and fold_word(o) == ch else ch)
    return ''.join(res)


@dataclass
class Hit:
    id: int
    doc_id: str
    score: float = 0.0
    bm25: float = 0.0
    court: str = ''
    date: str = ''
    category: str = ''
    cause_num: str = ''
    outcome: str = ''
    outcome_label: str = ''
    data_level: str = ''
    text_level: str = ''
    met: list = field(default_factory=list)
    unmet: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    sim: dict | None = None
    url: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


class CorpusSearch:
    def __init__(self, db, onto):
        self.db = db
        self.onto = onto
        self._corrector = None
        self._idf = None

    @property
    def corrector(self) -> QueryCorrector:
        if self._corrector is None:
            known = set()
            if self.db.fts:
                try:
                    with self.db.read() as c:
                        known = {r[0] for r in c.execute('SELECT term FROM decisions_fts_vocab')}
                except Exception:  # noqa: BLE001 — без словника корпусу коректор працює як раніше
                    known = set()
            self._corrector = QueryCorrector(self.onto, known=known)
        return self._corrector

    def idf(self) -> dict:
        if self._idf is None:
            self._idf = compute_idf(self.db)
        return self._idf

    def invalidate(self):
        self._idf = None
        self._corrector = None          # D7: словник корпусу змінився після імпорту/обробки

    # ── FTS ──
    def expand_terms(self, text: str, concepts: list[str]) -> list[str]:
        stems = [s for s in content_stems(text) if len(s) >= 3]
        for cid in concepts:
            c = self.onto.get(cid)
            if c is None:
                continue
            for p in c.patterns[:4]:
                for tok in p.split():
                    if tok.startswith('~'):
                        continue
                    alt = tok.split('|')[0].rstrip('*')
                    st = content_stems(alt)
                    stems += [s for s in st if len(s) >= 4]
        return list(dict.fromkeys(stems))[:48]

    @staticmethod
    def match_expr(terms: list[str]) -> str:
        return ' OR '.join(f'"{t}"*' if len(t) >= 5 else f'"{t}"' for t in terms if t.replace("'", '').isalnum())

    def fts_count(self, terms: list[str], where: str = '1=1', args=()) -> int:
        """Точна кількість FTS-збігів (без межі) — щоб обмеження вибірки ніколи не було прихованим."""
        q = self.match_expr(terms) if self.db.fts and terms else ''
        if not q:
            return 0
        try:
            with self.db.read() as c:
                return int(c.execute(f'SELECT count(*) FROM decisions_fts f JOIN decisions d ON d.id=f.rowid '
                                     f'WHERE decisions_fts MATCH ? AND {where}', (q, *args)).fetchone()[0])
        except Exception:  # noqa: BLE001
            return 0

    def fts(self, terms: list[str], where: str = '1=1', args=(), limit: int = 5000) -> dict[int, float]:
        if not self.db.fts or not terms:
            return {}
        q = self.match_expr(terms)
        if not q:
            return {}
        sql = (f'SELECT f.rowid, bm25(decisions_fts) AS s FROM decisions_fts f JOIN decisions d ON d.id=f.rowid '
               f'WHERE decisions_fts MATCH ? AND {where} ORDER BY s LIMIT {int(limit)}')
        try:
            with self.db.read() as c:
                return {int(r[0]): -float(r[1]) for r in c.execute(sql, (q, *args))}
        except Exception:  # noqa: BLE001 — некоректний FTS-запит → без текстового ранжування
            return {}

    # ── пошук за умовами ──
    def search(self, *, text: str = '', filters: Filters | None = None, conditions: list[Condition] | None = None,
               limit: int = 50, candidates_limit: int = 20000) -> dict:
        t0 = time.perf_counter()
        f = filters or Filters()
        conditions = conditions or []
        where, args = build_where(f)
        fixed, fixes = self.corrector.correct(text) if text else ('', [])
        concepts = [c.prop for c in conditions]
        terms = self.expand_terms(fixed, concepts) if fixed else []
        with self.db.read() as c:
            total_filtered = c.execute(f'SELECT count(*) FROM decisions d WHERE {where}', args).fetchone()[0]
        bm = self.fts(terms, where, args, limit=candidates_limit) if terms else {}
        must = [x for x in conditions if x.mode == 'MUST']
        must_not = [x for x in conditions if x.mode == 'MUST_NOT']
        should = [x for x in conditions if x.mode == 'SHOULD']
        # CRITICAL: a decision with an unlabelled fact must not disappear from
        # retrieval.  Combine textual FTS hits with extracted-state hits; fetch a
        # small legal-filter fallback to expose metadata-only/unprocessed records.
        # Only verified MUST conditions may enter the strict research cohort.
        cand = list(bm)
        if conditions and len(cand) < candidates_limit:
            cand.extend(self._condition_candidates(where, args, conditions, candidates_limit - len(cand)))
        if not conditions and not cand:
            fallback_limit = candidates_limit
        else:
            fallback_limit = min(candidates_limit, 250)  # bounded metadata-only backstop
        if fallback_limit:
            with self.db.read() as c:
                cand.extend(r[0] for r in c.execute(
                    f'SELECT d.id FROM decisions d WHERE {where} ORDER BY d.adjudication_date DESC LIMIT {int(fallback_limit)}', args))
        cand = list(dict.fromkeys(cand))[:candidates_limit]
        states = self._states(cand, [x.prop for x in conditions])
        confirmed, unverified, excluded, related = [], [], 0, []
        for did in cand:
            st = states.get(did, {})
            met, unmet, unknown = [], [], []
            for x in must + should:
                s = st.get(x.prop)
                (unknown if s is None or s in ('UNKNOWN', 'NOT_MENTIONED') else met if s in x.allowed() else unmet).append((x, s))
            bad = False
            for x in must_not:
                s = st.get(x.prop)
                if s is not None and s in x.allowed():
                    unmet.append((x, s))
                    bad = True
                elif s is None or s in ('UNKNOWN', 'NOT_MENTIONED'):
                    unknown.append((x, s))
                else:
                    met.append((x, s))
            # A verified matching assertion is a stronger relevance signal than
            # superficial BM25; contradictions must lower relevance, never raise it.
            score = (bm.get(did, 0.0) +
                     sum(2.0 for x, _ in met if x.mode == 'SHOULD') -
                     sum(1.0 for x, _ in unmet if x.mode == 'SHOULD'))
            item = (did, score, met, unmet, unknown)
            if bad or any(x.mode == 'MUST' for x, _ in unmet):
                excluded += 1
                related.append(item)
            elif any(x.mode in ('MUST', 'MUST_NOT') for x, _ in unknown):
                unverified.append(item)
            elif not must and not must_not and conditions and not bm.get(did, 0) and not any(x.mode == 'SHOULD' for x, _ in met):
                # Mere compliance with a statute is not a factual match.
                unverified.append(item)
            else:
                confirmed.append(item)
        confirmed.sort(key=lambda it: -it[1])
        unverified.sort(key=lambda it: -it[1])
        related.sort(key=lambda it: -it[1])
        hits = self._hits([it for it in confirmed[:limit]], bm)
        cand_hits = self._hits([it for it in unverified[:max(0, min(limit, 20))]], bm)
        related_hits = self._hits((related + unverified)[:min(limit, 20)], bm) if not confirmed else []
        return {'hits': hits, 'unverified': cand_hits, 'related': related_hits, 'n_related': len(related),
                'n_confirmed': len(confirmed), 'n_unverified': len(unverified),
                'n_excluded': excluded, 'n_filtered': total_filtered, 'n_candidates': len(cand), 'fixes': fixes,
                'terms': terms, 'filters': f.to_dict(), 'conditions': [asdict(x) for x in conditions],
                'sample_ids': [it[0] for it in confirmed], 'seconds': round(time.perf_counter() - t0, 3)}

    def _condition_candidates(self, where, args, conds, limit):
        if not conds:
            return []
        with self.db.read() as c:
            props = list({x.prop for x in conds})
            q = ','.join('?' * len(props))
            rows = c.execute(f'SELECT DISTINCT d.id FROM decisions d JOIN fact_states s ON s.decision_id=d.id WHERE s.proposition IN ({q}) '
                             f'AND {where} LIMIT {int(limit)}', (*props, *args)).fetchall()
            ev_rows = c.execute(f'SELECT DISTINCT d.id FROM decisions d JOIN evidence_items e ON e.decision_id=d.id '
                                f'WHERE e.evidence_type IN ({q}) AND {where} LIMIT {int(limit)}', (*props, *args)).fetchall()
        return list(dict.fromkeys([r[0] for r in rows] + [r[0] for r in ev_rows]))

    def _states(self, ids, props) -> dict[int, dict]:
        out: dict[int, dict] = {}
        if not ids or not props:
            return out
        props = list(set(props))
        with self.db.read() as c:
            for i in range(0, len(ids), 800):
                part = ids[i:i + 800]
                q = ','.join('?' * len(part))
                p = ','.join('?' * len(props))
                for r in c.execute(f'SELECT decision_id, proposition, status FROM fact_states WHERE decision_id IN ({q}) '
                                   f'AND proposition IN ({p})', (*part, *props)):
                    out.setdefault(r[0], {})[r[1]] = r[2]
                # докази з урахуванням ієрархії: умова «відеозапис» охоплює нагрудну камеру, відеореєстратор, камери спостереження
                fam = {}
                for pr in props:
                    for cid, cc in self.onto.concepts.items():
                        if cc.role == 'evidence' and (cid == pr or pr in self.onto.ancestors(cid)):
                            fam.setdefault(cid, []).append(pr)
                if fam:
                    fq = ','.join('?' * len(fam))
                    for r in c.execute(f'SELECT decision_id, evidence_type, state FROM evidence_items WHERE decision_id IN ({q}) '
                                       f'AND evidence_type IN ({fq})', (*part, *fam)):
                        d = out.setdefault(r[0], {})
                        for pr in fam.get(r[1], []):
                            if _EV_RANK.get(r[2], 0) > _EV_RANK.get(d.get(pr), -1):
                                d[pr] = r[2]
                # повний текст без згадки положення → «не згадано» (для MUST_NOT це не порушення; для MUST — невиконано)
                for r in c.execute(f'SELECT id FROM decisions WHERE id IN ({q}) AND has_text=1', part):
                    d = out.setdefault(r[0], {})
                    for pr in props:
                        d.setdefault(pr, 'NOT_MENTIONED')
        return out

    def _hits(self, items, bm) -> list[dict]:
        if not items:
            return []
        ids = [it[0] for it in items]
        meta = {}
        with self.db.read() as c:
            q = ','.join('?' * len(ids))
            for r in c.execute(f'SELECT d.id, d.doc_id, d.adjudication_date, d.category, d.cause_num, d.data_level, d.text_level, '
                               f'd.doc_url, ct.name AS court, o.code, o.label FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id '
                               f'LEFT JOIN outcomes o ON o.decision_id=d.id WHERE d.id IN ({q})', ids):
                meta[r['id']] = dict(r)
        out = []
        for did, score, met, unmet, unknown in items:
            m = meta.get(did, {})
            from .opendata import review_url
            h = Hit(did, m.get('doc_id', ''), round(score, 4), round(bm.get(did, 0.0), 4), m.get('court') or '', m.get('adjudication_date')
                    or '', m.get('category') or '', m.get('cause_num') or '', m.get('code') or 'unknown', m.get('label') or 'не визначено',
                    m.get('data_level') or '', m.get('text_level') or '',
                    met=[{'prop': x.prop, 'label': x.label or self.onto.label(x.prop), 'mode': x.mode, 'status': s} for x, s in met],
                    unmet=[{'prop': x.prop, 'label': x.label or self.onto.label(x.prop), 'mode': x.mode, 'status': s} for x, s in unmet],
                    unknown=[{'prop': x.prop, 'label': x.label or self.onto.label(x.prop), 'mode': x.mode} for x, s in unknown],
                    url=review_url(m.get('doc_id', ''), m.get('data_level')) or '')
            h.reasons = ([f'виконано: {", ".join(x["label"] + " (" + str(x["status"]) + ")" for x in h.met)}'] if h.met else []) + \
                        ([f'текстовий збіг BM25 {h.bm25:.2f}'] if h.bm25 else [])
            out.append(h.to_dict())
        return out

    # ── схожі справи ──
    def similar(self, ref_id: int, *, model: SimilarityModel | None = None, filters: Filters | None = None, mode: str = 'strict',
                k: int = 20, max_candidates: int = 1500, require_same_norm: bool = True, same_stage: bool = False) -> dict:
        t0 = time.perf_counter()
        model = model or SimilarityModel(onto=self.onto, idf=self.idf())
        if not model.idf:
            model.idf = self.idf()
        ref = load_vectors(self.db, [ref_id]).get(ref_id)
        if ref is None:
            return {'error': 'рішення не знайдено'}
        f = filters or Filters(include_synthetic=ref.data_level == 'synthetic')
        notes = []
        if mode == 'strict':
            if ref.category:
                f.categories = [ref.category]
                notes.append(f'вид судочинства: {ref.category}')
            if require_same_norm and ref.primary:
                code, art, part = ref.primary
                f.norm = f'ст. {art} {code}'.strip()
                notes.append(f'основна норма: {f.norm}')
            if same_stage and ref.instance:
                f.instances = [ref.instance]
                notes.append(f'стадія: {ref.instance}')
        else:
            f.cross_category = True
            notes.append('міжкатегорійний режим: вид судочинства і норма не обмежуються (лише для дослідження аналогій)')
        f.text_only = True
        where, args = build_where(f)
        with self.db.read() as c:
            ids = [r[0] for r in c.execute(f'SELECT d.id FROM decisions d WHERE {where} AND d.id != ? ORDER BY d.adjudication_date DESC '
                                           f'LIMIT {int(max_candidates)}', (*args, ref_id))]
        vecs = load_vectors(self.db, ids)
        res = [model.compare(ref, vecs[i]) for i in ids if i in vecs]
        res.sort(key=lambda r: (-r.S, -r.completeness))
        top = res[:k]
        meta = {h['id']: h for h in self._hits([(r.b, r.S, [], [], []) for r in top], {})}
        return {'ref': ref_id, 'mode': mode, 'hard_filters': notes, 'n_candidates': len(ids), 'model': model.to_params(),
                'results': [{**meta.get(r.b, {}), 'sim': r.to_dict()} for r in top],
                'bands': {b: sum(1 for r in res if r.band == b) for b in ('very', 'moderate', 'weak', 'incompatible')},
                'seconds': round(time.perf_counter() - t0, 3)}

    def vectors(self, ids) -> dict[int, CaseVec]:
        return load_vectors(self.db, list(ids))
