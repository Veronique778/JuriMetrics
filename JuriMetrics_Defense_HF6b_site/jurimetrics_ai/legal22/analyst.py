"""JuriMetrics 22.0 — AI-аналітик: природна українська мова → аналітичний висновок (а не список справ).

Конвеєр відповіді (усе локально, правила + онтологія + статистика; НЕ велика мовна модель):
  1. виправлення одруківок (показується); 2. розпізнавання правової проблеми (вид судочинства, норма, положення);
  3. умови MUST / MUST_NOT / SHOULD зі статусами доведеності; 4. уточнення суттєвих неоднозначностей; 5. відбір рішень
  (рівень 1 — фільтри, рівень 2 — умови); 6. порівняння фактів і доказів у вибірці; 7. встановлені результати;
  8. статистика з ДІ Вілсона (невідомі результати поза знаменником); 9. пояснення розрахунків; 10. посилання на джерела;
  11. що встановлено / що невідомо. Активна вибірка має ідентифікатор і однаково використовується для пошуку,
  порівняння та статистики.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from jurimetrics_ai.autonomous_engine.norms import extract_norms, parse_norm
from jurimetrics_ai.autonomous_engine.statistics import wilson

from . import categories as cats
from .assertions import STATUS_UK
from .jui import DISCLAIMER
from .search import Condition, Filters
from .schema import now

_SMALLTALK_WORDS = set()
SMALLTALK_REPLY = ('Вітаю! Опишіть ситуацію своїми словами — наприклад, «сусід вкрав телефон», «батько не платить аліменти», '
                   '«звільнили з роботи», «водій відмовився від огляду на сп\'яніння» — або назвіть статтю. Я визначу ймовірну '
                   'статтю, знайду схожі рішення в базі й порахую статистику з довірчими інтервалами.')


def is_smalltalk(text: str) -> bool:
    """Привітання, подяка чи службова репліка без жодного змістового слова — аналіз бази не потрібен."""
    from jurimetrics_ai.autonomous_engine.text import content_stems
    if not _SMALLTALK_WORDS:
        _SMALLTALK_WORDS.update(content_stems(
            'привіт привітик вітаю здрастуйте добрий день ранок вечір доброго дякую дякуємо спасибі окей добре гаразд '
            'бувай допобачення hello hi hey thanks привет здравствуйте спасибо пока хорошо ладно справи дела вмієш умеешь '
            'можеш можешь хто кто такий такая будь ласка пожалуйста тест перевірка проверка'))
    if re.search(r'\d', text or ''):
        return False
    return not [w for w in content_stems(text or '') if w not in _SMALLTALK_WORDS]


WANT_UK = {'pos': 'стверджується / встановлено', 'established': 'встановлено судом', 'not_established': 'суд не встановив',
           'neg': 'не встановлено / заперечується', 'disputed': 'спірне', 'claimed': 'інкримінувалося / стверджувалося',
           'unproven': 'не доведено судом (заперечується, спірне, лише твердження або не встановлено)',
           'contested': 'заперечується або не встановлено', 'ev_exists': 'доказ є', 'ev_examined': 'суд дослідив доказ',
           'ev_not_examined': 'доказ є, але суд не дослідив', 'ev_rejected': 'суд відхилив доказ', 'ev_absent': 'доказ відсутній'}
CAT_WORDS = [('admin_offence', r'купап|адмінправопоруш|адміністративн\w+\s+правопоруш|протокол\w*\s+про\s+адміністративн|ст\.?\s*130\b'),
             ('criminal', r'кримінальн|вирок|кк\s+україн|обвинувачен\w+\s+у\s+злочин|злочин'),
             ('commercial', r'господарськ|гпк|банкрут|поставк'),
             ('administrative', r'адміністративн\w+\s+(?:позов|суд|судочинств)|кас\s+україн|податков\w+\s+повідомленн|суб.єкт\w*\s+владних'),
             ('civil', r'цивільн|цпк|аліментн|аліменти|позик|розірванн\w+\s+шлюбу|трудов\w+\s+спор')]
OUTCOME_WORDS = [('acquittal', r'виправдувальн|виправдан'), ('conviction', r'обвинувальн\w+\s+вирок|засуджен'),
                 ('closed_no_offence', r'відсутн\w+\s+(?:події|складу)'), ('closed_limitation', r'закінченн\w+\s+строк|сплив\w+\s+строк'),
                 ('granted', r'задоволен\w+\s+позов|позов\w*\s+задоволен'), ('dismissed', r'відмовлен\w+\s+у\s+(?:задоволенні|позові)')]
INTENTS = [('jui', r'невизначеніст|jui|неоднорідн|ентропі'), ('courts', r'порівня\w+\s+(?:практик\w+\s+)?суд|різн\w+\s+суд|практик\w+\s+суд'),
           ('norm_change', r'редакці|до\s+і\s+після|після\s+змін|зміни?\s+закон'), ('quality', r'якіст\w+\s+баз|скільки\s+рішень\s+у\s+базі'),
           ('stats', r'статистик|частк|відсот|скільки|як\s+часто|ймовірн|розподіл|тенденц|динамік'),
           ('similar', r'схож\w+\s+(?:справ|рішен)|аналогічн|подібн'), ('search', r'знайд|покаж|підбер|відбер|виведи|список')]
FOLLOWUP = re.compile(r'^\s*(?:а\s+тепер|тепер|лише|тільки|без\b|виключ|додай|а\s+якщо|а\s+для|а\s+в\b|а\s+у\b|уточн)', re.I)


def sample_id(filters: dict, conditions: list) -> str:
    blob = json.dumps({'f': filters, 'c': conditions}, ensure_ascii=False, sort_keys=True)
    return 'S-' + hashlib.sha256(blob.encode('utf-8')).hexdigest()[:10]



import threading as _threading
_EPH = _threading.local()      # V27.0.1: режим «без запису» для поточного потоку

_DECISION_WORDS = (r'(?:рішен\w*|справ\w*|практик\w*|постанов\w*|вирок\w*|вироки|ухвал\w*|прецедент\w*|позов\w*\s+розглянут\w*|'
                   r'ухвален\w*|винесен\w*|постановлен\w*|розглянут\w*)')
_YEAR = r'(20[0-3]\d)'
_PERIOD_RX = [
    # «рішення за 2023–2025 роки», «практика з 2022 по 2024 рік», «справи 2024 року», «рішення, ухвалені після 2023 року»
    (re.compile(_DECISION_WORDS + r'[^.;!?]{0,40}?\b(?:за|з|від)\s+(?:період\s+)?(?:з\s+)?' + _YEAR + r'\s*(?:р\.|рок\w*)?\s*'
                r'(?:[-–—]|по|до)\s*' + _YEAR, re.I), 'range'),
    (re.compile(r'\bза\s+період\s+(?:з\s+)?' + _YEAR + r'\s*(?:р\.|рок\w*)?\s*(?:[-–—]|по|до)\s*' + _YEAR, re.I), 'range'),
    (re.compile(_DECISION_WORDS + r'[^.;!?]{0,40}?\bпісля\s+' + _YEAR, re.I), 'after'),
    (re.compile(_DECISION_WORDS + r'[^.;!?]{0,40}?\b(?:до|раніше)\s+' + _YEAR + r'\s*(?:р\.|рок\w*)', re.I), 'before'),
    (re.compile(_DECISION_WORDS + r'[^.;!?]{0,40}?\b(?:починаючи\s+з|з|від)\s+' + _YEAR + r'\s*(?:р\.|рок\w*)', re.I), 'from'),
    (re.compile(r'\bза\s+' + _YEAR + r'\s*(?:р\.|рік|роки|року)', re.I), 'year'),
    (re.compile(_DECISION_WORDS + r'[^.;!?\d]{0,25}?\b(?:у|в|протягом)?\s*' + _YEAR + r'\s*(?:р\.|році|року|рік)', re.I), 'year'),
]


def date_scope(q: str, *, document: bool = False, search_period: tuple | None = None) -> dict:
    """V27.0.1-hf2: відокремити дати ПОДІЙ від ЯВНО заданого періоду пошуку рішень.

    • search_period=(from, to) — явний параметр (наприклад, поле «період» у формі) — застосовується завжди;
    • у звичайному запиті рік стає фільтром ЛИШЕ в явній конструкції про самі рішення («рішення за 2024 рік»,
      «практика з 2022 по 2024 рік», «справи, ухвалені після 2023 року»);
    • у документі (document=True, позовна заява) роки — ЗАВЖДИ дати подій; фільтром не стають.
    Повертає {'event_years', 'search_period', 'period_source', 'explicit_phrase_kind'} — без тексту документа."""
    years = sorted({int(y) for y in re.findall(r'\b(20[0-3]\d)\b', q or '')})
    out = {'event_years': [], 'search_period': None, 'period_source': None, 'explicit_phrase_kind': None}
    if search_period and (search_period[0] or search_period[1]):
        out.update(search_period=(search_period[0] or '', search_period[1] or ''), period_source='parameter')
    elif not document:
        for rx, kind in _PERIOD_RX:
            m = rx.search(q or '')
            if not m:
                continue
            ys = [int(g) for g in m.groups() if g and g.isdigit() and len(g) == 4]
            if not ys:
                continue
            if kind == 'range':
                a, b = min(ys), max(ys)
                per = (f'{a}-01-01', f'{b}-12-31')
            elif kind == 'after':
                per = (f'{ys[-1] + 1}-01-01', '')
            elif kind == 'before':
                per = ('', f'{ys[-1] - 1}-12-31')
            elif kind == 'from':
                per = (f'{ys[-1]}-01-01', '')
            else:
                per = (f'{ys[-1]}-01-01', f'{ys[-1]}-12-31')
            out.update(search_period=per, period_source='explicit_in_question', explicit_phrase_kind=kind)
            break
    used = set()
    if out['period_source'] == 'explicit_in_question':
        used = {int(x[:4]) for x in out['search_period'] if x}
    out['event_years'] = [y for y in years if y not in used] if out['period_source'] != 'explicit_in_question' else \
        [y for y in years if y not in used and not (out['explicit_phrase_kind'] in ('after', 'before'))]
    return out


class Analyst:
    def __init__(self, corpus):
        self.corpus = corpus
        self.contexts: dict[int, dict] = {}

    # ── розбір запиту ──
    def parse(self, question: str, *, owner_id: int, prev: dict | None = None, document: bool = False,
              search_period: tuple | None = None) -> dict:
        """document=True — текст узято із завантаженого документа (позовна заява): роки в ньому описують ПОДІЇ справи і
        ніколи не стають фільтром дати рішень. search_period=(from, to) — ЯВНО заданий період пошуку (параметр)."""
        fixed, fixes = self.corpus.search.corrector.correct(question)
        q = fixed
        low = q.casefold()
        intent = next((k for k, rx in INTENTS if re.search(rx, low)), 'search' if len(q) < 260 else 'similar')
        followup = bool(prev) and bool(FOLLOWUP.match(q))
        f = Filters(owner_id=owner_id)
        if followup and prev:
            f = Filters(**{k: v for k, v in prev['filters'].items() if k in Filters.__dataclass_fields__})
            f.owner_id = owner_id
        clarify = []
        cat_hits = [k for k, rx in CAT_WORDS if re.search(rx, low)]
        if cat_hits:
            f.categories = [cat_hits[0]]
        from .norms_map import norms_in
        norms = norms_in(q)                     # рівнозначні записи норми нормалізуються («130 ч.1 КУпАП», «КоАП»…)
        if norms:
            n = norms[0]
            if n.code:
                f.norm = (f'ч. {n.part} ' if n.part else '') + f'ст. {n.article} {n.code}'
                cat = cats.from_norm_code(n.code)
                if cat and not f.categories:
                    f.categories = [cat]
            else:
                f.norm = (f'ч. {n.part} ' if n.part else '') + f'ст. {n.article}'
                clarify.append(f'Уточніть кодекс для статті {n.article} (КУпАП, КК, ЦК…): без кодексу відбір буде ширшим.')
        # V27.0.1-hf2: дати ПОДІЙ (роки в описі обставин) відокремлено від ЯВНО заданого періоду пошуку рішень. Раніше
        # будь-який рік у тексті ставав жорстким фільтром дати рішень («15 лютого 2019 року шлюб розірвано» → лише
        # рішення 2019 року → 0 кандидатів у корпусі 2025–2026 рр.).
        dates = date_scope(q, document=document, search_period=search_period)
        if dates['search_period']:
            f.date_from, f.date_to = dates['search_period']
        if re.search(r'апеляційн\w+\s+(?:інстанці|суд|перегляд)|в\s+апеляції', low):
            f.instances = ['appeal']
        elif re.search(r'перш\w+\s+інстанці|місцев\w+\s+суд', low):
            f.instances = ['first']
        if re.search(r'без\s+апеляц|виключ\w*\s+апеляц', low):
            f.instances = ['first', 'cassation']
        # A prompt must never toggle synthetic training/demo records into production.
        outcome_want = [code for code, rx in OUTCOME_WORDS if re.search(rx, low)]
        conds = self._conditions(q)
        # A user describing THEIR OWN hypothetical incident is not asking for a court
        # decision which must contain every assertion from that description.  Parties'
        # competing accounts and missing evidence become relevance features, while
        # statutory/category filters remain strict. Explicit cohort searches keep MUST.
        explicit_cohort = bool(re.match(r'\s*(?:знайд\w*|покаж\w*|відбер\w*|підбер\w*|виведи|лише|тільки|виключно)\b', low))
        similarity_instruction = bool(re.match(
            r'\s*(?:знайд\w*|покаж\w*|підбер\w*)\s+(?:схож\w*|подібн\w*|аналогічн\w*)\s+(?:справ\w*|рішен\w*)', low))
        case_description = (not explicit_cohort or similarity_instruction) and len(q) >= 110 and bool(conds)
        if case_description and not followup:
            for condition in conds:
                if condition.mode == 'MUST_NOT' and condition.want == 'ev_exists':
                    # A missing piece of evidence should reward absence, not presence.
                    condition.want = 'ev_absent'
                condition.mode = 'SHOULD'
            if intent == 'search':
                intent = 'similar'
        if followup and prev:
            have = {(c['prop'], c['mode']) for c in [vars(x) for x in conds]}
            conds = [Condition(**c) for c in prev['conditions'] if (c['prop'], c['mode']) not in have] + conds
            if re.search(r'^\s*без\b', low):
                for x in conds[-1:]:
                    x.mode = 'MUST_NOT'
        if not f.categories and not f.norm and intent in ('stats', 'courts', 'jui', 'norm_change') and not conds:
            clarify.append('Уточніть вид судочинства або норму: статистика по всій базі змішує категорії з різними системами '
                           'результатів (буде показано окремо за кожною категорією).')
        if intent == 'norm_change' and not re.search(r'\d{2}\.\d{2}\.\d{4}|\d{4}-\d{2}-\d{2}', q):
            clarify.append('Вкажіть дату набрання чинності новою редакцією (напр. «з 01.01.2025»), інакше порівняння редакцій неможливе.')
        boundary = None
        m = re.search(r'(\d{2})\.(\d{2})\.(\d{4})', q)
        if m:
            boundary = f'{m.group(3)}-{m.group(2)}-{m.group(1)}'
        else:
            m = re.search(r'(\d{4}-\d{2}-\d{2})', q)
            boundary = m.group(1) if m else None
        if document:
            boundary = None                     # дата в документі — подія справи, а не межа редакцій норми
        return {'question': question, 'fixed': fixed, 'fixes': fixes, 'intent': intent, 'filters': f, 'conditions': conds,
                'clarify': clarify, 'outcome_want': outcome_want, 'boundary': boundary, 'followup': followup, 'dates': dates}

    def _conditions(self, q: str) -> list[Condition]:
        eng = self.corpus.engine
        fa = eng.analyze(q, kind='query')
        out: list[Condition] = []
        onto = eng.onto
        accuse_sent = {a.sentence for a in fa.assertions if a.source in ('prosecution_generic', 'police', 'protocol', 'prosecutor')}
        insuff = bool(re.search(r'недостатн\w*\s+доказ|не\s+було\s+(?:достатніх\s+)?доказ|бракувал\w*\s+доказ|без\s+(?:достатніх\s+)?доказ|'
                                r'не\s+доведен|недоведен', q, re.I))
        for prop, st in fa.states.items():
            if onto.role(prop) not in ('fact', 'procedure', 'argument') or prop == 'accusation':
                continue
            xs = [a for a in fa.assertions if a.proposition == prop]
            kinds = {a.kind for a in xs}
            if kinds <= {'question', 'hypothetical'}:
                continue
            accused = any(a.sentence in accuse_sent or a.source in ('prosecution_generic', 'police', 'protocol', 'prosecutor') for a in xs)
            if accused and insuff:
                want = 'unproven'
            elif st.status == 'DISPUTED':
                want = 'disputed'
            elif accused:
                want = 'claimed'
            elif st.court_finding == 'established':
                want = 'established'
            elif st.court_finding in ('not_established', 'established_negation'):
                want = 'not_established'
            elif st.status == 'DISPUTED' or (st.negative_sources and any(a.kind == 'claim' for a in xs)):
                want = 'contested'
            elif st.status == 'DENIED':
                want = 'neg'
            else:
                want = 'pos'
            out.append(Condition(prop, want, 'MUST', onto.label(prop)))
        # докази (v20.4: п'ять станів доказу) — з тристанових предикатів запиту
        from jurimetrics_ai.autonomous_engine.legal_facts import FALSE, TRUE, extract_facts
        try:
            sheet = extract_facts(q, onto, kind='query')
        except Exception:  # noqa: BLE001
            sheet = None
        if sheet is not None:
            for cid, c in onto.concepts.items():
                if c.role != 'evidence':
                    continue
                ex = sheet.value(f'{cid}.exists', family=False).value
                exm = sheet.value(f'{cid}.examined', family=False).value
                rej = sheet.value(f'{cid}.rejected', family=False).value
                if rej == TRUE:
                    out.append(Condition(cid, 'ev_rejected', 'MUST', c.label))
                elif exm == FALSE:
                    out.append(Condition(cid, 'ev_not_examined', 'MUST', c.label))
                elif exm == TRUE:
                    out.append(Condition(cid, 'ev_examined', 'MUST', c.label))
                elif ex == TRUE:
                    out.append(Condition(cid, 'ev_exists', 'MUST', c.label))
                elif ex == FALSE:
                    out.append(Condition(cid, 'ev_exists', 'MUST_NOT', c.label))
        return out

    # ── відповідь ──
    def ask(self, question: str, *, owner_id: int, mode: str = 'lightweight', official_only: bool = True,
            ephemeral: bool = False, document: bool = False, search_period: tuple | None = None,
            procedure: str | None = None) -> dict:
        """ephemeral=True (V27.0.1, аналіз завантаженого документа): ні запит, ні відповідь не записуються в історію
        (analyst_history) і журнал досліджень (research_results); контекст діалогу після відповіді не зберігається."""
        official_only = True  # mandatory for scientific/production answers
        _EPH.on = bool(ephemeral)           # по-потоково: паралельні звичайні запити не зачіпаються
        prev = self.contexts.get(owner_id)
        p = self.parse(question, owner_id=owner_id, prev=None if document else prev, document=document,
                       search_period=search_period)
        f: Filters = p['filters']
        if document and procedure and not f.categories:
            f.categories = [procedure]          # вид судочинства — з ТИПУ документа (позовна заява → цивільне), а не з тексту
        # Never allow a previous dialogue or the text of a query to silently
        # re-introduce legacy/manual/synthetic records in strict official mode.
        if official_only:
            f.levels = ['official_metadata']
            f.include_synthetic = False
        else:
            # Switching strict -> mixed must reset the inherited restriction.
            f.levels = ['official_metadata', 'manual', 'legacy']
        conds: list[Condition] = p['conditions']
        res = {'question': question, 'parsed': {'fixed': p['fixed'], 'fixes': p['fixes'], 'intent': p['intent'], 'filters': f.to_dict(),
                                                'conditions': [vars(c) for c in conds], 'followup': p['followup'],
                                                'dates': p.get('dates'), 'document': bool(document),
                                                'procedure': procedure},
               'clarify': p['clarify'], 'mode': mode, 'official_only': bool(official_only), 'created_at': now()}
        if is_smalltalk(question) and not conds:
            # GUI-тест 10.11.2026: «привіт» аналізувався проти всієї бази (мільйони записів) — тепер миттєве уточнення
            res['smalltalk'] = True
            res['conclusion'] = SMALLTALK_REPLY
            return self._finish(res, owner_id, p)
        if p['intent'] == 'quality':
            from .quality import blocking_fields, overview
            res['quality'] = overview(self.corpus.db, owner_id=owner_id)
            res['blocking'] = blocking_fields(self.corpus.db, owner_id=owner_id)
            res['conclusion'] = self._quality_text(res['quality'], res['blocking'])
            return self._finish(res, owner_id, p)
        from .diagnostics import prepare
        from .research import ResearchSearch, describe, profile_from_description
        stats_only = p['intent'] in ('stats', 'courts', 'jui', 'norm_change') and not conds
        # 0. підготовка бази: перенесення v20/v21, зіставлення норм із категоріями, обробка ще не оброблених текстів
        focus_codes = []
        if f.norm:
            from .norms_map import canonical, mapped_category_codes
            code, art, _part = canonical(f.norm)
            try:
                focus_codes = [m['category_code'] for m in mapped_category_codes(self.corpus.db, code, art)]
            except Exception:  # noqa: BLE001
                focus_codes = []
        res['preparation'] = prepare(self.corpus, budget_s=30.0 if mode != 'research' else 90.0,
                                     focus_category=f.categories[0] if f.categories else '', focus_codes=focus_codes,
                                     include_legacy=not official_only)
        # 1. аналіз ОПИСУ користувача (окремо від знайдених рішень; показується навіть за порожньої видачі)
        desc = describe(self.corpus, p['fixed']) if (len(p['fixed']) >= 40 or conds) and not stats_only else None
        res['description'] = desc
        profile = profile_from_description(desc, conds) if desc else None
        # 2. багаторівневий пошук L1–L6 з діагностикою кожного етапу
        rr = ResearchSearch(self.corpus).run(text='' if stats_only else p['fixed'], filters=f, conditions=conds, profile=profile,
                                             limit=30, cand_limit=200000 if stats_only else 20000, mode=mode)
        res['funnel'] = rr['funnel']
        res['tiers'] = {'exact': rr['exact'], 'potential': rr['potential'], 'incompatible': rr['incompatible'],
                        'n_exact': rr['n_exact'], 'n_potential': rr['n_potential'], 'n_incompatible': rr['n_incompatible'],
                        'tier5_totals': rr.get('tier5_totals')}
        st_by_key = {s_['key']: s_['n'] for s_ in rr['funnel']['stages']}
        n_filtered = st_by_key.get('norm', st_by_key.get('category', st_by_key.get('available', 0)))
        res['search'] = {'n_confirmed': rr['n_exact'], 'n_unverified': rr['n_potential'], 'n_excluded': rr['n_incompatible'],
                         'n_filtered': n_filtered, 'n_candidates': rr['n_exact'] + rr['n_potential'] + rr['n_incompatible'],
                         'fixes': p['fixes'], 'terms': rr['funnel']['terms']}
        res['hits'] = rr['exact']
        res['unverified'] = rr['potential']
        res['related'] = rr['incompatible']
        ids = rr['exact_ids']
        res['coverage'] = rr.get('coverage')
        res['sample'] = {'id': sample_id(f.to_dict(), [vars(c) for c in conds]), 'n': len(ids), 'ids': ids[:5000],
                         'ids_truncated': len(ids) > 5000, 'n_with_text': rr.get('n_exact_with_text'),
                         'coverage': rr.get('coverage'),
                         'definition': 'ТОЧНІ збіги: рішення пройшли фільтри L1–L2 (норму підтверджено текстом) і юридичну перевірку L5 '
                                       '(факти й ключові докази збігаються, суперечностей немає). Потенційно релевантні та несумісні '
                                       'рішення до вибірки й статистики не входять.'}
        res['stats'] = self._stats(ids, p)
        res['research_stats'] = rr['stats']
        res['facts'] = self._fact_profile(ids, conds)
        res['evidence'] = self._evidence_profile(ids)
        res['norms'] = self._norm_profile(ids)
        res['sources'] = [{'doc_id': h['doc_id'], 'url': h['url'], 'court': h['court'], 'date': h['date'], 'level': h['data_level'],
                           'text_level': h['text_level'], 'cause_num': h['cause_num'], 'tier': h['tier'], 'tier_uk': h['tier_uk'],
                           'status': {'exact': 'verified_match', 'potential': 'candidate', 'incompatible': 'incompatible'}[h['tier']],
                           'basis': h['basis'], 'outcome': h['outcome_label'], 'outcome_quote': h['outcome_quote']}
                          for h in (rr['exact'] + rr['potential'] + rr['incompatible'])[:60]]
        # 3. суперечності — у будь-якому режимі (Lightweight теж): в описі та між точними збігами з різними результатами
        contra = {'description': (desc or {}).get('contradictions', []), 'cases': None}
        if 2 <= len(ids) <= 2000:
            from .jui import contradiction_component
            try:
                contra['cases'] = contradiction_component(self.corpus.search, ids, max_cases=250)
            except Exception as exc:  # noqa: BLE001
                contra['cases'] = {'error': f'{type(exc).__name__}: {exc}'}
        res['contradictions'] = contra
        if p['intent'] in ('courts', 'jui', 'norm_change') or mode == 'research':
            from .jui import analyze as jui_analyze
            res['jui'] = jui_analyze(self.corpus.db, ids=ids, boundary=p['boundary'],
                                     contradiction_pairs=contra['cases'] if isinstance(contra['cases'], dict) and 'error' not in contra['cases']
                                     else None, min_court_n=5 if len(ids) < 200 else 10) if ids else None
        if p['intent'] == 'similar' and len(p['fixed']) > 120:
            res['similar'] = self.corpus.similar_to_text(p['fixed'], owner_id=owner_id, k=10,
                                                         include_synthetic=f.include_synthetic, official_only=official_only)
        res['algorithm'] = self._algorithm_text(p, rr)
        res['conclusion'] = self._conclusion(res, p)
        self._save_research(res, owner_id, rr)
        return self._finish(res, owner_id, p)

    def _save_research(self, res, owner_id, rr) -> None:
        if getattr(_EPH, 'on', False):
            return                      # V27.0.1: завантажений документ не потрапляє в журнал досліджень
        try:
            from . import VERSION
            with self.corpus.db.write() as c:
                c.execute('INSERT INTO research_results(owner_id, created_at, question, sample_id, mode, funnel, n_exact, n_potential, '
                          'n_incompatible, n_stats, stats, description_analysis, data_version, code_version) '
                          'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                          (owner_id, now(), res['question'], res['sample']['id'], res['mode'],
                           json.dumps(rr['funnel'], ensure_ascii=False, default=str), rr['n_exact'], rr['n_potential'],
                           rr['n_incompatible'], len(rr['stats_ids']), json.dumps(rr['stats'], ensure_ascii=False, default=str),
                           json.dumps(res.get('description'), ensure_ascii=False, default=str),
                           self.corpus.db.data_version() if hasattr(self.corpus.db, 'data_version') else '', VERSION))
        except Exception:  # noqa: BLE001 — збереження журналу дослідження не повинно зривати відповідь
            pass

    def _finish(self, res, owner_id, p):
        if getattr(_EPH, 'on', False):
            self.contexts.pop(owner_id, None)   # V27.0.1: без історії й без збереженого контексту
            return res
        self.contexts[owner_id] = {'filters': p['filters'].to_dict(), 'conditions': [vars(c) for c in p['conditions']]}
        keep = {k: v for k, v in res.items() if k not in ('hits', 'unverified')}
        blob = json.dumps(keep, ensure_ascii=False, default=str)
        if len(blob) > 400000:          # великі відповіді: зберігаємо скорочено, але завжди коректний JSON
            keep = {k: v for k, v in keep.items() if k not in ('jui', 'contradictions', 'similar')}
            keep['sample'] = dict(keep.get('sample') or {}, ids=(keep.get('sample') or {}).get('ids', [])[:1000], truncated=True)
            blob = json.dumps(keep, ensure_ascii=False, default=str)
        if len(blob) > 4_000_000:
            # Аудит 2026-11-09: дуже довгий опис (100 000+ символів) не повинен зривати відповідь через запис історії —
            # зберігається скорочений, але коректний JSON; повна відповідь показується користувачеві як і раніше.
            keep = {k: keep.get(k) for k in ('question', 'parsed', 'conclusion', 'sample', 'mode', 'official_only', 'created_at',
                                             'tiers5', 'data_basis') if k in keep}
            keep['question'] = (keep.get('question') or '')[:20000]
            keep['parsed'] = {k: v for k, v in (keep.get('parsed') or {}).items() if k != 'fixed'}
            keep['history_truncated'] = 'відповідь завелика для журналу — збережено скорочено'
            blob = json.dumps(keep, ensure_ascii=False, default=str)
        with self.corpus.db.write() as c:
            c.execute('INSERT INTO analyst_history(owner_id, ts, question, answer, sample_id) VALUES(?,?,?,?,?)',
                      (owner_id, now(), res['question'], blob, (res.get('sample') or {}).get('id')))
        return res

    def history(self, owner_id: int, limit: int = 50) -> list[dict]:
        return self.corpus.db.rows('SELECT id, ts, question, sample_id FROM analyst_history WHERE owner_id=? ORDER BY id DESC LIMIT ?',
                                   (owner_id, limit))

    def history_item(self, owner_id: int, hid: int) -> dict | None:
        rows = self.corpus.db.rows('SELECT * FROM analyst_history WHERE owner_id=? AND id=?', (owner_id, hid))
        if not rows:
            return None
        r = rows[0]
        r['answer'] = json.loads(r['answer'] or '{}')
        return r

    def reset(self, owner_id: int) -> None:
        self.contexts.pop(owner_id, None)

    # ── профілі вибірки ──
    def _stats(self, ids, p) -> dict:
        if not ids:
            return {'n': 0, 'status': 'Недостатньо перевірених збігів для статистики. Пошукові кандидати не входять до знаменника.'}
        rows = self.corpus.db.rows(
            f'SELECT d.category, d.data_level, o.code, o.label, o.group_code, o.verified FROM decisions d LEFT JOIN outcomes o ON '
            f'o.decision_id=d.id WHERE d.id IN ({",".join("?" * min(len(ids), 30000))})', ids[:30000])
        out = {'n': len(rows), 'by_category': {}, 'synthetic': sum(1 for r in rows if r['data_level'] == 'synthetic'),
               'verified': sum(1 for r in rows if (r['verified'] or '').startswith('expert'))}
        for cat in sorted({r['category'] or '' for r in rows}):
            rs = [r for r in rows if (r['category'] or '') == cat]
            known = [r for r in rs if r['code'] and r['code'] not in ('unknown', 'interim')]
            cnt = Counter((r['code'], r['label']) for r in known)
            mod = cats.get(cat)
            blk = {'title': mod.title if mod else (cat or 'категорію не визначено'), 'n': len(rs), 'n_known': len(known),
                   'n_unknown': len(rs) - len(known), 'outcomes': []}
            for (code, label), k in cnt.most_common():
                lo, hi = wilson(k, len(known))
                blk['outcomes'].append({'code': code, 'label': label, 'k': k, 'share': round(k / len(known), 4),
                                        'ci95': [round(lo, 4), round(hi, 4)]})
            if len(known) < 5:
                blk['status'] = f'Недостатньо даних: відомий результат лише в {len(known)} рішеннях — частки не інтерпретуються.'
            out['by_category'][cat] = blk
        return out

    def _fact_profile(self, ids, conds) -> list[dict]:
        if not ids:
            return []
        props = list(dict.fromkeys([c.prop for c in conds if not c.want.startswith('ev_')]))
        if not props:
            props = [r['proposition'] for r in self.corpus.db.rows(
                f'SELECT proposition, count(*) n FROM fact_states WHERE decision_id IN ({",".join("?" * min(len(ids), 20000))}) '
                f'GROUP BY 1 ORDER BY 2 DESC LIMIT 6', ids[:20000])]
        out = []
        for prop in props:
            rows = self.corpus.db.rows(
                f'SELECT status, evidence_sufficiency, count(*) n FROM fact_states WHERE proposition=? AND decision_id IN '
                f'({",".join("?" * min(len(ids), 20000))}) GROUP BY 1, 2', (prop, *ids[:20000]))
            total = len(ids)
            by = Counter()
            suff = Counter()
            for r in rows:
                by[r['status']] += r['n']
                suff[r['evidence_sufficiency']] += r['n']
            mentioned = sum(by.values())
            out.append({'prop': prop, 'label': self.corpus.engine.onto.label(prop), 'n': total, 'mentioned': mentioned,
                        'statuses': {k: {'k': v, 'label': STATUS_UK.get(k, k)} for k, v in by.most_common()},
                        'not_mentioned': total - mentioned, 'sufficiency': dict(suff)})
        return out

    def _evidence_profile(self, ids) -> list[dict]:
        if not ids:
            return []
        rows = self.corpus.db.rows(
            f'SELECT evidence_type, label, state, count(*) n FROM evidence_items WHERE decision_id IN ({",".join("?" * min(len(ids), 20000))}) '
            f'GROUP BY 1, 2, 3 ORDER BY 4 DESC', ids[:20000])
        by = {}
        for r in rows:
            by.setdefault(r['evidence_type'], {'label': r['label'], 'states': {}})['states'][r['state']] = r['n']
        return [{'type': k, **v} for k, v in by.items()]

    def _norm_profile(self, ids) -> list[dict]:
        if not ids:
            return []
        return self.corpus.db.rows(
            f"SELECT n.code, n.article, n.part, sum(CASE WHEN dn.role='primary' THEN 1 ELSE 0 END) AS primary_n, count(*) AS n "
            f"FROM decision_norms dn JOIN legal_norms n ON n.id=dn.norm_id WHERE dn.decision_id IN ({','.join('?' * min(len(ids), 20000))}) "
            f"GROUP BY 1, 2, 3 ORDER BY 5 DESC LIMIT 25", ids[:20000])

    # ── тексти ──
    def _algorithm_text(self, p, rr) -> list[str]:
        f: Filters = p['filters']
        fn = rr['funnel']
        lines = ['0. Підготовка бази: '+ ('без перенесення старих v20/v21 записів у режимі офіційних даних; ' if f.levels == ['official_metadata'] else 'можливе перенесення v20/v21; ') + 'зіставлення «норма → категорія '
                 'ЄДРСР» з довідника, обробка ще не оброблених текстів у межах часового бюджету.',
                 '1. Виправлення одруківок: ' + (', '.join(f'«{a}» → «{b}»' for a, b in p['fixes']) or 'не потрібне') + '.',
                 '2. Аналіз опису: твердження → джерело → докази → заперечення → висновок суду (у описі його немає — UNKNOWN).',
                 '3. Етапи пошуку (числа — фактичні, з бази):']
        for st in fn['stages']:
            n = 'пропущено' if st['n'] == -1 else st['n']
            lines.append(f'   • {st["label"]}: {n}' + (f' — {st["note"]}' if st['note'] else ''))
        lines += ['4. Умови щодо фактів (стан доведеності, НЕ текстова схожість): ' + ('; '.join(
                      f'{c.mode} {c.label}: {WANT_UK.get(c.want, c.want)}' for c in p['conditions']) or 'немає') + '.',
                  '5. L5: для кожного кандидата з обробленим текстом порівнюються норма (частина статті), факти, позиція особи, '
                  'ключові докази; висновки суду й результат беруться лише з тексту рішення.',
                  '6. L6: оцінка релевантності = 0,15·N + 0,30·F + 0,25·E + 0,15·P + 0,15·R (R — BM25, нормований) — це міра '
                  'схожості, а не ймовірність результату.',
                  '7. Статистика — лише на ТОЧНИХ збігах із визначеним результатом; 95 % ДІ Вілсона (якщо n ≥ 5); невідомі результати '
                  'поза знаменником; неоднорідність — нормована ентропія Міллера–Медоу.',
                  '8. Усі обчислення локальні; зовнішні AI-сервіси та мережа не використовувалися. ' +
                  ('Синтетичні дані ВКЛЮЧЕНО (режим DEMO).' if f.include_synthetic else 'Синтетичні дані виключено.')]
        return lines

    def _conclusion(self, res, p) -> str:
        f: Filters = p['filters']
        conds = p['conditions']
        parts = []
        if res.get('official_only'):
            n_official = self.corpus.db.scalar("SELECT count(*) FROM decisions WHERE data_level='official_metadata'") or 0
            parts.append(f'**Джерела:** режим ТІЛЬКИ офіційно підтверджених метаданих ЄДРСР ({n_official} записів у локальній базі). '
                         'Архівні 100 справ, ручні та синтетичні записи виключені з цієї вибірки. '
                         'Метадані без повного тексту НЕ містять достовірного результату справи.')
        topic = []
        if f.categories:
            topic.append(cats.get(f.categories[0]).title if cats.get(f.categories[0]) else f.categories[0])
        if f.norm:
            topic.append(f.norm)
        parts.append('**Правова проблема.** ' + (' · '.join(topic) if topic else 'норму чи вид судочинства не розпізнано — '
                                                 'виконано текстовий пошук.'))
        if p['fixes']:
            parts.append('Виправлено одруківки: ' + ', '.join(f'«{a}» → «{b}»' for a, b in p['fixes']) + '.')
        desc = res.get('description')
        if desc:
            fl = []
            for fx in desc['facts']:
                bits = [f'{fx["label"]} — {fx["status_uk"]}']
                if fx['positive_sources']:
                    bits.append('стверджує: ' + ', '.join(fx['positive_sources']))
                if fx['admitted_by']:
                    bits.append('підтверджує сама особа: ' + ', '.join(fx['admitted_by']))
                if fx['negative_sources']:
                    bits.append('заперечує: ' + ', '.join(fx['negative_sources']))
                if fx['supporting_evidence']:
                    bits.append('підтверджено (за описом): ' + ', '.join(fx['supporting_evidence']))
                bits.append('висновок суду: невідомо')
                fl.append('; '.join(bits))
            parts.append('**Ваш опис.** ' + (' | '.join(fl) if fl else 'юридично значущих тверджень не розпізнано.') +
                         (' Суперечностей в описі немає.' if desc['no_contradictions'] else
                          ' Суперечності: ' + ' '.join(desc['contradictions'])))
        fn = res['funnel']
        stg = {x['key']: x for x in fn['stages']}
        chain = ' → '.join(f'{x["n"]}' for x in fn['stages'] if x['n'] != -1 and x['key'] not in ('verified', 'final', 'text_candidates', 'semantic'))
        t = res['tiers']
        parts.append(f'**Вибірка {res["sample"]["id"]}.** Етапи відбору: {chain}. Точні збіги: {t["n_exact"]}; потенційно релевантні: '
                     f'{t["n_potential"]}; юридично несумісні: {t["n_incompatible"]}. Оцінка релевантності L6 не є оцінкою ймовірності '
                     f'результату. ' + stg['semantic']['note'])
        for d in fn.get('diagnosis') or []:
            parts.append('**Діагностика.** ' + d)
        prep = res.get('preparation') or {}
        for n_ in prep.get('notes', []):
            parts.append('Підготовка бази: ' + n_)
        rs = res.get('research_stats') or {}
        if not rs.get('n_known'):
            parts.append('**Висновок.** ' + (rs.get('status') or 'Статистику не обчислено.') +
                         ' Це не означає, що таких рішень немає в реєстрі, — лише що в цій базі немає точних збігів із визначеним '
                         'результатом.')
        else:
            rows = rs['outcomes'][:5]
            if rs['n_known'] >= 5:
                txt = '; '.join(f'{o["label"]} — {o["k"]} з {o["n"]} ({o["share"]:.0%}, 95 % ДІ {o["ci95"][0]:.0%}–{o["ci95"][1]:.0%})'
                                for o in rows)
            else:
                txt = '; '.join(f'{o["label"]} — {o["k"]} з {o["n"]}' for o in rows) + f'. {rs.get("status", "")}'
            parts.append(f'**Встановлені результати (лише точні збіги з визначеним результатом).** {txt}. Невідомий результат у {rs["n_unknown"]} '
                         f'точних збігах (поза знаменником). Спосіб визначення результатів: ' +
                         ', '.join(f'{k}: {v}' for k, v in rs.get('verification', {}).items()) + '. ' + rs.get('disclaimer', ''))
            h = rs.get('heterogeneity') or {}
            if h.get('entropy_mm_normalized') is not None:
                parts.append(f'**Неоднорідність результатів.** H_MM = {h["entropy_mm_normalized"]:.3f} ({h["interpretation"]}).')
        st = res['stats']
        if st.get('synthetic'):
            parts.append(f'⚠ {st["synthetic"]} з {st["n"]} рішень — СИНТЕТИЧНІ контрольні дані: висновок перевіряє логіку програми, а не '
                         f'реальну практику.')
        ex = (res['tiers']['exact'] or [])[:3]
        if ex:
            parts.append('**Найближчі точні збіги.** ' + ' | '.join(
                f'{h["doc_id"]} ({h["court"] or "суд —"}, {h["date"] or "дата —"}): {h["outcome_label"]}; схоже — '
                f'{"; ".join(h["similar"][:3])}' + (f'; відмінності — {"; ".join(h["different"][:2])}' if h['different'] else '')
                for h in ex))
        missing = list((desc or {}).get('missing', []))
        info = fn['info']
        if info['with_text'] == 0:
            missing.append('У базі немає повних текстів рішень — факти, докази й результати знайдених справ невідомі.')
        if t['n_potential'] and not t['n_exact']:
            missing.append('Потенційно релевантні рішення не перевірені за фактами (немає обробленого тексту або факт не згадано).')
        parts.append('**Що встановлено:** лише те, що суд встановив у тексті рішення, і реквізити з офіційних метаданих. '
                     '**Що невідомо / чого бракує:** ' + (' '.join(missing) if missing else 'суттєвих прогалин не виявлено.'))
        if res['clarify']:
            parts.append('**Потрібне уточнення:** ' + ' '.join(res['clarify']))
        return '\n\n'.join(parts)

    @staticmethod
    def _quality_text(ov, blocking) -> str:
        lines = [f'**База:** {ov["total"]} рішень; офіційні метадані — {ov["confirmed_sources"]}; з повним текстом — {ov["with_text"]}; '
                 f'з визначеним результатом — {ov["classified"]}; перевірено експертом — {ov["expert_outcomes"]}.']
        for b in blocking[:6]:
            lines.append(f'• {b["field"]}: бракує в {b.get("missing", 0)} ({b.get("share", 0):.0%}) — {b["impact"]}')
        return '\n'.join(lines)
