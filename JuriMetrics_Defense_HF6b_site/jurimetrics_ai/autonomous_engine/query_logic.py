"""v20.4 — формалізація природномовного запиту в структуровані умови та доказова перевірка рішень.

Модальності умов:
  MUST      — обов'язкова умова: рішення входить до вибірки, лише якщо умову ПІДТВЕРДЖЕНО фрагментом тексту;
  MUST_NOT  — заборонена умова: рішення виключається, якщо її виконано (а невідоме — не підтверджує відсутності);
  SHOULD    — бажана ознака: впливає лише на ранжування, ніколи не відбирає;
  UNKNOWN   — стан, який сам користувач назвав невстановленим: показується, але не фільтрує.

Оцінка кожної умови для рішення: met (виконано) · not_met (не виконано) · unknown (невідомо).
UNKNOWN ніколи не ототожнюється з FALSE: рішення з невідомою обов'язковою ознакою не проходить суворий
фільтр — воно потрапляє до окремого списку «неперевірені кандидати» з попередженням.

Обов'язкові умови застосовуються ДО ранжування; висока схожість не замінює невиконану умову.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

from .legal_facts import (BARE_MENTION, FALSE, TRUE, UNKNOWN, VALUE_UK, FactSheet, LegalClaim, condition_text, extract_facts,
                          predicate_label)
from .ontology import Ontology
from .text import split_sentences

MUST, MUST_NOT, SHOULD, UNKNOWN_MOD = 'MUST', 'MUST_NOT', 'SHOULD', 'UNKNOWN'
MODALITY_UK = {MUST: 'обов’язково', MUST_NOT: 'заборонено', SHOULD: 'бажано', UNKNOWN_MOD: 'стан не встановлено'}
STATUS_UK = {'met': 'виконано', 'not_met': 'не виконано', 'unknown': 'невідомо'}
VERDICT_UK = {'confirmed': 'підтверджений збіг', 'unverified': 'неперевірений кандидат', 'excluded': 'не відповідає умовам'}

_STRICT_WORDS = re.compile(r"\b(?:виключно|лише|тільки|обов[’']?язково|строго|суворо|винятково|только|исключительно|обязательно|"
                           r"строго|only|exclusively|strictly|must)\b", re.I)
_SHOULD_WORDS = re.compile(r"\b(?:бажано|переважно|по\s+можливості|якщо\s+можливо|краще,?\s+якщо|желательно|предпочтительно|"
                           r"по\s+возможности|preferably|ideally|if\s+possible)\b", re.I)
_RELATIVE = re.compile(r"(?:,|\b)\s*(?:у|в)\s+(?:яких|якій|якому|которых|которой|котрих)\b|\bде\b|\bгде\b|\bколи\b|\bщоб\b|"
                       r"\bwhere\b|\bin\s+which\b|\bwhich\b|\bthat\b|\bз\s+(?:умовою|ознакою)\b", re.I)
_EXCLUDE = re.compile(r"\b(?:не\s+(?:включай|включайте|включати|враховуй|враховуйте|показуй|показуйте|бери|беріть|додавай|додавайте)|"
                      r"виключи|виключіть|виключити|відкинь|відкиньте|прибери|приберіть|відфільтруй|відфільтруйте|"
                      r"окрім|крім|за\s+винятком|без\s+(?:рішень|справ|тих)|исключи|исключите|не\s+включай|не\s+показывай|"
                      r"убери|уберите|кроме|exclude|omit|except|without\s+(?:decisions|cases))\b", re.I)
_REMOVE = re.compile(r"\b(?:прибери|приберіть|зніми|зніміть|скасуй|скасуйте|видали|видаліть|не\s+враховуй|не\s+враховуйте|"
                     r"забудь|убери|уберите|отмени|remove|drop)\b(?:\s+\S+){0,2}?\s+(?:умов\w*|критері\w*|обмеженн\w*|фільтр\w*|"
                     r"условие|condition|filter)\b(?:\s+(?:про|щодо|о|об|about|on))?(?P<what>[^.!?]*)", re.I)
_META_UNKNOWN = re.compile(
    r"(?:факт\w*\s+|стан\w*\s+|питанн\w*\s+|інформаці\w*\s+(?:про|щодо)\s+)?"
    r"(?P<what>недосліджен\w*|дослідженн\w*|перегляд\w*|наявн\w*|існуванн\w*|відсутн\w*|недопустим\w*|допустим\w*|"
    r"відхиленн\w*|відмов\w*|исследовани\w*|наличи\w*)"
    r"(?:\s+[\w'’-]+){0,4}?\s+(?P<unk>невідом\w*|не\s+встановлен\w*|не\s+визначен\w*|не\s+зазначен\w*|не\s+відомий|неясн\w*|"
    r"неизвестн\w*|не\s+установлен\w*|unknown)", re.I)
_WHAT_MAP = [(re.compile(r'^недосліджен', re.I), 'not_examined'), (re.compile(r'^(?:дослідженн|перегляд|исследовани)', re.I), 'examined'),
             (re.compile(r'^(?:наявн|існуванн|відсутн|наличи)', re.I), 'exists'),
             (re.compile(r'^(?:недопустим|допустим|відхиленн)', re.I), 'rejected'), (re.compile(r'^відмов', re.I), 'refusal')]
_REMOVE_LAST = re.compile(r"\b(?:останн\w*|попередн\w*|щойно\s+додан\w*|последн\w*|предыдущ\w*|last|previous)\b", re.I)
_REMOVE_ALL = re.compile(r"\b(?:всі|усі|всіх|усіх|все|всех|all)\b", re.I)
_WHAT_IF = re.compile(r"^\s*(?:а|і|ну|тоді)?\s*(?:якщо|коли|що\s+як|а\s+що\s+як|если|а\s+если|what\s+if)\b", re.I)
_MIN_WEIGHT = 0.4          # загальні слова-контексти («водій», «зупинка») не стають умовами


@dataclass
class Condition:
    id: str
    modality: str              # MUST | MUST_NOT | SHOULD | UNKNOWN
    kind: str                  # norm | fact
    predicate: str
    expected: str              # TRUE | FALSE | UNKNOWN
    label: str
    quote: str = ''            # фрагмент ЗАПИТУ, з якого виведено умову
    start: int = 0
    end: int = 0
    origin: str = 'criterion'  # criterion (умова пошуку) | case (опис вашої справи) | context (з попередньої репліки)
    turn: int = 0
    note: str = ''

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def family(self) -> str:
        """Ключ для заміни умов у діалозі: examined і not_examined — одна обставина."""
        p = self.predicate
        if p.endswith('.not_examined') or p.endswith('.examined'):
            return p.rsplit('.', 1)[0] + '.exam'
        return p

    @property
    def filtering(self) -> bool:
        return self.modality in (MUST, MUST_NOT)


@dataclass
class StructuredQuery:
    conditions: list[Condition] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)          # що НЕ стало умовою і чому (згадки понять тощо)
    removed: list[str] = field(default_factory=list)        # умови, зняті користувачем у діалозі
    conflicts: list[str] = field(default_factory=list)      # v20.5: суперечливі умови, зняті автоматично (з поясненням)

    @property
    def strict(self) -> bool:
        """Суворий режим: є обов'язкові / заборонені умови щодо фактів (норма сама по собі — звичайний фільтр метаданих)."""
        return any(c.filtering and c.kind == 'fact' for c in self.conditions)

    def by_modality(self, *mods: str) -> list[Condition]:
        return [c for c in self.conditions if c.modality in mods]

    def signature(self) -> str:
        items = sorted((c.modality, c.kind, c.predicate, c.expected) for c in self.conditions if c.modality != SHOULD
                       and c.modality != UNKNOWN_MOD)
        return json.dumps(items, ensure_ascii=False)

    def to_dict(self) -> dict:
        return {'conditions': [c.to_dict() for c in self.conditions], 'notes': self.notes, 'removed': self.removed,
                'conflicts': self.conflicts, 'strict': self.strict}

    @classmethod
    def from_dict(cls, data: dict | None) -> 'StructuredQuery':
        data = data or {}
        conds = [Condition(**{k: v for k, v in c.items() if k in Condition.__dataclass_fields__})
                 for c in data.get('conditions', []) if isinstance(c, dict)]
        return cls(conds, list(data.get('notes') or []), list(data.get('removed') or []), list(data.get('conflicts') or []))

    def summary_lines(self) -> list[str]:
        out = []
        for mod in (MUST, MUST_NOT, SHOULD, UNKNOWN_MOD):
            cs = [c for c in self.conditions if c.modality == mod and (mod != SHOULD or c.origin != 'case')]
            if cs:
                out.append(f'{mod} ({MODALITY_UK[mod]}): ' + '; '.join(f'[{c.id}] {c.label}' for c in cs))
        case = [c for c in self.conditions if c.modality == SHOULD and c.origin == 'case']
        if case:
            out.append('Ознаки вашої справи (лише для ранжування схожості): ' + '; '.join(c.label for c in case[:10]))
        return out


# ───────────────────────────── формалізація ─────────────────────────────
def _norm_condition(u, turn: int) -> Condition | None:
    pn = u.primary_norm
    if not pn or not pn.article:
        return None
    start = getattr(pn, 'start', 0) or 0
    end = getattr(pn, 'end', 0) or 0
    quote = u.prompt[start:end] if 0 <= start < end <= len(u.prompt) else (pn.text or pn.label())
    return Condition('N1', MUST, 'norm', 'norm', TRUE, f'норма: {pn.label()}', quote, start, end, 'criterion', turn,
                     'норма прямо зазначена в запиті' + ('' if pn.part else '; частину не вказано — підходить будь-яка частина'))


def _in_spans(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans or [])


def formalize(u, onto: Ontology, *, context: 'StructuredQuery | None' = None, context_evidence: list[str] | None = None,
              sheet: FactSheet | None = None) -> tuple['StructuredQuery', FactSheet]:
    """Запит (Understanding) → структуровані умови. Повертає також FactSheet запиту (усі твердження з цитатами)."""
    prompt = u.prompt or ''
    turn = getattr(u, 'dialog_turn', 0) or 0
    if sheet is None:
        sheet = extract_facts(prompt, onto, kind='prompt', context_evidence=context_evidence)
    sq = StructuredQuery()
    nc = _norm_condition(u, turn)
    req_spans = [tuple(x) for x in (getattr(u, 'request_spans', None) or [])]
    sents = split_sentences(prompt)

    def sentence_of(pos: int) -> tuple[int, int]:
        return next(((a, b) for a, b in sents if a <= pos < b), (0, len(prompt)))

    # 1) мета-умови «де факт недослідження невідомий»
    meta_spans = []
    metas: list[Condition] = []
    for m in _META_UNKNOWN.finditer(prompt):
        what = m.group('what')
        attr = next((a for rx, a in _WHAT_MAP if rx.match(what)), '')
        if not attr:
            continue
        sa, sb = sentence_of(m.start())
        seg_claims = [c for c in sheet.claims if sa <= c.start < sb and onto.role(c.concept) == 'evidence']
        cid = ''
        if seg_claims:
            cid = seg_claims[0].concept
        else:
            before = [c for c in sheet.claims if c.start < m.start() and onto.role(c.concept) == 'evidence']
            if before:
                cid = before[-1].concept
            elif context_evidence:
                cid = context_evidence[-1]
            elif context is not None:
                ev = [c.predicate.split('.')[0] for c in context.conditions if '.' in c.predicate]
                cid = ev[-1] if ev else ''
        if attr == 'refusal':
            pred = 'refusal_exam'
        elif cid:
            pred = f'{cid}.{attr}'
        else:
            continue
        excl = bool(_EXCLUDE.search(prompt[sa:m.start()])) or bool(_STRICT_WORDS.search(prompt[sa:sb]))
        in_req = _in_spans(m.start(), req_spans) or excl
        modality = MUST_NOT if in_req else UNKNOWN_MOD
        label = condition_text(pred, UNKNOWN, onto)
        label = (f'виключити рішення, де {label}' if modality == MUST_NOT else label)
        metas.append(Condition('', modality, 'fact', pred, UNKNOWN, label, prompt[m.start():m.end()], m.start(), m.end(),
                               'criterion' if in_req else 'case', turn,
                               'стан має бути ВСТАНОВЛЕНИЙ (так або ні) — невідоме виключається' if modality == MUST_NOT else
                               'ви вказали, що стан невідомий — це не фільтр'))
        meta_spans.append((sa if excl else m.start(), m.end()))

    # команди «прибери / зніми умову …» редагують наявні умови й самі нових умов не створюють
    meta_spans += [(m.start(), m.end()) for m in _REMOVE.finditer(prompt)]
    # 2) твердження запиту → умови
    seen: dict[tuple, Condition] = {}
    handled = {(c.concept, c.sentence) for c in sheet.claims if c.predicate.endswith(('.examined', '.rejected'))
               and c.modality != 'implied'}
    handled |= {(c.concept.split('.')[0], c.sentence) for c in sheet.claims if c.predicate.endswith(('.examined', '.rejected'))}
    rejected_sents = {c.sentence for c in sheet.claims if c.predicate.endswith('.rejected')}
    for c in sheet.claims:
        at = c.at if c.at_end else c.start
        if any(a <= at < b for a, b in meta_spans):
            continue
        con = onto.get(c.concept)
        if con is None or con.role == 'reasoning':
            continue
        origin = 'criterion' if (_in_spans(at, req_spans) or _criterion_item(u, c)) else 'case'
        if c.modality == 'implied':
            continue
        if (c.modality == 'mention' and c.value == UNKNOWN and origin == 'criterion' and c.predicate.endswith('.exists')
                and c.note.startswith('лише згадка')):
            # «рішення, у яких згадується відеозапис» — умова про ЗГАДКУ в тексті, а не про наявність доказу
            c = LegalClaim(**{**c.to_dict(), 'predicate': c.concept + '.mentioned', 'value': TRUE, 'modality': 'asserted',
                              'note': 'умова про згадку в тексті рішення (не про наявність доказу)'})
        if c.modality == 'mention' and c.value == UNKNOWN:
            note = f'«{c.quote[:80]}»: {c.note or "лише згадка поняття"} — не стало умовою.'
            if note not in sq.notes:
                sq.notes.append(note)
            continue
        if con.weight < _MIN_WEIGHT and '.' not in c.predicate:
            continue
        sa, sb = sentence_of(at)
        sent_text = prompt[sa:sb]
        local = prompt[sa:at]
        excl_ctx = origin == 'criterion' and bool(_EXCLUDE.search(local))
        # «Не включай рішення, де відеозапис визнано недопустимим»: забороняється саме дія суду, а не наявність доказу
        if c.predicate.endswith('.exists') and (c.concept, c.sentence) in handled and (
                excl_ctx or c.value == UNKNOWN or c.note == BARE_MENTION):
            continue        # «суд не дослідив відеозапис»: наявність лише передбачається дією суду — не окрема умова
        if con.role == 'argument' and c.sentence in rejected_sents and c.concept in ('arg_inadmissible',):
            continue
        pred, expected = c.predicate, c.value
        if expected == UNKNOWN and c.raw in (TRUE, FALSE) and origin == 'criterion' and _WHAT_IF.search(sent_text):
            # «А якщо суд переглянув відеозапис?» — уточнення умови пошуку в діалозі, а не питання про факт
            expected = c.raw
        if pred.endswith('.examined') and expected == FALSE:
            pred, expected = pred[:-len('.examined')] + '.not_examined', TRUE
        if expected == UNKNOWN:
            if c.modality in ('hypothetical', 'question') and origin == 'case':
                modality = UNKNOWN_MOD
            else:
                continue          # «чи був відеозапис?» у запиті — питання, а не умова
        elif origin == 'criterion':
            if excl_ctx:
                modality = MUST_NOT
            elif _SHOULD_WORDS.search(sent_text):
                modality = SHOULD
            elif con.role == 'argument' and not _STRICT_WORDS.search(sent_text):
                modality = SHOULD
            elif _STRICT_WORDS.search(sent_text) or _RELATIVE.search(local) or _is_strict_item(u, c):
                modality = MUST
            elif context is not None and (_WHAT_IF.search(sent_text) or re.match(r'^\s*(?:а|і|й|та|ще|також)\b', sent_text, re.I)):
                # v20.5: уточнення в діалозі («А якщо суд переглянув відеозапис?», «А суд його не дослідив») звужує пошук
                modality = MUST
            else:
                modality = SHOULD
        else:
            modality = SHOULD
        label = condition_text(pred, expected, onto)
        if modality == MUST_NOT:
            label = f'виключити рішення, де {label}'
        key = (pred, origin)
        cond = Condition('', modality, 'fact', pred, expected, label, c.quote, c.start, c.end, origin, turn,
                         c.note if c.note else '')
        cond._at = at  # noqa: SLF001 — лише для впорядкування
        prev = seen.get(key)
        if prev is None or _rank(cond) > _rank(prev):
            seen[key] = cond
    conds = list(seen.values()) + metas
    # 3) контекст діалогу: попередні умови зберігаються, нові з тим самим предикатом мають пріоритет
    removed: list[str] = []
    if context is not None:
        matches = list(_REMOVE.finditer(prompt))
        removable = [c for c in context.conditions if c.kind != 'norm' and c.origin in ('criterion', 'context')]
        drop_ids: set[str] = set()
        remove_what = []
        for m in matches:
            full = m.group(0)
            if _REMOVE_LAST.search(full):
                # «Прибери останню умову» — лише умову(и), додану(і) в останній репліці, де вони з'являлися
                if removable:
                    # остання = з найпізнішої репліки, а серед умов однієї репліки — остання в переліку (одна умова)
                    last = max(c.turn for c in removable)
                    drop_ids.add([c for c in removable if c.turn == last][-1].id)
            elif _REMOVE_ALL.search(full):
                drop_ids |= {c.id for c in removable}
            else:
                remove_what.append(m.group('what') or '')
        new_fams = {c.family for c in conds if c.origin == 'criterion'}
        kept = []
        for old in context.conditions:
            if old.kind == 'norm':
                continue
            if old.id in drop_ids or any(_matches_removal(old, w, onto) for w in remove_what):
                removed.append(old.label)
                continue
            if old.family in new_fams:
                # уточнення тієї самої обставини: нове значення замінює старе, обов'язковість зберігається
                for c in conds:
                    if c.family == old.family and c.origin == 'criterion' and old.modality in (MUST, MUST_NOT) and \
                            c.modality == SHOULD and not _SHOULD_WORDS.search(prompt):
                        c.modality = old.modality
                        c.note = (c.note + '; ' if c.note else '') + 'замінює попередню умову діалогу [' + old.id + ']'
                continue
            if old.origin == 'case' and any(c.origin == 'case' for c in conds):
                if any(c.predicate == old.predicate for c in conds):
                    continue
            kept.append(Condition(**{**old.to_dict(), 'origin': 'context' if old.origin == 'criterion' else old.origin}))
        conds = kept + conds
        if nc is None:
            old_norm = next((c for c in context.conditions if c.kind == 'norm'), None)
            if old_norm is not None:
                nc = Condition(**old_norm.to_dict())
    if nc is not None:
        conds.insert(0, nc)
    conds, conflicts = _resolve_conflicts(conds, onto)
    sq.conflicts = conflicts
    # ідентифікатори
    order = {MUST: 0, MUST_NOT: 1, SHOULD: 2, UNKNOWN_MOD: 3}
    conds.sort(key=lambda c: (c.kind != 'norm', order.get(c.modality, 9), c.origin == 'case', getattr(c, '_at', c.start),
                              not c.predicate.endswith('.exists')))
    for i, c in enumerate(conds, start=1):
        c.id = f'K{i}'
    sq.conditions = conds
    sq.removed = removed
    return sq, sheet


def _requires_existence(c: Condition) -> bool:
    """Умова, яка логічно передбачає наявність доказу (суд дослідив / не дослідив / відхилив — TRUE)."""
    return c.kind == 'fact' and c.modality == MUST and c.expected == TRUE and \
        c.predicate.endswith(('.examined', '.not_examined', '.rejected'))


def _resolve_conflicts(conds: list[Condition], onto: Ontology) -> tuple[list[Condition], list[str]]:
    """v20.5: суперечливі обов'язкові умови не накопичуються. Новіша умова (пізніша репліка) має пріоритет; старішу
    знято з поясненням. Однакова «свіжість» — обидві лишаються, але додається попередження (вибірка буде порожньою)."""
    notes: list[str] = []
    drop: set[int] = set()
    hard = [(i, c) for i, c in enumerate(conds) if c.kind == 'fact' and c.modality in (MUST, MUST_NOT)]
    for ai_, a in hard:
        for bi, b in hard:
            if ai_ >= bi or ai_ in drop or bi in drop:
                continue
            ca, cb = a.predicate.split('.')[0], b.predicate.split('.')[0]
            clash = ''
            if a.predicate == b.predicate and a.modality == b.modality and a.expected != b.expected:
                clash = 'різні значення однієї обставини'
            elif a.predicate == b.predicate and a.expected == b.expected and {a.modality, b.modality} == {MUST, MUST_NOT}:
                clash = 'та сама обставина одночасно обов’язкова і заборонена'
            elif ca == cb and a.family == b.family and a.family.endswith('.exam') and a.modality == b.modality == MUST and \
                    a.expected == b.expected == TRUE and a.predicate != b.predicate:
                clash = 'суд не може одночасно дослідити й не дослідити доказ'
            else:
                for x, y in ((a, b), (b, a)):
                    if x.predicate.endswith('.exists') and x.modality == MUST and x.expected == FALSE and \
                            y.predicate.split('.')[0] == x.predicate.split('.')[0] and _requires_existence(y):
                        clash = 'дія суду з доказом передбачає його наявність, а інша умова вимагає його відсутності'
            if not clash:
                continue
            older, newer = (ai_, bi) if (a.turn, ai_) < (b.turn, bi) else (bi, ai_)
            if conds[older].turn == conds[newer].turn:
                notes.append(f'Умови «{conds[older].label}» і «{conds[newer].label}» суперечать одна одній ({clash}) — '
                             'жодне рішення не може їм відповідати. Уточніть запит.')
                continue
            drop.add(older)
            notes.append(f'Умову «{conds[older].label}» знято: вона суперечить новішій умові «{conds[newer].label}» ({clash}).')
    return [c for i, c in enumerate(conds) if i not in drop], notes


def _rank(c: Condition) -> int:
    return {MUST: 3, MUST_NOT: 3, SHOULD: 1, UNKNOWN_MOD: 0}.get(c.modality, 0)


def _is_strict_item(u, claim: LegalClaim) -> bool:
    """Ознаки, які розуміння v20.3 вже позначило як «лише ті, де …» (strict)."""
    for it in getattr(u, 'items', []) or []:
        if getattr(it, 'strict', False) and it.concept == claim.concept:
            return True
    return False


def _criterion_item(u, claim: LegalClaim) -> bool:
    """Розуміння позначило ознаку в цьому реченні як критерій відбору («Тепер лише ті, де …»)."""
    for it in getattr(u, 'items', []) or []:
        if it.origin == 'criterion' and it.sentence == claim.sentence and (
                it.concept == claim.concept or claim.concept in _family(it.concept)):
            return True
    return False


def _family(concept: str) -> set:
    return {concept}


def _matches_removal(cond: Condition, what: str, onto: Ontology) -> bool:
    w = (what or '').casefold()
    if not w.strip():
        return cond.origin in ('criterion', 'context') and cond.filtering
    concept = cond.predicate.split('.')[0]
    label = onto.label(concept).casefold()
    stems = [x[:5] for x in re.findall(r"[\w'’]{4,}", label)]
    if any(s and s in w for s in stems):
        return True
    if ('дослідж' in w or 'перегляд' in w) and cond.family.endswith('.exam'):
        return True
    if ('допустим' in w or 'відхил' in w) and cond.predicate.endswith('.rejected'):
        return True
    if ('наявн' in w or 'існуван' in w) and cond.predicate.endswith('.exists'):
        return True
    return False


def conditions_from_items(u, onto: Ontology) -> 'StructuredQuery':
    """Повторний аналіз після редагування активного контексту: умови синхронізуються з відредагованими ознаками.

    Нічого не вигадується: умова лишається, лише якщо відповідна ознака лишилася в контексті; змінений статус
    ознаки змінює очікуване значення умови; ознака «лише такі» (strict) без умови стає обов'язковою умовою."""
    base = StructuredQuery.from_dict(getattr(u, 'conditions', None) or {})
    items = {}
    for it in u.items:
        items.setdefault(it.concept, it)
    conds: list[Condition] = []
    turn = getattr(u, 'dialog_turn', 0) or 0
    handling = {'not_examined': ('not_examined', TRUE), 'inadmissible': ('rejected', TRUE)}
    for c in base.conditions:
        if c.kind == 'norm':
            if u.primary_norm and u.primary_norm.article:
                c.label = f'норма: {u.primary_norm.label()}'
                conds.append(c)
            continue
        concept = c.predicate.split('.')[0]
        it = items.get(concept)
        if it is None:
            base.removed.append(c.label)
            continue
        attr = c.predicate.split('.', 1)[1] if '.' in c.predicate else ''
        if attr in ('', 'exists'):
            exp = {'asserted': TRUE, 'negated': FALSE}.get(it.status)
            if exp is None:
                base.removed.append(c.label)
                continue
            if c.expected != UNKNOWN and exp != c.expected:
                c.expected = exp
                c.label = condition_text(c.predicate, exp, onto)
                if c.modality == MUST_NOT:
                    c.label = f'виключити рішення, де {c.label}'
                c.note = 'змінено вручну в активному контексті'
        elif attr in ('examined', 'not_examined', 'rejected') and c.expected != UNKNOWN:
            want = handling.get(getattr(it, 'qualifier', '') or '')
            if it.status == 'negated':
                base.removed.append(c.label)          # доказ позначено відсутнім — дії суду з ним не перевіряються
                continue
            if want and (attr, c.expected) != want:
                c.predicate, c.expected = f'{concept}.{want[0]}', want[1]
                c.label = condition_text(c.predicate, c.expected, onto)
                c.note = 'змінено вручну в активному контексті'
        conds.append(c)
    # стан «є, але не досліджено» / «визнано недопустимим», заданий вручну для ознаки «лише такі», — окрема умова
    have_pred = {c.predicate for c in conds}
    for it in u.items:
        want = handling.get(getattr(it, 'qualifier', '') or '')
        if want and getattr(it, 'strict', False) and it.status == 'asserted':
            pred = f'{it.concept}.{want[0]}'
            if pred not in have_pred and not any(p.startswith(it.concept + '.') and p.endswith(('examined', 'rejected'))
                                                 for p in have_pred):
                conds.append(Condition('', MUST, 'fact', pred, want[1], condition_text(pred, want[1], onto), it.text, 0, 0,
                                       'criterion', turn, 'з відредагованого контексту'))
    have = {c.predicate.split('.')[0] for c in conds}
    for it in u.items:
        if not getattr(it, 'strict', False) or it.status not in ('asserted', 'negated') or it.concept in have:
            continue
        con = onto.get(it.concept)
        if con is None:
            continue
        pred = f'{it.concept}.exists' if con.role == 'evidence' else it.concept
        exp = TRUE if it.status == 'asserted' else FALSE
        conds.append(Condition('', MUST, 'fact', pred, exp, condition_text(pred, exp, onto), it.text, 0, 0, 'criterion', turn,
                               'з відредагованого контексту («лише такі»)'))
    if u.primary_norm and u.primary_norm.article and not any(c.kind == 'norm' for c in conds):
        nc = _norm_condition(u, turn)
        if nc is not None:
            conds.insert(0, nc)
    for i, c in enumerate(conds, start=1):
        c.id = f'K{i}'
    base.conditions = conds
    return base


# ───────────────────────────── перевірка рішення ─────────────────────────────
def completeness_info(row: dict, prof=None) -> dict:
    tl = int(row.get('text_len') or 0)
    level = 'full_text' if tl >= 600 else ('short' if tl > 0 else 'metadata')
    sections = bool(getattr(prof, 'sections_found', False)) if prof is not None else False
    label = {'full_text': 'повний текст', 'short': 'короткий текст / анотація', 'metadata': 'лише метадані'}[level]
    if level == 'full_text' and not sections:
        label += ' (структуру рішення не розпізнано)'
    return {'level': level, 'text_len': tl, 'sections_found': sections, 'label': label}


def source_info(row: dict, prof=None) -> dict:
    """Реквізити й походження рішення. Відсутні поля НЕ заповнюються: порожній рядок → «не вказано» в інтерфейсі.
    v20.5: інстанція, норма, результат, статус перевірки, узгодженість номера документа й посилання."""
    from .importer import source_link_check
    from .outcomes import OUTCOME_LABELS
    from .storage import VERIFICATION_UK
    pn = (getattr(prof, 'primary_norm', None) or {}) if prof is not None else {}
    code = pn.get('code') or row.get('primary_code') or ''
    art = pn.get('article') or row.get('primary_article') or ''
    part = pn.get('part') or row.get('primary_part') or ''
    norm = ((f'ч. {part} ' if part else '') + f'ст. {art} {code}').strip() if art else ''
    outcome = ''
    if prof is not None:
        o = prof.outcome_obj
        outcome = '' if o.code == 'unknown' else o.label
    elif row.get('outcome_group') and row.get('outcome_group') != 'unknown':
        outcome = OUTCOME_LABELS.get(row['outcome_group'], row['outcome_group'])
    ver = row.get('verification') or ''
    link = source_link_check(row.get('doc_id') or '', row.get('source_url') or '')
    is_demo = bool(row.get('is_demo') or ver == 'demo')
    return {'case_number': row.get('case_number') or '', 'doc_id': row.get('doc_id') or '', 'court': row.get('court') or '',
            'date': row.get('decision_date') or '', 'instance': {'first': 'перша', 'appeal': 'апеляційна',
                                                                 'cassation': 'касаційна'}.get(row.get('instance') or '', ''),
            'norm': norm, 'outcome': outcome, 'url': row.get('source_url') or '',
            'source_name': row.get('source_name') or '', 'verification': ver,
            'verification_uk': 'ДЕМО (синтетичний приклад)' if is_demo else VERIFICATION_UK.get(ver, ver or 'не перевірено'),
            'link_status': link['status'], 'link_note': link['note'], 'is_demo': is_demo,
            'source_checked': ver in ('source_checked', 'expert_verified')}


def provenance_lines(src: dict) -> list[str]:
    """Рядки «Документ / Суд / Норма / Результат / Перевірка / Джерело» — без вигаданих значень."""
    nv = 'не вказано'
    out = [f'Справа № {src.get("case_number") or nv}; ID ЄДРСР: {src.get("doc_id") or nv}',
           f'Суд: {src.get("court") or nv}; дата: {src.get("date") or nv}; інстанція: {src.get("instance") or nv}',
           f'Норма: {src.get("norm") or "не визначено"}; результат: {src.get("outcome") or "не визначено"}',
           f'Статус перевірки: {src.get("verification_uk") or nv}' +
           ('' if src.get('source_checked') else ' — першоджерело програмою не звірялося'),
           f'Джерело: {src.get("url") or "посилання відсутнє"} ({src.get("link_note") or ""})']
    return out


def _status(modality: str, expected: str, actual: str) -> str:
    if modality == MUST_NOT:
        if expected == UNKNOWN:
            return 'not_met' if actual == UNKNOWN else 'met'
        if actual == UNKNOWN:
            return 'unknown'
        return 'not_met' if actual == expected else 'met'
    if expected == UNKNOWN:
        return 'met' if actual == UNKNOWN else 'not_met'
    if actual == UNKNOWN:
        return 'unknown'
    return 'met' if actual == expected else 'not_met'


def evaluate(sq: StructuredQuery, sheet: FactSheet | None, row: dict, prof=None, *, norm_level: str = '',
             norm_quote: dict | None = None) -> dict:
    """Перевірка одного рішення щодо всіх умов запиту. Нічого не вигадує: цитата — лише з тексту рішення."""
    comp = completeness_info(row, prof)
    out_conds = []
    for c in sq.conditions:
        if c.modality == UNKNOWN_MOD:
            continue
        rec = {'id': c.id, 'modality': c.modality, 'kind': c.kind, 'predicate': c.predicate, 'expected': c.expected,
               'label': c.label, 'origin': c.origin, 'status': 'unknown', 'actual': UNKNOWN, 'quote': '', 'start': 0, 'end': 0,
               'context': '', 'evidence': '', 'note': ''}
        if c.kind == 'norm':
            level = norm_level or 'unknown'
            if level in ('same_part', 'exact', 'same_article') or (level == 'part_unknown' and 'частину не вказано' in c.note):
                rec['status'], rec['actual'] = 'met', TRUE
            elif level in ('part_unknown', 'code_unknown', 'case_norm_unknown', 'unknown'):
                rec['status'] = 'unknown'
                rec['note'] = 'норму рішення визначено неповно (кодекс або частина невідомі)'
            else:
                rec['status'], rec['actual'] = 'not_met', FALSE
            if norm_quote and norm_quote.get('quote'):
                rec.update({'quote': norm_quote['quote'], 'start': norm_quote.get('start', 0), 'end': norm_quote.get('end', 0),
                            'evidence': 'text'})
            else:
                rec['evidence'] = 'metadata'
                rec['note'] = (rec['note'] + '; ' if rec['note'] else '') + 'підтверджено метаданими запису (не цитата з тексту)'
        else:
            if sheet is None or comp['level'] == 'metadata':
                rec['note'] = 'повного тексту немає — умову неможливо перевірити'
                actual = UNKNOWN
                fv = None
            else:
                fv = sheet.established(c.predicate)
                actual = fv.value
            rec['actual'] = actual
            rec['status'] = _status(c.modality, c.expected, actual)
            if fv is not None:
                src = fv.claims[0] if fv.claims else (fv.others[0] if fv.others else None)
                if src is not None:
                    rec.update({'quote': src.quote, 'start': src.start, 'end': src.end, 'context': src.context,
                                'evidence': 'text' if fv.claims else 'text_unestablished'})
                if fv.note:
                    rec['note'] = fv.note
                if rec['status'] == 'met' and actual in (TRUE, FALSE) and not fv.claims:
                    rec['status'] = 'unknown'
                    rec['note'] = 'немає текстового підтвердження'
            if rec['status'] == 'unknown' and not rec['note']:
                rec['note'] = 'у тексті рішення немає твердження про цю обставину'
        out_conds.append(rec)
    return finalize_verification({'conditions': out_conds, 'completeness': comp, 'source': source_info(row, prof)})


def finalize_verification(ver: dict) -> dict:
    """Підсумок перевірки (статус + причина включення) з поточних станів умов. Викликається повторно після звірки цитат."""
    out_conds = ver['conditions']
    hard = [r for r in out_conds if r['modality'] in (MUST, MUST_NOT)]
    met = [r['id'] for r in out_conds if r['status'] == 'met']
    not_met = [r['id'] for r in out_conds if r['status'] == 'not_met']
    unknown = [r['id'] for r in out_conds if r['status'] == 'unknown']
    if any(r['status'] == 'not_met' for r in hard):
        verdict = 'excluded'
        bad = [r for r in hard if r['status'] == 'not_met']
        reason = 'Не відповідає умовам: ' + '; '.join(f'[{r["id"]}] {r["label"]}' for r in bad)
    elif any(r['status'] == 'unknown' for r in hard):
        verdict = 'unverified'
        unk = [r for r in hard if r['status'] == 'unknown']
        reason = ('НЕ ПІДТВЕРДЖЕНО: немає текстового підтвердження обов’язкових умов ' +
                  '; '.join(f'[{r["id"]}] {r["label"]}' for r in unk) + '. Показано лише як кандидат для ручної перевірки.')
    else:
        verdict = 'confirmed'
        reason = ('Включено, бо всі обов’язкові умови підтверджено: ' +
                  '; '.join(f'[{r["id"]}] {r["label"]}' + (' — «' + r['quote'][:90] + '»' if r['quote'] else ' — метадані запису')
                            for r in hard)) if hard else 'Обов’язкових умов немає.'
    ver.update({'status': verdict, 'status_uk': VERDICT_UK[verdict], 'met': met, 'not_met': not_met, 'unknown': unknown,
                'reason': reason})
    return ver


def check_quotes(verification: dict, text_clean: str) -> bool:
    """Кожна наведена цитата має бути дослівним фрагментом тексту рішення (захист від «вигаданих» цитат)."""
    ok = True
    for r in verification.get('conditions', []):
        q = r.get('quote') or ''
        if not q or r.get('evidence') == 'metadata':
            continue
        if r.get('kind') == 'norm':
            if q not in text_clean:
                ok = False
                r['quote'], r['evidence'] = '', 'metadata'
            continue
        s, e = int(r.get('start') or 0), int(r.get('end') or 0)
        if text_clean[s:e] != q and q not in text_clean:
            ok = False
            r['quote'] = ''
            r['evidence'] = 'quote_mismatch'
            if r['status'] == 'met' and r['modality'] in (MUST, MUST_NOT):
                r['status'] = 'unknown'
                r['note'] = 'цитату не знайдено в поточному тексті рішення — умову не вважаємо підтвердженою'
        r['quote_verified'] = bool(r['quote'])
    return ok


# ───────────────────────────── активна вибірка ─────────────────────────────
@dataclass
class ActiveSample:
    sample_id: str
    criteria: list[dict]
    scope: str
    corpus_label: str
    is_demo: bool
    candidates: int = 0               # після фільтрів метаданих (норма / період / інстанція)
    evaluated: int = 0
    confirmed_ids: list[int] = field(default_factory=list)
    unverified_ids: list[int] = field(default_factory=list)
    excluded: int = 0
    not_mentioned: int = 0            # обов'язкову обставину в рішенні не згадано взагалі (відсутні дані)
    excluded_by: dict = field(default_factory=dict)
    unknown_by: dict = field(default_factory=dict)
    shown_top_k: int = 0
    verifications: dict = field(default_factory=dict)       # case_id → перевірка (для показаних)
    notes: list[str] = field(default_factory=list)

    @staticmethod
    def make_id(sq: StructuredQuery, corpus_label: str, corpus_size: int, filters: dict) -> str:
        raw = json.dumps([sq.signature(), corpus_label, corpus_size, sorted(filters.items())], ensure_ascii=False, sort_keys=True)
        return 'S-' + hashlib.sha1(raw.encode('utf-8')).hexdigest()[:10]

    def explanation(self) -> str:
        n = len(self.confirmed_ids)
        return (f'Активна вибірка {self.sample_id}: {n} рішень, у яких підтверджено ВСІ обов’язкові умови. '
                f'Список «Знайдені рішення» показує лише найкращі {min(self.shown_top_k, n)} з них за схожістю (топ-K); '
                f'статистика й порівняння судів рахуються за всією вибіркою (n={n}). '
                f'Неперевірених кандидатів (бракує текстового підтвердження): {len(self.unverified_ids)}; '
                f'обставину не згадано зовсім: {self.not_mentioned} — це відсутні дані, до статистики вони не входять. '
                f'Не відповідають умовам (суперечать їм): {self.excluded}.')

    def to_dict(self) -> dict:
        d = asdict(self)
        d['n'] = len(self.confirmed_ids)
        d['unverified'] = len(self.unverified_ids)
        d['explanation'] = self.explanation()
        d['confirmed_ids'] = self.confirmed_ids[:5000]
        d['unverified_ids'] = self.unverified_ids[:5000]
        return d


def condition_breakdown_lines(sample: dict, conditions: list[dict]) -> list[str]:
    labels = {c['id']: c['label'] for c in conditions}
    out = []
    for cid, k in sorted((sample.get('excluded_by') or {}).items()):
        out.append(f'[{cid}] {labels.get(cid, cid)} — не виконано у {k} рішеннях')
    for cid, k in sorted((sample.get('unknown_by') or {}).items()):
        out.append(f'[{cid}] {labels.get(cid, cid)} — невідомо у {k} рішеннях (не включено до підтверджених)')
    return out


__all__ = ['MUST', 'MUST_NOT', 'SHOULD', 'UNKNOWN_MOD', 'Condition', 'StructuredQuery', 'ActiveSample', 'formalize', 'evaluate',
           'check_quotes', 'completeness_info', 'source_info', 'VALUE_UK', 'predicate_label']
