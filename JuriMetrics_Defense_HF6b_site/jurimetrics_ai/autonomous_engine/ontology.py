"""Онтологія понять: завантаження, перевірка, зв'язки (батьківські, протилежні, споріднені).

Вбудовані поняття — у ontology_data.py. Користувач/експерт може додати власні у JSON-файл
(див. docs/autonomous_engine/ONTOLOGY_UK.md); помилки у файлі не ламають програму — вони
повертаються списком і показуються в діагностиці.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from . import ontology_data
from .matcher import Lexicon, Mention, Pattern

ROLES = ('fact', 'evidence', 'procedure', 'argument', 'reasoning')
ROLE_UK = {'fact': 'факт', 'evidence': 'доказ', 'procedure': 'процесуальна обставина',
           'argument': 'аргумент / підстава', 'reasoning': 'мотивування суду'}
_ID_RE = re.compile(r'^[a-z][a-z0-9_]{1,63}$')


@dataclass
class Concept:
    id: str
    label: str
    role: str
    patterns: list[str]
    parent: str | None = None
    opposes: list[str] = field(default_factory=list)
    related: dict[str, float] = field(default_factory=dict)
    excl: str | None = None
    weight: float = 0.6
    priority: int = 1
    domain: str = 'general'
    source: str = 'builtin'

    def as_lexicon_entry(self) -> dict:
        return {'patterns': self.patterns, 'priority': self.priority, 'excl': self.excl,
                'parent': self.parent, 'weight': self.weight}


class Ontology:
    _default: 'Ontology | None' = None
    _lock = Lock()

    def __init__(self, raw_concepts: list[dict], *, source: str = 'builtin'):
        self.concepts: dict[str, Concept] = {}
        self.errors: list[str] = []
        for raw in raw_concepts:
            self._add(raw, source)
        self._finalize()

    # --- побудова ----------------------------------------------------------
    def _add(self, raw: dict, source: str) -> None:
        cid = str(raw.get('id', '')).strip()
        if not _ID_RE.match(cid):
            self.errors.append(f'Некоректний id поняття: {cid!r}')
            return
        role = raw.get('role', 'fact')
        if role not in ROLES:
            self.errors.append(f'{cid}: невідома роль {role!r}')
            return
        pats = [str(p) for p in raw.get('patterns', []) if str(p).strip()]
        good = []
        for p in pats:
            try:
                Pattern(cid, p)
                good.append(p)
            except ValueError as exc:
                self.errors.append(f'{cid}: {exc}')
        if not good:
            self.errors.append(f'{cid}: немає жодного коректного шаблону')
            return
        related = raw.get('related') or []
        rel = {}
        for item in related:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                rel[str(item[0])] = max(0.0, min(1.0, float(item[1])))
        if cid in self.concepts and source != 'builtin':
            # розширення наявного поняття новими шаблонами
            self.concepts[cid].patterns.extend(p for p in good if p not in self.concepts[cid].patterns)
            return
        self.concepts[cid] = Concept(
            id=cid, label=str(raw.get('label') or cid), role=role, patterns=good, parent=raw.get('parent'),
            opposes=list(raw.get('opposes') or []), related=rel, excl=raw.get('excl'),
            weight=max(0.05, min(1.0, float(raw.get('weight', 0.6)))), priority=int(raw.get('priority', 1)),
            domain=str(raw.get('domain', 'general')), source=source)

    def _finalize(self) -> None:
        for c in self.concepts.values():
            if c.parent and c.parent not in self.concepts:
                self.errors.append(f'{c.id}: невідомий батьківський {c.parent}')
                c.parent = None
            c.opposes = [o for o in c.opposes if o in self.concepts]
            c.related = {k: v for k, v in c.related.items() if k in self.concepts}
        # симетричність протилежностей і спорідненості
        for c in list(self.concepts.values()):
            for o in c.opposes:
                if c.id not in self.concepts[o].opposes:
                    self.concepts[o].opposes.append(c.id)
            for k, v in c.related.items():
                self.concepts[k].related.setdefault(c.id, v)
        self.lexicon = Lexicon({cid: c.as_lexicon_entry() for cid, c in self.concepts.items()})

    def extend_from_file(self, path: str | Path) -> list[str]:
        """Додати поняття користувача з JSON. Повертає список помилок (порожній — усе добре)."""
        p = Path(path)
        if not p.is_file():
            return []
        try:
            data = json.loads(p.read_text(encoding='utf-8'))
        except Exception as exc:  # noqa: BLE001 — показуємо користувачу
            return [f'Не вдалося прочитати {p.name}: {exc}']
        before = len(self.errors)
        items = data.get('concepts', []) if isinstance(data, dict) else []
        for raw in items[:500]:
            if isinstance(raw, dict):
                self._add(raw, 'user')
        self._finalize()
        return self.errors[before:]

    @classmethod
    def default(cls) -> 'Ontology':
        with cls._lock:
            if cls._default is None:
                cls._default = cls(ontology_data.CONCEPTS)
            return cls._default

    # --- запити ------------------------------------------------------------------
    def find(self, text: str, *, default_attribution: str = '') -> tuple[str, list[Mention]]:
        return self.lexicon.find(text, default_attribution=default_attribution)

    def get(self, cid: str) -> Concept | None:
        return self.concepts.get(cid)

    def label(self, cid: str) -> str:
        c = self.concepts.get(cid)
        return c.label if c else cid

    def role(self, cid: str) -> str:
        c = self.concepts.get(cid)
        return c.role if c else 'fact'

    def weight(self, cid: str) -> float:
        c = self.concepts.get(cid)
        return c.weight if c else 0.3

    def ancestors(self, cid: str) -> list[str]:
        out, seen = [], set()
        c = self.concepts.get(cid)
        while c and c.parent and c.parent not in seen:
            seen.add(c.parent)
            out.append(c.parent)
            c = self.concepts.get(c.parent)
        return out

    def opposed(self, a: str, b: str) -> bool:
        ca = self.concepts.get(a)
        return bool(ca and b in ca.opposes)

    def similarity(self, a: str, b: str) -> float:
        """Близькість понять: 1 — те саме; 0.7 — батьківське/дочірнє; спорідненість — з даних; інакше 0."""
        if a == b:
            return 1.0
        if b in self.ancestors(a) or a in self.ancestors(b):
            return 0.7
        ca = self.concepts.get(a)
        if ca and b in ca.related:
            return ca.related[b]
        pa, pb = self.ancestors(a), self.ancestors(b)
        if pa and pb and pa[0] == pb[0]:
            return 0.45  # «брати» під одним батьком (нагрудна камера ~ відеореєстратор)
        return 0.0

    def by_role(self, role: str) -> list[str]:
        return [cid for cid, c in self.concepts.items() if c.role == role]

    def stats(self) -> dict:
        roles: dict[str, int] = {}
        for c in self.concepts.values():
            roles[c.role] = roles.get(c.role, 0) + 1
        return {'concepts': len(self.concepts), 'patterns': sum(len(c.patterns) for c in self.concepts.values()),
                'roles': roles, 'errors': list(self.errors),
                'user_concepts': sum(1 for c in self.concepts.values() if c.source == 'user')}
