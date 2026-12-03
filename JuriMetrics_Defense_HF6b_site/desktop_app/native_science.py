"""Local reproducible research measures: exploratory signals, NOT corruption findings.

This module deliberately does not use case outcomes in the similarity function;
outcomes are compared only after retrieving legally comparable candidates.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .native_store import Record

STOP = frozenset('і й та в у з із до по на за для не від про що як або а це цею при чи також суд суду рішення року справі справу'.split())


def tokens(text: str) -> set[str]:
    parts = re.findall(r'(?u)[а-яіїєґa-z0-9-]{3,}', (text or '').casefold().replace('ё','е'))
    return {p[:6] for p in parts if p not in STOP}


def pair_features(a: Record, b: Record) -> tuple[float, float, float]:
    a_tokens, b_tokens = tokens(a.circumstances), tokens(b.circumstances)
    overlap = len(a_tokens & b_tokens) / len(a_tokens | b_tokens) if (a_tokens | b_tokens) else 0.0
    article = float(bool(a.article and b.article and re.sub(r'[^0-9-]','',a.article)==re.sub(r'[^0-9-]','',b.article)))
    # v20.3: ст. 130 КУпАП і ст. 130 КК — різні норми (раніше кодекс не враховувався)
    code_a, code_b = getattr(a, 'code', '') or '', getattr(b, 'code', '') or ''
    if article and code_a and code_b and code_a != code_b:
        article = 0.0
    part = float(bool(a.part and b.part and a.part.strip()==b.part.strip()))
    return article, part, overlap


def similarity(a: Record, b: Record) -> float:
    art, part, overlap = pair_features(a, b)
    if a.article and b.article and not art:
        return 0.0
    # Same article alone cannot manufacture comparability.
    return round(min(1., 0.70 * overlap + 0.22 * art + 0.08 * part), 5)


def wilson_interval(successes: int, n: int, z: float=1.96) -> tuple[float, float] | None:
    if n <= 0: return None
    p=successes/n; d=1+z*z/n
    center=(p+z*z/(2*n))/d
    margin=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return (max(0., center-margin), min(1., center+margin))


@dataclass(frozen=True)
class GraphEdge:
    a: Record
    b: Record
    score: float
    differs: bool


@dataclass(frozen=True)
class ScienceReport:
    n: int
    labelled: int
    verified: int
    outcome_counts: tuple[tuple[str,int], ...]
    years: tuple[tuple[str,int], ...]
    courts: tuple[tuple[str,int], ...]
    entropy: float | None
    divergence: float | None
    candidate_rate: float | None
    exploratory_index: float | None
    high_similarity_pairs: int
    flagged_pairs: int
    comparisons: tuple[GraphEdge, ...]
    caution: str


class _IdSet:
    """Множина за ідентичністю об'єктів (Record — незмінний dataclass, рівність за значенням не потрібна)."""
    def __init__(self, items):
        self._ids = {id(x) for x in items}

    def __contains__(self, item):
        return id(item) in self._ids


def analyze_cohort(records: list[Record], *, max_graph: int=90, threshold: float=.65) -> ScienceReport:
    """Stats on the explicitly selected bounded cohort; conservative signal definitions.

    H=normalized outcome entropy. D=discordant outcomes among pairs with similarity >= threshold.
    A=discordant outcomes among pairs with similarity >= 0.85 / all high-similarity pairs.
    J = 100*(0.5 H + 0.35 D + 0.15 A), defined only if >=10 labelled,
    >=10 high-similarity pairs, and >=2 outcome categories. Always provisional.
    """
    from .case_ai import outcome_category

    def cat(r):
        # v20.2: для записів спільного корпусу — класифікована група результату (та сама, що в статистиці AI)
        group = getattr(r, 'outcome_group', '')
        if group and group != 'unknown':
            return group
        return outcome_category(r.outcome)
    rows=[r for r in records if r.kind != 'DEMO']
    valid=[r for r in rows if r.outcome.strip() and getattr(r, 'outcome_group', '') != 'unknown']
    categories=Counter(cat(r) for r in valid)
    count=len(valid)
    h=None
    if count>=2 and len(categories)>=2:
        h=-sum((x/count)*math.log(x/count) for x in categories.values())/math.log(len(categories))
    years=Counter(r.date[:4] for r in rows if re.fullmatch(r'\d{4}',r.date[:4]))
    courts=Counter(r.court for r in rows if r.court.strip())
    edges=[]
    valid_set=_IdSet(valid)
    # Bounded experiment. For >90 records the graph is a subset; never silently imply completeness.
    for i,a in enumerate(rows[:max_graph]):
        for b in rows[i+1:max_graph]:
            score=similarity(a,b)
            if score >= threshold:
                differs=bool(a in valid_set and b in valid_set and cat(a)!=cat(b))
                edges.append(GraphEdge(a,b,score,differs))
    labelled_edges=[e for e in edges if e.a in valid_set and e.b in valid_set]
    n_pairs=len(labelled_edges)
    discordant=sum(e.differs for e in labelled_edges)
    strong_discordant=sum(e.differs and e.score>=.85 for e in labelled_edges)
    divergence=discordant/n_pairs if n_pairs else None
    flagged=strong_discordant/n_pairs if n_pairs else None
    index=100*(.50*h+.35*divergence+.15*flagged) if h is not None and n_pairs>=10 and count>=10 else None
    caution=('Експериментальна метрика, а не юридично доведена невизначеність або ризик корупції. '
             'Різні результати можуть мати обґрунтовані причини: докази, процедура, редакція закону. '
             f'Граф обмежено першими {max_graph} записами; порівняно {n_pairs} пар з обома результатами. '
             'Оціни достовірність вихідних даних та перевір аномалії експертно.')
    return ScienceReport(len(rows),count,sum(r.verification in ('verified','source-checked','human-reviewed','source_checked','expert_verified') for r in rows),
              tuple(categories.most_common()),tuple(sorted(years.items())),tuple(courts.most_common()),
              h,divergence,flagged,index,n_pairs,discordant,tuple(sorted(edges,key=lambda e:(not e.differs,-e.score))),caution)
