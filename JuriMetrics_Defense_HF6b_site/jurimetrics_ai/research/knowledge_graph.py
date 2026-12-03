"""Legal Knowledge Graph (v21.0) — граф знань, побудований ЛИШЕ зі структурованих даних справ.

Вузли: decision (рішення), court (суд), norm (норма), fact (факт), evidence (доказ), procedure (процесуальна обставина),
argument (аргумент), outcome (результат), cluster (згорнута група рішень для великих наборів).
Ребра (кожне з поясненням і підставою):
  decided_by            — рішення ухвалив суд (метадані);
  applies_norm          — рішення застосовує норму (розпізнана норма тексту / метадані);
  has_fact / contains_evidence / has_procedure — ознака встановлена текстом (зі станом і цитатою, якщо є);
  considers_argument / rejects_argument — суд розглянув / відхилив аргумент сторони;
  has_outcome           — результат за резолютивною частиною;
  similar_circumstances — знаковий збіг ознак ≥ порогу (з переліком спільних ознак);
  different_outcome     — схожі обставини, але різні результати;
  cites                 — у тексті рішення згадано номер іншої справи з цього набору;
  contradiction_candidate — пара, яку Contradiction Intelligence 2.0 віднесла до «потенційних суперечностей».
Випадкових або «декоративних» ребер немає. Для великих наборів рішення згортаються в кластери (суд × результат),
які розгортаються поступово."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from jurimetrics_ai.autonomous_engine import jurimetry as J
from jurimetrics_ai.autonomous_engine.norms import normalize_case_number

from .lab import vectors

KG_VERSION = 'kg-21.0.1'
NODE_UK = {'decision': 'рішення', 'court': 'суд', 'norm': 'норма', 'fact': 'факт', 'evidence': 'доказ',
           'procedure': 'процесуальна обставина', 'argument': 'аргумент', 'outcome': 'результат', 'cluster': 'група рішень'}
EDGE_UK = {'decided_by': 'ухвалене судом', 'applies_norm': 'застосовує норму', 'has_fact': 'містить факт',
           'contains_evidence': 'містить доказ', 'has_procedure': 'процесуальна обставина',
           'considers_argument': 'розглядає аргумент', 'rejects_argument': 'відхиляє аргумент',
           'has_outcome': 'результат', 'similar_circumstances': 'має подібні обставини',
           'different_outcome': 'має відмінний результат', 'cites': 'посилається на рішення',
           'contradiction_candidate': 'кандидат на суперечність', 'member_of': 'входить до групи'}
STATE_UK = {1: 'так', -1: 'ні'}


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self.meta: dict = {}

    def node(self, nid: str, kind: str, label: str, **data) -> str:
        if nid not in self.nodes:
            self.nodes[nid] = {'id': nid, 'kind': kind, 'label': label, **data}
        return nid

    def edge(self, a: str, b: str, kind: str, explanation: str, **data) -> None:
        self.edges.append({'source': a, 'target': b, 'type': kind, 'label': EDGE_UK.get(kind, kind),
                           'explanation': explanation, **data})

    def to_dict(self) -> dict:
        return {'nodes': list(self.nodes.values()), 'edges': self.edges, 'meta': self.meta}

    # --- запити для інтерфейсу -------------------------------------------------------------------
    def neighbors(self, nid: str) -> set[str]:
        out = set()
        for e in self.edges:
            if e['source'] == nid:
                out.add(e['target'])
            elif e['target'] == nid:
                out.add(e['source'])
        return out

    def find(self, text: str) -> list[str]:
        t = (text or '').casefold().strip()
        return [n['id'] for n in self.nodes.values() if t and t in n['label'].casefold()]

    def filtered(self, node_kinds=None, edge_kinds=None) -> 'Graph':
        g = Graph()
        g.meta = dict(self.meta)
        keep = {k for k, n in self.nodes.items() if not node_kinds or n['kind'] in node_kinds}
        for k in keep:
            g.nodes[k] = dict(self.nodes[k])
        g.edges = [e for e in self.edges if e['source'] in keep and e['target'] in keep and
                   (not edge_kinds or e['type'] in edge_kinds)]
        return g


def build(engine, case_ids: list[int], *, similarity_tau: float = 0.7, include_concepts=('fact', 'evidence', 'procedure'),
          max_decisions: int = 150, contradictions: list[dict] | None = None, cluster: bool | None = None) -> Graph:
    """Граф для набору рішень. Якщо рішень більше ``max_decisions`` — рішення згортаються в кластери (суд × результат)."""
    onto = engine.onto
    corpus = engine.corpus(False)
    rows = corpus.rows(list(case_ids))
    ids = [i for i in case_ids if i in rows]
    g = Graph()
    g.meta = {'version': KG_VERSION, 'n_decisions': len(ids), 'similarity_tau': similarity_tau, 'clustered': False}
    do_cluster = (len(ids) > max_decisions) if cluster is None else cluster
    if do_cluster:
        return _clustered(g, rows, ids)
    vecs = {v.id: v for v in vectors(engine, ids)}
    num_to_id = {}
    for cid in ids:
        r = rows[cid]
        prof = r.get('profile')
        did = f'd{cid}'
        g.node(did, 'decision', r.get('case_number') or f'#{cid}', case_id=cid, court=r.get('court', ''),
               date=r.get('decision_date', ''), outcome=r.get('outcome_group', 'unknown'), verification=r.get('verification', ''),
               is_demo=bool(r.get('is_demo')))
        if r.get('case_number_norm'):
            num_to_id[r['case_number_norm']] = did
        if r.get('court'):
            g.edge(did, g.node('court:' + r['court'], 'court', r['court']), 'decided_by', 'метадані рішення: суд')
        norms = (prof.norms if prof is not None else []) or []
        seen = set()
        for n in norms[:8]:
            lab = (f'ч. {n.get("part")} ' if n.get('part') else '') + f'ст. {n.get("article")} {n.get("code") or ""}'.strip()
            if n.get('article') and lab not in seen:
                seen.add(lab)
                g.edge(did, g.node('norm:' + lab, 'norm', lab), 'applies_norm', 'норму розпізнано в тексті рішення')
        if not norms and r.get('primary_article'):
            lab = (f'ч. {r["primary_part"]} ' if r.get('primary_part') else '') + f'ст. {r["primary_article"]} {r.get("primary_code", "")}'.strip()
            g.edge(did, g.node('norm:' + lab, 'norm', lab), 'applies_norm', 'норма з метаданих')
        quotes = {}
        for c in ((prof.facts or {}).get('claims') or []) if prof is not None else []:
            if c.get('q') and c.get('v') in ('TRUE', 'FALSE') and c.get('ctx') not in ('party', 'party_rejected'):
                quotes.setdefault(c.get('c', ''), c['q'][:200])
        for c, st in ((prof.concepts or {}) if prof is not None else {}).items():
            co = onto.get(c)
            if co is None or co.role not in include_concepts:
                continue
            pol = st.get('polarity', 0) if isinstance(st, dict) else 0
            if not pol:
                continue
            kind = {'fact': 'fact', 'evidence': 'evidence', 'procedure': 'procedure'}[co.role]
            nid = g.node(f'{kind}:{c}:{pol}', kind, f'{co.label}: {STATE_UK[pol]}', concept=c, polarity=pol)
            ek = {'fact': 'has_fact', 'evidence': 'contains_evidence', 'procedure': 'has_procedure'}[kind]
            src = st.get('source', '') if isinstance(st, dict) else ''
            g.edge(did, nid, ek, f'ознаку встановлено текстом (джерело: {src or "текст"})', quote=quotes.get(c, ''))
        for a in (prof.arguments if prof is not None else []) or []:
            if not isinstance(a, dict) or not a.get('concept'):
                continue
            nid = g.node('arg:' + a['concept'], 'argument', 'Аргумент: ' + (a.get('label') or a['concept']))
            resp = a.get('court_response', 'unclear')
            g.edge(did, nid, 'rejects_argument' if resp == 'rejected' else 'considers_argument',
                   {'rejected': 'суд відхилив аргумент сторони', 'accepted': 'суд прийняв аргумент сторони'}.get(
                       resp, 'аргумент сторони згадано; реакцію суду не визначено'), quote=(a.get('snippet') or '')[:200])
        og = r.get('outcome_group') or 'unknown'
        g.edge(did, g.node('out:' + og, 'outcome', 'Результат: ' + og), 'has_outcome',
               'за резолютивною частиною' if og != 'unknown' else 'результат не визначено')
        for cited in (prof.cited_cases if prof is not None else []) or []:
            g.meta.setdefault('_cites', []).append((did, normalize_case_number(cited)))
    for did, num in g.meta.pop('_cites', []):
        tgt = num_to_id.get(num)
        if tgt and tgt != did:
            g.edge(did, tgt, 'cites', f'у тексті згадано справу № {num}')
    vl = [vecs[i] for i in ids if i in vecs]
    pairs = J.build_pairs(vl, min_tau=similarity_tau)
    for i, j, s, d in pairs.edges:
        a, b = vl[i], vl[j]
        common = [onto.label(c) for c, v in a.concepts.items() if b.concepts.get(c) == v][:6]
        g.edge(f'd{a.id}', f'd{b.id}', 'similar_circumstances', f'схожість ознак {s:.2f}: ' + ', '.join(common), weight=round(s, 3))
        if d:
            g.edge(f'd{a.id}', f'd{b.id}', 'different_outcome', f'схожі обставини (s = {s:.2f}), результати: {a.outcome} / {b.outcome}',
                   weight=round(s, 3))
    for rep in contradictions or []:
        if rep.get('category') == 'potential_contradiction':
            a, b = rep['a']['id'], rep['b']['id']
            if f'd{a}' in g.nodes and f'd{b}' in g.nodes:
                g.edge(f'd{a}', f'd{b}', 'contradiction_candidate', 'Contradiction 2.0: зіставні за перевіреними вимірами, '
                                                                    'результати різні, пояснення не знайдено')
    g.meta['edge_counts'] = dict(Counter(e['type'] for e in g.edges))
    g.meta['node_counts'] = dict(Counter(n['kind'] for n in g.nodes.values()))
    return g


def _clustered(g: Graph, rows: dict, ids: list[int]) -> Graph:
    groups = defaultdict(list)
    for cid in ids:
        r = rows[cid]
        groups[(r.get('court') or '—', r.get('outcome_group') or 'unknown')].append(cid)
    g.meta['clustered'] = True
    for (court, og), members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        nid = g.node(f'cl:{court}:{og}', 'cluster', f'{court} · {og} ({len(members)})', members=members, court=court, outcome=og,
                     size=len(members))
        g.edge(nid, g.node('court:' + court, 'court', court), 'decided_by', f'{len(members)} рішень цього суду', count=len(members))
        g.edge(nid, g.node('out:' + og, 'outcome', 'Результат: ' + og), 'has_outcome', f'{len(members)} рішень з цим результатом',
               count=len(members))
    g.meta['edge_counts'] = dict(Counter(e['type'] for e in g.edges))
    g.meta['node_counts'] = dict(Counter(n['kind'] for n in g.nodes.values()))
    g.meta['hint'] = 'Рішень забагато для детального графа — показано групи (суд × результат). Розгорніть групу.'
    return g


def layout(graph: Graph, *, width: float = 1000, height: float = 700, iterations: int | None = None, seed: int = 7) -> dict:
    """Детермінований силовий алгоритм Фрюхтермана–Рейнгольда (зерно фіксоване → однакове розміщення щоразу)."""
    ids = sorted(graph.nodes)
    n = len(ids)
    if not n:
        return {}
    rng = random.Random(seed)
    pos = {i: [rng.uniform(0.1, 0.9) * width, rng.uniform(0.1, 0.9) * height] for i in ids}
    k = math.sqrt(width * height / n)
    iters = iterations if iterations is not None else max(25, min(120, int(4000 / max(1, n))))
    adj = [(e['source'], e['target']) for e in graph.edges if e['source'] in pos and e['target'] in pos]
    t = width / 10
    for _ in range(iters):
        disp = {i: [0.0, 0.0] for i in ids}
        for x in range(n):
            a = ids[x]
            pa = pos[a]
            for y in range(x + 1, n):
                b = ids[y]
                dx, dy = pa[0] - pos[b][0], pa[1] - pos[b][1]
                d2 = dx * dx + dy * dy or 0.01
                f = k * k / d2
                disp[a][0] += dx * f
                disp[a][1] += dy * f
                disp[b][0] -= dx * f
                disp[b][1] -= dy * f
        for a, b in adj:
            dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
            d = math.sqrt(dx * dx + dy * dy) or 0.01
            f = d / k
            disp[a][0] -= dx * f
            disp[a][1] -= dy * f
            disp[b][0] += dx * f
            disp[b][1] += dy * f
        for i in ids:
            dx, dy = disp[i]
            d = math.sqrt(dx * dx + dy * dy) or 0.01
            pos[i][0] = min(width - 20, max(20, pos[i][0] + dx / d * min(d, t)))
            pos[i][1] = min(height - 20, max(20, pos[i][1] + dy / d * min(d, t)))
        t *= 0.93
    return {i: (round(p[0], 1), round(p[1], 1)) for i, p in pos.items()}
