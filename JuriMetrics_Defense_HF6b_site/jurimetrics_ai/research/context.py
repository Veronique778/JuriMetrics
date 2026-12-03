"""Дослідницький контекст діалогу (v21.0): ЯВНА структурована модель, а не лише текст попередніх реплік.

ResearchContext = {активна вибірка (усі id, не лише показані), формалізовані умови, норма, історія операцій,
останнє порівняння, збережене дослідження}. Кожна репліка класифікується:
  * command  — пошукова команда («Знайди…»), опис обставин без команди, уточнення («Тепер залиш ті, де…») —
               передаються рушію v20.x (ask), який вже розрізняє команду / опис / уточнення й веде умови MUST…;
  * compare_courts — «Порівняй результати судів» (над АКТИВНОЮ вибіркою);
  * why_differ     — «Чому рішення відрізняються?» (над активною вибіркою, без причинних тверджень);
  * stats          — «Побудуй статистику саме цієї вибірки»;
  * save_research  — «Збережи це як дослідження» (проєкт + когорта з відбитком даних).
Уточнення завжди звужує попередню активну вибірку (перетин), а не шукає «з нуля»."""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime

from jurimetrics_ai.autonomous_engine.text import fold

from . import uncertainty as U

CTX_VERSION = 'ctx-21.0.1'
_INTENTS = [
    ('save_research', re.compile(r'(збереж|зберег|save)\w*.{0,40}(досліджен|research|проєкт|проект)')),
    ('stats', re.compile(r'(побудуй|покажи|порахуй|обчисли|дай|построй)\w*.{0,30}статистик')),
    ('why_differ', re.compile(r'(чому|почему|why)\b.{0,60}(відрізня|вiдрiзня|різн|рiзн|розбіжн|розбiжн|отлича|differ)')),
    ('compare_courts', re.compile(r'(порівняй|порiвняй|сравни|compare)\w*.{0,40}(суд|court)')),
]


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def classify(text: str) -> str:
    t = fold(text or '').casefold()
    raw = (text or '').casefold()
    for name, rx in _INTENTS:
        if rx.search(t) or rx.search(raw):
            return name
    return 'command'


class ResearchAssistant:
    def __init__(self, platform):
        self.p = platform
        self.engine = platform.engine
        self.storage = platform.engine.storage

    # --- контекст ---
    def load(self, key: str) -> dict:
        r = self.storage.read().execute('SELECT context_json FROM rx_contexts WHERE session_key=?', (key,)).fetchone()
        return json.loads(r[0]) if r else {'version': CTX_VERSION, 'session_key': key, 'session_id': None, 'turns': [],
                                           'active': None, 'history': [], 'saved': None, 'last': None}

    def save(self, ctx: dict, user_id: int = 0) -> None:
        with self.storage.tx() as db:
            db.execute('INSERT INTO rx_contexts(session_key,user_id,context_json,updated_at) VALUES(?,?,?,?) '
                       'ON CONFLICT(session_key) DO UPDATE SET context_json=excluded.context_json, updated_at=excluded.updated_at',
                       (ctx['session_key'], user_id, json.dumps(ctx, ensure_ascii=False), now()))

    def reset(self, key: str) -> None:
        with self.storage.tx() as db:
            db.execute('DELETE FROM rx_contexts WHERE session_key=?', (key,))

    # --- обробка репліки ---
    def handle(self, key: str, text: str, *, user_id: int = 0) -> dict:
        ctx = self.load(key)
        intent = classify(text)
        ctx['turns'].append({'text': text, 'intent': intent, 'at': now()})
        if intent != 'command' and not (ctx.get('active') and ctx['active'].get('ids')):
            out = {'intent': intent, 'ok': False, 'lines': ['Немає активної вибірки: спершу знайдіть рішення (наприклад, '
                                                            '«Знайди справи щодо шахрайства»).']}
        elif intent == 'command':
            out = self._command(ctx, text, user_id)
        elif intent == 'compare_courts':
            out = self._compare_courts(ctx)
        elif intent == 'why_differ':
            out = self._why(ctx)
        elif intent == 'stats':
            out = self._stats(ctx)
        else:
            out = self._save(ctx, user_id)
        ctx['last'] = {'intent': intent, 'ok': out.get('ok', True), 'at': now()}
        ctx['history'].append({'intent': intent, 'text': text[:300], 'n': (ctx.get('active') or {}).get('n'),
                               'sample_key': (ctx.get('active') or {}).get('sample_key')})
        self.save(ctx, user_id)
        out['context'] = {'active_n': (ctx.get('active') or {}).get('n', 0), 'sample_key': (ctx.get('active') or {}).get('sample_key'),
                          'turns': len(ctx['turns']), 'saved': ctx.get('saved')}
        return out

    def _command(self, ctx: dict, text: str, user_id: int) -> dict:
        resp = self.engine.ask(text, user_id=user_id, session_id=ctx.get('session_id'), save=True, limit=10)
        if resp.session_id:
            ctx['session_id'] = resp.session_id
        und = resp.understanding or {}
        norms = und.get('norms') or []
        prim = und.get('primary_norm') or (norms[0] if norms else None) or {}
        conds = ((resp.query or {}).get('conditions') or [])
        last_turn = max((int(c.get('turn') or 0) for c in conds), default=0)
        refine_now = bool((ctx.get('active') or {}).get('ids')) and _looks_like_refinement(text)
        must, must_not = {}, {}
        for c in conds:
            pred = c.get('predicate', '')
            if '.' in pred and not pred.endswith('.exists'):
                continue                       # стани поводження з доказом перевіряє рушій (доказовий відбір)
            concept = pred.split('.')[0]
            pol = {'TRUE': 1, 'FALSE': -1}.get(c.get('expected', c.get('value')))
            mod = c.get('modality')
            if pol is None or mod == 'UNKNOWN':
                continue
            # критерії, які користувач назвав сам («справи щодо X», «залиш ті, де Y»), визначають СКЛАД вибірки;
            # рушій v20.x використовує SHOULD лише для ранжування — для дослідницької вибірки це обов'язкова ознака
            named = c.get('origin') in ('criterion', 'context') or (refine_now and int(c.get('turn') or 0) == last_turn)
            if mod == 'MUST' or (mod == 'SHOULD' and named):
                must[concept] = pol
            elif mod == 'MUST_NOT':
                must_not[concept] = pol
        if not prim and und.get('inferred_norms'):
            inf = und['inferred_norms'][0]
            norm_note = f'норму не вказано; поняттю відповідає {("ст. " + inf[1] + " " + inf[0]).strip()} (лише підказка, не фільтр)'
        else:
            norm_note = ''
        prev = (ctx.get('active') or {}).get('ids') or []
        refine = bool(prev) and _looks_like_refinement(text)
        if resp.sample:
            ids = list(resp.sample.get('confirmed_ids') or [])
            basis = f'доказовий відбір рушія (вибірка {resp.sample.get("sample_id")})'
        else:
            items = (und.get('items') or [])
            qc = {i['concept']: (1 if i.get('polarity', 1) >= 0 else -1) for i in items if i.get('concept')}
            r2 = self.p.retrieval.search(text, code=prim.get('code', '') or '', article=prim.get('article', '') or '',
                                         part=prim.get('part', '') or '', must=must, must_not=must_not,
                                         query_concepts=qc or None, limit=10)
            ids = r2.all_ids
            basis = 'пошук v2 (повний упорядкований перелік релевантних)'
        if refine:
            keep = set(ids)
            narrowed = [i for i in prev if i in keep]
            if must:
                cmap = self.storage.concept_map(prev)
                narrowed = [i for i in prev if all(cmap.get(i, {}).get(c) == v for c, v in must.items())]
            ids = narrowed
            basis += '; уточнення звужує попередню вибірку'
        ctx['active'] = {'ids': ids, 'n': len(ids), 'basis': basis, 'must': must, 'must_not': must_not,
                         'norm': {k: prim.get(k, '') for k in ('code', 'article', 'part')} if prim else {},
                         'sample_key': '',
                         'engine_sample_id': (resp.sample or {}).get('sample_id', '')}
        from jurimetrics_ai.autonomous_engine import jurimetry as J
        ctx['active']['sample_key'] = 'R-' + J.fingerprint(__import__('jurimetrics_ai.research.lab', fromlist=['x']).vectors(self.engine, ids))[:10] if ids else 'R-empty'
        lines = [f'Активна вибірка: {len(ids)} рішень ({basis}).'] + ([norm_note] if norm_note else [])
        if refine:
            lines.append(f'Було {len(prev)}, після уточнення — {len(ids)}.')
        if must:
            lines.append('Обов\'язкові ознаки: ' + ', '.join(f'{self.engine.onto.label(c)} = {"так" if v > 0 else "ні"}'
                                                            for c, v in must.items()))
        return {'intent': 'command', 'ok': True, 'lines': lines, 'engine_text': resp.text, 'warnings': resp.warnings,
                'n': len(ids), 'refinement': refine}

    def _cases(self, ctx):
        return self.p.lab._cases(ctx['active']['ids'])  # noqa: SLF001

    def _compare_courts(self, ctx: dict) -> dict:
        cases = self._cases(ctx)
        known = [c for c in cases if c['outcome'] != 'unknown']
        by = {}
        for c in known:
            by.setdefault(c['court'] or '—', Counter())[c['outcome']] += 1
        lines = [f'Порівняння судів в активній вибірці: {len(cases)} рішень, з відомим результатом {len(known)} '
                 f'(невідомі — {len(cases) - len(known)} — поза розподілами).']
        cats = Counter(c['outcome'] for c in known)
        pos = cats.most_common(1)[0][0] if cats else ''
        table = []
        for court, cnt in sorted(by.items(), key=lambda kv: -sum(kv[1].values())):
            n = sum(cnt.values())
            ci = U.wilson(cnt.get(pos, 0), n)
            table.append({'court': court, 'n': n, 'counts': dict(cnt), 'share_positive': cnt.get(pos, 0) / n if n else None,
                          'ci95': ci})
            lines.append(f'  {court}: n = {n}; «{pos}» {cnt.get(pos, 0)}/{n}' +
                         (f' ({cnt.get(pos, 0) / n:.0%}, 95 % ДІ {ci[0]:.0%}–{ci[1]:.0%})' if ci else ''))
        warns = self.p.lab.comparability_warnings(__import__('jurimetrics_ai.research.lab', fromlist=['x'])
                                                  .vectors(self.engine, ctx['active']['ids']))
        feats = self.p.lab.default_features(cases)
        rows = [(U.stratum_key(c['concepts'], feats), c['court'] or '—', c['outcome']) for c in known]
        test = U.stratified_permutation_test(rows, B=1000, seed=21)
        if test.get('testable'):
            lines.append(f'Стратифікований перестановочний тест (страти: {", ".join(self.engine.onto.label(f) for f in feats) or "—"}): '
                         f'p = {test["p_value"]:.4f}, n = {test["n_used"]}.')
        else:
            lines.append('Статистичний тест неможливий: ' + test.get('reason', ''))
        lines += warns
        lines.append('Відмінність між судами — описова характеристика вибірки; вона не доводить порушень чи упередженості.')
        ctx['compare'] = {'table': table, 'positive': pos}
        return {'intent': 'compare_courts', 'ok': True, 'lines': lines, 'table': table, 'test': test, 'warnings': warns}

    def _why(self, ctx: dict) -> dict:
        cases = self._cases(ctx)
        known = [c for c in cases if c['outcome'] != 'unknown']
        groups = {}
        for c in known:
            groups.setdefault(c['outcome'], []).append(c)
        lines = ['Чим відрізняються рішення з різними результатами (описово; кореляція ≠ причина):']
        diffs = []
        if len(groups) >= 2:
            names = sorted(groups, key=lambda g: -len(groups[g]))[:2]
            ga, gb = groups[names[0]], groups[names[1]]
            concepts = {f for c in known for f in c['concepts']}
            for f in concepts:
                pa = sum(1 for c in ga if c['concepts'].get(f) == 1) / len(ga)
                pb = sum(1 for c in gb if c['concepts'].get(f) == 1) / len(gb)
                diffs.append((abs(pa - pb), f, pa, pb))
            diffs.sort(reverse=True)
            for d, f, pa, pb in diffs[:6]:
                if d < 0.15:
                    break
                lines.append(f'  {self.engine.onto.label(f)}: «{names[0]}» {pa:.0%} vs «{names[1]}» {pb:.0%}')
        else:
            lines.append('  У вибірці лише один відомий результат — порівнювати нічого.')
        scan = self.p.contradictions().scan(ctx['active']['ids'], min_similarity=0.6, limit_reports=10)
        lines.append(f'Пари схожих рішень з різними результатами: {scan["pairs_discordant"]}; категорії: ' +
                     (', '.join(f'{k}: {v}' for k, v in scan['categories'].items()) or 'немає'))
        lines.append('Можливі пояснення беруться лише з розпізнаних відмінностей обставин, доказів, процедури чи редакції; '
                     'неспостережені обставини можуть пояснювати решту.')
        return {'intent': 'why_differ', 'ok': True, 'lines': lines, 'scan': scan,
                'feature_differences': [{'concept': f, 'a': pa, 'b': pb} for _, f, pa, pb in diffs[:10]]}

    def _stats(self, ctx: dict) -> dict:
        cases = self._cases(ctx)
        feats = self.p.lab.default_features(cases)
        res = U.analyze(cases, feats, min_n=5, B=500, seed=21, onto=self.engine.onto)
        known = Counter(c['outcome'] for c in cases if c['outcome'] != 'unknown')
        n_known = sum(known.values())
        lines = [f'Статистика АКТИВНОЇ вибірки {ctx["active"]["sample_key"]}: n = {len(cases)}, з відомим результатом {n_known}, '
                 f'невідомих {len(cases) - n_known} (поза знаменниками).']
        for y, k in known.most_common():
            ci = U.wilson(k, n_known)
            lines.append(f'  {y}: {k}/{n_known} ({k / n_known:.0%}, 95 % ДІ {ci[0]:.0%}–{ci[1]:.0%})')
        if not n_known:
            lines.append('  Недостатньо даних: жодного відомого результату — відсотки не показуються.')
        from .lab import explain_uncertainty
        lines += explain_uncertainty(res)
        return {'intent': 'stats', 'ok': True, 'lines': lines, 'uncertainty': res, 'distribution': dict(known)}

    def _save(self, ctx: dict, user_id: int) -> dict:
        first = next((t['text'] for t in ctx['turns'] if t['intent'] == 'command'), 'Дослідження')
        pid = self.p.lab.create_project(first[:120], question=' → '.join(t['text'] for t in ctx['turns'] if t['intent'] == 'command')[:2000],
                                        user_id=user_id)
        cid = self.p.lab.save_sample(ctx['active']['ids'], name=f'Вибірка діалогу {ctx["active"]["sample_key"]}', project_id=pid,
                                     user_id=user_id, origin={'dialog': ctx['session_key'], 'history': ctx['history'][-10:],
                                                              'must': ctx['active'].get('must'), 'basis': ctx['active'].get('basis')})
        ctx['saved'] = {'project_id': pid, 'cohort_id': cid}
        return {'intent': 'save_research', 'ok': True, 'project_id': pid, 'cohort_id': cid,
                'lines': [f'Збережено дослідження №{pid} з когортою №{cid} ({ctx["active"]["n"]} рішень, відбиток даних зафіксовано).']}


_REFINE = re.compile(r'\b(тепер|залиш|лише\s+ті|тільки\s+ті|серед\s+них|з\s+них|оставь|только\s+те|теперь|додатково|ще\s+й|відбери)')


def _looks_like_refinement(text: str) -> bool:
    return bool(_REFINE.search((text or '').casefold()))
