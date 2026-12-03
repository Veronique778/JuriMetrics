"""Наукова лабораторія (v21.0): дослідницькі проєкти, когорти з журналом відбору, відтворювані експерименти.

Відтворюваність: кожна когорта зберігає перелік справ і ВІДБИТОК ДАНИХ (sha256 від id + вмісту кожної справи:
хеш тексту, результат, норма, ознаки), кожен експеримент — параметри, зерно генератора, версію алгоритму, відбиток
даних і хеш результату. ``reproduce()`` повторює експеримент і повідомляє, чи змінилися дані та чи збігся результат."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime

from jurimetrics_ai.autonomous_engine import jurimetry as J

from . import uncertainty as U

LAB_VERSION = 'lab-21.0.1'
OUTCOME_UK = {'guilty': 'притягнуто / визнано винним', 'closed': 'провадження закрито', 'acquittal': 'виправдано',
              'released': 'звільнено від відповідальності', 'returned': 'повернуто на доопрацювання',
              'upheld': 'без змін', 'overturned': 'скасовано / змінено', 'remanded': 'новий розгляд', 'other': 'інше',
              'unknown': 'не визначено'}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def canonical_hash(obj) -> str:
    def norm(x):
        if isinstance(x, float):
            return round(x, 10)
        if isinstance(x, dict):
            return {str(k): norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(norm(obj), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass
class CohortSpec:
    name: str = 'Когорта'
    code: str = ''
    article: str = ''
    part: str = ''
    instance: str = ''
    date_from: str = ''
    date_to: str = ''
    include: dict = field(default_factory=dict)     # поняття → +1 / −1 (обов'язково)
    exclude: dict = field(default_factory=dict)     # поняття → +1 / −1 (виключити, якщо так)
    courts: list = field(default_factory=list)
    verified_only: bool = False
    include_demo: bool = False
    min_text_len: int = 0
    require_known_outcome: bool = False
    edition_boundaries: list = field(default_factory=list)   # дати набрання чинності змін (редакції норми)

    @classmethod
    def from_dict(cls, d: dict) -> 'CohortSpec':
        keys = cls.__dataclass_fields__
        return cls(**{k: v for k, v in (d or {}).items() if k in keys})

    def to_dict(self) -> dict:
        return asdict(self)


def vectors(engine, ids) -> list:
    """Легкі вектори справ (v21.0): метадані + ознаки без розбору повних профілів і текстів. Відбиток вмісту
    обчислюється ТІЄЮ САМОЮ формулою, що й ``jurimetry.case_vectors`` (хеш тексту, результат, норма, ознаки), тож
    ``J.fingerprint`` збігається; ``stems`` порожні — для схожості за ознаками (метод 'concepts') вони не потрібні."""
    ids = [int(i) for i in ids]
    st = engine.storage
    rows = st.get_cases(ids, with_text=False, light_profile=True)
    cmap = st.concept_map(ids)
    out = []
    for cid in ids:
        r = rows.get(cid)
        if r is None:
            continue
        content = '|'.join(str(x) for x in (r.get('text_sha', ''), r.get('outcome_group', ''), r.get('primary_code', ''),
                                             r.get('primary_article', ''), r.get('primary_part', ''),
                                             json.dumps(cmap.get(cid, {}), sort_keys=True)))
        out.append(J.CaseVec(id=cid, case_number=r.get('case_number') or '', court=r.get('court') or '',
                             date=r.get('decision_date') or '', code=r.get('primary_code') or '',
                             article=r.get('primary_article') or '', part=r.get('primary_part') or '',
                             instance=r.get('instance') or '', outcome=r.get('outcome_group') or 'unknown',
                             concepts=dict(cmap.get(cid, {})), stems=frozenset(),
                             verification=r.get('verification') or 'unverified', text_len=int(r.get('text_len') or 0),
                             is_demo=bool(r.get('is_demo')), content=hashlib.sha256(content.encode()).hexdigest()[:16]))
    return out


def edition_of(date: str, boundaries: list[str]) -> str:
    if not boundaries:
        return ''
    if not date:
        return 'невідома дата'
    b = sorted(boundaries)
    prev = '…'
    for x in b:
        if date < x:
            return f'{prev} — {x}'
        prev = x
    return f'з {prev}'


class Lab:
    def __init__(self, engine):
        self.engine = engine
        self.storage = engine.storage
        self.onto = engine.onto

    # --- проєкти --------------------------------------------------------------------------------
    def create_project(self, title: str, *, question: str = '', hypothesis: str = '', notes: str = '', user_id: int = 0) -> int:
        if not title.strip():
            raise ValueError('Назва дослідження порожня.')
        with self.storage.tx() as db:
            return db.execute('INSERT INTO rx_projects(user_id,title,question,hypothesis,notes,created_at,updated_at) '
                              'VALUES(?,?,?,?,?,?,?)', (user_id, title.strip()[:200], question, hypothesis, notes, now(), now())).lastrowid

    def _require_owner(self, table: str, record_id: int, user_id: int | None) -> None:
        """Scope private research records to the explicitly requested local account."""
        if user_id is None:
            return  # legacy internal workflows without authenticated user
        if table not in ('rx_projects', 'rx_cohorts', 'rx_experiments'):
            raise ValueError('Unsupported research table')
        row = self.storage.read().execute(f'SELECT user_id FROM {table} WHERE id=?', (record_id,)).fetchone()
        if row is None:
            raise KeyError(record_id)
        if int(row[0]) != int(user_id):
            raise PermissionError('Матеріал належить іншому користувачу.')

    def update_project(self, pid: int, *, user_id: int | None = None, **fields) -> None:
        self._require_owner('rx_projects', pid, user_id)
        allowed = {k: v for k, v in fields.items() if k in ('title', 'question', 'hypothesis', 'notes', 'archived')}
        if not allowed:
            return
        sets = ', '.join(f'{k}=?' for k in allowed)
        with self.storage.tx() as db:
            db.execute(f'UPDATE rx_projects SET {sets}, updated_at=? WHERE id=?', (*allowed.values(), now(), pid))

    def projects(self, user_id: int | None = None) -> list[dict]:
        q, a = 'SELECT * FROM rx_projects WHERE archived=0', ()
        if user_id is not None:
            q, a = q + ' AND user_id=?', (user_id,)
        return [dict(r) for r in self.storage.read().execute(q + ' ORDER BY updated_at DESC', a)]

    def project(self, pid: int, *, user_id: int | None = None) -> dict:
        self._require_owner('rx_projects', pid, user_id)
        r = self.storage.read().execute('SELECT * FROM rx_projects WHERE id=?', (pid,)).fetchone()
        if r is None:
            raise KeyError(pid)
        d = dict(r)
        d['cohorts'] = self.cohorts(pid)
        d['experiments'] = self.experiments(pid)
        return d

    # --- когорти --------------------------------------------------------------------------------
    def build_cohort(self, spec: CohortSpec) -> dict:
        """Формує когорту з журналом відбору (скільки справ відкинуто на кожному кроці і чому)."""
        st = self.storage
        flow = []
        all_ids = st.case_ids(include_demo=spec.include_demo)
        flow.append({'step': 'усі справи в базі' + (' (з ДЕМО)' if spec.include_demo else ' (без ДЕМО)'), 'n': len(all_ids)})
        ids = st.case_ids(article=spec.article, code=spec.code, part=spec.part, include_demo=spec.include_demo,
                          verified_only=spec.verified_only, date_from=spec.date_from, date_to=spec.date_to,
                          instances=[spec.instance] if spec.instance else ())
        flow.append({'step': 'норма / інстанція / період / рівень перевірки', 'n': len(ids)})
        rows = st.get_cases(ids, with_text=False) if ids else {}
        cmap = st.concept_map(ids) if ids else {}
        excluded = Counter()
        keep = []
        for cid in ids:
            r = rows.get(cid) or {}
            cv = cmap.get(cid, {})
            if spec.courts and (r.get('court') or '') not in spec.courts:
                excluded['інший суд'] += 1
                continue
            bad = False
            for c, pol in spec.include.items():
                v = cv.get(c)
                if v is None:
                    excluded[f'не визначено: {self.onto.label(c)}'] += 1
                    bad = True
                    break
                if v != int(pol):
                    excluded[f'не відповідає критерію: {self.onto.label(c)}'] += 1
                    bad = True
                    break
            if bad:
                continue
            if any(cv.get(c) == int(pol) for c, pol in spec.exclude.items()):
                excluded['критерій виключення'] += 1
                continue
            if spec.min_text_len and int(r.get('text_len') or 0) < spec.min_text_len:
                excluded['неповний текст'] += 1
                continue
            if spec.require_known_outcome and (r.get('outcome_group') or 'unknown') == 'unknown':
                excluded['результат не визначено'] += 1
                continue
            keep.append(cid)
        flow.append({'step': 'критерії включення / виключення', 'n': len(keep)})
        vecs = vectors(self.engine, keep)
        warnings = self.comparability_warnings(vecs, spec)
        return {'spec': spec.to_dict(), 'case_ids': keep, 'n': len(keep), 'flow': flow, 'excluded': dict(excluded),
                'data_hash': J.fingerprint(vecs), 'warnings': warnings, 'algo_version': LAB_VERSION,
                'outcomes': dict(Counter(v.outcome for v in vecs))}

    def comparability_warnings(self, vecs, spec: CohortSpec | None = None) -> list[str]:
        out = []
        norms = Counter((v.code, v.article, v.part) for v in vecs)
        if len({(c, a) for c, a, _ in norms}) > 1:
            out.append('Когорта містить різні статті / кодекси — результати юридично незіставні. Уточніть норму.')
        elif len({p for _, _, p in norms if p}) > 1:
            out.append('Когорта змішує різні частини статті — санкції та склад відрізняються.')
        insts = Counter(v.instance for v in vecs if v.instance)
        if len(insts) > 1:
            out.append('Когорта змішує інстанції (' + ', '.join(insts) + ') — результати першої інстанції й перегляду '
                       'мають різну природу.')
        if any(v.is_demo for v in vecs):
            out.append('У когорті є ДЕМО-записи (синтетичні) — висновки не стосуються реальної практики.')
        unver = sum(1 for v in vecs if v.verification in ('unverified', ''))
        if vecs and unver:
            out.append(f'{unver} з {len(vecs)} рішень не звірені з першоджерелом.')
        if spec is not None and spec.edition_boundaries:
            eds = Counter(edition_of(v.date, spec.edition_boundaries) for v in vecs)
            if len(eds) > 1:
                out.append('Когорта охоплює кілька редакцій норми (' + '; '.join(f'{k}: {n}' for k, n in eds.items()) +
                           ') — порівнюйте в межах однієї редакції або стратифікуйте за редакцією.')
        return out

    def save_cohort(self, built: dict, *, project_id: int | None = None, user_id: int = 0, name: str = '') -> int:
        if project_id is not None:
            self._require_owner('rx_projects', project_id, user_id)
        with self.storage.tx() as db:
            return db.execute('INSERT INTO rx_cohorts(project_id,user_id,name,spec_json,case_ids_json,data_hash,n,excluded_json,'
                              'algo_version,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)',
                              (project_id, user_id, (name or built['spec'].get('name') or 'Когорта')[:200],
                               json.dumps(built['spec'], ensure_ascii=False), json.dumps(built['case_ids']), built['data_hash'],
                               built['n'], json.dumps({'flow': built['flow'], 'excluded': built['excluded'],
                                                       'warnings': built['warnings']}, ensure_ascii=False),
                               built['algo_version'], now())).lastrowid

    def save_sample(self, case_ids: list[int], *, name: str, project_id: int | None = None, user_id: int = 0,
                    origin: dict | None = None) -> int:
        """Зберегти довільну вибірку (наприклад, активну вибірку AI-діалогу) як когорту з відбитком даних."""
        vecs = vectors(self.engine, list(case_ids))
        built = {'spec': {'name': name, 'origin': origin or {}}, 'case_ids': [v.id for v in vecs], 'n': len(vecs),
                 'flow': [{'step': 'збережена вибірка', 'n': len(vecs)}], 'excluded': {},
                 'warnings': self.comparability_warnings(vecs), 'data_hash': J.fingerprint(vecs), 'algo_version': LAB_VERSION}
        return self.save_cohort(built, project_id=project_id, user_id=user_id, name=name)

    def cohort(self, cohort_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner('rx_cohorts', cohort_id, user_id)
        r = self.storage.read().execute('SELECT * FROM rx_cohorts WHERE id=?', (cohort_id,)).fetchone()
        if r is None:
            raise KeyError(cohort_id)
        d = dict(r)
        d['spec'] = json.loads(d.pop('spec_json'))
        d['case_ids'] = json.loads(d.pop('case_ids_json'))
        d.update(json.loads(d.pop('excluded_json') or '{}'))
        return d

    def cohorts(self, project_id: int | None = None, *, user_id: int | None = None) -> list[dict]:
        if project_id is not None:
            self._require_owner('rx_projects', project_id, user_id)
        q, a = 'SELECT id,project_id,name,n,data_hash,created_at FROM rx_cohorts', ()
        filters, vals = [], []
        if project_id is not None:
            filters.append('project_id=?')
            vals.append(project_id)
        if user_id is not None:
            filters.append('user_id=?')
            vals.append(user_id)
        if filters:
            q += ' WHERE ' + ' AND '.join(filters)
        return [dict(r) for r in self.storage.read().execute(q + ' ORDER BY id DESC', tuple(vals))]

    def data_status(self, cohort_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner('rx_cohorts', cohort_id, user_id)
        c = self.cohort(cohort_id)
        vecs = vectors(self.engine, c['case_ids'])
        now_hash = J.fingerprint(vecs)
        return {'saved_hash': c['data_hash'], 'current_hash': now_hash, 'unchanged': now_hash == c['data_hash'],
                'missing': len(c['case_ids']) - len(vecs)}

    # --- експерименти ---------------------------------------------------------------------------
    def _cases(self, ids: list[int], vecs=None) -> list[dict]:
        vecs = vecs if vecs is not None else vectors(self.engine, ids)
        out = []
        for v in vecs:
            out.append({'id': v.id, 'case_number': v.case_number, 'court': v.court, 'date': v.date, 'year': (v.date or '')[:4],
                        'code': v.code, 'article': v.article, 'part': v.part, 'instance': v.instance, 'outcome': v.outcome,
                        'concepts': v.concepts, 'text_len': v.text_len, 'verification': v.verification, 'is_demo': v.is_demo})
        return out

    def run(self, kind: str, cohort_id: int, params: dict, *, project_id: int | None = None, user_id: int = 0,
            save: bool = True, cancel=None) -> dict:
        self._require_owner('rx_cohorts', cohort_id, user_id)
        if project_id is not None:
            self._require_owner('rx_projects', project_id, user_id)
        c = self.cohort(cohort_id)
        params = dict(params or {})
        seed = int(params.get('seed', 21))
        vecs = vectors(self.engine, c['case_ids'])
        cases = self._cases(c['case_ids'], vecs=vecs)
        data_hash = J.fingerprint(vecs)
        if kind == 'uncertainty':
            result = self._uncertainty(cases, params, seed, cancel=cancel)
        elif kind == 'hypothesis_groups':
            result = self._hypothesis(cases, params, seed, spec=c['spec'], cancel=cancel)
        else:
            raise ValueError(f'Невідомий тип експерименту: {kind}')
        result['cohort'] = {'id': cohort_id, 'name': c['name'], 'n': len(cases), 'data_hash': data_hash,
                            'data_changed_since_cohort': data_hash != c['data_hash'], 'warnings': c.get('warnings', [])}
        rh = canonical_hash({k: v for k, v in result.items() if k != 'cohort'})
        result['result_hash'] = rh
        if save:
            with self.storage.tx() as db:
                result['experiment_id'] = db.execute(
                    'INSERT INTO rx_experiments(project_id,cohort_id,user_id,kind,params_json,data_hash,algo_version,seed,'
                    'result_json,result_hash,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                    (project_id if project_id is not None else c.get('project_id'), cohort_id, user_id, kind,
                     json.dumps(params, ensure_ascii=False), data_hash, f'{LAB_VERSION}+{U.UQ_VERSION}', seed,
                     json.dumps(result, ensure_ascii=False, default=str), rh, now())).lastrowid
        return result

    def experiment(self, exp_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner('rx_experiments', exp_id, user_id)
        r = self.storage.read().execute('SELECT * FROM rx_experiments WHERE id=?', (exp_id,)).fetchone()
        if r is None:
            raise KeyError(exp_id)
        d = dict(r)
        d['params'] = json.loads(d.pop('params_json'))
        d['result'] = json.loads(d.pop('result_json'))
        return d

    def experiments(self, project_id: int | None = None, *, user_id: int | None = None) -> list[dict]:
        if project_id is not None:
            self._require_owner('rx_projects', project_id, user_id)
        q, a = 'SELECT id,project_id,cohort_id,kind,seed,data_hash,result_hash,algo_version,created_at FROM rx_experiments', ()
        filters, vals = [], []
        if project_id is not None:
            filters.append('project_id=?')
            vals.append(project_id)
        if user_id is not None:
            filters.append('user_id=?')
            vals.append(user_id)
        if filters:
            q += ' WHERE ' + ' AND '.join(filters)
        return [dict(r) for r in self.storage.read().execute(q + ' ORDER BY id DESC', tuple(vals))]

    def reproduce(self, exp_id: int, *, user_id: int | None = None) -> dict:
        self._require_owner('rx_experiments', exp_id, user_id)
        e = self.experiment(exp_id)
        again = self.run(e['kind'], e['cohort_id'], e['params'], user_id=e['user_id'], save=False)
        return {'experiment_id': exp_id, 'data_unchanged': again['cohort']['data_hash'] == e['data_hash'],
                'result_identical': again['result_hash'] == e['result_hash'], 'saved_hash': e['result_hash'],
                'new_hash': again['result_hash'], 'algo_version_saved': e['algo_version'],
                'algo_version_now': f'{LAB_VERSION}+{U.UQ_VERSION}'}

    # --- методи ---------------------------------------------------------------------------------
    def default_features(self, cases: list[dict], *, k: int = 3) -> list[str]:
        """Ознаки для страт за замовчуванням: докази / процедура, що визначені щонайменше в половині справ і мають
        обидва значення (інакше страта нічого не розрізняє)."""
        cnt = Counter()
        both = defaultdict(set)
        for c in cases:
            for f, v in c['concepts'].items():
                co = self.onto.get(f)
                if co is not None and co.role in ('evidence', 'procedure', 'fact'):
                    cnt[f] += 1
                    both[f].add(v)
        n = max(1, len(cases))
        cands = [f for f, m in cnt.most_common() if m / n >= 0.5 and len(both[f]) == 2]
        ev = [f for f in cands if self.onto.get(f).role == 'evidence']
        return (ev + [f for f in cands if f not in ev])[:k]

    def _uncertainty(self, cases, params, seed, *, cancel=None) -> dict:
        feats = params.get('features') or self.default_features(cases)
        res = U.analyze(cases, feats, min_n=int(params.get('min_n', 5)), B=int(params.get('B', 1000)), seed=seed,
                        unknown_as_category=bool(params.get('unknown_as_category', True)), onto=self.onto,
                        cancel=cancel)
        res['kind'] = 'uncertainty'
        res['feature_labels'] = {f: self.onto.label(f) for f in feats}
        res['explanation'] = explain_uncertainty(res)
        return res

    def _hypothesis(self, cases, params, seed, *, spec: dict, cancel=None) -> dict:
        group_by = params.get('group_by', 'court')
        feats = params.get('features') or self.default_features(cases)
        extra = list(params.get('extra_strata') or [])
        boundaries = (spec or {}).get('edition_boundaries') or params.get('edition_boundaries') or []
        min_group = int(params.get('min_group', 3))
        B = int(params.get('B', 2000))
        known = [c for c in cases if c['outcome'] != 'unknown']
        n_unknown = len(cases) - len(known)
        cats = Counter(c['outcome'] for c in known)
        positive = params.get('positive') or (cats.most_common(1)[0][0] if cats else '')

        def gval(c):
            if group_by == 'edition':
                return edition_of(c['date'], boundaries)
            return str(c.get(group_by) or '—')

        def skey(c):
            k = U.stratum_key(c['concepts'], feats, unknown_as_category=bool(params.get('unknown_as_category', True)))
            if k is None:
                return None
            for e in extra:
                k = k + ((edition_of(c['date'], boundaries) if e == 'edition' else str(c.get(e) or '—')),)
            return k
        rows, dropped = [], 0
        for c in known:
            k = skey(c)
            if k is None:
                dropped += 1
                continue
            rows.append((k, gval(c), c['outcome']))
        test = U.stratified_permutation_test(rows, B=B, seed=seed, min_group=min_group, cancel=cancel)
        rates = U.standardized_rates(rows, positive, B=min(B, 1000), seed=seed, min_group=min_group, cancel=cancel) if positive else []
        dist = defaultdict(Counter)
        for _, g, y in rows:
            dist[g][y] += 1
        factors = {'рік рішення': lambda c: c['year'] or '—', 'інстанція': lambda c: c['instance'] or '—',
                   'частина статті': lambda c: c['part'] or '—',
                   'повний текст': lambda c: 'так' if c['text_len'] >= 600 else 'ні',
                   'перевірка джерела': lambda c: c['verification'] or '—'}
        if boundaries:
            factors['редакція норми'] = lambda c: edition_of(c['date'], boundaries)
        # ознаки страт уже контролюються (порівняння лише всередині страт) — їх не позначаємо як фактори змішування;
        # перевіряються інші поширені ознаки, яких немає в X
        common = Counter(f for c in known for f in c['concepts'] if f not in feats)
        for f, m in common.most_common(6):
            if m >= max(3, len(known) // 5):
                factors[f'ознака поза стратами: {self.onto.label(f)}'] = (
                    lambda ff: (lambda c: {1: 'так', -1: 'ні'}.get(c['concepts'].get(ff), 'невідомо')))(f)
        for c in known:
            c['_group'] = gval(c)
        conf = U.imbalance(known, '_group', {k: v for k, v in factors.items()
                                             if not (group_by == 'year' and k == 'рік рішення')})
        adequacy = {'n_total': len(cases), 'n_known_outcome': len(known), 'n_unknown_outcome': n_unknown,
                    'n_dropped_unknown_strata': dropped, 'n_in_test': test.get('n_used', 0),
                    'groups': len(dist), 'small_groups': [g for g, c in dist.items() if sum(c.values()) < min_group]}
        warnings = []
        if n_unknown:
            warnings.append(f'{n_unknown} справ з невідомим результатом виключено з розподілів і тесту.')
        if not test.get('testable'):
            warnings.append('Тест неможливий: ' + test.get('reason', ''))
        flagged = [c['factor'] for c in conf if c['flag']]
        if flagged:
            warnings.append('Можливі фактори змішування (розподіл помітно різниться між групами): ' + ', '.join(flagged) +
                            '. Додайте їх до страт (extra_strata) і перевірте, чи зберігається відмінність.')
        res = {'kind': 'hypothesis_groups', 'group_by': group_by, 'features': feats,
               'feature_labels': {f: self.onto.label(f) for f in feats}, 'extra_strata': extra, 'positive': positive,
               'positive_label': OUTCOME_UK.get(positive, positive), 'test': test, 'standardized_rates': rates,
               'distributions': {g: dict(c) for g, c in dist.items()}, 'confounders': conf, 'adequacy': adequacy,
               'warnings': warnings, 'method_notes': METHOD_NOTES,
               'cases_by_group': {g: [c['id'] for c in known if gval(c) == g] for g in dist}}
        res['explanation'] = explain_hypothesis(res)
        return res


METHOD_NOTES = [
    'Порівняння виконується лише всередині страт — груп справ з однаковими значеннями врахованих ознак (X).',
    'Стратифікований перестановочний тест не спирається на асимптотику χ² і придатний для малих вибірок; p-значення — '
    'частка перестановок (у межах страт), за яких статистика не менша за спостережену, з поправкою (+1)/(B+1).',
    'Стандартизовані частки (пряма стандартизація на спільний розподіл страт) з 95 % інтервалами (Агресті–Коул у стратах) '
    'показують величину відмінності; p-значення саме по собі не показує її величину.',
    'Контроль стосується лише врахованих ознак; неспостережені обставини можуть пояснювати відмінність.',
    'Статистична відмінність не є доказом порушень, упередженості чи корупції і не встановлює причинного зв\'язку.',
]


def _f(x, nd=3):
    return '—' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def explain_uncertainty(res: dict) -> list[str]:
    A, B, C = res['A_heterogeneity'], res['B_incompleteness'], res['C_instability']
    out = [f'A. Неоднорідність: H(Y|X) = {_f(A["H_Y_given_X"])} біт (поправка Міллера–Медоу {_f(A["H_Y_given_X_mm"])}; '
           f'максимум для {A["K"]} категорій — {_f(A["H_max"])}); H(Y) = {_f(A["H_Y_covered"])}; '
           f'I(Y;X) = {_f(A["I_Y_X"])} біт. Страт із n ≥ {A["min_n"]}: {A["strata_used"]} з {A["strata_total"]}, '
           f'покриття {_f(A["coverage"], 2) if A["coverage"] is not None else "—"}.']
    if B.get('n'):
        out.append(f'B. Неповнота даних: невідомий результат — {B["unknown_outcomes"]} з {B["n"]} ({B["u_out"]:.0%}); '
                   f'без повного тексту — {B["no_full_text"]}; середня частка невизначених ключових ознак — '
                   f'{_f(B["u_feat"], 2)}.')
    if C.get('ci95'):
        out.append(f'C. Стабільність: 95 % бутстреп-інтервал H(Y|X) [{C["ci95"][0]:.3f}; {C["ci95"][1]:.3f}] '
                   f'(ширина {C["width"]:.3f} біт, B = {C["B"]}, зерно {C["seed"]}).' +
                   (' Висновок НЕСТАБІЛЬНИЙ: ' + ' '.join(C['flags']) if C.get('unstable') else ''))
    else:
        out.append('C. Стабільність: оцінити неможливо — немає страт з достатньою кількістю справ.')
    if not res['meaningful']:
        out.append('Показники A можуть бути незмістовними: ' + ' '.join(res['meaningful_reasons']))
    return out


def explain_hypothesis(res: dict) -> list[str]:
    t = res['test']
    out = []
    if not t.get('testable'):
        return ['Гіпотезу не перевірено: ' + t.get('reason', '') + ' Розподіли нижче — описові.']
    out.append(f'Порівняно групи «{res["group_by"]}» у {t["strata_used"]} стратах (n = {t["n_used"]}). '
               f'Стратифікований перестановочний тест: T = {t["T_G2"]:.2f}, p = {t["p_value"]:.4f} (B = {t["B"]}). '
               f'Умовна взаємна інформація I(Y;G|X) = {t["I_Y_G_given_X_bits"]:.3f} біт.')
    rr = [r for r in res['standardized_rates'] if r.get('rate') is not None]
    if rr:
        hi, lo = rr[0], rr[-1]
        out.append(f'Стандартизована частка «{res["positive_label"]}»: від {lo["rate"]:.0%} ({lo["group"]}, 95 % ДІ '
                   f'{lo["ci95"][0]:.0%}–{lo["ci95"][1]:.0%}) до {hi["rate"]:.0%} ({hi["group"]}, 95 % ДІ '
                   f'{hi["ci95"][0]:.0%}–{hi["ci95"][1]:.0%}).')
    if t['p_value'] < 0.05:
        out.append('За врахованих ознак розподіл результатів різниться між групами сильніше, ніж очікувалося б за '
                   'випадкового розподілу справ між ними. Це не встановлює причини відмінності.')
    else:
        out.append('Даних недостатньо, щоб відхилити припущення про однаковий розподіл результатів між групами за '
                   'врахованих ознак (це не доводить, що відмінностей немає).')
    out += res['warnings']
    return out
