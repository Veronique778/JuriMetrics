"""JuriMetrics 22.0 — конвеєр обробки документа.

SOURCE → IMPORT (opendata.py) → VALIDATION → NORMALIZATION → DEDUPLICATION → DOCUMENT PARSING → FACT EXTRACTION →
LEGAL CLASSIFICATION → SEARCH INDEXING → ANALYTICS.

Тут — етапи після імпорту: розбиття на частини, норми, реквізити з тексту (для ручних документів), категорія,
твердження (assertions.py), докази (v20.4 legal_facts), учасники, процесуальні події, результат за модулем категорії,
табличні ознаки (extracted_features), індекс FTS5. Обробка пакетна, відновлювана (стан у ``decisions.pipeline_state``),
зі скасуванням і прогресом. Автоматичні значення мають позначку 'auto' і не перезаписують експертні ('expert_*').
"""
from __future__ import annotations

import json
import os
import re
import time
import zlib
from typing import Callable

from jurimetrics_ai.autonomous_engine.dates import extract_dates
from jurimetrics_ai.autonomous_engine.norms import CODE_NAMES, choose_primary_norm, extract_norms, parse_case_number
from jurimetrics_ai.autonomous_engine.profile import detect_instance
from jurimetrics_ai.autonomous_engine.sections import segment
from jurimetrics_ai.autonomous_engine.text import content_stems

from . import categories as cats
from .assertions import ACTOR_ROLE, _ACTOR_RES, AssertionEngine, default_ontology
from .schema import CorpusDB, now
from .similarity import reasoning_tf

PIPELINE_VERSION = 'pipe-22.1.1'   # фінальний аудит 2026-11-09: D6 (коди норм у переліках) — тексти переобробляються
EVIDENCE_STATE_UK = {'present': 'є (дослідження не описано)', 'absent': 'відсутній', 'not_examined': 'є, але суд не дослідив',
                     'examined': 'суд дослідив', 'rejected': 'суд відхилив / визнав недопустимим', 'mentioned': 'згадано',
                     'conflict': 'суперечливі відомості'}
FEATURE_UK = {
    'facts_summary': 'Фактичні обставини', 'position_accusation': 'Позиція позивача / обвинувачення',
    'position_defense': 'Позиція відповідача / захисту', 'court_established': 'Визнані судом факти',
    'disputed': 'Оспорювані обставини', 'evidence_assessment': 'Оцінка доказів', 'procedural_violations': 'Процесуальні порушення',
    'legal_reasoning': 'Правова аргументація', 'court_motivation': 'Мотивування суду', 'dispositive': 'Резолютивна частина',
    'outcome_reasons': 'Причини результату', 'legislation_version': 'Редакція законодавства (згадана в тексті)',
    'req_case_number': 'Номер справи (з тексту)', 'req_court': 'Суд (з тексту)', 'req_date': 'Дата рішення (з тексту)',
    'req_form': 'Форма рішення (з тексту)',
}
_COURT_RE = re.compile(r"((?:[А-ЯІЇЄҐ][\w'’-]+\s+){0,4}(?:районн\w+|міськ\w+|міськрайонн\w+|окружн\w+|апеляційн\w+|господарськ\w+|"
                       r"адміністративн\w+|Верховн\w+|Вищ\w+)\s+(?:[\w'’-]+\s+){0,4}?суд\w*(?:\s+(?:міста|м\.|області|[А-ЯІЇЄҐ][\w'’-]+))"
                       r"{0,3})", re.U)
_FORM_RE = re.compile(r"\b(ВИРОК|РІШЕННЯ|ПОСТАНОВА|УХВАЛА|ОКРЕМА\s+УХВАЛА|СУДОВИЙ\s+НАКАЗ|ДОДАТКОВЕ\s+РІШЕННЯ)\b")
_VERSION_RE = re.compile(r"(?:в|у)\s+редакції\s+(?:Закону\s+(?:України\s+)?)?(?:[^.;]{0,120}?)?(?:від\s+)?(\d{1,2}\.\d{1,2}\.\d{4}|\d{4}\s+року)",
                         re.I | re.U)
_VIOLATION_CONCEPTS = {'pr_protocol_defect': 1, 'pr_rights_explained': -1, 'pr_hearing_notice': -1, 'arg_unlawful_stop': 1,
                       'arg_inadmissible': 1, 'pr_exam_instruction': -1, 'pr_limitation': 1}
_EVAL_RE = re.compile(r"належн\w+|допустим\w+|достовірн\w+|критично|не\s+бере\s+до\s+уваги|відхиля\w+|спростову\w+|"
                      r"оцінивши|оцінюючи|достатн\w+", re.I)
_REASON_RE = re.compile(r"^(?:таким\s+чином|отже|за\s+таких\s+обставин|з\s+урахуванням|враховуючи|у\s+зв'язку\s+з\s+цим|"
                        r"оскільки|відтак)", re.I)


def _snip(clean: str, a: int, b: int, limit: int = 500) -> str:
    return re.sub(r'\s+', ' ', clean[a:b]).strip()[:limit]


class Pipeline:
    def __init__(self, db: CorpusDB, engine: AssertionEngine | None = None):
        self.db = db
        self.engine = engine or AssertionEngine()
        self.onto = self.engine.onto

    # ── вибір документів ──
    def pending_ids(self, *, limit: int | None = None, force: bool = False, ids=None) -> list[int]:
        with self.db.read() as c:
            if ids is not None:
                return list(ids)
            sql = 'SELECT id FROM decisions WHERE has_text=1'
            if not force:
                sql += " AND (pipeline_version IS NULL OR pipeline_version != ? OR pipeline_state != 'done')"
                args = (PIPELINE_VERSION,)
            else:
                args = ()
            sql += ' ORDER BY id' + (f' LIMIT {int(limit)}' if limit else '')
            return [r[0] for r in c.execute(sql, args)]

    def run(self, *, ids=None, force: bool = False, cancel: Callable[[], bool] | None = None, progress=None,
            batch: int = 25, workers: int | None = None) -> dict:
        """Обробка документів. ``workers`` > 1 — розбір у окремих процесах (spawn, як на Windows); запис у базу — лише в
        поточному процесі. None — автоматично: паралельно, якщо документів ≥ 300 і ядер ≥ 3; за будь-якої помилки пулу —
        послідовна обробка (результат той самий)."""
        cancel = cancel or (lambda: False)
        todo = self.pending_ids(force=force, ids=ids)
        t0 = time.perf_counter()
        if workers is None:
            cpu = os.cpu_count() or 1
            workers = min(4, cpu - 1) if (len(todo) >= 300 and cpu >= 3) else 0
        stat = {'done': 0, 'errors': 0, 'mode': 'serial'}
        pool = None
        if workers and workers > 1:
            try:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=_worker_init)
                stat['mode'] = f'parallel×{workers}'
            except Exception as exc:  # noqa: BLE001 — середовище без підтримки процесів → послідовно
                stat['mode'] = f'serial (паралельна обробка недоступна: {exc})'
                pool = None
        step = batch * (workers if pool else 1)
        try:
            for i in range(0, len(todo), step):
                if cancel():
                    break
                chunk = todo[i:i + step]
                results = None
                if pool is not None:
                    try:
                        items = []
                        for did in chunk:
                            d, text = self.load(did)
                            items.append((did, text, d))
                        results = list(pool.map(_worker_analyze, items, chunksize=max(1, batch // 4)))
                    except Exception as exc:  # noqa: BLE001 — збій пулу → решта послідовно
                        stat['mode'] = f'serial (пул процесів зупинено: {type(exc).__name__})'
                        pool.shutdown(cancel_futures=True)
                        pool = None
                        results = None
                if results is None:
                    results = []
                    for did in chunk:
                        try:
                            results.append(self.process_one(did))
                        except Exception as exc:  # noqa: BLE001 — помилка одного документа не зупиняє конвеєр
                            results.append({'id': did, 'error': f'{type(exc).__name__}: {exc}'})
                self._write_results(results, stat)
                if progress:
                    progress({'stage': 'pipeline', 'done': min(i + step, len(todo)), 'total': len(todo), 'errors': stat['errors']})
        finally:
            if pool is not None:
                pool.shutdown()
        done = stat['done']
        return {'processed': done, 'errors': stat['errors'], 'total': len(todo), 'cancelled': cancel(), 'mode': stat['mode'],
                'seconds': round(time.perf_counter() - t0, 2), 'per_doc_ms': round(1000 * (time.perf_counter() - t0) / max(1, done), 1)}

    def _write_results(self, results, stat) -> None:
        with self.db.write() as c:
            for r in results:
                if r.get('error'):
                    stat['errors'] += 1
                    c.execute("UPDATE decisions SET pipeline_state='error', pipeline_error=?, processed_at=? WHERE id=?",
                              (r['error'][:500], now(), r['id']))
                else:
                    self._save(c, r)
                    stat['done'] += 1

    # ── один документ (без запису) ──
    def load(self, did: int) -> tuple[dict, str]:
        with self.db.read() as c:
            d = c.execute('SELECT d.*, ct.name AS court_name FROM decisions d LEFT JOIN courts ct ON ct.id=d.court_id WHERE d.id=?',
                          (did,)).fetchone()
            if d is None:
                raise KeyError(did)
            # V24.1: обробляється саме ПОТОЧНИЙ текст рішення (хеш = decisions.text_sha256), а не будь-який документ
            s = c.execute("SELECT text FROM source_documents WHERE decision_id=? ORDER BY CASE WHEN sha256=? THEN 0 ELSE 1 END, "
                          "CASE kind WHEN 'full_text' THEN 0 ELSE 1 END, id DESC LIMIT 1", (did, d['text_sha256'])).fetchone()
        return dict(d), (s['text'] if s else '') or ''

    def process_one(self, did: int) -> dict:
        d, text = self.load(did)
        return self.analyze(text, meta=d) | {'id': did}

    def analyze(self, text: str, *, meta: dict | None = None) -> dict:
        meta = dict(meta or {})
        seg = segment(text)
        clean = seg.clean
        out: dict = {'features': {}, 'norms': [], 'evidence': [], 'parties': [], 'proceedings': [], 'sections': dict(seg.spans)}
        head = clean[:max(seg.spans.get('header', (0, 0))[1], min(len(clean), 2500))]
        # реквізити з тексту (не замінюють офіційні метадані — лише доповнюють порожні поля)
        nums = parse_case_number(head) or parse_case_number(clean[:5000])
        if nums:
            pos = clean.find(nums[0])
            out['features']['req_case_number'] = (nums[0], pos, pos + len(nums[0]), 'medium')
        m = _COURT_RE.search(head)
        if m:
            out['features']['req_court'] = (re.sub(r'\s+', ' ', m.group(1)).strip(), m.start(1), m.end(1), 'medium')
        ds = extract_dates(head, limit=10)
        if ds:
            out['features']['req_date'] = (ds[0].iso(), ds[0].start, ds[0].end, 'low')
        m = _FORM_RE.search(head)
        if m:
            out['features']['req_form'] = (m.group(1).capitalize(), m.start(1), m.end(1), 'medium')
        # норми
        norms = extract_norms(clean)
        for n in norms:
            # «ст. 241-246 КАС» — діапазон статей, а не стаття «241-24» (обмеження розбору v20): беремо першу статтю
            if '-' in n.article and n.end < len(clean) and clean[n.end:n.end + 1].isdigit():
                n.article = n.article.split('-')[0]
        prim = choose_primary_norm(norms)
        seen = {}
        for n in norms:
            key = (n.code or '', n.article, n.part or '', n.point or '')
            if key not in seen:
                seen[key] = {'code': n.code or '', 'article': n.article, 'part': n.part or '', 'point': n.point or '', 'mentions': 0,
                             'quote': _snip(clean, n.start, n.end, 200), 'start': n.start, 'end': n.end,
                             'section': _section_of(seg.spans, n.start),
                             'role': 'primary' if (prim and (n.code, n.article) == (prim.code, prim.article)) else 'mentioned'}
            seen[key]['mentions'] += 1
        # «ст. 130 КУпАП» без частини + «ч. 1 ст. 130 КУпАП» → одна норма з частиною 1 (якщо частина однозначна)
        for key in [k for k in seen if k[2] == '']:
            specific = [k for k in seen if k[:2] == key[:2] and k[2] and k[3] == key[3]]
            if len({k[2] for k in specific}) == 1 and key in seen:
                tgt = seen[specific[0]]
                tgt['mentions'] += seen[key]['mentions']
                if seen[key]['role'] == 'primary':
                    tgt['role'] = 'primary'
                del seen[key]
        out['norms'] = list(seen.values())
        out['legal_refs'] = _universal_refs(clean, seg.spans)
        primary_code = prim.code if prim else ''
        # категорія
        cat = meta.get('category')
        basis = meta.get('category_basis')
        if not cat:
            cat, basis = cats.detect(primary_code=primary_code, court_name=meta.get('court_name') or
                                     (out['features'].get('req_court') or ('',))[0])
        out['category'], out['category_basis'] = cat or None, basis
        instance = meta.get('instance') or detect_instance(meta.get('court_name') or (out['features'].get('req_court') or ('',))[0],
                                                           clean) or None
        out['instance'] = instance
        # результат за модулем категорії
        mod = cats.get(cat) if cat else None
        if seg.dispositive_found:
            a0, b0 = seg.spans['dispositive']
            disp = clean[a0:b0]
            out['features']['dispositive'] = (_snip(clean, a0, b0, 3000), a0, b0, 'high')
        else:
            disp, a0 = '', 0
        if mod is not None:
            res = mod.classify(disp, instance=instance or '', offset=a0)
        else:
            res = cats.OutcomeResult(cat or '', basis='категорію судочинства не визначено — класифікатор результату не застосовано')
        out['outcome'] = res.to_dict()
        # твердження
        fa = self.engine.analyze(clean, kind='document', sections=seg.spans)
        out['assertions'] = [a.to_dict() for a in fa.assertions]
        out['states'] = {k: v.to_dict() for k, v in fa.states.items()}
        established = [st.label for st in fa.states.values() if st.status == 'ESTABLISHED_BY_COURT']
        disputed = [st.label for st in fa.states.values() if st.status == 'DISPUTED']
        if established:
            out['features']['court_established'] = ('; '.join(established), None, None, 'medium')
        if disputed:
            out['features']['disputed'] = ('; '.join(disputed), None, None, 'medium')
        viol = []
        for cid, sign in _VIOLATION_CONCEPTS.items():
            st = fa.states.get(cid)
            if st is None:
                continue
            pos = st.status in ('ESTABLISHED_BY_COURT', 'SUPPORTED', 'ALLEGED')
            neg = st.status in ('DENIED',) or st.court_finding == 'established_negation'
            if (sign > 0 and pos) or (sign < 0 and neg):
                viol.append(f'{st.label} — {st.status}')
        if viol:
            out['features']['procedural_violations'] = ('; '.join(viol), None, None, 'low')
        # докази (v20.4: п'ять станів доказу)
        out['evidence'] = self._evidence(clean)
        # учасники
        seen_roles = set()
        for key, role, label, rx in _ACTOR_RES:
            if key in ('court', 'protocol'):
                continue
            mm = rx.search(clean[:min(len(clean), 20000)])
            if mm and key not in seen_roles:
                seen_roles.add(key)
                out['parties'].append({'role': key, 'mention': mm.group(0)[:80], 'start': mm.start(), 'end': mm.end()})
        # процесуальні події (дата + процесуальна дія в одному реченні)
        for dref in extract_dates(clean, limit=40):
            win = clean[max(0, dref.start - 160):dref.end + 160]
            ev = re.search(r"(надійш\w+|призначен\w+|відкрит\w+|зупинен\w+|відкладен\w+|складено\s+протокол|затриман\w+|"
                           r"подан\w+\s+(?:апеляційн|касаційн|позов)|ухвал\w+|постанов\w+)", win, re.I)
            if ev:
                out['proceedings'].append({'event_type': ev.group(1).casefold()[:40], 'event_date': dref.iso(),
                                           'quote': _snip(clean, max(0, dref.start - 120), dref.end + 120, 300),
                                           'start': dref.start, 'end': dref.end})
        # позиції сторін, мотивування, аргументація, причини результату
        pros, defs, motiv, law, reasons, evals = [], [], [], [], [], []
        for s in seg.sentences:
            if s.section == 'dispositive':
                continue
            who = _actor_role(s.text)
            if s.role == 'party' or (who and s.section in ('positions', 'facts') and who != 'court'):
                (defs if who in ('defense', 'respondent') else pros if who in ('prosecution', 'claimant') else []).append(s)
            if s.section == 'reasoning' and s.role == 'court':
                motiv.append(s)
            if s.role == 'law':
                law.append(s)
            if s.section == 'reasoning' and _REASON_RE.match(s.text):
                reasons.append(s)
            if s.section == 'reasoning' and _EVAL_RE.search(s.text) and re.search(r'доказ|відеозапис|протокол|пояснен|показан|акт',
                                                                                    s.text, re.I):
                evals.append(s)
        facts_a, facts_b = seg.spans.get('facts', (0, 0))
        if facts_b > facts_a:
            out['features']['facts_summary'] = (_snip(clean, facts_a, facts_b, 900), facts_a, min(facts_b, facts_a + 900), 'medium')
        for key, items, k in (('position_accusation', pros, 3), ('position_defense', defs, 3), ('court_motivation', motiv, 3),
                              ('legal_reasoning', law, 3), ('outcome_reasons', reasons[-3:], 3), ('evidence_assessment', evals, 3)):
            if items:
                sel = items[:k]
                out['features'][key] = (' … '.join(re.sub(r'\s+', ' ', x.text)[:400] for x in sel), sel[0].start, sel[0].end, 'low')
        vm = _VERSION_RE.search(clean)
        if vm:
            out['features']['legislation_version'] = (_snip(clean, vm.start(), vm.end(), 200), vm.start(), vm.end(), 'medium')
        for k, v in (res.details or {}).items():
            out['features']['outcome_detail.' + k] = (json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v, None, None,
                                                      res.confidence)
        out['stems'] = ' '.join(content_stems(clean))
        ra, rb = seg.spans.get('reasoning', (0, 0))
        if rb - ra < 200:              # мотивувальну частину не виділено — беремо основну частину без вступу й резолютивної
            ra, rb = seg.spans.get('facts', (0, 0))[0], seg.spans.get('dispositive', (len(clean), 0))[0]
        out['reasoning_tf'] = reasoning_tf(content_stems(clean[ra:rb])) if rb > ra else {}
        out['text_len'] = len(clean)
        return out

    def _evidence(self, clean: str) -> list[dict]:
        from jurimetrics_ai.autonomous_engine.legal_facts import FALSE, TRUE, extract_facts
        try:
            sheet = extract_facts(clean, self.onto, kind='document')
        except Exception:  # noqa: BLE001 — модуль доказів v20.4 не повинен зупиняти обробку
            return []
        out = []
        for cid, c in self.onto.concepts.items():
            if c.role != 'evidence':
                continue
            ex = sheet.value(f'{cid}.exists', family=False)
            exm = sheet.value(f'{cid}.examined', family=False)
            rej = sheet.value(f'{cid}.rejected', family=False)
            mentioned = sheet.value(f'{cid}.mentioned', family=False)
            if rej.value == TRUE:
                state, fv = 'rejected', rej
            elif exm.value == TRUE:
                state, fv = 'examined', exm
            elif exm.value == FALSE:
                state, fv = 'not_examined', exm
            elif ex.value == TRUE:
                state, fv = 'present', ex
            elif ex.value == FALSE:
                state, fv = 'absent', ex
            elif mentioned.value == TRUE:
                state, fv = 'mentioned', mentioned
            else:
                continue
            best = fv.best
            out.append({'evidence_type': cid, 'label': c.label, 'state': state, 'quote': best.quote[:400] if best else '',
                        'start': best.start if best else None, 'end': best.end if best else None,
                        'assessment': (best.context if best else ''), 'confidence': 'medium' if best and best.context == 'court'
                        else 'low'})
        return out

    # ── запис ──
    def _save(self, c, r: dict) -> None:
        did = r['id']
        ts = now()
        prev = c.execute('SELECT category, category_basis, cause_num, adjudication_date, instance, data_level FROM decisions WHERE id=?',
                         (did,)).fetchone()
        c.execute("DELETE FROM factual_assertions WHERE decision_id=? AND verified='auto'", (did,))
        c.execute("DELETE FROM fact_states WHERE decision_id=? AND verified='auto'", (did,))
        c.execute("DELETE FROM evidence_items WHERE decision_id=? AND verified='auto'", (did,))
        c.execute("DELETE FROM extracted_features WHERE decision_id=? AND verified='auto'", (did,))
        c.execute('DELETE FROM parties WHERE decision_id=?', (did,))
        c.execute('DELETE FROM proceedings WHERE decision_id=?', (did,))
        c.execute('DELETE FROM decision_norms WHERE decision_id=?', (did,))
        c.execute('DELETE FROM decision_sections WHERE decision_id=?', (did,))
        for name, (a, b) in r['sections'].items():
            if b > a:
                c.execute('INSERT INTO decision_sections(decision_id, section, start, end_) VALUES(?,?,?,?)', (did, name, a, b))
        for n in r['norms']:
            c.execute('INSERT OR IGNORE INTO legal_norms(code, article, part, point, title) VALUES(?,?,?,?,?)',
                      (n['code'], n['article'], n['part'], n['point'], CODE_NAMES.get(n['code'])))
            nid = c.execute('SELECT id FROM legal_norms WHERE code=? AND article=? AND part=? AND point=?',
                            (n['code'], n['article'], n['part'], n['point'])).fetchone()[0]
            c.execute('INSERT OR REPLACE INTO decision_norms(decision_id, norm_id, role, mentions, quote, start, end_, section) '
                      'VALUES(?,?,?,?,?,?,?,?)', (did, nid, n['role'], n['mentions'], n['quote'], n['start'], n['end'], n['section']))
        _save_universal_refs(c, did, r.get('legal_refs') or [])
        kept_states = {x[0] for x in c.execute("SELECT proposition FROM fact_states WHERE decision_id=?", (did,))}
        for k, v in r['states'].items():     # експертно перевірені стани не змінюються; оновлюється лише автоматичне значення
            if k in kept_states:
                c.execute('UPDATE fact_states SET auto_status=? WHERE decision_id=? AND proposition=?', (v['status'], did, k))
        c.executemany('INSERT INTO factual_assertions(decision_id, proposition, label, subject, action, object, negated, source, '
                      'source_role, procedural_role, kind, modality, temporal, legal_significance, proof_status, quote, start, end_, '
                      'confidence, confidence_label, via, section, method) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                      [(did, a['proposition'], a['label'], a['subject'], a['action'], a['object'], int(a['negated']), a['source'],
                        a['source_role'], a['procedural_role'], a['kind'], a['modality'], a['temporal'], a['legal_significance'],
                        a['proof_status'], a['quote'][:1000], a['start'], a['end'], a['confidence'], a['confidence_label'], a['via'],
                        a['section'], 'rules ' + PIPELINE_VERSION) for a in r['assertions']])
        c.executemany('INSERT INTO fact_states(decision_id, proposition, label, status, positive_sources, negative_sources, '
                      'court_finding, evidence_sufficiency, supporting_evidence, explanation, auto_status) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                      [(did, k, v['label'], v['status'], json.dumps(v['positive_sources']), json.dumps(v['negative_sources']),
                        v['court_finding'], v['evidence_sufficiency'], json.dumps(v['supporting_evidence']), v['explanation'], v['status'])
                       for k, v in r['states'].items() if k not in kept_states])
        kept_ev = {x[0] for x in c.execute("SELECT evidence_type FROM evidence_items WHERE decision_id=?", (did,))}
        c.executemany('INSERT INTO evidence_items(decision_id, evidence_type, label, state, assessment, quote, start, end_, confidence) '
                      'VALUES(?,?,?,?,?,?,?,?,?)', [(did, e['evidence_type'], e['label'], e['state'], e['assessment'], e['quote'],
                                                     e['start'], e['end'], e['confidence']) for e in r['evidence']
                                                    if e['evidence_type'] not in kept_ev])
        c.executemany('INSERT INTO parties(decision_id, role, mention, start, end_) VALUES(?,?,?,?,?)',
                      [(did, p['role'], p['mention'], p['start'], p['end']) for p in r['parties']])
        c.executemany('INSERT INTO proceedings(decision_id, event_type, event_date, description, quote, start, end_) VALUES(?,?,?,?,?,?,?)',
                      [(did, p['event_type'], p['event_date'], p['event_type'], p['quote'], p['start'], p['end'])
                       for p in r['proceedings'][:40]])
        kept_f = {x[0] for x in c.execute("SELECT feature FROM extracted_features WHERE decision_id=?", (did,))}
        for k, (val, a, b, conf) in r['features'].items():
            if k in kept_f:
                continue
            num = None
            try:
                num = float(val) if isinstance(val, (int, float)) or re.fullmatch(r'-?\d+(?:\.\d+)?', str(val)) else None
            except ValueError:
                num = None
            c.execute('INSERT INTO extracted_features(decision_id, feature, value, value_num, quote, start, end_, method, confidence) '
                      'VALUES(?,?,?,?,?,?,?,?,?)', (did, k, str(val)[:4000], num, None, a, b, 'rules ' + PIPELINE_VERSION, conf))
        o = r['outcome']
        cur = c.execute('SELECT verified, code FROM outcomes WHERE decision_id=?', (did,)).fetchone()
        if cur is None or cur['verified'] == 'auto':
            c.execute('INSERT OR REPLACE INTO outcomes(decision_id, category, code, label, group_code, final, details, quote, start, end_, '
                      'confidence, basis, method, verified, auto_code, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                      (did, o['category'] or r['category'], o['code'], o['label'], o['group'],
                       None if o['final'] is None else int(o['final']), json.dumps(o['details'], ensure_ascii=False), o['quote'],
                       o['start'], o['end'], o['confidence'], o['basis'], cats.CAT_VERSION, 'auto', o['code'], ts))
        else:
            c.execute('UPDATE outcomes SET auto_code=?, updated_at=? WHERE decision_id=?', (o['code'], ts, did))
        # доповнення порожніх реквізитів (для ручних документів) — з позначкою в category_basis / features
        upd = {}
        if not prev['category'] and r.get('category'):
            upd['category'], upd['category_basis'] = r['category'], r['category_basis']
        if not prev['instance'] and r.get('instance'):
            upd['instance'] = r['instance']
        if prev['data_level'] in ('manual', 'legacy', 'synthetic'):
            if not prev['cause_num'] and 'req_case_number' in r['features']:
                upd['cause_num'] = r['features']['req_case_number'][0]
            if not prev['adjudication_date'] and 'req_date' in r['features']:
                upd['adjudication_date'] = r['features']['req_date'][0]
        sets = ', '.join(f'{k}=?' for k in upd)
        c.execute(f"UPDATE decisions SET {sets + ', ' if sets else ''}pipeline_version=?, pipeline_state='done', pipeline_error=NULL, "
                  f"processed_at=?, verification=CASE WHEN verification='unverified' THEN 'auto' ELSE verification END WHERE id=?",
                  (*upd.values(), PIPELINE_VERSION, ts, did))
        c.execute("DELETE FROM embeddings WHERE decision_id=? AND model='tf-reasoning'", (did,))
        if r.get('reasoning_tf'):
            c.execute("INSERT INTO embeddings(decision_id, model, dim, vector, created_at) VALUES(?,?,?,?,?)",
                      (did, 'tf-reasoning', len(r['reasoning_tf']),
                       zlib.compress(json.dumps(r['reasoning_tf'], ensure_ascii=False).encode('utf-8')), ts))
        if self.db.fts:
            c.execute('DELETE FROM decisions_fts WHERE rowid=?', (did,))
            c.execute('INSERT INTO decisions_fts(rowid, body) VALUES(?,?)', (did, r['stems']))


_W: 'Pipeline | None' = None


def _worker_init():
    """Ініціалізація процесу-обробника: власна онтологія й рушій (без доступу до бази)."""
    global _W
    _W = Pipeline(None)


def _worker_analyze(item):
    did, text, meta = item
    try:
        return _W.analyze(text, meta=meta) | {'id': did}
    except Exception as exc:  # noqa: BLE001
        return {'id': did, 'error': f'{type(exc).__name__}: {exc}'}


def _section_of(spans: dict, pos: int) -> str:
    for k, (a, b) in spans.items():
        if a <= pos < b:
            return k
    return ''


def _actor_role(text: str) -> str:
    head = text[:120]
    best = None
    for key, role, _label, rx in _ACTOR_RES:
        m = rx.search(head)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), role)
    return best[1] if best else ''


__all__ = ['Pipeline', 'PIPELINE_VERSION', 'FEATURE_UK', 'EVIDENCE_STATE_UK', 'ACTOR_ROLE', 'default_ontology']


# ── v23: універсальні посилання на норми будь-якого акта (legal23.refs) ──
def _universal_refs(clean: str, spans: dict) -> list[dict]:
    """Посилання «акт / стаття / частина / пункт» за універсальним парсером v23. Працює без бази (у процесах-обробниках):
    кодекси розпізнаються за скороченнями й назвами, закони — за назвою «Закону України «Про …»» (прив'язка до акта бази
    — під час запису)."""
    try:
        from jurimetrics_ai.legal23.refs import default_parser
    except Exception:  # noqa: BLE001
        return []
    p = default_parser()
    refs = p.parse(clean)
    disp = spans.get('dispositive', (None, None))[0]
    prim = p.primary(refs, disp)
    seen: dict = {}
    for r in refs:
        k = r.key() if r.act_key else ('?' + (r.raw_act or '')[:80], r.article, r.part, r.point, r.subpoint)
        if k not in seen:
            seen[k] = {'act_key': r.act_key, 'article': r.article, 'part': r.part, 'point': r.point, 'subpoint': r.subpoint,
                       'label': r.label, 'resolution': r.resolution, 'raw_act': r.raw_act[:200], 'start': r.start,
                       'quote': _snip(clean, r.start, r.end, 200), 'section': _section_of(spans, r.start), 'mentions': 0,
                       'role': 'primary' if prim is not None and r.act_key and (r.act_key, r.article) == (prim.act_key, prim.article)
                       and (not prim.part or r.part == prim.part) else 'mentioned'}
        seen[k]['mentions'] += 1
    # «ст. 130 КУпАП» + «ч. 1 ст. 130 КУпАП» → одна норма з частиною, якщо частина однозначна
    for k in [k for k in seen if k[0] and not k[2] and not k[3]]:
        spec = [x for x in seen if x[:2] == k[:2] and x[2] and not x[3] and not x[4]]
        if len({x[2] for x in spec}) == 1:
            seen[spec[0]]['mentions'] += seen[k]['mentions']
            if seen[k]['role'] == 'primary':
                seen[spec[0]]['role'] = 'primary'
            del seen[k]
    return list(seen.values())[:300]


def _save_universal_refs(c, did: int, refs: list[dict]) -> None:
    try:
        c.execute('DELETE FROM decision_legal_references WHERE decision_id=?', (did,))
    except Exception:  # noqa: BLE001 — схема до v23
        return
    if not refs:
        return
    date = (c.execute('SELECT adjudication_date FROM decisions WHERE id=?', (did,)).fetchone() or [None])[0]
    for r in refs:
        key = r['act_key'] or ('unresolved:' + (r['raw_act'] or '?'))[:120]
        c.execute('INSERT OR IGNORE INTO legal_references(act_key, article, part, point, subpoint, label) VALUES(?,?,?,?,?,?)',
                  (key, r['article'], r['part'], r['point'], r['subpoint'], r['label']))
        row = c.execute('SELECT id, article_id FROM legal_references WHERE act_key=? AND article=? AND part=? AND point=? AND subpoint=?',
                        (key, r['article'], r['part'], r['point'], r['subpoint'])).fetchone()
        rid, art_id = row[0], row[1]
        applic, avid = None, None
        if r['act_key']:
            if art_id is None:
                a = c.execute('SELECT a.id, l.id FROM legal_articles a JOIN legal_acts l ON l.id=a.act_id WHERE l.nreg=? AND a.article=?',
                              (r['act_key'], r['article'])).fetchone()
                if a:
                    art_id = a[0]
                    c.execute('UPDATE legal_references SET act_id=?, article_id=? WHERE id=?', (a[1], a[0], rid))
            if art_id is not None:
                vers = c.execute('SELECT av.id, v.edition_date, v.valid_to, av.last_amended_date FROM article_versions av JOIN '
                                 'legal_act_versions v ON v.id=av.act_version_id WHERE av.article_id=? ORDER BY coalesce(v.edition_date,"")',
                                 (art_id,)).fetchall()
                if vers and date:
                    cover = [v for v in vers if (v[1] or '') <= date and (not v[2] or date < v[2])]
                    if cover:
                        applic, avid = 'exact', cover[-1][0]
                    else:
                        later = [v for v in vers if (v[1] or '9999') > date] or [vers[-1]]
                        avid = later[0][0]
                        applic = 'unchanged_since_amendment' if later[0][3] and later[0][3] <= date else 'unknown'
                elif vers:
                    applic, avid = 'unknown', vers[-1][0]
                else:
                    applic = 'no_text'
            else:
                applic = 'article_not_in_base'
        c.execute('INSERT OR REPLACE INTO decision_legal_references(decision_id, reference_id, role, mentions, quote, start, section, '
                  'resolution, raw_act, applicability, article_version_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                  (did, rid, r['role'], r['mentions'], r['quote'], r['start'], r['section'], r['resolution'], r['raw_act'], applic, avid))
