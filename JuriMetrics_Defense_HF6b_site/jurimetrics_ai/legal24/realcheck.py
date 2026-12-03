"""JuriMetrics V25.1 Critical Hotfix — перевірка РЕАЛЬНОЇ працездатності (без мережевого коду: запити — у legal22.fetch).

  * статуси прогону й коди завершення (успіх навчання / inference не повертається, якщо модель не навчена чи не виконала
    реального запиту);
  * резервна копія бази як ОБОВ'ЯЗКОВА умова будь-якого запису (без неї запис заборонено);
  * перевірка ОДНОГО реального документа без запису в базу;
  * адаптивне поетапне формування корпусу 1 → 10 → 100 → 500 → 1000 з урахуванням наявних придатних текстів, класів і
    розподілу міток; кожен етап — лише за явною згодою; поріг успішності — окремо для кожного етапу, за ФАКТИЧНО
    підтвердженими документами;
  * окрема перевірка фактичного inference JM-Neural і JM-FactLaw: модель активна, запит виконано, знайдені справи мають
    ID, URL і ПІДТВЕРДЖЕНЕ походження повного тексту;
  * звіт, що зберігається після кожного кроку й у разі винятку / таймауту / переривання.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import sqlite3
import sys
import time
import traceback
from pathlib import Path

# ───────────────────────── статуси ─────────────────────────
ERROR, INSUFFICIENT, DIAG_OK = 'error', 'insufficient_data', 'diagnostics_ok'
TRAINED, ACTIVATED, CONFIRMED = 'training_completed', 'model_activated', 'inference_confirmed'
REJECTED = 'candidates_rejected'     # V27.0.1: перевірку виконано, кандидата(ів) відхилено — не помилка програми
CHECK_FAILED = 'check_failed'        # V27.0.1: перевірку (аудит, GUI, автентичність) не пройдено — не помилка програми
LABELS = {ERROR: 'помилка', INSUFFICIENT: 'недостатньо даних', DIAG_OK: 'успішна діагностика',
          TRAINED: 'навчання завершено (модель не активована)', ACTIVATED: 'модель активована (inference не підтверджено)',
          CONFIRMED: 'inference підтверджено', REJECTED: 'перевірку виконано: кандидатів відхилено (не помилка програми)',
          CHECK_FAILED: 'перевірку не пройдено (не помилка програми)'}
# Коди завершення: 0 — ЛИШЕ коли inference обох моделей підтверджено. Діагностика має власний ненульовий код, щоб її успіх
# ніколи не сприймався як успіх навчання / inference.
EXIT = {CONFIRMED: 0, ERROR: 1, DIAG_OK: 10, INSUFFICIENT: 20, TRAINED: 30, REJECTED: 31, CHECK_FAILED: 32, ACTIVATED: 40}
_RANK = {ERROR: 0, INSUFFICIENT: 1, REJECTED: 1, CHECK_FAILED: 1, TRAINED: 2, ACTIVATED: 3, CONFIRMED: 4}

MIN_INFERENCE_QUERIES = 10      # реальних запитів до моделі, щоб inference вважався підтвердженим
STAGES = (1, 10, 100, 500, 1000, 2000, 5000, 10000)   # понад 1000 — лише з явним --max-docs
STAGE_MIN_RATIO = 0.8           # частка ФАКТИЧНО підтверджених документів серед запитаних на етапі (етап 1: 1 з 1)
DEFAULT_MAX_DOCS = 1000


def overall(statuses: dict) -> str:
    """Загальний статус = найнижчий статус серед моделей (успіх — лише коли обидві моделі підтвердили inference)."""
    vals = [s for s in statuses.values() if s in _RANK]
    if not vals:
        return ERROR
    return min(vals, key=_RANK.__getitem__)


def status_from_training(rep: dict | None, error: str | None = None) -> str:
    if error or rep is None:
        return ERROR
    if not rep.get('trained'):
        return INSUFFICIENT
    return ACTIVATED if rep.get('activated') else TRAINED


def status_from_state(state: dict) -> str:
    """Стан моделі без навчання в цьому прогоні (лише inference)."""
    st = state.get('state')
    if st == 'active':
        return ACTIVATED
    if st == 'rejected':
        return TRAINED
    if st == 'not_trained':
        return INSUFFICIENT
    return ERROR                                   # corrupted / missing


# ───────────────────────── звіт, стійкий до збоїв ─────────────────────────
class Report:
    """JSON + Markdown, що перезаписуються атомарно після КОЖНОГО кроку; при винятку, таймауті, Ctrl+C чи закритті вікна
    звіт уже на диску (останній стан + причина переривання)."""

    def __init__(self, out: Path, title: str):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.title = title
        self.data = {'title': title, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'status': 'running', 'steps': []}
        self._installed = False
        self.flush()

    def step(self, name: str, status: str, **kw):
        self.data['steps'].append({'step': name, 'status': status, 'at': time.strftime('%H:%M:%S'), **kw})
        print(time.strftime('%H:%M:%S'), f'[{status}] {name}',
              json.dumps({k: v for k, v in kw.items() if not isinstance(v, (dict, list))}, ensure_ascii=False, default=str)[:300],
              flush=True)
        self.flush()

    def set(self, **kw):
        self.data.update(kw)
        self.flush()

    def finish(self, status: str, **kw):
        self.data.update(kw, status=status, status_label=LABELS.get(status, status), exit_code=EXIT.get(status, 1),
                         finished=time.strftime('%Y-%m-%dT%H:%M:%S'))
        self.flush()

    def _write(self, name: str, text: str):
        tmp = self.out / (name + '.tmp')
        tmp.write_text(text, encoding='utf-8')
        os.replace(tmp, self.out / name)

    def flush(self):
        try:
            self._write('report.json', json.dumps(self.data, ensure_ascii=False, indent=1, default=str))
            self._write('report.md', self.markdown())
        except OSError:
            pass

    def markdown(self) -> str:
        d = self.data
        L = [f'# {self.title}', '', f'Початок: {d.get("started")} · завершення: {d.get("finished", "—")}', '',
             f'**Підсумковий статус: {d.get("status_label") or d.get("status")}** (код завершення {d.get("exit_code", "—")})', '']
        if d.get('interrupted'):
            L += [f'> ПЕРЕРВАНО: {d["interrupted"]}', '']
        if d.get('models'):
            L += ['| Модель | Статус | Пояснення |', '|---|---|---|']
            L += [f'| {k} | {LABELS.get(v.get("status"), v.get("status"))} | {str(v.get("reason", ""))[:300].replace("|", "/")} |'
                  for k, v in d['models'].items()]
            L.append('')
        L += ['| Час | Крок | Статус | Дані |', '|---|---|---|---|']
        for s in d['steps']:
            rest = {k: v for k, v in s.items() if k not in ('step', 'status', 'at')}
            L.append(f'| {s["at"]} | {s["step"]} | {s["status"]} | '
                     + json.dumps(rest, ensure_ascii=False, default=str)[:700].replace('|', '/') + ' |')
        return '\n'.join(L) + '\n'

    def install_handlers(self):
        """Ctrl+C / закриття консолі / SIGTERM: записати причину й вийти з кодом помилки (звіт уже збережено)."""
        if self._installed:
            return
        self._installed = True

        def handler(signum, frame):  # noqa: ARG001
            self.data['interrupted'] = f'сигнал {signal.Signals(signum).name}'
            self.finish(ERROR)
            raise SystemExit(EXIT[ERROR])
        for name in ('SIGINT', 'SIGTERM', 'SIGBREAK'):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    def guard(self, fn, *a, **kw):
        """Виконати основну функцію прогону; будь-який виняток / переривання → статус «помилка» + traceback у звіті."""
        self.install_handlers()
        try:
            return fn(*a, **kw)
        except SystemExit:
            if self.data.get('status') == 'running':
                self.finish(ERROR, interrupted='SystemExit')
            raise
        except KeyboardInterrupt:
            self.data['interrupted'] = 'перервано користувачем (Ctrl+C)'
            self.finish(ERROR)
            return EXIT[ERROR]
        except BaseException as e:  # noqa: BLE001
            self.data['exception'] = f'{type(e).__name__}: {e}'
            self.data['traceback'] = traceback.format_exc()
            self.finish(ERROR)
            return EXIT[ERROR]


# ───────────────────────── резервна копія — умова запису ─────────────────────────
class WriteNotAllowed(RuntimeError):
    """Запис у базу без підтвердженої резервної копії заборонено."""


def require_backup(backup: dict | None, what: str):
    if not backup or not backup.get('ok'):
        raise WriteNotAllowed(f'{what}: запис у базу заборонено — резервну копію не створено'
                              + (f' ({backup.get("reason")})' if backup else ''))


def ensure_backup(db: Path, dest_dir: Path, *, free_bytes=None) -> dict:
    """Резервна копія бази через SQLite backup API + перевірка копії (кількість сторінок, схема, max(id) рішень).
    Повертає {'ok': True, 'path': …} або {'ok': False, 'reason': …}. Нічого не видаляє."""
    db, dest_dir = Path(db), Path(dest_dir)
    if not db.is_file():
        return {'ok': False, 'reason': f'немає бази {db}'}
    dest_dir.mkdir(parents=True, exist_ok=True)
    need = int(db.stat().st_size * 1.1) + 64 * 1024 * 1024
    free = shutil.disk_usage(dest_dir).free if free_bytes is None else free_bytes
    if free < need:
        return {'ok': False, 'reason': f'мало місця для копії: вільно {free / 1e9:.1f} ГБ, потрібно {need / 1e9:.1f} ГБ '
                                       f'(звільніть місце або вкажіть --backup-dir на іншому диску)', 'free_gb': round(free / 1e9, 1)}
    dst = dest_dir / f'corpus_v22_before_v251_{time.strftime("%Y%m%d_%H%M%S")}.sqlite3'
    t0 = time.time()
    try:
        src = sqlite3.connect(f'file:{db.as_posix()}?mode=ro', uri=True, timeout=60)
        dc = sqlite3.connect(dst)
        src.backup(dc, pages=8192)
        dc.close()
        a = src.execute('PRAGMA page_count').fetchone()[0], src.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        has_dec = src.execute("SELECT count(*) FROM sqlite_master WHERE name='decisions'").fetchone()[0]
        mid = src.execute('SELECT max(id) FROM decisions').fetchone()[0] if has_dec else None
        src.close()
        c2 = sqlite3.connect(f'file:{dst.as_posix()}?mode=ro', uri=True)
        b = c2.execute('PRAGMA page_count').fetchone()[0], c2.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]
        mid2 = c2.execute('SELECT max(id) FROM decisions').fetchone()[0] if has_dec else None
        c2.close()
    except sqlite3.Error as e:
        return {'ok': False, 'reason': f'помилка копіювання: {e}', 'path': str(dst)}
    if a != b or mid != mid2:
        return {'ok': False, 'reason': f'копія не збігається з оригіналом (сторінки/схема {a} ≠ {b}, max(id) {mid} ≠ {mid2})',
                'path': str(dst)}
    return {'ok': True, 'path': str(dst), 'gb': round(dst.stat().st_size / 1e9, 2), 'seconds': round(time.time() - t0, 1),
            'verified': {'pages': a[0], 'schema_objects': a[1], 'max_decision_id': mid}}


# ───────────────────────── допоміжне ─────────────────────────
def ro(db: Path):
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    from jurimetrics_ai.legal22.schema import CorpusDB
    fac = CorpusDB.connection_factory if fixtures_allowed() else None   # None у production; лише pytest-фікстури
    c = sqlite3.connect(f'file:{Path(db).as_posix()}?mode=ro', uri=True, timeout=60, **({'factory': fac} if fac else {}))
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA query_only=ON')
    return c


class RODB:
    """Read-only адаптер з API .rows/.scalar (для legal24.provenance)."""

    def __init__(self, db: Path):
        self.c = ro(db)
        self.path = Path(db)

    def rows(self, sql, args=()):
        return self.c.execute(sql, args).fetchall()

    def scalar(self, sql, args=()):
        r = self.c.execute(sql, args).fetchone()
        return r[0] if r else None


def _meta_row(c, doc_id: str):
    return c.execute(
        "SELECT d.id, d.doc_id, d.doc_url, d.data_level, d.owner_id, d.reg_status, d.cause_num, d.adjudication_date, "
        "d.category_code, d.justice_kind_code, d.judgment_code, d.has_text, jf.name AS form, ct.name AS court FROM decisions d "
        "LEFT JOIN courts ct ON ct.id=d.court_id LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code "
        "WHERE d.doc_id=? ORDER BY d.id LIMIT 1", (str(doc_id),)).fetchone()


def eligibility(row) -> list[str]:
    """Чому запис НЕ підходить для отримання повного тексту з офіційного doc_url (порожній список — підходить)."""
    if row is None:
        return ['запису з таким ID немає в базі метаданих']
    r = []
    from jurimetrics_ai.legal22.opendata import fixtures_allowed
    if row['data_level'] != 'official_metadata' and not (fixtures_allowed() and row['data_level'] == 'synthetic'):
        r.append(f'метадані не офіційні ({row["data_level"]})')
    if row['owner_id'] is not None:
        r.append('запис користувача')
    if (row['reg_status'] or 'active') != 'active':
        r.append(f'статус у реєстрі: {row["reg_status"]} (обмежений доступ / вилучено)')
    if not str(row['doc_id'] or '').isdigit():
        r.append('ID не числовий')
    if not str(row['doc_url'] or '').lower().startswith(('https://od.reyestr.court.gov.ua/files/', 'http://od.reyestr.court.gov.ua/files/')):
        r.append('немає doc_url на офіційному сервері відкритих даних')
    return r


# ───────────────────────── 1 документ БЕЗ запису ─────────────────────────
def check_one_document(db: Path, out: Path, *, doc_id: str | None = None, opener=None) -> dict:
    """Режим «перевірити один реальний документ»: метадані читаються з бази в режимі read-only, документ отримується за
    офіційним doc_url ОДИН раз, перевіряються формат, декодування, текст і реквізити ↔ метадані. У базу нічого не пишеться;
    оригінальні байти й текст зберігаються у ``out`` для незалежної перевірки."""
    from jurimetrics_ai.legal22.fetch import MIN_TEXT_CHARS, fetch_document_bytes
    from jurimetrics_ai.legal22.opendata import decode_document
    from jurimetrics_ai.legal23.fulltext import check_link, extract_requisites
    from jurimetrics_ai.legal24.recovery import pick_candidate
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = ro(db)
    if doc_id:
        row = _meta_row(c, doc_id)
    else:
        cand = pick_candidate(c)
        row = _meta_row(c, cand['doc_id']) if cand else None
    P = {'mode': 'перевірка одного документа без запису в базу', 'doc_id': doc_id or (row['doc_id'] if row else None)}
    why = eligibility(row)
    if row is not None:
        P['metadata'] = {k: row[k] for k in ('doc_id', 'doc_url', 'cause_num', 'adjudication_date', 'form', 'court', 'category_code',
                                             'justice_kind_code', 'reg_status', 'data_level')}
    if why:
        P.update(status=ERROR, refusal=why, result='запис не підходить для отримання з офіційного джерела: ' + '; '.join(why))
        return _save_one(out, P)
    r = fetch_document_bytes(row['doc_url'], opener=opener)
    data = r.pop('data', None)
    P['http'] = r
    if data is not None:
        (out / f'original_{row["doc_id"]}.bin').write_bytes(data)
    if not r.get('ok'):
        P.update(status=ERROR, refusal=r.get('error'), result='документ НЕ отримано: ' + str(r.get('error')),
                 note='HTTP 200 сам по собі не є доказом: перевіряються формат, текст і реквізити')
        return _save_one(out, P)
    try:
        text, enc = decode_document(Path(r['final_url']).name or 'doc.rtf', data)
    except Exception as e:  # noqa: BLE001
        P.update(status=ERROR, decode={'ok': False, 'error': str(e)}, result='документ не декодовано')
        return _save_one(out, P)
    P['decode'] = {'ok': True, 'encoding': enc, 'chars': len(text.strip()), 'first_300': text.strip()[:300]}
    if len(text.strip()) < MIN_TEXT_CHARS:
        P.update(status=ERROR, result=f'порожній / пошкоджений документ ({len(text.strip())} символів)')
        return _save_one(out, P)
    (out / f'text_{row["doc_id"]}.txt').write_text(text, encoding='utf-8')
    req = extract_requisites(text)
    meta = {k: row[k] for k in ('cause_num', 'adjudication_date', 'form', 'court')}
    link = check_link(meta, req, by='doc_id')
    P['requisites'] = {'from_text': {k: v for k, v in req.items() if k in ('cause_num', 'dates', 'form', 'court')},
                       'official_metadata': meta, 'checks': link['checks'], 'status': link['status']}
    P['storage'] = 'запис у source_documents у цьому режимі НЕ виконується (лише перевірка); для запису — повний режим із резервною копією'
    if link['status'] == 'verified':
        P.update(status=DIAG_OK, result='УСПІХ: реальний офіційний документ отримано; RTF, текст декодовано, реквізити '
                                        'збігаються з офіційними метаданими ЄДРСР')
    else:
        P.update(status=ERROR, result=f'документ отримано, але реквізити не підтверджено ({link["status"]}): '
                                      + ', '.join(k for k, v in link['checks'].items() if v is False))
    return _save_one(out, P)


def _save_one(out: Path, P: dict) -> dict:
    (out / 'check_one.json').write_text(json.dumps(P, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return P


# ───────────────────────── адаптивний план корпусу (V25.1.2: дві моделі незалежно) ─────────────────────────
MARGIN = 1.3                    # запас на втрати (закороткі / дублікати / розбіжність реквізитів)
FACTLAW_PRIOR_YIELD = 0.30      # лише для ПЛАНУВАННЯ до перших спостережень: частка текстів з міткою FactLaw у попередньому
                                # навчанні користувача (звіт factlaw23_20261112: 1747 з 5826); після ≥ 30 текстів — фактична частка
MASS_THRESHOLD = 10             # етап з більшою кількістю запитів — «масовий»: потрібні підтверджені умови доступу


def _criteria():
    from jurimetrics_ai.legal23 import factlaw, neural23
    return dict(neural23.CRITERIA), dict(factlaw.CRITERIA)


def verified_counts(db) -> dict:
    """Наявні тексти з ПІДТВЕРДЖЕНИМ походженням (legal24.provenance) за офіційною категорією (лише форми по суті)."""
    from jurimetrics_ai.legal24.provenance import where_clause
    w = where_clause(db)
    rows = db.rows(f"SELECT d.category_code AS c, count(DISTINCT d.id) AS n FROM source_documents s JOIN decisions d ON "
                   f"d.id=s.decision_id WHERE {w} AND d.judgment_code IN ('1','2','3') AND coalesce(d.category_code,'')!='' GROUP BY 1")
    return {r['c']: r['n'] for r in rows}


def availability(db, *, limit: int = 400) -> list[dict]:
    """Скільки офіційних записів по суті з doc_url є в кожній категорії (read-only; рахується ОДИН раз за прогін)."""
    rows = db.rows("SELECT category_code AS c, justice_kind_code AS j, count(*) AS n, sum(coalesce(has_text,0)) AS with_text "
                   "FROM decisions WHERE data_level='official_metadata' AND owner_id IS NULL "
                   "AND coalesce(reg_status,'active')='active' AND judgment_code IN ('1','2','3') AND coalesce(category_code,'')!='' "
                   "AND doc_url LIKE '%://od.reyestr.court.gov.ua/files/%' GROUP BY 1, 2 ORDER BY n DESC LIMIT ?", (limit,))
    out, seen = [], set()
    for r in rows:
        if r['c'] in seen:
            continue
        seen.add(r['c'])
        out.append({'category': r['c'], 'justice_kind': str(r['j'] or ''), 'available': r['n'], 'with_text_unverified': r['with_text']})
    try:                                                     # орієнтир статті для категорії (якщо мапу побудовано)
        art = {}
        for r in db.rows("SELECT category_code, norm_code, article FROM norm_category_map ORDER BY confirmed DESC, id"):
            art.setdefault(r['category_code'], f'{r["norm_code"]}:{r["article"]}')
        for a in out:
            a['article_hint'] = art.get(a['category'])
    except Exception:  # noqa: BLE001 — старі бази без таблиці
        pass
    return out


def new_factlaw_obs() -> dict:
    return {'texts_total': 0, 'eligible_total': 0, 'by_article': {}, 'by_category': {}, 'fingerprints': set(), 'seen_ids': set()}


def observe_factlaw(db, ids, obs: dict | None = None) -> dict:
    """ФАКТИЧНА придатність для JM-FactLaw (ті самі правила, що factlaw.build_dataset): текст підтвердженого походження,
    кримінальне / адмінправопорушення, обвинувальне рішення з ОДНІЄЮ статтею, опис обставин ≥ 15 основ, не дублікат.
    Інкрементно: вже переглянуті рішення не читаються вдруге."""
    import hashlib
    from collections import Counter
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.provenance import verified_texts
    obs = obs or new_factlaw_obs()
    kinds = set(factlaw._criminal_admin_kinds(db)) or {'2', '5'}
    ids = [i for i in ids if i not in obs['seen_ids']]
    by_art = Counter(obs['by_article'])
    for i in range(0, len(ids), 300):
        part = ids[i:i + 300]
        meta = {r['id']: r for r in db.rows(f"SELECT id, category_code, justice_kind_code FROM decisions WHERE id IN "
                                            f"({','.join('?' * len(part))})", part)}
        for did, t in verified_texts(db, part).items():
            m = meta.get(did)
            obs['seen_ids'].add(did)
            if not m or str(m['justice_kind_code'] or '') not in kinds:
                continue
            cat = m['category_code'] or ''
            bc = obs['by_category'].setdefault(cat, {'texts': 0, 'eligible': 0, 'labels': {}})
            bc['texts'] += 1
            obs['texts_total'] += 1
            lab = factlaw.label_of(t)
            if not lab or lab['multi']:
                continue
            st = nn.stems_of(factlaw.facts_of(t))
            if len(st) < 15:
                continue
            fp = hashlib.sha256(' '.join(st).encode('utf-8')).hexdigest()
            if fp in obs['fingerprints']:
                continue
            obs['fingerprints'].add(fp)
            bc['eligible'] += 1
            bc['labels'][lab['label']] = bc['labels'].get(lab['label'], 0) + 1
            by_art[lab['label']] += 1
            obs['eligible_total'] += 1
        for did in part:
            obs['seen_ids'].add(did)
    obs['by_article'] = dict(by_art)
    return obs


def neural_eligible(db, ids) -> int:
    """ФАКТИЧНО придатні для JM-Neural: текст підтвердженого походження, форма по суті, офіційна категорія, текст ≥ MIN_STEMS."""
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.provenance import verified_texts
    n = 0
    for i in range(0, len(ids), 300):
        part = list(ids)[i:i + 300]
        ok = {r['id'] for r in db.rows(f"SELECT id FROM decisions WHERE id IN ({','.join('?' * len(part))}) AND judgment_code IN "
                                       f"('1','2','3') AND coalesce(category_code,'')!=''", part)}
        n += sum(1 for did, t in verified_texts(db, [x for x in part if x in ok]).items() if len(nn.stems_of(t)) >= nn.MIN_STEMS)
    return n


def plan_neural(have: dict, avail: list[dict], nc: dict) -> dict:
    """JM-Neural: класи — офіційні категорії; потрібно ≥ min_classes класів по ≥ min_per_class і ≥ min_docs разом (із запасом)."""
    k_classes = nc['min_classes'] + 3
    have_total = sum(have.values())
    caps = {'5': 3, '2': 3, 'other': k_classes - 6}
    buckets: dict = {'5': [], '2': [], 'other': []}
    for a in sorted(avail, key=lambda a: (-(have.get(a['category'], 0) > 0), -min(a.get('with_text_unverified') or 0, 150),
                                          -a['available'])):
        if a['available'] >= nc['min_per_class']:
            buckets[a['justice_kind'] if a['justice_kind'] in ('2', '5') else 'other'].append(a)
    chosen = []
    for g in ('5', '2', 'other'):
        chosen += buckets[g][:caps[g]]
    rest = sorted((a for g in buckets for a in buckets[g][caps[g]:]), key=lambda a: -a['available'])
    chosen += rest[:max(0, k_classes - len(chosen))]
    per_class = max(math.ceil(nc['min_per_class'] * MARGIN), math.ceil(nc['min_docs'] * MARGIN / max(1, len(chosen))))
    quotas = {a['category']: min(max(0, per_class - have.get(a['category'], 0)), a['available']) for a in chosen}
    classes_ok = sum(1 for n in have.values() if n >= nc['min_per_class'])
    ready = classes_ok >= nc['min_classes'] and have_total >= nc['min_docs']
    return {'ready_now': ready, 'have_total': have_total, 'classes_ready_now': classes_ok, 'quotas': quotas,
            'need_total': 0 if ready else sum(quotas.values()),
            'target_classes': [{'category': a['category'], 'justice_kind': a['justice_kind'], 'have': have.get(a['category'], 0),
                                'quota': quotas[a['category']], 'available': a['available']} for a in chosen]}


def plan_factlaw(obs: dict, avail: list[dict], fc: dict) -> dict:
    """JM-FactLaw: класи — СТАТТІ з резолютивної частини. Планування за ФАКТИЧНОЮ придатністю: частка текстів з міткою
    (за категорією, якщо в ній ≥ 20 текстів; інакше загальна; до 30 текстів — апріорна частка з попереднього навчання) і
    розподіл статей (≥ min_classes статей по ≥ min_per_class, ≥ min_docs разом)."""
    by_art = obs.get('by_article') or {}
    classes_ok = sum(1 for n in by_art.values() if n >= fc['min_per_class'])
    ready = classes_ok >= fc['min_classes'] and obs.get('eligible_total', 0) >= fc['min_docs']
    if obs.get('texts_total', 0) >= 30:
        g_yield, src = max(0.02, obs['eligible_total'] / obs['texts_total']), 'фактична (усі перевірені тексти)'
    else:
        g_yield, src = FACTLAW_PRIOR_YIELD, 'апріорна (попереднє навчання користувача); буде замінена фактичною'
    per_art = math.ceil(fc['min_per_class'] * MARGIN)
    k_target = fc['min_classes'] + 3
    total_target = math.ceil(fc['min_docs'] * MARGIN)
    cats = [a for a in avail if a['justice_kind'] in ('2', '5') and a['available'] >= fc['min_per_class']]

    def art_of(a):
        bc = (obs.get('by_category') or {}).get(a['category']) or {}
        labs = bc.get('labels') or {}
        return max(labs, key=labs.get) if labs else (a.get('article_hint') or f'кат:{a["category"]}')

    def yield_of(a):
        bc = (obs.get('by_category') or {}).get(a['category']) or {}
        return (max(0.02, bc['eligible'] / bc['texts']), 'категорії') if bc.get('texts', 0) >= 20 else (g_yield, src)
    # спершу категорії зі статтями, яким бракує прикладів, різні статті; баланс кодексів: не більше 8 категорій
    # адмінправопорушень і 5 кримінальних (якщо котрихось бракує — доповнюються іншими); далі — за кількістю записів
    cats.sort(key=lambda a: (by_art.get(art_of(a), 0) >= per_art, -a['available']))
    caps = {'5': 8, '2': k_target - 8}
    chosen, arts, used = [], set(), {'5': 0, '2': 0}
    for strict in (True, False):
        for a in cats:
            ar = art_of(a)
            if a in chosen or ar in arts or len(arts) >= k_target:
                continue
            if strict and used[a['justice_kind']] >= caps[a['justice_kind']]:
                continue
            chosen.append(a)
            arts.add(ar)
            used[a['justice_kind']] += 1
    need_elig = {}
    for a in chosen:
        need_elig[a['category']] = max(0, per_art - by_art.get(art_of(a), 0))
    rest = max(0, total_target - obs.get('eligible_total', 0) - sum(need_elig.values()))
    for a in chosen:
        need_elig[a['category']] += math.ceil(rest / max(1, len(chosen)))
    quotas, targets = {}, []
    for a in chosen:
        y, ysrc = yield_of(a)
        q = min(math.ceil(need_elig[a['category']] / y), a['available'])
        quotas[a['category']] = q
        targets.append({'category': a['category'], 'justice_kind': a['justice_kind'], 'article': art_of(a),
                        'need_eligible': need_elig[a['category']], 'yield': round(y, 3), 'yield_source': ysrc, 'quota': q,
                        'available': a['available']})
    return {'ready_now': ready, 'eligible_total': obs.get('eligible_total', 0), 'texts_observed': obs.get('texts_total', 0),
            'articles_ready_now': classes_ok, 'by_article_top': dict(sorted(by_art.items(), key=lambda kv: -kv[1])[:20]),
            'global_yield': round(g_yield, 3), 'yield_source': src, 'quotas': quotas,
            'need_total': 0 if ready else sum(quotas.values()), 'target_categories': targets}


def plan_corpus(have: dict, avail: list[dict], *, fl_obs: dict | None = None, max_docs: int = DEFAULT_MAX_DOCS, crit=None) -> dict:
    """Спільний план для ОБОХ моделей: квота категорії = більша з квот JM-Neural і JM-FactLaw (один документ служить обом).
    Збирання продовжується, доки НЕ готові обидві моделі (або до ``max_docs``)."""
    nc, fc = crit or _criteria()
    pn = plan_neural(have, avail, nc)
    pf = plan_factlaw(fl_obs or new_factlaw_obs(), avail, fc)
    quotas = dict(pn['quotas']) if not pn['ready_now'] else {}
    if not pf['ready_now']:
        for c, q in pf['quotas'].items():
            quotas[c] = max(quotas.get(c, 0), q)
    need_total = sum(quotas.values())
    capped = min(need_total, max_docs)
    stages = [s for s in STAGES if s < capped] + ([capped] if capped else [])
    kinds = {a['category']: a['justice_kind'] for a in avail}
    return {'neural': {k: v for k, v in pn.items() if k != 'quotas'}, 'factlaw': {k: v for k, v in pf.items() if k != 'quotas'},
            'both_ready_now': pn['ready_now'] and pf['ready_now'], 'neural_ready_now': pn['ready_now'],
            'factlaw_ready_now': pf['ready_now'], 'have_verified_total': pn['have_total'],
            'target_classes': [{'category': c, 'justice_kind': kinds.get(c, ''), 'quota': q} for c, q in quotas.items()],
            'need_total': need_total, 'max_docs': max_docs, 'planned_total': capped, 'stages': stages,
            'exceeds_max': need_total > max_docs,
            'criteria': {'neural': {k: nc[k] for k in ('min_classes', 'min_per_class', 'min_docs')},
                         'factlaw': {k: fc[k] for k in ('min_classes', 'min_per_class', 'min_docs')}}}


def _stage_ids(db, plan: dict, n: int, done: set) -> list[int]:
    """n нових записів, рівномірно за категоріями з ненульовою квотою (спершу записи з наявним, але неперевіреним текстом —
    повторне отримання оригіналу підтверджує походження). Уже підтверджені — не беруться."""
    quotas = {t['category']: t['quota'] for t in plan['target_classes'] if t['quota'] > 0}
    if not quotas or n <= 0:
        return []
    from jurimetrics_ai.legal24.provenance import verified_texts
    pools = {}
    for cat in quotas:
        pools[cat] = [r['id'] for r in db.rows(
            "SELECT id FROM decisions WHERE data_level='official_metadata' AND owner_id IS NULL AND coalesce(reg_status,'active')='active' "
            "AND judgment_code IN ('1','2','3') AND category_code=? AND doc_url LIKE '%://od.reyestr.court.gov.ua/files/%' "
            "ORDER BY coalesce(has_text,0) DESC, adjudication_date DESC LIMIT ?", (cat, min(quotas[cat], n) + len(done) + 20))
            if r['id'] not in done]
        already = set(verified_texts(db, pools[cat]))
        pools[cat] = [i for i in pools[cat] if i not in already]
    ids, taken = [], dict.fromkeys(quotas, 0)
    while len(ids) < n and any(pools.values()):
        for cat in list(pools):
            if len(ids) >= n:
                break
            if taken[cat] >= quotas[cat] or not pools[cat]:
                pools.pop(cat, None)
                continue
            ids.append(pools[cat].pop(0))
            taken[cat] += 1
    return ids


def grow_adaptive(corpus, out: Path, *, backup: dict | None, ask, access: dict | None = None, max_docs: int = DEFAULT_MAX_DOCS,
                  fetcher_factory=None, report: Report | None = None, cancel=None, crit=None) -> dict:
    """Поетапне отримання 1 → 10 → 100 → 500 → 1000 (не більше потрібного ОБОМ моделям і не більше ``max_docs``).
    • запис — лише після резервної копії; кожен етап — за згодою ``ask(info)``;
    • МАСОВИЙ етап (> 10 запитів) — лише з підтвердженими умовами доступу (``access['ok']``: robots.txt / умови відкритих
      даних); пауза між запитами ≥ crawl-delay сервера;
    • облік окремо: заплановано → обрано → виконано HTTP-запитів → отримано документів → підтверджено текстів →
      придатні приклади JM-Neural / JM-FactLaw; поріг (етап 1 — 1 з 1, далі ≥ 80 % підтверджених) — для КОЖНОГО етапу;
    • зупинка — лише коли готові ОБИДВІ моделі, вичерпано ліміт, джерело відмовило або етап не пройшов поріг."""
    require_backup(backup, 'поетапне отримання текстів')
    from jurimetrics_ai.legal22.fetch import DEFAULT_DELAY, TextFetcher
    from jurimetrics_ai.legal24.provenance import verified_texts, where_clause
    db = corpus.db
    delay = max(DEFAULT_DELAY, float((access or {}).get('min_delay_s') or DEFAULT_DELAY))
    fetcher_factory = fetcher_factory or (lambda: TextFetcher(db, delay=delay))
    avail = availability(db)                               # метадані не змінюються під час прогону → один раз
    w = where_clause(db)
    kinds = ('2', '5')
    obs = observe_factlaw(db, [r['id'] for r in db.rows(
        f"SELECT DISTINCT d.id FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE {w} "
        f"AND d.justice_kind_code IN ({','.join('?' * len(kinds))})", kinds)])
    plan = plan_corpus(verified_counts(db), avail, fl_obs=obs, max_docs=max_docs, crit=crit)
    done: set = set()
    stages = []
    tot = dict.fromkeys(('planned', 'selected', 'http_requests', 'documents_received', 'verified_texts', 'eligible_neural',
                         'eligible_factlaw'), 0)
    res = {'initial_plan': plan, 'stages': stages, 'totals': tot, 'access': access, 'delay_s': delay}
    if plan['both_ready_now']:
        res['result'] = 'підтверджених текстів уже достатньо для критеріїв ОБОХ моделей — отримання не потрібне'
        return _save_grow(out, res)
    if not plan['stages']:
        res['result'] = 'немає доступних записів з офіційним doc_url у потрібних категоріях'
        return _save_grow(out, res)
    fetched_total = 0
    while True:
        # наступна контрольна точка — з ПОТОЧНОГО плану (перераховується після кожного етапу для обох моделей)
        target = min(fetched_total + plan['need_total'], max_docs)
        checkpoint = min([x for x in STAGES if x > fetched_total] + [target])
        checkpoint = min(checkpoint, target)
        if checkpoint <= fetched_total:
            break
        n = checkpoint - fetched_total
        ids = _stage_ids(db, plan, n, done)
        info = {'checkpoint': checkpoint, 'planned': n, 'selected': len(ids), 'minutes_estimate': round(len(ids) * (delay + 0.6) / 60, 1),
                'host': 'od.reyestr.court.gov.ua', 'classes': len({t['category'] for t in plan['target_classes'] if t['quota']})}
        if not ids:
            stages.append(dict(info, halt='немає нових записів для цього етапу'))
            break
        if len(ids) > MASS_THRESHOLD and not (access or {}).get('ok'):
            stages.append(dict(info, halt='масове отримання не виконується: умови доступу не підтверджено — '
                                          + str((access or {}).get('reason') or 'перевірку умов не виконано')))
            break
        if not ask(info):
            stages.append(dict(info, halt='етап не виконано: немає згоди користувача'))
            break
        t0 = time.time()
        rep = fetcher_factory().run(ids, limit=len(ids), reverify=True, cancel=cancel)
        done.update(ids)
        fetched_total = checkpoint
        ver = verified_texts(db, ids)                     # ФАКТИЧНО підтверджені тексти цього етапу
        fl_prev = obs['eligible_total']
        obs = observe_factlaw(db, list(ver), obs)
        st = dict(info, http_requests=getattr(rep, 'http_requests', rep.requested), documents_received=rep.fetched + len(rep.quarantined),
                  stored_or_confirmed=rep.fetched, quarantined=len(rep.quarantined), failed=len(rep.failed), stopped=rep.stopped,
                  verified_texts=len(ver), eligible_neural=neural_eligible(db, list(ver)),
                  eligible_factlaw=obs['eligible_total'] - fl_prev,
                  seconds=round(time.time() - t0, 1), failures_sample=rep.failed[:5], quarantine_sample=rep.quarantined[:5])
        need_ratio = 1.0 if len(ids) == 1 else STAGE_MIN_RATIO
        st['ratio'] = round(st['verified_texts'] / max(1, len(ids)), 3)
        st['required_ratio'] = need_ratio
        for k in tot:
            tot[k] += st.get(k, 0) if k != 'planned' else n
        stages.append(st)
        if report:
            report.step(f'Етап корпусу {checkpoint}', 'ok' if st['ratio'] >= need_ratio and not rep.stopped else 'fail',
                        **{k: st[k] for k in ('planned', 'selected', 'http_requests', 'documents_received', 'verified_texts',
                                              'eligible_neural', 'eligible_factlaw', 'ratio', 'stopped')})
        if rep.stopped:
            st['halt'] = 'зупинено: джерело відмовило / обмеження — ' + rep.stopped
            break
        if st['ratio'] < need_ratio:
            st['halt'] = (f'зупинено: підтверджено {st["verified_texts"]} з {len(ids)} (< {need_ratio:.0%}) — потрібна перевірка '
                          'причин перед наступним етапом')
            break
        plan = plan_corpus(verified_counts(db), avail, fl_obs=obs, max_docs=max_docs, crit=crit)
        st['plan_after'] = {'neural_ready': plan['neural_ready_now'], 'factlaw_ready': plan['factlaw_ready_now'],
                            'need_total': plan['need_total'], 'factlaw_eligible': plan['factlaw']['eligible_total'],
                            'factlaw_yield': plan['factlaw']['global_yield']}
        if plan['both_ready_now']:
            st['halt'] = 'критеріїв обсягу ОБОХ моделей досягнуто — далі навчання'
            break
    res['final_plan'] = plan
    res['verified_added'] = tot['verified_texts']
    res['fetched_total_planned'] = fetched_total
    if not plan['both_ready_now'] and not any('halt' in s for s in stages):
        if fetched_total >= max_docs:
            res['result'] = (f'ліміт {max_docs} документів вичерпано; для обох моделей потрібно ще ≈ {plan["need_total"]} '
                             '(збільшіть --max-docs лише за наявності дозволу)')
        else:
            res['result'] = 'доступних записів у потрібних категоріях більше немає — критерії не досягнуто'
    return _save_grow(out, res)


def _save_grow(out: Path, res: dict) -> dict:
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'grow.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return res


# ───────────────────────── вибіркова перевірка офлайн-підтверджених текстів ─────────────────────────
def spot_check_offline(corpus, out: Path, *, backup: dict | None, n: int = 20, opener=None, seed: int = 2511) -> dict:
    """Незалежний контроль офлайн-переперевірки: n випадкових офлайн-підтверджених документів отримуються з doc_url ще раз
    і порівнюються ПОБАЙТОВО (SHA-256). Розбіжність хоча б в одному → підтвердження ВСІХ офлайн-перевірених текстів
    відкликається (статус «неможливо перевірити»; їх треба отримати заново). n ≤ 10 за замовчуванням не є масовим запитом."""
    import random
    require_backup(backup, 'вибіркова перевірка')
    from jurimetrics_ai.legal22.fetch import fetch_document_bytes
    from jurimetrics_ai.legal22.opendata import now
    from jurimetrics_ai.legal24.recovery import OFFLINE_NOTE
    from jurimetrics_ai.legal24.provenance import where_clause
    db = corpus.db
    rows = db.rows("SELECT t.decision_id AS did, t.source_document_id AS sid, s.sha256, d.doc_id, d.doc_url FROM text_link_checks t "
                   "JOIN source_documents s ON s.id=t.source_document_id JOIN decisions d ON d.id=t.decision_id "
                   "WHERE t.status='verified' AND t.note=?", (OFFLINE_NOTE,))
    # V25.1.3: вибірка — з УСІХ текстів підтвердженого походження (навчальний корпус), не лише з щойно офлайн-підтверджених
    pool = db.rows(f"SELECT DISTINCT d.id AS did, s.id AS sid, s.sha256, d.doc_id, d.doc_url FROM source_documents s JOIN decisions d "
                   f"ON d.id=s.decision_id WHERE {where_clause(db)}")
    res = {'offline_verified': len(rows), 'verified_pool': len(pool), 'sample': [], 'identical': 0, 'different': 0, 'failed': 0}
    if not pool:
        res['result'] = 'підтверджених текстів немає'
        return _save_spot(out, res)
    sample = random.Random(seed).sample(list(pool), min(n, len(pool)))
    for i, r in enumerate(sample):
        if i:
            time.sleep(2.0)
        f = fetch_document_bytes(r['doc_url'], opener=opener)
        item = {'doc_id': r['doc_id'], 'stored_sha256': r['sha256'], 'server_sha256': f.get('sha256'), 'error': f.get('error')}
        if not f.get('ok'):
            res['failed'] += 1
            item['result'] = 'не отримано'
            res['sample'].append(item)
            if f.get('blocked') or f.get('status') in (403, 429):
                res['stopped'] = f.get('error')
                break
            continue
        same = f['sha256'] == r['sha256']
        res['identical' if same else 'different'] += 1
        item['result'] = 'ідентичні байти' if same else 'БАЙТИ ВІДРІЗНЯЮТЬСЯ'
        res['sample'].append(item)
    checked = res['identical'] + res['different']
    if res['different']:
        diff_ids = {x['doc_id'] for x in res['sample'] if x.get('result') == 'БАЙТИ ВІДРІЗНЯЮТЬСЯ'}
        with db.write() as w:
            for r in [*rows, *[p_ for p_ in sample if p_['doc_id'] in diff_ids]]:
                w.execute('INSERT INTO text_link_checks(decision_id, source_document_id, checked_at, status, checks, note) '
                          'VALUES(?,?,?,?,?,?)', (r['did'], r['sid'], now(), 'unverifiable', '{}',
                                                  'вибіркова перевірка: байти на сервері відрізняються від збережених — '
                                                  'офлайн-підтвердження відкликано, потрібне повторне отримання'))
        res['result'] = f'ВІДКЛИКАНО: {res["different"]} з {checked} документів відрізняються від сервера'
    elif checked:
        res['result'] = f'підтверджено: {checked} з {checked} випадкових документів побайтово ідентичні серверу'
    else:
        res['result'] = 'вибірку не перевірено (джерело недоступне) — офлайн-підтвердження без зовнішнього контролю'
    return _save_spot(out, res)


def _save_spot(out: Path, res: dict) -> dict:
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'spot_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    return res


# ───────────────────────── індексація лише підтверджених текстів ─────────────────────────
def index_verified(corpus, *, progress=None, cancel=None) -> dict:
    """Обробка (розбір норм, фактів, розділів) ЛИШЕ текстів з підтвердженим походженням, які ще не оброблено. Для великого
    корпусу: пакети + паралельні процеси (legal22.pipeline), без повторної обробки вже готових документів."""
    from jurimetrics_ai.legal24.provenance import where_clause
    w = where_clause(corpus.db)
    ids = [r['id'] for r in corpus.db.rows(f"SELECT DISTINCT d.id FROM source_documents s JOIN decisions d ON d.id=s.decision_id "
                                           f"WHERE {w} AND coalesce(d.pipeline_state,'pending')!='done'")]
    t0 = time.time()
    if not ids:
        return {'pending_verified': 0, 'seconds': 0.0}
    r = corpus.process(ids=ids, progress=progress, cancel=cancel, batch=50)
    return {'pending_verified': len(ids), 'result': r, 'seconds': round(time.time() - t0, 1)}


# ───────────────────────── перевірка ФАКТИЧНОГО inference ─────────────────────────
def _manifest(mod, profile, model_id) -> dict | None:
    p = mod.models_root(profile) / model_id / 'dataset_manifest.json'
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None


def _test_items(man: dict) -> list[dict]:
    t = man.get('test') or (man.get('splits') or {}).get('test') or []
    return [x if isinstance(x, dict) else {'doc_id': str(x)} for x in t]


def _verified_cases_for_category(db, category: str, exclude_id: int, k: int = 3) -> tuple[list[dict], int]:
    from jurimetrics_ai.legal22.opendata import review_url
    from jurimetrics_ai.legal24.provenance import verified_texts
    rows = db.rows("SELECT id, doc_id, data_level, cause_num, adjudication_date FROM decisions WHERE category_code=? "
                   "AND judgment_code IN ('1','2','3') AND has_text=1 AND data_level='official_metadata' AND id!=? "
                   "ORDER BY adjudication_date DESC LIMIT 40", (category, exclude_id))
    ver = verified_texts(db, [r['id'] for r in rows])
    cases, not_counted = [], 0
    for r in rows:
        url = review_url(r['doc_id'], r['data_level'])
        if r['id'] in ver and url:
            cases.append({'doc_id': r['doc_id'], 'url': url, 'cause_num': r['cause_num'], 'date': r['adjudication_date'],
                          'category': category, 'text_provenance_verified': True})
        else:
            not_counted += 1              # без підтвердженого тексту або без посилання на першоджерело — не зараховується
        if len(cases) >= k:
            break
    return cases, not_counted


def verify_inference(profile, db, kind: str, *, n_queries: int = 40, state: dict | None = None) -> dict:
    """Окрема перевірка inference моделі ``kind`` ('neural' | 'factlaw') у НОВОМУ процесі після навчання:
    модель активна → реальні запити (тексти / обставини відкладених тестових рішень з підтвердженим походженням) → модель
    повертає скінченні ймовірності → знайдені справи мають ID, URL і ПІДТВЕРДЖЕНЕ походження повного тексту.
    Справи без підтвердженого тексту не зараховуються (рахуються окремо)."""
    from jurimetrics_ai.legal23 import factlaw, neural23
    from jurimetrics_ai.legal24.model_state import model_state
    from jurimetrics_ai.legal24.provenance import verified_texts
    mod = neural23 if kind == 'neural' else factlaw
    st = state or model_state(profile, kind)
    res = {'kind': kind, 'state': st.get('state'), 'model_id': st.get('model_id'), 'queries': [], 'reasons': []}
    if st.get('state') != 'active':
        res.update(status=status_from_state(st), reasons=[f'модель не активна: {st.get("label")} — {st.get("reason", "")}'])
        return res
    man = _manifest(mod, profile, st['model_id'])
    if not man:
        res.update(status=ACTIVATED, reasons=['немає dataset_manifest.json — неможливо взяти відкладені тестові рішення'])
        return res
    items = _test_items(man)[: n_queries * 2]
    hit1 = hit3 = 0
    for item in items:
        if len(res['queries']) >= n_queries:
            break
        did = db.scalar('SELECT id FROM decisions WHERE doc_id=?', (str(item.get('doc_id')),))
        txt = verified_texts(db, [did]).get(did) if did else None
        if not txt:
            continue                                         # лише запити з тексту підтвердженого походження
        q = {'doc_id': item.get('doc_id'), 'expected': item.get('label')}
        t = time.perf_counter()
        try:
            if kind == 'neural':
                pr = neural23.predict(profile, txt, allow_unverified=True) or {}
                cands = pr.get('candidates') or []
                top = [c['category_code'] for c in cands]
                cases, unv = _verified_cases_for_category(db, top[0], did) if top else ([], 0)
            else:
                from jurimetrics_ai.legal24 import semantic
                facts = factlaw.facts_of(txt)
                pr = factlaw.predict(profile, facts) or {}
                cands = pr.get('candidates') or []
                top = [f'{c["code"]}:{c["article"]}' for c in cands]
                a = semantic.analyze_query(facts, model_candidates=cands, model_state=st)
                found = semantic.find_cases(db, a['norm_hypotheses'][:2], per_norm=3)
                cases = [c for c in found if c.get('text_provenance_verified') and c.get('doc_id') and c.get('url')]
                unv = len(found) - len(cases)
        except Exception as e:  # noqa: BLE001
            q['error'] = f'{type(e).__name__}: {e}'
            res['queries'].append(q)
            continue
        q['ms'] = round((time.perf_counter() - t) * 1000, 1)
        q['top3'] = top[:3]
        q['probs_finite'] = bool(cands) and all(math.isfinite(float(c.get('p', float('nan')))) for c in cands)
        q['cases_verified'] = cases
        q['cases_unverified_not_counted'] = unv
        hit1 += bool(top) and top[0] == q['expected']
        hit3 += q['expected'] in top[:3]
        res['queries'].append(q)
    ok_q = [q for q in res['queries'] if q.get('probs_finite') and not q.get('error')]
    with_cases = [q for q in ok_q if q['cases_verified']]
    all_cases = [c for q in ok_q for c in q['cases_verified']]
    n = len(res['queries'])
    res['summary'] = {'queries': n, 'with_prediction': len(ok_q), 'with_verified_cases': len(with_cases),
                      'cases_verified_total': len(all_cases),
                      'cases_unverified_not_counted': sum(q.get('cases_unverified_not_counted', 0) for q in ok_q),
                      'all_cases_id_url_verified': all(c.get('doc_id') and c.get('url') and c.get('text_provenance_verified')
                                                       for c in all_cases),
                      'top1': round(hit1 / n, 4) if n else None, 'top3': round(hit3 / n, 4) if n else None,
                      'errors': sum(1 for q in res['queries'] if q.get('error'))}
    s = res['summary']
    if n < MIN_INFERENCE_QUERIES:
        res['reasons'].append(f'виконано {n} реальних запитів (< {MIN_INFERENCE_QUERIES}): у тестовій частині замало текстів '
                              'з підтвердженим походженням')
    if len(ok_q) < n or s['errors']:
        res['reasons'].append(f'модель не повернула коректних імовірностей у {n - len(ok_q)} запитах')
    if not with_cases:
        res['reasons'].append('жоден запит не знайшов справ з підтвердженим походженням повного тексту')
    if not s['all_cases_id_url_verified']:
        res['reasons'].append('серед знайдених справ є записи без ID / URL / підтвердженого тексту')
    res['status'] = CONFIRMED if not res['reasons'] else ACTIVATED
    return res


# ───────────────────────── незалежна перевірка навчання (V25.1.3) ─────────────────────────
_ART_REF = re.compile(r'(?:\bст\.?|\bстатт\w*)\s*\d', re.I)
_CODE_REF = re.compile(r'\b(?:КК|КУпАП|ККУ|КПК|ЦК|ЦПК|КАС|ГК|СК|КЗпП|Кримінальн\w+ кодекс\w*|Кодекс\w* України про '
                                     r'адміністративні правопорушення)\b')


def verify_training(profile, db, kind: str, model_id: str | None = None, *, sample_leak: int = 400) -> dict:
    """Перевірка навченої моделі НЕЗАЛЕЖНО від коду навчання: файли (ваги / meta / dataset_manifest, SHA-256 ваг);
    поділ train / val / test без перетину doc_id, справ і однакових текстів; КОЖЕН документ маніфесту зараз проходить
    правило походження (legal24.provenance), а хеш тексту збігається з маніфестом; мітки валідні (JM-Neural — офіційна
    категорія запису; JM-FactLaw — стаття, заново витягнута з резолютивної частини); витік із резолютивної частини
    (JM-FactLaw: вхід не містить посилань на статті / кодекси й самої резолютивної частини; JM-Neural: маскування)."""
    import hashlib
    from jurimetrics_ai.legal23 import factlaw
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal24.provenance import verified_texts
    if kind.startswith('deep_'):
        from jurimetrics_ai.legal26.deep_kinds import KINDS as _DK
        mod = _DK[kind]
    elif kind == 'semantic':
        from jurimetrics_ai.legal26 import semantic as mod
    else:
        mod = nn if kind == 'neural' else factlaw
    cat_like = kind in ('neural', 'deep_category', 'semantic')
    root = mod.models_root(profile)
    if not model_id:
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name) if root.is_dir() else []
        model_id = dirs[-1].name if dirs else None
    res = {'kind': kind, 'model_id': model_id, 'problems': []}
    if not model_id:
        res.update(ok=False, problems=['навченої моделі немає'])
        return res
    d = root / model_id
    files = {n: (d / n).is_file() for n in ('meta.json', 'weights.bin', 'dataset_manifest.json')}
    res['files'] = files
    if not all(files.values()):
        res['problems'].append('бракує файлів: ' + ', '.join(k for k, v in files.items() if not v))
        res['ok'] = False
        return res
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    w_ok = hashlib.sha256((d / 'weights.bin').read_bytes()).hexdigest() == meta.get('weights_sha256')
    res['weights_sha256_ok'] = w_ok
    if not w_ok:
        res['problems'].append('SHA-256 ваг не збігається з meta.json')
    man = json.loads((d / 'dataset_manifest.json').read_text(encoding='utf-8'))
    parts = {k: man.get(k) or [] for k in ('train', 'val', 'test')}
    res['split_counts'] = {k: len(v) for k, v in parts.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        for field, name in (('doc_id', 'документів'), ('case', 'справ'), ('text_sha256', 'однакових текстів')):
            x = {i.get(field) for i in parts[a] if i.get(field)} & {i.get(field) for i in parts[b] if i.get(field)}
            if x:
                res['problems'].append(f'витік {a}↔{b}: спільних {name} — {len(x)}')
    res['leakage_between_splits'] = not any(p.startswith('витік ') for p in res['problems'])
    items = [i for v in parts.values() for i in v]
    ids = {}
    for i in range(0, len(items), 500):
        chunk = [str(x['doc_id']) for x in items[i:i + 500]]
        for r in db.rows(f"SELECT id, doc_id, text_sha256, category_code FROM decisions WHERE doc_id IN ({','.join('?' * len(chunk))})",
                         chunk):
            ids[str(r['doc_id'])] = r
    missing = [x['doc_id'] for x in items if str(x['doc_id']) not in ids]
    ver = set()
    all_ids = [r['id'] for r in ids.values()]
    texts = {}
    for i in range(0, len(all_ids), 400):
        got = verified_texts(db, all_ids[i:i + 400])
        ver |= set(got)
        texts.update(got)
    not_ver = [x['doc_id'] for x in items if str(x['doc_id']) in ids and ids[str(x['doc_id'])]['id'] not in ver]
    sha_changed = [x['doc_id'] for x in items if str(x['doc_id']) in ids and x.get('text_sha256')
                   and ids[str(x['doc_id'])]['text_sha256'] != x['text_sha256']]
    res['provenance'] = {'manifest_docs': len(items), 'missing_in_db': len(missing), 'not_verified_now': len(not_ver),
                         'text_changed_since_training': len(sha_changed), 'examples': (not_ver + missing + sha_changed)[:10],
                         'not_verified_ids': sorted({str(x) for x in not_ver + missing + sha_changed})}
    if missing or not_ver or sha_changed:
        res['problems'].append(f'у навчальній вибірці є документи без підтвердженого походження / змінені: '
                               f'{len(missing) + len(not_ver) + len(sha_changed)}')
    bad_label, leak_art, leak_code, leak_oper, checked = 0, 0, 0, 0, 0
    sample = (parts['test'] + parts['val'] + parts['train'])[:sample_leak]
    for x in sample:
        r = ids.get(str(x['doc_id']))
        t = texts.get(r['id']) if r else None
        if not t:
            continue
        checked += 1
        if cat_like:
            if str(x.get('label')) != str(r['category_code']):
                bad_label += 1
            masked = nn.mask_text(t)
            leak_art += bool(_ART_REF.search(masked))
        else:
            lab = factlaw.label_of(t)
            if not lab or lab['multi'] or lab['label'] != x.get('label'):
                bad_label += 1
            facts = factlaw.facts_of(t)
            masked = nn.mask_text(facts)
            leak_art += bool(_ART_REF.search(masked))
            leak_code += bool(_CODE_REF.search(masked))
            leak_oper += bool(factlaw._OPERATIVE.search(facts))
    res['labels_and_leakage'] = {'checked_docs': checked, 'invalid_labels': bad_label, 'article_refs_in_model_input': leak_art,
                                 'code_names_in_model_input': leak_code, 'operative_part_in_input': leak_oper}
    if bad_label:
        res['problems'].append(f'невалідні мітки: {bad_label} з {checked}')
    if leak_art or leak_code or leak_oper:
        res['problems'].append(f'витік кваліфікації у вхід моделі: статті {leak_art}, кодекси {leak_code}, резолютивна частина {leak_oper}')
    ev = meta.get('evaluation') or {}
    res['metrics'] = {k: ev.get(k) for k in ('accuracy', 'accuracy_ci95', 'macro_f1', 'ece', 'n_test', 'baseline', 'tfidf',
                                             'tfidf_accuracy', 'delta_vs_tfidf', 'delta_ci95') if k in ev}
    res['metrics']['classes'] = len(meta.get('classes') or [])
    res['metrics']['n_docs'] = (meta.get('data') or {}).get('n_docs')
    res['ok'] = not res['problems']
    return res


def e2e_check(corpus, profile, *, n: int = 8) -> dict:
    """Наскрізна перевірка AI-аналітика (analyst23.ask — той самий шлях, що в інтерфейсі) на РЕАЛЬНИХ обставинах із
    відкладених тестових рішень (модель їх не бачила): відповідь без помилки; гіпотези від навчених моделей присутні;
    кожне процитоване рішення існує в базі, має офіційні метадані, числовий ID і посилання; окремо — скільки з них мають
    повний текст підтвердженого походження. Очікувана стаття в top-3 гіпотез — метрика, не умова."""
    from jurimetrics_ai.legal23 import analyst23, factlaw
    from jurimetrics_ai.legal24.model_state import all_states
    from jurimetrics_ai.legal24.provenance import verified_texts
    st = all_states(profile)
    db = corpus.db
    kind = 'factlaw' if st['factlaw']['state'] == 'active' else ('neural' if st['neural']['state'] == 'active' else None)
    res = {'states': {k: v.get('state') for k, v in st.items()}, 'queries': []}
    if not kind:
        res.update(ok=False, reason='жодна модель не активна — наскрізна перевірка AI не має сенсу')
        return res
    from jurimetrics_ai.legal23 import neural23 as nn
    mod = factlaw if kind == 'factlaw' else nn
    man = _manifest(mod, profile, st[kind]['model_id']) or {}
    for item in _test_items(man):
        if len(res['queries']) >= n:
            break
        did = db.scalar('SELECT id FROM decisions WHERE doc_id=?', (str(item['doc_id']),))
        t = verified_texts(db, [did]).get(did) if did else None
        if not t:
            continue
        q = factlaw.facts_of(t)[:1200]
        if len(q) < 80:
            continue
        rec = {'doc_id': item['doc_id'], 'expected': item.get('label'), 'question_chars': len(q)}
        t0 = time.perf_counter()
        try:
            out = analyst23.ask(corpus, q, owner_id=0)
        except Exception as e:  # noqa: BLE001
            rec['error'] = f'{type(e).__name__}: {e}'
            res['queries'].append(rec)
            continue
        rec['seconds'] = round(time.perf_counter() - t0, 2)
        cands = ((out.get('legal') or {}).get('hypotheses') or {}).get('candidates') or []
        rec['hypotheses'] = [f'{c.get("act_short")}:{c.get("article")} [{c.get("basis", "")[:40]}]' for c in cands[:4]]
        rec['model_used'] = any('JM-FactLaw' in str(c.get('basis')) or 'JM-Neural' in str(c.get('basis')) for c in cands) or \
            bool(((out.get('neural') or {}).get('candidates')))
        rec['expected_in_top3'] = any(f'{c.get("act_short")}:{c.get("article")}' == item.get('label') for c in cands[:3]) \
            if kind == 'factlaw' else None
        srcs = [s_ for s_ in (out.get('sources') or []) if s_.get('doc_id')]
        dids = {}
        for s_ in srcs:
            r = db.rows("SELECT id, data_level FROM decisions WHERE doc_id=?", (str(s_['doc_id']),))
            if r:
                dids[str(s_['doc_id'])] = r[0]
        real = [s_ for s_ in srcs if str(s_['doc_id']) in dids and dids[str(s_['doc_id'])]['data_level'] == 'official_metadata'
                and str(s_['doc_id']).isdigit() and s_.get('url')]
        vt = set(verified_texts(db, [dids[str(s_['doc_id'])]['id'] for s_ in real])) if real else set()
        rec.update(sources=len(srcs), sources_real_official=len(real),
                   sources_with_verified_text=sum(1 for s_ in real if dids[str(s_['doc_id'])]['id'] in vt),
                   conclusion=str(out.get('conclusion') or '')[:300])
        res['queries'].append(rec)
    qs = [x for x in res['queries'] if 'error' not in x]
    res['summary'] = {'queries': len(res['queries']), 'errors': len(res['queries']) - len(qs),
                      'model_used': sum(1 for x in qs if x['model_used']),
                      'expected_in_top3': sum(1 for x in qs if x.get('expected_in_top3')),
                      'sources_total': sum(x['sources'] for x in qs), 'sources_real_official': sum(x['sources_real_official'] for x in qs),
                      'sources_with_verified_text': sum(x['sources_with_verified_text'] for x in qs),
                      'seconds_mean': round(sum(x['seconds'] for x in qs) / len(qs), 2) if qs else None, 'model': kind}
    s_ = res['summary']
    reasons = []
    if not qs:
        reasons.append('жодного запиту не виконано')
    if s_['errors']:
        reasons.append(f'помилки AI-аналітика: {s_["errors"]}')
    if qs and s_['model_used'] < len(qs):
        reasons.append(f'гіпотези навчених моделей є лише в {s_["model_used"]} з {len(qs)} відповідей')
    if s_['sources_real_official'] < s_['sources_total']:
        reasons.append(f'процитовано записів без офіційних метаданих / ID / посилання: {s_["sources_total"] - s_["sources_real_official"]}')
    res['reasons'] = reasons
    res['ok'] = not reasons
    return res


def models_inventory(profile) -> dict:
    """Старі моделі на диску: обсяг даних, точність, чи є маніфест документів і політика джерел (для розділу «відновлення»)."""
    from jurimetrics_ai.legal23 import factlaw, neural23
    out = {}
    for kind, mod in (('neural', neural23), ('factlaw', factlaw)):
        root = mod.models_root(profile)
        items = []
        for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            try:
                m = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                items.append({'model_id': d.name, 'error': 'meta.json не читається'})
                continue
            ev = m.get('evaluation') or {}
            items.append({'model_id': d.name, 'n_docs': (m.get('data') or {}).get('n_docs'), 'classes': len(m.get('classes') or []),
                          'accuracy': ev.get('accuracy'), 'macro_f1': ev.get('macro_f1'), 'source_policy': m.get('source_policy'),
                          'has_dataset_manifest': (d / 'dataset_manifest.json').is_file(),
                          'provenance_confirmable': bool(m.get('source_policy') == 'official_fulltext_verified_v1'
                                                         and (d / 'dataset_manifest.json').is_file())})
        out[kind] = items
    return out


def to_exit(status: str) -> int:
    return EXIT.get(status, EXIT[ERROR])


if __name__ == '__main__':  # pragma: no cover
    print(json.dumps(EXIT, ensure_ascii=False))
    sys.exit(0)
