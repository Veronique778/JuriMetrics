"""v23.2: JM-FactLaw — власна нейромережа «обставини → стаття», навчена на РЕАЛЬНИХ вироках і постановах ЄДРСР.

Ідея. У кожному вироку (постанові) суд спершу описує, що сталося («ВСТАНОВИВ: … обвинувачений, перебуваючи …, умисно
утопив належну йому собаку …»), а в резолютивній частині називає статтю («визнати винуватим у вчиненні кримінального
правопорушення, передбаченого ч. 1 ст. 299 КК України»). Пара «опис обставин → стаття» — готовий навчальний приклад,
розмічений судом, а не програмою і не автором. Мережа (та сама архітектура JMNeural, що й JM-Neural) вчиться на тисячах
таких пар зіставляти факти зі статтями.

Чесність оцінки:
- з тексту обставин вирізаються речення з кваліфікацією («тобто вчинив …, передбачене ст. …», «своїми умисними діями
  …»), а також посилання на статті, назви кодексів і всі числа — інакше мережа «вчилася б» читати відповідь;
- поділ на навчальну / валідаційну / тестову частини — за номером справи (рішення однієї справи не потрапляють у різні
  частини); базовий метод — TF-IDF-центроїди на тих самих даних; довірчі інтервали — бутстреп;
- додатково — перевірка на побутових описах (мова людей, а не суду). Цей набір НЕ використовується в навчанні; його
  результат показується окремо, бо мова суду й мова людини різні (зсув домену).
- критерії увімкнення зафіксовані до навчання (CRITERIA); синтетичні дані не використовуються ніколи.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import neural23 as nn

VERSION = 'jmf-23.2.0'
KIND = 'jm-factlaw23'
DIR_NAME = 'jm_factlaw23'
CRITERIA = {'min_classes': 10, 'min_per_class': 12, 'min_docs': 500, 'min_test': 100, 'min_macro_f1': 0.50, 'max_ece': 0.15,
            'noninferiority_margin': 0.02}
TRAIN = {'max_per_class': 300, 'max_fact_chars': 2500}
DISCLAIMER = ('Гіпотеза нейромережі JM-FactLaw (не юридичний висновок): статті, які суди найчастіше застосовували до '
              'подібних обставин у реальних вироках і постановах ЄДРСР.')

# ───────────────────────── розбір тексту рішення ─────────────────────────
_SP = r'\s*'
_FACTS_START = re.compile(r'(?:В' + _SP + 'С' + _SP + 'Т' + _SP + 'А' + _SP + 'Н' + _SP + 'О' + _SP + 'В' + _SP + 'И' + _SP + 'В|'
                          r'встановив|встановила|ВСТАНОВИЛ|установил|УСТАНОВИЛ)\s*[:.]', re.I)
_OPERATIVE = re.compile(r'(?:У' + _SP + 'Х' + _SP + 'В' + _SP + 'А' + _SP + 'Л' + _SP + 'И' + _SP + 'В|'
                        r'П' + _SP + 'О' + _SP + 'С' + _SP + 'Т' + _SP + 'А' + _SP + 'Н' + _SP + 'О' + _SP + 'В' + _SP + 'И' + _SP + 'В|'
                        r'ПОСТАНОВИЛ|ПРИГОВОРИЛ|засудив|ухвалив|постановив)\s*:', re.I)
_FACTS_END = re.compile(r'(?:\n|\.\s)(?:\s*)(?:Допитан|В\s+судовому\s+засіданні|У\s+судовому\s+засіданні|В\s+суді\s+обвинувачен|'
                        r'Обвинувачен\w+\s+(?:\S+\s+){0,3}(?:вину|винуватість)|Вину\s+(?:у|в)\s+вчиненн|Вину\s+визнав|'
                        r'(?:Особа|Правопорушни\w+|ОСОБА_\d+)\s+(?:\S+\s+){0,4}(?:вину|винуват)\w*\s+(?:визна|не\s+визна)|'
                        r'Заслухавши|Дослідивши|Вислухавши|Суд,\s+(?:дослідивши|вислухавши|заслухавши|розглянувши)|'
                        r'Керуючись|На\s+підставі\s+викладеного|Враховуючи\s+викладене|Призначаючи\s+покарання|'
                        r'Прокурор\s+(?:у|в)\s+судовому|Потерпіл\w+\s+(?:у|в)\s+судовому|Судом\s+(?:роз.?яснено|досліджено))', re.I)
# речення, що називають кваліфікацію / відповідь — вирізаються з обставин
_LEAK_SENT = re.compile(r'передбачен|кваліфік|квалифиц|тобто\s+(?:вчинив|вчинила|скоїв|скоїла|своїми)|своїми\s+(?:умисними\s+)?діями|'
                        r'склад\s+(?:кримінального|адміністративного)|ознаки\s+(?:кримінального|адміністративного|злочин)|'
                        r'(?:кримінальн\w+|адміністративн\w+)\s+правопорушенн\w+,\s+відповідальн|відповідальність\s+за\s+як|'
                        r'обвинувачу\w+\s+у\s+вчиненні|притягу\w+\s+до\s+адміністративної|ст\.|статт|КУпАП|Кримінальн\w+\s+кодекс',
                        re.I)

_ART = re.compile(r'(?:ст(?:атт(?:і|ею|я|ю|ей))?\.?|статей)\s*(\d{1,3}(?:\s*[-–]\s*\d{1,2})?)', re.I)
_PART_ART = re.compile(r'(?:ч(?:астин\w*)?\.?\s*\d+\s*)?(?:ст(?:атт\w*)?\.?\s*)(\d{1,3}(?:\s*[-–]\s*\d{1,2})?)', re.I)
_CONVICT_CR = re.compile(r'визна\w+\s+(?:[^.;:]{0,120}?)\b(?:винн|винуват)\w*\s+(?:[^.;:]{0,60}?)\b(?:вчиненн|скоєнн)\w*\s+'
                         r'(?:[^.;:]{0,120}?)(?:передбачен\w+|за)\s+([^;]{0,160}?)(?:КК|Кримінальн\w+\s+кодекс)', re.I | re.S)
_CONVICT_ADM = re.compile(r'(?:визна\w+\s+(?:[^.;:]{0,120}?)\b(?:винн|винуват)\w*\s+(?:[^.;:]{0,60}?)\b(?:вчиненн|скоєнн)\w*\s+'
                          r'(?:[^.;:]{0,40}?)адміністративн\w+\s+правопорушенн\w+|притягну\w+\s+(?:[^.;:]{0,120}?)\bдо\s+'
                          r'адміністративн\w+\s+відповідальн\w+)(?:[^;]{0,40}?)(?:передбачен\w+\s+|за\s+)?([^;]{0,120}?)'
                          r'(?:КУпАП|Кодекс\w*\s+України\s+про\s+адміністративні)', re.I | re.S)
_NEGATIVE = re.compile(r'закри\w+\s+(?:кримінальн\w+\s+)?провадженн|виправда|невинуват|звільни\w+\s+від\s+(?:кримінальної|адміністративної)\s+'
                       r'відповідальн|повернути\s+(?:прокурору|на\s+доопрацювання)|передати\s+(?:на\s+розгляд|керівнику|прокурору)', re.I)


def _arts_in(fragment: str) -> list[str]:
    out = []
    for m in _PART_ART.finditer(fragment or ''):
        a = re.sub(r'\s*[-–]\s*', '-', m.group(1))
        if a not in out:
            out.append(a)
    return out


def label_of(text: str) -> dict | None:
    """Стаття, за якою особу визнано винуватою / притягнуто до відповідальності (з резолютивної частини).
    None — якщо провадження закрито, виправдано, справу повернуто, або статтю не названо однозначно."""
    t = text or ''
    ops = list(_OPERATIVE.finditer(t))
    op = t[ops[-1].end():] if ops else t[-6000:]
    op = op[:4000]
    m = _CONVICT_CR.search(op)
    code = 'КК'
    if not m:
        m = _CONVICT_ADM.search(op)
        code = 'КУпАП'
    if not m:
        return None
    head = op[:m.start()]
    if _NEGATIVE.search(head[-300:]) or _NEGATIVE.search(m.group(0)):
        return None
    arts = _arts_in(m.group(1))
    if not arts:
        return None
    return {'code': code, 'article': arts[0], 'all': arts, 'label': f'{code}:{arts[0]}', 'multi': len(arts) > 1}


def facts_of(text: str, *, max_chars: int = TRAIN['max_fact_chars']) -> str:
    """Опис обставин (після «ВСТАНОВИВ:» до перших показань / мотивування) без речень з кваліфікацією."""
    t = text or ''
    m = _FACTS_START.search(t)
    if not m:
        return ''
    body = t[m.end():m.end() + max_chars * 3]
    e = _FACTS_END.search(body)
    if e and e.start() > 80:
        body = body[:e.start() + 1]
    ops = _OPERATIVE.search(body)
    if ops:
        body = body[:ops.start()]
    sents = re.split(r'(?<=[.!?;])\s+', body)
    kept = [s for s in sents if not _LEAK_SENT.search(s)]
    return ' '.join(kept)[:max_chars].strip()


# ───────────────────────── набір даних ─────────────────────────
def _criminal_admin_kinds(db) -> list[str]:
    rows = db.rows("SELECT code, name FROM dictionaries WHERE kind='justice_kinds'")
    return [str(r['code']) for r in rows if re.search(r'кримінал|правопоруш', r['name'] or '', re.I)]


def build_dataset(corpus, *, progress=None, max_per_class: int | None = None, min_per_class: int | None = None,
                  single_article_only: bool = True) -> dict:
    db = corpus.db
    kinds = _criminal_admin_kinds(db)
    ksql = f" AND d.justice_kind_code IN ({','.join('?' * len(kinds))})" if kinds else ''
    rows = db.rows("SELECT d.id, d.doc_id, d.cause_num, d.data_level, d.text_sha256 FROM decisions d WHERE d.has_text=1 "
                   "AND d.data_level='official_metadata' AND d.owner_id IS NULL AND (d.text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id AND t.status='verified')) AND coalesce(d.reg_status,'active') != 'removed'"
                   + ksql, kinds)
    stats = Counter()
    docs, seen = [], set()
    ids = [r['id'] for r in rows]
    meta = {r['id']: r for r in rows}
    for i in range(0, len(ids), 300):
        texts = nn._load_texts(db, ids[i:i + 300], stats)
        for did, t in texts.items():
            stats['texts'] += 1
            lab = label_of(t)
            if not lab:
                stats['no_conviction_label'] += 1
                continue
            if single_article_only and lab['multi']:
                stats['multi_article_skipped'] += 1
                continue
            facts = facts_of(t)
            st = nn.stems_of(facts)
            if len(st) < 15:
                stats['facts_too_short'] += 1
                continue
            fp = hashlib.sha256(' '.join(st).encode('utf-8')).hexdigest()
            if fp in seen:
                stats['duplicates'] += 1
                continue
            seen.add(fp)
            r = meta[did]
            docs.append({'id': did, 'doc_id': r['doc_id'], 'group': nn._norm_case(r['cause_num'], r['doc_id']), 'label': lab['label'],
                         'synthetic': False, 'stems': st, 'fp': fp, 'sha': r['text_sha256']})
        if progress:
            progress({'stage': 'вироки й постанови → (обставини, стаття)', 'done': min(i + 300, len(ids)), 'total': len(ids)})
    min_pc = int(min_per_class or CRITERIA['min_per_class'])
    max_pc = int(max_per_class or TRAIN['max_per_class'])
    cnt = Counter(d['label'] for d in docs)
    classes = sorted(c for c, n in cnt.items() if n >= min_pc)
    by = defaultdict(list)
    for d in docs:
        if d['label'] in classes:
            by[d['label']].append(d)
    final = []
    for c, v in by.items():
        final += sorted(v, key=lambda d: nn._h(nn.SEED, d['id']))[:max_pc]
    return {'docs': final, 'classes': classes, 'counts': dict(Counter(d['label'] for d in final)),
            'small_classes': {c: n for c, n in cnt.items() if n < min_pc}, 'stats': dict(stats), 'synthetic_docs': 0}


# V24.1: вбудований список «побутових описів» вилучено як джерело метрик (його ніхто не розмічав незалежно).
# Оцінка на мові людей — лише з файлу експертної розмітки РЕАЛЬНИХ формулювань (дозволених до використання), який готує
# юрист: <профіль>/expert_eval/factlaw_expert_eval.jsonl, рядок = {"text", "expected": "КК:185", "annotator", "source",
# "reviewed": true}. Немає файлу → «Немає даних» (метрика не вигадується).
EXPERT_EVAL_FILE = 'factlaw_expert_eval.jsonl'


def expert_eval_path(profile_dir) -> Path:
    return Path(profile_dir) / 'expert_eval' / EXPERT_EVAL_FILE


def load_expert_eval(profile_dir) -> tuple[list[dict], list[str]]:
    p = expert_eval_path(profile_dir) if profile_dir else None
    if not p or not p.is_file():
        return [], []
    items, problems = [], []
    for no, line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f'рядок {no}: не JSON')
            continue
        if not (r.get('text') and r.get('expected') and r.get('annotator') and r.get('source') and r.get('reviewed') is True):
            problems.append(f'рядок {no}: потрібні text, expected, annotator, source і reviewed=true')
            continue
        items.append(r)
    return items, problems


def evaluate_expert(model, classes: list[str], profile_dir) -> dict:
    items, problems = load_expert_eval(profile_dir)
    if not items:
        return {'n': 0, 'status': 'Немає даних: незалежно розмічених експертом реальних формулювань немає', 'problems': problems,
                'file': str(expert_eval_path(profile_dir)) if profile_dir else None}
    cl = set(classes)
    usable = [r for r in items if r['expected'] in cl]
    hits1 = hits3 = 0
    rows = []
    for r in usable:
        p = model.proba(nn.features_from_stems(nn.stems_of(r['text']), model.buckets))
        order = sorted(range(len(p)), key=lambda j: -p[j])
        top = [model.classes[j] for j in order[:3]]
        hits1 += top[0] == r['expected']
        hits3 += r['expected'] in top
        rows.append({'expected': r['expected'], 'top3': top, 'annotator': r['annotator']})
    n = len(usable)
    return {'n': n, 'n_total': len(items), 'top1': round(hits1 / n, 4) if n else None, 'top3': round(hits3 / n, 4) if n else None,
            'items': rows, 'problems': problems, 'note': 'експертна розмітка реальних формулювань; у навчанні не використовувались'}


def decide(ds: dict, split: dict, ev: dict) -> dict:
    r = []
    if ds['synthetic_docs']:
        r.append('у даних є синтетика')
    if len(ds['classes']) < CRITERIA['min_classes']:
        r.append(f'статей з ≥ {CRITERIA["min_per_class"]} рішеннями: {len(ds["classes"])} (потрібно ≥ {CRITERIA["min_classes"]})')
    if len(ds['docs']) < CRITERIA['min_docs']:
        r.append(f'рішень: {len(ds["docs"])} (потрібно ≥ {CRITERIA["min_docs"]})')
    if ev['n_test'] < CRITERIA['min_test']:
        r.append(f'тест: {ev["n_test"]} (потрібно ≥ {CRITERIA["min_test"]})')
    lk = split['leakage']
    if lk['shared_cases'] or lk['identical_texts']:
        r.append(f'витік між частинами: {lk}')
    if ev['macro_f1'] < CRITERIA['min_macro_f1']:
        r.append(f'macro-F1 {ev["macro_f1"]:.3f} < {CRITERIA["min_macro_f1"]}')
    if ev['ece'] > CRITERIA['max_ece']:
        r.append(f'ECE {ev["ece"]:.3f} > {CRITERIA["max_ece"]}')
    if ev['accuracy_ci95'][0] <= ev['baselines']['majority']['accuracy']:
        r.append('точність не перевищує найчастіший клас')
    if ev['diff_vs_tfidf']['ci95'][0] < -CRITERIA['noninferiority_margin']:
        r.append(f'гірша за TF-IDF: нижня межа ДІ різниці {ev["diff_vs_tfidf"]["ci95"][0]:+.3f}')
    return {'activate': not r, 'reasons': r}


# ───────────────────────── збереження / завантаження ─────────────────────────
def models_root(profile_dir) -> Path:
    return Path(profile_dir) / 'models' / DIR_NAME


_CACHE: dict = {}


def save_model(profile_dir, model, meta: dict, *, activate: bool) -> dict:
    root = models_root(profile_dir)
    mid = time.strftime('jmf_%Y%m%d_%H%M%S')
    d = root / mid
    k = 1
    while d.exists():
        k += 1
        d = root / f'{mid}_{k}'
    d.mkdir(parents=True)
    data = model.state_bytes()
    (d / 'weights.bin').write_bytes(data)
    meta = dict(meta, model_id=d.name, version=VERSION, kind=KIND, classes=model.classes, dim=model.dim, buckets=model.buckets,
                weights_sha256=hashlib.sha256(data).hexdigest(), created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                status='active' if activate else 'rejected')
    mtxt = json.dumps(meta, ensure_ascii=False, indent=1)
    (d / 'meta.json').write_text(mtxt, encoding='utf-8')
    if activate:
        nn._write_active(root, {'model_id': d.name, 'meta_sha256': hashlib.sha256(mtxt.encode('utf-8')).hexdigest(),
                                'activated_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    _CACHE.clear()
    return meta


def status(profile_dir) -> dict:
    if not profile_dir:
        return {'active': False, 'note': 'профіль невідомий'}
    root = models_root(profile_dir)
    p = root / 'active.json'
    if not p.is_file():
        trained = root.is_dir() and any(x.is_dir() for x in root.iterdir())
        return {'active': False, 'note': ('не навчено — запустіть TRAIN_FACTLAW_V23_WINDOWS.bat' if not trained else
                                          'навчені моделі не пройшли критерії увімкнення (див. звіт навчання)')}
    try:
        act = json.loads(p.read_text(encoding='utf-8'))
        d = nn._safe_child(root, str(act.get('model_id', '')))
        if d is None:
            raise ValueError('неприпустима назва моделі')
        mtxt = (d / 'meta.json').read_text(encoding='utf-8')
        if hashlib.sha256(mtxt.encode('utf-8')).hexdigest() != act.get('meta_sha256'):
            raise ValueError('meta.json змінено після увімкнення')
        meta = json.loads(mtxt)
    except Exception as exc:  # noqa: BLE001
        return {'active': False, 'note': f'модель не використовується: {exc}'}
    ok = (meta.get('status') == 'active' and not meta.get('synthetic_data') and meta.get('source_policy') == 'official_fulltext_verified_v1' and not (meta.get('data') or {}).get('synthetic_docs'))
    ev = meta.get('evaluation') or {}
    ed = meta.get('expert_eval') or {}
    return {'active': ok, 'model_id': meta.get('model_id'), 'meta': meta,
            'note': (f'{meta.get("model_id")}: {meta.get("data", {}).get("n_docs", "?")} реальних вироків / постанов, '
                     f'{len(meta.get("classes") or [])} статей; точність на тесті {ev.get("accuracy", 0):.1%}, '
                     f'top-3 {ev.get("top3_accuracy", 0):.1%}; експертна оцінка мови людей: '
                     + (f'top-1 {ed["top1"]:.0%} (n = {ed["n"]})' if ed.get('n') else 'Немає даних'))}


def load_active(profile_dir):
    st = status(profile_dir)
    if not st.get('active'):
        return None, st
    meta = st['meta']
    d = models_root(profile_dir) / meta['model_id']
    key = (str(d), meta.get('weights_sha256'))
    if key in _CACHE:
        return _CACHE[key], st
    data = (d / 'weights.bin').read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.get('weights_sha256'):
        return None, dict(st, active=False, note='ваги змінено або пошкоджено (SHA-256)')
    m = nn.JMNeural.from_state(meta['classes'], data, dim=meta['dim'], buckets=meta['buckets'],
                               temperature=float(meta.get('temperature') or 1.0))
    _CACHE.clear()
    _CACHE[key] = m
    return m, st


def predict(profile_dir, text: str, *, top: int = 5, min_stems: int = 2) -> dict | None:
    model, st = load_active(profile_dir)
    if model is None:
        return None
    stems = nn.stems_of(text)
    if len(stems) < min_stems:
        return {'candidates': [], 'status': 'опис закороткий'}
    p = model.proba(nn.features_from_stems(stems, model.buckets))
    order = sorted(range(len(p)), key=lambda j: -p[j])[:top]
    out = []
    for j in order:
        code, art = model.classes[j].split(':', 1)
        out.append({'code': code, 'article': art, 'p': round(float(p[j]), 3)})
    return {'model_id': st['model_id'], 'candidates': out, 'n_docs': st['meta'].get('data', {}).get('n_docs'),
            'disclaimer': DISCLAIMER}


# ───────────────────────── навчання ─────────────────────────
def train_and_maybe_activate(corpus, *, progress=None, max_per_class: int | None = None, use_numpy: bool | None = None,
                             max_epochs: int | None = None, B: int | None = None) -> dict:
    t0 = time.perf_counter()
    ds = build_dataset(corpus, progress=progress, max_per_class=max_per_class)
    rep = {'version': VERSION, 'data': {'n_docs': len(ds['docs']), 'classes': len(ds['classes']), 'counts': ds['counts'],
                                        'small_classes': ds['small_classes'], 'stats': ds['stats'], 'synthetic_docs': 0,
                                        'label_source': 'стаття з резолютивної частини вироку / постанови (визнано винуватим / '
                                                        'притягнуто до відповідальності); провадження, закриті чи з кількома '
                                                        'статтями, не беруться',
                                        'input': 'лише опис обставин («встановив: …») без речень з кваліфікацією; посилання на '
                                                 'статті, назви кодексів і числа замасковано'}}
    if len(ds['classes']) < 2:
        rep['decision'] = {'activate': False, 'reasons': [f'замало даних: статей з ≥ {CRITERIA["min_per_class"]} рішеннями — '
                                                          f'{len(ds["classes"])}. Запустіть TRAIN_FACTLAW_V23_WINDOWS.bat.']}
        rep['trained'] = False
        return rep
    split = nn.split_by_case(ds['docs'])
    rep['split'] = {k: len(split[k]) for k in ('train', 'val', 'test')}
    rep['split']['leakage'] = split['leakage']
    best = None
    for lr in nn.TRAIN['lr_grid']:
        m_, ti = nn.train_model(split, ds['classes'], lr=lr, use_numpy=use_numpy, max_epochs=max_epochs, progress=progress)
        if best is None or ti['best_val_loss'] < best[1]['best_val_loss']:
            best = (m_, ti)
    model, tinfo = best
    rep['training'] = {k: v for k, v in tinfo.items() if k != 'history'}
    ev = nn.evaluate(model, split, ds['classes'], B=B)
    ed = evaluate_expert(model, ds['classes'], corpus.profile_dir)
    dec = decide(ds, split, ev)
    rep.update({'evaluation': ev, 'expert_eval': ed, 'decision': dec, 'trained': True})
    meta = {'data': rep['data'], 'split': rep['split'], 'training': rep['training'], 'evaluation': ev, 'expert_eval': ed,
            'reasons': dec['reasons'], 'synthetic_data': False, 'source_policy': 'official_fulltext_verified_v1', 'temperature': tinfo.get('temperature', 1.0),
            'criteria': dict(CRITERIA)}
    saved = save_model(corpus.profile_dir, model, meta, activate=dec['activate'])
    rep['model_id'] = saved['model_id']
    rep['activated'] = dec['activate']
    rep['dataset_manifest'] = nn.write_dataset_manifest(models_root(corpus.profile_dir) / saved['model_id'], split, corpus.db.path)
    rep['seconds'] = round(time.perf_counter() - t0, 1)
    return rep


def report_markdown(rep: dict) -> str:
    d = rep.get('data', {})
    st = d.get('stats') or {}
    out = ['# JM-FactLaw — звіт навчання («обставини → стаття»)', '', f'Версія: {rep.get("version")}; модель: {rep.get("model_id", "—")}', '',
           '## Дані',
           f'- Вироків і постанов з текстом (кримінальні й адмінправопорушення): {st.get("texts", 0)}',
           f'- Без обвинувального рішення / статті (закрито, виправдано, не розпізнано): {st.get("no_conviction_label", 0)}; '
           f'з кількома статтями (не беруться): {st.get("multi_article_skipped", 0)}; опис обставин закороткий: '
           f'{st.get("facts_too_short", 0)}; дублікати: {st.get("duplicates", 0)}',
           f'- У навчанні: {d.get("n_docs", 0)} пар «обставини → стаття», статей: {d.get("classes", 0)}',
           f'- Мітка: {d.get("label_source")}', f'- Вхід: {d.get("input")}', '- Синтетичних даних: 0', '']
    if d.get('counts'):
        out += ['| Стаття | Рішень |', '|---|---|'] + [f'| {c.replace(":", " ст. ")} | {n} |' for c, n in
                                                       sorted(d['counts'].items(), key=lambda x: -x[1])] + ['']
    if rep.get('split'):
        s = rep['split']
        out += ['## Поділ (за справами)', f'- train {s["train"]} / val {s["val"]} / test {s["test"]}; витік: {s.get("leakage")}', '']
    ev = rep.get('evaluation')
    if ev:
        b = ev['baselines']
        out += ['## Тест: обставини з реальних рішень, яких мережа не бачила',
                f'- Точність: **{ev["accuracy"]:.1%}** (95 % ДІ {ev["accuracy_ci95"][0]:.1%}–{ev["accuracy_ci95"][1]:.1%}), n = {ev["n_test"]}',
                f'- top-3: {ev["top3_accuracy"]:.1%}; macro-F1: {ev["macro_f1"]:.3f}; ECE {ev["ece"]:.3f}',
                f'- Базові: найчастіша стаття {b["majority"]["accuracy"]:.1%}; TF-IDF {b["tfidf_centroid"]["accuracy"]:.1%}',
                f'- Різниця з TF-IDF: {ev["diff_vs_tfidf"]["accuracy"]:+.1%} (95 % ДІ {ev["diff_vs_tfidf"]["ci95"][0]:+.1%}…'
                f'{ev["diff_vs_tfidf"]["ci95"][1]:+.1%})', '']
    ed = rep.get('expert_eval') or {}
    out += ['## Мова людей (незалежна експертна розмітка реальних формулювань)']
    if ed.get('n'):
        out += [f'- n = {ed["n"]} (з {ed["n_total"]}); top-1: **{ed["top1"]:.0%}**, top-3: {ed["top3"]:.0%}', '']
    else:
        out += [f'- {ed.get("status", "Немає даних")}', '']
    dec = rep.get('decision') or {}
    out += ['## Рішення', f'- JM-FactLaw: **{"УВІМКНЕНО" if rep.get("activated") else "не увімкнено"}**']
    for r in dec.get('reasons') or []:
        out.append(f'  - {r}')
    out += ['', 'Обмеження: стаття — гіпотеза, а не юридичний висновок; мережа навчена на мові суду, побутові описи вона розуміє '
                'гірше (див. окрему перевірку); вона не оцінює доказів і не враховує обставин, яких немає в описі.']
    return '\n'.join(out)
