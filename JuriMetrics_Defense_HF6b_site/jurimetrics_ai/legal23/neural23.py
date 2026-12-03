"""JuriMetrics 23.1 — JM-Neural: власна нейромережа, навчена на РЕАЛЬНИХ рішеннях ЄДРСР з ОФІЦІЙНИМИ мітками.

Навіщо. JM-PairNet (оцінка порівнянності пар) потребує експертної розмітки пар, якої ще немає. Ця мережа навчається
без експертної розмітки — на мітках, які НЕ створює програма: офіційна категорія справи (``category_code``) з
відкритих даних ЄДРСР (ДСА). Тому навчання не є замкненим колом «правила вчать мережу копіювати правила».

Архітектура (неглибока нейромережа типу fastText, Joulin et al., 2017; написана з нуля):
  1) текст рішення → маскування норм (номери статей, частин, назви й скорочення кодексів, усі числа), щоб мітку не
     можна було «вгадати» з посилання «ст. 130 КУпАП» — мережа мусить вчитися з обставин справи;
  2) основи слів (власний стемер) → уніграми й біграми → хешування в B кошиків;
  3) шар вкладень E[B×D] (навчається з нуля, без попередньо навчених ваг) → сума, зважена TF-IDF (L2-нормована) → вектор
     документа h (D вимірів); IDF рахується лише на навчальній частині;
  4) лінійний шар W[K×D] + b → softmax → імовірності K офіційних категорій.
Навчання: перехресна ентропія, стохастичний градієнтний спуск зі зворотним поширенням помилки, лінійне згасання
кроку, рання зупинка за втратою на валідації. Перевірка градієнтів: ``gradient_check()`` (у тестах).
Обчислення: чистий Python (стандартна бібліотека); якщо встановлено numpy — те саме, але в рази швидше.

Що вміє увімкнена модель (кожна здатність вмикається ОКРЕМО, лише якщо пройшла свої критерії на відкладеній вибірці):
  * classify — гіпотеза офіційної категорії справи за описом обставин (у відповіді AI-аналітика, з імовірністю);
  * search   — семантичний рівень L4 пошуку: схожість вектора запиту й векторів рішень (впливає ЛИШЕ на порядок
               у межах рівнів доказовості; юридична перевірка L5 лишається правиловою й не змінюється мережею).

Чесні правила:
  * навчання — лише на рішеннях з офіційними метаданими ЄДРСР і повним текстом; синтетичні й приватні (owner_id)
    записи не використовуються; модель, у навчанні якої була синтетика, НІКОЛИ не вмикається;
  * поділ train / val / test — за справами (номер справи): рішення однієї справи не потрапляють у різні частини;
    однакові тексти прибираються до поділу (перевірка витоку записується у звіт);
  * порівняння з базовими методами на ТІЙ САМІЙ тестовій частині: найчастіший клас, TF-IDF-центроїди (класифікація),
    BM25 (пошук схожих рішень); парний бутстреп різниць;
  * критерії увімкнення зафіксовані в коді ДО навчання (CRITERIA, SEARCH_CRITERIA) і не підлаштовуються під результат;
  * «та сама офіційна категорія» — проксі релевантності для оцінки пошуку, а не юридична схожість справ;
  * категорія — гіпотеза, а не правова кваліфікація; мережа не визначає результат справи й не оцінює доказів.
"""
from __future__ import annotations

import hashlib
import json
import math
import operator
import random
import re
import time
import zlib
from array import array
from collections import Counter, defaultdict
from pathlib import Path

try:  # необов'язкове прискорення
    import numpy as _np  # type: ignore
except Exception:  # noqa: BLE001
    _np = None

from jurimetrics_ai.autonomous_engine.text import bucket, content_stems

from .refs import REF_BARE, REF_RE

VERSION = 'jmn-23.1.2'
KIND = 'jm-neural23'
DIR_NAME = 'jm_neural23'
BUCKETS = 1 << 17           # 131 072 кошики хешування
DIM = 48                    # вимірність вкладень / вектора документа
MAX_CHARS = 120_000
MAX_STEMS = 2500
MIN_STEMS = 40              # коротші тексти (порожні / пошкоджені) не використовуються
SEED = 23

# Критерії увімкнення — зафіксовано ДО навчання (не підлаштовуються під результат).
CRITERIA = {
    'min_classes': 5,           # щонайменше 5 офіційних категорій
    'min_per_class': 20,        # у кожній — щонайменше 20 рішень (менші категорії не беруть участі)
    'min_docs': 500,            # щонайменше 500 рішень разом
    'min_test_docs': 100,       # щонайменше 100 рішень у відкладеній тестовій частині
    'min_macro_f1': 0.60,       # macro-F1 на тесті
    'max_ece': 0.15,            # калібрування імовірностей (очікувана похибка калібрування)
    'noninferiority_margin': 0.02,  # нижня межа 95 % ДІ різниці точності з TF-IDF ≥ −0,02
}
SEARCH_CRITERIA = {'min_queries': 50, 'noninferiority_margin': 0.02, 'k': 10}
TRAIN = {'lr': 1.0, 'lr_grid': (1.0, 0.3, 0.1), 'max_epochs': 60, 'patience': 5, 'max_per_class': 400, 'split': (0.70, 0.15, 0.15), 'bootstrap': 1000}
DISCLAIMER = ('Гіпотеза нейромережі JM-Neural (не правова кваліфікація): найближчі за змістом офіційні категорії справ ЄДРСР. '
              'Модель навчено на реальних рішеннях з офіційними категоріями; вона не визначає результат справи й не оцінює докази.')

# ───────────────────────────── маскування норм ─────────────────────────────
_CODES = re.compile(r'(?<![\w])(?:КУпАП|КпАП|КоАП|ККУ|КК|КПК|УПК|ЦК|ЦПК|ГК|ГПК|КАС|СК|КЗпП|ПК|ЗК|ЖК|МК|БК|КВК|КУзЕ|КУ|ВК)(?![\w])', re.U)
_CODE_NAMES = re.compile(
    r'(?:Кримінальн\w*|Цивільн\w*|Сімейн\w*|Господарськ\w*|Земельн\w*|Податков\w*|Житлов\w*|Митн\w*|Бюджетн\w*|Виборч\w*|'
    r'Водн\w*|Лісов\w*|Повітрян\w*)\s+(?:процесуальн\w*\s+|виконавч\w*\s+)?кодекс\w*(?:\s+України)?'
    r'|Кодекс\w*\s+(?:України\s+)?(?:про\s+адміністративн\w*\s+правопорушен\w*|адміністративного\s+судочинства|'
    r'законів\s+про\s+працю|торговельного\s+мореплавства|України\s+з\s+процедур\s+банкрутства|України)', re.I | re.U)
_NUMS = re.compile(r'\d+(?:[.,/\-]\d+)*')


def mask_text(text: str) -> str:
    """Прибрати з тексту все, з чого мітку (категорію) можна вивести без розуміння обставин: посилання на статті,
    назви й скорочення кодексів, номери. Решта тексту (обставини, мотивування) лишається."""
    t = (text or '')[:MAX_CHARS]
    t = REF_RE.sub(' ', t)
    t = REF_BARE.sub(' ', t)
    t = _CODE_NAMES.sub(' ', t)
    t = _CODES.sub(' ', t)
    return _NUMS.sub(' ', t)


def stems_of(text: str) -> list[str]:
    return content_stems(mask_text(text), keep_numbers=False)[:MAX_STEMS]


def features_from_stems(stems: list[str], buckets: int = BUCKETS) -> list[int]:
    f = [bucket('u:' + s, buckets) for s in stems]
    f += [bucket('b:' + a + '_' + b, buckets) for a, b in zip(stems, stems[1:])]
    return f


def features(text: str, buckets: int = BUCKETS) -> list[int]:
    return features_from_stems(stems_of(text), buckets)


# ───────────────────────────── модель ─────────────────────────────
class JMNeural:
    """Вкладення E[B×D] → середнє → W[K×D]+b → softmax. Дані — у ``array('d')``; numpy (якщо є) працює з тими самими
    буферами без копіювання, тож обидва шляхи обчислень змінюють одні й ті самі ваги."""

    def __init__(self, classes: list[str], *, dim: int = DIM, buckets: int = BUCKETS, seed: int = SEED,
                 use_numpy: bool | None = None):
        self.classes = list(classes)
        self.dim, self.buckets = int(dim), int(buckets)
        k = len(self.classes)
        rng = random.Random(seed)
        # E = 0: невикористані кошики лишаються нульовими (компактний файл); симетрію ламає випадковий W.
        self.E = array('d', bytes(8 * self.buckets * self.dim))
        s = 1.0 / math.sqrt(self.dim)
        self.W = array('d', (rng.uniform(-s, s) for _ in range(k * self.dim)))
        self.b = array('d', [0.0] * k)
        self.idf = array('d', [1.0]) * self.buckets     # IDF кошиків (рахується на НАВЧАЛЬНІЙ частині; set_idf)
        self.np = (_np is not None) if use_numpy is None else (bool(use_numpy) and _np is not None)
        self.temperature = 1.0        # калібрування (temperature scaling) після навчання; під час навчання = 1
        self._views()

    def set_idf(self, docs_feats) -> None:
        """IDF ознак за навчальними документами: idf = ln((1+N)/(1+df)) + 1. Невідомі ознаки отримують максимальний idf."""
        df = Counter()
        for f in docs_feats:
            df.update(set(f))
        n = len(docs_feats)
        top = math.log((1 + n) / 1) + 1.0
        self.idf = array('d', [top]) * self.buckets
        for f, c in df.items():
            self.idf[f] = math.log((1 + n) / (1 + c)) + 1.0

    def _weights(self, feats) -> dict:
        """Вага ознаки в документі: (1 + ln tf) · idf, L2-нормовано. Рідкісні змістовні слова важать більше за загальні
        («суд», «встановив»), а градієнт на ознаку не розчиняється в тисячах інших (як було в простому середньому)."""
        cnt = Counter(feats)
        idf = self.idf
        w = {f: (1.0 + math.log(c)) * idf[f] for f, c in cnt.items()}
        nrm = math.sqrt(sum(x * x for x in w.values())) or 1.0
        return {f: x / nrm for f, x in w.items()}

    def _views(self):
        if self.np:
            self._E = _np.frombuffer(self.E, dtype=_np.float64).reshape(self.buckets, self.dim)
            self._W = _np.frombuffer(self.W, dtype=_np.float64).reshape(len(self.classes), self.dim)
            self._b = _np.frombuffer(self.b, dtype=_np.float64)

    # ── прямий прохід ──
    def _forward(self, feats: list[int]):
        wts = self._weights(feats)
        d, k = self.dim, len(self.classes)
        if self.np:
            if wts:
                u = _np.fromiter(wts.keys(), dtype=_np.int64, count=len(wts))
                c = _np.fromiter(wts.values(), dtype=_np.float64, count=len(wts))
                h = (self._E[u] * c[:, None]).sum(0)
            else:
                h = _np.zeros(d)
            z = (self._W @ h + self._b) / self.temperature
            z = z - z.max()
            e = _np.exp(z)
            p = e / e.sum()
            return wts, len(wts), h, p
        E, W, b = self.E, self.W, self.b
        h = [0.0] * d
        for f, m in wts.items():
            seg = E[f * d:(f + 1) * d]
            h = [x + m * y for x, y in zip(h, seg)]
        t = self.temperature
        z = [(b[j] + sum(map(operator.mul, W[j * d:(j + 1) * d], h))) / t for j in range(k)]
        mz = max(z)
        e = [math.exp(v - mz) for v in z]
        se = sum(e)
        return wts, len(wts), h, [v / se for v in e]

    def hidden(self, feats: list[int]) -> list[float]:
        return [float(x) for x in self._forward(feats)[2]]

    def proba(self, feats: list[int]) -> list[float]:
        return [float(x) for x in self._forward(feats)[3]]

    # ── зворотне поширення ──
    def _grads(self, fw, y: int):
        """Аналітичні градієнти втрати −ln p_y: dz = p − onehot(y); dW = dz ⊗ h; db = dz; dh = Wᵀ dz;
        dE[f] = dh · w(f) (w — нормована вага TF-IDF ознаки в документі)."""
        _cnt, _n, h, p = fw
        d, k = self.dim, len(self.classes)
        if self.np:
            dz = p.copy()
            dz[y] -= 1.0
            dh = self._W.T @ dz
            return dz, dh
        dz = list(p)
        dz[y] -= 1.0
        W = self.W
        dh = [0.0] * d
        for j in range(k):
            g = dz[j]
            if g:
                seg = W[j * d:(j + 1) * d]
                dh = [a + g * w for a, w in zip(dh, seg)]
        return dz, dh

    def _apply(self, fw, dz, dh, lr: float):
        wts, n, h, _p = fw
        d, k = self.dim, len(self.classes)
        if self.np:
            self._W -= lr * _np.outer(dz, h)
            self._b -= lr * dz
            if n:
                u = _np.fromiter(wts.keys(), dtype=_np.int64, count=len(wts))
                c = _np.fromiter(wts.values(), dtype=_np.float64, count=len(wts))
                self._E[u] -= lr * c[:, None] * dh[None, :]
            return
        W, b, E = self.W, self.b, self.E
        for j in range(k):
            g = dz[j]
            if g:
                lg = lr * g
                W[j * d:(j + 1) * d] = array('d', [w - lg * x for w, x in zip(W[j * d:(j + 1) * d], h)])
                b[j] -= lg
        if n:
            one = [-lr * x for x in dh]
            for f, m in wts.items():
                sl = slice(f * d, (f + 1) * d)
                E[sl] = array('d', [e + m * o for e, o in zip(E[sl], one)])

    def step(self, feats: list[int], y: int, lr: float) -> float:
        fw = self._forward(feats)
        p = fw[3]
        loss = -math.log(max(1e-12, float(p[y])))
        dz, dh = self._grads(fw, y)
        self._apply(fw, dz, dh, lr)
        return loss

    def loss(self, feats: list[int], y: int) -> float:
        return -math.log(max(1e-12, float(self._forward(feats)[3][y])))

    # ── збереження ──
    def state_bytes(self) -> bytes:
        f = array('f', self.E)
        f.extend(array('f', self.W))
        f.extend(array('f', self.b))
        f.extend(array('f', self.idf))
        return zlib.compress(f.tobytes(), 6)

    @classmethod
    def from_state(cls, classes, data: bytes, *, dim: int, buckets: int, use_numpy: bool | None = None,
                   temperature: float = 1.0) -> 'JMNeural':
        m = cls.__new__(cls)
        m.classes, m.dim, m.buckets = list(classes), int(dim), int(buckets)
        k = len(m.classes)
        raw = array('f')
        raw.frombytes(zlib.decompress(data))
        ne, nw = m.buckets * m.dim, k * m.dim
        if len(raw) != ne + nw + k + m.buckets:
            raise ValueError('розмір ваг не відповідає метаданим моделі')
        m.E, m.W, m.b = array('d', raw[:ne]), array('d', raw[ne:ne + nw]), array('d', raw[ne + nw:ne + nw + k])
        m.idf = array('d', raw[ne + nw + k:])
        m.np = (_np is not None) if use_numpy is None else (bool(use_numpy) and _np is not None)
        m.temperature = float(temperature or 1.0)
        m._views()
        return m


def gradient_check(model: JMNeural, feats: list[int], y: int, *, eps: float = 1e-6, checks: int = 12, seed: int = 1) -> float:
    """Найбільша відносна розбіжність аналітичного й чисельного градієнта (для тестів; має бути < 1e-4)."""
    fw = model._forward(feats)
    dz, dh = model._grads(fw, y)
    wts, n, h, _ = fw
    d = model.dim
    rng = random.Random(seed)
    worst = 0.0
    cand = []
    for _ in range(checks):
        if rng.random() < 0.5 and wts:
            f = rng.choice(sorted(wts))
            j = rng.randrange(d)
            cand.append(('E', f * d + j, float(dh[j]) * wts[f]))
        else:
            r, j = rng.randrange(len(model.classes)), rng.randrange(d)
            cand.append(('W', r * d + j, float(dz[r]) * float(h[j])))
    for arr_name, idx, analytic in cand:
        arr = getattr(model, arr_name)
        old = arr[idx]
        arr[idx] = old + eps
        lp = model.loss(feats, y)
        arr[idx] = old - eps
        lm = model.loss(feats, y)
        arr[idx] = old
        num = (lp - lm) / (2 * eps)
        worst = max(worst, abs(num - analytic) / max(1e-8, abs(num) + abs(analytic)))
    return worst


# ───────────────────────────── дані ─────────────────────────────
def _norm_case(num: str | None, doc_id: str) -> str:
    s = re.sub(r'\s+', '', (num or '').lower())
    return s or ('doc:' + str(doc_id))


def _h(seed: int, value) -> int:
    return int.from_bytes(hashlib.blake2b(f'{seed}:{value}'.encode('utf-8'), digest_size=8).digest(), 'big')


def category_names(db, codes) -> dict:
    out = {}
    codes = [c for c in codes if c]
    for i in range(0, len(codes), 800):
        part = codes[i:i + 800]
        try:
            for r in db.rows(f'SELECT category_code, name FROM case_categories WHERE category_code IN ({",".join("?" * len(part))})', part):
                out[str(r['category_code'])] = r['name'] or ''
        except Exception:  # noqa: BLE001
            pass
        for r in db.rows(f"SELECT code, name FROM dictionaries WHERE kind='cause_categories' AND code IN ({','.join('?' * len(part))})", part):
            out.setdefault(str(r['code']), r['name'] or '')
    return out


def text_counts(db, *, allow_synthetic: bool = False) -> list[dict]:
    """Скільки рішень з повним текстом і офіційною категорією є в базі (по категоріях)."""
    levels = ('official_metadata',)  # strict verified training corpus
    fc = final_form_codes(db)
    known = [str(r['code']) for r in db.rows("SELECT code FROM dictionaries WHERE kind='judgment_forms'")]
    form_sql = (f" AND (judgment_code IS NULL OR judgment_code NOT IN ({','.join('?' * len(known))}) OR judgment_code IN "
                f"({','.join('?' * len(fc))}))" if known else '')
    rows = db.rows(f"SELECT category_code AS code, count(*) AS n FROM decisions WHERE has_text=1 AND category_code IS NOT NULL "
                   f"AND category_code != '' AND data_level IN ({','.join('?' * len(levels))}) AND owner_id IS NULL "
                   f"AND (text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t WHERE t.decision_id=decisions.id AND t.status='verified')) "
                   f"AND coalesce(reg_status,'active') != 'removed'{form_sql} GROUP BY 1 ORDER BY n DESC",
                   (*levels, *(known + fc if known else [])))
    names = category_names(db, [r['code'] for r in rows])
    return [{'code': str(r['code']), 'name': names.get(str(r['code']), ''), 'n': int(r['n'])} for r in rows]


def _load_texts(db, ids: list[int], stats=None) -> dict:
    """V24.1: лише офіційні повні тексти з підтвердженим походженням КОНКРЕТНОГО source_document (див. legal24.provenance).
    Раніше брався будь-який документ рішення (manual_upload / legacy_text / synthetic_text / застаріла версія)."""
    from jurimetrics_ai.juridata.core import verified_texts_db      # V25: моделі отримують дані лише через JuriData Core
    return verified_texts_db(db, ids, stats)


FINAL_FORMS = ('вирок', 'постанова', 'рішення')


def is_final_form(name: str | None) -> bool:
    """Документ по суті справи (вирок / постанова / рішення), а не процесуальна ухвала чи наказ."""
    n = (name or '').strip().lower()
    return any(n.startswith(f) for f in FINAL_FORMS)


def final_form_codes(db) -> list[str]:
    return [str(r['code']) for r in db.rows("SELECT code, name FROM dictionaries WHERE kind='judgment_forms'") if is_final_form(r['name'])]


def build_dataset(corpus, *, allow_synthetic: bool = False, min_per_class: int | None = None, max_per_class: int | None = None,
                  seed: int = SEED, progress=None, final_only: bool = True) -> dict:
    db = corpus.db
    min_per_class = int(min_per_class or CRITERIA['min_per_class'])
    max_per_class = int(max_per_class or TRAIN['max_per_class'])
    levels = ('official_metadata',)  # strict verified training corpus
    rows = db.rows(f"SELECT d.id, d.doc_id, d.cause_num, d.category_code, d.data_level, d.text_sha256, jf.name AS form "
                   f"FROM decisions d LEFT JOIN dictionaries jf ON jf.kind='judgment_forms' AND jf.code=d.judgment_code "
                   f"WHERE d.has_text=1 AND d.category_code IS NOT NULL AND d.category_code != '' "
                   f"AND d.data_level IN ({','.join('?' * len(levels))}) AND d.owner_id IS NULL "
                   f"AND (d.text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t "
                   f"WHERE t.decision_id=d.id AND t.status='verified')) "
                   f"AND coalesce(d.reg_status,'active') != 'removed'", levels)
    by_cls = defaultdict(list)
    procedural = 0
    for r in rows:
        if final_only and r['form'] and not is_final_form(r['form']):
            procedural += 1           # ухвали, накази тощо: процесуальні документи без опису обставин — не беруть участі
            continue
        by_cls[str(r['category_code'])].append(r)
    excluded_small = {c: len(v) for c, v in by_cls.items() if len(v) < min_per_class}
    picked = []
    for c, v in by_cls.items():
        if len(v) < min_per_class:
            continue
        v = sorted(v, key=lambda r: _h(seed, r['id']))[:max_per_class]
        picked += v
    prov = Counter()
    texts = _load_texts(db, [r['id'] for r in picked], prov)
    docs, seen, dup, short = [], set(), 0, 0
    for i, r in enumerate(sorted(picked, key=lambda r: r['id'])):
        t = texts.get(r['id'])
        if not t:
            short += 1
            continue
        st = stems_of(t)
        if len(st) < MIN_STEMS:
            short += 1
            continue
        fp = hashlib.sha256(' '.join(st).encode('utf-8')).hexdigest()
        if fp in seen:
            dup += 1
            continue
        seen.add(fp)
        docs.append({'id': r['id'], 'doc_id': r['doc_id'], 'group': _norm_case(r['cause_num'], r['doc_id']),
                     'label': str(r['category_code']), 'synthetic': r['data_level'] == 'synthetic', 'stems': st, 'fp': fp,
                     'sha': r['text_sha256']})
        if progress and i % 200 == 0:
            progress({'stage': 'тексти → ознаки', 'done': i, 'total': len(picked)})
    cnt = Counter(d['label'] for d in docs)
    classes = sorted(c for c, n in cnt.items() if n >= min_per_class)
    docs = [d for d in docs if d['label'] in classes]
    return {'docs': docs, 'classes': classes, 'counts': dict(Counter(d['label'] for d in docs)),
            'excluded_small_classes': excluded_small, 'duplicates_removed': dup, 'too_short_or_missing': short,
            'procedural_excluded': procedural, 'provenance': dict(prov),
            'synthetic_docs': sum(d['synthetic'] for d in docs), 'names': category_names(db, classes)}


def split_by_case(docs: list[dict], *, seed: int = SEED, fractions=TRAIN['split']) -> dict:
    """Поділ за справами (група = номер справи), стратифікований за категоріями: усі рішення однієї справи — в одній
    частині. Кожна група належить категорії більшості своїх рішень."""
    groups = defaultdict(list)
    for d in docs:
        groups[d['group']].append(d)
    by_cls = defaultdict(list)
    for g, ds in groups.items():
        lab = Counter(x['label'] for x in ds).most_common(1)[0][0]
        by_cls[lab].append(g)
    part_of = {}
    a, b, _c = fractions
    for lab, gs in by_cls.items():
        gs = sorted(gs, key=lambda g: _h(seed, g))
        total = sum(len(groups[g]) for g in gs)
        acc = 0
        for g in gs:
            frac = acc / total if total else 0
            part_of[g] = 'train' if frac < a else ('val' if frac < a + b else 'test')
            acc += len(groups[g])
        # гарантувати хоча б одну групу в test і val для кожної категорії, якщо груп достатньо
        if len(gs) >= 3:
            if not any(part_of[g] == 'test' for g in gs):
                part_of[gs[-1]] = 'test'
            if not any(part_of[g] == 'val' for g in gs):
                part_of[gs[-2]] = 'val'
    out = {'train': [], 'val': [], 'test': []}
    for d in docs:
        out[part_of[d['group']]].append(d)
    # перевірка витоку
    gsets = {k: {d['group'] for d in v} for k, v in out.items()}
    fsets = {k: {d['fp'] for d in v} for k, v in out.items()}
    leak = {'shared_cases': len((gsets['train'] & gsets['test']) | (gsets['train'] & gsets['val']) | (gsets['val'] & gsets['test'])),
            'identical_texts': len((fsets['train'] & fsets['test']) | (fsets['train'] & fsets['val']) | (fsets['val'] & fsets['test']))}
    out['leakage'] = leak
    return out


# ───────────────────────────── навчання ─────────────────────────────
def train_model(split: dict, classes: list[str], *, seed: int = SEED, lr: float | None = None, max_epochs: int | None = None,
                patience: int | None = None, dim: int = DIM, buckets: int = BUCKETS, use_numpy: bool | None = None,
                progress=None) -> tuple[JMNeural, dict]:
    lr0 = float(lr or TRAIN['lr'])
    max_epochs = int(max_epochs or TRAIN['max_epochs'])
    patience = int(patience or TRAIN['patience'])
    cidx = {c: i for i, c in enumerate(classes)}
    tr = [(features_from_stems(d['stems'], buckets), cidx[d['label']]) for d in split['train']]
    va = [(features_from_stems(d['stems'], buckets), cidx[d['label']]) for d in split['val']]
    model = JMNeural(classes, dim=dim, buckets=buckets, seed=seed, use_numpy=use_numpy)
    model.set_idf([f for f, _ in tr])
    rng = random.Random(seed)
    total_steps = max(1, max_epochs * len(tr))
    step_no = 0
    best = (float('inf'), -1, None)
    hist = []
    bad = 0
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        order = list(range(len(tr)))
        rng.shuffle(order)
        tl = 0.0
        for i in order:
            lr_t = lr0 * max(0.02, 1.0 - step_no / total_steps)
            tl += model.step(tr[i][0], tr[i][1], lr_t)
            step_no += 1
        vl = sum(model.loss(f, y) for f, y in va) / max(1, len(va))
        vacc = sum(1 for f, y in va if _argmax(model.proba(f)) == y) / max(1, len(va))
        hist.append({'epoch': ep, 'train_loss': round(tl / max(1, len(tr)), 4), 'val_loss': round(vl, 4), 'val_acc': round(vacc, 4)})
        if progress:
            progress({'stage': 'навчання', 'epoch': ep, 'max_epochs': max_epochs, **hist[-1]})
        if vl < best[0] - 1e-4:
            best = (vl, ep, (model.E[:], model.W[:], model.b[:]))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best[2] is not None:
        model.E, model.W, model.b = best[2]
        model._views()
    temp = calibrate_temperature(model, va)
    info = {'temperature': temp, 'epochs_run': len(hist), 'best_epoch': best[1], 'best_val_loss': round(best[0], 4), 'history': hist,
            'lr': lr0, 'dim': dim, 'buckets': buckets, 'numpy': model.np, 'seconds': round(time.perf_counter() - t0, 1),
            'n_train': len(tr), 'n_val': len(va)}
    return model, info


def calibrate_temperature(model: JMNeural, va: list) -> float:
    """Temperature scaling (Guo et al., 2017): одне число T, що мінімізує втрату на ВАЛІДАЦІЙНІЙ частині; не змінює
    прогнозованого класу (лише впевненість). Тестова частина в підборі не бере участі."""
    if not va:
        return 1.0
    hs = [(model._forward(f), y) for f, y in va]
    k = len(model.classes)

    def nll(t):
        tot = 0.0
        for fw, y in hs:
            h = fw[2]
            z = [(float(model.b[j]) + sum(float(model.W[j * model.dim + i]) * float(h[i]) for i in range(model.dim))) / t
                 for j in range(k)]
            mz = max(z)
            lse = mz + math.log(sum(math.exp(v - mz) for v in z))
            tot += lse - z[y]
        return tot / len(hs)
    model.temperature = 1.0
    grid = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0]
    best_t = min(grid, key=nll)
    model.temperature = best_t
    return best_t


def _argmax(xs) -> int:
    best, bi = None, 0
    for i, v in enumerate(xs):
        if best is None or v > best:
            best, bi = v, i
    return bi


# ───────────────────────────── оцінювання ─────────────────────────────
def _macro_f1(y_true, y_pred, k) -> tuple[float, list[dict]]:
    per = []
    for c in range(k):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per.append({'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f, 4), 'support': tp + fn})
    present = [x for x in per if x['support']]
    return (sum(x['f1'] for x in present) / len(present) if present else 0.0), per


def _ece(probs, y_true, bins: int = 10) -> float:
    tot = len(y_true)
    if not tot:
        return 0.0
    acc_b, conf_b, n_b = [0.0] * bins, [0.0] * bins, [0] * bins
    for p, y in zip(probs, y_true):
        j = _argmax(p)
        conf = float(p[j])
        bi = min(bins - 1, int(conf * bins))
        n_b[bi] += 1
        conf_b[bi] += conf
        acc_b[bi] += 1.0 if j == y else 0.0
    return sum(abs(acc_b[i] - conf_b[i]) for i in range(bins) if n_b[i]) / tot


def _tfidf_vec(stems: list[str], idf: dict) -> dict:
    tf = Counter(stems)
    v = {t: (1 + math.log(c)) * idf.get(t, 0.0) for t, c in tf.items() if t in idf}
    nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {t: x / nrm for t, x in v.items()}


def _idf(docs_stems: list[list[str]]) -> dict:
    df = Counter()
    for st in docs_stems:
        df.update(set(st))
    n = len(docs_stems)
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


def _bootstrap(n: int, B: int, seed: int):
    rng = random.Random(seed)
    for _ in range(B):
        yield [rng.randrange(n) for _ in range(n)]


def _ci(vals: list[float]) -> list[float]:
    s = sorted(vals)
    if not s:
        return [0.0, 0.0]
    return [round(s[int(0.025 * (len(s) - 1))], 4), round(s[int(0.975 * (len(s) - 1))], 4)]


def _confusion(y, pred, k) -> list[list[int]]:
    m = [[0] * k for _ in range(k)]
    for a, b in zip(y, pred):
        m[a][b] += 1
    return m


def evaluate(model: JMNeural, split: dict, classes: list[str], *, seed: int = SEED, B: int | None = None) -> dict:
    B = int(B or TRAIN['bootstrap'])
    cidx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    test = split['test']
    y = [cidx[d['label']] for d in test]
    _lat = []
    probs = []
    for d in test:                       # V24.1: фактична швидкість inference на кожному тестовому документі
        _t = time.perf_counter()
        probs.append(model.proba(features_from_stems(d['stems'], model.buckets)))
        _lat.append((time.perf_counter() - _t) * 1000)
    pred = [_argmax(p) for p in probs]
    top3 = [y_i in sorted(range(k), key=lambda j: -p[j])[:3] for y_i, p in zip(y, probs)]
    mf1, per = _macro_f1(y, pred, k)
    ll = sum(-math.log(max(1e-12, p[t])) for p, t in zip(probs, y)) / max(1, len(y))
    ece = _ece(probs, y)
    # базові методи на тій самій тестовій частині
    tr_labels = Counter(d['label'] for d in split['train'])
    maj = cidx[tr_labels.most_common(1)[0][0]]
    pred_maj = [maj] * len(y)
    idf = _idf([d['stems'] for d in split['train']])
    cent = defaultdict(lambda: defaultdict(float))
    for d in split['train']:
        for t, x in _tfidf_vec(d['stems'], idf).items():
            cent[cidx[d['label']]][t] += x
    for c, v in cent.items():
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in v:
            v[t] /= nrm
    pred_tf = []
    for d in test:
        q = _tfidf_vec(d['stems'], idf)
        sc = [sum(x * cent[c].get(t, 0.0) for t, x in q.items()) if c in cent else -1.0 for c in range(k)]
        pred_tf.append(_argmax(sc))
    corr = [1.0 if a == b else 0.0 for a, b in zip(y, pred)]
    corr_tf = [1.0 if a == b else 0.0 for a, b in zip(y, pred_tf)]
    corr_maj = [1.0 if a == b else 0.0 for a, b in zip(y, pred_maj)]
    accs, f1s, diffs = [], [], []
    for idx in _bootstrap(len(y), B, seed):
        accs.append(sum(corr[i] for i in idx) / len(idx))
        f1s.append(_macro_f1([y[i] for i in idx], [pred[i] for i in idx], k)[0])
        diffs.append(sum(corr[i] - corr_tf[i] for i in idx) / len(idx))
    n = max(1, len(y))
    return {
        'n_test': len(y), 'accuracy': round(sum(corr) / n, 4), 'accuracy_ci95': _ci(accs),
        'macro_f1': round(mf1, 4), 'macro_f1_ci95': _ci(f1s), 'top3_accuracy': round(sum(top3) / n, 4),
        'log_loss': round(ll, 4), 'ece': round(ece, 4),
        'per_class': {classes[i]: per[i] for i in range(k)},
        'macro_precision': round(sum(x['precision'] for x in per if x['support']) / max(1, sum(1 for x in per if x['support'])), 4),
        'macro_recall': round(sum(x['recall'] for x in per if x['support']) / max(1, sum(1 for x in per if x['support'])), 4),
        'confusion': {'labels': list(classes), 'matrix': _confusion(y, pred, k)},
        'latency_ms': {'mean': round(sum(_lat) / max(1, len(_lat)), 3), 'p95': round(sorted(_lat)[int(0.95 * (len(_lat) - 1))], 3) if _lat else None},
        'baselines': {'majority': {'accuracy': round(sum(corr_maj) / n, 4), 'class': classes[maj]},
                      'tfidf_centroid': {'accuracy': round(sum(corr_tf) / n, 4),
                                         'macro_f1': round(_macro_f1(y, pred_tf, k)[0], 4)}},
        'diff_vs_tfidf': {'accuracy': round((sum(corr) - sum(corr_tf)) / n, 4), 'ci95': _ci(diffs)},
        'bootstrap': B,
    }


def _bm25_index(docs_stems: list[list[str]], k1: float = 1.2, b: float = 0.75):
    post = defaultdict(list)
    lens = [len(s) for s in docs_stems]
    avg = sum(lens) / max(1, len(lens))
    for i, st in enumerate(docs_stems):
        for t, c in Counter(st).items():
            post[t].append((i, c))
    n = len(docs_stems)
    idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in post.items()}
    return post, idf, lens, avg, k1, b


def _bm25_rank(index, query_terms: list[str], limit: int):
    post, idf, lens, avg, k1, b = index
    sc = defaultdict(float)
    for t in set(query_terms):
        for i, c in post.get(t, ()):
            sc[i] += idf[t] * c * (k1 + 1) / (c + k1 * (1 - b + b * lens[i] / avg))
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])[:limit]]


def _unit(v) -> list[float]:
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def evaluate_search(model: JMNeural, split: dict, *, seed: int = SEED, max_queries: int = 300, max_pool: int = 4000,
                    B: int | None = None) -> dict:
    """Пошук схожих рішень: запит — рішення з тестової частини; пул — навчальна частина. Релевантне = та сама
    офіційна категорія (проксі). Порівняння P@k з BM25 на тих самих запитах (парний бутстреп)."""
    B = int(B or TRAIN['bootstrap'])
    k = SEARCH_CRITERIA['k']
    pool = sorted(split['train'], key=lambda d: _h(seed, d['id']))[:max_pool]
    queries = sorted(split['test'], key=lambda d: _h(seed + 1, d['id']))[:max_queries]
    if not pool or not queries:
        return {'n_queries': 0}
    pv = [_unit(model.hidden(features_from_stems(d['stems'], model.buckets))) for d in pool]
    idx = _bm25_index([d['stems'] for d in pool])
    idf_t = _idf([d['stems'] for d in pool])
    PV = _np.asarray(pv) if _np is not None else None
    pn, pb, rn, rb = [], [], [], []
    for q in queries:
        qv = _unit(model.hidden(features_from_stems(q['stems'], model.buckets)))
        if _np is not None:
            sims = (PV @ _np.asarray(qv)).tolist()
        else:
            sims = [sum(map(operator.mul, v, qv)) for v in pv]
        top = sorted(range(len(pool)), key=lambda i: -sims[i])[:k]
        pn.append(sum(1 for i in top if pool[i]['label'] == q['label']) / k)
        n_rel = sum(1 for d in pool if d['label'] == q['label']) or 1
        rn.append(sum(1 for i in top if pool[i]['label'] == q['label']) / min(k, n_rel))
        tf = Counter(q['stems'])
        terms = [t for t, _ in sorted(tf.items(), key=lambda x: -(1 + math.log(x[1])) * idf_t.get(x[0], 0.0))[:40]]
        topb = _bm25_rank(idx, terms, k)
        pb.append(sum(1 for i in topb if pool[i]['label'] == q['label']) / k)
        rb.append(sum(1 for i in topb if pool[i]['label'] == q['label']) / min(k, n_rel))
    n = len(queries)
    diffs = [sum(pn[i] - pb[i] for i in s) / n for s in _bootstrap(n, B, seed)]
    return {'n_queries': n, 'pool': len(pool), 'k': k, 'p_at_k_neural': round(sum(pn) / n, 4),
            'p_at_k_bm25': round(sum(pb) / n, 4),
            'r_at_k_neural': round(sum(rn) / n, 4), 'r_at_k_bm25': round(sum(rb) / n, 4),
            'r_at_k_definition': 'частка релевантних у топ-k від min(k, кількість релевантних у пулі)', 'diff': round((sum(pn) - sum(pb)) / n, 4), 'diff_ci95': _ci(diffs),
            'relevance': 'та сама офіційна категорія справи ЄДРСР (проксі, не юридична схожість)'}


def decide(ds: dict, split: dict, ev: dict, sev: dict) -> dict:
    """Застосувати зафіксовані критерії. Повертає, які здатності можна увімкнути, і причини відмови."""
    c = CRITERIA
    reasons = []
    data_reasons = []          # умови даних: без них не вмикається НІЧОГО (ні класифікація, ні пошук)
    if ds.get('synthetic_docs'):
        reasons.append(f'у навчальних даних є синтетичні записи ({ds["synthetic_docs"]}) — така модель не вмикається ніколи')
    if len(ds['classes']) < c['min_classes']:
        reasons.append(f'категорій з ≥ {c["min_per_class"]} рішеннями: {len(ds["classes"])} (потрібно ≥ {c["min_classes"]})')
    if len(ds['docs']) < c['min_docs']:
        reasons.append(f'рішень з придатним текстом: {len(ds["docs"])} (потрібно ≥ {c["min_docs"]})')
    if ev.get('n_test', 0) < c['min_test_docs']:
        reasons.append(f'рішень у тестовій частині: {ev.get("n_test", 0)} (потрібно ≥ {c["min_test_docs"]})')
    leak = split.get('leakage') or {}
    if leak.get('shared_cases') or leak.get('identical_texts'):
        reasons.append(f'виявлено витік між частинами: {leak}')
    data_reasons = list(reasons)
    if ev and ev.get('macro_f1', 0) < c['min_macro_f1']:
        reasons.append(f'macro-F1 на тесті {ev["macro_f1"]:.3f} < {c["min_macro_f1"]}')
    if ev and ev.get('ece', 1) > c['max_ece']:
        reasons.append(f'калібрування ECE {ev["ece"]:.3f} > {c["max_ece"]}')
    if ev and ev['accuracy_ci95'][0] <= ev['baselines']['majority']['accuracy']:
        reasons.append('точність статистично не перевищує «найчастіший клас»')
    if ev and ev['diff_vs_tfidf']['ci95'][0] < -c['noninferiority_margin']:
        reasons.append(f'гірша за TF-IDF-центроїди: нижня межа ДІ різниці {ev["diff_vs_tfidf"]["ci95"][0]:+.3f} < '
                       f'−{c["noninferiority_margin"]}')
    classify = not reasons
    s_reasons = list(data_reasons)
    # v23.1.1: пошук L4 має ВЛАСНИЙ критерій (не гірший за BM25 на тих самих запитах) і вмикається незалежно від
    # класифікації — це різні здатності; умови даних (без синтетики, без витоку, достатній обсяг) спільні.
    if sev.get('n_queries', 0) < SEARCH_CRITERIA['min_queries']:
        s_reasons.append(f'запитів для оцінки пошуку: {sev.get("n_queries", 0)} (потрібно ≥ {SEARCH_CRITERIA["min_queries"]})')
    elif sev['diff_ci95'][0] < -SEARCH_CRITERIA['noninferiority_margin']:
        s_reasons.append(f'пошук гірший за BM25: нижня межа ДІ різниці P@{sev["k"]} {sev["diff_ci95"][0]:+.3f}')
    return {'classify': classify, 'search': not s_reasons, 'reasons': reasons, 'search_reasons': s_reasons,
            'criteria': dict(CRITERIA), 'search_criteria': dict(SEARCH_CRITERIA)}


# ───────────────────────────── збереження й завантаження ─────────────────────────────
def models_root(profile_dir) -> Path:
    return Path(profile_dir) / 'models' / DIR_NAME


def write_dataset_manifest(model_dir, split: dict, db_path) -> dict:
    """V24.1: походження навчальної вибірки — doc_id ЄДРСР і SHA-256 тексту кожного документа в train / val / test."""
    man = {'db_path': str(db_path), 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'split_unit': 'справа (номер справи)',
           'leakage': split.get('leakage'), 'source_policy': 'official_fulltext_verified_v1'}
    for part in ('train', 'val', 'test'):
        man[part] = [{'doc_id': d.get('doc_id'), 'text_sha256': d.get('sha'), 'case': d.get('group'), 'label': d.get('label')}
                     for d in split.get(part, [])]
    p = Path(model_dir) / 'dataset_manifest.json'
    txt = json.dumps(man, ensure_ascii=False)
    p.write_text(txt, encoding='utf-8')
    return {'file': p.name, 'sha256': hashlib.sha256(txt.encode('utf-8')).hexdigest(),
            'counts': {k: len(man[k]) for k in ('train', 'val', 'test')}}


def save_model(profile_dir, model: JMNeural, meta: dict, *, activate: bool) -> dict:
    root = models_root(profile_dir)
    mid = time.strftime('jmn_%Y%m%d_%H%M%S')
    d = root / mid
    n = 1
    while d.exists():
        n += 1
        d = root / f'{mid}_{n}'
    d.mkdir(parents=True)
    data = model.state_bytes()
    (d / 'weights.bin').write_bytes(data)
    meta = dict(meta, model_id=d.name, version=VERSION, kind=KIND, classes=model.classes, dim=model.dim, buckets=model.buckets,
                weights_sha256=hashlib.sha256(data).hexdigest(), created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                status='active' if activate else 'rejected')
    mtxt = json.dumps(meta, ensure_ascii=False, indent=1)
    (d / 'meta.json').write_text(mtxt, encoding='utf-8')
    if activate:
        _write_active(root, {'model_id': d.name, 'meta_sha256': hashlib.sha256(mtxt.encode('utf-8')).hexdigest(),
                             'activated_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    _CACHE.clear()
    return meta


def _write_active(root: Path, obj: dict | None):
    p = root / 'active.json'
    if obj is None:
        if p.exists():
            p.unlink()
        return
    tmp = root / 'active.json.tmp'
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(p)


def disable(profile_dir) -> bool:
    root = models_root(profile_dir)
    had = (root / 'active.json').exists()
    _write_active(root, None)
    _CACHE.clear()
    return had


_CACHE: dict = {}


def _safe_child(root: Path, name: str) -> Path | None:
    if not re.fullmatch(r'[A-Za-z0-9_.\-]{1,80}', name or '') or '..' in name:
        return None
    return root / name


def verification_blocked(root: Path, model_id) -> str | None:
    """V26.2: режим verified-only. Якщо аудит вибірки моделі (verification.json поруч із теками моделей) показав, що її
    навчальна вибірка НЕ повністю підтверджена, модель не використовується для відповідей (лише для порівняння в
    дослідницьких скриптах з allow_unverified=True). Повертає пояснення або None."""
    try:
        v = json.loads((Path(root) / 'verification.json').read_text(encoding='utf-8')).get(str(model_id))
    except (OSError, ValueError):
        v = None
    if not v:
        # V27: у режимі verified-only потрібен ПОЗИТИВНИЙ запис перевірки (promote або аудит v26_models.py audit);
        # відсутність запису більше не означає «дозволено»
        return (f'режим verified-only: для моделі {model_id} немає запису перевірки навчальної вибірки (verification.json) — '
                'запустіть аудит (v26_models.py audit) або підвищення з перевірками; до того модель не використовується')
    if v.get('fully_verified') is False:
        n = v.get('not_confirmed_docs')
        return (f'режим verified-only: навчальна вибірка моделі {model_id} не повністю підтверджена аудитом'
                + (f' ({n} документів без підтвердження)' if n else '') + ' — модель збережено лише для порівняння')
    return None


def status(profile_dir, *, allow_unverified: bool = False) -> dict:
    """Стан моделі без завантаження ваг (швидко; для меню «Режими й модулі» і діагностики пошуку)."""
    if not profile_dir:
        return {'active': False, 'classify_active': False, 'search_active': False, 'note': 'профіль невідомий'}
    root = models_root(profile_dir)
    p = root / 'active.json'
    trained = sorted(x.name for x in root.iterdir() if x.is_dir()) if root.is_dir() else []
    if not p.is_file():
        return {'active': False, 'classify_active': False, 'search_active': False, 'trained_models': trained,
                'note': ('не навчено — запустіть TRAIN_NEURAL_V23_WINDOWS.bat' if not trained else
                         'навчені моделі не пройшли критерії увімкнення (див. звіт навчання) або модель вимкнено')}
    try:
        act = json.loads(p.read_text(encoding='utf-8'))
        d = _safe_child(root, str(act.get('model_id', '')))
        if d is None:
            raise ValueError('неприпустима назва моделі в active.json')
        mtxt = (d / 'meta.json').read_text(encoding='utf-8')
        if hashlib.sha256(mtxt.encode('utf-8')).hexdigest() != act.get('meta_sha256'):
            raise ValueError('meta.json змінено після увімкнення — модель не використовується')
        meta = json.loads(mtxt)
    except Exception as exc:  # noqa: BLE001
        return {'active': False, 'classify_active': False, 'search_active': False, 'trained_models': trained,
                'note': f'модель не використовується: {exc}'}
    caps = meta.get('capabilities') or {}
    ok = (meta.get('status') == 'active' and not meta.get('synthetic_data') and meta.get('source_policy') == 'official_fulltext_verified_v1' and not (meta.get('data') or {}).get('synthetic_docs'))
    blocked = None if allow_unverified else verification_blocked(root, meta.get('model_id'))
    if ok and blocked:
        return {'active': False, 'classify_active': False, 'search_active': False, 'model_id': meta.get('model_id'),
                'trained_models': trained, 'verified_only_blocked': True, 'note': blocked}
    ev = meta.get('evaluation') or {}
    return {'active': ok and bool(caps.get('classify') or caps.get('search')), 'classify_active': ok and bool(caps.get('classify')),
            'search_active': ok and bool(caps.get('search')), 'model_id': meta.get('model_id'), 'meta': meta,
            'trained_models': trained,
            'note': (f'{meta.get("model_id")}: {meta.get("data", {}).get("n_docs", "?")} реальних рішень, '
                     f'{len(meta.get("classes") or [])} категорій; точність на тесті {ev.get("accuracy", 0):.1%} '
                     f'(95 % ДІ {ev.get("accuracy_ci95", [0, 0])[0]:.1%}–{ev.get("accuracy_ci95", [0, 0])[1]:.1%}), '
                     f'macro-F1 {ev.get("macro_f1", 0):.3f}; пошук L4: '
                     + ('увімкнено' if caps.get('search') else 'не увімкнено (' + '; '.join(meta.get('search_reasons') or []) + ')'))}


def load_active(profile_dir, *, allow_unverified: bool = False) -> tuple[JMNeural | None, dict]:
    st = status(profile_dir, allow_unverified=allow_unverified)
    if not st.get('active'):
        return None, st
    meta = st['meta']
    d = models_root(profile_dir) / meta['model_id']
    key = (str(d), meta.get('weights_sha256'))
    if key in _CACHE:
        return _CACHE[key], st
    data = (d / 'weights.bin').read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.get('weights_sha256'):
        return None, dict(st, active=False, classify_active=False, search_active=False,
                          note='ваги моделі змінено або пошкоджено (SHA-256 не збігається) — модель не використовується')
    m = JMNeural.from_state(meta['classes'], data, dim=meta['dim'], buckets=meta['buckets'],
                            temperature=float(meta.get('temperature') or 1.0))
    _CACHE.clear()
    _CACHE[key] = m
    return m, st


# ───────────────────────────── використання ─────────────────────────────
def predict(profile_dir, text: str, *, top: int = 3, min_stems: int = 5, allow_unverified: bool = False) -> dict | None:
    model, st = load_active(profile_dir, allow_unverified=allow_unverified)
    if model is None or not st.get('classify_active'):
        return None          # класифікацію не ввімкнено критеріями (пошук L4 може працювати окремо)
    stems = stems_of(text)
    if len(stems) < min_stems:
        return {'status': 'опис закороткий для гіпотези нейромережі', 'candidates': []}
    p = model.proba(features_from_stems(stems, model.buckets))
    names = st['meta'].get('names') or {}
    order = sorted(range(len(p)), key=lambda j: -p[j])[:top]
    return {'model_id': st['model_id'], 'candidates': [{'category_code': model.classes[j], 'name': names.get(model.classes[j], ''),
                                                        'p': round(float(p[j]), 3)} for j in order],
            'evaluation': {k: st['meta'].get('evaluation', {}).get(k) for k in ('accuracy', 'accuracy_ci95', 'macro_f1', 'n_test')},
            'n_docs': st['meta'].get('data', {}).get('n_docs'), 'disclaimer': DISCLAIMER}


def _vec_bytes(v) -> bytes:
    return array('f', _unit(v)).tobytes()


def _vec_from(b: bytes) -> list[float]:
    a = array('f')
    a.frombytes(b)
    return list(a)


def index_embeddings(corpus, *, model: JMNeural | None = None, model_id: str | None = None, ids=None, allow_synthetic=False,
                     progress=None, batch: int = 200) -> dict:
    """Обчислити й зберегти вектори рішень з текстом (таблиця embeddings, model = ідентифікатор моделі)."""
    if model is None:
        model, st = load_active(corpus.profile_dir)
        if model is None:
            return {'indexed': 0, 'note': st.get('note')}
        model_id = st['model_id']
    db = corpus.db
    if ids is None:
        levels = ('official_metadata',)
        ids = [r['id'] for r in db.rows(f"SELECT d.id FROM decisions d WHERE d.has_text=1 AND d.data_level IN "
                                        f"({','.join('?' * len(levels))}) AND (d.text_level='official_text' OR EXISTS "
                                        f"(SELECT 1 FROM text_link_checks t WHERE t.decision_id=d.id AND t.status='verified')) "
                                        f"AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE "
                                        f"e.decision_id=d.id AND e.model=?)", (*levels, model_id))]
    # Validate explicit IDs in batches to avoid SQLite variable limits on large corpora.
    trusted_ids = []
    for offset in range(0, len(ids), 800):
        part = ids[offset:offset + 800]
        query = ("SELECT id FROM decisions WHERE data_level='official_metadata' AND has_text=1 "
                 "AND (text_level='official_text' OR EXISTS (SELECT 1 FROM text_link_checks t "
                 "WHERE t.decision_id=decisions.id AND t.status='verified')) "
                 f"AND id IN ({','.join('?' * len(part))})")
        trusted_ids.extend(int(r['id']) for r in db.rows(query, part))
    ids = trusted_ids
    done = 0
    for i in range(0, len(ids), batch):
        part = ids[i:i + batch]
        texts = _load_texts(db, part)
        rows = []
        for did in part:
            t = texts.get(did)
            if not t:
                continue
            f = features(t, model.buckets)
            if not f:
                continue
            rows.append((did, model_id, model.dim, _vec_bytes(model.hidden(f)), time.strftime('%Y-%m-%dT%H:%M:%S')))
        with db.write() as c:
            c.executemany('INSERT OR REPLACE INTO embeddings(decision_id, model, dim, vector, created_at) VALUES(?,?,?,?,?)', rows)
        done += len(rows)
        if progress:
            progress({'stage': 'вектори рішень', 'done': min(i + batch, len(ids)), 'total': len(ids)})
    return {'indexed': done, 'model_id': model_id}


def semantic_scores(corpus, query: str, ids, *, max_compute: int = 300) -> tuple[dict, str]:
    """L4: косинусна схожість вектора запиту з векторами рішень-кандидатів (0…1). Відсутні вектори обчислюються на
    льоту (до ``max_compute``) і зберігаються."""
    model, st = load_active(corpus.profile_dir)
    if model is None or not st.get('search_active'):
        return {}, 'етап пропущено: пошуковий режим нейромережі не увімкнено'
    stems = stems_of(query or '')
    if len(stems) < 3:
        return {}, 'етап пропущено: запит закороткий для семантичного порівняння'
    q = _unit(model.hidden(features_from_stems(stems, model.buckets)))
    if not any(q):
        return {}, 'етап пропущено: слова запиту невідомі моделі'
    ids = list(ids)
    db = corpus.db
    have = {}
    for i in range(0, len(ids), 800):
        part = ids[i:i + 800]
        for r in db.rows(f"SELECT decision_id, vector FROM embeddings WHERE model=? AND decision_id IN ({','.join('?' * len(part))})",
                         (st['model_id'], *part)):
            have[r['decision_id']] = _vec_from(r['vector'])
    missing = [i for i in ids if i not in have]
    computed = 0
    if missing:
        todo = missing[:max_compute]
        index_embeddings(corpus, model=model, model_id=st['model_id'], ids=todo)
        for i in range(0, len(todo), 800):
            part = todo[i:i + 800]
            for r in db.rows(f"SELECT decision_id, vector FROM embeddings WHERE model=? AND decision_id IN "
                             f"({','.join('?' * len(part))})", (st['model_id'], *part)):
                have[r['decision_id']] = _vec_from(r['vector'])
                computed += 1
    out = {did: round(max(0.0, sum(map(operator.mul, v, q))), 4) for did, v in have.items()}
    note = (f'нейромережа JM-Neural ({st["model_id"]}): семантична схожість обчислена для {len(out)} з {len(ids)} кандидатів'
            + (f' (вектори {computed} рішень обчислено зараз)' if computed else '')
            + (f'; {len(ids) - len(out)} без вектора (не враховано)' if len(out) < len(ids) else '')
            + '. Впливає лише на порядок у межах рівнів; юридична перевірка L5 — правилова.')
    return out, note


# ───────────────────────────── повний цикл ─────────────────────────────
def verify_training_set(corpus, split: dict, synthetic_docs: int = 0) -> dict:
    """V27: перевірка навчальної вибірки ПЕРЕД активацією (той самий предикат походження, що й у production-пошуку).
    Кожен документ train / val / test має зараз задовольняти provenance.where_clause, а SHA-256 його тексту — збігатися
    зі знятим під час навчання; між частинами не має бути спільних справ чи однакових текстів; синтетики — 0."""
    from jurimetrics_ai.legal24.provenance import where_clause
    db = corpus.db
    ids = [d['id'] for p in ('train', 'val', 'test') for d in split.get(p, [])]
    want = {d['id']: d.get('sha') for p in ('train', 'val', 'test') for d in split.get(p, [])}
    ok_ids = {}
    w = where_clause(db)
    for j in range(0, len(ids), 500):
        part = ids[j:j + 500]
        for r in db.rows(f"SELECT d.id, d.text_sha256 FROM decisions d JOIN source_documents s ON s.decision_id=d.id "
                         f"WHERE d.id IN ({','.join('?' * len(part))}) AND {w}", part):
            ok_ids[r['id']] = r['text_sha256']
    not_confirmed = [i for i in ids if i not in ok_ids]
    changed = [i for i in ids if i in ok_ids and want.get(i) and ok_ids[i] != want[i]]
    failed = []
    if not_confirmed or changed:
        failed.append('provenance')
    if split.get('leakage') != {'shared_cases': 0, 'identical_texts': 0}:
        failed.append('leakage')
    if synthetic_docs:
        failed.append('synthetic')
    if not ids:
        failed.append('empty')
    return {'fully_verified': not failed, 'failed_checks': failed, 'not_confirmed_docs': len(not_confirmed) + len(changed),
            'docs_checked': len(ids), 'source': 'neural23.train_and_maybe_activate (перевірка перед активацією)'}


def train_and_maybe_activate(corpus, *, allow_synthetic: bool = False, progress=None, use_numpy: bool | None = None,
                             max_per_class: int | None = None, max_epochs: int | None = None, B: int | None = None,
                             index: bool = True) -> dict:
    from jurimetrics_ai.legal24.synthetic_guard import forbid_synthetic
    forbid_synthetic(allow_synthetic, 'JM-Neural: навчання з allow_synthetic=True')
    t0 = time.perf_counter()
    ds = build_dataset(corpus, allow_synthetic=allow_synthetic, max_per_class=max_per_class, progress=progress)
    report = {'version': VERSION, 'data': {'n_docs': len(ds['docs']), 'classes': len(ds['classes']), 'counts': ds['counts'],
                                           'names': ds['names'], 'excluded_small_classes': ds['excluded_small_classes'],
                                           'duplicates_removed': ds['duplicates_removed'],
                                           'too_short_or_missing': ds['too_short_or_missing'],
                                           'procedural_excluded': ds.get('procedural_excluded', 0),
                                           'forms': 'лише документи по суті: вирок / постанова / рішення (ухвали — ні)',
                                           'synthetic_docs': ds['synthetic_docs'],
                                           'label_source': 'офіційна категорія справи ЄДРСР (category_code, відкриті дані ДСА)',
                                           'masking': 'посилання на статті, назви й скорочення кодексів, усі числа'}}
    if len(ds['classes']) < 2:
        report['decision'] = {'classify': False, 'search': False, 'reasons': [
            f'замало даних для навчання: категорій з ≥ {CRITERIA["min_per_class"]} рішеннями з текстом — {len(ds["classes"])}. '
            f'Завантажте повні тексти (TRAIN_NEURAL_V23_WINDOWS.bat → fetch).'], 'search_reasons': []}
        report['trained'] = False
        return report
    split = split_by_case(ds['docs'])
    report['split'] = {k: len(split[k]) for k in ('train', 'val', 'test')}
    report['split']['leakage'] = split['leakage']
    # вибір кроку навчання за втратою на ВАЛІДАЦІЙНІЙ частині (тестова в підборі не бере участі)
    best = None
    for lr in TRAIN['lr_grid']:
        m_, ti = train_model(split, ds['classes'], lr=lr, use_numpy=use_numpy, max_epochs=max_epochs, progress=progress)
        if best is None or ti['best_val_loss'] < best[1]['best_val_loss']:
            best = (m_, ti)
    model, tinfo = best
    tinfo['lr_grid'] = list(TRAIN['lr_grid'])
    report['training'] = tinfo
    if progress:
        progress({'stage': 'оцінювання на відкладеній вибірці'})
    ev = evaluate(model, split, ds['classes'], B=B)
    sev = evaluate_search(model, split, B=B)
    dec = decide(ds, split, ev, sev)
    report.update({'evaluation': ev, 'search_evaluation': sev, 'decision': dec, 'trained': True})
    meta = {'data': report['data'], 'split': report['split'], 'training': {k: v for k, v in tinfo.items() if k != 'history'},
            'history': tinfo['history'], 'evaluation': ev, 'search_evaluation': sev,
            'capabilities': {'classify': dec['classify'], 'search': dec['search']}, 'reasons': dec['reasons'],
            'search_reasons': dec['search_reasons'], 'source_policy': 'official_fulltext_verified_v1', 'synthetic_data': bool(ds['synthetic_docs']), 'names': ds['names'],
            'temperature': tinfo.get('temperature', 1.0),
            'db_path': str(corpus.db.path)}
    activate = (dec['classify'] or dec['search']) and not ds['synthetic_docs']
    ver = verify_training_set(corpus, split, ds['synthetic_docs'])
    report['training_set_verification'] = ver
    if activate and not ver['fully_verified']:
        activate = False
        dec['reasons'] = list(dec.get('reasons') or []) + [
            f'навчальна вибірка не пройшла перевірку походження перед активацією: {ver["failed_checks"]} '
            f'({ver["not_confirmed_docs"]} документів без підтвердження)']
    saved = save_model(corpus.profile_dir, model, meta, activate=activate)
    from jurimetrics_ai.legal24.model_registry import record_verification
    record_verification(corpus.profile_dir, 'neural', saved['model_id'], ver)
    _CACHE.clear()
    report['model_id'] = saved['model_id']
    report['activated'] = activate
    report['dataset_manifest'] = write_dataset_manifest(models_root(corpus.profile_dir) / saved['model_id'], split, corpus.db.path)
    if not index:
        report['index'] = {'skipped': 'індекс векторів не перебудовано (запис у базу корпусу вимкнено для цього запуску)'}
    elif activate and dec['search']:  # noqa: SIM102
        report['index'] = index_embeddings(corpus, model=model, model_id=saved['model_id'], progress=progress)
    report['seconds'] = round(time.perf_counter() - t0, 1)
    return report


def report_markdown(rep: dict) -> str:
    d = rep.get('data', {})
    out = ['# JM-Neural — звіт навчання', '', f'Версія: {rep.get("version")}; модель: {rep.get("model_id", "—")}', '',
           '## Дані', f'- Рішень з придатним повним текстом: {d.get("n_docs", 0)}; категорій: {d.get("classes", 0)}',
           f'- Джерело міток: {d.get("label_source")}', f'- Маскування: {d.get("masking")}',
           f'- Прибрано дублікатів: {d.get("duplicates_removed", 0)}; без тексту / закороткі: {d.get("too_short_or_missing", 0)}; '
           f'процесуальних документів (ухвали тощо) не взято: {d.get("procedural_excluded", 0)}',
           f'- Синтетичних записів у навчанні: {d.get("synthetic_docs", 0)}', '']
    names = d.get('names') or {}
    if d.get('counts'):
        out.append('| Категорія ЄДРСР | Рішень |')
        out.append('|---|---|')
        for c, n in sorted(d['counts'].items(), key=lambda x: -x[1]):
            out.append(f'| {c} {names.get(c, "")} | {n} |')
        out.append('')
    if rep.get('split'):
        s = rep['split']
        out += ['## Поділ (за справами)', f'- train {s["train"]} / val {s["val"]} / test {s["test"]}; витік: {s["leakage"]}', '']
    if rep.get('training'):
        t = rep['training']
        out += ['## Навчання', f'- епох: {t["epochs_run"]} (найкраща {t["best_epoch"]}), крок {t["lr"]}, D={t["dim"]}, '
                f'кошиків {t["buckets"]}, numpy: {t["numpy"]}, калібрування T={t.get("temperature", 1.0)}, час {t["seconds"]} с', '']
    ev = rep.get('evaluation')
    if ev:
        out += ['## Класифікація на відкладеній тестовій вибірці',
                f'- Точність: **{ev["accuracy"]:.1%}** (95 % ДІ {ev["accuracy_ci95"][0]:.1%}–{ev["accuracy_ci95"][1]:.1%}), '
                f'n = {ev["n_test"]}',
                f'- macro-F1: {ev["macro_f1"]:.3f} (ДІ {ev["macro_f1_ci95"][0]:.3f}–{ev["macro_f1_ci95"][1]:.3f}); top-3: '
                f'{ev["top3_accuracy"]:.1%}; ECE {ev["ece"]:.3f}; log loss {ev["log_loss"]:.3f}',
                f'- Базові: найчастіший клас {ev["baselines"]["majority"]["accuracy"]:.1%}; TF-IDF-центроїди '
                f'{ev["baselines"]["tfidf_centroid"]["accuracy"]:.1%} (macro-F1 {ev["baselines"]["tfidf_centroid"]["macro_f1"]:.3f})',
                f'- Різниця з TF-IDF: {ev["diff_vs_tfidf"]["accuracy"]:+.1%} (95 % ДІ {ev["diff_vs_tfidf"]["ci95"][0]:+.1%}…'
                f'{ev["diff_vs_tfidf"]["ci95"][1]:+.1%})', '']
    sev = rep.get('search_evaluation') or {}
    if sev.get('n_queries'):
        out += ['## Пошук схожих рішень (проксі: та сама категорія)',
                f'- P@{sev["k"]}: нейромережа {sev["p_at_k_neural"]:.3f}, BM25 {sev["p_at_k_bm25"]:.3f}; різниця '
                f'{sev["diff"]:+.3f} (95 % ДІ {sev["diff_ci95"][0]:+.3f}…{sev["diff_ci95"][1]:+.3f}); запитів {sev["n_queries"]}, '
                f'пул {sev["pool"]}', '']
    dec = rep.get('decision') or {}
    out += ['## Рішення', f'- Класифікація (гіпотези категорій в AI-аналітику): **{"УВІМКНЕНО" if dec.get("classify") else "не увімкнено"}**',
            f'- Семантичний пошук L4: **{"УВІМКНЕНО" if dec.get("search") else "не увімкнено"}**']
    for r in dec.get('reasons') or []:
        out.append(f'  - причина: {r}')
    for r in dec.get('search_reasons') or []:
        out.append(f'  - пошук: {r}')
    out += ['', 'Обмеження: категорія — гіпотеза, не правова кваліфікація; оцінка пошуку за «тією самою категорією» — проксі, '
            'а не експертна релевантність; мережа не визначає результат справи й не оцінює докази.']
    return '\n'.join(out) + '\n'
