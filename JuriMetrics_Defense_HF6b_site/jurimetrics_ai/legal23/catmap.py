"""JuriMetrics 23.0 — універсальне зіставлення категорій справ ЄДРСР зі статтями законів.

Офіційні метадані ЄДРСР не містять статті закону, лише category_code з довідника cause_categories.csv. Щоб рішення без
повного тексту можна було відібрати за БУДЬ-ЯКОЮ статтею (а не лише за кількома вбудованими), назва кожної категорії
порівнюється з назвами статей імпортованої нормативної бази:

  схожість = |основи(назва категорії) ∩ основи(назва статті)| / |основи(назва статті)| (покриття назви статті),
  з вимогою покриття назви категорії ≥ 0,5 (щоб коротка назва статті не «підходила» до довгої категорії випадково);
  кандидат приймається, якщо схожість ≥ 0,75 і він кращий за наступний щонайменше на 0,1 (інакше — неоднозначно, не
  записується). Явні посилання «ст. 130» у назві категорії розпізнаються парсером посилань.

Кожне зіставлення має метод і оцінку; користувач може його підтвердити або відхилити (norm_category_map.confirmed).
"""
from __future__ import annotations

from jurimetrics_ai.autonomous_engine.text import content_stems

from .lawbase import CODE_ABBREVIATIONS
from .refs import ReferenceParser

KIND_ACTS = {'admin_offence': ['8073-10'], 'criminal': ['2341-14'],
             'civil': ['435-15', '2947-14', '322-08', '5464-10', '2768-14'], 'commercial': ['435-15', '436-15', '2597-19'],
             'administrative': ['2755-17', '4495-17', '2747-15', '2768-14', '5403-17']}
STOP = set(content_stems('справи про щодо інші інших спори спорів з приводу пов\'язані за участю у тому числі'))


def _stems(s: str) -> set:
    return {x for x in content_stems(s or '') if x not in STOP}


def build(db, *, min_score: float = 0.75, margin: float = 0.1) -> dict:
    cats = db.rows("SELECT code, name FROM dictionaries WHERE kind='cause_categories'")
    if not cats:
        return {'categories': 0, 'mapped': 0, 'ambiguous': 0, 'note': 'довідник cause_categories ще не імпортовано'}
    arts = db.rows("SELECT a.article, a.title, l.nreg FROM legal_articles a JOIN legal_acts l ON l.id=a.act_id "
                   "WHERE l.has_text=1 AND a.title IS NOT NULL AND a.title != '' AND a.title NOT LIKE '{%'")
    if not arts:
        return {'categories': len(cats), 'mapped': 0, 'ambiguous': 0, 'note': 'нормативну базу не завантажено'}
    index: dict[str, list[tuple[str, str, set]]] = {}
    for a in arts:
        st = _stems(a['title'])
        if len(st) < 1:
            continue
        for s in st:
            index.setdefault(s, []).append((a['nreg'], a['article'], st))
    parser = ReferenceParser.from_db(db)
    # вид судочинства категорії — за рішеннями з цією категорією (переважний модуль), щоб не зіставляти з чужим кодексом
    kind_of = {r['category_code']: r['category'] for r in db.rows(
        "SELECT category_code, category, max(n) FROM (SELECT category_code, category, count(*) n FROM decisions "
        "WHERE category_code IS NOT NULL AND category IS NOT NULL GROUP BY 1, 2) GROUP BY 1")}
    from .lawbase import now
    mapped = ambiguous = explicit = 0
    with db.write() as c:
        c.execute("DELETE FROM norm_category_map WHERE method IN ('title_similarity','explicit_reference') AND confirmed=0")
        for cat in cats:
            name = cat['name'] or ''
            allowed = KIND_ACTS.get(kind_of.get(cat['code'], ''), None)
            refs = [r for r in parser.parse(name) if r.act_key]
            if refs:
                for r in refs:
                    if allowed and r.act_key not in allowed:
                        continue
                    _put(c, r.act_key, r.article, cat, 'explicit_reference', 1.0, f'у назві категорії є посилання «{r.raw}»', now())
                    explicit += 1
                continue
            cst = _stems(name)
            if not cst:
                continue
            scores: dict[tuple, float] = {}
            for s in cst:
                for nreg, art, ast in index.get(s, []):
                    if allowed and nreg not in allowed:
                        continue
                    k = (nreg, art)
                    if k in scores:
                        continue
                    inter = len(cst & ast)
                    cover_art, cover_cat = inter / len(ast), inter / len(cst)
                    if cover_cat >= 0.5:
                        scores[k] = round(0.7 * cover_art + 0.3 * cover_cat, 4)
            if not scores:
                continue
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            (best, sc) = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            if sc < min_score:
                continue
            if sc - second < margin:
                ambiguous += 1
                continue
            _put(c, best[0], best[1], cat, 'title_similarity', sc,
                 f'назва категорії збігається з назвою статті (оцінка {sc:.2f}, наступна {second:.2f})', now())
            mapped += 1
        db.audit('catmap_build', details={'categories': len(cats), 'mapped': mapped, 'explicit': explicit, 'ambiguous': ambiguous}, c=c)
    return {'categories': len(cats), 'mapped': mapped, 'explicit': explicit, 'ambiguous': ambiguous,
            'note': 'зіставлення — автоматичні; рішення лише з метаданими, відібрані через них, є ПОТЕНЦІЙНО релевантними'}


def _put(c, nreg, article, cat, method, score, note, ts):
    code = CODE_ABBREVIATIONS.get(nreg, (nreg,))[0]
    c.execute('INSERT INTO norm_category_map(norm_code, article, category_code, category_name, method, confirmed, created_at, note) '
              'VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(norm_code, article, category_code) DO UPDATE SET method=excluded.method, '
              'note=excluded.note WHERE norm_category_map.confirmed=0',
              (code, article, cat['code'], cat['name'], method, 0, ts, f'{note}; score={score}'))
