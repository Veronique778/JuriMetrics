"""JuriMetrics 23.0 — гіпотези правової кваліфікації за описом обставин.

Метод (прозорий і відтворюваний, не велика мовна модель):
  0. v23.1: словник типових життєвих ситуацій (situations.py) — «як кажуть люди» → конкретні статті (найсильніші гіпотези);
  1. побутові слова опису доповнюються нормативними термінами (LEXICON — словник «як кажуть люди → як пише закон»;
     він не прив'язаний до окремих статей);
  2. BM25 по назвах і диспозиціях статей ІМПОРТОВАНОЇ нормативної бази (будь-які акти, що є в базі);
  3. ранжування за покриттям основ слів опису назвою/диспозицією статті;
  4. для кожної гіпотези — збіглі терміни (пояснення) й позначка «гіпотеза для дослідження, не висновок».
Кваліфікація може бути лише гіпотезою: без перевірки дослідником вона не використовується як фільтр «MUST».
"""
from __future__ import annotations

import re

from jurimetrics_ai.autonomous_engine.text import content_stems

# побутове слово (основа або регулярний вираз) → нормативні терміни
LEXICON: list[tuple[str, str]] = [
    (r"гроші|грошим|грошей|кошт", "майно кошти грошові"),
    (r"вкра|крад|поцупи|стягну[вл]\w*(?!\s+(?:з\s+(?:відповідача|боржника|позивача)|аліменти|кошти|заборгован|збитк|шкод))|\bвикра(?:в|ла|ли|ден)|(?:непомітно|нишком|потайки)\s+(?:взяв|взяла|взяли|забра\w+)", "викрадення таємне крадіжка майно"),
    (r"обман|ошука|обдури|шахра", "обман зловживання довірою шахрайство"),
    (r"заволоді", "заволодіння майно"),
    (r"відібра|пограбува|вирва", "відкрите викрадення грабіж"),
    (r"напа[вд]|нападни", "напад насильство розбій"),
    (r"поби|удари|бійк|травм|покалічи|синц", "тілесне ушкодження насильство"),
    (r"тяжк\w*\s+травм|тяжк\w*\s+ушкодж", "тяжке тілесне ушкодження"),
    (r"вби[вл]|смерт|загину", "смерть вбивство"),
    (r"збив|наїха|наїзд|зіткн|аварі|дтп", "дорожньо-транспортна пригода порушення правил безпеки дорожнього руху транспортні засоби"),
    (r"водій|водія|за кермом|керував", "керування транспортними засобами особи які керують"),
    (r"пішох", "пішоходи"),
    (r"п['’ʼ]?ян|алкогол|нетверез|випи", "сп'яніння алкогольного"),
    (r"продут|драгер|огляд", "огляд на стан сп'яніння"),
    (r"наркот|канабі|марихуан|амфетамін", "наркотичні засоби психотропні речовини"),
    (r"хабар|відкат|неправомірн\w+\s+вигод", "неправомірна вигода"),
    (r"борг|позич|позику|позики|розписк|не поверну", "позика позичальник повернути зобов'язання заборгованість"),
    (r"поставк|постачальн|не постави|недопостав", "договір поставки постачальник покупець"),
    (r"оренд|найм", "найм оренда"),
    (r"зарплат|заробітн|не виплат", "заробітна плата оплата праці"),
    (r"звільни|звільнен", "розірвання трудового договору звільнення"),
    (r"аліме", "аліменти утримання дитини"),
    (r"розлуч", "розірвання шлюбу"),
    (r"спадщ|заповіт", "спадкування спадщина"),
    (r"квартир|будин|житл", "житло житлове приміщення"),
    (r"земл|ділянк", "земельна ділянка"),
    (r"податк|податков", "податкове зобов'язання податок"),
    (r"мит[оа]|розмитн|контрабанд", "митні правила"),
    (r"погрож", "погроза"),
    (r"домашн\w+\s+насильств|б['’ʼ]?є\s+дружин|б['’ʼ]?є\s+чолов", "домашнє насильство"),
    (r"шкод|збитк", "шкода відшкодування збитки"),
    (r"неустой|пен[яі]|штраф\w*\s+за\s+договор", "неустойка пеня"),
    (r"мобілізац|повістк|ухиля\w+\s+від\s+служб|ТЦК", "військовий обов'язок мобілізація"),
]
# Самі лише згадки учасників та побутового руху речі не обґрунтовують конкретну норму.
_GENERIC_MATCHES = frozenset(content_stems(
    "чоловік жінка особа власник власниця йому вона він передала повернув взяв"))
_LEX = [(re.compile(rx, re.I | re.U), terms) for rx, terms in LEXICON]
DISCLAIMER = ('Кваліфікація — гіпотеза для дослідження, отримана зіставленням термінів опису з назвами й диспозиціями статей '
              'нормативної бази. Вона не є юридичним висновком і потребує перевірки дослідником.')


def expand_query(text: str) -> list[str]:
    out = []
    for rx, terms in _LEX:
        if rx.search(text or ''):
            out += content_stems(terms)
    # Вигаданий привід має стосуватися передачі майна й наміру його привласнити.
    if (re.search(r"\b(?:вигада|придума)\w*\s+(?:\w+\s+){0,2}(?:історі|привід|причин)|під вигаданим приводом", text, re.I)
            and re.search(r"\b(?:переда|відда)\w*", text, re.I)
            and re.search(r"щоб\s+(?:забрати|залишити|привласнити|заволодіти)", text, re.I)):
        out += content_stems("шахрайство заволодіння чужим майном шляхом обману")
    return list(dict.fromkeys(out))


def neural_candidates(db, profile_dir, text: str, *, min_p: float = 0.3, limit: int = 3) -> list[dict]:
    """v23.1: гіпотези від нейромережі JM-Neural — офіційна категорія справи ЄДРСР → статті через зіставлення
    «категорія ↔ стаття» (norm_category_map). Лише якщо модель увімкнено критеріями на реальних даних."""
    if not profile_dir:
        return []
    try:
        from .lawbase import ABBR_TO_NREG, find_article
        from .neural23 import predict
        pr = predict(profile_dir, text, top=3)
    except Exception:  # noqa: BLE001 — модель недоступна → без нейромережевих гіпотез
        return []
    out = []
    for c in (pr or {}).get('candidates') or []:
        if c['p'] < min_p:
            continue
        rows = db.rows('SELECT norm_code, article FROM norm_category_map WHERE category_code=? AND confirmed >= 0 '
                       'ORDER BY confirmed DESC, method LIMIT 3', (c['category_code'],))
        for r in rows:
            nreg = ABBR_TO_NREG.get(r['norm_code'])
            a = find_article(db, nreg, r['article']) if nreg else None
            if not a or not a.get('title') or a['title'].lstrip().startswith('{'):
                continue
            out.append({'nreg': nreg, 'act': r['norm_code'], 'act_short': r['norm_code'], 'article': r['article'], 'title': a['title'],
                        'score': round(2.0 + c['p'], 3), 'coverage': 1.0, 'matched': [], 'neural_p': c['p'],
                        'basis': f'нейромережа JM-Neural: найближча офіційна категорія ЄДРСР «{c["name"] or c["category_code"]}» '
                                 f'(імовірність {c["p"]:.0%})'})
            if len(out) >= limit:
                return out
    return out


def factlaw_candidates(db, profile_dir, text: str, *, min_p: float = 0.15, limit: int = 4) -> tuple[list[dict], dict | None]:
    """v23.2: гіпотези від JM-FactLaw — мережі, навченої на парах «обставини з реального вироку / постанови → стаття»."""
    if not profile_dir:
        return [], None
    try:
        from .factlaw import predict
        from .lawbase import find_article
        from .situations import ACT_NREG, _ACT_PRETTY
        pr = predict(profile_dir, text, top=6)
    except Exception:  # noqa: BLE001 — модель недоступна
        return [], None
    out = []
    for c in (pr or {}).get('candidates') or []:
        if c['p'] < min_p or len(out) >= limit:
            continue
        nreg = ACT_NREG.get(c['code'])
        a = find_article(db, nreg, c['article']) if nreg else None
        if not a or not a.get('title') or a['title'].lstrip().startswith('{'):
            continue
        out.append({'nreg': nreg, 'act': _ACT_PRETTY.get(c['code'], c['code']), 'act_short': c['code'], 'article': c['article'],
                    'title': a['title'], 'score': round(2.5 + c['p'], 3), 'coverage': 1.0, 'matched': [], 'factlaw_p': c['p'],
                    'situation': 'JM-FactLaw' if c['p'] >= 0.6 else '',
                    'why': f'нейромережа JM-FactLaw: так суди кваліфікували подібні обставини в реальних вироках / постановах '
                           f'(імовірність {c["p"]:.0%})',
                    'basis': f'нейромережа JM-FactLaw (імовірність {c["p"]:.0%})'})
    return out, pr


WEAK_TAIL_COVERAGE = 0.5


def hypotheses(db, text: str, *, acts: list[str] | None = None, limit: int = 5, profile_dir=None) -> dict:
    """Гіпотези норм для опису. Якщо в описі прямо названо норму — вона повертається першою з позначкою «названо в описі»."""
    from .lawbase import coverage, search_articles
    from .refs import ReferenceParser
    named = []
    for r in ReferenceParser.from_db(db).parse(text):
        if r.act_key:
            named.append({'nreg': r.act_key, 'article': r.article, 'part': r.part, 'label': r.label, 'basis': 'названо в описі'})
    cov = coverage(db)
    if not cov['articles']:
        return {'named': named, 'candidates': [], 'status': 'Нормативну базу не завантажено — гіпотези кваліфікації недоступні. '
                                                             'Імпортуйте її на сторінці «Нормативна база».', 'disclaimer': DISCLAIMER}
    substantive = acts or [n for n in ('2341-14', '8073-10', '435-15', '2947-14', '322-08', '2768-14', '2755-17', '4495-17')]
    # v23.1: спершу — словник типових життєвих ситуацій («вкрав телефон» → ст. 185 КК), потім — збіг термінів із базою
    from .situations import candidates as situation_candidates
    # v23.1.3: спершу — склад правопорушення (хто, що, щодо кого, як, вина); статті словника, що йому суперечать, відкидаються
    from . import frames as _fr
    frame = None if acts else _fr.analyze(text)
    fcands = _fr.candidates(db, frame)
    scands = [sc for sc in ([] if acts else situation_candidates(db, text, limit=limit))
              if not (frame and frame.victim != 'human' and (sc['nreg'], sc['article']) in _fr.HUMAN_VICTIM_ONLY)]
    # потерпілий — тварина чи майно: склад визначає статті, словник лише доповнює; потерпілий — людина: спеціальні
    # ситуації словника (домашнє насильство, ДТП, розбій…) точніші за загальний склад, тож вони йдуть першими
    ordered = (scands + fcands) if (frame and frame.victim == 'human' and frame.action == 'harm' and scands) else (fcands + scands)
    cands, seen = [], set()
    for c in ordered:
        if (c['nreg'], c['article']) not in seen:
            cands.append(c)
            seen.add((c['nreg'], c['article']))
    cands = cands[:limit]
    sit_found = bool(cands)
    for nc in ([] if acts else neural_candidates(db, profile_dir, text)):
        if frame and frame.victim != 'human' and (nc['nreg'], nc['article']) in _fr.HUMAN_VICTIM_ONLY:
            continue
        if (nc['nreg'], nc['article']) not in seen and len(cands) < limit:
            cands.append(nc)
            seen.add((nc['nreg'], nc['article']))
    # v23.2: JM-FactLaw — що суди застосовували до подібних обставин
    flc, flp = ([], None) if acts else factlaw_candidates(db, profile_dir, text)
    flc = [x for x in flc if not (frame and frame.victim != 'human' and (x['nreg'], x['article']) in _fr.HUMAN_VICTIM_ONLY)]
    for x in flc:
        key = (x['nreg'], x['article'])
        if key in seen:
            for c in cands:                      # згода правил і нейромережі — посилює гіпотезу
                if (c['nreg'], c['article']) == key:
                    c['basis'] = c.get('basis', '') + f'; підтверджує JM-FactLaw ({x["factlaw_p"]:.0%})'
                    c['factlaw_p'] = x['factlaw_p']
            continue
        if not cands:
            cands.append(x)
        elif x['factlaw_p'] >= 0.6 and len(cands) >= 1 and not (frame and frame.victim in ('animal', 'property')):
            cands.insert(1, x)                   # упевнена мережа — одразу після головної гіпотези правил
        else:
            cands.append(x)
        seen.add(key)
    cands = cands[:limit]
    sit_found = sit_found or bool(cands)
    # склад визначено — випадкові збіги слів з назвами статей не додаються (вони суперечать розбору або нічого не додають)
    hits = [] if (frame or flc) else search_articles(db, text, acts=substantive, limit=limit * 3)
    for h in hits:
        if len(cands) >= limit:
            break
        if (h['nreg'], h['article']) in seen:
            continue
        if h['coverage'] < 0.15 or _GENERIC_MATCHES.issuperset(h['matched_stems']):
            continue
        # v23.1.3: якщо ситуацію впізнано, слабкі збіги окремих слів («жінк», «інш») — шум, а не альтернатива
        if sit_found and h['coverage'] < WEAK_TAIL_COVERAGE:
            continue
        cands.append({'nreg': h['nreg'], 'act': h['short_name'] or h['act_title'], 'article': h['article'], 'title': h['title'],
                      'score': h['score'], 'coverage': h['coverage'], 'matched': h['matched_stems'],
                      'basis': 'збіг термінів опису з назвою / диспозицією статті'})
    status = '' if cands or named else 'Жодна стаття нормативної бази не має достатнього збігу з описом — уточніть обставини.'
    if frame and getattr(frame, 'lawful_note', ''):
        cands, status = [], frame.lawful_note
    fr = None
    if frame:
        fr = {'legal_text': frame.legal_text, 'elements': frame.elements, 'missing': frame.missing}
    fl = None
    if flp and flp.get('candidates'):
        fl = {'model_id': flp.get('model_id'), 'n_docs': flp.get('n_docs'), 'top': flp['candidates'][:3], 'disclaimer': flp.get('disclaimer')}
    return {'named': named, 'candidates': cands, 'status': status, 'disclaimer': DISCLAIMER, 'frame': fr, 'factlaw': fl}
