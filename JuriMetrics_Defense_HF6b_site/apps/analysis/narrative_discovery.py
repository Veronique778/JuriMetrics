"""JuriMetrics v9: explainable bilingual *candidate retrieval*, not legal adjudication.

No calls to external systems, no implied accuracy. Outcome and disposition are never
used as evidence that factual circumstances are legally comparable. Designed to
run offline on both dicts and Django model instances; it does not modify records.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import date
from collections import Counter
import re
import unicodedata
from jurimetrics_ai.factual_constraints import evidence_flags

MAX_QUERY = 2400
MAX_SCAN = 5000
MAX_RESULTS = 50


def norm(value: object) -> str:
    text = unicodedata.normalize('NFKC', str(value or '')).casefold()
    text = text.replace('ё', 'е').replace('’', "'").replace('ʼ', "'").replace('`', "'")
    return ' '.join(re.sub(r"[^\w']+", ' ', text, flags=re.UNICODE).split())


def _hit(pattern, text):
    return re.search(pattern, text, flags=re.I | re.UNICODE) is not None


# Each pattern describes a *hypothesis about an event*, not a legal classification.
# Requiring two pieces of evidence substantially reduces false positives.
EVENTS = (
    ('road_person_collision', 'Можливий наїзд на людину',
     r'\b(?:сбил\w*|збил\w*|збив\w*|наїзд\w*|наезд\w*|переїхав\w*|'
     r'зіткнен\w*|збит\w*|сбит\w*|наїха\w*|наеха\w*|зачеп\w*|зацеп\w*)\b',
     r'\b(?:людин\w*|чувіх\w*|дівчин\w*|женщин\w*|жінк\w*|девушк\w*|'
     r'пішохід\w*|пішоход\w*|перехож\w*|пешеход\w*|потерпіл\w*|пострадавш\w*|чоловік\w*)\b'),
    ('refused_test', 'Можлива відмова від огляду',
     r'\b(?:відмов\w*|отказ\w*|не\s+пройш\w*|не\s+прош\w*)\b',
     r'\b(?:огляд\w*|освідч\w*|освидет\w*|алкотест\w*|драгер\w*|drager)\b'),
    ('theft', 'Можлива крадіжка',
     r'\b(?:украв\w*|вкрав\w*|вкрал\w*|крадіж\w*|краж\w*|похит\w*|украл\w*)\b',
     r'\b(?:грош\w*|ден\w*|телефон\w*|реч\w*|майн\w*|имуще\w*|авто\w*)\b'),
    ('fraud', 'Можливе шахрайство',
     r'\b(?:шахрай\w*|мошенн\w*|обман\w*|ошука\w*)\b',
     r'\b(?:грош\w*|ден\w*|переказ\w*|перевод\w*|майн\w*|карт\w*|кредит\w*)\b'),
    ('assault', 'Можливі тілесні ушкодження',
     r'\b(?:побив\w*|избил\w*|вибив\w*|вибил\w*|вдарив\w*|ударил\w*|побит\w*|травм\w*|'
     r'ушкоджен\w*|поврежден\w*)\b',
     r'\b(?:людин\w*|чувіх\w*|дівчин\w*|женщин\w*|потерпіл\w*|'
     r'пострадавш\w*|здоров\w*|тілесн\w*)\b'),
    ('road_vehicle_collision', 'Можливе зіткнення транспортних засобів',
     r'\b(?:дтп|аварі\w*|авари\w*|зіткн\w*|столкнов\w*)\b',
     r'\b(?:автомоб\w*|машин\w*|авто\w*|транспорт\w*|вантаж\w*)\b'),
    ('drunk_driving', 'Можливе керування у стані сп’яніння',
     r'\b(?:керув\w*|управля\w*|вод\w*|воді\w*)\b',
     r'\b(?:сп\W*янін\w*|пьян\w*|опьян\w*|алкогол\w*|нетверез\w*)\b'),
    ('bribery', 'Можлива неправомірна вигода',
     r'\b(?:хабар\w*|взят\w*|неправомірн\w*|неправомерн\w*)\b',
     r'\b(?:отрим\w*|получ\w*|вимаг\w*|вымог\w*|вигод\w*|выгод\w*|грош\w*)\b'),
    ('drug_offense', 'Можливий обіг наркотичних речовин',
     r'\b(?:наркот\w*|канабіс\w*|марихуан\w*|психотроп\w*)\b',
     r'\b(?:зберіг\w*|хран\w*|збут\w*|сбыт\w*|продав\w*|продаж\w*)\b'),
)

# Same concept, different surface forms. These are searchable cues only.
CONCEPTS = {
    'pedestrian': r'\b(?:пішохід\w*|пішоход\w*|перехож\w*|пешеход\w*)\b',
    'crosswalk': r'\b(?:переход\w*|переході|зебр\w*)\b',
    'vehicle': r'\b(?:автомоб\w*|машин\w*|транспорт\w*|авто\w*|водій\w*|водител\w*)\b',
    'video': r'\b(?:відео\w*|видео\w*|камер\w*|бодікам\w*|bodycam)\b',
    'refusal': r'\b(?:відмов\w*|отказ\w*|не\s+погод\w*)\b',
    'alcohol': r'\b(?:алкогол\w*|сп\W*янін\w*|опьян\w*|нетверез\w*|пьян\w*)\b',
    'injury': r'\b(?:травм\w*|ушкоджен\w*|поврежден\w*|поранен\w*)\b',
    'fatality': r'\b(?:загин\w*|помер\w*|смерт\w*|летальн\w*|погиб\w*|сконч\w*)\b',
    'minor': r'\b(?:неповноліт\w*|несовершеннолет\w*|дитин\w*|ребен\w*)\b',
    'appeal': r'\b(?:апеляц\w*|апелляц\w*|оскаржен\w*|обжалован\w*)\b',
    'protocol': r'\b(?:протокол\w*|акт\s+огляд\w*)\b',
    'fine': r'\b(?:штраф\w*|грошов\w*\s+стягнен\w*)\b',
    'speeding': r'\b(?:перевищ\w*\s+швидк\w*|превыш\w*\s+скорост\w*|гнал\w*\s+на\s+\w*|занадто\s+швидк\w*)\b',
    'severe_injury': r'\b(?:тяжк\w*\s+(?:тілесн\w*\s+)?ушкоджен\w*|тяжел\w*\s+(?:телесн\w*\s+)?поврежден\w*)\b',
    'sober': r'\b(?:тверез\w*|трезв\w*)\b',
}

STOP = frozenset('і й та в у на за не їй йому вона він її його від до з із по для як що це '
                 'типу ну тіпа там чувіха чувіху чувіхи чувак чуваку дівчина женщіна '
                 'справі справу рішення суду суд суддя дали дав далися років роки года лет '
                 'три 3 отримала получил ей отримав постановив мені нібито вроде мабуть '.split())
YEAR_WORDS = {"один":1,"одна":1,"одного":1,"два":2,"дві":2,"две":2,"двох":2,"двух":2,"три":3,"трьох":3,"трех":3,"чотири":4,"четыре":4,
              "п'ять":5,"пять":5,"шість":6,"шесть":6,"сім":7,"семь":7,
              "вісім":8,"восемь":8,"дев'ять":9,"девять":9,"десять":10}
# Sentence extraction intentionally requires an outcome cue near the duration.
# The former pattern did not recognise "суд дав їй 3 роки" or "отримала три роки".
SENTENCE_VERBS = (r'(?:дав|дала|дали|дает|дала|дали|признач\w*|назнач\w*|'
                  r'засуд\w*|осуд\w*|приговор\w*|покаран\w*|наказан\w*|'
                  r'отрима\w*|получи\w*|посадил\w*|впаял\w*|'
                  r'позбав\w*|лишен\w*|ув\s*язнен\w*|тюрм\w*|строк\w*)')
DURATION = r'(\d{1,2}|(?:' + '|'.join(map(re.escape,YEAR_WORDS)) + r'))\s+(?:рік|рок\w*|год\w*|лет)\b'
OUTCOME_AFTER_DURATION = (r'^(?:\s+|\s*[-—:]\s*)(?:позбавлен\w*\s+вол\w*|'
                          r'лишен\w*\s+свобод\w*|в[\'’]?язниц\w*|тюрм\w*|'
                          r'ув\s*язнен\w*|умовн\w*|випробуван\w*)')


def sanction_years(text: str) -> int | None:
    """Extract a duration of a *stated outcome*, not age or elapsed time.

    Returns a search hint, not a validated judgment. "3 роки тому", dates,
    and unsupported terms are not treated as sentencing information.
    """
    for clause in _sentences(text):
        for m in re.finditer(DURATION, clause):
            raw=m.group(1)
            years=int(raw) if raw.isdigit() else YEAR_WORDS.get(raw)
            if years is None or not 1 <= years <= 30:
                continue
            before=clause[max(0,m.start()-100):m.start()]
            after=clause[m.end():m.end()+80]
            if _hit(r'^\s*(?:тому|назад|раніше|ранее|відтоді|с\s+тех\s+пор)\b',after):
                continue
            # A negated, merely requested or hypothetical sanction is NOT the ruling.
            verbs = list(re.finditer(r'\b' + SENTENCE_VERBS + r'\b', before))
            if verbs:
                verb = verbs[-1]
                phrase_before_verb = before[max(0, verb.start()-45):verb.start()]
                if _hit(r'\b(?:не|ані|ни|ні|николи|ніколи)\s+(?:\w+\s+){0,2}$', phrase_before_verb):
                    continue
                if _hit(r'\b(?:може|можуть|міг|могли|просил\w*|прохал\w*|вимагав|пропонував|просят|треба|потрібно)\s+(?:\w+\s+){0,2}$', phrase_before_verb):
                    continue
                return years
            if _hit(OUTCOME_AFTER_DURATION,after):
                # "три роки позбавлення волі" is a textual sanction reference,
                # but "не три роки" and "до трьох років" are not exact outcomes.
                if _hit(r'\b(?:не|до|понад|біля|приблизно)\s*$',before):
                    continue
                return years
    return None


def fact_states(text: str) -> tuple[tuple[str,str],...]:
    """Textual fact hypotheses. Never equate a denial with proof of sobriety."""
    n=norm(text)
    derived=evidence_flags(text)
    facts={}
    if derived.get('fatality') in ('fatal','survived'):
        facts['fatality']=derived['fatality']
    if derived.get('intoxication') == 'sober':
        facts['intoxication']='sober'
    elif derived.get('intoxication') == 'reported':
        facts['intoxication']='alleged'
    elif derived.get('intoxication') == 'denied':
        facts['intoxication']='denied'
    if _hit(r'(?:сп\W*янін\w*|опьянен\w*|алкогол\w*)(?:\s+\w+){0,3}\s+(?:не\s+встановлен\w*|не\s+доведен\w*|не\s+выявлен\w*|не\s+установлен\w*)',n):
        facts['intoxication']='not_established'
    elif _hit(r'\bне\s+(?:перебува\w*|знаходи\w*|находи\w*)\s+(?:в|у)\s+(?:стані|состоянии)\s+(?:алкогольн\w*\s+)?(?:сп\W*янін\w*|опьянен\w*)',n):
        facts['intoxication']='denied'
    if _hit(r'\b(?:тяжк\w*|тяжел\w*)\s+(?:тілесн\w*\s+|телесн\w*\s+)?(?:ушкоджен\w*|поврежден\w*)',n):
        facts['injury']='severe'
    elif _hit(r'\b(?:легк\w*|легки\w*)\s+(?:тілесн\w*\s+|телесн\w*\s+)?(?:ушкоджен\w*|поврежден\w*)',n):
        facts['injury']='minor'
    return tuple(sorted(facts.items()))


def _years_from_result_field(text: str) -> int | None:
    return sanction_years('призначено '+norm(text)) if text else None


def _sentences(text: str):
    # Keep paragraph boundaries. A distant unrelated clause must not establish an event.
    return [norm(chunk) for chunk in re.split(r'[.!?;\n]+',str(text or '')) if chunk.strip()]


def _events(text: str) -> tuple[str,...]:
    found=[]
    for code, _label, action, context in EVENTS:
        for sentence in _sentences(text):
            for match in re.finditer(action,sentence,re.I):
                before=sentence[max(0,match.start()-55):match.start()]
                # Negation, uncertainty or a denial immediately before an action.
                if _hit(r'\b(?:не|нібито|якоби|якобы|запереч\w*|отриц\w*)\s+(?:\w+\s+){0,2}$',before):
                    continue
                # The nearby word "алкоголь" is not proof that a driver was drunk.
                if code=='drunk_driving' and evidence_flags(sentence).get('intoxication')!='reported':
                    continue
                start=max(0,match.start()-115)
                end=min(len(sentence),match.end()+115)
                window=sentence[start:end]
                if _hit(context,window):
                    found.append(code)
                    break
            if code in found:break
    return tuple(found)


def article_hint(text: str) -> str:
    found=re.search(r'\b(?:ст\.?|статт\w*)\s*(\d{1,4}(?:-\d{1,2})?)\b',text,re.I)
    return found.group(1) if found else ''


def canonical_article_field(value: str) -> str:
    value=norm(value)
    direct=re.match(r'^(\d{1,4}(?:-\d{1,2})?)(?:\s|$)',value)
    return direct.group(1) if direct else article_hint(value)


def _extract_concepts(text: str):
    return tuple(key for key,pattern in CONCEPTS.items() if _hit(pattern,text))


def _tokens(text: str):
    return tuple(dict.fromkeys(w for w in re.findall(r"[\w']{4,}",norm(text))
                                if w not in STOP and not w.isdigit()))[:40]


def _factual_query(text: str) -> str:
    """Prevent a mentioned court outcome from changing *factual* similarity.

    A narrow textual sanitizer, NOT a complete judgment-section parser.
    Keeps other clauses in sentences with both an event and a sentence.
    """
    normalized = norm(text)
    return re.sub(
        r"\b(?:суд\s+)?(?:дав\w*|дали|признач\w*|назнач\w*|засуд\w*|отрим\w*|"
        r"получ\w*|приговор\w*)\b(?:\s+\w+){0,6}?\s+"
        r"(?:\d{1,2}|один|два|дві|три|чотири|п'ять|пять|шість|сім|вісім|дев'ять|десять)\s+"
        r"(?:рік|рок\w*|год\w*|лет)\b(?:\s+(?:позбавлен\w*|волі|тюрм\w*|ув'язнен\w*)){0,3}",
        ' ', normalized, flags=re.I,
    )


def _chargrams(text):
    # Robust to inflections and minor typos; never substitutes for explicit legal filters.
    words=[w for w in _tokens(text) if len(w)>=5]
    return Counter(w[i:i+3] for w in words for i in range(len(w)-2))


def _ngram_overlap(query, document):
    if not query or not document:return 0.0
    common=sum(min(count, document.get(key,0)) for key,count in query.items())
    return common/(sum(query.values()) or 1)


def _read(record,key,fallback=''):
    return record.get(key,fallback) if isinstance(record,dict) else getattr(record,key,fallback)


def _facts_body(record,preliminary):
    """Do not leak 'Постановив', sentencing or outcome labels into factual similarity."""
    if preliminary:
        # The free-form 'text' field may contain a dispositive section: excluded.
        body=' '.join(str(_read(record,key)) for key in ('facts','procedure'))
    else:
        features=_read(record,'features',{}) or {}
        fmap=' '.join(str(v) for v in features.values()) if isinstance(features,dict) else ''
        body=' '.join([str(_read(record,key)) for key in ('circumstances','procedural_context','category')]+[fmap])
    clean=re.split(r'\b(?:ПОСТАНОВИВ|УХВАЛИВ|ВИРІШИВ|ПРИГОВОРИВ|РЕЗОЛЮТИВНА ЧАСТИНА)\s*:',body,maxsplit=1,flags=re.I)[0]
    return clean[:20000]


@dataclass(frozen=True)
class QueryProfile:
    raw: str
    events: tuple[str,...]
    event_labels: tuple[str,...]
    years: int|None
    article: str
    keywords: tuple[str,...]
    cautions: tuple[str,...]
    concepts: tuple[str,...]=()
    outcome_type: str=''
    factual_states: tuple[tuple[str,str],...]=()


def _outcome_type(text):
    text=norm(text)
    if _hit(r'\b(?:умовн\w*|испытательн\w*|іспитов\w*|звільн\w*\s+від\s+відбуван\w*)\b',text):return 'suspended'
    if _hit(r'\b(?:позбавлен\w*\s+вол\w*|лишен\w*\s+свобод\w*|ув\s*язнен\w*|тюр\w*)\b',text):return 'imprisonment'
    if _hit(r'\b(?:штраф\w*)\b',text):return 'fine'
    if _hit(r'\b(?:закрит\w*\s+проваджен\w*|закр\w*\s+производ\w*)\b',text):return 'closed'
    if _hit(r'\b(?:позбавлен\w*\s+права\w*\s+керув\w*|лишен\w*\s+прав\w*)\b',text):return 'driving_ban'
    return ''


def understand(query: str,*,article: str='',result_hint: str='') -> QueryProfile:
    if len(query)>MAX_QUERY or len(result_hint)>255 or len(article)>100:
        raise ValueError('Завеликий запит.')
    event_codes=_events(query)
    years=_years_from_result_field(result_hint)
    if years is None: years=sanction_years(query)
    concepts=_extract_concepts(norm(query))
    if dict(fact_states(query)).get('intoxication') != 'sober':
        concepts=tuple(c for c in concepts if c!='sober')
    warnings=['Алгоритм шукає кандидатів, а не встановлює склад правопорушення або законність рішення.',
              'Бали ранжування не є імовірністю юридичної зіставності.']
    if years is not None:warnings.append(f'{years} роки — окрема підказка про результат, а не ознака спільності фактів.')
    if not event_codes:warnings.append('Тип події не встановлений. Пошук за текстом може бути неповним.')
    if any(value in ('not_established','denied') for _,value in fact_states(query)):
        warnings.append('Невстановлений факт не означає доведену протилежність. Зіставте докази вручну.')
    if _hit(r'\b(?:нібито|якобы|запереч\w*|не\s+доведен\w*|припуск\w*)\b',norm(query)):
        warnings.append('Запит містить заперечення або припущення; не сприймайте їх як установлені факти.')
    return QueryProfile(query,event_codes,tuple(row[1] for row in EVENTS if row[0] in event_codes),
                        years,canonical_article_field(article) or article_hint(norm(query)),
                        _tokens(_factual_query(query)),tuple(warnings),concepts,
                        _outcome_type(result_hint) or _outcome_type(query),
                        fact_states(query))


def _match_outcome_year(year,outcome):
    if year is None:return False
    words=[str(year)]+[w for w,v in YEAR_WORDS.items() if v==year]
    return _hit(r'\b(?:'+'|'.join(map(re.escape,words))+r')\s+(?:рік|рок\w*|год\w*|лет)\b',norm(outcome))


@dataclass(frozen=True)
class NarrativeHit:
    record: object
    preliminary: bool
    identifier: str
    score: int
    event_labels: tuple[str,...]
    matched_words: tuple[str,...]
    outcome_matches: bool
    result_excerpt: str
    excerpt: str
    facts_score: int=0
    result_score: int=0
    matched_concepts: tuple[str,...]=()
    missing_concepts: tuple[str,...]=()
    mismatch_explanations: tuple[str,...]=()
    source_status: str='unverified'
    lexical_similarity: float=0.0
    possible_shared_proceeding: bool=False


def _source_status(record,preliminary):
    if preliminary:
        return 'synthetic' if _read(record,'is_synthetic',False) else ('source_confirmed' if _read(record,'source_verified',False) else 'unverified')
    source=_read(record,'source')
    if (isinstance(source,dict) and source.get('is_synthetic')) or getattr(source,'is_synthetic',False):return 'synthetic'
    status=str(_read(record,'verification_status','')).lower()
    return 'verified' if status=='verified' else 'unverified'


def search_records(records,profile:QueryProfile,*,preliminary=False,explicit_article='',article_part='',
                   date_from:date|None=None,date_to:date|None=None,limit=MAX_RESULTS,
                   use_outcome=True,only_verified=False):
    """Finite deterministic retrieval. May truncate: never claims all registry decisions.

    Hard filters: explicit article/part/date. Search facts independently from results.
    The numerical relevance score is an ordinal ranking aid, not calibrated.
    """
    if not 1<=limit<=MAX_RESULTS:raise ValueError('Недопустима кількість результатів.')
    hits=[]; scanned=0; truncated=False; filtered=0
    article_filter=canonical_article_field(explicit_article) or profile.article
    part_filter=norm(article_part)
    query_grams=_chargrams(_factual_query(profile.raw))
    for record in records:
        if scanned>=MAX_SCAN:
            truncated=True;break
        scanned+=1
        status=_source_status(record,preliminary)
        if only_verified and status!='verified':continue
        raw_article=norm(_read(record,'article'))
        if article_filter and not re.search(rf'(?<!\d){re.escape(article_filter)}(?!\d)',raw_article):continue
        actual_part=norm(_read(record,'part' if preliminary else 'article_part'))
        if part_filter and not re.search(rf'(?<!\d){re.escape(part_filter)}(?!\d)',actual_part):continue
        day=_read(record,'decision_date')
        if isinstance(day,str):
            try:day=date.fromisoformat(day)
            except ValueError:day=None
        if (date_from and (day is None or day<date_from)) or (date_to and (day is None or day>date_to)):
            continue
        filtered+=1
        fact_text=_facts_body(record,preliminary)
        fact_norm=norm(fact_text)
        detected_events=_events(fact_text)
        matching_events=tuple(e for e in profile.events if e in detected_events)
        if profile.events and not matching_events:continue
        document_concepts=_extract_concepts(fact_norm)
        concepts_hit=tuple(c for c in profile.concepts if c in document_concepts)
        concepts_missing=tuple(c for c in profile.concepts if c not in document_concepts)
        matched=tuple(w for w in profile.keywords if w in fact_norm and len(w)>3)
        char_similarity=_ngram_overlap(query_grams,_chargrams(fact_text))
        # Explicitly conflicting evidence must reduce ranking, not be silently treated as agreement.
        conflicts=[]
        if 'fatality' in profile.concepts and 'fatality' not in document_concepts:
            conflicts.append('Смертельний наслідок із запиту не підтверджений в описі.')
        known=dict(profile.factual_states)
        document_known=dict(fact_states(fact_text))
        hard_contradiction = ((known.get('fatality'),document_known.get('fatality')) in
                              (('fatal','survived'),('survived','fatal')) or
                              (known.get('intoxication'),document_known.get('intoxication')) in
                              (('sober','alleged'),('alleged','sober')))
        if hard_contradiction:
            continue
        if ((known.get('injury'),document_known.get('injury')) in
                (('severe','minor'),('minor','severe'))):
            conflicts.append('Ступінь тілесних ушкоджень у двох описах відрізняється.')
        if 'appeal' in profile.concepts and 'appeal' not in document_concepts:
            conflicts.append('Апеляційна стадія із запиту не підтверджена.')
        if profile.events:
            fact_score=round(55*len(matching_events)/len(profile.events))
            fact_score+=round(20*len(concepts_hit)/max(1,len(profile.concepts))) if profile.concepts else 0
            fact_score+=round(15*min(1.0,char_similarity))
            fact_score+=min(10,2*len(matched))
        else:
            if not matched and char_similarity<0.22 and not concepts_hit and not article_filter:continue
            fact_score=round(35*min(1.0,char_similarity))+round(35*len(concepts_hit)/max(1,len(profile.concepts))) if profile.concepts else round(60*min(1.0,char_similarity))
            fact_score+=min(15,3*len(matched))
            if article_filter:fact_score=max(20,fact_score)
        if conflicts:fact_score=max(0,fact_score-15*len(conflicts))
        fact_score=max(0,min(100,fact_score))
        if profile.raw.strip() and fact_score<12:continue
        outcome=str(_read(record,'outcome'))
        years_match=_match_outcome_year(profile.years,outcome)
        result_type=_outcome_type(outcome)
        result_score=0
        if use_outcome:
            result_score=(7 if years_match else 0)+(3 if profile.outcome_type and profile.outcome_type==result_type else 0)
        score=min(100,fact_score+result_score)
        identifier=str(_read(record,'case_id' if preliminary else 'pk'))
        excerpt=str(_read(record,'facts' if preliminary else 'circumstances') or fact_text)
        excerpt=excerpt[:380]+'…' if len(excerpt)>380 else excerpt
        hits.append(NarrativeHit(record,preliminary,identifier,score,
                                 tuple(row[1] for row in EVENTS if row[0] in matching_events),
                                 matched[:8],years_match,outcome[:220],excerpt,
                                 fact_score,result_score,concepts_hit,concepts_missing,tuple(conflicts),status,
                                 round(char_similarity,3)))
    # Do not merge judicial decisions automatically: one proceeding can have
    # several judgments. Flag possible dependence for subsequent scientific review.
    counts=Counter()
    for hit in hits:
        key=norm(_read(hit.record,'case_group' if preliminary else 'case_number'))
        if key:counts[key]+=1
    hits=[replace(hit,possible_shared_proceeding=True)
          if (norm(_read(hit.record,'case_group' if preliminary else 'case_number')) and
              counts[norm(_read(hit.record,'case_group' if preliminary else 'case_number'))]>1)
          else hit for hit in hits]
    flagged=sum(bool(hit.possible_shared_proceeding) for hit in hits)
    hits.sort(key=lambda h:(-h.score,-h.facts_score,h.identifier))
    return hits[:limit],{'scanned':scanned,'matches':len(hits),'eligible_after_filters':filtered,
                         'truncated_scan':truncated,'truncated_results':len(hits)>limit,
                         'possible_same_proceeding':flagged,
                         'method':'facts-first-heuristic-v9', 'non_exhaustive':truncated}
