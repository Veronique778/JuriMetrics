"""Bounded deterministic UX suggestions; not a legal classification."""
import re
import unicodedata

TOPICS = [
    ("road", "ДТП та наїзд на пішохода", "Наїзд, потерпілі, наслідки та дорожні обставини", "водій збив пішохода на переході", "Дорожній рух", ("дтп", "збив", "збила", "сбила", "сбил", "збил", "наїзд", "наезд", "пішоход", "пешеход", "зебр", "аварі", "авари", "наїх", "наех", "зачеп", "зацеп", "пішохід", "перехож")),
    ("alcohol", "Відмова від огляду", "Можливі справи за статтею 130 КУпАП (потрібна перевірка)", "водій відмовився пройти огляд на сп'яніння", "Адміністративні", ("огляд", "відмов", "отказ", "драгер", "алкогол", "130", "сп'яніння", "опьянени")),
    ("theft", "Крадіжка майна", "Майно, обставини заволодіння, оцінка доказів", "у людини вкрали телефон", "Кримінальні", ("крад", "вкрав", "вкрал", "украл", "викрал", "телефон", "викрад")),
    ("fraud", "Шахрайство й обман", "Перекази, банківська картка, шахрайські дії", "шахрай заволодів грошима шляхом обману", "Кримінальні", ("шахрай", "обман", "мошен", "картк", "карту", "переказ", "грош", "деньг")),
    ("injury", "Тілесні ушкодження", "Тяжкість шкоди, причинний зв'язок, експертиза", "заподіяно тяжкі тілесні ушкодження", "Кримінальні", ("побил", "побив", "побила", "травм", "ушкоджен", "поврежден", "постражд")),
    ("contract", "Договір і борг", "Невиконання договору, стягнення заборгованості", "боржник не повернув кошти за договором", "Цивільні", ("борг", "долг", "кредит", "договор", "заборгован", "позик")),
    ("work", "Трудовий спір", "Звільнення, заробітна плата, поновлення на роботі", "працівника незаконно звільнили", "Трудові", ("звільн", "увольн", "зарплат", "роботодав", "працівн", "трудов")),
    ("family", "Сімейний спір", "Аліменти, піклування, сімейні правовідносини", "спір щодо виплати аліментів", "Цивільні", ("алімен", "алимен", "дитин", "ребен", "розлуч", "сімей")),
    ("appeal", "Апеляційний перегляд", "Зміна рішення або скасування попереднього рішення", "апеляційний суд скасував рішення", "Процесуальні", ("апеляц", "касац", "скарг", "оскарж", "скасув", "постанов")),
    ("bribery", "Неправомірна вигода", "Хабарництво, вимагання чи отримання вигоди", "посадовець вимагав неправомірну вигоду", "Кримінальні", ("хабар", "взят", "неправомірн", "вигод", "корупц")),
    ("drug", "Наркотичні засоби", "Зберігання, збут, придбання речовин", "особа зберігала наркотичні речовини", "Кримінальні", ("наркот", "психотроп", "канабіс", "марихуан", "збут")),
    ("intoxicated", "Керування у стані сп’яніння", "Стан сп’яніння, докази, керування", "водій керував у стані алкогольного сп’яніння", "Адміністративні", ("п'ян", "пян", "нетверез", "алкогол", "сп'янін", "опьянен")),
]

def normalize(text):
    return unicodedata.normalize("NFKC", str(text or "")).casefold().replace("ё", "е").replace("ґ", "г")


def suggest(text, limit=6):
    """Suggest plausible topics, without replacing or adjudicating the user's narrative.

    Word-prefix boundaries avoid collisions inside unrelated words; a reference
    to alcohol alone is not a refusal to undergo examination.
    """
    query = normalize(text).strip()[:160]
    words = re.findall(r"[\wіїєа-я']+", query, flags=re.UNICODE)
    scored = []
    for index, (identifier, heading, description, example, group, keywords) in enumerate(TOPICS):
        matching = [key for key in keywords if len(key) >= 3 and any(w.startswith(normalize(key)) for w in words)]
        title_words = re.findall(r"[\wіїєа-я']+", normalize(heading))
        title_hit = sum(1 for word in words if len(word) >= 5 and any(h.startswith(word) for h in title_words))
        score = len(matching) * 3 + title_hit
        if identifier == 'alcohol':
            # An intoxication mention does not imply a refusal; require exam/refusal cues.
            score = score if any(w.startswith(k) for w in words for k in ('огляд','відмов','отказ','драгер')) else 0
        if identifier == 'intoxicated':
            # A refusal to take a test alone must not infer proven intoxication.
            if not any(w.startswith(k) for w in words for k in ('п\'ян','пян','нетверез','алкогол','сп\'янін','опьянен')):
                score = 0
            elif any(w.startswith(k) for w in words for k in ('відмов','отказ')) and not any(w.startswith(k) for w in words for k in ('п\'ян','нетверез')):
                score = 0
        if identifier == 'injury' and len(matching) == 1 and matching[0] == 'постражд':
            score = 0  # generic 'injured party' is not assault evidence
        if not query:
            score = 1 if index < 5 else 0
        if score > 0:
            scored.append((score, -index, {
                'id': identifier, 'title': heading, 'description': description,
                'query': example, 'group': group,
                'reason': 'Тематична підказка за словами запиту, не юридичний висновок',
            }))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [result for _, _, result in scored[:max(0, min(int(limit), 8))]]
