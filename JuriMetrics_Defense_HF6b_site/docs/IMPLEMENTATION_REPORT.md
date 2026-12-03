# Звіт про реалізацію JuriMetrics Custom Neural Engine

Виконано на основі наданого v17.1, без початку нового застосунка з нуля.
Реальні результати перевірок: [EVALUATION_RESULTS.md](EVALUATION_RESULTS.md).
Це перевірений у Linux код і підготовлений Windows source bundle; нативний
Windows GUI та наукова ефективність на реальних судових даних ще не підтверджені.

## Що створено та інтегровано

- `jurimetrics_ai/custom_engine/`: нормалізація, tokenizer, vocabulary,
  BiGRU encoder, attention pooling, Siamese pair head, факти зі spans,
  dataset validation, trainer, evaluator, безпечні checkpoints, guarded inference.
  Власні випадкові ваги й градієнтне навчання; жодних pretrained weights/API.
- Django-команди `ai_status`, `ai_prepare_dataset`, `ai_train_custom`,
  `ai_evaluate_custom`, `ai_build_index`, `ai_search_custom`.
  Старий `train_legal_ai` делегує власному encoder, `--use-e5` відхиляється.
- Основний текстовий/структурований пошук, точний номер справи, пагінація,
  пояснення, статуси джерел, ручне уточнення ознаки відмови від огляду,
  передача результатів до юриметрії.
- Python-юриметрія із зіставними перевіреними когортами, інтервалами та
  знімками для відтворення. Java опціональна; зібраний локально JAR додано.
- Приватна історія, обране конкретних рішень, точний replay параметрів,
  ізоляція акаунтів і видалення пов'язаного snapshot з історією.
- Місцевий TXT/JSON/JSONL/CSV/TSV/ZIP/PDF імпорт, provenance/digest/version,
  журнал помилок і захист документів від помилкової дедуплікації.
- Wheels-only Windows інсталяція core/ML/GUI/PyTorch окремо, перевірка
  Python AMD64, приватний профіль, session persistence, backup/WAL захист,
  браузерний fallback та коректний Desktop AI status.

Повний перелік нових/змінених файлів відносно ZIP: `CHANGE_MANIFEST.json`.
Git до імпорту містив лише README/.gitignore, тому більшість вихідних файлів
будуть новими для Git, хоча вони походять з наданого ZIP.

## Що залишається baseline

Правила/словники, character TF-IDF у вебпошуку, BM25 у власному engine та
JSON-index snapshot є прозоро позначеними статистичними компонентами.
Fact extraction — правила, а не навчений NER. Навчена модель підключається
тільки після перевірки checkpoint та встановлених критеріїв оцінювання;
синтетичні smoke weights ніколи не активуються для production.
Історичні MLP/E5 дослідницькі модулі залишено для сумісності старих
експериментів; основні пошук, юриметрія, staff pair prediction і Desktop status
використовують новий рушій або baseline.

## Підготовка реальних даних

1. Запустіть програму, імпортуйте документи законним локальним способом.
   Імпорт не позначає їх автоматично перевіреними.
2. У staff workspace звірте джерело, повний текст, окремі факти,
   номер провадження, стадію, норму та редакцію закону. Різні рішення одного
   провадження мають спільний `case_group`, але власні ID документа.
3. Дві незалежні людини оцінюють позитивні та негативні пари, включно
   зі складними негативними прикладами. Розбіжності розглядає незалежний
   рецензент. Зміна тексту/доказів скасовує застарілу перевірку.
4. `python manage.py ai_prepare_dataset` експортує тільки справді готові
   Django-записи й перевіряє груповий split. За нестачі даних команда
   відмовляє з поясненням. Не встановлюйте review flags автоматично.

Формат власних JSONL/CSV: [DATASET_PROTOCOL.md](DATASET_PROTOCOL.md).
Для явних файлів:

```console
python manage.py ai_prepare_dataset --cases C:\JuriData\cases.jsonl --pairs C:\JuriData\pairs.jsonl --output C:\JuriData\prepared-v1 --seed 42
python manage.py ai_train_custom --cases C:\JuriData\cases.jsonl --pairs C:\JuriData\pairs.jsonl --epochs 40 --seed 42
python manage.py ai_evaluate_custom --cases C:\JuriData\cases.jsonl --pairs C:\JuriData\pairs.jsonl --output C:\JuriData\evaluation-v1.json
python manage.py ai_status
```

Без `--output` для навчання використовується приватний `custom_engine`
Desktop-профілю. Checkpoints — timestamp/hash версії, `latest.json`.
Для вибору окремої моделі задайте `JURIMETRICS_CUSTOM_MODEL_DIR` або
`--model-dir` у командах inference/evaluation. `--device cuda` дозволений
лише за наявності сумісної CUDA; за замовчуванням CPU.
`python manage.py train_legal_ai --epochs 40` — compatibility wrapper:
перевірений Django export і навчання нового encoder однією командою.

## Пошук та імпорт

У Windows нові AI/імпорт-команди автоматично використовують активний
Desktop-профіль, якщо ви явно не вибрали `DB_NAME` або Django settings.
Спершу запустіть застосунок для міграцій, не створюйте випадкову БД у checkout.

```console
python manage.py ai_search_custom --text "Водій відмовився проходити огляд на стан сп'яніння"
python manage.py ai_search_custom --text "Водій відмовився від огляду" --article 130 --part 1 --verified-only
python manage.py ai_build_index --output C:\JuriData\corpus-v1.json
python manage.py ai_search_custom --text "Водій відмовився від огляду" --index C:\JuriData\corpus-v1.json
python manage.py import_decisions C:\JuriData\decisions.zip --source-name "Мій перевірюваний імпорт"
```

`--index` шукає **збережений знімок**, не підмішує оновлену живу базу.
SHA-256 забезпечує цілісність, не достовірність джерела. Мережевий доступ
для inference не потрібен. Для PDF встановіть необов'язкові
`requirements-import.txt`; PDF без текстового шару потребує окремого OCR.
Деталі: [LOCAL_INGESTION.md](LOCAL_INGESTION.md).

## Windows запуск

Розпакуйте весь bundle у нову папку, збережіть наявний приватний профіль.
Встановіть стандартний CPython 3.13 x64. Основна команда залишається:

```console
START_JURIMETRICS.bat
```

Без WebView2/pywebview доступний `START_IN_BROWSER.bat`. Для власної
нейромережі встановіть необов'язковий PyTorch (лише готові wheels):

```console
START_JURIMETRICS.bat --install-only --browser --install-neural
```

Особиста SQLite/ключ/історія зберігаються у `%LOCALAPPDATA%\JuriMetricsDesktop`,
а не у папці нового релізу. Перед міграціями launcher робить послідовну
копію SQLite через backup API. Не копіюйте/видаляйте активний `.sqlite3`
вручну, особливо разом з WAL. Native Windows checklist та точні команди:
[WINDOWS_RELEASE_VALIDATION.md](WINDOWS_RELEASE_VALIDATION.md).

## Фактичні обмеження

Немає наданого незалежно розміченого реального корпусу: наукове навчання
і точність на ньому не заявлено. Малий word-level encoder обмежений
256 токенами; unknown/contradictory facts потребують людини. Вебпошук
сканує до 3000 фактичних документів з явним повідомленням; номер справи
шукається по всій відфільтрованій БД. Ручна форма наразі має базові
доказові/процесуальні поля й залежну від категорії відмову від огляду;
це не повна юридична онтологія всіх категорій. Порівняння до 50 рішень.

Аномалії не означають корупцію. Законодавчі редакції, стадії та роки
розділяються; невідомі outcomes не замінюються припущеннями. Старий
Java контракт має обмежені метадані та залишається exploratory.
Android-клієнт з архіву збережено, але збірку/пристрій тут не перевіряли.
