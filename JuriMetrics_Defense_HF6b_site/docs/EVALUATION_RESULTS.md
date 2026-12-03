# Фактичні результати перевірок

28 жовтня 2026. Linux x86_64, Python 3.12.14, Django 5.2.18,
PyTorch 2.15.0+cpu, NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2.
Java source build: Temurin JDK21.0.8+9, Maven3.9.11. Runtime smoke:
OpenJDK21, Waitress, WhiteNoise, приватний Desktop SQLite.

## Інженерні перевірки

| Перевірка | Фактичний результат |
|---|---|
| Повний `python -m pytest -q` | **732 passed**, **73 subtests passed**, 4 warnings, 28.33 s |
| Django `check --settings=config.settings.test` | No issues |
| `makemigrations --check --dry-run --settings=config.settings.test` | No changes detected |
| Java `mvn clean verify` | **14 tests**, 0 failures/errors/skipped; BUILD SUCCESS |
| Desktop перший і повторний `--headless-smoke` | Passed; 8 HTTP/static routes повернули 200 |
| ZIP після розпакування в окрему папку | Django + Java стартували; 8 HTTP/static routes200, SQLite integrity=ok |
| Приватна SQLite | integrity=ok; auth tables і workspace_savedactivity наявні |
| Два окремі Django-процеси | У тестах збереглися user, session, history; на другому запуску є backup |
| Forward/backward/checkpoint | Реальні CPU tensor operations, gradients, tensor-only roundtrip і перевірка checksum |
| Немає PyTorch/Java/мережі | Перевірки недоступності залежностей/мережі та локального fallback; залежності не видаляли з машини |
| Windows native GUI та CPython3.13 wheel install | **Не запускали**: середовище Linux |
| Android device/build | **Не запускали** |

Попередження стосуються майбутніх змін pytest/Django6, не падінь тестів.
Перший прогін мав 25 failures: помилки шаблонів/інтеграції, застарілі
очікування та sandbox заборону sockets. Виправлено причини, не вимикали
assertions. CSRF тест тепер перевіряє 403 без token і 405 з валідним token;
Java guard блокує незіставні дані та окремим тестом пропускає придатні.
Повний фінальний прогін виконано з дозволеними loopback sockets.

Desktop перевірив `/`, `/account/login/`, `/account/register/`, `/search/`,
`/research/quick/` і три CSS-ресурси. Новозібраний Java JAR запускався
launcher-ом на власному локальному порту та був коректно зупинений разом
з Waitress. Сам HTTP200 не є оцінкою нейронної якості; поведінку пошуку,
аналізів, імпорту й акаунтів перевірено відповідними regression tests.

Текстові evidence файли й JSON звіти: `docs/evidence/`.

## Синтетичний навчальний smoke: лише механіка

Використано `tests_custom_engine.test_engine.smoke_data`, а не реальні
справи: **18 описів, 6 груп, 18 пар**, seed42, 3 epochs, CPU.
Поділ: 12 training пар, 3 validation, 3 held-out test.
Усі дані мають `kind=synthetic`; human review не вигадували.
Дані та результати збережено в `docs/evidence/synthetic_smoke/`.

Training loss: 0.77995 → 0.73094 → 0.69374;
validation BCE: 0.69241 → 0.68231 → 0.66995.
Це доводить виконання оптимізації; не доводить узагальнення на судовій практиці.

| Метод | F1 | Precision@10 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Keyword Jaccard | 0.500 | 0.100 | 1.000 | 0.500 | 0.631 |
| BM25 | 0.000 | 0.100 | 1.000 | 1.000 | 1.000 |
| Власний encoder + pair head | 0.500 | 0.100 | 1.000 | 1.000 | 1.000 |
| Hybrid | 0.500 | 0.100 | 1.000 | 1.000 | 1.000 |

Тут лише 3 тестові пари й 2 query з позитивними judgment. BM25 має
нульові pair scores через мінімальний word-level fixture; порядок рівних
балів за ID пояснює високі retrieval метрики. Це **не** перевага neural
методу й не порівняння якості пошуку в реальному реєстрі. Пороги обрано
лише на validation, а повторне evaluate використовує збережені пороги.

Окремий cold evaluation: 0.04644 s на 3 пари, 0.01548 s/pair;
Python peak874830 bytes; RSS процесу до294711296, після310706176 bytes.
RSS включає весь процес; це не пік native tensor allocator. Показники
залежать від прогріву/runtime, не є Windows benchmark або SLA.

`inference_eligible=false`, `scientific_ready=false`, `primary_mode=lexical`.
Синтетичний checkpoint не встановлено в активний Desktop model directory.

## Наукова валідація на реальних даних

**Не проведена.** Користувач не надав достатнього незалежно перевіреного
корпусу з ручними labels. Додані до ZIP preliminary cards, старі synthetic
checkpoints і демонстраційні рішення не підвищували до verified.

Не заявляються реальні Precision/Recall/F1, calibration, повнота ЄДРСР
або юридична точність. Реалізовано обчислення метрик, зокрема precision/
recall фактів, але реальна gold-розмітка фактів ще потрібна.
Наступний науковий крок — genuine source verification, незалежні парні
labels, case-family split і зовнішній holdout за протоколом у
`DATASET_PROTOCOL.md` та `TRAINING_METHODOLOGY.md`.
