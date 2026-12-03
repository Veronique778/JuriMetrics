# Перевірки JuriMetrics

## Підготовка

З кореня проєкту запустіть `.\scripts\setup.ps1`, щоб створити `.venv` (якщо його немає) та встановити Python залежності. Якщо PowerShell блокує локальні скрипти, спершу дозвольте їх лише для поточного процесу: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. Потрібні Python 3.11+ та Java 21+; Maven 3.9+ потрібен для Java-збирання й тестів. `run_java.ps1` може використати вже зібраний JAR, якщо Maven відсутній. Перевірити всі залежності можна через `.\scripts\check_prerequisites.ps1`, а лише Python — через `.\scripts\check_prerequisites.ps1 -PythonOnly`.

## Django

```powershell
.\.venv\Scripts\Activate.ps1
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
```

Для ручної перевірки міграцій на локальній базі (зберігає наявні дані):

```powershell
python manage.py migrate
```

Тести `decisions.tests.test_natural_language` перевіряють витяг явних правових
посилань/дат, поширені варіанти формулювань і синонімічні пошукові поняття;
`test_search_and_detail` перевіряє реальний запит до Django ORM, ранжування,
спільне використання текстових і структурованих фільтрів, безпечне повернення
до результатів та сторінку реєстру джерел.
`decisions.tests.test_text_recognition` перевіряє evidence-фрагменти,
попередній перегляд без запису, явне підтвердження, збереження тексту й
неперевірений статус, import history та недопущення дублікатів.
`analysis.tests.test_research_projects` перевіряє приватність, CRUD, знімки,
повторний розрахунок зі збереженого входу, порівняння запусків, CSV provenance,
чутливість до порогів і ручний перегляд кандидатних пар.

## Java

```powershell
Set-Location .\services\jurimetrics-analytics
mvn test
mvn verify
```

## Повний локальний цикл

Виконайте `.\scripts\run_tests.ps1` для послідовного запуску перевірок Python і Java. Якщо Maven відсутній, скрипт усе одно виконує Django перевірки й тести, а потім явно повідомляє, що Java-збирання пропущено. Інтеграцію перевіряйте з обома сервісами активними: імпортуйте лише дозволений тестовий корпус, відкрийте `/analysis/`, запустіть аналіз і перевірте створений запис `AnalysisRun`. Для наскрізної перевірки використовуйте ізольовану БД через `DB_NAME`; не очищуйте робочу базу. Синтетичні дані мають бути явно позначені; не використовуйте їх як реальні результати.

Для перевірки запущених локальних сервісів (HTTP сторінка Django та Java health endpoint) виконайте `.\scripts\verify_services.ps1`.
