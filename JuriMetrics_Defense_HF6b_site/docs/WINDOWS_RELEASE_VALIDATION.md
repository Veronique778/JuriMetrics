# Перевірка Windows-релізу

Ціль: звичайний CPython 3.13 x64 (AMD64), Windows, Django, SQLite, необов'язкові pywebview/WebView2, PyTorch та Java. ARM64, 32-bit і free-threaded Python інсталятор відхиляє. Результати Linux не підтверджують запуск Windows GUI.

## Автоматизовані перевірки на Windows

У PowerShell із кореня розпакованого повного проєкту:

```powershell
.\START_JURIMETRICS.bat --install-only --browser
if ($LASTEXITCODE -ne 0) { throw "Core installation failed" }
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-test.txt
if ($LASTEXITCODE -ne 0) { throw "Test installation failed" }
.\.venv\Scripts\python.exe -m pytest tests_v17/test_windows_bootstrap_v17_1.py tests_v17/test_windows_gui_fallback_v17_1.py tests_desktop_v15 tests_desktop_v151 tests_desktop_v16 -q
if ($LASTEXITCODE -ne 0) { throw "Desktop regression tests failed" }
```

Для HTTP smoke потрібен ізольований профіль, щоб не мігрувати особисту базу під час перевірки:

```powershell
$env:JURIMETRICS_DESKTOP_HOME = Join-Path $env:TEMP ("JuriMetricsSmoke-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m desktop_app.launcher --headless-smoke
if ($LASTEXITCODE -ne 0) { throw "HTTP smoke failed" }
Remove-Item Env:JURIMETRICS_DESKTOP_HOME
```

Smoke запускає справжні Waitress/Django, міграції та collectstatic, перевіряє головну, вхід, реєстрацію, пошук, юриметрію й CSS та завершує власні процеси. Він не перевіряє роботу GUI. Тест `test_real_desktop_migrations_session_and_history_survive_new_process` створює окремий профіль, записує користувача, сесію й історію, запускає новий Python-процес і перевіряє збереження всіх трьох та резервної копії.

Власний neural forward/backpropagation/checkpoint потребує необов'язкового PyTorch:

```powershell
.\START_JURIMETRICS.bat --install-only --browser --install-neural
.\.venv\Scripts\python.exe manage.py ai_status
```

## Ручна перевірка GUI та повторного запуску

1. Зробіть резервну копію особистої бази через `BACKUP_DESKTOP_V16_WINDOWS.bat`. Для випробувань використовуйте новий `JURIMETRICS_DESKTOP_HOME`.
2. Подвійним клацанням відкрийте `START_JURIMETRICS.bat`, зареєструйте тестовий обліковий запис, виконайте пошук, збережіть запит/обране.
3. Закрийте вікно, запустіть BAT знову. Перевірте стан входу, історію й обране. Це окремо перевіряє cookie storage WebView2; серверна сесія вже перевіряється автоматично.
4. Вийдіть з облікового запису, увійдіть як інший користувач і перевірте відсутність чужої історії. Вийдіть, перезапустіть застосунок і перевірте, що вихід збережено.
5. Перевірте `START_JURIMETRICS.bat --browser --skip-ml` у новому середовищі без PyTorch та pywebview. Має працювати локальний пошук; статус має чесно показувати baseline.
6. Перевірте без Java та без інтернету після встановлення залежностей. Застосунок і Python-юриметрія мають працювати. Запит до реєстру може показувати мережеву помилку, не вигадані результати.
7. Відкрийте застосунок повторно з тим самим профілем одночасно. Другий процес має повідомити про блокування, не змінюючи базу.

Перший запуск без установлених обов'язкових залежностей потребує доступу до індексу пакетів. Відсутність wheels не обходиться компіляцією або відключенням TLS-перевірки: інсталятор показує помилку, необов'язкові компоненти залишають baseline/browser fallback.
