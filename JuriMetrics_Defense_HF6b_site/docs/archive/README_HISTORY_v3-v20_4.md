# JuriMetrics 20.4 · Legal Reasoning & Evidence Verification

**Почніть з [README_V20_4_UK.md](README_V20_4_UK.md)** — що нового, як формулювати запити з обов’язковими умовами. Встановлення — як у [README_V20_3_UK.md](README_V20_3_UK.md). Запуск: `START_JURIMETRICS.bat`. Тести: `RUN_TESTS_V20_4_WINDOWS.bat`. Зміни: [CHANGELOG_V20_4.md](CHANGELOG_V20_4.md).

---

# JuriMetrics 20.3 · Research Intelligence

**Почніть з [README_V20_3_UK.md](README_V20_3_UK.md)** — встановлення, оновлення, структура. Запуск: `START_JURIMETRICS.bat`. Тести: `RUN_TESTS_V20_3_WINDOWS.bat`. Зміни: [CHANGELOG_V20_3.md](CHANGELOG_V20_3.md).

Старі звіти, запускачі v10–v17 і тести попередніх версій — в окремому архіві `JuriMetrics_v20_3_ARCHIVE_legacy.zip`.

---

# JuriMetrics Desktop 19 — Research Edition

**[Почни з README_V19_DESKTOP.md](README_V19_DESKTOP.md).**

**Нативна Windows-програма, не сайт у вікні:** `START_JURIMETRICS.bat`.

PDF/DOCX/XLSX залежності: `INSTALL_JURIMETRICS_EXPORT_WINDOWS.bat`. Windows EXE: `BUILD_JURIMETRICS_NATIVE_EXE_WINDOWS.bat`.

Повний архів зберігає стару Django-частину і історичну документацію.

---

# JuriMetrics v18.1 — AI Case Analyst (Windows Desktop)

**Почати:** [AI_ANALYSIS_START_HERE.md](AI_ANALYSIS_START_HERE.md) — аналіз опису справи, графіки, локальний звіт, чесний режим AI.

# JuriMetrics — Windows desktop v18

**Почніть з файлу [README_V18_DESKTOP.md](README_V18_DESKTOP.md).**

- `START_JURIMETRICS.bat` — нативний Windows застосунок (Tkinter). Не потребує Django, Java, WebView2 або браузера.
- `START_JURIMETRICS_ADVANCED.bat` — повний застосунок v17.1 (pywebview + Django, AI та Java опційно), з окремими вимогами до встановлення.
- `BUILD_JURIMETRICS_NATIVE_EXE_WINDOWS.bat` — створення `.exe` автономної версії на Windows.
- `DIAGNOSE_NATIVE_WINDOWS.bat` — перевірка автономного запуску.

Демонстраційні матеріали чітко позначено. Програмний аналіз судових рішень не є юридичним висновком.

---

## Previous versions and research documentation

# JuriMetrics — Custom Neural Engine (v17.1 source update)

**Start here:** [START_HERE_WINDOWS_V17_1.md](START_HERE_WINDOWS_V17_1.md)

**Implementation and checks:** [docs/IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md).
The custom text encoder trains locally from random weights. Until reviewed data
and held-out evaluation are available, search explicitly uses a local baseline.
Linux checks are recorded separately from Windows validation still to be run.

For Windows: unpack the complete project, double-click `START_JURIMETRICS.bat`, or run `./START_JURIMETRICS.bat` in the project PowerShell. A browser fallback is available through `START_IN_BROWSER.bat`.

JuriMetrics contains a Django web interface, local search, user history, scientific modules, optional local Java analytics and an Android Studio client. Legal analysis is exploratory and should not be treated as a judicial conclusion. Preliminary cards and synthetic demos are not verified decisions.
