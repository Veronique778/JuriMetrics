"""«Система» v20.3: Налаштування, Мій акаунт, Керування моделями, Діагностика, Допомога."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

from . import ui_kit as K
from .runtime import profile_root
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED

DEMO_SCENARIO = """Короткий демонстраційний сценарій (8–10 хвилин, без інтернету)

0. Підготовка: «AI-аналітик» → увімкніть «ДЕМО-дані (синтетичні)». На всіх екранах видно позначку ДЕМО —
   це навчальні приклади, а не реальні рішення.
1. Розуміння опису (2 хв). Введіть: «Водій відмовився від проходження огляду, проте відеозапису відмови немає.
   Знайди справи за ч. 1 ст. 130 КУпАП». Вкладка «Розпізнані факти»: норма (частина, стаття, кодекс), факт відмови,
   доказ «відеозапис — відсутній». Покажіть різницю «відсутнє» ≠ «не згадано» ≠ «не досліджено» ≠ «недопустимий».
2. Контекст діалогу (2 хв). «Тепер лише ті, де немає відеозапису» → критерій стає жорстким фільтром (видно в
   «Активних обставинах»). «Порівняй рішення цих судів» → вкладка «Порівняння»: частки, 95% ДІ, поправка Голма,
   примітка «кандидати для експертної перевірки, а не докази порушень». Натисніть «Редагувати» → змініть стан
   відеозапису → «Повторний аналіз».
3. Прозора схожість (1 хв). «Знайдені рішення» → виберіть рядок: складові схожості (норма, факти, докази,
   процесуальний контекст, повнота даних) і окремо — надійність автоматичного розпізнавання рішення.
4. Пошук (1 хв). «Пошук рішень»: номер справи → точний збіг першим; фільтри → «Скинути фільтри»; «Статистика вибірки».
5. Юриметрія (2 хв). Конструктор когорт: КУпАП, 130, ч. 1, перша інстанція → «Сформувати когорту» → група →
   «Обчислити індикатори»: J*, H, D, A з 95% інтервалами (бутстреп), умовами, аналізом чутливості та внеском справ.
   Наголосіть: ваги J* — конвенція; при невиконаних умовах індикатор не показується.
6. Відтворюваність (1 хв). «Пакет відтворюваності (JSON)» → «Перевірити відтворюваність…» → «Відтворено».
7. Обмеження (1 хв). Відкрийте «Допомога → Обмеження»: немає експертно розміченого корпусу реальних рішень, тому
   точність на реальних даних не заявляється; AI — правила, онтологія й статистика, а не мовна модель.

Для показу на реальних даних замість ДЕМО імпортуйте відкритий набір ЄДРСР з data.gov.ua у «Дані та імпорт»."""

LIMITATIONS = [
    'AI — система правил, онтології юридичних понять, пошукових і статистичних алгоритмів (BM25, Random Indexing) та компактної '
    'моделі JM-PairNet для порівнянності пар. Це не навчена велика мовна модель; вона не «розуміє» текст як людина.',
    'Точність розпізнавання на реальних рішеннях не виміряно: у комплекті немає експертно розміченого корпусу реальних рішень. '
    'Інструмент оцінювання (Система → Керування моделями → Незалежне оцінювання) готовий для такого корпусу.',
    'Синтетичні тести перевіряють логіку програми, а не юридичну точність.',
    'Редакції законів програма не завантажує: їх вносить користувач у «Законодавство»; без них зміни закону в когортах не контролюються.',
    'Автоматичне завантаження з reyestr.court.gov.ua не виконується (захист від автоматизованого доступу); дозволено лише HTTPS-завантаження '
    'з data.gov.ua з перевіркою robots.txt.',
    'Індикатори J*, H, D, A — дослідницькі евристики з явними умовами застосування; ваги J* — конвенція, не оцінені параметри.',
    'Розбіжності результатів у схожих справах і між судами — лише кандидати для експертної перевірки, а не докази незаконності чи корупції.',
    'Для PNG-експорту діаграм потрібен необов’язковий пакет Pillow; без нього зберігається SVG. Перетягування файлів — лише з tkinterdnd2.',
]


class SystemPagesMixin:
    # ═════════════════════════════ НАЛАШТУВАННЯ ═════════════════════════════
    def draw_settings(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Налаштування', 'Параметри зберігаються локально у профілі користувача Windows.')
        box = self._block('Інтерфейс', '')
        scale = tk.StringVar(value=str(self.settings.get('font_scale', 1.0)))
        row = tk.Frame(box, bg=PANEL)
        row.pack(anchor='w', pady=4)
        self.lbl(row, 'Масштаб таблиць', size=10, bg=PANEL).pack(side='left')
        ttk.Combobox(row, textvariable=scale, values=['0.9', '1.0', '1.1', '1.25', '1.4'], state='readonly', width=6,
                     style='JM.TCombobox').pack(side='left', padx=8)
        theme = tk.StringVar(value='світла' if self.settings.get('theme') == 'light' else 'темна')
        row2 = tk.Frame(box, bg=PANEL)
        row2.pack(anchor='w', pady=4)
        self.lbl(row2, 'Тема (діє після перезапуску)', size=10, bg=PANEL).pack(side='left')
        ttk.Combobox(row2, textvariable=theme, values=['темна', 'світла'], state='readonly', width=9,
                     style='JM.TCombobox').pack(side='left', padx=8)
        compact = tk.BooleanVar(value=bool(self.settings.get('nav_compact', False)))
        auto = tk.BooleanVar(value=bool(self.settings.get('nav_auto', True)))
        ttk.Checkbutton(box, text='Компактне меню (лише значки)', variable=compact, style='JMP.TCheckbutton').pack(anchor='w')
        ttk.Checkbutton(box, text='Автоматично згортати меню у вузькому вікні', variable=auto, style='JMP.TCheckbutton').pack(anchor='w')
        ui_anim = tk.BooleanVar(value=bool(self.settings.get('ui_anim', True)))
        decor_anim = tk.BooleanVar(value=bool(self.settings.get('decor_anim', True)))
        ttk.Checkbutton(box, text='Плавні переходи та анімації інтерфейсу', variable=ui_anim, style='JMP.TCheckbutton').pack(anchor='w')
        ttk.Checkbutton(box, text='Декоративні анімації (терези на головному екрані)', variable=decor_anim, style='JMP.TCheckbutton').pack(anchor='w')
        box2 = self._block('Конфіденційність', 'Історія, збережене й розмітка зберігаються лише на цьому комп’ютері.')
        ttk.Checkbutton(box2, text='Зберігати історію пошукових запитів', variable=self.history_enabled,
                        style='JMP.TCheckbutton').pack(anchor='w')

        def apply():
            try:
                self.settings['font_scale'] = float(scale.get())
            except ValueError:
                pass
            self.settings['theme'] = 'light' if theme.get() == 'світла' else 'dark'
            self.settings['nav_compact'] = bool(compact.get())
            self.settings['nav_auto'] = bool(auto.get())
            self.settings['ui_anim'] = bool(ui_anim.get())
            self.settings['decor_anim'] = bool(decor_anim.get())
            from . import violet as _vf
            _vf.configure(self.settings)
            self.settings['history_enabled'] = bool(self.history_enabled.get())
            self.save_settings()
            self.nav_compact = self.settings['nav_compact']
            K.configure_styles(self.root, scale=float(self.settings.get('font_scale', 1.0)))
            self._build_nav()
            self.notify('Налаштування збережено.', 'ok')
        self.btn(self.content, 'Зберегти налаштування', apply, primary=True).pack(anchor='w', pady=8)
        box3 = self._block('Обліковий запис', f'Поточний користувач: {self.username if self.user_id else "гість"}.')
        self.btn(box3, 'Мій акаунт (вхід, реєстрація, вихід)', lambda: self.show('account'), small=True).pack(anchor='w')
        self._block('Розташування даних', f'Профіль: {profile_root()}\nБаза AI: {profile_root() / "autonomous_ai.sqlite3"}\n'
                                          f'Стара база: {self.store.local_db}\nРезервні копії: {profile_root() / "backups"}')

    # ═════════════════════════════ АКАУНТ ═════════════════════════════
    def account_action(self, register):
        username = self.local_username.get()
        password = self.local_password.get()
        try:
            uid = self.store.register_user(username, password) if register else self.store.login_user(username, password)
            if uid is None:
                raise ValueError('Логін або пароль неправильний.')
            self._switch_user(uid, username.strip())
        except ValueError as exc:
            self.notify(str(exc), 'error')
        finally:
            self.local_password.set('')

    def logout(self):
        self._switch_user(0, 'Гість')

    def _switch_user(self, uid: int, name: str):
        """Зміна користувача: зберегти чернетку попереднього, скасувати таймери сторінки, не змішувати стани."""
        try:
            self._leave_page()                     # чернетка зберігається для ПОПЕРЕДНЬОГО користувача
        except Exception:  # noqa: BLE001
            pass
        self.tab = ''                              # щоб show() не зберіг вміст старої сторінки вже під новим користувачем
        for w in self.page_host.winfo_children():
            w.destroy()
        self.life.cancel_owner('page')
        # v21 workspaces belong to the previous account: clear cached private records.
        for attr in ('_v21_cancel', '_v22_cancel'):
            ev = getattr(self, attr, None)
            if ev is not None:
                ev.set()
        # A previous user's unfinished research must never appear in the new
        # user's Projects/Research pages. This includes the pre-v21 jurimetry
        # report (which can otherwise be saved again under the wrong user).
        for field in ('_ci_card_id', '_ci_card', '_lab_last', '_lab_built', '_lab_ids_resolve',
                      '_tc_pair', '_jm_report', '_jm_cohort', '_jm_stratum',
                      '_kg_graph', '_kg_pos', '_kg_sel', '_c2_last',
                      'ai_report', '_ai_args', '_ai_stats', '_ai_hits', '_ai_excluded',
                      '_ai_cmp_rows', '_search_rows_by_iid',
                      # v22: приватні результати попереднього акаунта не переносяться
                      '_a22_last', '_a22_draft', '_s22_last', '_s22_ref_id', '_e22_ids', '_e22_source', '_c22_ids', '_a22_hist_ids'):
            if hasattr(self, field):
                setattr(self, field, None)
        self.compare_basket = []
        self.ai_ranked_rows = []
        self.rows = []
        self.case_description = ''
        self.ai_prefill = ''
        self.query.set('')
        self.article.set('')
        self.court_filter.set('')
        self.year_filter.set('')
        self.outcome_filter.set('')
        self.user_id, self.username = int(uid), name
        self._last_page = getattr(self, '_last_page', None)
        self.notify(f'Профіль: {name}' if uid else 'Ви вийшли з акаунта (гостьовий режим).', 'ok')
        self.show('account')

    # ═════════════════════════════ МОДЕЛІ ═════════════════════════════
    def draw_models(self):
        self.draw_lab()
        box = self._block('Семантична модель (Random Indexing)', 'Навчається локально на повних текстах вашої бази (≥ 50 рішень). '
                                                                 'Використовується лише як одна зі складових пошуку.')
        sem = self.ai_engine.indexer.ri
        self.lbl(box, 'Стан: ' + ('навчена' if sem and sem.ready else 'не навчена'), size=10, fg=GREEN if sem and sem.ready else MUTED,
                 bg=PANEL).pack(anchor='w')
        self.btn(box, 'Навчити / оновити', self.ai_train_semantic, small=True).pack(anchor='w', pady=4)
        box2 = self._block('Незалежне оцінювання', 'Метрики показуються лише після фактичного вимірювання на ваших еталонах (JSONL). '
                                                   'Еталони типу synthetic/silver не є оцінкою точності на реальних рішеннях. '
                                                   'Шаблони: docs/evaluation_templates/.')
        row = self.tk.Frame(box2, bg=PANEL)
        row.pack(anchor='w', pady=4)
        self.btn(row, 'Оцінити екстракцію (JSONL)…', lambda: self.run_evaluation('extraction'), small=True, primary=True).pack(side='left')
        self.btn(row, 'Оцінити пошук (JSONL)…', lambda: self.run_evaluation('retrieval'), small=True).pack(side='left', padx=6)
        self.btn(row, 'Історія оцінювань', self.show_evaluations, small=True, kind='ghost').pack(side='left')

    def run_evaluation(self, kind: str):
        name = self.filedialog.askopenfilename(title='Еталонна розмітка (JSONL)', filetypes=[('JSONL', '*.jsonl'), ('JSON', '*.json')])
        if not name:
            return
        eng = self.ai_engine

        def job():
            from jurimetrics_ai.autonomous_engine import evaluation as E
            items = E.load_jsonl(name)
            rep = E.run(eng, extraction=items if kind == 'extraction' else None, retrieval=items if kind == 'retrieval' else None)
            return rep.to_dict()

        def done(d):
            K.show_text_window(self.root, 'Результати оцінювання', json.dumps(d, ensure_ascii=False, indent=2), size='980x700')
        self.jobs.submit('research', job, done, self.job_error('Оцінювання'), label='Незалежне оцінювання')

    def show_evaluations(self):
        try:
            rows = self.ai_engine.storage.evaluations(50)
        except Exception as exc:  # noqa: BLE001
            self.notify(str(exc), 'error')
            return
        text = '\n\n'.join(f'#{r["id"]} · {r["created_at"][:16]} · {r["kind"]}\n' + json.dumps(r.get('metrics'), ensure_ascii=False)[:3000]
                           for r in rows) or 'Оцінювань ще не було.'
        K.show_text_window(self.root, 'Історія оцінювань', text)

    # ═════════════════════════════ ДІАГНОСТИКА ═════════════════════════════
    def draw_diagnostics(self):
        tk = self.tk
        self.heading('Діагностика', 'Цілісність баз, журнал міграцій, резервні копії, фонові задачі, журнали помилок.')
        home = profile_root()
        try:
            status = self.store.audit_database()
            self._block('Стара база (native_records)', f'Цілісність: {status["integrity"]} · записів: {status["records"]} · груп можливих '
                                                       f'дублікатів: {status["duplicate_groups"]} · без посилань: {status["missing_sources"]}')
        except Exception as exc:  # noqa: BLE001
            self._block('Стара база', f'Помилка перевірки: {exc}')
        try:
            from jurimetrics_ai.autonomous_engine.migration import quick_check
            d = self.ai_engine.storage.summary()
            self._block('База AI (autonomous_ai)', f'Цілісність (quick_check): {quick_check(Path(self.ai_engine.storage.path))} · рішень: '
                                                   f'{d["cases"]} · з повним текстом: {d["with_full_text"]} · пакетів імпорту: {d["import_batches"]}')
        except Exception as exc:  # noqa: BLE001
            self._block('База AI', f'Помилка перевірки: {exc}')
        box = self._block('Резервні копії', 'Перед кожною міграцією та імпортом створюється перевірена копія (цілісність, кількість '
                                            'записів, SHA-256). Відновлення виконується під час наступного запуску, ДО відкриття баз.')
        row = tk.Frame(box, bg=PANEL)
        row.pack(anchor='w', pady=4)
        self.btn(row, 'Створити перевірену копію зараз', self.diag_backup_now, small=True, primary=True).pack(side='left')
        self.btn(row, 'Відновити з копії…', self.diag_restore, small=True).pack(side='left', padx=6)
        self.btn(row, 'Резервна копія старої бази', self.backup_workspace, small=True, kind='ghost').pack(side='left')
        try:
            from .recovery_v20_2 import list_backups
            for b in list_backups(home)[:8]:
                self.lbl(box, f'{b["modified"].replace("T", " ")} · {b["name"]} · {b["kind"]} · {b["size"] // 1024} КБ', size=9, fg=MUTED,
                         bg=PANEL).pack(anchor='w')
        except Exception:  # noqa: BLE001
            pass
        try:
            from jurimetrics_ai.autonomous_engine.migration import migration_history
            hist = migration_history(home, 20)
        except Exception:  # noqa: BLE001
            hist = []
        box = self._block('Журнал міграцій та імпортів', f'{len(hist)} останніх записів (файл migrations.jsonl у профілі).')
        for e in hist[:12]:
            col = GREEN if e.get('status') == 'done' else ORANGE if e.get('status') in ('running', 'interrupted') else RED
            self.lbl(box, f'{(e.get("at") or "")[:19].replace("T", " ")} · {e.get("kind")} · {e.get("status")}'
                          + (f' · {e.get("error")[:120]}' if e.get('error') else ''), size=9, fg=col, bg=PANEL).pack(anchor='w')
        jobs = self.jobs.inflight()
        box = self._block('Фонові задачі', 'Постійні робочі потоки: ai, search, research, io, maintenance.')
        for n, j in jobs.items():
            self.lbl(box, f'{n}: подано {j["submitted"]}, завершено {j["finished"]}, відображено {j["dispatched"]}, '
                          f'відкинуто застарілих {j["dropped"]}' + (f' · зараз: {j["running"]}' if j['running'] else ''), size=9,
                     fg=MUTED, bg=PANEL).pack(anchor='w')
        box = self._block('Система', f'Python {sys.version.split()[0]} · {platform.platform()} · Tk {self.root.tk.call("info", "patchlevel")}'
                                     f' · зовнішні AI-сервіси: не використовуються')
        row = tk.Frame(box, bg=PANEL)
        row.pack(anchor='w', pady=4)
        self.btn(row, 'Самоперевірка рушія', self.diag_selftest, small=True).pack(side='left')
        self.btn(row, 'Журнал помилок інтерфейсу', lambda: self._show_log('ui_errors.log'), small=True, kind='ghost').pack(side='left', padx=6)
        self.btn(row, 'Журнал запуску', lambda: self._show_log('native_app_error.log'), small=True, kind='ghost').pack(side='left')
        self.btn(row, 'Відкрити теку профілю', lambda: self._open_folder(home), small=True, kind='ghost').pack(side='left', padx=6)
        self._block('Ручне керування даними', 'Додавання/редагування рішень вручну, журнал дій — у «Дані та імпорт».')
        try:
            events = self.store.audit_events(6)
            if events:
                self._block('Локальний журнал дій', '\n'.join(f'{dt[:16]} · {action} · {detail}' for dt, action, detail in events))
        except Exception:  # noqa: BLE001
            pass

    def draw_admin(self):
        self.draw_diagnostics()

    def diag_backup_now(self):
        eng = self.ai_engine

        def job():
            from jurimetrics_ai.autonomous_engine.migration import verified_backup
            from .shared_corpus import APP_VERSION
            out = [verified_backup(Path(eng.storage.path), profile_root() / 'backups', label='manual', app_version=APP_VERSION)]
            if Path(self.store.local_db).is_file():
                out.append(verified_backup(Path(self.store.local_db), profile_root() / 'backups', label='manual', app_version=APP_VERSION))
            return out

        def done(paths):
            self.notify('Перевірені копії створено: ' + ', '.join(Path(p).name for p in paths), 'ok', seconds=12)
            if self.tab == 'diagnostics':
                self.show('diagnostics')
        self.jobs.submit('io', job, done, self.job_error('Резервна копія'), label='Створення резервної копії')

    def diag_restore(self):
        name = self.filedialog.askopenfilename(title='Резервна копія', initialdir=str(profile_root() / 'backups'),
                                               filetypes=[('SQLite', '*.sqlite3')])
        if not name:
            return
        try:
            from .recovery_v20_2 import schedule_restore
            kind = schedule_restore(profile_root(), name)
        except (OSError, ValueError) as exc:
            self.notify(f'Відновлення: {exc}', 'error')
            return
        self.notify(f'Відновлення бази «{kind}» заплановано на наступний запуск. Поточну версію буде збережено як before_restore_*. '
                    'Перезапустіть програму.', 'warn', seconds=0)

    def diag_selftest(self):
        eng = self.ai_engine
        self.jobs.submit('research', lambda: eng.diagnose(),
                         lambda d: K.show_text_window(self.root, 'Самоперевірка рушія', json.dumps(d, ensure_ascii=False, indent=2)),
                         self.job_error('Самоперевірка'), label='Самоперевірка рушія')

    def _show_log(self, name: str):
        p = profile_root() / 'logs' / name
        try:
            text = p.read_text(encoding='utf-8', errors='replace')[-60000:]
        except OSError:
            text = 'Журнал порожній або відсутній.'
        K.show_text_window(self.root, name, text or 'Журнал порожній.')

    def _open_folder(self, path: Path):
        try:
            if os.name == 'nt':
                os.startfile(str(path))  # noqa: S606
            else:
                self.notify(str(path), 'info')
        except OSError as exc:
            self.notify(str(exc), 'error')

    # ═════════════════════════════ ДОПОМОГА ═════════════════════════════
    def draw_guide(self):
        self.heading('Допомога', 'Що вміє JuriMetrics, як читати результати і чого вони НЕ означають.')
        for title, text in (
            ('AI-аналітик', 'Опишіть справу звичайними словами (українською або російською). AI покаже розпізнані норми, факти, '
                            'учасників і докази (є / відсутні / не згадано / не досліджено / недопустимі), знайде схожі рішення з '
                            'поясненням складових схожості, порівняє суди і покаже статистику з n та інтервалами. Уточнення в '
                            'діалозі («тепер лише ті, де …») стають критеріями відбору; активні обставини можна редагувати.'),
            ('Пошук рішень', 'Номер справи, ID документа, слова або опис обставин — режим визначається автоматично. Точні збіги '
                             'показуються першими. «Статистика вибірки» рахує всі знайдені рішення, а не лише сторінку.'),
            ('Юриметрія', 'Конструктор когорт формує зіставні групи (норма + інстанція + редакція). Індикатори J*, H, D, A — з '
                          'визначеннями, умовами, бутстреп-інтервалами, чутливістю, внеском справ і пакетом відтворюваності.'),
            ('Карта розбіжностей', 'Пари дуже схожих рішень з різними результатами та суди, що відрізняються від решти групи, з '
                                   'перевіркою змішувальних чинників (рік, склад справ, редакція, повнота даних).'),
            ('Дані та імпорт', 'Законні джерела, класи даних, контроль якості, журнал походження кожного запису, резервні копії.'),
            ('Гарячі клавіші', 'Ctrl+Enter — надіслати запит AI; Ctrl+F — пошук; Ctrl+O — імпорт; Ctrl+E — експорт результатів пошуку; '
                               'Ctrl+1…7 — розділи; F1 — довідка. Копіювання/вставлення працює в будь-якій розкладці клавіатури.')):
            self._block(title, text)
        box = self._block('Демонстраційний сценарій для наукової презентації', '')
        t = K.text_box(box, height=18)
        t.insert('1.0', DEMO_SCENARIO)
        t.configure(state='disabled')
        box = self._block('Обмеження (чесно)', '')
        for x in LIMITATIONS:
            self.lbl(box, '• ' + x, size=9, fg=INK, bg=PANEL, wraplength=980, justify='left').pack(anchor='w', pady=1)
        try:
            from .ai_lab import AILabMixin
            AILabMixin.draw_guide(self)
        except Exception:  # noqa: BLE001
            pass
