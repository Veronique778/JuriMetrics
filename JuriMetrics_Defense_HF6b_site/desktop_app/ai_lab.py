"""Лабораторія нового AI (розмітка пар без результатів, навчання JM-PairNet, версії моделей),
а також історія запитів AI та збережене в особистому кабінеті."""
from __future__ import annotations

import json

from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, SURFACE  # єдина тема (v20.3)


class AILabMixin:
    # ───────────────────────────── лабораторія ─────────────────────────────
    def draw_lab(self):
        self.heading('Наукова лабораторія — власна нейромережа JM-PairNet',
                     'Модель вчиться оцінювати ПОРІВНЯННІСТЬ пари справ (не прогнозує рішення) лише на перевіреній експертній розмітці. '
                     'Результат справи при розмітці приховано. Без готової моделі всі інші функції AI працюють штатно.')
        eng = self.ai_engine
        st = eng.storage
        anns = st.annotations()
        mine = [a for a in anns if a['user_id'] == self.user_id] if self.user_id else []
        models = st.models()
        active = st.active_model()
        from jurimetrics_ai.autonomous_engine.training import READINESS
        self._block('Стан', f'Розмічених пар (усі акаунти): {len(anns)} · ваших: {len(mine)} · версій моделі: {len(models)} · '
                            f'активна: {(active or {}).get("version") or "немає"}\n'
                            f'Критерії готовності: ≥{READINESS["min_pairs"]} пар, ≥{READINESS["min_cases"]} справ, тест ≥{READINESS["min_test_pairs"]} пар, '
                            f'AUC ≥ {READINESS["min_test_auc"]}, статистично краще за базові методи (парний бутстреп).')
        if not self.user_id:
            self._notice('Для розмітки та навчання увійдіть до локального акаунта (мітки прив’язуються до анотатора).')
            self.btn(self.content, 'Відкрити акаунт', lambda: self.show('account'), primary=True).pack(anchor='w')
        else:
            row = self.tk.Frame(self.content, bg=BG)
            row.pack(anchor='w', pady=6)
            self.btn(row, 'Розмічати пари', self.lab_annotate, primary=True).pack(side='left')
            self.btn(row, 'Навчити JM-PairNet', self.lab_train).pack(side='left', padx=6)
            self.btn(row, 'Експорт розмітки (JSONL)', self.lab_export).pack(side='left')
            self.btn(row, 'Імпорт розмітки', self.lab_import).pack(side='left', padx=6)
            row2 = self.tk.Frame(self.content, bg=BG)
            row2.pack(anchor='w', pady=4)
            self.btn(row2, 'Черга з кандидатів v19 (226 пар)', self.lab_seed_queue).pack(side='left')
            self.btn(row2, 'Стара лабораторія v19', self.lab_legacy).pack(side='left', padx=6)
        if models:
            tree = self._ai_tree(self.content, [('id', '#', 40), ('ver', 'Версія', 130), ('status', 'Статус', 80), ('auc', 'AUC тест', 70),
                                                ('base', 'Найкращий базовий', 150), ('diff', 'Δ AUC (95% ДІ)', 150), ('why', 'Готовність', 360)])
            for m in models[:30]:
                t = m['metrics'].get('test') or {}
                vb = t.get('vs_best_baseline') or {}
                tree.insert('', 'end', iid=str(m['id']), values=(
                    m['id'], m['version'], m['status'], (t.get('model') or {}).get('auc', '—'),
                    f'{vb.get("baseline", "—")} {(t.get(vb.get("baseline", ""), {}) or {}).get("auc", "")}',
                    f'{vb.get("auc_diff", "—")} {vb.get("ci95", "")}', '; '.join(m['metrics'].get('reasons', []))[:300]))
            bar = self.tk.Frame(self.content, bg=BG)
            bar.pack(anchor='w', pady=4)
            self.btn(bar, 'Активувати вибрану (лише готову)', lambda: self.lab_activate(tree)).pack(side='left')
            self.btn(bar, 'Вимкнути модель', self.lab_deactivate).pack(side='left', padx=6)
            self.btn(bar, 'Звіт оцінювання', lambda: self.lab_report(tree)).pack(side='left')
        else:
            self._notice('Навченої моделі ще немає. Це чесний стан: перевіреного корпусу розмічених пар поки недостатньо. '
                         '100 реєстрових кандидатів і 226 запропонованих пар з v19 не є перевіреними мітками і не використовуються як істина.')

    def lab_legacy(self):
        from .native_panels import NativePanels
        for w in self.content.winfo_children():
            w.destroy()
        NativePanels.draw_lab(self)
        self.btn(self.content, '← Повернутися до JM-PairNet', lambda: self.show('models'), small=True).pack(anchor='w', pady=6)
        self._notice('Це стара (v19) експериментальна логістична модель. Новий AI її не використовує.')

    def lab_annotate(self):
        from jurimetrics_ai.autonomous_engine.annotation import propose_pairs, pair_view
        eng = self.ai_engine
        pairs = propose_pairs(eng.storage, eng.indexer, user_id=self.user_id, n=25)
        if not pairs:
            self.messagebox.showinfo('Розмітка', 'Немає пар для розмітки: потрібні справи з повним текстом і підтвердженим джерелом '
                                                 '(статус «є посилання» або краще) в межах однієї статті.')
            return
        self.lab_open_pairs(pairs)

    def lab_open_pairs(self, pairs: list[dict]):
        """Вікно сліпої розмітки (результати приховано) для заданих пар {'a', 'b', 'mode'}."""
        self._lab_pairs, self._lab_idx = pairs, 0
        tk = self.tk
        win = tk.Toplevel(self.root)
        win.title('Розмітка пар — результати приховано')
        win.geometry('1250x780')
        win.configure(bg=BG)
        self._lab_win = win
        head = tk.Frame(win, bg=BG)
        head.pack(fill='x', padx=12, pady=6)
        self._lab_head = self.lbl(head, '', fg=CYAN, size=11, weight='bold')
        self._lab_head.pack(anchor='w')
        body = tk.Frame(win, bg=BG)
        body.pack(fill='both', expand=True, padx=12)
        self._lab_texts = []
        for side in ('А', 'Б'):
            col = tk.Frame(body, bg=BG)
            col.pack(side='left', fill='both', expand=True, padx=4)
            lab = self.lbl(col, side, fg=MUTED, size=10, wraplength=580, justify='left')
            lab.pack(anchor='w')
            t = self._ai_text(col)
            self._lab_texts.append((lab, t))
        form = tk.Frame(win, bg=BG)
        form.pack(fill='x', padx=12, pady=8)
        self._lab_vars = {k: tk.IntVar(value=-1) for k in ('comparability', 'facts', 'evidence', 'procedure', 'norm_same')}
        for key, title, opts in (('comparability', 'Порівнянність*', ((0, 'непорівнянні'), (1, 'частково'), (2, 'порівнянні'))),
                                 ('facts', 'Факти', ((0, 'різні'), (1, 'частково'), (2, 'схожі'))),
                                 ('evidence', 'Докази', ((0, 'різні'), (1, 'частково'), (2, 'схожі'))),
                                 ('procedure', 'Процедура', ((0, 'різна'), (1, 'частково'), (2, 'схожа'))),
                                 ('norm_same', 'Та сама норма', ((0, 'ні'), (1, 'так')))):
            r = tk.Frame(form, bg=BG)
            r.pack(side='left', padx=10)
            self.lbl(r, title, fg=MUTED, size=9).pack(anchor='w')
            for val, cap in opts:
                tk.Radiobutton(r, text=cap, value=val, variable=self._lab_vars[key], bg=BG, fg=INK, selectcolor=SURFACE,
                               activebackground=BG, activeforeground=INK).pack(anchor='w')
        btns = tk.Frame(win, bg=BG)
        btns.pack(fill='x', padx=12, pady=6)
        self._lab_note = tk.StringVar()
        self._entry(btns, self._lab_note, width=60).pack(side='left', ipady=6)
        self.btn(btns, 'Зберегти й далі', self._lab_save_next, primary=True).pack(side='left', padx=8)
        self.btn(btns, 'Пропустити', self._lab_next).pack(side='left')
        self._lab_show()

    def _lab_show(self):
        from jurimetrics_ai.autonomous_engine.annotation import pair_view
        p = self._lab_pairs[self._lab_idx]
        v = pair_view(self.ai_engine.storage, p['a'], p['b'])
        self._lab_head.configure(text=f'Пара {self._lab_idx + 1} з {len(self._lab_pairs)} · відбір: {p["mode"]} · результат і резолютивну '
                                      'частину приховано, щоб мітка не залежала від них')
        for (lab, t), side in zip(self._lab_texts, (v['a'], v['b'])):
            n = side['norm'] or {}
            lab.configure(text=f'№ {side["case_number"]} · {side["court"]} · {side["date"]} · ст. {n.get("article", "?")} '
                               f'ч. {n.get("part") or "?"} · дані: {side["verification"]}')
            t.configure(state='normal')
            t.delete('1.0', 'end')
            t.insert('end', side['text'])
            t.configure(state='disabled')
        for var in self._lab_vars.values():
            var.set(-1)
        self._lab_note.set('')

    def _lab_save_next(self):
        vals = {k: v.get() for k, v in self._lab_vars.items()}
        if vals['comparability'] < 0:
            self.messagebox.showwarning('Розмітка', 'Оберіть порівнянність (обов’язково).', parent=self._lab_win)
            return
        p = self._lab_pairs[self._lab_idx]
        self.ai_engine.storage.upsert_annotation(self.user_id, p['a'], p['b'], comparability=vals['comparability'],
                                                 **{k: (v if v >= 0 else None) for k, v in vals.items() if k != 'comparability'},
                                                 note=self._lab_note.get())
        self._lab_next()

    def _lab_next(self):
        self._lab_idx += 1
        if self._lab_idx >= len(self._lab_pairs):
            self.messagebox.showinfo('Розмітка', 'Пакет пар завершено. Дякуємо!', parent=self._lab_win)
            self._lab_win.destroy()
            self.show('models')
            return
        self._lab_show()

    def lab_train(self):
        eng = self.ai_engine
        uid = self.user_id

        def job():
            from jurimetrics_ai.autonomous_engine.training import train_and_evaluate
            return train_and_evaluate(eng.storage, eng.onto, user_id=uid, progress=self._ai_progress)

        def done(rep):
            msg = ('Модель ГОТОВА (можна активувати).' if rep.get('ready') else 'Модель НЕ готова для використання в пошуку.') + '\n\n'
            msg += '\n'.join(rep.get('reasons', []))
            if rep.get('test'):
                t = rep['test']
                msg += f'\n\nТест: AUC моделі {t.get("model", {}).get("auc")}; ' + ', '.join(
                    f'{k}: {v.get("auc")}' for k, v in t.items() if k not in ('model', 'vs_best_baseline'))
            self.messagebox.showinfo('Навчання JM-PairNet', msg)
            self.show('models')

        self._ai_run_bg('Навчання JM-PairNet', job, done)

    def lab_activate(self, tree):
        sel = tree.selection()
        if not sel:
            return
        mid = int(sel[0])
        m = next((x for x in self.ai_engine.storage.models() if x['id'] == mid), None)
        if not m or not m['metrics'].get('ready'):
            self.messagebox.showwarning('Модель', 'Активувати можна лише модель, що пройшла перевірку готовності.')
            return
        self.ai_engine.storage.set_model_status(mid, 'active')
        self.ai_engine._ranker_cache = None
        self.show('models')

    def lab_deactivate(self):
        a = self.ai_engine.storage.active_model()
        if a:
            self.ai_engine.storage.set_model_status(a['id'], 'retired')
            self.ai_engine._ranker_cache = None
        self.show('models')

    def lab_report(self, tree):
        sel = tree.selection()
        if not sel:
            return
        m = next((x for x in self.ai_engine.storage.models() if x['id'] == int(sel[0])), None)
        if m:
            top = self.tk.Toplevel(self.root)
            top.title(f'Оцінювання JM-PairNet v{m["version"]}')
            top.geometry('820x620')
            top.configure(bg=BG)
            t = self._ai_text(top)
            t.insert('end', json.dumps({k: v for k, v in m['metrics'].items() if k != 'fit'}, ensure_ascii=False, indent=2))

    def lab_export(self):
        name = self.filedialog.asksaveasfilename(title='Експорт розмітки', defaultextension='.jsonl', filetypes=[('JSONL', '*.jsonl')])
        if name:
            from jurimetrics_ai.autonomous_engine.annotation import export_annotations
            n = export_annotations(self.ai_engine.storage, name, self.user_id)
            self.status.set(f'Експортовано пар: {n}')

    def lab_import(self):
        name = self.filedialog.askopenfilename(title='Імпорт розмітки', filetypes=[('JSONL', '*.jsonl')])
        if name:
            from jurimetrics_ai.autonomous_engine.annotation import import_annotations
            try:
                r = import_annotations(self.ai_engine.storage, name, self.user_id)
            except (OSError, ValueError) as exc:
                self.messagebox.showerror('Імпорт розмітки', str(exc))
                return
            self.messagebox.showinfo('Імпорт розмітки', f'Імпортовано: {r["imported"]}; не знайдено справ: {r["unresolved"]}')
            self.show('models')

    def lab_seed_queue(self):
        seed = self.store.root / 'data' / 'legal_ai_seed'
        if not seed.is_dir():
            self.messagebox.showinfo('Кандидати v19', 'Файли кандидатів не знайдено.')
            return
        if not self.messagebox.askyesno('Кандидати v19', 'Додати 100 реєстрових кандидатів як метадані (без повних текстів, неперевірені) і '
                                                         '226 пар як ЧЕРГУ на розмітку? Вони НЕ стануть навчальними мітками.'):
            return
        eng = self.ai_engine
        uid = self.user_id

        def job():
            from jurimetrics_ai.autonomous_engine.annotation import import_seed_candidates, seed_queue
            r = import_seed_candidates(eng.storage, eng.indexer, seed, uid)
            q = seed_queue(eng.storage)
            return r, sum(1 for x in q if x['ready_for_labeling'])

        def done(res):
            r, ready = res
            self.messagebox.showinfo('Кандидати v19', f'{r["note"]}\nДодано/оновлено справ: {r["import"]["added"]}/{r["import"]["updated"]}; '
                                                       f'пар у черзі: {r["queued_pairs"]}; готових до розмітки (є повні тексти): {ready}.\n'
                                                       'Відкрийте посилання на реєстр, імпортуйте повні тексти — після цього пари стануть доступні.')
            self.show('models')

        self._ai_run_bg('Додаю кандидатів v19', job, done)

    # ───────────────────────────── історія і акаунт ─────────────────────────────
    def ai_history_block(self):
        try:
            hist = self.ai_engine.storage.prompt_history(self.user_id, 300)
        except Exception as exc:  # noqa: BLE001
            self._notice(f'Історія AI недоступна: {exc}')
            return
        self.lbl(self.content, 'Запити до нового AI (подвійний клік — відкрити діалог)', fg=CYAN, size=12, weight='bold').pack(anchor='w', pady=(0, 6))
        holder = self.tk.Frame(self.content, bg=BG, height=260)
        holder.pack(fill='x', pady=(0, 14))
        holder.pack_propagate(False)
        tree = self._ai_tree(holder, [('when', 'Коли', 140), ('session', 'Діалог', 200), ('prompt', 'Запит', 520)])
        for h in hist:
            tree.insert('', 'end', iid=f'{h["id"]}', values=(h['created_at'][:16].replace('T', ' '), f'#{h["session_id"]} {h["title"][:30]}',
                                                              h['content'][:160].replace('\n', ' ')))

        def open_(_):
            sel = tree.selection()
            if sel:
                h = next(x for x in hist if str(x['id']) == sel[0])
                self._ai_state()
                self._ai_session = h['session_id']
                self._ai_session_user = self.user_id
                self.show('ai')
        tree.bind('<Double-1>', open_)

    def draw_account(self):
        from .native_panels import NativePanels
        NativePanels.draw_account(self)
        if not self.user_id:
            return
        st = self.ai_engine.storage
        items = st.saved_items(self.user_id)
        sessions = st.sessions(self.user_id)
        box = self._block('ШІ: діалоги та збережене',
                          f'Діалогів: {len(sessions)} · збережених елементів: {len(items)}. Дані видно лише цьому акаунту. '
                          'Подвійний клік — відкрити (аналіз — у «ШІ · Аналіз», справа — картка).')
        self._saved_items = items
        if items:
            tree = self._ai_tree(box, [('id', '#', 50), ('kind', 'Тип', 90), ('when', 'Збережено', 140), ('title', 'Назва', 520)],
                                 height=min(8, len(items)))
            kinds = {'analysis': 'аналіз', 'case': 'справа', 'comparison': 'порівняння', 'report': 'звіт', 'search': 'пошук'}
            for it in items[:300]:
                tree.insert('', 'end', iid=str(it['id']), values=(it['id'], kinds.get(it['kind'], it['kind']),
                                                                  it['created_at'][:16].replace('T', ' '), it['title'][:120]))
            tree.bind('<Double-1>', lambda e, t=tree: t.selection() and self.account_open_saved(int(t.selection()[0])))
        row = self.tk.Frame(box, bg=PANEL)
        row.pack(anchor='w', pady=6)
        self.btn(row, 'Видалити мою історію AI', self.account_clear_ai, small=True).pack(side='left')

    def account_open_saved(self, item_id: int | None = None):
        st = self.ai_engine.storage
        if item_id is None:
            items = [i for i in st.saved_items(self.user_id) if i['kind'] == 'analysis']
            if not items:
                self.notify('Збережених аналізів ще немає.', 'info')
                return
            item_id = items[0]['id']
        it = st.saved_item(self.user_id, item_id)
        if not it:
            self.notify('Елемент не знайдено або він належить іншому акаунту.', 'warn')
            return
        if it['kind'] == 'case':
            cid = (it.get('payload') or {}).get('case_id')
            if cid:
                self.open_case_card(int(cid))
            return
        ctl = self._ai_ctl()
        state = ctl.state(self.user_id)
        state.last = it['payload']
        state.session_id = None
        self.show('ai')

    def account_clear_ai(self):
        if not self.messagebox.askyesno('Історія AI', 'Архівувати всі ваші діалоги з AI? (збережені елементи залишаться)'):
            return
        st = self.ai_engine.storage
        for s in st.sessions(self.user_id, limit=100000):
            st.archive_session(s['id'], self.user_id)
        self._ai_state()
        self._ai_session = None
        self.show('account')

    # ───────────────────────────── довідка ─────────────────────────────
    def draw_guide(self):
        from .native_panels import NativePanels
        NativePanels.draw_guide(self)
        self._block('JuriMetrics 22 — з чого почати',
                    '1) «Імпорт ЄДРСР»: завантажте в браузері офіційний архів відкритих даних (dsa.court.gov.ua → відкриті дані) і '
                    'імпортуйте його; прив’яжіть тексти або завантажте їх для вибірки; натисніть «Обробити тексти». 2) «AI-аналітик»: '
                    'питайте звичайною мовою — відповідь містить умови, вибірку, статистику з довірчими інтервалами й позначку, що '
                    'невідомо. 3) «База судових рішень» і «Якість бази даних»: перевіряйте та виправляйте автоматичні результати. '
                    '4) «Схожість і калібрування», «Невизначеність (JUI)», «Таблиці та експорт» — для наукової роботи. Статуси тверджень: '
                    'стверджується, заперечується, спірне, підтверджується доказами, встановлено судом, суд не встановив, невідомо. '
                    'Документація: docs/v22/.')
        self._block('Новий AI v20 — коротко',
                    '1) «ШІ · Аналіз»: опишіть справу звичайними словами (українською, російською чи англійською). '
                    '2) AI покаже, що зрозумів, поставить уточнення, знайде схожі рішення з поясненням, порівняє їх за 12 критеріями, '
                    'покаже аргументи, цитати з рішень і статистику з n. 3) Дані: «Мої дані» → імпорт рішень з законних джерел. '
                    '4) Документація: docs/ENGINE_ARCHITECTURE_V20.md і docs/autonomous_engine/. Це аналітична довідка, не юридична консультація.')
