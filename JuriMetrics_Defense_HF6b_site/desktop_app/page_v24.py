"""JuriMetrics V24 — Violet Flow: нативні сторінки (Tkinter).

  * «AI Training Center» (train24) — керування JM-Neural / JM-FactLaw: активна модель, версії, метрики, графік втрат,
    ресурси CPU/GPU/RAM, фонове навчання з зупинкою, оцінювання, порівняння, активація, експорт звіту;
  * «Розуміння запиту» (semantic24) — побутовий опис → юридично значущі факти → гіпотези статей → уточнювальні запитання;
  * «Формули й розрахунки» (science24) — прозорий розрахунок наукових показників (формула, змінні, проміжні значення).
Усі показники — з реальних файлів/процесів; відсутні значення показуються як «Немає даних». Довгі операції — у фонових потоках.
Статус: код синтаксично перевірено, логіку ядра протестовано; візуальну перевірку Tk виконано НЕ було (немає Tk у середовищі розробки).
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from tkinter import filedialog

from . import ui_kit as K
from . import violet as V
from . import violet_core as C
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

NO_DATA = 'Немає даних'


def _pct(v, digits=1):
    return NO_DATA if v is None else f'{v * 100:.{digits}f}%'


def _num(v, digits=3):
    return NO_DATA if v is None else (f'{v:.{digits}f}' if isinstance(v, float) else f'{v:,}'.replace(',', ' '))


class V24PagesMixin:
    # ═══════════════════════════ AI Training Center ═══════════════════════════
    def _t24_state(self) -> dict:
        st = getattr(self, '_t24', None)
        if st is None:
            st = self._t24 = {'q': queue.Queue(), 'stop': threading.Event(), 'running': False, 'runs': [], 'log': [], 'kind': None,
                              'epoch': None, 'last': None}
        return st

    def _t24_kind(self) -> str:
        return 'neural' if self._t24_sel.get().startswith('JM-Neural') else 'factlaw'

    def draw_train24(self):
        tk, ttk = self.tk, self.ttk
        from jurimetrics_ai.legal24 import training_center as T
        st = self._t24_state()
        self.heading('AI Training Center',
                     'Керування локальними моделями JM-Neural і JM-FactLaw. Усі числа — з файлів моделей і реальних процесів; '
                     'якщо даних немає, показано «Немає даних». Платних API не використовується.')
        top = self._v23_row()
        self.lbl(top, 'Модель:', size=9, fg=MUTED).pack(side='left')
        self._t24_sel = ttk.Combobox(top, values=[f'{v["title"]} — {v["task"]}' for v in T.KINDS.values()], state='readonly', width=72)
        self._t24_sel.current(0 if (st['kind'] or 'neural') == 'neural' else 1)
        self._t24_sel.pack(side='left', padx=6)
        self._t24_sel.bind('<<ComboboxSelected>>', lambda e: self._t24_refresh())
        # активна модель (текстовий блок без «карток»)
        self._t24_active = self.lbl(self.content, '', size=10, fg=INK, justify='left', anchor='w', wraplength=1000)
        self._t24_active.pack(anchor='w', fill='x', pady=(8, 2))
        self._t24_note = self.lbl(self.content, '', size=9, fg=ORANGE, justify='left', anchor='w', wraplength=1000)
        self._t24_note.pack(anchor='w', fill='x')
        # ресурси
        rr = self._v23_row()
        self._t24_res = {}
        for key, cap in (('cpu', 'CPU'), ('ram', 'RAM'), ('gpu', 'GPU')):
            box = tk.Frame(rr, bg=BG)
            box.pack(side='left', padx=(0, 22))
            lab = self.lbl(box, f'{cap}: {NO_DATA}', size=9, fg=MUTED)
            lab.pack(anchor='w')
            bar = V.FlowProgress(box, self.life, height=4, width=170, bg=C.ELEVATED2, color=C.SOFT_VIOLET)
            bar.pack(anchor='w', pady=(2, 0))
            self._t24_res[key] = (lab, bar)
        # графік втрат
        self.lbl(self.content, 'Training / validation loss (останній запуск)', size=9, fg=MUTED).pack(anchor='w', pady=(10, 2))
        self._t24_chart = V.LossChart(self.content, self.life, height=190, bg=C.SURFACE)
        self._t24_chart.pack(fill='x')
        # прогрес навчання
        pr = self._v23_row()
        self._t24_prog = V.FlowProgress(pr, self.life, height=6, width=420, bg=C.ELEVATED2, color=C.PURPLE)
        self._t24_prog.pack(side='left')
        self._t24_status = self.lbl(pr, 'Навчання не запущено.', size=9, fg=MUTED)
        self._t24_status.pack(side='left', padx=10)
        # кнопки
        b = self._v23_row()
        self._t24_btn_start = self.btn(b, '▶ Почати навчання', self._t24_start, primary=True,
                                       tooltip='Навчання у фоні; активна модель не змінюється, поки нова не пройде критерії й не буде не гіршою')
        self._t24_btn_start.pack(side='left')
        self._t24_btn_stop = self.btn(b, '■ Зупинити', self._t24_stop, tooltip='Зупиняє на межі наступної епохи; активна модель не змінюється')
        self._t24_btn_stop.pack(side='left', padx=6)
        for cap, fn, tip in (('Перевірити датасет', self._t24_check, 'Лічильники й придатність реальних даних без навчання'),
                             ('Оцінити модель', self._t24_eval, 'Повторне оцінювання активної моделі на відтвореному поділі'),
                             ('Порівняти моделі', self._t24_compare, 'За збереженими метриками версій (виділіть кілька або жодної — усі)'),
                             ('Активувати вибрану', self._t24_activate, 'Лише версії, що пройшли критерії; із резервною копією active.json'),
                             ('Вимкнути модель', self._t24_deactivate, 'Знімає активність (резервна копія active.json зберігається)'),
                             ('Експортувати звіт…', self._t24_export, 'Markdown-звіт про всі версії обох моделей')):
            self.btn(b, cap, fn, tooltip=tip).pack(side='left', padx=6)
        self.lbl(self.content, 'Відновлення перерваного навчання алгоритм JM-Neural не підтримує (немає проміжних чекпоінтів): після зупинки '
                 'навчання починається спочатку. Збережені версії моделей — у таблиці нижче.', size=8, fg=MUTED, wraplength=1000,
                 justify='left').pack(anchor='w')
        # таблиця версій
        self.lbl(self.content, 'Версії та історія експериментів', size=11, weight='bold').pack(anchor='w', pady=(12, 2))
        self._t24_tv = K.tree(self.content, [('id', 'Версія', 170), ('act', 'Активна', 70), ('date', 'Створено', 140), ('docs', 'Док.', 70),
                                             ('cls', 'Класів', 60), ('ntest', 'n тест', 60), ('acc', 'Accuracy (95 % ДІ)', 190),
                                             ('f1', 'macro-F1', 80), ('ece', 'ECE', 70), ('status', 'Статус', 90)], height=7,
                              selectmode='extended')
        self._t24_log = self._txt22(self.content, height=11)
        self._t24_refresh()
        self.life.after(250, self._t24_poll, owner='page')
        self.life.after(100, self._t24_res_tick, owner='page')

    # ── оновлення відображення ──
    def _t24_refresh(self):
        from jurimetrics_ai.legal24 import training_center as T
        kind = self._t24_kind()
        st = self._t24_state()
        st['kind'] = kind
        prof = self.corpus22.profile_dir
        vs = T.list_versions(prof, kind)
        mod = T.KINDS[kind]['module']
        s = mod.status(prof)
        title = T.KINDS[kind]['title']
        try:
            from jurimetrics_ai.legal24.model_state import model_state
            ms = model_state(prof, kind)
            s = dict(s, note=f'Стан: {ms["label"]}. {ms.get("reason") or ""} {s.get("note", "")}'.strip())
        except Exception as e:  # noqa: BLE001
            ms = {'state': 'corrupted'}
            s = dict(s, note=f'Стан не визначено: {e}')
        am = T.active_metrics(prof, kind)
        if am and ms.get('state') == 'active':
            self._t24_active.configure(text=(
                f'{title}: активна {am["model_id"]} · навчальних документів {_num(am["n_docs"])} · класів {_num(am["classes"])} · '
                f'accuracy {_pct(am["accuracy"])} (95 % ДІ {_pct(am["accuracy_ci_lo"])}–{_pct(am["accuracy_ci_hi"])}, n тест = {_num(am["n_test"])}) · '
                f'macro-F1 {_num(am["macro_f1"])} · ECE {_num(am["ece"])} · створено {am["created_at"] or NO_DATA}'), fg=INK)
            self._t24_note.configure(text='')
        else:
            self._t24_active.configure(text=f'{title}: активної моделі немає. {s.get("note", "")}', fg=ORANGE)
            hint = ''
            for v in vs:
                if not v.get('broken') and v.get('source_policy') != 'official_fulltext_verified_v1':
                    hint = ('Знайдені версії створені до політики «лише офіційні повні тексти» (у meta.json немає source_policy), тому не '
                            'використовуються: походження їхніх навчальних документів неможливо підтвердити. Натисніть «Почати навчання» '
                            '— нова модель навчиться на перевірених даних; стару система не видаляє.')
                    break
            self._t24_note.configure(text=hint)
        for i in self._t24_tv.get_children():
            self._t24_tv.delete(i)
        for v in vs:
            if v.get('broken'):
                self._t24_tv.insert('', 'end', iid=v['model_id'], values=(v['model_id'], '—', '—', '—', '—', '—', 'пошкоджено', '—', '—', '—'))
                continue
            acc = NO_DATA if v['accuracy'] is None else f'{_pct(v["accuracy"])} ({_pct(v["accuracy_ci_lo"])}–{_pct(v["accuracy_ci_hi"])})'
            self._t24_tv.insert('', 'end', iid=v['model_id'], values=(
                v['model_id'], 'так' if v['active'] else 'ні', v['created_at'] or NO_DATA, _num(v['n_docs']), _num(v['classes']),
                _num(v['n_test']), acc, _num(v['macro_f1']), _num(v['ece']), v['status'] or NO_DATA))
        # графік: живий запуск, інакше — історія активної / останньої версії
        series = {}
        if st['running'] and st['runs']:
            series = self._t24_series(st['runs'][-1])
        else:
            src = am or next((v for v in reversed(vs) if not v.get('broken') and v.get('train_loss')), None)
            if src and src.get('train_loss'):
                series = {'train': src['train_loss'], 'val': src['val_loss'] or []}
        self._t24_chart.set(series)
        self._t24_btn_stop.configure(state='normal' if st['running'] else 'disabled')
        self._t24_btn_start.configure(state='disabled' if st['running'] else 'normal')

    @staticmethod
    def _t24_series(run: list) -> dict:
        return {'train': [h['train_loss'] for h in run if 'train_loss' in h], 'val': [h['val_loss'] for h in run if 'val_loss' in h]}

    def _t24_logw(self, text, tag=None):
        self._t24_state()['log'].append((text, tag))
        try:
            self._write22(self._t24_log, [(text + '\n', tag) if tag else text + '\n'], append=True)
        except Exception:  # noqa: BLE001 — сторінку вже закрито
            pass

    # ── опитування черги (головний потік) ──
    def _t24_poll(self):
        st = self._t24_state()
        changed = False
        try:
            while True:
                kind, payload = st['q'].get_nowait()
                if kind == 'p':
                    info = payload
                    if info.get('stage') == 'навчання' and 'epoch' in info:
                        if info['epoch'] == 1:
                            st['runs'].append([])
                        if not st['runs']:
                            st['runs'].append([])
                        st['runs'][-1].append(info)
                        self._t24_prog.set(info['epoch'] / max(1, info.get('max_epochs', 1)))
                        self._t24_status.configure(text=f'Запуск {len(st["runs"])}: епоха {info["epoch"]}/{info.get("max_epochs", "?")} · '
                                                        f'train {info["train_loss"]:.4f} · val {info["val_loss"]:.4f} · val acc {_pct(info.get("val_acc"))}',
                                                   fg=INK)
                        changed = True
                    else:
                        self._t24_status.configure(text=str(info.get('stage') or info), fg=MUTED)
                        self._t24_prog.set(None)
                elif kind == 'res':
                    self._t24_apply_res(payload)
                elif kind == 'done':
                    self._t24_finish(payload)
        except queue.Empty:
            pass
        if changed:
            self._t24_chart.set(self._t24_series(st['runs'][-1]), animated=False)
        self.life.after(250, self._t24_poll, owner='page')

    def _t24_finish(self, rep):
        st = self._t24_state()
        st['running'] = False
        self._t24_prog.set(1.0 if rep.get('trained') else 0.0)
        if rep.get('stopped'):
            self._t24_status.configure(text='Зупинено користувачем.', fg=ORANGE)
            self._t24_logw(rep['note'], 'warn')
        elif rep.get('error'):
            self._t24_status.configure(text='Помилка навчання.', fg=RED)
            self._t24_logw('Помилка: ' + rep['error'], 'err')
        else:
            ev = rep.get('evaluation') or {}
            self._t24_status.configure(text=f'Готово за {rep.get("seconds", "?")} с.', fg=GREEN)
            lines = [f'Модель {rep.get("model_id", NO_DATA)}: accuracy {_pct(ev.get("accuracy"))}, macro-F1 {_num(ev.get("macro_f1"))}, '
                     f'ECE {_num(ev.get("ece"))}; активовано: {"так" if rep.get("activated") else "ні"}.']
            if rep.get('rolled_back'):
                lines.append('ВІДКАТ: ' + rep['rolled_back'])
            for r in (rep.get('decision') or {}).get('reasons') or []:
                lines.append(' · ' + str(r))
            for ln in lines:
                self._t24_logw(ln, 'warn' if 'ВІДКАТ' in ln else None)
        self.notify('Навчання завершено.' if rep.get('trained') else 'Навчання не завершено.', 'ok' if rep.get('trained') else 'warn')
        try:
            self._t24_refresh()
        except Exception:  # noqa: BLE001
            pass

    # ── ресурси ──
    def _t24_res_tick(self):
        from jurimetrics_ai.legal24 import training_center as T
        q = self._t24_state()['q']
        threading.Thread(target=lambda: q.put(('res', T.sample_resources())), daemon=True).start()
        self.life.after(2000, self._t24_res_tick, owner='page')

    def _t24_apply_res(self, r):
        def put(key, text, frac):
            lab, bar = self._t24_res[key]
            lab.configure(text=text)
            bar.set(frac)
        put('cpu', 'CPU: ' + (NO_DATA if r['cpu_percent'] is None else f'{r["cpu_percent"]:.0f} %'),
            None if r['cpu_percent'] is None else r['cpu_percent'] / 100)
        if r['ram_total_mb']:
            put('ram', f'RAM: {r["ram_used_mb"] / 1024:.1f} / {r["ram_total_mb"] / 1024:.1f} ГБ', r['ram_used_mb'] / r['ram_total_mb'])
        else:
            put('ram', 'RAM: ' + NO_DATA, 0.0)
        g = r['gpu']
        if g:
            put('gpu', f'GPU {g["name"]}: {g["util_percent"]:.0f} % · {g["mem_used_mb"]:.0f}/{g["mem_total_mb"]:.0f} МБ', g['util_percent'] / 100)
        else:
            put('gpu', 'GPU: ' + NO_DATA + ' (NVIDIA не знайдено; моделі працюють на CPU)', 0.0)

    # ── дії ──
    def _t24_start(self):
        from jurimetrics_ai.legal24 import training_center as T
        st = self._t24_state()
        if st['running']:
            return
        kind = self._t24_kind()
        est = T.estimate_training_cost(kind, None)
        if not self.messagebox.askyesno('JuriMetrics', f'Почати навчання {T.KINDS[kind]["title"]}?\n\n{est["note"]}\n\n'
                                                       'Активна модель буде збережена в резервній копії й не зміниться, якщо нова не '
                                                       'пройде критерії або виявиться гіршою. Зупинити можна в будь-який момент.'):
            return
        st.update(running=True, runs=[], kind=kind)
        st['stop'].clear()
        corpus, q, stop = self.corpus22, st['q'], st['stop']
        self._t24_logw(f'— {time.strftime("%H:%M:%S")} старт навчання {T.KINDS[kind]["title"]}', 'h')
        self._t24_refresh()

        def job(_c=None):
            try:
                return T.run_training(kind, corpus, progress=lambda i: q.put(('p', i)), should_stop=stop.is_set)
            except Exception as exc:  # noqa: BLE001 — помилка показується в журналі, застосунок працює далі
                import traceback
                self._log_error('train24', traceback.format_exc())
                return {'error': f'{type(exc).__name__}: {exc}', 'trained': False}
        self.jobs.submit('train24', job, lambda rep: q.put(('done', rep)), self.job_error('Навчання'), label='Навчання моделі')

    def _t24_stop(self):
        st = self._t24_state()
        if st['running']:
            st['stop'].set()
            self.notify('Зупинка на межі наступної епохи…', 'info')

    def _t24_run_job(self, title, fn, show):
        corpus = self.corpus22
        self._t24_status.configure(text=title + '…', fg=MUTED)
        self._t24_prog.set(None)

        def done(r):
            self._t24_prog.set(0.0)
            self._t24_status.configure(text=title + ': готово.', fg=GREEN)
            show(r)
        self.jobs.submit('train24aux', lambda: fn(corpus), done, self.job_error(title), label=title)

    def _t24_check(self):
        from jurimetrics_ai.legal24 import training_center as T
        kind = self._t24_kind()
        self._t24_run_job('Перевірка датасету', lambda c: T.check_dataset(kind, c),
                          lambda r: self._t24_logw('Датасет: ' + '; '.join(f'{k}={v}' for k, v in r.items() if v is not None)))

    def _t24_eval(self):
        from jurimetrics_ai.legal24 import training_center as T
        kind = self._t24_kind()

        def show(r):
            if not r.get('ok'):
                self._t24_logw(r.get('note', 'Немає даних'), 'warn')
                return
            ev = r['evaluation']
            self._t24_logw(f'Оцінка {r["model_id"]} (n тест = {ev["n_test"]}): accuracy {_pct(ev["accuracy"])}, macro-F1 {_num(ev["macro_f1"])}, '
                           f'ECE {_num(ev["ece"])}. {r["note"]}')
        self._t24_run_job('Оцінювання моделі', lambda c: T.evaluate_active(kind, c), show)

    def _t24_compare(self):
        from jurimetrics_ai.legal24 import training_center as T
        kind = self._t24_kind()
        sel = set(self._t24_tv.selection())
        vs = [v for v in T.list_versions(self.corpus22.profile_dir, kind) if not sel or v['model_id'] in sel]
        cmp = T.compare_versions(vs)
        if not cmp['rows']:
            self._t24_logw(NO_DATA, 'warn')
            return
        self._t24_logw('Порівняння версій (за збереженими метриками):', 'h')
        for r in cmp['rows']:
            self._t24_logw(f' {r["model_id"]}{" ★" if r["model_id"] == cmp["best_by_accuracy"] else ""}: accuracy {_pct(r["accuracy"])}, '
                           f'macro-F1 {_num(r["macro_f1"])}, ECE {_num(r["ece"])}, n тест {_num(r["n_test"])}, документів {_num(r["n_docs"])}')
        for w in cmp['warnings']:
            self._t24_logw(w, 'warn')

    def _t24_activate(self):
        from jurimetrics_ai.legal24 import training_center as T
        sel = self._t24_tv.selection()
        if len(sel) != 1:
            self.notify('Виділіть одну версію в таблиці.', 'warn')
            return
        kind = self._t24_kind()
        res = T.activate(self.corpus22.profile_dir, kind, sel[0])
        if res['ok']:
            self._t24_logw(f'Активовано {sel[0]}. Резервна копія active.json: {res["backup"] or "не було"}.', 'ok')
            self.notify('Модель активовано.', 'ok')
        else:
            self._t24_logw('Активацію відхилено: ' + '; '.join(res['reasons']), 'warn')
            self.notify('Версію не можна активувати — причини в журналі.', 'warn')
        self._t24_refresh()

    def _t24_deactivate(self):
        from jurimetrics_ai.legal24 import training_center as T
        if not self.messagebox.askyesno('JuriMetrics', 'Вимкнути активну модель? Файли моделі не видаляються.'):
            return
        res = T.deactivate(self.corpus22.profile_dir, self._t24_kind())
        self._t24_logw(f'Модель вимкнено. Резервна копія active.json: {res["backup"] or "не було"}.')
        self._t24_refresh()

    def _t24_export(self):
        from jurimetrics_ai.legal24 import training_center as T
        path = getattr(self, 'filedialog', filedialog).asksaveasfilename(defaultextension='.md', initialfile='JuriMetrics_training_center_report.md',
                                            filetypes=[('Markdown', '*.md')])
        if not path:
            return
        T.export_report(self.corpus22.profile_dir, path)
        self._t24_logw(f'Звіт збережено: {path}', 'ok')

    # ═══════════════════════════ Розуміння запиту (Legal Semantic Understanding) ═══════════════════════════
    def draw_semantic24(self):
        tk = self.tk
        from jurimetrics_ai.legal24.semantic import DialogContext
        self.heading('Розуміння запиту',
                     'Опишіть ситуацію своїми словами (українською чи російською) — без юридичних термінів. Система виділить '
                     'юридично значущі обставини, врахує заперечення й попередні репліки, запропонує гіпотези статей (із джерелами), '
                     'поставить уточнювальні запитання й покаже реальні рішення з бази з посиланням на ЄДРСР.')
        self._s24_ctx = getattr(self, '_s24_ctx', None) or DialogContext()
        self._s24_state = self.lbl(self.content, 'Перевірка стану JM-FactLaw…', size=9, fg=MUTED, wraplength=1000, justify='left')
        self._s24_state.pack(anchor='w', pady=(0, 4))
        self._s24_in = tk.Text(self.content, height=5, wrap='word', bg=SURFACE, fg=INK, insertbackground=INK, relief='flat',
                               font=(K.FONT, 12), padx=14, pady=12, undo=True)
        self._s24_in.pack(fill='x', pady=(6, 4))
        K.context_menu(self._s24_in)
        self._s24_in.bind('<Control-Return>', lambda e: (self._s24_run(), 'break')[1])
        r = self._v23_row()
        self.btn(r, 'Розібрати запит  (Ctrl+Enter)', self._s24_run, primary=True).pack(side='left')
        self.btn(r, 'Нова розмова', self._s24_reset, small=True).pack(side='left', padx=8)
        self._s24_len = self.lbl(r, '', size=8, fg=MUTED)
        self._s24_len.pack(side='right')
        self._s24_in.bind('<<Modified>>', self._s24_modified)
        self._s24_out = self._txt22(self.content, height=14)
        self._s24_tv = K.tree(self.content, [('norm', 'Гіпотеза норми', 170), ('src', 'Джерела', 200), ('why', 'Чому запропоновано', 330),
                                             ('n', 'Рішень з нормою в тексті', 150), ('pot', 'Потенційно (за категорією)', 160)], height=5)
        self.lbl(self.content, 'Знайдені рішення (лише з офіційним ID ЄДРСР; подвійний клік — відкрити першоджерело)', size=9,
                 fg=MUTED).pack(anchor='w', pady=(8, 2))
        self._s24_cases = K.tree(self.content, [('doc', 'ID ЄДРСР', 120), ('norm', 'Норма', 140), ('court', 'Суд', 300), ('date', 'Дата', 100),
                                                ('prov', 'Походження тексту', 170), ('url', 'Посилання', 300)], height=5)
        self._s24_cases.bind('<Double-1>', self._s24_open_case)
        self.lbl(self.content, 'Гіпотези — не правова кваліфікація. Експертний лексикон — це словник ознак, а НЕ нейромережа; '
                 'він позначений «очікує перевірки юристом».', size=8, fg=MUTED, wraplength=1000, justify='left').pack(anchor='w', pady=(4, 0))
        prof = self.corpus22.profile_dir

        def st_job(_c=None):
            from jurimetrics_ai.legal24.model_state import model_state
            return model_state(prof, 'factlaw')

        def st_done(ms):
            self._s24_ms = ms
            ok = ms['state'] == 'active'
            self._s24_state.configure(
                text=(f'JM-FactLaw: {ms["label"]} ({ms.get("model_id")}, {ms.get("n_docs")} реальних рішень, {ms.get("classes")} статей; '
                      f'пробний inference {ms.get("probe_ms")} мс).' if ok else
                      f'JM-FactLaw: {ms["label"]} — {ms.get("reason", "")}. Гіпотези будуть ЛИШЕ зі словника ознак і явно названих статей; '
                      f'нейромережа не використовується.'), fg=GREEN if ok else ORANGE)
        self.jobs.submit('semantic24_state', st_job, st_done, self.job_error('Стан JM-FactLaw'), label='Стан JM-FactLaw')

    def _s24_reset(self):
        from jurimetrics_ai.legal24.semantic import DialogContext
        self._s24_ctx = DialogContext()
        self._s24_in.delete('1.0', 'end')
        self._write22(self._s24_out, [('Нову розмову розпочато: попередні факти забуто.\n', 'muted')])
        for tv in (self._s24_tv, self._s24_cases):
            for i in tv.get_children():
                tv.delete(i)

    def _s24_open_case(self, _e=None):
        sel = self._s24_cases.selection()
        if sel:
            import webbrowser
            url = self._s24_cases.item(sel[0], 'values')[5]
            if str(url).startswith('https://'):
                webbrowser.open(url)

    def _s24_modified(self, _e=None):
        try:
            if self._s24_in.edit_modified():
                n = len(self._s24_in.get('1.0', 'end-1c'))
                self._s24_len.configure(text=f'{n} символів')
                self._s24_in.edit_modified(False)
        except Exception:  # noqa: BLE001
            pass

    def _s24_run(self):
        text = self._s24_in.get('1.0', 'end-1c').strip()
        if not text:
            self.notify('Введіть опис ситуації.', 'warn')
            return
        corpus, ctx = self.corpus22, self._s24_ctx
        ms = getattr(self, '_s24_ms', None)

        def job(_c=None):
            from jurimetrics_ai.legal23 import factlaw
            from jurimetrics_ai.legal24.model_state import model_state
            from jurimetrics_ai.legal24.semantic import analyze_query, find_cases
            state = ms or model_state(corpus.profile_dir, 'factlaw')
            model_cands, model_err = None, None
            if state['state'] == 'active':
                try:
                    pr = factlaw.predict(corpus.profile_dir, text)
                    model_cands = (pr or {}).get('candidates') or None
                except Exception as e:  # noqa: BLE001 — показується користувачу, не приховується
                    model_err = str(e)
            res = analyze_query(text, model_candidates=model_cands, context=ctx, model_state=state)
            res['model_error'] = model_err
            try:
                res['cases'] = find_cases(corpus.db, res['norm_hypotheses'][:3], per_norm=4)
            except Exception as e:  # noqa: BLE001
                res['cases'], res['cases_error'] = [], str(e)
            return res

        def done(r):
            ch = [(f'Мова: {"російська (переклад ключових слів)" if r["language"] == "ru" else "українська"} · тип твердження: '
                   f'{r["assertion"]} · {r["role"]} · реплік у розмові: {r["context_turns"]}\n', 'muted'),
                  ('Розпізнані юридично значущі обставини\n', 'h')]
            if r['facts']:
                for f in r['facts']:
                    mark = '✗ заперечено: ' if f.get('negated') else '• '
                    ch.append(f'{mark}{f["label"]} (збіг {f["strength"]:.0%}; «{f["matched"]}»; {f["assertion"]})\n')
            else:
                ch.append(('Ознак відомих правових ситуацій не знайдено — система не вигадує кваліфікацію.\n', 'warn'))
            for e in r['explicit_refs']:
                ch.append(f'§ Явно зазначено: {e["raw"]}' + (f' — {e["note"]}' if e.get('note') else '') + '\n')
            if r.get('refusal'):
                ch.append(('\n' + r['refusal'] + '\n', 'warn'))
            if r['clarifying_questions']:
                ch.append(('\nУточніть, будь ласка\n', 'h'))
                ch += [f'? {q}\n' for q in r['clarifying_questions']]
            ms_ = r['model']
            ch.append((f'\nДвигун гіпотез: {r["hypothesis_engine"]}. JM-FactLaw: {ms_.get("label")}'
                       + (f' — {ms_.get("reason")}' if ms_.get('state') != 'active' and ms_.get('reason') else '') + '\n',
                       'muted' if r['model_used'] else 'warn'))
            if r.get('model_error'):
                ch.append((f'Помилка inference JM-FactLaw: {r["model_error"]} — гіпотези лише зі словника.\n', 'warn'))
            ch.append((r['disclaimer'] + '\n', 'muted'))
            self._write22(self._s24_out, ch)
            for tv in (self._s24_tv, self._s24_cases):
                for i in tv.get_children():
                    tv.delete(i)
            for h in r['norm_hypotheses']:
                why = '; '.join(h['concepts']) or h.get('label') or ('імовірність мережі ' + (f'{h.get("model_p"):.0%}' if h.get('model_p') is not None else NO_DATA))
                self._s24_tv.insert('', 'end', values=(h['norm'], ' + '.join(h['sources']) + (' ✓ збіг' if h['agreement'] else ''), why,
                                                       NO_DATA if h.get('n_text') is None else h['n_text'],
                                                       NO_DATA if h.get('n_meta') is None else h['n_meta']))
            for c in r.get('cases') or []:
                self._s24_cases.insert('', 'end', values=(c['doc_id'], c['norm'], c.get('court') or NO_DATA, c.get('date') or NO_DATA,
                                                          'підтверджено' if c['text_provenance_verified'] else 'лише метадані', c['url']))
        self.jobs.submit('semantic24', job, done, self.job_error('Розбір запиту'), label='Розбір запиту')

    # ═══════════════════════════ Формули й розрахунки (прозорість наукових показників) ═══════════════════════════
    def draw_science24(self):
        tk, ttk = self.tk, self.ttk
        from jurimetrics_ai.legal22 import categories as cats
        self.heading('Формули й розрахунки',
                     'Як саме обчислено індекс правової невизначеності: формула, значення кожної змінної, проміжні розрахунки, чутливість і '
                     'перелік використаних рішень. Різні результати справ — не обов\'язково правова суперечність: враховуйте обставини.')
        r = self._v23_row()
        self.lbl(r, 'Вид судочинства:', size=9, fg=MUTED).pack(side='left')
        self._x24_cat = ttk.Combobox(r, values=[k for k in getattr(cats, 'CATEGORIES', {}) or ['admin_offence', 'criminal', 'civil', 'administrative',
                                                                                              'commercial']], state='readonly', width=22)
        self._x24_cat.set('admin_offence')
        self._x24_cat.pack(side='left', padx=6)
        self.btn(r, 'Розрахувати та пояснити', self._x24_run, primary=True).pack(side='left', padx=6)
        self.btn(r, 'Експорт кроків (JSON)…', self._x24_export, small=True).pack(side='left', padx=6)
        self._x24_out = self._txt22(self.content, height=22)
        self.lbl(self.content, 'Використані рішення (до 300; подвійний клік — відкрити джерело ЄДРСР)', size=9, fg=MUTED).pack(anchor='w', pady=(8, 2))
        self._x24_tv = K.tree(self.content, [('doc', 'ID документа ЄДРСР', 150), ('court', 'Суд', 320), ('date', 'Дата', 100), ('out', 'Група результату', 200)], height=6)
        self._x24_tv.bind('<Double-1>', self._x24_open)
        self._x24_last = None

    def _x24_run(self):
        cat = self._x24_cat.get()
        corpus, uid = self.corpus22, self.user_id

        def job(_c=None):
            from jurimetrics_ai.legal22.jui import analyze, load_sample
            from jurimetrics_ai.legal22.search import Filters
            from jurimetrics_ai.legal23.uncertainty import PROFILES, explain, permutation_test
            f = Filters(categories=[cat], include_synthetic=False, owner_id=uid or None)
            rows = load_sample(corpus.db, f)
            res = analyze(corpus.db, filters=f)
            ex = explain(res)
            known = [r for r in rows if r.get('group_code') and r.get('court')]
            perm = permutation_test([r['court'] for r in known], [r['group_code'] for r in known]) if len(known) >= 30 else None
            ids = [r['id'] for r in rows[:300]]
            docs = {x['id']: x for x in corpus.db.rows(
                f'SELECT id, doc_id FROM decisions WHERE id IN ({",".join("?" * len(ids))})', ids)} if ids else {}
            return {'jui': res, 'explain': ex, 'perm': perm, 'rows': rows[:300], 'docs': docs, 'n': len(rows), 'profiles': PROFILES}

        def done(r):
            self._x24_last = r
            jui, ex = r['jui'], r['explain']
            q = jui['quality']
            ch = [('1. Вибірка\n', 'h'),
                  f'n = {r["n"]} рішень (лише офіційні метадані); відомий результат: {q["n_known_outcome"]}; невідомий: {q["share_unknown_outcome"]}; '
                  f'з текстом: {q["share_with_text"]}\n']
            if jui.get('warning_mixed'):
                ch.append((jui['warning_mixed'] + '\n', 'warn'))
            ch += [('\n2. Формула\n', 'h'), ex['formula'] + '\n',
                   'H_MM = (H·ln K + (m−1)/(2n)) / ln K,  H = −Σ pₖ ln pₖ / ln K  — нормована ентропія результатів (K — кількість груп результатів, '
                   'n — кількість рішень з відомим результатом, m — кількість непорожніх груп)\n'
                   'Ṽ — V Крамера з поправкою Бергсми для таблиці «суд × група результату»;  C — частка пар дуже схожих рішень із протилежними '
                   'групами результатів.\n']
            ch.append(('\n3. Значення змінних\n', 'h'))
            if ex['variables']:
                for k, v in ex['variables'].items():
                    ch.append(f'{k} = {v["value"]:.4f} — {v["label"]}\n')
            else:
                ch.append((NO_DATA + ' — недостатньо відомих результатів (потрібно ≥ 30) або немає порівнюваних даних.\n', 'warn'))
            for m in ex['missing_components']:
                ch.append((f'Не обчислено: {m}\n', 'muted'))
            ch.append(('\n4. Результат\n', 'h'))
            if ex['value'] is None:
                ch.append((NO_DATA + '\n', 'warn'))
            else:
                ch.append((f'JUI = {ex["value"]:.4f} → {ex["band"]}\n', 'b'))
                s = ex.get('sensitivity') or {}
                if s:
                    ch.append(('\n5. Чутливість до ваг компонентів\n', 'h'))
                    ch.append(str(s) + '\n')
            inc = ex.get('incompleteness') or {}
            if inc:
                ch.append(('\n6. Неповнота даних (окремо, не входить до JUI)\n', 'h'))
                ch.append(f'U_результат={inc.get("U_outcome")}, U_текст={inc.get("U_text")}, U_дата={inc.get("U_date")}, U_суд={inc.get("U_court")}\n')
            if r['perm']:
                ch.append(('\n7. Перестановочний тест неоднорідності судів\n', 'h'))
                ch.append(str(r['perm']) + '\n')
            ch += [('\n', None), (ex['status'] + '\n', 'warn'), (jui['disclaimer'] + '\n', 'muted')]
            self._write22(self._x24_out, ch)
            for i in self._x24_tv.get_children():
                self._x24_tv.delete(i)
            for row in r['rows']:
                d = r['docs'].get(row['id'], {})
                self._x24_tv.insert('', 'end', values=(d.get('doc_id', NO_DATA), row.get('court') or NO_DATA, row.get('adjudication_date') or NO_DATA,
                                                       row.get('group_code') or NO_DATA))
        self.jobs.submit('science24', job, done, self.job_error('Розрахунок індексу'), label='Розрахунок індексу')

    def _x24_open(self, _e=None):
        sel = self._x24_tv.selection()
        if sel:
            import webbrowser
            doc = self._x24_tv.item(sel[0], 'values')[0]
            if str(doc).isdigit():
                webbrowser.open(f'https://reyestr.court.gov.ua/Review/{doc}')

    def _x24_export(self):
        import json
        if not self._x24_last:
            self.notify('Спершу виконайте розрахунок.', 'warn')
            return
        path = getattr(self, 'filedialog', filedialog).asksaveasfilename(defaultextension='.json', initialfile='jurimetrics_calc_steps.json', filetypes=[('JSON', '*.json')])
        if path:
            r = self._x24_last
            Path(path).write_text(json.dumps({'explain': r['explain'], 'quality': r['jui']['quality'], 'components': r['jui']['components'],
                                              'permutation': r['perm'], 'decision_ids': [d.get('doc_id') for d in r['docs'].values()]},
                                             ensure_ascii=False, indent=1, default=str), encoding='utf-8')
            self.notify('Кроки розрахунку збережено.', 'ok')
