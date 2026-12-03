"""Дослідницькі розділи v20.3: Порівняння, Юриметрія (конструктор когорт + індикатори з умовами,
інтервалами, чутливістю, внеском справ і відтворюваністю), Статистика (діаграми з реальних чисел)
і Карта розбіжностей (кандидати для експертної перевірки з перевіркою змішувальних чинників).
Важкі обчислення — у фоновій смузі ``research``; інтерфейс не блокується."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import ui_kit as K
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

_PROC = [('', 'будь-який тип'), ('admin', 'адміністративне правопорушення'), ('criminal', 'кримінальне'), ('civil', 'цивільне'),
         ('administrative_court', 'адміністративне судочинство')]
_INST = [('', 'усі інстанції (окремими групами)'), ('first', 'перша'), ('appeal', 'апеляційна'), ('cassation', 'касаційна')]
_EV_STATES = [('', '—'), ('present', 'є'), ('absent', 'відсутній'), ('not_mentioned', 'не згадано'),
              ('not_examined', 'є, але не досліджено'), ('inadmissible', 'визнано недопустимим')]


def _fmt(x, nd=3):
    return '—' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


class ResearchPagesMixin:
    # ═════════════════════════════ ПОРІВНЯННЯ ═════════════════════════════
    def draw_compare(self):
        tk = self.tk
        self.heading('Порівняння рішень', 'Зіставлення двох і більше рішень за нормою, фактами, доказами, процесуальним '
                                          'контекстом і повнотою даних. Схожість не враховує результат — результати порівнюються після.')
        basket = list(getattr(self, 'compare_basket', []) or [])
        demo = bool(getattr(self, 'compare_demo', False))
        top = tk.Frame(self.content, bg=BG)
        top.pack(fill='x')
        self._cmp_add = tk.StringVar()
        self.lbl(top, 'Додати за номером справи / ID:', size=9, fg=MUTED).pack(side='left')
        e = K.entry(top, self._cmp_add, width=24)
        e.pack(side='left', padx=6, ipady=5)
        e.bind('<Return>', lambda ev: self._cmp_add_number())
        self.btn(top, 'Додати', self._cmp_add_number, small=True).pack(side='left')
        self.btn(top, 'Очистити перелік', lambda: (setattr(self, 'compare_basket', []), self.show('compare')), small=True,
                 kind='ghost').pack(side='left', padx=8)
        self.btn(top, 'Знайти в пошуку…', lambda: self.show('search'), small=True, kind='ghost').pack(side='left')
        holder = tk.Frame(self.content, bg=BG, height=170)
        holder.pack(fill='x', pady=8)
        holder.pack_propagate(False)
        tv = K.tree(holder, [('num', 'Справа', 140), ('court', 'Суд', 250), ('date', 'Дата', 90), ('norm', 'Норма', 120),
                             ('out', 'Результат', 200), ('data', 'Дані', 90)], selectmode='extended')
        self._cmp_tv = tv
        rows = {}
        if basket:
            try:
                rows = self.ai_engine.corpus(demo).rows(basket)
            except Exception:  # noqa: BLE001
                rows = {}
        for cid in basket:
            r = rows.get(cid)
            if not r:
                continue
            prof = r.get('profile')
            norm = (f'ч.{r.get("primary_part")} ' if r.get('primary_part') else '') + f'ст.{r.get("primary_article") or "?"} {r.get("primary_code") or ""}'
            tv.insert('', 'end', iid=str(cid), values=(r.get('case_number') or f'#{cid}', (r.get('court') or '')[:50],
                                                       r.get('decision_date') or '', norm,
                                                       (prof.outcome_obj.label if prof is not None and prof.outcome else '')[:50],
                                                       r.get('verification') or ''))
        bar = tk.Frame(self.content, bg=BG)
        bar.pack(fill='x')
        self.btn(bar, 'Порівняти', self._cmp_run, primary=True, tooltip='Перше рішення — еталон; інші порівнюються з ним').pack(side='left')
        self.btn(bar, 'Картка', lambda: tv.selection() and self.open_case_card(int(tv.selection()[0]), demo=demo), small=True).pack(side='left', padx=6)
        self.btn(bar, 'Прибрати виділене', self._cmp_remove, small=True).pack(side='left')
        self.btn(bar, 'Розмітити пару (результати приховано)', self._cmp_annotate, small=True, kind='ghost',
                 tooltip='Експертна мітка порівнянності для JM-PairNet; потрібен акаунт').pack(side='right')
        self._cmp_out = K.text_box(self.content)
        if len(basket) < 2:
            self._cmp_out.insert('end', 'Додайте щонайменше два рішення: виділіть їх у «Пошуку рішень» і натисніть «Порівняти», '
                                        'або введіть номер справи вище.\n', 'muted')
        else:
            self._cmp_run()

    def _cmp_add_number(self):
        val = self._cmp_add.get().strip()
        if not val:
            return
        try:
            from jurimetrics_ai.autonomous_engine.search_service import SearchQuery
            page = self.ai_engine.search_service.search(SearchQuery(text=val, mode='auto', demo=bool(getattr(self, 'compare_demo', False))))
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Пошук: {exc}', 'error')
            return
        hit = (page.exact or page.items or [None])[0]
        if hit is None:
            self.notify(f'«{val}» не знайдено в локальній базі.', 'warn')
            return
        basket = list(getattr(self, 'compare_basket', []) or [])
        if hit.case_id not in basket:
            basket.append(hit.case_id)
        self.compare_basket = basket[:6]
        self.show('compare')

    def _cmp_remove(self):
        sel = {int(x) for x in self._cmp_tv.selection()}
        self.compare_basket = [c for c in getattr(self, 'compare_basket', []) if c not in sel]
        self.show('compare')

    def _cmp_run(self):
        basket = list(getattr(self, 'compare_basket', []) or [])
        if len(basket) < 2:
            self.notify('Потрібно щонайменше два рішення.', 'info')
            return
        demo = bool(getattr(self, 'compare_demo', False))
        eng = self.ai_engine

        def job():
            from jurimetrics_ai.autonomous_engine import jurimetry as J
            vecs = {c.id: c for c in J.case_vectors(eng, basket, demo=demo)}
            out = []
            ref = basket[0]
            for other in basket[1:]:
                cmp_ = eng.compare_ids(ref, other, demo=demo)
                a, b = vecs.get(ref), vecs.get(other)
                legal = text = None
                gate = ''
                if a and b:
                    legal, gate = J.similarity(a, b, 'concepts')
                    text, _ = J.similarity(a, b, 'text')
                out.append((other, cmp_, legal, text, gate, a, b))
            return out

        def done(res):
            if self.tab != 'compare':
                return
            t = self._cmp_out
            t.configure(state='normal')
            t.delete('1.0', 'end')
            gates = {'different_article': 'різні статті', 'different_code': 'різні кодекси', 'different_part': 'різні частини статті',
                     'norm_unknown': 'норма невідома', 'insufficient_profile': 'замало розпізнаних ознак'}
            for other, c, legal, text, gate, a, b in res:
                t.insert('end', f'{c["a"]}  ↔  {c["b"]}\n', 'h')
                t.insert('end', f'Рівень зіставності: {c["level"]} · {c["comparability"]} · інтегральна схожість {c["similarity"]:.2f} '
                                '(не ймовірність)\n')
                t.insert('end', 'Складові: норма — ' + ('однакова' if not gate else gates.get(gate, gate)) +
                         f'; ознаки (знаковий Жаккар) — {_fmt(legal, 2)}; текст (Жаккар основ слів) — {_fmt(text, 2)}\n', 'muted')
                if a and b:
                    t.insert('end', f'Повнота даних: А — {"повний текст" if a.text_len >= 600 else "неповний"}, '
                                    f'Б — {"повний текст" if b.text_len >= 600 else "неповний"}; '
                                    f'звірено: А — {a.verification}, Б — {b.verification}\n', 'muted')
                for cr in c.get('criteria', []):
                    tag = 'q' if cr['verdict'] == 'same' else ('warn' if cr['verdict'] == 'different' else None)
                    t.insert('end', f'  • {cr["title"]}: {cr["verdict"]} — А: {cr["a"][:120]} | Б: {cr["b"][:120]}\n', tag)
                if c.get('outcome_difference'):
                    t.insert('end', '\nРезультати: ' + c['outcome_difference'] + '\n', 'h')
                for p in c.get('possible_reasons', []):
                    t.insert('end', '  можливе пояснення: ' + p + '\n')
                t.insert('end', '\n')
            t.insert('end', 'Різні результати у схожих справах не означають незаконності чи корупції: їх можуть пояснювати '
                            'докази, процедура, редакція закону, якість даних. Потрібна експертна перевірка повних текстів.\n', 'muted')
            t.configure(state='disabled')
        self.jobs.submit('research', job, done, self.job_error('Порівняння'), label='Порівняння рішень')

    def _cmp_annotate(self):
        basket = list(getattr(self, 'compare_basket', []) or [])
        sel = [int(x) for x in self._cmp_tv.selection()] or basket[:2]
        if len(sel) != 2:
            self.notify('Виділіть рівно два рішення для розмітки.', 'info')
            return
        if not self.user_id:
            self.notify('Розмітка прив’язується до анотатора — увійдіть до локального акаунта.', 'info',
                        action=('Увійти', lambda: self.show('account')))
            return
        self.lab_open_pairs([{'a': sel[0], 'b': sel[1], 'mode': 'вибрано вручну'}])

    # ═════════════════════════════ ЮРИМЕТРІЯ ═════════════════════════════
    def _jm_vars(self):
        if getattr(self, '_jv', None) is None:
            tk = self.tk
            self._jv = {k: tk.StringVar() for k in ('code', 'article', 'part', 'date_from', 'date_to', 'court', 'concept', 'edition')}
            self._jv.update({'case_type': tk.StringVar(value=_PROC[0][1]), 'instance': tk.StringVar(value=_INST[1][1]),
                             'ev_state': tk.StringVar(value=_EV_STATES[0][1]), 'verified': tk.BooleanVar(value=False),
                             'fulltext': tk.BooleanVar(value=False), 'tau1': tk.StringVar(value='0.65'),
                             'tau2': tk.StringVar(value='0.85'), 'boot': tk.StringVar(value='1000')})
            self._jm_cohort = None
            self._jm_report = None
            self._jm_stratum = None
        return self._jv

    def _jm_spec(self):
        from jurimetrics_ai.autonomous_engine.cohorts import CohortSpec
        v = self._jm_vars()
        ev = {}
        concept = v['concept'].get().strip()
        if concept:
            cid = next((c.id for c in self.ai_engine.onto.concepts.values() if c.label == concept or c.id == concept), '')
            st = next((k for k, t in _EV_STATES if t == v['ev_state'].get()), '')
            if cid and st:
                ev[cid] = st
        return CohortSpec(code=v['code'].get().strip(), article=v['article'].get().strip(), part=v['part'].get().strip(),
                          date_from=v['date_from'].get().strip(), date_to=v['date_to'].get().strip(),
                          case_type=next((k for k, t in _PROC if t == v['case_type'].get()), ''),
                          court=v['court'].get().strip(), instance=next((k for k, t in _INST if t == v['instance'].get()), ''),
                          evidence=ev, law_edition=v['edition'].get().strip(), verified_only=v['verified'].get(),
                          full_text_only=v['fulltext'].get(), demo=self.demo.get())

    def draw_jurimetry(self):
        tk, ttk = self.tk, self.ttk
        v = self._jm_vars()
        self.heading('Юриметрія', 'Крок 1 — сформуйте когорту зіставних рішень. Крок 2 — обчисліть індикатори J*, H, D, A '
                                  'з умовами застосування, 95% інтервалами (бутстреп), аналізом чутливості й внеском кожної справи. '
                                  'Індикатори не обчислюються, якщо умови не виконано.')
        form = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        form.pack(fill='x')
        r1 = tk.Frame(form, bg=PANEL)
        r1.pack(fill='x')
        for cap, key, w in (('Кодекс', 'code', 9), ('Стаття', 'article', 8), ('Частина', 'part', 5), ('Період з', 'date_from', 11),
                            ('до', 'date_to', 11), ('Суд', 'court', 18)):
            self.lbl(r1, cap, size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
            K.entry(r1, v[key], width=w).pack(side='left', padx=(0, 10), ipady=4)
        r2 = tk.Frame(form, bg=PANEL)
        r2.pack(fill='x', pady=(8, 0))
        self.lbl(r2, 'Тип справи', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
        ttk.Combobox(r2, textvariable=v['case_type'], values=[t for _, t in _PROC], state='readonly', width=28,
                     style='JM.TCombobox').pack(side='left', padx=(0, 10))
        self.lbl(r2, 'Інстанція', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
        ttk.Combobox(r2, textvariable=v['instance'], values=[t for _, t in _INST], state='readonly', width=28,
                     style='JM.TCombobox').pack(side='left', padx=(0, 10))
        self.lbl(r2, 'Редакція (дата початку)', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
        eds = self._jm_editions()
        ttk.Combobox(r2, textvariable=v['edition'], values=[''] + eds, width=12, style='JM.TCombobox').pack(side='left')
        r3 = tk.Frame(form, bg=PANEL)
        r3.pack(fill='x', pady=(8, 0))
        self.lbl(r3, 'Доказ / обставина', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(0, 4))
        concepts = sorted(c.label for c in self.ai_engine.onto.concepts.values() if c.role in ('evidence', 'fact', 'procedure'))
        ttk.Combobox(r3, textvariable=v['concept'], values=[''] + concepts, width=40, style='JM.TCombobox').pack(side='left')
        ttk.Combobox(r3, textvariable=v['ev_state'], values=[t for _, t in _EV_STATES], state='readonly', width=22,
                     style='JM.TCombobox').pack(side='left', padx=6)
        ttk.Checkbutton(r3, text='лише звірені', variable=v['verified'], style='JMP.TCheckbutton').pack(side='left', padx=8)
        ttk.Checkbutton(r3, text='лише повні тексти', variable=v['fulltext'], style='JMP.TCheckbutton').pack(side='left')
        r4 = tk.Frame(form, bg=PANEL)
        r4.pack(fill='x', pady=(8, 0))
        self.btn(r4, 'Сформувати когорту', self._jm_build, primary=True).pack(side='left')
        self.lbl(r4, '   τ₁', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        K.entry(r4, v['tau1'], width=5).pack(side='left', padx=4, ipady=3)
        self.lbl(r4, 'τ₂', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        K.entry(r4, v['tau2'], width=5).pack(side='left', padx=4, ipady=3)
        self.lbl(r4, 'бутстреп-реплік', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        K.entry(r4, v['boot'], width=6).pack(side='left', padx=4, ipady=3)
        self.btn(r4, 'Методика індикаторів', self._jm_definitions, small=True, kind='ghost').pack(side='right')
        self.btn(r4, 'Перевірити відтворюваність…', self._jm_verify, small=True, kind='ghost').pack(side='right', padx=6)
        self._jm_box = tk.Frame(self.content, bg=BG)
        self._jm_box.pack(fill='x', pady=8)
        self._jm_res = tk.Frame(self.content, bg=BG)
        self._jm_res.pack(fill='x')
        if self._jm_cohort is not None:
            self._jm_render_cohort(self._jm_cohort)
        if self._jm_report is not None:
            self._jm_render_report(self._jm_report)
        if self._jm_cohort is None:
            K.state_panel(self._jm_box, 'info', 'Когорту ще не сформовано',
                          'Вкажіть норму (кодекс, стаття, частина) та інші умови. Рекомендовано одну інстанцію: результати першої '
                          'інстанції і перегляду непорівнянні.')

    def _jm_editions(self) -> list[str]:
        v = self._jm_vars()
        art = v['article'].get().strip()
        if not art:
            return []
        try:
            return sorted({r[4] for r in self.store.law_editions(art, '') if r[4]})
        except Exception:  # noqa: BLE001
            return []

    def _jm_build(self):
        try:
            spec = self._jm_spec()
        except Exception as exc:  # noqa: BLE001
            self.notify(f'Когорта: {exc}', 'error')
            return
        eng = self.ai_engine
        owner_id = self.user_id

        def job():
            from jurimetrics_ai.autonomous_engine.cohorts import build
            return build(eng, spec, law_lookup=self._ai_law_lookup)

        def done(rep):
            if self.user_id != owner_id:
                return  # Account changed while the calculation was running.
            self._jm_cohort = rep
            self._jm_report = None
            self._jm_stratum = None
            if self.tab == 'jurimetry':
                self.show('jurimetry')
        for w in self._jm_box.winfo_children():
            w.destroy()
        K.state_panel(self._jm_box, 'loading', 'Формування когорти…', 'Відбір рішень, поділ на зіставні групи, перевірка однорідності.')
        self.jobs.submit('research', job, done, self.job_error('Конструктор когорт'), label='Формування когорти')

    def _jm_render_cohort(self, rep):
        box = self._jm_box
        for w in box.winfo_children():
            w.destroy()
        tk = self.tk
        head = tk.Frame(box, bg=BG)
        head.pack(fill='x')
        self.lbl(head, f'{rep.scope} · рішень: {rep.n} (кандидатів за фільтрами: {rep.n_candidates})', size=12, weight='bold',
                 fg=CYAN).pack(side='left')
        for w in rep.warnings:
            self.lbl(box, '⚠ ' + w, size=9, fg=ORANGE, wraplength=1000, justify='left').pack(anchor='w')
        if rep.excluded:
            self.lbl(box, 'Виключено: ' + ', '.join(f'{k} — {v}' for k, v in rep.excluded.items()), size=9, fg=MUTED).pack(anchor='w')
        if not rep.strata:
            K.state_panel(box, 'empty', 'Когорта порожня', 'Жодне рішення не відповідає умовам. Послабте фільтри або імпортуйте дані.',
                          [('Дані та імпорт', lambda: self.show('data'))])
            return
        self.lbl(box, 'Зіставні групи (норма + інстанція + редакція закону). Виберіть групу й обчисліть індикатори:', size=10,
                 fg=INK).pack(anchor='w', pady=(6, 2))
        holder = tk.Frame(box, bg=BG, height=min(230, 46 + 30 * len(rep.strata)))
        holder.pack(fill='x')
        holder.pack_propagate(False)
        tv = K.tree(holder, [('label', 'Група', 330), ('n', 'n', 50), ('lab', 'з результатом', 90), ('cmp', 'зіставна', 80),
                             ('full', 'повні тексти', 90), ('ver', 'звірено', 70), ('why', 'Застереження', 330)])
        for i, s in enumerate(rep.strata):
            c = s['completeness']
            tv.insert('', 'end', iid=str(i), values=(s['label'], s['n'], s['n_labelled'], 'так' if s['comparable'] else 'ні',
                                                     f'{c["full_text_share"]:.0%}', f'{c["verified_share"]:.0%}', '; '.join(s['reasons'])[:200]))
        if rep.strata:
            sel = str(self._jm_stratum if self._jm_stratum is not None else 0)
            if tv.exists(sel):
                tv.selection_set(sel)
        bar = tk.Frame(box, bg=BG)
        bar.pack(fill='x', pady=6)
        self.btn(bar, 'Обчислити індикатори для групи', lambda: self._jm_compute(tv), primary=True).pack(side='left')
        self.btn(bar, 'Розподіл результатів групи', lambda: self._jm_outcomes(tv), small=True).pack(side='left', padx=6)
        self.btn(bar, 'Розбіжності між судами', lambda: self.show('explorer'), small=True, kind='ghost').pack(side='left')
        self._jm_tv = tv

    def _jm_selected_stratum(self, tv):
        sel = tv.selection()
        if not sel:
            self.notify('Виберіть групу в таблиці.', 'info')
            return None
        self._jm_stratum = int(sel[0])
        return self._jm_cohort.strata[int(sel[0])]

    def _jm_outcomes(self, tv):
        s = self._jm_selected_stratum(tv)
        if s is None:
            return
        from .charts import from_outcomes
        spec = from_outcomes(s['outcomes'], title=f'Результати: {s["label"]}', scope=self._jm_cohort.scope,
                             demo=self._jm_cohort.spec.get('demo', False))
        win = self.tk.Toplevel(self.root)
        win.title('Розподіл результатів групи')
        win.geometry('900x420')
        win.configure(bg=BG)
        from .charts import ChartCanvas
        cc = ChartCanvas(win, height=330, on_pick=lambda d: self.show_case_list(d.label, d.case_ids, demo=spec.demo))
        cc.pack(fill='both', expand=True, padx=10, pady=10)
        cc.set(spec, empty_text='У групі немає рішень із визначеним результатом.')
        self.btn(win, 'Експорт діаграми', lambda: spec and self.export_chart_dialog(spec), small=True).pack(anchor='e', padx=10, pady=(0, 10))

    def _jm_params(self):
        v = self._jm_vars()
        try:
            t1, t2 = float(v['tau1'].get().replace(',', '.')), float(v['tau2'].get().replace(',', '.'))
            boot = int(v['boot'].get())
        except ValueError:
            raise ValueError('τ₁, τ₂ — числа від 0 до 1; кількість реплік — ціле число.') from None
        if not (0 < t1 < t2 <= 1):
            raise ValueError('Потрібно 0 < τ₁ < τ₂ ≤ 1.')
        if not (0 <= boot <= 5000):
            raise ValueError('Кількість бутстреп-реплік: 0…5000.')
        return t1, t2, boot

    def _jm_compute(self, tv):
        s = self._jm_selected_stratum(tv)
        if s is None:
            return
        try:
            t1, t2, boot = self._jm_params()
        except ValueError as exc:
            self.notify(str(exc), 'warn')
            return
        ids = list(s['case_ids'])
        scope = f'{self._jm_cohort.scope} · група: {s["label"]}'
        demo = bool(self._jm_cohort.spec.get('demo'))
        eng = self.ai_engine
        owner_id = self.user_id

        def job():
            from jurimetrics_ai.autonomous_engine import jurimetry as J
            return J.analyze(eng, ids, demo=demo, scope=scope, tau1=t1, tau2=t2, n_boot=boot)

        def done(rep):
            if self.user_id != owner_id:
                return  # Do not show/save a report computed under another login.
            self._jm_report = rep
            if self.tab == 'jurimetry':
                self._jm_render_report(rep)
        for w in self._jm_res.winfo_children():
            w.destroy()
        K.state_panel(self._jm_res, 'loading', 'Обчислення індикаторів…', f'{len(ids)} рішень: усі пари, бутстреп ({boot} реплік), чутливість, внесок справ.')
        self.jobs.submit('research', job, done, self.job_error('Юриметрія'), label='Обчислення J*, H, D, A')

    def _jm_render_report(self, rep):
        box = self._jm_res
        for w in box.winfo_children():
            w.destroy()
        tk = self.tk
        from jurimetrics_ai.autonomous_engine.jurimetry import INDICATORS
        r, ci = rep.result, (rep.ci or {}).get('ci') or {}
        self.lbl(box, f'Індикатори · {rep.scope}', size=13, weight='bold', fg=CYAN, wraplength=1000, justify='left').pack(anchor='w', pady=(4, 2))
        self.lbl(box, f'n = {rep.n} рішень · з результатом {r["n_labelled"]} · зіставних пар {r["pairs_comparable"]} '
                      f'(розбіжних {r["pairs_discordant"]}; дуже схожих {r["pairs_strong"]}) · τ₁ = {rep.params["tau1"]}, '
                      f'τ₂ = {rep.params["tau2"]}, ваги {tuple(round(w, 2) for w in rep.params["weights"])}', size=9, fg=MUTED,
                 wraplength=1000, justify='left').pack(anchor='w')
        tiles = tk.Frame(box, bg=BG)
        tiles.pack(fill='x', pady=6)
        for key, val, scale in (('J', r['J'], 1), ('H', r['H'], 1), ('D', r['D'], 1), ('A', r['A'], 1)):
            t = tk.Frame(tiles, bg=PANEL, padx=12, pady=8)
            t.pack(side='left', fill='x', expand=True, padx=(0, 8))
            name = 'J*' if key == 'J' else key
            txt = '—' if val is None else (f'{val:.1f}' if key == 'J' else f'{val:.3f}')
            self.lbl(t, f'{name} = {txt}', size=17, weight='bold', fg=CYAN if val is not None else MUTED, bg=PANEL).pack(anchor='w')
            c = ci.get(key)
            sub = 'умови не виконано' if val is None else (f'95% ДІ {c[0]:.1f}–{c[1]:.1f}' if key == 'J' and c else
                                                         f'95% ДІ {c[0]:.3f}–{c[1]:.3f}' if c else 'ДІ: недостатньо реплік')
            self.lbl(t, sub, size=9, fg=MUTED, bg=PANEL).pack(anchor='w')
            K.Tooltip(t, INDICATORS[key]['name'] + '\n' + INDICATORS[key]['formula'] + '\n' + INDICATORS[key]['interpretation'], self.life)
        if r.get('A_conditional') is not None:
            self.lbl(box, f'A|τ₂ (частка розбіжних серед дуже схожих пар) = {r["A_conditional"]:.3f}', size=9, fg=MUTED).pack(anchor='w')
        for w in rep.undefined_reasons:
            self.lbl(box, '○ ' + w, size=10, fg=ORANGE, wraplength=1000, justify='left').pack(anchor='w')
        if rep.ci:
            self.lbl(box, f'Інтервали: {rep.ci["method"]}; реплік {rep.ci["n_boot"]}, seed {rep.ci["seed"]}; індикатор визначений у '
                          f'{rep.ci["share_defined"]:.0%} реплік.', size=9, fg=MUTED, wraplength=1000, justify='left').pack(anchor='w')
        for w in rep.warnings:
            self.lbl(box, '⚠ ' + w, size=9, fg=ORANGE, wraplength=1000, justify='left').pack(anchor='w')
        for n in rep.notes:
            self.lbl(box, 'ℹ ' + n, size=9, fg=MUTED, wraplength=1000, justify='left').pack(anchor='w')
        pi = rep.pairs_info
        self.lbl(box, f'Пари: усього з визначеними результатами {pi["total_labelled_pairs"]}; незіставні за нормою: '
                      f'{sum(pi["not_comparable_by_norm"].values())}; недостатньо ознак: {pi["insufficient_profile"]}.', size=9,
                 fg=MUTED).pack(anchor='w')
        bar = tk.Frame(box, bg=BG)
        bar.pack(fill='x', pady=6)
        self.btn(bar, 'Звіт дослідження (HTML)', self._jm_export_report, small=True, primary=True).pack(side='left')
        self.btn(bar, 'Пакет відтворюваності (JSON)', self._jm_export_repro, small=True).pack(side='left', padx=6)
        self.btn(bar, 'Внесок справ (CSV)', self._jm_export_contrib, small=True).pack(side='left')
        if rep.sensitivity:
            s = rep.sensitivity
            self.lbl(box, f'Аналіз чутливості: {s["verdict"]}' + (f'; J* від {s["J_range"][0]:.1f} до {s["J_range"][1]:.1f}' if s['J_range'] else ''),
                     size=11, weight='bold', fg=CYAN).pack(anchor='w', pady=(8, 2))
            holder = tk.Frame(box, bg=BG, height=210)
            holder.pack(fill='x')
            holder.pack_propagate(False)
            tv = K.tree(holder, [('f', 'Чинник', 130), ('v', 'Варіант', 330), ('j', 'J*', 70), ('d', 'D', 70), ('a', 'A', 70), ('p', 'пар', 70)])
            for i, row in enumerate(s['rows']):
                tv.insert('', 'end', iid=str(i), values=(row['factor'], row['variant'], _fmt(row['J'], 1), _fmt(row['D']),
                                                         _fmt(row['A']), _fmt(row['pairs'])))
        if rep.contributions:
            self.lbl(box, 'Внесок справ (вилучення по одній, ΔJ* = J*(усі) − J*(без справи)); подвійний клік — картка', size=11,
                     weight='bold', fg=CYAN).pack(anchor='w', pady=(10, 2))
            holder = tk.Frame(box, bg=BG, height=240)
            holder.pack(fill='x')
            holder.pack_propagate(False)
            tv = K.tree(holder, [('num', 'Справа', 140), ('court', 'Суд', 250), ('out', 'Результат', 100), ('pairs', 'пар', 60),
                                 ('disc', 'розбіжних', 80), ('dj', 'ΔJ*', 70), ('dd', 'ΔD', 70), ('dh', 'ΔH', 70)])
            for c in rep.contributions[:200]:
                tv.insert('', 'end', iid=str(c['case_id']), values=(c['case_number'] or f'#{c["case_id"]}', (c['court'] or '')[:50],
                                                                    c['outcome'], c['pairs'], c['discordant_pairs'], _fmt(c['delta_J'], 2),
                                                                    _fmt(c['delta_D'], 4), _fmt(c['delta_H'], 4)))
            tv.bind('<Double-1>', lambda e: tv.selection() and self.open_case_card(int(tv.selection()[0]),
                                                                                   demo=bool(rep.params.get('demo'))))

    def _jm_definitions(self):
        from jurimetrics_ai.autonomous_engine.jurimetry import INDICATORS
        lines = []
        for key in ('H', 'D', 'A', 'J'):
            d = INDICATORS[key]
            lines += [f'{"J*" if key == "J" else key} — {d["name"]}', f'  Визначення: {d["formula"]}', f'  Вибірка: {d["sample"]}',
                      f'  Інтерпретація: {d["interpretation"]}', f'  Умови застосування: {d["conditions"]}',
                      '  Обмеження: ' + ' '.join(d['limitations']), '']
        lines.append('Схожість пари s: 0, якщо норми різні (стаття або кодекс; частина — якщо відома в обох); інакше — знаковий '
                     'коефіцієнт Жаккара за розпізнаними ознаками (факти, докази, процесуальні обставини) з урахуванням заперечень: '
                     'кількість ознак з однаковою полярністю / кількість ознак, відомих хоча б в одній справі. Пари, де в профілі '
                     'менше 2 ознак, не оцінюються. Результат справи у схожості не використовується.')
        lines.append('Інтервали: кластерний бутстреп за справами (пари не є незалежними). Внесок справи: вилучення по одній.')
        K.show_text_window(self.root, 'Методика індикаторів J*, H, D, A', '\n'.join(lines), size='900x640')

    def _jm_export_report(self):
        rep = self._jm_report
        if not rep:
            return
        name = self.filedialog.asksaveasfilename(title='Звіт дослідження', defaultextension='.html', filetypes=[('HTML', '*.html')])
        if not name:
            return
        from jurimetrics_ai.autonomous_engine.jurimetry import INDICATORS
        from .charts import from_outcomes, research_report_html
        r, ci = rep.result, (rep.ci or {}).get('ci') or {}
        strat = None
        if self._jm_cohort is not None and self._jm_stratum is not None and self._jm_stratum < len(self._jm_cohort.strata):
            strat = self._jm_cohort.strata[self._jm_stratum]
        chart = from_outcomes(strat['outcomes'], title='Розподіл результатів у групі', scope=rep.scope,
                              demo=bool(rep.params.get('demo'))) if strat else None
        kv = {}
        for key in ('J', 'H', 'D', 'A'):
            val = r[key]
            c = ci.get(key)
            kv['J*' if key == 'J' else key] = ('не обчислюється (умови не виконано)' if val is None else
                                              f'{val:.3f}' + (f' (95% ДІ {c[0]:.3f}–{c[1]:.3f})' if c else ''))
        sections = [{'h': 'Когорта', 'text': rep.scope}, {'kv': {'рішень': rep.n, 'з визначеним результатом': r['n_labelled'],
                                                                'зіставних пар': r['pairs_comparable'], 'розбіжних пар': r['pairs_discordant']}},
                    {'h': 'Індикатори', 'kv': kv}, {'warn': rep.undefined_reasons + rep.warnings}, {'chart': chart},
                    {'h': 'Методика', 'list': [f'{"J*" if k == "J" else k}: {INDICATORS[k]["formula"]} Умови: {INDICATORS[k]["conditions"]}'
                                               for k in ('H', 'D', 'A', 'J')]},
                    {'h': 'Застереження', 'list': rep.notes}]
        if rep.sensitivity:
            sections.append({'h': 'Аналіз чутливості', 'text': rep.sensitivity['verdict']})
            sections.append({'table': {'cols': ['Чинник', 'Варіант', 'J*', 'D', 'A', 'пар'],
                                       'rows': [[x['factor'], x['variant'], _fmt(x['J'], 1), _fmt(x['D']), _fmt(x['A']), _fmt(x['pairs'])]
                                                for x in rep.sensitivity['rows']]}})
        sections.append({'h': 'Внесок справ (топ-30)', 'table': {'cols': ['Справа', 'Суд', 'Результат', 'Розбіжних пар', 'ΔJ*'],
                                                                 'rows': [[c['case_number'], c['court'], c['outcome'], c['discordant_pairs'],
                                                                           _fmt(c['delta_J'], 2)] for c in rep.contributions[:30]]}})
        try:
            Path(name).write_text(research_report_html('Юриметричне дослідження', sections, subtitle=rep.scope,
                                                       reproducibility=rep.reproducibility()), encoding='utf-8')
            self.notify(f'Звіт збережено: {name}', 'ok')
        except OSError as exc:
            self.notify(f'Звіт: {exc}', 'error')

    def _jm_export_repro(self):
        rep = self._jm_report
        if not rep:
            return
        name = self.filedialog.asksaveasfilename(title='Пакет відтворюваності', defaultextension='.json', filetypes=[('JSON', '*.json')])
        if name:
            try:
                Path(name).write_text(json.dumps(rep.reproducibility(), ensure_ascii=False, indent=1), encoding='utf-8')
                self.notify(f'Пакет відтворюваності збережено: {name}', 'ok')
            except OSError as exc:
                self.notify(str(exc), 'error')

    def _jm_export_contrib(self):
        rep = self._jm_report
        if not rep:
            return
        name = self.filedialog.asksaveasfilename(title='Внесок справ', defaultextension='.csv', filetypes=[('CSV', '*.csv')])
        if not name:
            return
        import csv
        try:
            with open(name, 'w', encoding='utf-8-sig', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['case_id', 'case_number', 'court', 'date', 'outcome', 'pairs', 'discordant_pairs', 'delta_J', 'delta_D', 'delta_H'])
                for c in rep.contributions:
                    w.writerow([c['case_id'], c['case_number'], c['court'], c['date'], c['outcome'], c['pairs'], c['discordant_pairs'],
                                c['delta_J'], c['delta_D'], c['delta_H']])
            self.notify(f'CSV збережено: {name}', 'ok')
        except OSError as exc:
            self.notify(str(exc), 'error')

    def _jm_verify(self):
        name = self.filedialog.askopenfilename(title='Пакет відтворюваності', filetypes=[('JSON', '*.json')])
        if not name:
            return
        try:
            pkg = json.loads(Path(name).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            self.notify(f'Файл: {exc}', 'error')
            return
        eng = self.ai_engine

        def job():
            from jurimetrics_ai.autonomous_engine.jurimetry import verify_reproducibility
            return verify_reproducibility(eng, pkg, demo=bool((pkg.get('params') or {}).get('demo')))

        def done(res):
            if res['reproduced']:
                self.notify('Відтворено: дані (відбиток) і всі результати збігаються.', 'ok', seconds=12)
            else:
                K.show_text_window(self.root, 'Результат перевірки відтворюваності', json.dumps(res, ensure_ascii=False, indent=2))
        self.jobs.submit('research', job, done, self.job_error('Відтворюваність'), label='Перевірка відтворюваності')

    # ═════════════════════════════ СТАТИСТИКА ═════════════════════════════
    def draw_statistics(self):
        tk, ttk = self.tk, self.ttk
        self.heading('Статистика', 'Розподіли результатів, динаміка за роками, суди й докази — лише з реальних записів (ДЕМО окремо). '
                                   'Частки з 95% інтервалом Вілсона (для n < 30 — також точний інтервал Клоппера — Пірсона); '
                                   'при малих n показуються лише кількості.')
        preset = getattr(self, 'stats_preset_ids', None)
        f = tk.Frame(self.content, bg=BG)
        f.pack(fill='x')
        if preset:
            ids, scope, demo = preset
            self.lbl(f, f'Вибірка: {scope} ({len(ids or [])} рішень)', size=10, fg=CYAN).pack(side='left')
            self.btn(f, 'Скинути до фільтрів', lambda: (setattr(self, 'stats_preset_ids', None), self.show('statistics')), small=True,
                     kind='ghost').pack(side='left', padx=8)
        else:
            self.lbl(f, 'Норма', size=9, fg=MUTED).pack(side='left', padx=(0, 4))
            K.entry(f, self.article, width=16).pack(side='left', ipady=5, padx=(0, 10))
            self.lbl(f, 'Суд', size=9, fg=MUTED).pack(side='left', padx=(0, 4))
            K.entry(f, self.court_filter, width=16).pack(side='left', ipady=5, padx=(0, 10))
            self.lbl(f, 'Рік', size=9, fg=MUTED).pack(side='left', padx=(0, 4))
            K.entry(f, self.year_filter, width=9).pack(side='left', ipady=5, padx=(0, 10))
            self._st_inst = getattr(self, '_st_inst', None) or tk.StringVar(value=_INST[0][1])
            ttk.Combobox(f, textvariable=self._st_inst, values=[t for _, t in _INST], state='readonly', width=26,
                         style='JM.TCombobox').pack(side='left', padx=(0, 10))
            ttk.Checkbutton(f, text='ДЕМО', variable=self.demo, style='JM.TCheckbutton', command=self._update_header).pack(side='left')
        self.btn(f, 'Оновити', self.refresh_statistics, primary=True).pack(side='left', padx=8)
        self.statistics_box = tk.Frame(self.content, bg=BG)
        self.statistics_box.pack(fill='both', expand=True, pady=8)
        cached = getattr(self, '_stats_cache', None)
        if cached and cached[0] == self._stats_key():
            self._stats_render(cached[1])
        else:
            self.refresh_statistics()

    def _stats_key(self):
        preset = getattr(self, 'stats_preset_ids', None)
        if preset:
            return ('ids', tuple(preset[0] or ()), preset[2])
        return ('f', self.article.get(), self.court_filter.get(), self.year_filter.get(),
                getattr(self, '_st_inst', None) and self._st_inst.get(), self.demo.get())

    def refresh_statistics(self):
        from jurimetrics_ai.autonomous_engine.search_service import SearchFilters
        svc = self.ai_engine.search_service
        preset = getattr(self, 'stats_preset_ids', None)
        key = self._stats_key()
        if preset:
            ids, scope, demo = preset
            filters = None
        else:
            inst = next((k for k, t in _INST if getattr(self, '_st_inst', None) and t == self._st_inst.get()), '')
            filters = SearchFilters(norm=self.article.get().strip(), court=self.court_filter.get().strip(),
                                    year=self.year_filter.get().strip(), instance=inst)
            ids, scope, demo = None, '', self.demo.get()

        def job():
            return svc.statistics(filters, demo=demo, ids=list(ids) if ids else None, scope=scope)

        def done(rep):
            self._stats_cache = (key, rep)
            if self.tab == 'statistics':
                self._stats_render(rep)
        try:
            for w in self.statistics_box.winfo_children():
                w.destroy()
            K.state_panel(self.statistics_box, 'loading', 'Обчислення статистики…')
        except (AttributeError, self.tk.TclError):
            pass
        self.jobs.submit('research', job, done, self.job_error('Статистика'), label='Обчислення статистики')

    def _stats_render(self, rep: dict):
        box = self.statistics_box
        for w in box.winfo_children():
            w.destroy()
        tk = self.tk
        from jurimetrics_ai.autonomous_engine.statistics import MIN_N, clopper_pearson
        from .charts import ChartCanvas, from_counts, from_stats_section
        demo = 'ДЕМО' in ' '.join(rep.get('warnings', [])) or bool(rep.get('filters') is None and getattr(self, 'stats_preset_ids', (0, 0, False))[2])
        self.lbl(box, f'{rep.get("scope", "")} · n = {rep["n"]}', size=12, weight='bold', fg=CYAN, wraplength=1000, justify='left').pack(anchor='w')
        if rep.get('data_status'):
            self.lbl(box, 'Статус даних: ' + ', '.join(f'{k}: {v}' for k, v in rep['data_status'].items()), size=9, fg=MUTED).pack(anchor='w')
        for w in rep.get('warnings', []):
            self.lbl(box, '⚠ ' + w, size=9, fg=ORANGE, wraplength=1000, justify='left').pack(anchor='w')
        if not rep['n']:
            K.state_panel(box, 'empty', 'Немає рішень у вибірці', 'Змініть фільтри або імпортуйте дані.',
                          [('Дані та імпорт', lambda: self.show('data'))])
            return
        self._stats_specs = []
        sec = next((s for s in rep.get('sections', []) if s['key'] == 'outcomes'), None)
        spec = from_stats_section(sec, scope=rep.get('scope', ''), demo=demo, title='Результати рішень') if sec else None
        if spec:
            self._chart_block(box, spec)
        ids = rep.get('case_ids') or []
        try:
            light = {r['id']: r for r in self.ai_engine.search_service.light_rows(False)} if not demo else {}
        except Exception:  # noqa: BLE001
            light = {}
        if light and ids:
            from collections import Counter, defaultdict
            years = Counter((light[i]['decision_date'] or '')[:4] for i in ids if i in light and light[i]['decision_date'])
            ymap = defaultdict(list)
            for i in ids:
                if i in light and light[i]['decision_date']:
                    ymap[light[i]['decision_date'][:4]].append(i)
            if years:
                self._chart_block(box, from_counts('Кількість рішень за роками', sorted(years.items()), x_title='Кількість рішень',
                                                   y_title='Рік ухвалення', scope=rep.get('scope', ''), case_ids=ymap))
            courts = Counter(light[i]['court'] for i in ids if i in light and light[i]['court'])
            cmap = defaultdict(list)
            for i in ids:
                if i in light and light[i]['court']:
                    cmap[light[i]['court']].append(i)
            if courts:
                self._chart_block(box, from_counts('Кількість рішень за судами (топ-12)', courts.most_common(12), x_title='Кількість рішень',
                                                   y_title='Суд', scope=rep.get('scope', ''), case_ids=cmap))
        t = K.text_box(box, height=16)
        for sec in rep.get('sections', []):
            t.insert('end', f'{sec["title"]} (n = {sec["n"]})\n', 'h')
            for r in sec['rows'][:20]:
                if 'share' in r:
                    extra = ''
                    if r['n'] < 30:
                        lo, hi = clopper_pearson(r['k'], r['n'])
                        extra = f'; точний ДІ {lo:.0%}–{hi:.0%}'
                    if 'p_holm' in r:
                        extra += f'; p(Голм) = {r["p_holm"]}'
                    if r.get('insufficient') or not r.get('n'):
                        t.insert('end', f'  {r["label"]}: {r["k"]} з {r["n"]} — недостатньо даних для оцінки частки\n')
                    else:
                        t.insert('end', f'  {r["label"]}: {r["k"]} з {r["n"]} ({r["share"]:.0%}; ДІ Вілсона {r["ci_low"]:.0%}–{r["ci_high"]:.0%}{extra})\n')
                elif 'present' in r:
                    t.insert('end', f'  {r["label"]}: є — {r["present"]}, відсутнє — {r["absent"]}, не згадано — {r["not_mentioned"]}'
                                    f', не досліджено — {r.get("not_examined", 0)}, недопустимо — {r.get("inadmissible", 0)}\n')
                else:
                    t.insert('end', f'  {r["label"]}: n = {r.get("n")}\n')
            for n_ in sec.get('notes', []):
                t.insert('end', '  ' + n_ + '\n', 'muted')
            t.insert('end', '\n')
        t.insert('end', f'Частки показуються при n ≥ {MIN_N}; при множинних порівняннях застосовано поправку Голма. '
                        'Статистика описова: вона не прогнозує рішення і не доводить причинності.\n', 'muted')
        t.configure(state='disabled')
        bar = tk.Frame(box, bg=BG)
        bar.pack(fill='x', pady=6)
        self.btn(bar, 'Звіт (HTML з діаграмами)', lambda: self._stats_report(rep), small=True, primary=True).pack(side='left')
        self.btn(bar, 'Юриметрія для цієї вибірки', lambda: self._stats_to_jurimetry(rep), small=True, kind='ghost').pack(side='left', padx=6)

    def _chart_block(self, parent, spec):
        from .charts import ChartCanvas
        self._stats_specs.append(spec)
        h = 90 + 32 * min(12, len(spec.data))
        cc = ChartCanvas(parent, height=h, on_pick=lambda d, s=spec: self.show_case_list(
            f'{d.label}: {int(d.value)}' + (f' з {d.n}' if s.mode == 'share' else ''), d.case_ids, demo=s.demo))
        cc.pack(fill='x', pady=(6, 0))
        cc.set(spec)
        self.btn(parent, 'Експорт діаграми (PNG / SVG / CSV)', lambda s=spec: self.export_chart_dialog(s), small=True,
                 kind='ghost').pack(anchor='e')

    def _stats_report(self, rep):
        name = self.filedialog.asksaveasfilename(title='Звіт статистики', defaultextension='.html', filetypes=[('HTML', '*.html')])
        if not name:
            return
        from .charts import research_report_html
        sections = [{'h': 'Вибірка', 'text': f'{rep.get("scope", "")}; n = {rep["n"]}'}, {'warn': rep.get('warnings', [])}]
        for s in getattr(self, '_stats_specs', []):
            sections.append({'chart': s})
        for sec in rep.get('sections', []):
            rows = [[r['label'], r.get('k', ''), r.get('n', ''), f'{r["share"]:.1%}' if 'share' in r else '',
                     f'{r["ci_low"]:.1%}–{r["ci_high"]:.1%}' if 'ci_low' in r else ''] for r in sec['rows'][:30]]
            sections.append({'h': sec['title'], 'table': {'cols': ['Категорія', 'k', 'n', 'Частка', '95% ДІ'], 'rows': rows}})
            if sec.get('notes'):
                sections.append({'list': sec['notes']})
        try:
            Path(name).write_text(research_report_html('Статистичний звіт', sections, subtitle=rep.get('scope', ''),
                                                       reproducibility={'case_ids': rep.get('case_ids'), 'filters': rep.get('filters')}),
                                  encoding='utf-8')
            self.notify(f'Звіт збережено: {name}', 'ok')
        except OSError as exc:
            self.notify(str(exc), 'error')

    def _stats_to_jurimetry(self, rep):
        ids = rep.get('case_ids') or []
        if not ids:
            return
        from jurimetrics_ai.autonomous_engine.cohorts import CohortReport
        demo = bool(getattr(self, 'stats_preset_ids', None) and self.stats_preset_ids[2])
        self._jm_vars()
        self._jm_cohort = CohortReport(spec={'demo': demo}, scope=rep.get('scope', ''), n_candidates=len(ids), n=len(ids), excluded={},
                                       strata=[{'key': 'all', 'label': 'уся вибірка статистики (без поділу на групи)', 'instance': '',
                                                'edition': '', 'n': len(ids), 'n_labelled': rep['n'], 'outcomes': [],
                                                'completeness': {'full_text_share': 0.0, 'verified_share': 0.0, 'outcome_known_share': 0.0,
                                                                 'exact_norm_share': 0.0},
                                                'homogeneity': {}, 'comparable': False,
                                                'reasons': ['групи не перевірено на однорідність — сформуйте когорту в конструкторі'],
                                                'courts': [], 'divergences': [], 'case_ids': ids}],
                                       editions_known=False, warnings=['Вибірку передано зі «Статистики» без поділу на зіставні групи.'],
                                       notes=[], case_ids=ids)
        self._jm_report = None
        self._jm_stratum = 0
        self.show('jurimetry')

    # ═════════════════════════════ КАРТА РОЗБІЖНОСТЕЙ ═════════════════════════════
    def draw_explorer(self):
        tk = self.tk
        self.heading('Карта розбіжностей', 'Пари дуже схожих рішень (та сама норма, збіг ознак) з різними результатами і суди, '
                                           'що відрізняються від решти групи. Це КАНДИДАТИ для експертної перевірки — не докази '
                                           'незаконності чи корупції.')
        src = tk.Frame(self.content, bg=BG)
        src.pack(fill='x')
        if getattr(self, '_jm_cohort', None) is not None and self._jm_cohort.strata:
            k = self._jm_stratum if self._jm_stratum is not None and self._jm_stratum < len(self._jm_cohort.strata) else 0
            s = self._jm_cohort.strata[k]
            self.lbl(src, f'Когорта з «Юриметрії»: {self._jm_cohort.scope} · група: {s["label"]} ({s["n"]} рішень)', size=10,
                     fg=CYAN, wraplength=900, justify='left').pack(side='left')
            self.btn(src, 'Побудувати карту', lambda: self._ex_run(s['case_ids'], bool(self._jm_cohort.spec.get('demo')), s),
                     primary=True).pack(side='right')
        else:
            K.state_panel(self.content, 'info', 'Спершу сформуйте когорту', 'Карта будується для зіставної групи з конструктора когорт '
                                                                            '(«Юриметрія»): одна норма, одна інстанція.',
                          [('Відкрити «Юриметрію»', lambda: self.show('jurimetry'))])
            return
        self._ex_canvas = tk.Canvas(self.content, bg=PANEL, height=260, highlightthickness=0)
        self._ex_canvas.pack(fill='x', pady=8)
        self._ex_box = tk.Frame(self.content, bg=BG)
        self._ex_box.pack(fill='both', expand=True)
        cached = getattr(self, '_ex_cache', None)
        if cached and cached[0] == tuple(s['case_ids']):
            self._ex_render(cached[1], s)
        else:
            self._ex_canvas.create_text(16, 24, anchor='w', fill=MUTED, text='Натисніть «Побудувати карту».', font=('Segoe UI', 10))

    def _ex_run(self, ids, demo, stratum):
        eng = self.ai_engine
        try:
            t1, t2, _ = self._jm_params()
        except ValueError:
            t1, t2 = 0.65, 0.85

        def job():
            from jurimetrics_ai.autonomous_engine import jurimetry as J
            cases = J.case_vectors(eng, list(ids), demo=demo)
            if not demo:
                cases = [c for c in cases if not c.is_demo]
            pairs = J.build_pairs(cases, min_tau=t1)
            cand = sorted((e for e in pairs.edges if e[3] and e[2] >= t2), key=lambda e: -e[2])
            comp = [e for e in pairs.edges if e[2] >= t1]
            return {'cases': cases, 'cand': cand[:500], 'comp': comp, 'tau1': t1, 'tau2': t2, 'n_cand': len(cand)}

        def done(res):
            self._ex_cache = (tuple(ids), res)
            if self.tab == 'explorer':
                self._ex_render(res, stratum)
        self.jobs.submit('research', job, done, self.job_error('Карта розбіжностей'), label='Побудова карти розбіжностей')

    def _ex_render(self, res, stratum):
        cases, cand = res['cases'], res['cand']
        c = self._ex_canvas
        c.delete('all')
        deg = {}
        for i, j, s, d in cand:
            deg[i] = deg.get(i, 0) + 1
            deg[j] = deg.get(j, 0) + 1
        nodes = [k for k, _ in sorted(deg.items(), key=lambda kv: -kv[1])[:36]]
        w = max(400, c.winfo_width())
        if not nodes:
            c.create_text(16, 24, anchor='w', fill=MUTED, font=('Segoe UI', 10),
                          text=f'Дуже схожих пар (s ≥ {res["tau2"]}) з різними результатами не виявлено.')
        else:
            cx, cy, rx, ry = w / 2, 128, min(w * 0.42, 420), 100
            pos = {k: (cx + rx * math.cos(2 * math.pi * i / len(nodes)), cy + ry * math.sin(2 * math.pi * i / len(nodes)))
                   for i, k in enumerate(nodes)}
            ns = set(nodes)
            for i, j, s, d in res['comp']:
                if i in ns and j in ns and not d:
                    c.create_line(*pos[i], *pos[j], fill='#375c83')
            for i, j, s, d in cand:
                if i in ns and j in ns:
                    c.create_line(*pos[i], *pos[j], fill='#ed7888', width=2)
            for k in nodes:
                x, y = pos[k]
                col = GREEN if cases[k].outcome in ('closed', 'acquittal', 'released', 'returned', 'overturned', 'remanded') else CYAN
                c.create_oval(x - 7, y - 7, x + 7, y + 7, fill=col, outline='')
                c.create_text(x, y + 15, text=(cases[k].case_number or str(cases[k].id))[-14:], fill=INK, font=('Segoe UI', 7))
            c.create_text(12, 248, anchor='w', fill=MUTED, font=('Segoe UI', 8),
                          text='червоні лінії — дуже схожі пари з різним результатом; сині — зіставні з однаковим; '
                               'зелені вузли — сприятливий для особи результат')
        box = self._ex_box
        for wdg in box.winfo_children():
            wdg.destroy()
        self.lbl(box, f'Кандидатів для перевірки (s ≥ {res["tau2"]}, різні результати): {res["n_cand"]}', size=11, weight='bold',
                 fg=CYAN).pack(anchor='w')
        holder = self.tk.Frame(box, bg=BG, height=230)
        holder.pack(fill='x')
        holder.pack_propagate(False)
        tv = K.tree(holder, [('a', 'Справа А', 140), ('ra', 'Результат А', 120), ('b', 'Справа Б', 140), ('rb', 'Результат Б', 120),
                             ('s', 'Схожість', 80), ('st', 'Статус', 230)])
        for n, (i, j, s, d) in enumerate(cand[:500]):
            a, b = cases[i], cases[j]
            tv.insert('', 'end', iid=f'{a.id}:{b.id}', values=(a.case_number or a.id, a.outcome, b.case_number or b.id, b.outcome,
                                                               f'{s:.2f}', 'кандидат для експертної перевірки'))

        def open_pair(_=None):
            sel = tv.selection()
            if sel:
                a, b = sel[0].split(':')
                self.compare_basket = [int(a), int(b)]
                self.compare_demo = bool(self._jm_cohort.spec.get('demo')) if self._jm_cohort else False
                self.show('compare')
        tv.bind('<Double-1>', open_pair)
        self.lbl(box, 'Подвійний клік — порівняння пари (повні тексти, критерії, можливі пояснення).', size=9, fg=MUTED).pack(anchor='w')
        divs = stratum.get('divergences') or []
        self.lbl(box, 'Суди, що відрізняються від решти групи (частка сприятливих результатів; Фішер, поправки Голма і БХ)',
                 size=11, weight='bold', fg=CYAN).pack(anchor='w', pady=(10, 2))
        t = K.text_box(box, height=12)
        if not divs:
            tested = [x for x in stratum.get('courts', []) if 'p_fisher' in x]
            t.insert('end', ('Статистично значущих відмінностей між судами не виявлено (q_БХ < 0.05) серед '
                             f'{len(tested)} перевірених судів.\n') if tested else
                     'Для перевірки потрібно ≥ 10 рішень у суді та ≥ 10 у решті групи — показано лише описові частки.\n', 'muted')
        for dv in divs:
            t.insert('end', f'{dv["court"]}: {dv["share"]:.0%} проти {dv["rest_share"]:.0%} у решті; p = {dv["p_fisher"]}, '
                            f'p(Голм) = {dv["p_holm"]}, q(БХ) = {dv["q_bh"]} — {dv["status"]}\n', 'h')
            conf = dv['confounders']
            t.insert('end', '  Рік: ' + conf['year']['note'] + f' (CMH χ² = {conf["year"]["cmh"].get("chi2")}, p = {conf["year"]["cmh"].get("p_value")})\n',
                     'warn' if conf['year'].get('explains') else None)
            t.insert('end', '  Склад справ: ' + conf['case_mix']['note'] + '\n')
            for d in conf['case_mix']['differences'][:6]:
                t.insert('end', f'    {d["concept"]} ({d["kind"]}): суд {d["court_share"]:.0%} · решта {d["rest_share"]:.0%}\n', 'muted')
            comp = conf['completeness']
            t.insert('end', f'  Повнота даних: повні тексти — суд {comp["court_full_text"]:.0%} / решта {comp["rest_full_text"]:.0%}; '
                            f'низька впевненість результату — {comp["court_low_conf"]:.0%} / {comp["rest_low_conf"]:.0%}\n', 'muted')
            if 'edition' in conf:
                t.insert('end', f'  Редакції закону: суд {conf["edition"]["court"]} · решта {conf["edition"]["rest"]}\n', 'muted')
        t.insert('end', '\nРозбіжності можуть пояснюватися доказами, процедурою, періодом, редакцією закону, складом справ і якістю '
                        'даних. Висновки про незаконність або корупцію на цій підставі робити не можна.\n', 'muted')
        t.configure(state='disabled')
