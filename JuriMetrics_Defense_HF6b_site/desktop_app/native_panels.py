"""Native Tkinter research modules. This is not an embedded browser."""
from __future__ import annotations
import json
import math
from collections import Counter
from .native_science import analyze_cohort, similarity, pair_features, wilson_interval
from .case_ai import outcome_category

from .ui_kit import BG, CYAN, GREEN, INK, MUTED, PANEL, SURFACE  # єдина тема (v20.3)

class NativePanels:
    def _notice(self, message):
        self.lbl(self.content,message,fg=MUTED,wraplength=760,justify='left').pack(anchor='w',pady=8)

    def _block(self,title,subtitle):
        box=self.tk.Frame(self.content,bg=PANEL,padx=17,pady=11)
        box.pack(fill='x',pady=6)
        self.lbl(box,title,bg=PANEL,fg=CYAN,size=13,weight='bold').pack(anchor='w')
        self.lbl(box,subtitle,bg=PANEL,fg=MUTED,wraplength=760,justify='left').pack(anchor='w',pady=5)
        return box

    def _research_rows(self):
        return [r for r in self.store.all_records() if r.kind!='DEMO']

    def draw_dashboard(self):
        self.heading('Аналітична панель','Показники обчислюються з поточної локальної бази, DEMO виключено.')
        try: records=self._research_rows()
        except (RuntimeError,OSError) as exc:
            self._notice('Помилка бази: '+str(exc));return
        summary=analyze_cohort(records)
        metrics=self.tk.Frame(self.content,bg=BG);metrics.pack(fill='x',pady=6)
        for title,num in [('Рішень',summary.n),('З результатом',summary.labelled),('Перевірено',summary.verified),
                           ('Судів',len(summary.courts))]:
            tile=self.tk.Frame(metrics,bg=PANEL,padx=13,pady=9)
            tile.pack(side='left',fill='x',expand=True,padx=4)
            self.lbl(tile,str(num),bg=PANEL,size=21,weight='bold',fg=CYAN).pack(anchor='w')
            self.lbl(tile,title,bg=PANEL,size=9,fg=MUTED).pack(anchor='w')
        index=f'{summary.exploratory_index:.1f}/100' if summary.exploratory_index is not None else 'Недоступно (мала вибірка)'
        self._block('Експериментальний індекс J*',index+' · не оцінка корупції і не доведена правова невизначеність')
        diagram=self.tk.Frame(self.content,bg=BG);diagram.pack(fill='both',expand=True,pady=9)
        self._draw_ai_bars(diagram,'Результати',summary.outcome_counts,denominator=summary.labelled)
        self._draw_ai_bars(diagram,'Роки',summary.years,denominator=sum(n for _,n in summary.years))
        self._block('Суди в доступній вибірці',', '.join(f'{x}: {v}' for x,v in summary.courts[:6]) or 'Даних немає')
        self._notice('Кількість рішень не тотожна кількості незалежних юридичних ситуацій. Дані з неперевіреними джерелами позначаються окремо.')
        self.btn(self.content,'Відкрити Contradiction Explorer',lambda:self.show('explorer'),primary=True).pack(anchor='e',pady=6)

    def draw_compare(self):
        self.heading('Порівняння судових рішень','Вибери рівно два рядки (Ctrl+клік), щоб порівняти факти, норму та результат.')
        try:self.compare_rows=self._research_rows()[:500]
        except RuntimeError as exc:self._notice(str(exc));return
        table=self.ttk.Treeview(self.content,columns=('number','article','court','outcome'),show='headings',
                                selectmode='extended',height=12,style='JM.Treeview')
        for key,title,width in [('number','Номер',135),('article','Стаття',70),('court','Суд',200),('outcome','Результат',210)]:
            table.heading(key,text=title);table.column(key,width=width,stretch=True)
        for i,r in enumerate(self.compare_rows):
            table.insert('','end',iid=str(i),values=(r.case_number or r.uid,r.article,r.court[:40],r.outcome[:50]))
        table.pack(fill='both',expand=True,pady=5)
        self.compare_table=table
        controls=self.tk.Frame(self.content,bg=BG);controls.pack(fill='x')
        self.btn(controls,'Порівняти вибране',self.compare_selected,primary=True).pack(side='left',pady=9)
        self.btn(controls,'Позначити: зіставні',lambda:self.label_selected_pair(1)).pack(side='left',padx=7)
        self.btn(controls,'Позначити: НЕ зіставні',lambda:self.label_selected_pair(0)).pack(side='left')
        self._notice('Розмітка є думкою експерта щодо порівнюваності фактів, не оцінкою правомірності рішення. Потребує локального акаунта.')

    def _chosen_compare(self):
        inds=self.compare_table.selection()
        if len(inds)!=2: raise ValueError('Вибери рівно два рішення у таблиці (Ctrl+клік).')
        return [self.compare_rows[int(i)] for i in inds]

    def compare_selected(self):
        try:a,b=self._chosen_compare()
        except ValueError as exc:self.messagebox.showinfo('Порівняння',str(exc));return
        dialog=self.tk.Toplevel(self.root);dialog.title('JuriMetrics · порівняння')
        dialog.geometry('860x640');dialog.configure(bg=BG)
        from tkinter.scrolledtext import ScrolledText
        info=ScrolledText(dialog,bg=PANEL,fg=INK,insertbackground=INK,font=('Segoe UI',11),wrap='word')
        info.pack(fill='both',expand=True,padx=17,pady=17)
        a1,p1,words=pair_features(a,b)
        lines=['ПОРІВНЯННЯ ДВОХ РІШЕНЬ','',f'Фактична текстова схожість: {words:.2%}',
               f'Попередній інтегральний коефіцієнт: {similarity(a,b):.3f} (не ймовірність)',
               f'Однакова стаття: {"так" if a1 else "ні / даних немає"}',
               f'Однакова частина: {"так" if p1 else "ні / даних немає"}','',
               f'1) {a.case_number} · ст. {a.article} ч. {a.part} · {a.date} · {a.court}',
               f'Результат: {a.outcome}\nДжерело: {a.url or "не вказано"}\nОбставини: {a.circumstances[:5000]}','',
               f'2) {b.case_number} · ст. {b.article} ч. {b.part} · {b.date} · {b.court}',
               f'Результат: {b.outcome}\nДжерело: {b.url or "не вказано"}\nОбставини: {b.circumstances[:5000]}','',
               'ПОПЕРЕДЖЕННЯ: навіть за високого текстового сходження різний результат може пояснюватися законними '
               'відмінностями доказів, процесу, складу правопорушення, редакції норми. Потрібна людська перевірка.']
        info.insert('1.0','\n'.join(lines));info.config(state='disabled')

    def label_selected_pair(self,label:int):
        if not self.user_id:
            self.messagebox.showinfo('Розмітка','Спершу увійди до локального акаунта.');return
        try:
            a,b=self._chosen_compare()
            from tkinter import simpledialog
            note=simpledialog.askstring('Експертна розмітка','Пояснення (за бажанням):',parent=self.root) or ''
            self.store.label_pair(self.user_id,a.uid,b.uid,label,note)
            self.status.set('Пару розмічено для дослідницького навчання.')
        except ValueError as exc:self.messagebox.showwarning('Розмітка',str(exc))

    def draw_explorer(self):
        self.heading('Contradiction Explorer','Граф схожості справ. Червоні зв’язки — різні результати при текстовій схожості, а НЕ доведене протиріччя.')
        controls=self.tk.Frame(self.content,bg=BG);controls.pack(fill='x',pady=5)
        self.lbl(controls,'Стаття',fg=MUTED).pack(side='left',padx=7)
        self._entry(controls,self.article,width=13).pack(side='left',ipady=7)
        self.btn(controls,'Побудувати граф',self.render_explorer,primary=True).pack(side='left',padx=10)
        self.explorer_result=self.tk.Frame(self.content,bg=BG)
        self.explorer_result.pack(fill='both',expand=True)
        self.render_explorer()

    def render_explorer(self):
        for widget in self.explorer_result.winfo_children():widget.destroy()
        try: records=self.store.search('',self.article.get(),limit=5000)
        except RuntimeError as exc:self._notice(str(exc));return
        # Higher priority to fully described, labelled cases. Graph is a stated subset.
        cohort=records[:90]
        report=analyze_cohort(cohort,max_graph=90)
        kpi=(f'У вибірці: {len(records)} записів | пар із високою схожістю та відомим результатом: '
             f'{report.high_similarity_pairs} | різних виходів: {report.flagged_pairs} | '
             f'J*: {report.exploratory_index:.1f}' if report.exploratory_index is not None else
             f'У вибірці: {len(records)} | пар для порівняння: {report.high_similarity_pairs} | J*: недостатньо даних')
        self.lbl(self.explorer_result,kpi,fg=CYAN,wraplength=800,justify='left').pack(anchor='w',pady=6)
        self.lbl(self.explorer_result,report.caution,fg=MUTED,wraplength=800,justify='left',size=9).pack(anchor='w')
        canvas=self.tk.Canvas(self.explorer_result,bg=PANEL,height=255,highlightthickness=0)
        canvas.pack(fill='x',pady=9)
        # Canvas redraw: deterministic radial placements; no Graphviz or external server.
        edges=report.comparisons[:140]
        nodes=list({r.uid:r for e in edges for r in (e.a,e.b)}.values())[:34]
        def paint(event):
            canvas.delete('all')
            if not nodes:
                canvas.create_text(20,35,anchor='w',fill=MUTED,text='Немає пов’язаних справ за обраним порогом.')
                return
            cx=event.width/2;cy=126;rx=max(60,min(280,event.width*.39));ry=94
            pos={r.uid:(cx+rx*math.cos(2*math.pi*i/len(nodes)),cy+ry*math.sin(2*math.pi*i/len(nodes)))
                 for i,r in enumerate(nodes)}
            for e in edges:
                if e.a.uid in pos and e.b.uid in pos:
                    ax,ay=pos[e.a.uid];bx,by=pos[e.b.uid]
                    canvas.create_line(ax,ay,bx,by,fill='#ed7888' if e.differs else '#375c83',width=2 if e.differs else 1)
            for r in nodes:
                x,y=pos[r.uid]
                canvas.create_oval(x-8,y-8,x+8,y+8,fill=CYAN,outline='')
                canvas.create_text(x,y+16,text=(r.case_number or r.uid)[-13:],font=('Segoe UI',8),fill=INK)
        canvas.bind('<Configure>',paint)
        table=self.ttk.Treeview(self.explorer_result,columns=('a','b','similarity','result'),show='headings',
                                style='JM.Treeview',height=7)
        for col,title,size in [('a','Справа A',150),('b','Справа B',150),('similarity','Схожість',100),('result','Різниця',195)]:
            table.heading(col,text=title);table.column(col,width=size,stretch=True)
        for i,e in enumerate(report.comparisons[:150]):
            table.insert('','end',iid=str(i),values=(e.a.case_number,e.b.case_number,
                         f'{e.score:.2%}','Потребує перевірки' if e.differs else 'Однаковий тип виходу'))
        table.pack(fill='both',expand=True)
        self.explorer_edges=report.comparisons
        table.bind('<Double-1>',lambda _ : self._open_graph_edge(table))

    def _open_graph_edge(self,table):
        if not table.selection():return
        edge=self.explorer_edges[int(table.selection()[0])]
        self.messagebox.showinfo('Кандидат для перевірки',f'{edge.a.case_number} / {edge.b.case_number}\n'
            f'Схожість: {edge.score:.2%}\nРезультати: {edge.a.outcome} / {edge.b.outcome}\n'
            f'Джерела: {edge.a.url or "відсутнє"} / {edge.b.url or "відсутнє"}\n'
            'Для наукового висновку потрібна перевірка доказів, процедури та редакції закону.')

    def draw_account(self):
        self.heading('Особистий кабінет','Локальний акаунт лише на цьому ПК. Паролі хешуються PBKDF2; онлайн-сервера немає.')
        if self.user_id:
            self._block('Користувач: '+self.username,'Дані акаунта залишаються в native_records.sqlite3. Без пароля до іншого акаунта доступу немає.')
            self.btn(self.content,'Вийти з акаунта',self.logout).pack(anchor='w',pady=6)
            favs=self.store.favorites(self.user_id)
            self._block('Обране та нотатки',f'{len(favs)} записів. Відкрий рішення в пошуку та натисни «До обраного».')
            for uid,note,_ in favs[:9]:
                self.lbl(self.content,uid+' · '+(note[:85] or '(без нотатки)'),fg=MUTED).pack(anchor='w',pady=2)
            reports=self.store.saved_analyses(self.user_id)
            self._block('Збережені аналізи',f'{len(reports)} звітів у локальній базі')
            for report_id,created,narrative,article,_ in reports[:8]:
                self.lbl(self.content,f'#{report_id}  {created[:16]}  ст. {article} · {narrative[:65]}',fg=MUTED).pack(anchor='w',pady=2)
            self.btn(self.content,'Перейти до наукової лабораторії',lambda:self.show('lab'),primary=True).pack(anchor='w',pady=12)
            return
        self._block('Вхід або реєстрація','Використовуй локальний логін і пароль. Це не обліковий запис Django.')
        self.local_username=self.tk.StringVar();self.local_password=self.tk.StringVar()
        f=self.tk.Frame(self.content,bg=BG);f.pack(anchor='w',pady=10)
        self.lbl(f,'Логін',fg=MUTED).pack(anchor='w')
        self._entry(f,self.local_username,width=30).pack(ipady=8,pady=(5,12))
        self.lbl(f,'Пароль (мінімум 10 символів)',fg=MUTED).pack(anchor='w')
        ent=self._entry(f,self.local_password,width=30);ent.configure(show='●');ent.pack(ipady=8,pady=5)
        buttons=self.tk.Frame(self.content,bg=BG);buttons.pack(anchor='w',pady=7)
        self.btn(buttons,'Увійти',lambda:self.account_action(False),primary=True).pack(side='left',padx=(0,12))
        self.btn(buttons,'Зареєструвати',lambda:self.account_action(True)).pack(side='left')
        self._notice('Гостьовий режим залишається доступним без входу. База локальна й не зашифрована повністю: бережи пристрій та резервні копії.')

    def account_action(self,register):
        username=self.local_username.get();password=self.local_password.get()
        try:
            uid=self.store.register_user(username,password) if register else self.store.login_user(username,password)
            if uid is None:raise ValueError('Логін або пароль неправильний.')
            self.user_id=uid;self.username=username.strip();self.show('account')
            self.status.set('Локальний профіль: '+self.username)
        except ValueError as exc:self.messagebox.showerror('Акаунт',str(exc))
        finally:self.local_password.set('')

    def logout(self):
        self.user_id=0;self.username='Гість';self.show('account')

    def draw_lab(self):
        self.heading('Наукова лабораторія / власний ШІ','Гіпотези, розмітка пар, незалежний тест, версії експериментальної моделі.')
        if not self.user_id:
            self._notice('Для наукових проєктів і навчання моделі увійди до локального акаунта.')
            self.btn(self.content,'Відкрити акаунт',lambda:self.show('account'),primary=True).pack(anchor='w');return
        self._block('Математична методика',
           'H = −Σpᵢln(pᵢ)/ln(k); D = частка різних категорій результату серед пар зі схожістю ≥ 0.65; '
           'A = частка різних категорій при схожості ≥ 0.85 серед тих самих пар. '
           'J* = 100 × (0.50H + 0.35D + 0.15A). Індекс показується лише при ≥10 рішеннях і ≥10 парах; '
           'це дослідна евристика, не валідована оцінка правової невизначеності.')
        self.lab_title=self.tk.StringVar();self.lab_hypothesis=self.tk.StringVar()
        f=self.tk.Frame(self.content,bg=BG);f.pack(fill='x',pady=9)
        self.lbl(f,'Назва дослідження',fg=MUTED).pack(anchor='w')
        self._entry(f,self.lab_title).pack(fill='x',ipady=7)
        self.lbl(f,'Гіпотеза',fg=MUTED).pack(anchor='w',pady=(7,0))
        self._entry(f,self.lab_hypothesis).pack(fill='x',ipady=7)
        self.btn(f,'Зберегти проєкт',self.save_project).pack(anchor='e',pady=8)
        projects=self.store.projects(self.user_id)
        self._block('Мої дослідницькі проєкти', '\n'.join(f'#{r[0]} {r[1]} — {r[2][:90]}' for r in projects[:7]) or 'Ще немає проєктів')
        labelled=self.store.labels(self.user_id)
        self._block('Експертна розмітка',f'{len(labelled)} пар. Розмітка виконується у вкладці «Порівняння». '
                 'Для відтворюваного тесту потрібні незалежні групи справ.')
        self.btn(self.content,'Навчити компактну модель на розмітці',self.train_lab_model,primary=True).pack(anchor='w',pady=9)
        versions=self.store.models(self.user_id)
        self._block('Версії та якість моделей','\n'.join(f'v#{i} · {stamp[:16]} · {metrics[:190]}' for i,stamp,metrics in versions[:5])
                or 'Навченої версії ще немає. Застарілі дані не видаються за навчену модель.')
        if versions:
            self.lab_model_version=self.tk.StringVar(value=str(versions[0][0]))
            controls=self.tk.Frame(self.content,bg=BG);controls.pack(anchor='w',pady=4)
            self.lbl(controls,'Версія для відкочування',fg=MUTED).pack(side='left',padx=8)
            choices=self.ttk.Combobox(controls,values=[str(v[0]) for v in versions],
                       textvariable=self.lab_model_version,state='readonly',width=8)
            choices.pack(side='left')
            self.btn(controls,'Обрати версію (лише експеримент)',self.choose_lab_model).pack(side='left',padx=8)
        self._notice('Об’єкт навчання: порівнюваність пар справ, не прогноз рішення. Експериментальні ваги не використовуються автоматично у штатному пошуку.')

    def save_project(self):
        try:
            pid=self.store.create_project(self.user_id,self.lab_title.get(),self.lab_hypothesis.get())
            self.show('lab');self.status.set(f'Дослідження #{pid} збережено.')
        except ValueError as exc:self.messagebox.showwarning('Дослідження',str(exc))

    def train_lab_model(self):
        try:
            result=self.store.train_experimental_model(self.user_id,self._research_rows())
            self.messagebox.showinfo('Навчання завершено',json.dumps(result,ensure_ascii=False,indent=2))
            self.show('lab')
        except (ValueError,RuntimeError) as exc:self.messagebox.showwarning('Потрібні перевірені дані',str(exc))

    def choose_lab_model(self):
        try:
            mid=int(self.lab_model_version.get())
            self.store.activate_model(self.user_id,mid)
            self.status.set(f'Вибрано експериментальну модель #{mid}; вона НЕ увімкнена в основний пошук.')
        except ValueError as exc:self.messagebox.showerror('Модель',str(exc))

    def draw_admin(self):
        self.heading('Дані та адміністрування','Контроль локальної бази без доступу до чужих акаунтів; Django-база тільки для читання.')
        status=self.store.audit_database()
        self._block('Цілісність SQLite',f'{status["integrity"]} · імпортованих/ручних записів: {status["records"]} · '
                    f'груп можливих дублікатів: {status["duplicate_groups"]} · без посилань: {status["missing_sources"]}')
        self._block('Розташування бази',str(self.store.local_db)+'\nНаявність Django: '+str(self.store.django_db.is_file()))
        f=self.tk.Frame(self.content,bg=BG);f.pack(anchor='w',pady=9)
        self.btn(f,'Резервна копія SQLite',self.backup_workspace,primary=True).pack(side='left',padx=(0,8))
        self.btn(f,'Імпорт CSV / XLSX / JSON',self.import_file).pack(side='left',padx=5)
        self.btn(f,'Додати рішення вручну',self.edit_manual_record).pack(side='left',padx=5)
        events=self.store.audit_events(6)
        if events:
            self._block('Локальний журнал дій','\n'.join(f'{dt[:16]} · {action} · {detail}' for dt,action,detail in events))
        self._notice('Дані після імпорту й ручного створення мають статус «неперевірено». '
                     'Резервна копія захищає локальну базу, але відновлення робиться при закритій програмі.')

    def backup_workspace(self):
        try:
            path=self.store.backup_local_db()
            self.messagebox.showinfo('Резервна копія','Збережено: '+str(path))
        except (OSError,RuntimeError) as exc:self.messagebox.showerror('Резервна копія',str(exc))

    def edit_manual_record(self,existing=None):
        from tkinter import simpledialog
        values={}
        labels=[('case_number','Номер справи'),('article','Стаття'),('circumstances','Обставини'),
                ('outcome','Результат'),('date','Дата РРРР-ММ-ДД'),('court','Суд'),('url','Посилання')]
        for key,caption in labels:
            value=simpledialog.askstring('Ручний запис',caption+':',initialvalue=getattr(existing,key,'') if existing else '',parent=self.root)
            if value is None:return
            values[key]=value
        try:
            manual_uid=None
            if existing and existing.uid.startswith('local:'):
                collection=existing.uid.split(':')[1]
                import hashlib
                if collection==hashlib.sha256(b'manual').hexdigest()[:12]: manual_uid=existing.uid.split(':',2)[2]
            saved=self.store.save_manual_record(**values,uid=manual_uid)
            self.status.set('Запис збережено: '+saved)
            self.show('admin')
        except ValueError as exc:self.messagebox.showerror('Редагування',str(exc))

    def draw_guide(self):
        self.heading('Довідка та методологія','Пояснення того, що JuriMetrics уміє, і чого її результати НЕ означають.')
        for title,description in [
            ('Пошук і ШІ','Аналізатор працює з наявними рішеннями, розпізнає явні норми та ключові ознаки. Ненавчена система використовує базовий пошук. ШІ не вигадує рішення.'),
            ('Юриметрія','Частоти, ентропія, експериментальні J*/D/A залежать від обраної вибірки. Різний результат не означає автоматично незаконність.'),
            ('Контроль джерел','Записи без перевірки джерела мають статус unverified. Закон та його редакції треба перевіряти за датою окремо.'),
            ('Навчання','У вкладці «Порівняння» експерт розмічає зіставність справ. У лабораторії навчається компактний класифікатор із незалежним тестом; це не нова велика мовна модель.'),
            ('Звіти','HTML працює без додаткових пакетів; PDF, DOCX, Excel мають окремі необов’язкові залежності.'),
            ('Безпека','Усі дані зберігаються локально. Не завантажуй конфіденційні матеріали без правової підстави; редагуй персональні дані перед аналізом.'),
            ('Обмеження','Немає прямої синхронізації з ЄДРСР, автоматичного визначення змін у законодавстві чи повної юридичної експертизи. Модель для розмітки не застосовується до штатних результатів.')]:
            self._block(title,description)

    def draw_legislation(self):
        self.heading('Законодавство / редакції норм','Локальний каталог редакцій із внесеними користувачем джерелами. Юридична актуальність потребує перевірки.')
        self.leg_article=self.tk.StringVar(value=self.article.get().strip())
        self.leg_date=self.tk.StringVar()
        controls=self.tk.Frame(self.content,bg=BG);controls.pack(fill='x',pady=7)
        self.lbl(controls,'Стаття',fg=MUTED).pack(side='left',padx=6)
        self._entry(controls,self.leg_article,width=15).pack(side='left',ipady=7)
        self.lbl(controls,'Дата рішення',fg=MUTED).pack(side='left',padx=8)
        self._entry(controls,self.leg_date,width=15).pack(side='left',ipady=7)
        self.btn(controls,'Знайти редакцію',self.refresh_laws,primary=True).pack(side='left',padx=8)
        self.btn(controls,'Додати редакцію',self.add_edition_dialog).pack(side='right')
        self.laws_table=self._table(self.content,[('article','Стаття',110),('title','Назва',220),
                  ('from','Чинна з',120),('to','До',120),('source','Джерело',270)])
        self.laws_table.bind('<Double-1>',self.view_edition)
        self._notice('Дата рішення — лише наближення, для юридичної перевірки потрібні дата події та застосовна редакція.')
        self.refresh_laws()

    def refresh_laws(self):
        try: self.law_rows=self.store.law_editions(self.leg_article.get().strip(),self.leg_date.get().strip())
        except ValueError as exc:self.messagebox.showerror('Нормативні акти',str(exc));return
        for key in self.laws_table.get_children():self.laws_table.delete(key)
        for i,item in enumerate(self.law_rows):
            _,article,part,title,start,end,url,_=item
            self.laws_table.insert('','end',iid=str(i),values=(article+('/'+part if part else ''),title,start,end,url[:65]))

    def view_edition(self,event=None):
        if not self.laws_table.selection():return
        row=self.law_rows[int(self.laws_table.selection()[0])]
        from tkinter.scrolledtext import ScrolledText
        popup=self.tk.Toplevel(self.root);popup.title('Редакція законодавства · '+row[1]);popup.geometry('700x580')
        view=ScrolledText(popup,wrap='word',font=('Segoe UI',11))
        view.pack(fill='both',expand=True)
        view.insert('1.0',f'Стаття: {row[1]}\nЧастина: {row[2]}\nНазва: {row[3]}\n'
                  f'Дати: {row[4]} — {row[5]}\nДжерело: {row[6]}\n\n{row[7]}\n\n'
                  'УВАГА: текст додано користувачем, достовірність не підтверджено автоматично.')
        view.config(state='disabled')

    def add_edition_dialog(self):
        from tkinter import simpledialog
        inputs={}
        for key,prompt in [('article','Номер статті'),('part','Частина (за бажанням)'),('title','Назва норми'),
                      ('statute_text','Текст редакції'),('valid_from','Чинна з (РРРР-ММ-ДД)'),
                      ('valid_to','Чинна до (можна порожньо)'),('source_url','Публічне джерело HTTP(S)')]:
            value=simpledialog.askstring('Додати редакцію',prompt+':',
                              initialvalue=self.leg_article.get() if key=='article' else '',parent=self.root)
            if value is None:return
            inputs[key]=value
        try:
            self.store.add_law_edition(self.user_id,**inputs)
            self.refresh_laws()
        except ValueError as exc:self.messagebox.showerror('Редакція',str(exc))

    def draw_statistics(self):
        self.heading('Статистичний центр','Теплова карта «суд × рік» за реальною вибіркою та довірчі інтервали часток.')
        filters=self.tk.Frame(self.content,bg=BG);filters.pack(fill='x',pady=7)
        self.lbl(filters,'Стаття',fg=MUTED).pack(side='left',padx=8)
        self._entry(filters,self.article,width=12).pack(side='left',ipady=7)
        self.btn(filters,'Оновити статистику',self.refresh_statistics,primary=True).pack(side='left',padx=8)
        self.statistics_box=self.tk.Frame(self.content,bg=BG)
        self.statistics_box.pack(fill='both',expand=True)
        self.refresh_statistics()

    def refresh_statistics(self):
        for child in self.statistics_box.winfo_children():child.destroy()
        try: records=self.store.search('',self.article.get(),limit=5000)
        except RuntimeError as exc:
            self.lbl(self.statistics_box,str(exc),fg=MUTED).pack();return
        report=analyze_cohort(records)
        self.lbl(self.statistics_box,f'Записів: {len(records)} · з результатом: {report.labelled} · '
            f'перевірено джерел: {report.verified}',fg=CYAN).pack(anchor='w',pady=8)
        self.lbl(self.statistics_box,'95% Wilson CI: частки результатів у знайденій вибірці (не прогноз!)',
                 fg=MUTED).pack(anchor='w')
        for name,n in report.outcome_counts[:6]:
            interval=wilson_interval(n,report.labelled)
            value=f'{n/report.labelled:.1%} (95% CI {interval[0]:.1%}–{interval[1]:.1%})' if interval else '—'
            self.lbl(self.statistics_box,f'{name}: {n} · {value}',fg=INK,size=10).pack(anchor='w',pady=2)
        years=[name for name,_ in report.years][-8:]
        courts=[name for name,_ in report.courts[:12]]
        self.lbl(self.statistics_box,'Теплова карта кількості рішень за судом і роком',fg=CYAN,
                size=12,weight='bold').pack(anchor='w',pady=(15,5))
        frame=self.tk.Frame(self.statistics_box,bg=PANEL)
        frame.pack(fill='both',expand=True)
        canvas=self.tk.Canvas(frame,bg=PANEL,highlightthickness=0)
        canvas.pack(fill='both',expand=True)
        frequencies=Counter((r.court,r.date[:4]) for r in records if r.court in courts and r.date[:4] in years)
        maxcount=max(frequencies.values(),default=1)
        def paint(event):
            canvas.delete('all')
            if not courts or not years:
                canvas.create_text(20,35,text='Даних недостатньо для теплової карти',fill=MUTED,anchor='w');return
            cell_w=max(30,min(94,(event.width-185)/len(years)))
            cell_h=max(22,min(38,(event.height-45)/len(courts)))
            for j,year in enumerate(years):
                canvas.create_text(185+j*cell_w+cell_w/2,18,text=year,fill=INK,font=('Segoe UI',9))
            for i,court in enumerate(courts):
                y=36+i*cell_h
                canvas.create_text(8,y+cell_h/2,text=court[:26],anchor='w',fill=INK,font=('Segoe UI',9))
                for j,year in enumerate(years):
                    n=frequencies[(court,year)]
                    # Scalar color intensity reflects actual observed count.
                    blue=int(40+180*n/maxcount);color=f'#1e{min(255,55+n*5):02x}{blue:02x}'
                    x=185+j*cell_w
                    canvas.create_rectangle(x+1,y+1,x+cell_w-2,y+cell_h-2,fill=color,outline=PANEL)
                    canvas.create_text(x+cell_w/2,y+cell_h/2,text=str(n),fill=INK,font=('Segoe UI',9))
        canvas.bind('<Configure>',paint)
        self.lbl(self.statistics_box,'Невеликі категорії мають широкі інтервали. Суди не ранжуються за якістю або корупцією.',
                 fg=MUTED,wraplength=700).pack(anchor='w',pady=6)
