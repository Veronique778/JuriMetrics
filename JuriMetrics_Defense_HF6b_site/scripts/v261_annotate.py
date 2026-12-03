"""JuriMetrics V26.1 — окреме вікно збирання й експертної розмітки РЕАЛЬНИХ правових запитів (не вкладка програми).

  python scripts/v261_annotate.py                 — вікно (згода → запит → розмітка)
  python scripts/v261_annotate.py stats           — статистика й готовність до навчання мовного модуля
  python scripts/v261_annotate.py export [--out]  — перевірені записи → JSONL (+ expert_eval для JM-FactLaw)
  python scripts/v261_annotate.py revoke P-xxxxxxxx — відкликання згоди: видалити всі запити учасника

Дані зберігаються лише локально: <профіль>/annotation/queries_v261.sqlite3. Запити не генеруються ШІ.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jurimetrics_ai.legal26 import annotation as AN  # noqa: E402


def _profile(a) -> Path:
    return a.profile or (Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')


def _annotator(profile: Path) -> str:
    p = profile / 'annotation' / 'annotator.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        return json.loads(p.read_text(encoding='utf-8'))['annotator']
    except Exception:  # noqa: BLE001
        a = AN.new_pseudonym('A')
        p.write_text(json.dumps({'annotator': a}), encoding='utf-8')
        return a


def gui(profile: Path) -> None:  # pragma: no cover — інтерактивне вікно
    import tkinter as tk
    from tkinter import messagebox, ttk
    con = AN.connect(profile)
    me = _annotator(profile)
    root = tk.Tk()
    root.title('JuriMetrics V26.1 — розмітка реальних запитів (локально)')
    root.geometry('1180x880')
    nb = ttk.Notebook(root)
    nb.pack(fill='both', expand=True)
    # ── 1. запит від учасника ──
    f1 = ttk.Frame(nb, padding=10)
    nb.add(f1, text='1. Запит учасника')
    ttk.Label(f1, text=AN.CONSENT_TEXT, wraplength=1000, justify='left').pack(anchor='w')
    consent = tk.BooleanVar(value=False)
    ttk.Checkbutton(f1, text='Учасник ознайомився й ДОБРОВІЛЬНО погодився (усна або письмова згода)', variable=consent).pack(anchor='w', pady=4)
    row = ttk.Frame(f1)
    row.pack(anchor='w', fill='x')
    part = tk.StringVar(value=AN.new_pseudonym('P'))
    ttk.Label(row, text='Псевдонім учасника (повідомте йому — для відкликання згоди):').pack(side='left')
    ttk.Entry(row, textvariable=part, width=14, state='readonly').pack(side='left', padx=4)
    ttk.Button(row, text='Новий учасник', command=lambda: part.set(AN.new_pseudonym('P'))).pack(side='left')
    src = tk.StringVar(value=AN.SOURCES[0])
    ttk.Label(f1, text='Джерело:').pack(anchor='w', pady=(8, 0))
    ttk.Combobox(f1, textvariable=src, values=AN.SOURCES, state='readonly', width=40).pack(anchor='w')
    ttk.Label(f1, text='Текст запиту так, як його написала людина (буде знеособлено ДО збереження; оригінал не зберігається):').pack(anchor='w', pady=(8, 0))
    q = tk.Text(f1, height=10, wrap='word')
    q.pack(fill='both', expand=True)
    out = tk.Text(f1, height=6, wrap='word', state='disabled', background='#f4f4f4')

    def save_q():
        try:
            r = AN.add_query(con, q.get('1.0', 'end'), participant=part.get(), consent=consent.get(), source=src.get())
        except ValueError as e:
            messagebox.showerror('Не збережено', str(e))
            return
        out.configure(state='normal')
        out.delete('1.0', 'end')
        out.insert('end', f'Збережено (№ {r["id"]}{", вже був" if r["duplicate"] else ""}). Знеособлений текст:\n{r["query_anon"]}\n'
                          f'Замін: {r["anonymization"] or "немає"}')
        out.configure(state='disabled')
        q.delete('1.0', 'end')
        consent.set(False)
        refresh()
    ttk.Button(f1, text='Знеособити й зберегти', command=save_q).pack(anchor='e', pady=6)
    out.pack(fill='x')
    # ── 2. експертна розмітка ──
    f2 = ttk.Frame(nb, padding=10)
    nb.add(f2, text='2. Експертна розмітка')
    left = ttk.Frame(f2)
    left.pack(side='left', fill='y')
    ttk.Label(left, text=f'Анотатор: {me}').pack(anchor='w')
    lb = tk.Listbox(left, width=42, height=36)
    lb.pack(fill='y', expand=True)
    right = ttk.Frame(f2, padding=(10, 0))
    right.pack(side='left', fill='both', expand=True)
    qtxt = tk.Text(right, height=5, wrap='word', state='disabled', background='#f4f4f4')
    qtxt.pack(fill='x')
    intent = tk.StringVar()
    ttk.Label(right, text='Намір:').pack(anchor='w')
    ttk.Combobox(right, textvariable=intent, values=AN.INTENTS, state='readonly', width=40).pack(anchor='w')
    fields = {}
    for key, lbl in (('facts', 'Юридично значущі факти (кожен з нового рядка)'), ('negations', 'Заперечення'),
                     ('norms', 'Можливі норми (КОДЕКС:стаття, напр. КУпАП:130)'), ('clarifications', 'Потрібні уточнення'),
                     ('sources', 'Релевантні джерела (ID рішень ЄДРСР / посилання)'), ('assessment', 'Експертна оцінка')):
        ttk.Label(right, text=lbl + ':').pack(anchor='w')
        t = tk.Text(right, height=3, wrap='word')
        t.pack(fill='x')
        fields[key] = t
    ttk.Label(right, text='Відповідь JuriMetrics на цей запит (для оцінки правильності):').pack(anchor='w')
    ans = tk.Text(right, height=4, wrap='word')
    ans.pack(fill='x')
    r3 = ttk.Frame(right)
    r3.pack(anchor='w', pady=2)
    verdict = tk.StringVar(value=AN.ANSWER_VERDICTS[0])
    ttk.Label(r3, text='Правильність відповіді:').pack(side='left')
    ttk.Combobox(r3, textvariable=verdict, values=AN.ANSWER_VERDICTS, state='readonly', width=20).pack(side='left', padx=4)
    ttk.Label(r3, text='Коментар:').pack(side='left')
    acomm = ttk.Entry(r3, width=40)
    acomm.pack(side='left')
    _corp = {}

    def get_answer():
        qid = cur()
        if qid is None:
            return
        text = con.execute('SELECT query_anon FROM queries WHERE id=?', (qid,)).fetchone()[0]
        try:
            from jurimetrics_ai.legal22.corpus import LegalCorpus22
            from jurimetrics_ai.legal23.analyst23 import ask
            if 'c' not in _corp:
                _corp['c'] = LegalCorpus22(profile)
            res = ask(_corp['c'], text, owner_id=0)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror('Відповідь не отримано', f'{type(e).__name__}: {e}')
            return
        ans.delete('1.0', 'end')
        ans.insert('end', (res.get('conclusion') or '')[:4000])
    ttk.Button(r3, text='Отримати відповідь JuriMetrics', command=get_answer).pack(side='left', padx=6)
    rating = tk.IntVar(value=0)
    status = tk.StringVar(value='draft')
    r2 = ttk.Frame(right)
    r2.pack(anchor='w', pady=4)
    ttk.Label(r2, text='Складність (1–5, 0 — не оцінено):').pack(side='left')
    ttk.Spinbox(r2, from_=0, to=5, textvariable=rating, width=4).pack(side='left')
    ttk.Radiobutton(r2, text='чернетка', value='draft', variable=status).pack(side='left', padx=8)
    ttk.Radiobutton(r2, text='перевірено експертом', value='reviewed', variable=status).pack(side='left')
    used = {'v': False}
    hint = tk.Text(right, height=5, wrap='word', state='disabled', background='#fffbe6')
    ids = []

    def refresh():
        lb.delete(0, 'end')
        ids.clear()
        for r in con.execute('SELECT q.id, q.query_anon, a.status FROM queries q LEFT JOIN annotations a ON a.query_id=q.id AND '
                             'a.annotator=? ORDER BY q.id DESC', (me,)):
            ids.append(r['id'])
            lb.insert('end', f'{r["id"]:>4} [{r["status"] or "—"}] {r["query_anon"][:60]}')

    def cur():
        s = lb.curselection()
        return ids[s[0]] if s else None

    def load(_=None):
        qid = cur()
        if qid is None:
            return
        r = con.execute('SELECT query_anon FROM queries WHERE id=?', (qid,)).fetchone()
        qtxt.configure(state='normal')
        qtxt.delete('1.0', 'end')
        qtxt.insert('end', r['query_anon'])
        qtxt.configure(state='disabled')
        a = con.execute('SELECT * FROM annotations WHERE query_id=? AND annotator=?', (qid, me)).fetchone()
        for k, t in fields.items():
            t.delete('1.0', 'end')
            if a and a[k]:
                v = a[k]
                t.insert('end', '\n'.join(json.loads(v)) if k != 'assessment' else v)
        ans.delete('1.0', 'end')
        acomm.delete(0, 'end')
        if a and a['system_answer']:
            ans.insert('end', a['system_answer'])
        if a and a['answer_comment']:
            acomm.insert(0, a['answer_comment'])
        verdict.set((a['answer_verdict'] if a and a['answer_verdict'] else AN.ANSWER_VERDICTS[0]))
        intent.set(a['intent'] if a else '')
        rating.set(a['rating'] or 0 if a else 0)
        status.set(a['status'] if a else 'draft')
        used['v'] = bool(a and a['suggestions_used'])
    lb.bind('<<ListboxSelect>>', load)

    def show_hint():
        qid = cur()
        if qid is None:
            return
        from jurimetrics_ai.legal23 import frames
        from jurimetrics_ai.legal26.cognitive import negations
        text = con.execute('SELECT query_anon FROM queries WHERE id=?', (qid,)).fetchone()[0]
        f = frames.analyze(text)
        parts = ['ПІДКАЗКА СИСТЕМИ ПРАВИЛ (не експертна розмітка; переносьте лише те, з чим згодні):']
        if f:
            parts.append(f'склад: {f.action} / {f.victim_label or f.victim}; засоби: {", ".join(f.means) or "—"}; вина: {f.guilt or "—"}')
            parts.append('статті-гіпотези: ' + '; '.join(f'{a}:{n}' for a, n, _ in f.articles[:4]))
            if f.missing:
                parts.append('бракує: ' + '; '.join(f.missing))
        parts.append('заперечення: ' + ('; '.join(negations(text)) or '—'))
        hint.configure(state='normal')
        hint.delete('1.0', 'end')
        hint.insert('end', '\n'.join(parts))
        hint.configure(state='disabled')
        used['v'] = True

    def save_a():
        qid = cur()
        if qid is None:
            return
        try:
            AN.annotate(con, qid, annotator=me, intent=intent.get(),
                        **{k: t.get('1.0', 'end').strip() for k, t in fields.items()},
                        rating=rating.get() or None, status=status.get(), suggestions_used=used['v'],
                        system_answer=ans.get('1.0', 'end').strip(), answer_verdict=verdict.get(), answer_comment=acomm.get())
        except ValueError as e:
            messagebox.showerror('Не збережено', str(e))
            return
        refresh()
    b = ttk.Frame(right)
    b.pack(anchor='e', pady=4)
    ttk.Button(b, text='Підказка системи правил', command=show_hint).pack(side='left', padx=4)
    ttk.Button(b, text='Зберегти розмітку', command=save_a).pack(side='left')
    hint.pack(fill='x')
    # ── 3. стан ──
    f3 = ttk.Frame(nb, padding=10)
    nb.add(f3, text='3. Стан і експорт')
    st = tk.Text(f3, wrap='word')
    st.pack(fill='both', expand=True)

    def show_stats():
        st.delete('1.0', 'end')
        st.insert('end', json.dumps(AN.stats(con), ensure_ascii=False, indent=1))
    ttk.Button(f3, text='Оновити статистику', command=show_stats).pack(anchor='w')
    ttk.Button(f3, text='Експортувати перевірені', command=lambda: messagebox.showinfo(
        'Експорт', json.dumps(AN.export(con, profile / 'annotation' / 'export'), ensure_ascii=False))).pack(anchor='w')
    refresh()
    show_stats()
    root.mainloop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default='gui', choices=['gui', 'stats', 'export', 'revoke'])
    ap.add_argument('participant', nargs='?')
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    prof = _profile(a)
    if a.cmd == 'gui':
        gui(prof)
        return 0
    con = AN.connect(prof)
    if a.cmd == 'stats':
        print(json.dumps(AN.stats(con), ensure_ascii=False, indent=1))
    elif a.cmd == 'export':
        print(json.dumps(AN.export(con, a.out or prof / 'annotation' / 'export'), ensure_ascii=False, indent=1))
    else:
        print(json.dumps({'removed': AN.revoke(con, a.participant)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
