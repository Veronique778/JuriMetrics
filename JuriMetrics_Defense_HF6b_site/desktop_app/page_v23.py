"""JuriMetrics 23.0 — нативні сторінки v23 (Tkinter):
  «Джерела, лічильники й архів» (sources23) · «Повні тексти» (fulltext23) · «Нормативна база» (law23) ·
  «Аналітика метаданих» (meta23) · «Навчання й оцінювання» (eval23) · «Науковий звіт» (report23).
Також: розширення AI-аналітика (вкладки «Право», «Основа даних», індикатор довжини тексту, автозбереження чернетки).

Усі операції з базою, файлами й мережею — у фонових потоках (_j22); мережа — лише за явною дією користувача з
підтвердженням. Кожна видима кнопка виконує реальну дію.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

from . import ui_kit as K
from .charts import ChartCanvas, ChartSpec, Datum
from .runtime import profile_root
from .ui_kit import BG, CYAN, GREEN, INK, MUTED, ORANGE, PANEL, RED, SURFACE

KINDS = [('', 'усі види'), ('admin_offence', 'Адмінправопорушення'), ('criminal', 'Кримінальне'), ('civil', 'Цивільне'),
         ('administrative', 'Адміністративне'), ('commercial', 'Господарське')]
RESULT_UK = {'linked': 'прив\'язано', 'duplicate': 'повтор', 'conflict': 'конфлікт', 'mismatch': 'реквізити не збігаються',
             'ambiguous': 'неоднозначно', 'unmatched': 'не знайдено запис', 'unsupported': 'формат не підтримується',
             'empty': 'порожній текст'}


def open_folder(path) -> bool:
    try:
        p = str(path)
        if sys.platform.startswith('win'):
            os.startfile(p)  # noqa: S606 — відкриття теки в Провіднику за дією користувача
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', p])
        else:
            subprocess.Popen(['xdg-open', p])
        return True
    except Exception:  # noqa: BLE001
        return False


class V23PagesMixin:
    # ═════════════════════ спільне ═════════════════════
    def _v23_row(self, parent=None):
        f = self.tk.Frame(parent or self.content, bg=BG)
        f.pack(fill='x', pady=(4, 4))
        return f

    def _v23_entry(self, parent, value='', width=18):
        e = self.tk.Entry(parent, width=width, bg=SURFACE, fg=INK, insertbackground=INK, relief='flat', font=(K.FONT, 10))
        if value:
            e.insert(0, value)
        K.context_menu(e)
        return e

    def _v23_tiles(self, holder, counters):
        from jurimetrics_ai.legal23.sources import COUNTER_LABELS
        for w in holder.winfo_children():
            w.destroy()
        items = []
        for k, lbl in COUNTER_LABELS:
            v = counters.get(k)
            if v is None:
                v = '—'
            color = ORANGE if k == 'legacy_archive_records' else (GREEN if k in ('verified_links', 'expert_verified') else INK)
            items.append((lbl, v, '', color))
        row = None
        for i, it in enumerate(items):
            if i % 5 == 0:
                row = self.tk.Frame(holder, bg=BG)
                row.pack(fill='x', pady=(0, 6))
            w = self._tile22(row, *it)
            w.grid(row=0, column=i % 5, sticky='nsew', padx=(0 if i % 5 == 0 else 8, 0))
            row.grid_columnconfigure(i % 5, weight=1, uniform='v23t')

    # ═════════════════════ AI-аналітик: розширення v23 ═════════════════════
    def _a23_attach_input(self, widget, counter_parent):
        """Індикатор довжини тексту + автозбереження чернетки (налаштування профілю) для великого поля вводу."""
        lbl = self.lbl(counter_parent, '0 символів', size=9, fg=MUTED)
        lbl.pack(side='left', padx=(10, 0))
        self._a23_len_lbl = lbl

        def upd(_e=None):
            try:
                txt = widget.get('1.0', 'end-1c')
            except self.tk.TclError:
                return
            n, w = len(txt), len(txt.split())
            lbl.configure(text=f'{n} символів · {w} слів' + (' · великий текст: аналізуватиметься повністю' if n > 4000 else ''),
                          fg=ORANGE if n > 20000 else MUTED)
            self._a22_draft = txt
            if getattr(self, '_a23_draft_after', None):
                try:
                    self.root.after_cancel(self._a23_draft_after)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._a23_draft_after = self.root.after(800, self._a23_save_draft)
            except Exception:  # noqa: BLE001
                pass
        widget.bind('<KeyRelease>', upd, add='+')
        widget.bind('<<Paste>>', lambda e: self.root.after(10, upd), add='+')
        widget.bind('<<Cut>>', lambda e: self.root.after(10, upd), add='+')
        widget.bind('<<Modified>>', lambda e: (upd(), widget.edit_modified(False)), add='+')
        if not getattr(self, '_a22_draft', '') and self.settings.get('v23_ai_draft'):
            widget.insert('1.0', self.settings['v23_ai_draft'])
        self._a23_len_update = upd
        upd()
        return upd

    def _a23_save_draft(self):
        self.settings['v23_ai_draft'] = (getattr(self, '_a22_draft', '') or '')[:200000]
        self.save_settings()

    def _a23_render_extra(self, res):
        T = getattr(self, '_a22_tabs', {})
        if 'law' in T:
            self._write22(T['law'], self._a23_law_lines(res.get('legal') or {}, neural=res.get('neural')))
        if 'basis' in T:
            b = res.get('data_basis') or {}
            lines = [('Основа даних відповіді\n', 'h')]
            if b:
                for k, lbl in (('official_metadata', 'Офіційні метадані ЄДРСР'), ('available_fulltext', 'Доступні повні тексти'),
                               ('verified_links', 'Тексти з перевіреною прив\'язкою'), ('processed_texts', 'Оброблені тексти'),
                               ('with_outcome', 'З визначеним результатом'), ('current_sample', 'Поточна вибірка (точні збіги)'),
                               ('sample_with_text', 'У вибірці з повним текстом'),
                               ('legacy_archive_records', 'Архів legacy (не в розрахунках)'), ('synthetic', 'Синтетичні (не в розрахунках)'),
                               ('quarantined_texts', 'Тексти в карантині (не використовуються)')):
                    lines.append(f'  {lbl}: {b.get(k) if b.get(k) is not None else "—"}\n')
                lines.append((b.get('note', '') + '\n', 'warn' if b.get('metadata_only') else 'ok'))
            t5 = res.get('tiers5') or {}
            if t5:
                lines.append(('П\'ять рівнів результатів\n', 'h'))
                shown = t5.get('shown') or {}
                for k, lbl in (t5.get('labels') or {}).items():
                    total = t5["counts"].get(k, 0)
                    extra = f' (у списку показано {shown.get(k, 0)})' if shown and shown.get(k, 0) < total else ''
                    lines.append(f'  {k} — {lbl}: {total}{extra}\n')
            ma = res.get('metadata_analytics')
            if ma and not ma.get('error'):
                lines.append((f'Аналітика метаданих: {ma.get("target", "")}\n', 'h'))
                lines.append(ma.get('interpretation', '') + '\n')
                for f in (ma.get('forms') or [])[:6]:
                    lines.append(f'  {f["form"]}: {f["n"]} ({f["share"]:.1%})\n')
                lines.append((ma.get('caveat', '') + '\n', 'muted'))
            lines += self._a261_cognitive_lines(res.get('cognitive'))
            self._write22(T['basis'], lines)

    @staticmethod
    def _a261_cognitive_lines(cg) -> list:
        """V26.1: траса Cognitive AI Engine у вкладці «Основа» (без нових вкладок): етап, модуль, ЯКИЙ це тип, результат."""
        if not cg:
            return []
        if cg.get('error'):
            return [(f'Конвеєр Cognitive AI Engine: {cg["error"]}\n', 'err')]
        lines = [('Конвеєр Cognitive AI Engine V27 (тип кожного модуля — явно)\n', 'h')]
        tag = {'ok': 'ok', 'fail': 'err', 'error': 'err', 'unavailable': 'warn', 'skipped': 'muted', 'refused': 'warn'}
        dl = cg.get('dialogue') or {}
        if dl.get('kind') in ('refinement', 'correction'):
            lines.append(('  Контекст діалогу: аналізується накопичений опис — ' + '; '.join(dl.get('carried_over') or []) + '\n', 'muted'))
        ea = cg.get('evidence_answer') or {}
        if ea:
            if ea.get('refused'):
                lines.append(('Відповідь: недостатньо підтверджених даних — ' + str(ea.get('reason')) + '\n', 'warn'))
                for m in ea.get('missing') or []:
                    lines.append((f'  • {m}\n', 'muted'))
            else:
                lines.append(('Відповідь з підтверджених джерел (дослівні фрагменти, не генерація)\n', 'h'))
                for st in (ea.get('statements') or [])[:10]:
                    if st.get('type') == 'цитата з рішення':
                        lines.append((f'  «{st["text"]}»\n', 'b'))
                        lines.append((f'    — рішення {st["doc_id"]}: {st.get("url") or ""} [цитата, символи {st["start"]}–{st["end"]}]\n', 'muted'))
                    else:
                        lines.append((f'  {st["text"]} [{st.get("type")}]\n', 'muted'))
        rs = cg.get('reasoning') or {}
        if rs.get('hypotheses'):
            lines.append(('Правові гіпотези (JM-Reasoning: статистична асоціація + граф аргументації; не юридичний висновок)\n', 'h'))
            for h in rs['hypotheses'][:3]:
                st_ = (h.get('argumentation') or {})
                lines.append((f'  • {h["norm"]} — {h.get("title") or ""}: асоціація {h["p_association"]:.0%}; аргументація: '
                              f'{st_.get("status")} ({st_.get("meaning", "")})\n', 'b'))
                miss = [e['element'] for e in h.get('elements') or [] if e['status'] != 'є в описі']
                if miss:
                    lines.append(('    не встановлено з опису: ' + '; '.join(m[:70] for m in miss[:3]) + '\n', 'muted'))
                lines.append((f'    рішень «за»: {len(h.get("supporting_decisions") or [])}, «проти»: '
                              f'{len(h.get("contrary_decisions") or [])}' + (' — є суперечливі рішення' if h.get('contradiction') else '')
                              + '\n', 'muted'))
        dq = (cg.get('dialogue_v2') or {}).get('questions') or []
        if dq:
            lines.append(('Уточнювальні запитання\n', 'h'))
            for q in dq[:3]:
                lines.append((f'  ? {q["question"]} ({q["why"]})\n', 'b'))
        un = cg.get('uncertainty') or {}
        smp = un.get('sample') or {}
        if un.get('practice') or smp:
            lines.append(('Невизначеність (JUI-27; величини окремо, не змішуються)\n', 'h'))
        if (un.get('scope') or {}).get('specific') is False:
            # V27.0.1-hf4: вибірку визначено лише видом судочинства — той самий текст, що й у PDF-звіті: оцінку для запиту
            # відкладено, загальний показник виду судочинства — окремим рядком з позначкою «НЕ для цього запиту»
            from jurimetrics_ai.legal27.claim_report import _unc, jui_lines
            for ln_ in jui_lines(_unc(un), of='цього запиту'):
                lines.append((f'  {ln_}\n', 'b'))
            un, smp = {}, {}
        if smp:
            lines.append((f'  вибірка: {smp.get("n_verified")} рішень з підтвердженим походженням; відомий результат — '
                          f'{smp.get("n_known")}, невідомий — {smp.get("n_unknown")}, конфлікт мітки — '
                          f'{smp.get("n_label_conflicts_excluded")} (разом {(smp.get("unknown_share") or 0):.0%}); потенційні '
                          f'збіги поза оцінкою: {smp.get("potential_matches_excluded") or 0}; '
                          f'склад: SHA-256 {str(smp.get("doc_ids_sha256"))[:12]}…\n', 'b'))
        if un.get('practice'):
            p_, d_ = un['practice'], un.get('data_insufficiency') or {}
            ct = un.get('between_courts') or {}
            mk = un.get('manski') or {}
            lines.append((f'  практики U_P = {p_["U_P"]} (95 % ДІ {p_["U_P_cri95"][0]}–{p_["U_P_cri95"][1]}); через нестачу даних '
                          f'U_D = {p_["U_D"]}; n = {un.get("n")}, n_eff = {d_.get("n_eff_kish")}'
                          + (f' (ICC: {d_.get("n_eff_icc")})' if d_.get('n_eff_icc') is not None else '')
                          + (f'; межі Манскі [{mk.get("H_min")}; {mk.get("H_max")}]' if mk else '')
                          + (f'; частка, пояснена судом: {ct.get("R_debiased")} (p = {ct.get("p_value_permutation")})' if ct else '')
                          + '\n', 'b'))
        tr = cg.get('trace') or {}
        if tr:
            lines.append(('Траса: навчені компоненти — ' + (', '.join(tr.get('trained_components') or []) or 'немає активних') +
                          '; моделі: ' + (', '.join(f'{m["model_id"]} (SHA {str(m.get("weights_sha256") or "")[:12]}…)'
                                                     for m in tr.get('models_active') or []) or '—') + '\n', 'muted'))
        for s in cg.get('stages') or []:
            lines.append((f'  {s["stage"]} — {s["module"]} [{s["type"]}]: ', 'b'))
            lines.append((f'{s["summary"]}\n', tag.get(s['status'], 'muted')))
        ver = next((s.get('details') for s in cg.get('stages') or [] if s.get('module') == 'JM-Verifier'), None) or {}
        if ver.get('claims'):
            lines.append(('Підстави висновків (джерело або явно позначений математичний результат)\n', 'h'))
            for c in ver['claims'][:8]:
                lines.append((f'  • {c["claim"]} — {c.get("kind", "")}, {c.get("by", "")}; джерело: {c.get("source", "—")}\n',
                              'muted' if c.get('ok') else 'err'))
            for s_ in (ver.get('sources_sample') or [])[:5]:
                lines.append((f'    рішення {s_["doc_id"]}: {s_["url"]}' + (' (повний текст підтверджено)' if s_.get('verified_fulltext') else '')
                              + '\n', 'muted'))
        lines.append((cg.get('note', '') + ' Відповідь не генерується мовною моделлю.\n', 'muted'))
        return lines

    @staticmethod
    def _a26_neural_lines(neural) -> list:
        """V26: явний рядок JM-Neural (раніше модель була видна лише як «підстава» гіпотези статті й лише за наявності
        мапи «категорія ↔ стаття»). Показує, що це навчена модель, на чому навчена, і що це гіпотеза, а не кваліфікація."""
        c = (neural or {}).get('candidates') or []
        if (neural or {}).get('blocked'):
            return [(f'Нейромережа {neural.get("model_name") or "JM-Neural"} ({neural.get("model_id", "")}) не використовується: '
                     f'{neural.get("status")}\n', 'warn')]
        if not c:
            return []
        ev = (neural or {}).get('evaluation') or {}
        acc = ev.get('accuracy')
        head = (f'Нейромережа {neural.get("model_name") or "JM-Neural"} ({neural.get("model_id", "")}; навчена на {neural.get("n_docs") or "?"} рішеннях ЄДРСР'
                + (f', точність на відкладеному тесті {acc:.1%}' if isinstance(acc, (int, float)) else '') + ')\n')
        lines = [(head, 'h'), ('  найближчі офіційні категорії справ: '
                               + '; '.join(f'{x.get("name") or x["category_code"]} ({x["p"]:.0%})' for x in c[:3]) + '\n', 'b')]
        lines.append(('  це статистична гіпотеза категорії ЄДРСР за схожістю тексту, а не правова кваліфікація\n', 'muted'))
        if neural.get('verification') == 'not_fully_verified':
            lines.append(('  увага: аудит V26.1 виявив у навчальній вибірці цієї моделі документи без підтвердженого походження — '
                          'модель лишається для порівняння, не як повністю перевірена\n', 'warn'))
        return lines

    def _a23_law_lines(self, lg, *, neural=None) -> list:
        nl = self._a26_neural_lines(neural)
        return nl + self._a23_law_lines_core(lg) if nl else self._a23_law_lines_core(lg)

    def _a23_law_lines_core(self, lg) -> list:
        lines = []
        if lg.get('error'):
            return [(f'Правову частину не сформовано: {lg["error"]}\n', 'err')]
        if lg.get('note'):
            lines.append((lg['note'] + '\n', 'warn'))
        if lg.get('named'):
            lines.append(('Норми, названі в описі\n', 'h'))
            for x in lg['named']:
                lines.append((x['label'] + (f' — {x["title"]}' if x.get('title') else '') + '\n', 'b'))
                if x.get('act_title'):
                    lines.append(f'  акт: {x["act_title"]}\n')
                if x.get('applicability_note'):
                    lines.append((f'  редакція: {x["applicability_note"]}\n', 'warn' if x.get('applicability') == 'unknown' else 'muted'))
                if x.get('excluded'):
                    lines.append(('  стаття виключена з акта в завантаженій редакції\n', 'warn'))
                if x.get('text'):
                    lines.append((f'  «{x["text"][:900]}»\n', 'q'))
                if x.get('note'):
                    lines.append((f'  {x["note"]}\n', 'warn'))
                d = x.get('decisions') or {}
                if d:
                    lines.append(f'  рішень з текстом, де норму названо: {d["text_confirmed"]} (основна норма: {d["text_primary"]}); '
                                 f'без тексту за категорією (потенційно): {d["metadata_potential"]}\n')
                if x.get('missing'):
                    lines.append((f'  ознаки диспозиції, яких немає в описі: {", ".join(x["missing"])}\n', 'muted'))
        hyp = lg.get('hypotheses') or {}
        fr = hyp.get('frame') or {}
        if fr.get('legal_text'):
            lines.append(('Юридичне формулювання (склад правопорушення)\n', 'h'))
            lines.append((fr['legal_text'] + '\n', 'b'))
            for k, v in (fr.get('elements') or {}).items():
                lines.append(f'  {k}: {v}\n')
            if fr.get('missing'):
                lines.append((f'  потрібно уточнити: {"; ".join(fr["missing"])}\n', 'muted'))
        if hyp.get('candidates'):
            lines.append(('Гіпотези кваліфікації (не висновок)\n', 'h'))
            for h in hyp['candidates']:
                lines.append((f'ст. {h["article"]} {h["act"]} — {h["title"]} (оцінка {h["score"]:.2f})\n', 'b'))
                if h.get('why') or h.get('situation'):
                    lines.append(f'  підстава: {h.get("why") or h["basis"]}\n')
                else:
                    lines.append(f'  збіг термінів: {", ".join(h["matched"])}\n')
                if h.get('missing'):
                    lines.append((f'  уточніть: {", ".join(h["missing"])}\n', 'muted'))
            fl = hyp.get('factlaw') or {}
            if fl.get('top'):
                lines.append((f'Нейромережа JM-FactLaw (навчена на {fl.get("n_docs") or "?"} реальних вироках і постановах): '
                              + ', '.join(f'ст. {x["article"]} {x["code"]} ({x["p"]:.0%})' for x in fl['top']) + '\n', 'muted'))
            lines.append((hyp.get('disclaimer', '') + '\n', 'muted'))
        elif hyp.get('status'):
            lines.append((hyp['status'] + '\n', 'warn'))
        cr = lg.get('criminal') or {}
        if cr.get('features'):
            lines.append(('Ознаки кримінально-правової кваліфікації в описі\n', 'h'))
            for g, items in cr['features'].items():
                lines.append((cr['groups'].get(g, g) + '\n', 'b'))
                for it in items:
                    lines.append((f'  {it["label"]} — {it["basis"]}: «{it["quote"][:160]}»\n', 'q'))
            if cr.get('note'):
                lines.append((cr['note'] + '\n', 'warn'))
            lines.append((cr.get('disclaimer', '') + '\n', 'muted'))
        return lines or ['Посилань на норми й гіпотез кваліфікації немає.']

    # ═════════════════════ ДЖЕРЕЛА, ЛІЧИЛЬНИКИ Й АРХІВ ═════════════════════
    def draw_sources23(self):
        self.heading('Джерела, лічильники й архів',
                     'Окремі лічильники для кожного типу даних. За замовчуванням пошук, статистика й AI-аналітик використовують ЛИШЕ '
                     'офіційні дані ЄДРСР (метадані + прив\'язані до них повні тексти). Дані попередніх версій (legacy), синтетичні й '
                     'ручні документи мовчки не змішуються з офіційними.')
        self._s23_tiles = self.tk.Frame(self.content, bg=BG)
        self._s23_tiles.pack(fill='x')
        self.lbl(self._s23_tiles, 'Завантаження лічильників…', size=9, fg=MUTED).pack(anchor='w')
        row = self._v23_row()
        self.btn(row, 'Оновити лічильники', self._s23_refresh, primary=True).pack(side='left')
        self.btn(row, 'Архівувати legacy (перевірена копія)', self._s23_archive,
                 tooltip='Копія autonomous_ai.sqlite3 → archive/legacy_<дата>, integrity_check, однакова кількість рядків, SHA-256; '
                         'оригінал не змінюється й не видаляється').pack(side='left', padx=6)
        self.btn(row, 'Відкрити теку архіву', self._s23_open_archive).pack(side='left', padx=6)
        self.btn(row, 'Діагностика бази', lambda: self.show('sources22')).pack(side='left', padx=6)
        self.lbl(self.content, 'Типи джерел', size=11, weight='bold').pack(anchor='w', pady=(10, 2))
        self._s23_types = K.tree(self.content, [('type', 'Тип джерела', 230), ('n', 'Записів', 90), ('desc', 'Що це означає', 640)],
                                 height=7)
        self._s23_txt = self._txt22(self.content, height=8)
        self._s23_refresh()

    def _s23_refresh(self):
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.sources import counters, legacy_status
            cnt = counters(corpus)
            types = corpus.db.rows("SELECT data_level, text_level, has_text, count(*) AS n FROM decisions GROUP BY 1, 2, 3")
            return cnt, types, legacy_status(corpus)

        def done(r):
            from jurimetrics_ai.legal23.fulltext import source_type
            from jurimetrics_ai.legal23.sources import SOURCE_LABELS
            cnt, types, leg = r
            self._v23_tiles(self._s23_tiles, cnt)
            agg = {}
            for t in types:
                st = source_type(t['data_level'], t['text_level'] if t['has_text'] else 'none')
                agg[st] = agg.get(st, 0) + t['n']
            tv = self._s23_types
            tv.delete(*tv.get_children())
            for k, lbl in SOURCE_LABELS.items():
                tv.insert('', 'end', values=(k, agg.get(k, 0), lbl))
            arch = leg.get('archived') or {}
            self._write22(self._s23_txt, [
                ('Дані попередніх версій (legacy)\n', 'h'),
                f'Файл: {leg["path"]} — {"є" if leg["exists"] else "немає"}; записів: {leg.get("records", "—")}\n',
                f'Перенесено до корпусу раніше: {leg["in_corpus"]} (за замовчуванням не входять до розрахунків)\n',
                ((f'Архів: {arch.get("path")} · {arch.get("at")} · SHA-256 {str(arch.get("sha256", ""))[:16]}…\n', 'ok') if arch.get('path')
                 else ('Архів ще не створено — натисніть «Архівувати legacy».\n', 'warn'))])
        self._j22('Лічильники', job, done, page='sources23', lane='v23cnt')

    def _s23_archive(self):
        if not self.messagebox.askyesno('Архів legacy', 'Створити перевірену архівну копію бази попередніх версій і виключити legacy з '
                                        'усіх розрахунків за замовчуванням?\n\nОригінальний файл не змінюється й не видаляється.'):
            return
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.sources import archive_legacy
            return archive_legacy(corpus)

        def done(r):
            self.notify({'archived': f'Архів створено й перевірено ({r.get("records", 0)} записів).', 'absent': r.get('note', ''),
                         'failed': 'Копію НЕ підтверджено — політику не змінено.'}.get(r['status'], r['status']),
                        'ok' if r['status'] == 'archived' else 'warn', seconds=10)
            self._s23_refresh()
        self._j22('Архівування legacy', job, done, page='sources23', lane='v23arch')

    def _s23_open_archive(self):
        p = profile_root() / 'archive'
        p.mkdir(parents=True, exist_ok=True)
        if not open_folder(p):
            self.notify(f'Тека архіву: {p}', 'info', seconds=12)

    # ═════════════════════ ПОВНІ ТЕКСТИ ═════════════════════
    def draw_fulltext23(self):
        tk = self.tk
        self.heading('Повні тексти',
                     'Імпорт законно отриманих повних текстів (файл, тека або ZIP: TXT, RTF, HTML, DOCX, PDF з текстовим шаром, XML, '
                     'JSON/JSONL). Кожен документ зіставляється із записом ЄДРСР за ID документа, а без ID — лише за номером справи + '
                     'датою (+ формою). Неоднозначні документи НЕ прив\'язуються. Для кожного файлу — причина результату.')
        if hasattr(self, '_ftc25_panel'):
            self._ftc25_panel()                          # V25.1: Full Text Center
        row = self._v23_row()
        self.btn(row, 'Імпортувати файли…', lambda: self._ft23_pick('files'), primary=True).pack(side='left')
        self.btn(row, 'Імпортувати теку…', lambda: self._ft23_pick('dir')).pack(side='left', padx=6)
        self.btn(row, 'Імпортувати ZIP…', lambda: self._ft23_pick('zip')).pack(side='left', padx=6)
        self._ft23_replace = tk.BooleanVar(value=False)
        tk.Checkbutton(row, text='дозволити заміну наявного тексту (конфлікти)', variable=self._ft23_replace, bg=BG, fg=INK,
                       selectcolor=SURFACE, activebackground=BG, font=(K.FONT, 9)).pack(side='left', padx=12)
        self._ft23_sum = self.lbl(self.content, 'Звіт імпорту з\'явиться тут.', size=10, fg=MUTED, wraplength=1000, justify='left')
        self._ft23_sum.pack(anchor='w', pady=(6, 2))
        self._ft23_tv = K.tree(self.content, [('file', 'Файл', 230), ('res', 'Результат', 150), ('doc', 'ID документа', 100),
                                              ('link', 'Перевірка', 90), ('q', 'Якість', 60), ('why', 'Причина / примітка', 420)],
                               height=10)
        box = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        box.pack(fill='x', pady=(10, 0))
        self.lbl(box, 'Дослідницька вибірка для отримання текстів з офіційного сервера відкритих даних (doc_url)', size=11,
                 weight='bold', bg=PANEL).pack(anchor='w')
        self.lbl(box, 'Випадкова стратифікована вибірка рішень без тексту; зерно й склад зберігаються. Завантаження — лише за '
                      'кнопкою, послідовно з паузою, зупинка на першій відмові сервера; CAPTCHA, авторизація й обмеження не обходяться.',
                 size=9, fg=MUTED, bg=PANEL, wraplength=980, justify='left').pack(anchor='w')
        r2 = tk.Frame(box, bg=PANEL)
        r2.pack(fill='x', pady=(6, 0))
        self.lbl(r2, 'Вид:', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        self._ft23_kind = self.ttk.Combobox(r2, values=[t for _k, t in KINDS], state='readonly', width=20)
        self._ft23_kind.set(KINDS[1][1])
        self._ft23_kind.pack(side='left', padx=4)
        self.lbl(r2, 'Роки:', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 0))
        self._ft23_years = self._v23_entry(r2, '', 12)
        self._ft23_years.pack(side='left', padx=4)
        self.lbl(r2, 'Розмір:', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 0))
        self._ft23_n = self._v23_entry(r2, '50', 6)
        self._ft23_n.pack(side='left', padx=4)
        self.lbl(r2, 'Зерно:', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 0))
        self._ft23_seed = self._v23_entry(r2, '23', 6)
        self._ft23_seed.pack(side='left', padx=4)
        self.btn(r2, 'Створити вибірку', self._ft23_sample).pack(side='left', padx=8)
        self.btn(r2, 'Отримати тексти вибірки', self._ft23_fetch, kind='ghost').pack(side='left')
        self._ft23_q = self.lbl(box, 'Вибірку ще не створено.', size=9, fg=MUTED, bg=PANEL, wraplength=980, justify='left')
        self._ft23_q.pack(anchor='w', pady=(6, 0))
        # Доопрацювання 2026-11-09: карантин текстів із суперечними реквізитами + контрольована ручна перевірка
        qb = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        qb.pack(fill='x', pady=(10, 0))
        self.lbl(qb, 'Карантин текстів — реквізити суперечать метаданим (номер справи або дата рішення)', size=11, weight='bold',
                 bg=PANEL).pack(anchor='w')
        self.lbl(qb, 'Такі тексти НЕ прив\'язані до рішень і не використовуються в пошуку, статистиці й висновках AI. Підтвердити '
                     'чи відхилити текст може лише користувач, що увійшов до облікового запису, з письмовим обґрунтуванням '
                     '(що перевірено й за яким джерелом). Кожна дія записується в журнал перевірки.',
                 size=9, fg=MUTED, bg=PANEL, wraplength=980, justify='left').pack(anchor='w')
        r3 = tk.Frame(qb, bg=PANEL)
        r3.pack(fill='x', pady=(6, 4))
        self.btn(r3, 'Оновити список', self._ft23_quarantine_refresh, kind='ghost').pack(side='left')
        self.btn(r3, 'Підтвердити вибраний…', lambda: self._ft23_quarantine_review('confirm')).pack(side='left', padx=6)
        self.btn(r3, 'Відхилити вибраний…', lambda: self._ft23_quarantine_review('reject'), kind='ghost').pack(side='left')
        self.btn(r3, 'Журнал дій', self._ft23_quarantine_log, kind='ghost').pack(side='left', padx=6)
        self._ft23_qtv = K.tree(qb, [('qid', '№', 50), ('doc', 'ID документа', 100), ('case', 'Справа', 120), ('date', 'Дата (метадані)', 100),
                                     ('src', 'Джерело', 200), ('why', 'Причина', 330), ('st', 'Стан', 90)], height=6)
        self._ft23_qinfo = self.lbl(qb, '', size=9, fg=MUTED, bg=PANEL, wraplength=980, justify='left')
        self._ft23_qinfo.pack(anchor='w', pady=(4, 0))
        self._ft23_quarantine_refresh()

    def _ft23_pick(self, how):
        if how == 'files':
            names = self.filedialog.askopenfilenames(title='Файли повних текстів', filetypes=[
                ('Тексти рішень', '*.txt *.rtf *.html *.htm *.docx *.pdf *.xml *.json *.jsonl'), ('Усі файли', '*.*')])
            paths = list(names or [])
        elif how == 'zip':
            n = self.filedialog.askopenfilename(title='ZIP-архів із текстами', filetypes=[('ZIP', '*.zip')])
            paths = [n] if n else []
        else:
            n = self.filedialog.askdirectory(title='Тека з текстами рішень')
            paths = [n] if n else []
        if paths:
            self._ft23_run(paths)

    def _ft23_run(self, paths):
        corpus = self.corpus22
        replace = bool(self._ft23_replace.get())
        prog = self._progress_cb('v23ft')

        def job(cancel):
            reps = [corpus.import_fulltexts(p, replace=replace, cancel=cancel, progress=prog) for p in paths]
            return reps

        def done(reps):
            tv = self._ft23_tv
            tv.delete(*tv.get_children())
            tot = {}
            for rep in reps:
                for k in ('documents', 'linked', 'verified', 'partial', 'duplicates', 'conflicts', 'mismatch', 'ambiguous', 'unmatched',
                          'unsupported', 'empty', 'low_quality', 'quarantined'):
                    tot[k] = tot.get(k, 0) + rep.get(k, 0)
                for it in rep['items'][:2000]:
                    q = (it.get('quality') or {}).get('score')
                    tv.insert('', 'end', values=(it['file'], RESULT_UK.get(it['result'], it['result']), it.get('doc_id', ''),
                                                 (it.get('link') or {}).get('status', ''), '' if q is None else q,
                                                 it.get('reason') or '; '.join((it.get('quality') or {}).get('flags', []))))
            proc = sum((r.get('pipeline') or {}).get('processed', 0) for r in reps)
            self._ft23_quarantine_refresh()
            self._ft23_sum.configure(text=(f'Документів: {tot["documents"]} · прив\'язано: {tot["linked"]} (перевірено: {tot["verified"]}, '
                                           f'частково: {tot["partial"]}) · повтори: {tot["duplicates"]} · конфлікти: {tot["conflicts"]} · '
                                           f'суперечні реквізити: {tot["mismatch"]} (у карантині: {tot["quarantined"]}) · неоднозначні: '
                                           f'{tot["ambiguous"]} · без запису: '
                                           f'{tot["unmatched"]} · непідтримувані: {tot["unsupported"]} · порожні: {tot["empty"]} · '
                                           f'низька якість: {tot["low_quality"]} · оброблено конвеєром: {proc}. '
                                           f'Журнал помилок: import_errors (job {", ".join(str(r["job_id"]) for r in reps)}).'),
                                     fg=INK)
        self._j22('Імпорт повних текстів', job, done, page='fulltext23', lane='v23ft')

    def _ft23_sample(self):
        kind = dict((t, k) for k, t in KINDS).get(self._ft23_kind.get(), '')
        years = [y.strip() for y in self._ft23_years.get().replace(';', ',').split(',') if y.strip().isdigit()]
        try:
            n = max(1, min(5000, int(self._ft23_n.get() or 50)))
            seed = int(self._ft23_seed.get() or 23)
        except ValueError:
            self.notify('Розмір і зерно вибірки — цілі числа.', 'warn')
            return
        corpus = self.corpus22
        uid = self.user_id

        def job(c):
            from jurimetrics_ai.legal23.fulltext import make_sample
            return make_sample(corpus, owner_id=uid, categories=[kind] if kind else None, years=years or None, n=n, seed=seed)

        def done(r):
            self._ft23_sample_id = r['sample_id']
            self._ft23_q.configure(text=f'Вибірка {r["sample_id"]}: {r["n"]} рішень із {r["population"]} без тексту (зерно {r["seed"]}, '
                                        f'страти: {r["strata"]}). Тепер можна «Отримати тексти вибірки».', fg=INK)
        self._j22('Вибірка для текстів', job, done, page='fulltext23', lane='v23ft')

    def _ft23_fetch(self):
        sid = getattr(self, '_ft23_sample_id', None)
        if not sid:
            self.notify('Спершу створіть вибірку.', 'warn')
            return
        if not self.messagebox.askyesno('Отримання текстів', 'Завантажити тексти рішень вибірки з офіційного сервера відкритих даних '
                                        '(посилання doc_url з метаданих ЄДРСР)?\n\nПослідовно, з паузою між запитами; зупинка на першій '
                                        'відмові сервера. Обмеження доступу не обходяться.'):
            return
        corpus = self.corpus22
        prog = self._progress_cb('v23ft')

        def job(cancel):
            from jurimetrics_ai.legal23.fulltext import run_queue
            return run_queue(corpus, sid, limit=200, cancel=cancel, progress=prog)

        def done(r):
            msg = (f'Запитано: {r.get("requested", 0)} · отримано: {r.get("fetched", 0)} · перевірених прив\'язок: '
                   f'{r.get("verified_links", 0)} · у карантин (реквізити суперечать): {r.get("quarantined", 0)}')
            if r.get('stopped'):
                msg += f' · зупинено: {r["stopped"]}'
            if r.get('note'):
                msg += ' · ' + r['note']
            self._ft23_q.configure(text=msg, fg=ORANGE if r.get('stopped') else INK)
            self._ft23_quarantine_refresh()
        self._j22('Отримання текстів', job, done, page='fulltext23', lane='v23ft')

    # ── карантин текстів: контрольована ручна перевірка ──
    def _ft23_quarantine_refresh(self):
        from jurimetrics_ai.legal23 import quarantine as Q
        tv = getattr(self, '_ft23_qtv', None)
        try:
            if tv is None or not tv.winfo_exists():
                return
        except Exception:  # noqa: BLE001 — віджет уже знищено (перехід на іншу сторінку)
            return
        tv.delete(*tv.get_children())
        items = Q.list_items(self.corpus22.db, status=None, limit=500)
        st_uk = {'pending': 'очікує', 'confirmed': 'підтверджено', 'rejected': 'відхилено'}
        for x in items:
            tv.insert('', 'end', iid=str(x['id']), values=(x['id'], x['doc_id'], x['cause_num'] or '', x['adjudication_date'] or '',
                                                           x['source_uk'], x['reason'] or '', st_uk.get(x['status'], x['status'])))
        n = Q.counts(self.corpus22.db)
        self._ft23_qinfo.configure(text=f'Очікують перевірки: {n.get("pending", 0)} · підтверджено вручну: {n.get("confirmed", 0)} · '
                                        f'відхилено: {n.get("rejected", 0)}.')

    def _ft23_ask_note(self, title, prompt):
        ask = getattr(self, 'askstring', None)          # тести можуть підставити власну функцію
        if ask is None:
            from tkinter import simpledialog
            return simpledialog.askstring(title, prompt, parent=self.root)
        return ask(title, prompt)

    def _ft23_quarantine_review(self, action):
        from jurimetrics_ai.legal23 import quarantine as Q
        sel = self._ft23_qtv.selection()
        if not sel:
            self.notify('Виберіть запис карантину.', 'warn')
            return
        qid = int(sel[0])
        verb = 'Підтвердження' if action == 'confirm' else 'Відхилення'
        note = self._ft23_ask_note(f'{verb} тексту з карантину №{qid}',
                                   'Обґрунтування (обов\'язково, ≥ 15 символів): що саме перевірено й за яким джерелом.')
        if note is None:
            return
        if not self.user_id:
            self.notify('Увійдіть у свій локальний акаунт перед перевіркою тексту.', 'warn')
            return
        from tkinter import simpledialog
        password = simpledialog.askstring('Підтвердження особи',
                                          'Для рішення щодо судового документа повторно введіть пароль:',
                                          show='*', parent=self.root)
        if password is None:
            return
        if not password:
            self.notify('Порожній пароль. Дію скасовано.', 'warn')
            return
        replace = False
        if action == 'confirm':
            d = self.corpus22.db.rows('SELECT d.has_text FROM text_quarantine q JOIN decisions d ON d.id=q.decision_id WHERE q.id=?', (qid,))
            if d and d[0]['has_text']:
                replace = bool(self.messagebox.askyesno('Заміна тексту', 'Рішення вже має інший текст. Замінити його текстом із карантину?'))
                if not replace:
                    return
        corpus, uid, username = self.corpus22, self.user_id, self.username

        def job(cancel):
            try:
                return Q.review(corpus, qid, action=action, actor_id=uid, username=username, password=password,
                                note=note, replace=replace)
            except ValueError as exc:
                return {'status': 'refused', 'error': str(exc)}

        def done(r):
            if r.get('status') == 'refused':
                self.notify('Дію не виконано: ' + r['error'], 'warn')
            else:
                verdict = 'підтверджено й прив\'язано' if r['status'] == 'confirmed' else 'відхилено'
                self.notify(f'Запис карантину №{qid}: {verdict}.', 'ok')
            self._ft23_quarantine_refresh()
        self._j22('Перевірка тексту з карантину', job, done, page='fulltext23', lane='v23ft')

    def _ft23_quarantine_log(self):
        rows = self.corpus22.db.rows('SELECT at, quarantine_id, action, actor_id, note FROM text_review_log ORDER BY id DESC LIMIT 200')
        act_uk = {'quarantined': 'у карантин', 'confirmed': 'підтверджено', 'rejected': 'відхилено', 'refused': 'відмовлено',
                  'retro_backup': 'резервна копія перед перенесенням'}
        text = '\n'.join(f'{r["at"]} · №{r["quarantine_id"] or "—"} · {act_uk.get(r["action"], r["action"])} · користувач '
                         f'{r["actor_id"] or "—"} · {(r["note"] or "")[:200]}' for r in rows) or 'Журнал порожній.'
        self.messagebox.showinfo('Журнал перевірки текстів (останні 200 дій)', text[:6000])

    # ═════════════════════ НОРМАТИВНА БАЗА ═════════════════════
    def draw_online23(self):
        from jurimetrics_ai.legal22.fetch import ONLINE_EXAMPLE_ID, PUBLIC_REGISTRY, registry_doc_id, read_online_decision
        self.heading('ЄДРСР онлайн', 'Шукайте справу за номером або словами на офіційному порталі. '
                     'Для читання тут введіть ID рішення з відкритого набору, посилання Review або пряме посилання на RTF.')
        self.btn(self.content, 'Пошук у ЄДРСР (браузер)', lambda: webbrowser.open(PUBLIC_REGISTRY), primary=True).pack(anchor='w')
        row = self._v23_row()
        self.lbl(row, 'ID або посилання').pack(side='left')
        field = self._v23_entry(row, getattr(self, '_online_initial', ONLINE_EXAMPLE_ID), width=46)
        field.pack(side='left', padx=6, expand=True, fill='x')

        def browser():
            doc_id = registry_doc_id(field.get())
            if doc_id:
                webbrowser.open(PUBLIC_REGISTRY + 'Review/' + doc_id)
            else:
                self.notify('Для сторінки рішення введіть його числовий ID або посилання Review.', 'info')

        def read():
            value = field.get().strip()
            if not value:
                self.notify('Введіть ID рішення або посилання.', 'info')
                return
            db = self.corpus22.db
            self._write22(out, ['Отримую текст із сервера відкритих даних ЄДРСР…'])
            def finish(lines):
                if out.winfo_exists():
                    self._write22(out, lines)
            self.jobs.submit('online_reader', lambda: read_online_decision(db, value),
                             lambda result: finish([(result[0] + '\n\n', 'muted'), result[1]]),
                             lambda exc, tb: finish([(f'Не вдалося отримати документ. {exc}', 'warn')]),
                             label='Читання рішення ЄДРСР', policy='latest')

        self.btn(row, 'Прочитати онлайн', read, primary=True).pack(side='left')
        self.btn(row, 'Рішення у браузері', browser).pack(side='left', padx=4)
        field.bind('<Return>', lambda e: read())
        out = self._txt22(self.content, height=25)
        self._write22(out, [f'Приклад для перевірки зв’язку — рішення № {ONLINE_EXAMPLE_ID}.'])

    def draw_law23(self):
        tk = self.tk
        from jurimetrics_ai.legal23.lawbase import ATTRIBUTION
        self.heading('Нормативна база', 'Акти → редакції → статті → частини / пункти. ' + ATTRIBUTION + '. Мережа — лише за кнопкою; '
                     'zakon.rada.gov.ua відкривається тільки у вашому браузері.')
        self._l23_cov = self.lbl(self.content, 'Покриття: …', size=10, wraplength=1000, justify='left')
        self._l23_cov.pack(anchor='w')
        row = self._v23_row()
        self.btn(row, 'Імпортувати вбудований знімок (кодекси + Конституція)', self._l23_bundled, primary=True).pack(side='left')
        self.btn(row, 'Імпортувати знімок LawCodex (тека / ZIP)…', self._l23_import).pack(side='left', padx=6)
        self.btn(row, 'Завантажити акт з data.rada…', self._l23_fetch).pack(side='left', padx=6)
        self.btn(row, 'Перебудувати зіставлення категорій', self._l23_catmap).pack(side='left', padx=6)
        box = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        box.pack(fill='x', pady=(8, 0))
        self.lbl(box, 'Стаття на дату', size=11, weight='bold', bg=PANEL).pack(anchor='w')
        r = tk.Frame(box, bg=PANEL)
        r.pack(fill='x', pady=(4, 0))
        self.lbl(r, 'Посилання (напр. «ч. 1 ст. 130 КУпАП», «ст. 41 Конституції»):', size=9, fg=MUTED, bg=PANEL).pack(side='left')
        self._l23_ref = self._v23_entry(r, 'ч. 1 ст. 130 КУпАП', 34)
        self._l23_ref.pack(side='left', padx=4)
        self.lbl(r, 'Дата (РРРР-ММ-ДД):', size=9, fg=MUTED, bg=PANEL).pack(side='left', padx=(8, 0))
        self._l23_date = self._v23_entry(r, '', 12)
        self._l23_date.pack(side='left', padx=4)
        self.btn(r, 'Показати', self._l23_show).pack(side='left', padx=6)
        self.btn(r, 'Відкрити на zakon.rada.gov.ua', self._l23_open_web, kind='ghost').pack(side='left')
        box2 = tk.Frame(self.content, bg=PANEL, padx=12, pady=10)
        box2.pack(fill='x', pady=(8, 0))
        self.lbl(box2, 'Гіпотези кваліфікації за описом обставин', size=11, weight='bold', bg=PANEL).pack(anchor='w')
        self._l23_desc = tk.Text(box2, height=4, wrap='word', bg=SURFACE, fg=INK, insertbackground=INK, relief='flat',
                                 font=(K.FONT, 10), undo=True)
        self._l23_desc.pack(fill='x', pady=(4, 4))
        K.context_menu(self._l23_desc)
        self._l23_desc.insert('1.0', 'Чоловік заволодів чужими грошима шляхом обману')
        self._l23_desc.bind('<Control-Return>', lambda e: (self._l23_qualify(), 'break')[1])
        self.btn(box2, 'Знайти гіпотези (Ctrl+Enter)', self._l23_qualify).pack(anchor='w')
        self._l23_out = self._txt22(self.content, height=18)
        self._l23_refresh()

    def _l23_refresh(self):
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.lawbase import coverage
            return coverage(corpus.db)

        def done(cv):
            self._l23_cov.configure(text=(f'Актів з текстом: {cv["acts_with_text"]} (зареєстровано: {cv["acts"]}); статей: {cv["articles"]}; '
                                          f'положень: {cv["provisions"]}; редакцій: {cv["versions"]}; змін: {cv["amendments"]}; '
                                          f'зв\'язків: {cv["relationships"]}. Редакції: {cv["editions_range"]["first"] or "—"} … '
                                          f'{cv["editions_range"]["last"] or "—"}.'),
                                    fg=INK if cv['articles'] else ORANGE)
        self._j22('Нормативна база', job, done, page='law23', lane='v23law')

    def _l23_run(self, title, fn):
        corpus = self.corpus22
        prog = self._progress_cb('v23law')

        def job(cancel):
            return fn(corpus, cancel, prog)

        def done(r):
            self._write22(self._l23_out, [(title + '\n', 'h'), json.dumps({k: v for k, v in (r or {}).items() if k != 'errors'},
                                                                           ensure_ascii=False, indent=1, default=str)[:6000] + '\n'] +
                          [(f'{e["file"]}: {e["error"]}\n', 'err') for e in (r or {}).get('errors', [])[:20]])
            self._l23_refresh()
        self._j22(title, job, done, page='law23', lane='v23law')

    def _l23_bundled(self):
        self._l23_run('Імпорт вбудованого знімка', lambda c, cancel, prog: c.import_lawbase(None, progress=prog, cancel=cancel))

    def _l23_import(self):
        p = self.filedialog.askopenfilename(title='Знімок LawCodex (ZIP) — скасуйте, щоб вибрати теку',
                                            filetypes=[('ZIP', '*.zip'), ('Усі файли', '*.*')])
        if not p:
            p = self.filedialog.askdirectory(title='Тека знімка LawCodex (з підтеками konstytutsiia / kodeksy / zakony)')
        if p:
            self._l23_run('Імпорт знімка LawCodex', lambda c, cancel, prog: c.import_lawbase(p, progress=prog, cancel=cancel))

    def _l23_fetch(self):
        from tkinter import simpledialog
        nreg = simpledialog.askstring('data.rada.gov.ua', 'Системний номер акта (nreg), напр. 2341-14 або 580-19:', parent=self.root)
        if not nreg:
            return
        if not self.messagebox.askyesno('data.rada.gov.ua', f'Завантажити текст акта {nreg} з порталу відкритих даних Верховної Ради?\n\n'
                                        'Правила порталу: User-Agent «OpenData», пауза 5–7 с між запитами, не більше 200 МБ на добу, '
                                        'без переспрямувань. За першої відмови завантаження зупиняється.'):
            return

        def fn(c, cancel, prog):
            from jurimetrics_ai.legal23.lawbase import RadaOpenData
            return RadaOpenData(c.db).fetch_and_import([nreg.strip()], cancel=cancel)
        self._l23_run(f'Завантаження {nreg}', fn)

    def _l23_catmap(self):
        self._l23_run('Зіставлення категорій ЄДРСР зі статтями', lambda c, cancel, prog: c.refresh_category_map())

    def _l23_parse_ref(self):
        from jurimetrics_ai.legal23.refs import ReferenceParser
        refs = [r for r in ReferenceParser.from_db(self.corpus22.db).parse(self._l23_ref.get()) if r.act_key]
        if not refs:
            self.notify('Посилання не розпізнано: вкажіть статтю й акт (напр. «ст. 185 КК»).', 'warn')
        return refs[0] if refs else None

    def _l23_show(self):
        r = self._l23_parse_ref()
        if not r:
            return
        d = self._l23_date.get().strip() or None
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.lawbase import find_article
            return find_article(corpus.db, r.act_key, r.article, on_date=d)

        def done(a):
            if not a:
                self._write22(self._l23_out, [(f'{r.label}: статті немає в імпортованій нормативній базі.\n', 'warn')])
                return
            v = a.get('version') or {}
            lines = [(f'{r.label} — {a["title"] or ""}\n', 'h'), f'Акт: {a["act_title"]}\n',
                     (f'Редакція: {a["note"]} (застосовність: {a["applicability"]}; редакцій статті в базі: {a.get("n_versions", 0)})\n',
                      'warn' if a['applicability'] == 'unknown' else 'muted')]
            if v.get('last_amended_date'):
                lines.append((f'Останні зміни: {v.get("last_amended_by") or ""} від {v["last_amended_date"]}\n', 'muted'))
            for p in a.get('provisions') or []:
                if r.part and p['part'] != r.part:
                    continue
                lines.append((f'{p["label"] or ""}\n', 'b'))
                lines.append((f'{p["text"]}\n', 'q'))
            if not a.get('provisions'):
                lines.append((v.get('text') or '') + '\n')
            self._write22(self._l23_out, lines)
        self._j22('Стаття', job, done, page='law23', lane='v23law')

    def _l23_open_web(self):
        r = self._l23_parse_ref()
        if r:
            from jurimetrics_ai.legal23.lawbase import ZAKON_PAGE
            webbrowser.open(ZAKON_PAGE.format(nreg=r.act_key) + (f'#n{r.article}' if r.article else ''))

    def _l23_qualify(self):
        text = self._l23_desc.get('1.0', 'end').strip()
        if len(text) < 5:
            self.notify('Опишіть обставини (кілька слів).', 'warn')
            return
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.analyst23 import legal_block
            return legal_block(corpus, text)

        def done(lg):
            self._write22(self._l23_out, self._a23_law_lines(lg))
        self._j22('Гіпотези кваліфікації', job, done, page='law23', lane='v23law')

    # ═════════════════════ АНАЛІТИКА МЕТАДАНИХ ═════════════════════
    def draw_meta23(self):
        tk = self.tk
        self.heading('Аналітика метаданих',
                     'Наукова аналітика ЛИШЕ на офіційних метаданих ЄДРСР: розподіл форм документів, тривалість розгляду, '
                     'неоднорідність судів (χ², V Крамера, ентропія, дивергенція Єнсена — Шеннона), статистичні аномалії з поправкою '
                     'Холма. Форма документа не є результатом справи.')
        r = self._v23_row()
        self.lbl(r, 'Вид:', size=9, fg=MUTED).pack(side='left')
        self._m23_kind = self.ttk.Combobox(r, values=[t for _k, t in KINDS], state='readonly', width=20)
        self._m23_kind.set(KINDS[0][1])
        self._m23_kind.pack(side='left', padx=4)
        self.lbl(r, 'Стаття (необов\'язково):', size=9, fg=MUTED).pack(side='left', padx=(8, 0))
        self._m23_ref = self._v23_entry(r, '', 22)
        self._m23_ref.pack(side='left', padx=4)
        self.lbl(r, 'З:', size=9, fg=MUTED).pack(side='left', padx=(8, 0))
        self._m23_from = self._v23_entry(r, '', 11)
        self._m23_from.pack(side='left', padx=4)
        self.lbl(r, 'По:', size=9, fg=MUTED).pack(side='left')
        self._m23_to = self._v23_entry(r, '', 11)
        self._m23_to.pack(side='left', padx=4)
        self.lbl(r, 'мін. n суду:', size=9, fg=MUTED).pack(side='left', padx=(8, 0))
        self._m23_min = self._v23_entry(r, '30', 5)
        self._m23_min.pack(side='left', padx=4)
        r2 = self._v23_row()
        self.btn(r2, 'Розрахувати', self._m23_run, primary=True).pack(side='left')
        self.btn(r2, 'Експорт JSON / CSV…', self._m23_export).pack(side='left', padx=6)
        self._m23_chart = ChartCanvas(self.content, height=240)
        self._m23_chart.pack(fill='x', pady=(6, 0))
        self._m23_chart.set(None, empty_text='Діаграма форм документів з\'явиться після розрахунку (лише реальні підрахунки).')
        self._m23_tv = K.tree(self.content, [('court', 'Суд', 300), ('what', 'Показник', 220), ('val', 'Значення', 90),
                                             ('rest', 'Решта судів', 90), ('n', 'n', 60), ('p', 'p (Холм)', 90),
                                             ('kind', 'Тип', 240)], height=6)
        self._m23_txt = self._txt22(self.content, height=14)

    def _m23_run(self):
        kind = dict((t, k) for k, t in KINDS).get(self._m23_kind.get(), '')
        ref = self._m23_ref.get().strip()
        try:
            mn = max(5, int(self._m23_min.get() or 30))
        except ValueError:
            mn = 30
        dfrom, dto = self._m23_from.get().strip() or None, self._m23_to.get().strip() or None
        corpus = self.corpus22

        def job(c):
            from jurimetrics_ai.legal23.analyst23 import decisions_for_ref
            from jurimetrics_ai.legal23.metastats import analyze
            from jurimetrics_ai.legal23.refs import ReferenceParser
            codes, target = None, ''
            if ref:
                rr = [x for x in ReferenceParser.from_db(corpus.db).parse(ref) if x.act_key]
                if not rr:
                    return {'error': 'посилання на статтю не розпізнано'}
                d = decisions_for_ref(corpus.db, rr[0].act_key, rr[0].article)
                codes = [x['category_code'] for x in d['categories']]
                target = rr[0].label
                if not codes:
                    return {'error': f'для {target} немає зіставлених категорій ЄДРСР (імпортуйте нормативну базу й довідник '
                                     f'категорій, потім «Перебудувати зіставлення категорій»)'}
            r = analyze(corpus.db, categories=[kind] if kind else None, category_codes=codes, date_from=dfrom, date_to=dto,
                        min_court_n=mn)
            r['target'] = target
            return r

        def done(r):
            self._m23_last = r
            if r.get('error'):
                self._write22(self._m23_txt, [(r['error'] + '\n', 'warn')])
                return
            forms = r.get('forms') or []
            if forms:
                self._m23_chart.set(ChartSpec(title='Форми документів', x_title='Частка, % (лінія — 95 % ДІ Вілсона)', y_title='Форма',
                                              unit='%', n=r['n'], data=[Datum(f['form'], f['n'], r['n'], tuple(f['ci95'])) for f in forms[:8]],
                                              scope='офіційні метадані', demo=False))
            else:
                self._m23_chart.set(None, empty_text=r.get('status', 'немає даних'))
            tv = self._m23_tv
            tv.delete(*tv.get_children())
            for a in r.get('anomalies') or []:
                tv.insert('', 'end', values=(a['court'], a['what'], a['value'], a['rest'], a['n'], a['p_holm'], a['label']))
            d = r.get('duration') or {}
            lines = [('Висновок\n', 'h'), (r.get('interpretation') or r.get('status', '')) + '\n',
                     ('Тривалість розгляду\n', 'h'),
                     f'n={d.get("n", 0)}; медіана {d.get("median")}; IQR {d.get("q1")}–{d.get("q3")}; 95% ДІ медіани {d.get("median_ci95")}\n',
                     (f'виключено: {d.get("excluded")}\n', 'muted')]
            if r.get('courts'):
                lines.append((f'Суди (n ≥ {r["min_court_n"]}): {r["courts_analyzed"]} з {r["courts_total"]}\n', 'h'))
                for c in r['courts'][:25]:
                    lines.append(f'  {c["court"]}: n={c["n"]}; H/ln K={c["entropy_norm"]}; JSD={c["jsd_vs_pooled"]}; '
                                 f'медіана тривалості={c["duration_median"]}\n')
            lines.append((r.get('caveat', '') + '\n', 'muted'))
            self._write22(self._m23_txt, lines)
        self._j22('Аналітика метаданих', job, done, page='meta23', lane='v23meta')

    def _m23_export(self):
        r = getattr(self, '_m23_last', None)
        if not r or r.get('error'):
            self.notify('Спершу виконайте розрахунок.', 'warn')
            return
        p = self.filedialog.asksaveasfilename(title='Експорт аналітики метаданих', defaultextension='.json',
                                              filetypes=[('JSON', '*.json'), ('CSV (суди)', '*.csv')])
        if not p:
            return
        try:
            if p.lower().endswith('.csv'):
                import csv
                with open(p, 'w', newline='', encoding='utf-8-sig') as f:
                    w = csv.writer(f, delimiter=';')
                    w.writerow(['court_code', 'court', 'n', 'entropy_norm', 'jsd_vs_pooled', 'duration_median'])
                    for c in r.get('courts') or []:
                        from jurimetrics_ai.legal22.export import csv_safe     # фінальний аудит 2026-11-09 (D5)
                        w.writerow([csv_safe(x) for x in (c['court_code'], c['court'], c['n'], c['entropy_norm'],
                                                         c['jsd_vs_pooled'], c['duration_median'])])
            else:
                Path(p).write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
            self.notify(f'Збережено: {p}', 'ok')
        except OSError as exc:
            self.notify(f'Не вдалося зберегти: {exc}', 'err')

    # ═════════════════════ НАВЧАННЯ Й ОЦІНЮВАННЯ ═════════════════════
    def draw_eval23(self):
        from jurimetrics_ai.legal23.experiments import LABELS23
        self.heading('Навчання й оцінювання',
                     'Розмітка пар «рішення-запит — кандидат» чотирма мітками і порівняння алгоритмів (BM25, TF-IDF, JM-S, логістична '
                     'регресія) за P@K, Recall@K, MRR, nDCG, MAP з бутстреп-ДІ та стабільністю. Розмітка належить вашому акаунту.')
        r = self._v23_row()
        self.lbl(r, 'ID документа ЄДРСР (запит):', size=9, fg=MUTED).pack(side='left')
        self._e23_q = self._v23_entry(r, '', 14)
        self._e23_q.pack(side='left', padx=4)
        self.btn(r, 'Підібрати кандидатів', self._e23_cands, primary=True).pack(side='left', padx=6)
        self.btn(r, 'Перенести розмітку v22', self._e23_import).pack(side='left', padx=6)
        self.btn(r, 'Оцінити алгоритми', self._e23_eval).pack(side='left', padx=6)
        self._e23_tv = K.tree(self.content, [('doc', 'Кандидат (ID документа)', 150), ('case', 'Справа', 140), ('date', 'Дата', 90),
                                             ('bm25', 'BM25', 70), ('label', 'Мітка', 160)], height=10)
        r2 = self._v23_row()
        self.lbl(r2, 'Мітка для виділеного кандидата:', size=9, fg=MUTED).pack(side='left')
        for key, lbl in LABELS23.items():
            self.btn(r2, lbl, lambda k=key: self._e23_label(k), small=True).pack(side='left', padx=3)
        self._e23_txt = self._txt22(self.content, height=16)

    def _e23_qid(self):
        doc = self._e23_q.get().strip()
        row = self.corpus22.db.rows('SELECT id FROM decisions WHERE doc_id=?', (doc,))
        if not row:
            self.notify('Рішення з таким ID документа немає в базі.', 'warn')
            return None
        return row[0]['id']

    def _e23_cands(self):
        a = self._e23_qid()
        if a is None:
            return
        corpus = self.corpus22
        uid = self.user_id

        def job(c):
            from jurimetrics_ai.legal23.experiments import candidates_for
            return candidates_for(corpus, a, k=15, owner_id=uid)

        def done(rows):
            self._e23_a = a
            tv = self._e23_tv
            tv.delete(*tv.get_children())
            self._e23_rows = {}
            for x in rows:
                iid = tv.insert('', 'end', values=(x.get('doc_id'), x.get('cause_num'), x.get('adjudication_date'), x['bm25'], ''))
                self._e23_rows[iid] = x['id']
            if not rows:
                self.notify('Кандидатів немає: потрібні оброблені повні тексти того самого виду судочинства.', 'warn')
        self._j22('Кандидати', job, done, page='eval23', lane='v23eval')

    def _e23_label(self, key):
        from jurimetrics_ai.legal23.experiments import LABELS23, add_label
        sel = self._e23_tv.selection()
        if not sel or not getattr(self, '_e23_a', None):
            self.notify('Виділіть кандидата в таблиці.', 'warn')
            return
        if not self.user_id:
            self.notify('Розмітка зберігається в акаунті — увійдіть.', 'warn')
            return
        for iid in sel:
            add_label(self.corpus22.db, self.user_id, self._e23_a, self._e23_rows[iid], key)
            vals = list(self._e23_tv.item(iid, 'values'))
            vals[-1] = LABELS23[key]
            self._e23_tv.item(iid, values=vals)
        self.notify('Мітку збережено.', 'ok')

    def _e23_import(self):
        from jurimetrics_ai.legal23.experiments import import_v22_pairs
        n = import_v22_pairs(self.corpus22.db, self.user_id or 0)
        self.notify(f'Перенесено пар з розмітки v22: {n}.', 'ok')

    def _e23_eval(self):
        corpus = self.corpus22
        uid = self.user_id or 0

        def job(c):
            from jurimetrics_ai.legal23.experiments import evaluate, report_text
            r = evaluate(corpus, uid)
            return r, report_text(r)

        def done(rt):
            self._write22(self._e23_txt, [('Порівняння алгоритмів\n', 'h'), rt[1] + '\n'])
        self._j22('Оцінювання', job, done, page='eval23', lane='v23eval')

    # ═════════════════════ НАУКОВИЙ ЗВІТ ═════════════════════
    def draw_report23(self):
        self.heading('Науковий звіт', 'Автоматичний звіт за поточною базою: основа даних, нормативна база, аналітика метаданих, '
                     'невизначеність (якщо є тексти), оцінювання алгоритмів, кластери, контрольні тести, методи й обмеження. '
                     'Формати: Markdown, HTML, JSON (у теці профілю reports).')
        r = self._v23_row()
        self._r23_demo = self.tk.BooleanVar(value=False)
        self.btn(r, 'Створити звіт', self._r23_build, primary=True).pack(side='left')
        self.btn(r, 'Відкрити теку звітів', lambda: open_folder(self._r23_dir()) or self.notify(str(self._r23_dir()), 'info')).pack(
            side='left', padx=6)
        self._r23_txt = self._txt22(self.content, height=30)

    def _r23_dir(self):
        p = profile_root() / 'reports'
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _r23_build(self):
        corpus = self.corpus22
        demo = False
        uid = self.user_id or 0

        def job(c):
            from jurimetrics_ai.legal23.report import build
            return build(corpus, owner_id=uid, include_synthetic=demo, out_dir=self._r23_dir())

        def done(r):
            self._md22(self._r23_txt, r['text'].replace('# ', ''), append=False)
            self.notify(f'Звіт збережено: {r["html"]}', 'ok', seconds=10)
        self._j22('Науковий звіт', job, done, page='report23', lane='v23rep')
