"""JuriMetrics V25.1 hotfix — прогін на Windows 11 (JURIMETRICS_V25_1_FULLTEXT.bat).

Режими:
  check-one  — [типовий] ОДИН реальний документ з офіційного doc_url: формат, SHA-256, текст, реквізити ↔ метадані.
               База — лише читання. Без навчання, без масового завантаження.
  audit      — read-only аудит: бази й кеші, походження наявних текстів, старі моделі, доступність джерела.
  full       — аудит → перевірка одного документа → [згода] резервна копія бази (без неї запис ЗАБОРОНЕНО) → запис одного
               документа → [згода на КОЖЕН етап] адаптивний корпус 1 → 10 → 100 → 500 → 1000 → навчання → окрема перевірка
               inference обох моделей.
Звіт (report.json / report.md) зберігається після кожного кроку, а також при винятку, таймауті чи перериванні.
Коди завершення — legal24.realcheck.EXIT (0 лише якщо inference обох моделей підтверджено). Нічого не видаляє.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
os.environ.pop('JM_TEST_FIXTURES', None)

from jurimetrics_ai.legal24 import realcheck as RC  # noqa: E402

TRAIN_TIMEOUT = 6 * 3600


def ask(q: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input(f'\n{q} [y/N] ').strip().lower() in ('y', 'yes', 'т', 'так')
    except EOFError:
        return False


CRITICAL_AUDIT = ('2. Повні тексти в базі та їхнє походження (read-only)', '5. Офлайн-переперевірка старих текстів (без запису)',
                  '6. План корпусу для ОБОХ моделей')


def audit_steps(rep: RC.Report, profile: Path, out: Path, db: Path) -> list[str]:
    """Read-only аудит. Повертає назви КРИТИЧНИХ кроків, що завершилися помилкою (тоді режим audit ≠ «успішна діагностика»)."""
    import v251_fulltext as F
    from jurimetrics_ai.legal24.recovery import offline_reverify
    failed = []

    def fail(name, e):
        rep.step(name, 'fail', error=f'{type(e).__name__}: {e}')
        if name in CRITICAL_AUDIT:
            failed.append(name)
    home = Path(os.environ.get('USERPROFILE') or Path.home())
    extra = [p for p in sorted((home / 'Downloads').glob('JuriMetrics*')) + sorted((home / 'Documents').glob('JuriMetrics*')) if p.is_dir()]
    try:
        sc = F.scan(profile, out, extra)
        rep.step('1. Бази й кеші текстів JuriMetrics', 'ok', databases=len(sc['databases']),
                 text_files=sum(sc['text_like_files'].values()))
    except Exception as e:  # noqa: BLE001
        fail('1. Бази й кеші текстів JuriMetrics', e)
    name = '2. Повні тексти в базі та їхнє походження (read-only)'
    try:
        at = F.audit_texts(db, out, None)
        rep.step(name, 'ok', checked=at['texts_checked'], by_status=at['by_status'],
                 strict_verified=at['strict_provenance_verified_now'], old_corpora=at['old_corpora'])
    except Exception as e:  # noqa: BLE001
        fail(name, e)
    try:
        vf = F.verified_files(profile, db, out)
        rep.step('3. downloads/verified_texts (назві теки не довіряємо)', 'ok', files=vf['files'], summary=vf['summary'])
    except Exception as e:  # noqa: BLE001
        fail('3. downloads/verified_texts (назві теки не довіряємо)', e)
    try:
        inv = RC.models_inventory(profile)
        (out / 'models_inventory.json').write_text(json.dumps(inv, ensure_ascii=False, indent=1), encoding='utf-8')
        rep.step('4. Старі моделі (чи можна підтвердити походження їхніх даних)', 'ok',
                 neural=[(m['model_id'], m.get('n_docs'), m.get('provenance_confirmable')) for m in inv['neural']][-3:],
                 factlaw=[(m['model_id'], m.get('n_docs'), m.get('provenance_confirmable')) for m in inv['factlaw']][-3:])
    except Exception as e:  # noqa: BLE001
        fail('4. Старі моделі (чи можна підтвердити походження їхніх даних)', e)
    name = '5. Офлайн-переперевірка старих текстів (без запису)'
    try:
        orv = offline_reverify(db, out / 'offline')
        rep.step(name, 'ok', **{k: orv[k] for k in ('checked', 'verified_offline', 'needs_refetch', 'requisites_not_confirmed')},
                 outcomes=orv['outcomes'])
    except Exception as e:  # noqa: BLE001
        fail(name, e)
    name = '6. План корпусу для ОБОХ моделей'
    try:
        from jurimetrics_ai.legal24.provenance import where_clause
        dbro = RC.RODB(db)
        w_ids = [r[0] for r in dbro.rows("SELECT DISTINCT d.id FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE "
                                         + where_clause(dbro) + " AND d.justice_kind_code IN ('2','5')")]
        plan = RC.plan_corpus(RC.verified_counts(dbro), RC.availability(dbro), fl_obs=RC.observe_factlaw(dbro, w_ids))
        (out / 'corpus_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        rep.step(name, 'ok', neural_ready=plan['neural_ready_now'], factlaw_ready=plan['factlaw_ready_now'],
                 have_verified=plan['have_verified_total'], factlaw_eligible=plan['factlaw']['eligible_total'],
                 factlaw_yield=f'{plan["factlaw"]["global_yield"]} ({plan["factlaw"]["yield_source"]})',
                 need_total=plan['need_total'], stages=plan['stages'],
                 note='без урахування офлайн-переперевірки (вона ще не записана)')
    except Exception as e:  # noqa: BLE001
        fail(name, e)
    return failed


def check_one_step(rep: RC.Report, db: Path, out: Path, doc_id: str | None) -> dict:
    P = RC.check_one_document(db, out / 'check_one', doc_id=doc_id)
    rep.step('Перевірка ОДНОГО реального документа (без запису)', 'ok' if P['status'] == RC.DIAG_OK else 'fail',
             doc_id=P.get('doc_id'), result=P.get('result'), http={k: (P.get('http') or {}).get(k) for k in
                                                                   ('status', 'content_type', 'bytes', 'sha256', 'format', 'ms')},
             requisites=(P.get('requisites') or {}).get('checks'))
    return P


def train_existing(rep: RC.Report, a, profile: Path, db: Path, out: Path) -> int:
    """Режим «train»: навчання ОБОХ моделей на вже наявних підтверджених текстах — без масового завантаження.
    Резервна копія → переперевірка ВСІХ текстів поточним екстрактором (офлайн; непідтверджені виключаються) → вибіркова
    побайтова звірка з сервером (10 запитів) → готовність кожної моделі → індексація → навчання → незалежна перевірка
    (витік, походження кожного документа маніфесту, мітки) → inference після перезапуску → наскрізна перевірка AI."""
    from jurimetrics_ai.legal22.corpus import LegalCorpus22
    from jurimetrics_ai.legal24.provenance import where_clause
    from jurimetrics_ai.legal24.recovery import offline_reverify
    if not ask('Буде створено резервну копію бази, записано результати переперевірки текстів і навчено моделі. Продовжити?', a.yes):
        rep.finish(RC.DIAG_OK, stop_reason='без згоди користувача')
        return RC.EXIT[RC.DIAG_OK]
    backup = RC.ensure_backup(db, a.backup_dir or (profile / 'backups'))
    rep.step('Резервна копія бази (умова будь-якого запису)', 'ok' if backup['ok'] else 'fail', **backup)
    if not backup['ok']:
        rep.finish(RC.ERROR, stop_reason='запис у базу ЗАБОРОНЕНО: резервну копію не створено — ' + backup['reason'])
        return RC.EXIT[RC.ERROR]
    corpus = LegalCorpus22(profile)
    dbro = RC.RODB(db)
    before = dbro.scalar('SELECT count(DISTINCT d.id) FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE ' + where_clause(dbro))
    orv = offline_reverify(db, out / 'offline', write_db=corpus.db, backup=backup, recheck_all=True)
    dbro = RC.RODB(db)
    after = dbro.scalar('SELECT count(DISTINCT d.id) FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE ' + where_clause(dbro))
    rep.step('Переперевірка ВСІХ текстів поточним екстрактором (офлайн)', 'ok',
             strict_verified_before=before, strict_verified_after=after,
             **{k: orv[k] for k in ('checked', 'verified_offline', 'needs_refetch', 'requisites_not_confirmed', 'seconds')},
             outcomes=orv['outcomes'])
    if a.spot_check and ask(f'Вибірково звірити {a.spot_check} підтверджених документів із сервером побайтово (незалежний контроль)?', a.yes):
        sp = RC.spot_check_offline(corpus, out, backup=backup, n=a.spot_check)
        rep.step('Вибіркова побайтова звірка з сервером', 'ok' if not sp.get('different') else 'fail',
                 **{k: sp.get(k) for k in ('offline_verified', 'identical', 'different', 'failed', 'result')})
    w_ids = [r[0] for r in dbro.rows('SELECT DISTINCT d.id FROM source_documents s JOIN decisions d ON d.id=s.decision_id WHERE '
                                     + where_clause(dbro) + " AND d.justice_kind_code IN ('2','5')")]
    plan = RC.plan_corpus(RC.verified_counts(dbro), RC.availability(dbro), fl_obs=RC.observe_factlaw(dbro, w_ids))
    (out / 'corpus_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    rep.step('Готовність кожної моделі (за підтвердженими текстами)', 'ok',
             neural_ready=plan['neural_ready_now'], neural_classes_ready=plan['neural']['classes_ready_now'],
             neural_docs=plan['neural']['have_total'], factlaw_ready=plan['factlaw_ready_now'],
             factlaw_eligible=plan['factlaw']['eligible_total'], factlaw_articles_ready=plan['factlaw']['articles_ready_now'],
             factlaw_top_articles=plan['factlaw']['by_article_top'])
    ix = RC.index_verified(corpus)
    rep.step('Індексація текстів з підтвердженим походженням', 'ok', **{k: ix.get(k) for k in ('pending_verified', 'seconds')})
    tr_out = out / 'training'
    try:
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'v241_real_run.py'), '--profile', str(profile), '--out',
                            str(tr_out), '--skip-tests'], timeout=TRAIN_TIMEOUT)
        code = r.returncode
    except subprocess.TimeoutExpired:
        rep.step('Навчання + перевірки', 'fail', error=f'таймаут {TRAIN_TIMEOUT // 3600} год')
        rep.finish(RC.ERROR)
        return RC.EXIT[RC.ERROR]
    try:
        tr = json.loads((tr_out / 'report.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        tr = {}
    rep.set(models=tr.get('models') or {}, e2e=tr.get('e2e'), training_checks=tr.get('training_checks'))
    st = tr.get('status') if tr.get('status') in RC.EXIT else RC.ERROR
    rep.step('Навчання + незалежні перевірки + inference після перезапуску + наскрізна перевірка AI', st, returncode=code,
             results=str(tr_out))
    rep.finish(st)
    return RC.to_exit(st)


def run(a) -> int:
    profile = a.profile
    db = profile / 'corpus_v22.sqlite3'
    out = profile / 'v251_run' / time.strftime('%Y%m%d_%H%M%S')
    rep = RC.Report(out, f'JuriMetrics V25.1 — режим «{a.mode}»')
    (profile / 'v251_run' / 'LATEST.txt').write_text(str(out), encoding='utf-8')

    def body() -> int:
        if not db.is_file():
            rep.step('База', 'fail', error=f'немає {db}')
            rep.finish(RC.ERROR)
            return RC.EXIT[RC.ERROR]
        if a.mode == 'check-one':
            P = check_one_step(rep, db, out, a.doc_id)
            rep.finish(P['status'])
            return RC.to_exit(P['status'])
        if a.mode == 'train':
            return train_existing(rep, a, profile, db, out)
        crit_failed = audit_steps(rep, profile, out, db)
        if a.mode == 'audit':
            if crit_failed:
                rep.finish(RC.ERROR, critical_failures=crit_failed)
                return RC.EXIT[RC.ERROR]
            rep.finish(RC.DIAG_OK)
            return RC.EXIT[RC.DIAG_OK]
        if crit_failed:
            rep.finish(RC.ERROR, critical_failures=crit_failed, stop_reason='критичні етапи аудиту завершилися помилкою')
            return RC.EXIT[RC.ERROR]
        # ── full ──
        P = check_one_step(rep, db, out, a.doc_id)
        if P['status'] != RC.DIAG_OK:
            rep.finish(RC.ERROR, stop_reason='реальний документ не підтверджено — запис і навчання не виконуються: '
                                             + str(P.get('result')))
            return RC.EXIT[RC.ERROR]
        if not ask('Далі програма ЗАПИСУЄ в базу (документ, корпус). Спершу буде створено резервну копію бази. Продовжити?', a.yes):
            rep.finish(RC.DIAG_OK, stop_reason='користувач не дав згоди на запис — виконано лише діагностику')
            return RC.EXIT[RC.DIAG_OK]
        backup = RC.ensure_backup(db, a.backup_dir or (profile / 'backups'))
        rep.step('Резервна копія бази (умова будь-якого запису)', 'ok' if backup['ok'] else 'fail', **backup)
        if not backup['ok']:
            rep.finish(RC.ERROR, stop_reason='запис у базу ЗАБОРОНЕНО: резервну копію не створено — ' + backup['reason'])
            return RC.EXIT[RC.ERROR]
        import v251_fulltext as F
        F1 = F.fetch_one(profile, out, backup=backup, doc_id=P.get('doc_id'))
        ok1 = (F1.get('juridata') or {}).get('availability') == 'full_text_verified'
        rep.step('Запис одного документа + JuriData Core', 'ok' if ok1 else 'fail', result=F1.get('result'),
                 juridata=F1.get('juridata'))
        if not ok1:
            rep.finish(RC.ERROR, stop_reason='документ не збережено як підтверджений — подальші етапи не виконуються')
            return RC.EXIT[RC.ERROR]
        from jurimetrics_ai.legal22.corpus import LegalCorpus22
        from jurimetrics_ai.legal22.fetch import access_conditions
        from jurimetrics_ai.legal24.recovery import offline_reverify
        corpus = LegalCorpus22(profile)
        # старі тексти — БЕЗ повторного завантаження, якщо походження можна підтвердити офлайн
        orv = offline_reverify(db, out / 'offline', write_db=corpus.db, backup=backup)
        rep.step('Офлайн-переперевірка старих текстів (запис перевірок)', 'ok',
                 **{k: orv[k] for k in ('checked', 'verified_offline', 'needs_refetch', 'requisites_not_confirmed', 'seconds')})
        if orv['verified_offline'] and ask(f'Вибірково перевірити {min(a.spot_check, orv["verified_offline"])} офлайн-підтверджених '
                                           'документів, порівнявши їх побайтово з сервером (незалежний контроль)?', a.yes):
            sp = RC.spot_check_offline(corpus, out, backup=backup, n=a.spot_check)
            rep.step('Вибіркова побайтова перевірка офлайн-підтверджених', 'ok' if not sp['different'] else 'fail',
                     **{k: sp.get(k) for k in ('identical', 'different', 'failed', 'result')})
        acc = access_conditions()
        rep.step('Умови доступу до сервера повних текстів', 'ok' if acc['ok'] else 'fail',
                 **{k: acc.get(k) for k in ('robots_status', 'robots', 'min_delay_s', 'reason')})
        g = RC.grow_adaptive(corpus, out, backup=backup, access=acc, ask=lambda info: F._ask_tty(info) if not a.yes_stages
                             else True, max_docs=a.max_docs, report=rep)
        fp = g.get('final_plan') or g['initial_plan']
        rep.step('Адаптивний корпус (обидві моделі)', 'ok', totals=g.get('totals'), result=g.get('result'),
                 last_halt=(g['stages'][-1].get('halt') if g.get('stages') else None),
                 plan={'neural_ready': fp['neural_ready_now'], 'factlaw_ready': fp['factlaw_ready_now'],
                       'need_total': fp['need_total'], 'exceeds_max': fp['exceeds_max']})
        ix = RC.index_verified(corpus)
        rep.step('Індексація текстів з підтвердженим походженням', 'ok', **{k: ix.get(k) for k in ('pending_verified', 'seconds')})
        if not ask('Навчити JM-Neural і JM-FactLaw на підтверджених текстах (пороги активації без змін) і перевірити inference?', a.yes):
            rep.finish(RC.INSUFFICIENT if not fp['both_ready_now'] else RC.DIAG_OK,
                       stop_reason='навчання не запускалось (без згоди)')
            return RC.to_exit(rep.data['status'])
        tr_out = out / 'training'
        try:
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'v241_real_run.py'), '--profile', str(profile), '--out',
                                str(tr_out), '--skip-tests'], timeout=TRAIN_TIMEOUT)
            code = r.returncode
        except subprocess.TimeoutExpired:
            rep.step('Навчання + inference', 'fail', error=f'таймаут {TRAIN_TIMEOUT // 3600} год')
            rep.finish(RC.ERROR)
            return RC.EXIT[RC.ERROR]
        try:
            tr = json.loads((tr_out / 'report.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            tr = {}
        models = tr.get('models') or {}
        rep.set(models=models)
        st = tr.get('status') if tr.get('status') in RC.EXIT else RC.ERROR
        rep.step('Навчання + окрема перевірка inference', st, returncode=code, results=str(tr_out))
        rep.finish(st)
        return RC.to_exit(st)

    code = rep.guard(body)
    print('\nПідсумок:', RC.LABELS.get(rep.data.get('status'), rep.data.get('status')), '| код', code)
    print('Звіт:', out / 'report.md')
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='check-one', choices=['check-one', 'audit', 'full', 'train'])
    ap.add_argument('--profile', type=Path, default=Path(os.environ.get('LOCALAPPDATA', '.')) / 'JuriMetricsDesktop')
    ap.add_argument('--doc-id', help='ID документа ЄДРСР (типово — перший придатний запис)')
    ap.add_argument('--backup-dir', type=Path, help='тека для резервної копії бази (типово <профіль>\\backups)')
    ap.add_argument('--max-docs', type=int, default=RC.DEFAULT_MAX_DOCS)
    ap.add_argument('--yes', action='store_true', help='згода на запис і навчання (етапи корпусу — все одно з підтвердженням)')
    ap.add_argument('--yes-stages', action='store_true', help='згода на всі етапи корпусу до --max-docs')
    ap.add_argument('--spot-check', type=int, default=10, help='скільки офлайн-підтверджених документів звірити з сервером')
    return run(ap.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
