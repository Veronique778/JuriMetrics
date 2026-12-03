"""Спільний шар доступу до судових рішень для всіх розділів настільної програми (v20.2, BUG-01).

Раніше класичний пошук читав ``native_records.sqlite3`` (+ базу Django), а AI — окремий корпус
``autonomous_ai.sqlite3``: рішення, імпортовані в AI, «не існували» для класичного пошуку, статистики й
порівняння. Тепер основним індексованим корпусом є ``autonomous_ai.sqlite3``; старі джерела під'єднано
через ідемпотентну синхронізацію (копія за ``legacy_uid``; незмінені не дублюються, відредаговані оновлюються,
видалені ручні записи прибираються).

v20.3 (безпечна міграція): кожна синхронізація, що змінює дані, і перебудова профілів після оновлення виконуються
лише всередині ``MigrationGuard`` — після перевірки цілісності та ПІДТВЕРДЖЕНОЇ резервної копії; немає копії —
немає міграції. Записи пишуться пакетами з SAVEPOINT; журнал — ``migrations.jsonl`` і ``ae_migrations``.
Зміна одного ручного запису — звичайна дрібна операція (``upsert_legacy``), не міграція.

Старі файли та таблиці НЕ змінюються і НЕ видаляються (користувачі, діалоги, розмітка, моделі лишаються на місці).
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

from .native_store import Record, safe_url

APP_VERSION = '21.0'

VER_FROM_AE = {'source_checked': 'source-checked', 'expert_verified': 'verified', 'source_linked': 'source-linked',
               'unverified': 'unverified', 'demo': 'DEMO'}
MANUAL_PREFIX = f'local:{hashlib.sha256(b"manual").hexdigest()[:12]}:'


@dataclass
class SyncResult:
    ran: bool
    summary: str = ''
    details: list | None = None
    backups: list | None = None
    error: str = ''


class SharedCorpus:
    """Обгортка над Store (старі дані) і AutonomousLegalAI (основний корпус) з єдиним SearchService."""

    def __init__(self, store, engine):
        self.store = store
        self.engine = engine
        self._lock = threading.Lock()

    @property
    def service(self):
        return self.engine.search_service

    # --- синхронізація старої бази ---------------------------------------------------------------
    def legacy_count(self) -> int:
        try:
            return len(self.store.legacy_records_for_sync())
        except Exception:  # noqa: BLE001
            return 0

    def needs_sync(self) -> bool:
        try:
            fp = self.store.legacy_fingerprint()
        except Exception:  # noqa: BLE001
            return False
        return fp != self.engine.storage.get_meta('legacy_sync_fp', '')

    def pending_legacy(self) -> int:
        """Скільки старих записів ще не потрапили до спільного корпусу (нові або змінені)."""
        if not self.needs_sync():
            return 0
        try:
            plan = self.plan()
        except Exception:  # noqa: BLE001
            return 0
        return plan['new'] + plan['changed']

    def _legacy(self) -> list[Record]:
        return [r for r in self.store.legacy_records_for_sync() if r.kind != 'DEMO']

    def plan(self) -> dict:
        return self.engine.importer(0).legacy_plan(self._legacy(), remove_missing_prefix=MANUAL_PREFIX)

    def sync(self, progress=None, *, force: bool = False) -> SyncResult:
        """Повна синхронізація старої бази — МІГРАЦІЯ: лише з підтвердженою резервною копією (``MigrationGuard``)."""
        from jurimetrics_ai.autonomous_engine.migration import MigrationGuard
        with self._lock:
            fp = self.store.legacy_fingerprint()
            st = self.engine.storage
            if not force and fp == st.get_meta('legacy_sync_fp', ''):
                return SyncResult(False, 'Стара база вже синхронізована.')
            legacy = self._legacy()
            plan = self.engine.importer(0).legacy_plan(legacy, remove_missing_prefix=MANUAL_PREFIX)
            if not (plan['new'] or plan['changed'] or plan['removed']):
                st.set_meta('legacy_sync_fp', fp)
                return SyncResult(False, f'Змін у старій базі немає. Без змін: {plan["unchanged"]}.')
            with MigrationGuard(st, kind='legacy_sync', app_version=APP_VERSION, details={'plan': plan},
                                backup_paths=[(st.path, True), (self.store.local_db, False)]) as guard:
                rep = self.engine.importer(0).sync_legacy(legacy, progress=progress, remove_missing_prefix=MANUAL_PREFIX,
                                                          chunk_size=200)
                guard.details['report'] = rep.as_dict()
            st.set_meta('legacy_sync_fp', fp)
            self.service.invalidate()
            if rep.added + rep.updated >= 50:
                try:
                    self.engine.maybe_train_semantic(progress=progress)
                except Exception:  # noqa: BLE001 — семантика необов'язкова
                    pass
            details = rep.details_uk() + [f'⚠ {w}' for w in guard.warnings]
            return SyncResult(True, rep.summary_uk(), details, list(guard.backups))

    def upsert_legacy(self, uids: list[str]) -> SyncResult:
        """Дрібна зміна (додано / відредаговано / видалено ручний запис): лише ці записи, без повної міграції."""
        with self._lock:
            st = self.engine.storage
            fp_before_ok = self.store.legacy_fingerprint
            wanted = set(uids)
            legacy = [r for r in self._legacy() if r.uid in wanted]
            imp = self.engine.importer(0)
            rep = imp.import_records((imp.legacy_payload(r) for r in legacy), source='ручний запис (стара база)', kind='legacy',
                                     source_kind='legacy', legacy=True)
            present = {r.uid for r in legacy}
            for uid in wanted - present:
                row = st.read().execute('SELECT id FROM ae_cases WHERE legacy_uid=?', (uid,)).fetchone()
                if row:
                    st.delete_case(row[0])
                    rep.removed += 1
            plan = self.plan()
            if not (plan['new'] or plan['changed'] or plan['removed']):
                st.set_meta('legacy_sync_fp', fp_before_ok())
            self.service.invalidate()
            return SyncResult(True, rep.summary_uk())

    def upgrade(self, progress=None) -> list[str]:
        """Оновлення профілю після встановлення нової версії: синхронізація старої бази + перебудова застарілих
        профілів. Обидва кроки — під ``MigrationGuard`` (перевірена копія; інакше нічого не змінюється)."""
        from jurimetrics_ai.autonomous_engine.migration import MigrationGuard
        msgs = []
        if self.needs_sync():
            if not self.legacy_count():
                self.engine.storage.set_meta('legacy_sync_fp', self.store.legacy_fingerprint())
            else:
                r = self.sync(progress=progress)
                if r.ran:
                    msgs.append('Стару базу синхронізовано зі спільним корпусом: ' + r.summary)
        outdated = self.service.index_health()['outdated_profile']
        if outdated:
            st = self.engine.storage
            with MigrationGuard(st, kind='profile_reindex', app_version=APP_VERSION, details={'outdated': outdated}) as guard:
                n = self.engine.indexer.reindex_all(progress=progress, only_outdated=True)
                guard.details['reindexed'] = n
            self.service.invalidate()
            msgs.append(f'Оновлено аналіз і індекс для {n} рішень (нова версія розбору; резервна копія: '
                        f'{guard.backups[0] if guard.backups else "—"}).')
        return msgs

    # --- записи у форматі старого інтерфейсу ------------------------------------------------------
    def to_record(self, row: dict, profile=None, *, demo: bool = False) -> Record:
        from jurimetrics_ai.autonomous_engine.outcomes import OUTCOME_LABELS
        prof = profile if profile is not None else row.get('profile')
        group = (prof.outcome_obj.stat_group if prof is not None else row.get('outcome_group')) or 'unknown'
        facts = (prof.fact_text if prof is not None else '') or ''
        return Record(
            uid=row.get('legacy_uid') or f'ae:{row.get("id")}', case_number=row.get('case_number') or '',
            article=row.get('primary_article') or '', part=row.get('primary_part') or '', circumstances=facts[:12000],
            outcome=OUTCOME_LABELS.get(group, '') if group != 'unknown' else '', date=row.get('decision_date') or '',
            court=row.get('court') or '', url=safe_url(row.get('source_url') or ''),
            verification=VER_FROM_AE.get(row.get('verification') or 'unverified', 'unverified'),
            kind='DEMO' if demo or row.get('is_demo') else 'ai', case_id=int(row.get('id') or 0),
            code=row.get('primary_code') or '', outcome_group=group, instance=row.get('instance') or '',
            doc_id=row.get('doc_id') or '', text_len=int(row.get('text_len') or 0), outcome_raw=row.get('outcome_field') or '')

    def records(self, filters=None, *, demo: bool = False, ids=None, limit: int = 0) -> list[Record]:
        recs = self.service.cohort(filters, demo=demo, ids=ids)
        if limit:
            recs = recs[:limit]
        return [self.to_record(r, p, demo=demo) for r, p in recs]

    def record_by_uid(self, uid: str, *, demo: bool = False) -> Record | None:
        if uid.startswith('ae:') and uid[3:].isdigit():
            got = self.records(ids=[int(uid[3:])], demo=demo)
            return got[0] if got else None
        row = self.engine.storage.read().execute('SELECT id FROM ae_cases WHERE legacy_uid=?', (uid,)).fetchone()
        if row:
            got = self.records(ids=[row[0]])
            return got[0] if got else None
        return None

    def summary(self) -> dict:
        st = self.engine.storage.summary()
        st['health'] = self.service.index_health()
        return st
