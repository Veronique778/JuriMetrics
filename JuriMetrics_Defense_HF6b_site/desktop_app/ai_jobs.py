"""Фонові задачі інтерфейсу (v20.3): постійні робочі потоки («смуги») з детермінованим завершенням.

Причина виправлення (етап 1.1). У v20.2 кожен пошук запускав НОВИЙ потік і нове з'єднання SQLite, а
готовий результат потрапляв у чергу лише після завершення потоку. Тест чекав лише «зайнятості AI» й порожньої
черги, тож міг завершити очікування ДО того, як фоновий пошук поклав результат, — і бачив попередній стан
(0 замість 10). Нічого не вказувало, що пошук ще триває.

Тепер:
  * кожна смуга має один постійний потік (і, відповідно, одне довготривале з'єднання SQLite цього потоку);
  * кожен запит має порядковий номер; у смузі з політикою ``latest`` застарілі запити з черги відкидаються,
    а результат застарілого запиту не відображається — старий запит не може перезаписати новий;
  * стан «зайнято» спостережуваний: ``busy(lane)`` істинне, доки результат ОСТАННЬОГО запиту не відображено;
  * ``wait_idle()`` чекає саме на це (через умовну змінну), без довільних пауз;
  * прогрес із робочого потоку передається через чергу — робочі потоки ніколи не звертаються до Tk напряму.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field


@dataclass
class _Request:
    seq: int
    fn: object
    on_done: object
    on_error: object
    label: str = ''
    owner: str = ''


@dataclass
class _Lane:
    name: str
    policy: str                      # 'latest' | 'serial'
    q: queue.Queue = field(default_factory=queue.Queue)
    thread: threading.Thread | None = None
    submitted: int = 0               # останній виданий номер
    finished: int = 0                # кількість завершених (у робочому потоці)
    dispatched: int = 0              # кількість відображених/відкинутих у головному потоці
    latest: int = 0                  # номер останнього запиту (для політики latest)
    running: _Request | None = None
    label: str = ''
    dropped: int = 0


import weakref

_ALL_RUNNERS: 'weakref.WeakSet' = weakref.WeakSet()   # v20.5: для гарантованої зупинки потоків (вихід, тести)


class JobRunner:
    def __init__(self, life, *, poll_ms: int = 30, on_state=None, on_progress=None):
        _ALL_RUNNERS.add(self)
        self.life = life
        self.poll_ms = poll_ms
        self.on_state = on_state          # (busy: bool, label: str) — для індикатора в рядку стану
        self.on_progress = on_progress    # (lane, message) — у головному потоці
        self._lanes: dict[str, _Lane] = {}
        self._results: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._seq = 0
        self._poll_aid = None
        self._was_busy = False
        self.errors: list[tuple[str, str]] = []

    # ── смуги ──
    def lane(self, name: str, policy: str = 'serial') -> _Lane:
        with self._lock:
            ln = self._lanes.get(name)
            if ln is None:
                ln = _Lane(name, policy)
                ln.thread = threading.Thread(target=self._worker, args=(ln,), name=f'jm-{name}', daemon=True)
                self._lanes[name] = ln
                ln.thread.start()
            return ln

    def submit(self, lane: str, fn, on_done=None, on_error=None, *, label: str = '', policy: str | None = None,
               owner: str = '') -> int:
        if self.life.closing or self._stop.is_set():
            return 0
        ln = self.lane(lane, policy or ('latest' if lane == 'search' else 'serial'))
        with self._lock:
            self._seq += 1
            seq = self._seq
            ln.submitted += 1
            ln.latest = seq
            ln.label = label
        ln.q.put(_Request(seq, fn, on_done, on_error, label, owner))
        self._ensure_poll()
        self._notify_state()
        return seq

    def busy(self, lane: str | None = None) -> bool:
        with self._lock:
            if lane:
                ln = self._lanes.get(lane)
                return ln is not None and ln.dispatched < ln.submitted
            return any(ln.dispatched < ln.submitted for ln in self._lanes.values())

    def inflight(self) -> dict:
        with self._lock:
            return {n: {'submitted': ln.submitted, 'finished': ln.finished, 'dispatched': ln.dispatched,
                        'running': ln.running.label if ln.running else '', 'dropped': ln.dropped}
                    for n, ln in self._lanes.items()}

    def is_latest(self, lane: str, seq: int) -> bool:
        with self._lock:
            ln = self._lanes.get(lane)
            return bool(ln) and ln.latest == seq

    def label(self) -> str:
        with self._lock:
            for ln in self._lanes.values():
                if ln.dispatched < ln.submitted:
                    return (ln.running.label if ln.running else ln.label) or ln.name
        return ''

    def progress(self, lane: str, message: str) -> None:
        """Викликається з робочого потоку: повідомлення буде показано в головному потоці."""
        self._results.put(('progress', lane, 0, message, None, None))

    def progress_cb(self, lane: str):
        return lambda msg: self.progress(lane, str(msg))

    # ── робочий потік ──
    def _worker(self, ln: _Lane) -> None:
        while not self._stop.is_set():
            try:
                req = ln.q.get(timeout=0.25)
            except queue.Empty:
                continue
            if req is None:
                break
            if ln.policy == 'latest':
                # лишаємо тільки найновіший запит; решту позначаємо як відкинуті
                newer = []
                while True:
                    try:
                        nxt = ln.q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop.set()
                        break
                    newer.append(nxt)
                if newer:
                    for old in [req] + newer[:-1]:
                        # сам запит передається в головний потік і звільняється там (замикання можуть тримати об'єкти Tk)
                        self._results.put(('dropped', ln.name, old.seq, old, None, None))
                    req = newer[-1]
                    newer = old = None
            with self._lock:
                ln.running = req
            try:
                res = req.fn()
                item = ('ok', ln.name, req.seq, (res, req), req.on_done, req.on_error)
            except Exception as exc:  # noqa: BLE001
                item = ('err', ln.name, req.seq, ((exc, traceback.format_exc()), req), req.on_done, req.on_error)
            with self._lock:
                ln.running = None
                ln.finished += 1
            self._results.put(item)
            # Жодних посилань на запит/результат у робочому потоці: остаточне звільнення відбувається в головному
            # потоці (інакше Variable.__del__ / знищення віджетів Tk могли б викликатися не з того потоку).
            req = item = res = None
            with self._cond:
                self._cond.notify_all()

    # ── головний потік ──
    def _ensure_poll(self) -> None:
        if self._poll_aid is None and not self.life.closing:
            self._poll_aid = self.life.after(self.poll_ms, self._poll, owner='jobs')

    def _poll(self) -> None:
        self._poll_aid = None
        self.dispatch()
        if self.busy() and not self.life.closing:
            self._ensure_poll()

    def dispatch(self, max_items: int = 50) -> int:
        n = 0
        while n < max_items:
            try:
                kind, lane, seq, payload, on_done, on_error = self._results.get_nowait()
            except queue.Empty:
                break
            n += 1
            if kind == 'progress':
                if self.on_progress and not self.life.closing:
                    try:
                        self.on_progress(lane, payload)
                    except Exception:  # noqa: BLE001
                        pass
                continue
            ln = self._lanes.get(lane)
            with self._lock:
                stale = ln is not None and ln.policy == 'latest' and seq != ln.latest
                if ln is not None:
                    ln.dispatched += 1
                    if kind == 'dropped' or stale:
                        ln.dropped += 1
            if kind == 'dropped' or stale or self.life.closing:
                continue
            try:
                if kind == 'ok':
                    if on_done:
                        on_done(payload[0])
                else:
                    exc, tb = payload[0]
                    self.errors.append((str(exc), tb))
                    del self.errors[:-20]
                    if on_error:
                        on_error(exc, tb)
            except Exception:  # noqa: BLE001 — помилка відображення не повинна зупиняти диспетчер
                self.errors.append(('UI', traceback.format_exc()))
        self._notify_state()
        with self._cond:
            self._cond.notify_all()
        return n

    def dispatch_discard(self) -> int:
        """Після закриття: звільнити в головному потоці все, що встигли покласти робочі потоки (без колбеків)."""
        n = 0
        while True:
            try:
                self._results.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def _notify_state(self) -> None:
        b = self.busy()
        if self.on_state and not self.life.closing:
            try:
                self.on_state(b, self.label())
            except Exception:  # noqa: BLE001
                pass
        self._was_busy = b

    def wait_idle(self, root, timeout: float = 30.0, lane: str | None = None) -> bool:
        """Для тестів і завершення: обробляти події Tk, доки всі (або вказана) смуги не стануть вільними.
        Очікування — на умовній змінній, яку сигналізує робочий потік; довільних пауз немає."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                root.update()
            except Exception:  # noqa: BLE001
                return not self.busy(lane)
            self.dispatch()
            if not self.busy(lane):
                try:
                    root.update_idletasks()
                except Exception:  # noqa: BLE001
                    pass
                return True
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            with self._cond:
                self._cond.wait(timeout=min(0.05, left))

    def shutdown(self, join_timeout: float = 2.0) -> None:
        self._stop.set()
        lanes = list(self._lanes.values())
        for ln in lanes:
            ln.q.put(None)
        t_end = time.monotonic() + join_timeout
        for ln in lanes:
            if ln.thread is not None and ln.thread.is_alive():
                ln.thread.join(timeout=max(0.0, t_end - time.monotonic()))


__all__ = ['JobRunner']
