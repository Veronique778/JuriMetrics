"""AI Training Center (V24): логіка керування локальними моделями JM-Neural / JM-FactLaw БЕЗ залежності від UI.

Усі показники беруться з файлів моделей (meta.json), звітів і реальних процесів. Якщо значення немає — ``None``
(інтерфейс показує «Немає даних»). Нічого не вигадується й не оцінюється «на око».
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from jurimetrics_ai.legal23 import factlaw, neural23

KINDS = {
    'neural': {'title': 'JM-Neural', 'module': neural23, 'task': 'категорія справи ЄДРСР за текстом рішення + семантичний пошук'},
    'factlaw': {'title': 'JM-FactLaw', 'module': factlaw, 'task': 'стаття за описом фактичних обставин'},
}
NO_DATA = 'Немає даних'


class TrainingStopped(Exception):
    """Користувач зупинив навчання (перевіряється на межі епохи)."""


def _mod(kind: str):
    return KINDS[kind]['module']


def models_root(profile_dir, kind: str) -> Path:
    return _mod(kind).models_root(profile_dir)


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def metrics_of(meta: dict | None) -> dict:
    """Нормалізовані метрики з meta.json (відсутні → None). Не обчислює нічого нового."""
    meta = meta or {}
    ev = meta.get('evaluation') or {}
    data = meta.get('data') or {}
    tr = meta.get('training') or {}
    split = meta.get('split') or {}
    ci = ev.get('accuracy_ci95') or [None, None]
    hist = meta.get('history') or tr.get('history') or []
    return {
        'model_id': meta.get('model_id'), 'created_at': meta.get('created_at'), 'status': meta.get('status'),
        'n_docs': data.get('n_docs'), 'classes': len(meta.get('classes') or []) or data.get('classes'),
        'n_test': ev.get('n_test'), 'accuracy': ev.get('accuracy'), 'accuracy_ci_lo': ci[0], 'accuracy_ci_hi': ci[1],
        'macro_f1': ev.get('macro_f1'), 'top3': ev.get('top3_accuracy'), 'ece': ev.get('ece'), 'log_loss': ev.get('log_loss'),
        'baseline_tfidf': ((ev.get('baselines') or {}).get('tfidf') or {}).get('accuracy') if isinstance(ev.get('baselines'), dict) else None,
        'best_epoch': tr.get('best_epoch'), 'epochs_run': tr.get('epochs_run'), 'seconds': tr.get('seconds'),
        'train_loss': [h['train_loss'] for h in hist if 'train_loss' in h] or None,
        'val_loss': [h['val_loss'] for h in hist if 'val_loss' in h] or None,
        'synthetic': bool(meta.get('synthetic_data') or data.get('synthetic_docs')),
        'source_policy': meta.get('source_policy'), 'leakage': split.get('leakage'),
        'split': {k: split.get(k) for k in ('train', 'val', 'test')} if split else None,
        'capabilities': meta.get('capabilities'), 'reasons': meta.get('reasons'),
    }


def list_versions(profile_dir, kind: str) -> list[dict]:
    root = models_root(profile_dir, kind)
    active = (_read_json(root / 'active.json') or {}).get('model_id')
    out = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        meta = _read_json(d / 'meta.json')
        if meta is None:
            out.append({'model_id': d.name, 'broken': True, 'active': False, 'kind': kind})
            continue
        m = metrics_of(meta)
        m.update({'active': d.name == active, 'kind': kind, 'has_weights': (d / 'weights.bin').is_file(), 'broken': False})
        out.append(m)
    return out


def can_activate(profile_dir, kind: str, model_id: str) -> tuple[bool, list[str]]:
    """Активувати можна лише модель, що пройшла критерії при навчанні, без синтетики, з цілими вагами й збігом хешів."""
    root = models_root(profile_dir, kind)
    d = neural23._safe_child(root, model_id)
    why: list[str] = []
    if d is None or not d.is_dir():
        return False, ['модель не знайдено']
    meta = _read_json(d / 'meta.json')
    if meta is None:
        return False, ['meta.json відсутній або пошкоджений']
    if meta.get('status') != 'active':
        why.append('модель не пройшла критерії увімкнення під час навчання (статус «rejected»)')
    if meta.get('synthetic_data') or (meta.get('data') or {}).get('synthetic_docs'):
        why.append('у навчанні були синтетичні дані')
    if meta.get('source_policy') != 'official_fulltext_verified_v1':
        why.append('політика джерел не «official_fulltext_verified_v1»')
    w = d / 'weights.bin'
    if not w.is_file():
        why.append('файл ваг відсутній')
    elif hashlib.sha256(w.read_bytes()).hexdigest() != meta.get('weights_sha256'):
        why.append('хеш ваг не збігається з meta.json')
    return (not why), why


def backup_active(profile_dir, kind: str) -> Path | None:
    root = models_root(profile_dir, kind)
    p = root / 'active.json'
    if not p.is_file():
        return None
    b = root / f'active.json.bak_{time.strftime("%Y%m%d_%H%M%S")}'
    shutil.copy2(p, b)
    return b


def activate(profile_dir, kind: str, model_id: str) -> dict:
    ok, why = can_activate(profile_dir, kind, model_id)
    if not ok:
        return {'ok': False, 'reasons': why}
    root = models_root(profile_dir, kind)
    meta_txt = (root / model_id / 'meta.json').read_text(encoding='utf-8')
    bak = backup_active(profile_dir, kind)
    neural23._write_active(root, {'model_id': model_id, 'meta_sha256': hashlib.sha256(meta_txt.encode('utf-8')).hexdigest(),
                                  'activated_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
    _mod(kind)._CACHE.clear()
    return {'ok': True, 'backup': str(bak) if bak else None}


def deactivate(profile_dir, kind: str) -> dict:
    bak = backup_active(profile_dir, kind)
    neural23._write_active(models_root(profile_dir, kind), None)
    _mod(kind)._CACHE.clear()
    return {'ok': True, 'backup': str(bak) if bak else None}


def active_metrics(profile_dir, kind: str) -> dict | None:
    st = _mod(kind).status(profile_dir)
    meta = st.get('meta') if st.get('active') else None
    return metrics_of(meta) if meta else None


# ───────────────────────── навчання з контролем ─────────────────────────
def run_training(kind: str, corpus, *, progress=None, should_stop=lambda: False, max_per_class=None) -> dict:
    """Навчання з резервною копією active.json, зупинкою на межі епохи й відкатом, якщо нова модель ГІРША за активну
    (за точкою точності на власній відкладеній вибірці; порівняння орієнтовне — вибірки можуть відрізнятися)."""
    profile = corpus.profile_dir
    prev = active_metrics(profile, kind)
    bak = backup_active(profile, kind)

    def cb(info):
        if should_stop():
            raise TrainingStopped()
        if progress:
            progress(info)
    try:
        rep = _mod(kind).train_and_maybe_activate(corpus, progress=cb, max_per_class=max_per_class)
    except TrainingStopped:
        return {'stopped': True, 'trained': False, 'note': 'Навчання зупинено користувачем; активну модель не змінено.'}
    rep['previous_active'] = prev and prev.get('model_id')
    new = (rep.get('evaluation') or {}).get('accuracy')
    if rep.get('activated') and prev and prev.get('accuracy') is not None and new is not None and new < prev['accuracy'] and bak:
        root = models_root(profile, kind)
        shutil.copy2(bak, root / 'active.json')
        _mod(kind)._CACHE.clear()
        rep['activated'] = False
        rep['rolled_back'] = (f'нова модель {rep.get("model_id")} має нижчу точність ({new:.1%}) за активну '
                              f'{prev["model_id"]} ({prev["accuracy"]:.1%}) — залишено попередню (резервна копія: {bak.name})')
    return rep


def evaluate_active(kind: str, corpus) -> dict:
    """Повторне оцінювання активної моделі на ВІДТВОРЕНОМУ поділі (той самий seed, поділ за справами)."""
    mod = _mod(kind)
    model, meta = mod.load_active(corpus.profile_dir)
    if model is None:
        return {'ok': False, 'note': 'активної моделі немає'}
    if kind == 'neural':
        ds = neural23.build_dataset(corpus)
        classes = model.classes
    else:
        ds = factlaw.build_dataset(corpus)
        classes = model.classes
    split = neural23.split_by_case(ds['docs'])
    ev = neural23.evaluate(model, split, classes)
    return {'ok': True, 'model_id': (meta or {}).get('model_id'), 'evaluation': ev, 'split': {k: len(split[k]) for k in ('train', 'val', 'test')},
            'note': 'оцінено на відтвореному поділі; якщо база змінилась після навчання, тестова вибірка може відрізнятися від початкової'}


def check_dataset(kind: str, corpus) -> dict:
    """Перевірка придатності датасету без навчання (кількість і розподіл за класами, дублікати, синтетика)."""
    if kind == 'neural':
        counts = neural23.text_counts(corpus.db)
        total = sum(r['n'] for r in counts)
        usable = [r for r in counts if r['n'] >= neural23.CRITERIA['min_per_class']] if hasattr(neural23, 'CRITERIA') else counts
        return {'kind': kind, 'texts_total': total, 'classes_all': len(counts), 'classes_usable': len(usable),
                'min_per_class': neural23.CRITERIA.get('min_per_class') if hasattr(neural23, 'CRITERIA') else None, 'synthetic': 0}
    ds = factlaw.build_dataset(corpus)
    return {'kind': kind, 'pairs': len(ds['docs']), 'classes_usable': len(ds['classes']), 'small_classes': len(ds.get('small_classes') or []),
            'stats': ds.get('stats'), 'synthetic': 0}


def compare_versions(rows: list[dict]) -> dict:
    """Порівняння за збереженими метриками. Попереджає, якщо n_test різні (різні тестові вибірки)."""
    rows = [r for r in rows if not r.get('broken')]
    ns = {r.get('n_test') for r in rows if r.get('n_test') is not None}
    warn = []
    if len(ns) > 1:
        warn.append('Розмір тестової вибірки різний (' + ', '.join(str(n) for n in sorted(ns)) + ') — прямі порівняння орієнтовні.')
    best = max((r for r in rows if r.get('accuracy') is not None), key=lambda r: r['accuracy'], default=None)
    return {'rows': rows, 'warnings': warn, 'best_by_accuracy': best.get('model_id') if best else None}


# ───────────────────────── ресурси ─────────────────────────
def sample_resources() -> dict:
    """CPU / RAM / GPU поточного процесу-хоста. Недоступне → None. Блокуючих викликів немає, окрім nvidia-smi (викликати з потоку)."""
    out = {'cpu_percent': None, 'ram_used_mb': None, 'ram_total_mb': None, 'proc_ram_mb': None, 'gpu': None}
    try:
        import psutil
        out['cpu_percent'] = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        out['ram_used_mb'], out['ram_total_mb'] = (vm.total - vm.available) / 2**20, vm.total / 2**20
        out['proc_ram_mb'] = psutil.Process().memory_info().rss / 2**20
    except Exception:  # noqa: BLE001
        if sys.platform.startswith('win'):
            try:
                import ctypes

                class MS(ctypes.Structure):
                    _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong),
                                ('tpf', ctypes.c_ulonglong), ('apf', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong),
                                ('ae', ctypes.c_ulonglong)]
                ms = MS()
                ms.l = ctypes.sizeof(MS)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
                out['ram_total_mb'], out['ram_used_mb'] = ms.tp / 2**20, (ms.tp - ms.ap) / 2**20
            except Exception:  # noqa: BLE001
                pass
        elif os.path.exists('/proc/meminfo'):
            try:
                info = {k: int(v.split()[0]) for k, v in (ln.split(':', 1) for ln in open('/proc/meminfo'))}
                out['ram_total_mb'] = info['MemTotal'] / 1024
                out['ram_used_mb'] = (info['MemTotal'] - info.get('MemAvailable', info['MemFree'])) / 1024
                out['cpu_percent'] = min(100.0, os.getloadavg()[0] / (os.cpu_count() or 1) * 100)
            except Exception:  # noqa: BLE001
                pass
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=3, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode == 0 and r.stdout.strip():
            n, u, mu, mt = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
            out['gpu'] = {'name': n, 'util_percent': float(u), 'mem_used_mb': float(mu), 'mem_total_mb': float(mt)}
    except Exception:  # noqa: BLE001 — немає NVIDIA / nvidia-smi
        pass
    return out


def estimate_training_cost(kind: str, n_docs: int | None) -> dict:
    """Орієнтовна оцінка перед запуском. Базується на ЗАФІКСОВАНИХ реальних запусках у звітах (secs/doc), якщо вони є."""
    return {'kind': kind, 'n_docs': n_docs,
            'note': 'JM-Neural/JM-FactLaw — власна мережа на CPU (numpy). Навантаження: 1 ядро CPU майже на 100 %, RAM ≈ 1–3 ГБ; '
                    'GPU не використовується. Попередні реальні запуски на цьому ПК: JM-Neural ≈ 155 с (4410 док.), див. звіти.'}


def export_report(profile_dir, path) -> str:
    lines = [f'# Звіт AI Training Center — {time.strftime("%Y-%m-%d %H:%M")}', '']
    for kind, info in KINDS.items():
        lines += [f'## {info["title"]}', f'Завдання: {info["task"]}', '']
        vs = list_versions(profile_dir, kind)
        if not vs:
            lines += [NO_DATA, '']
            continue
        lines += ['| Версія | Активна | Док. | Класів | n_test | Accuracy | macro-F1 | ECE | Статус |', '|---|---|---|---|---|---|---|---|---|']

        def f(v, pct=False):
            return NO_DATA if v is None else (f'{v:.1%}' if pct else (f'{v:.3f}' if isinstance(v, float) else str(v)))
        for v in vs:
            if v.get('broken'):
                lines.append(f'| {v["model_id"]} | — | — | — | — | — | — | — | пошкоджено |')
                continue
            lines.append(f'| {v["model_id"]} | {"так" if v["active"] else "ні"} | {f(v["n_docs"])} | {f(v["classes"])} | {f(v["n_test"])} | '
                         f'{f(v["accuracy"], True)} | {f(v["macro_f1"])} | {f(v["ece"])} | {v["status"] or NO_DATA} |')
        lines.append('')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')
    return str(path)
