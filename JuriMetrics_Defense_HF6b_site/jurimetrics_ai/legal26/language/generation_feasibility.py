"""V26.3 · Чи доцільна ВЛАСНА генеративна модель відповіді (авторегресивна або encoder-decoder)?

Оцінка з ФАКТИЧНИХ величин цього корпусу й цього комп'ютера (tokens_meta.json, resources.json / вимірювання швидкості),
а не з припущень. Формули (стандартні, наводяться з джерелами у звіті):
  • обчислення навчання ≈ 6 · N · T FLOP (N — параметри без вкладень, T — токени навчання) — Kaplan et al. 2020;
  • обчислювально-оптимальне співвідношення ≈ 20 токенів на параметр — Hoffmann et al. 2022 («Chinchilla»);
  • пам'ять навчання з Adam (fp32) ≈ 16 байт на параметр (ваги, градієнт, два моменти) + активації.
Окремо — головне обмеження не обчислювальне: для навчання ВІДПОВІДАТИ на запитання потрібні реальні пари «запит →
обґрунтована відповідь». Їх немає; генерувати їх ШІ заборонено (і правильно). Модель, навчена лише продовжувати тексти
рішень, генеруватиме правдоподібний «судовий» текст без гарантії відповідності фактам — для юридичної відповіді це
неприйнятно. Тому відповідь у JuriMetrics формується доказово (legal26.evidence_answer), а генеративна модель лишається
дослідницьким експериментом (перплексія на відкладених текстах), який НЕ використовується для відповідей.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def estimate(tokens_train: int, *, tokens_per_s_measured: float | None, cpu_threads: int | None, ram_total_mb: float | None,
             hours_available: float = 6.0) -> dict:
    T = int(tokens_train)
    opt_params = T / 20.0
    rows = []
    for name, d, layers, ff in (('tiny', 128, 2, 512), ('small', 192, 4, 768), ('medium', 256, 6, 1024), ('large', 512, 8, 2048)):
        n_nonemb = layers * (4 * d * d + 2 * d * ff)          # увага (Q, K, V, O) + FFN, без LayerNorm / зсувів
        flops = 6 * n_nonemb * T
        mem_gb = (n_nonemb + 16000 * d) * 16 / 1e9
        rows.append({'name': name, 'd': d, 'layers': layers, 'params_non_embedding': n_nonemb,
                     'tokens_per_param': round(T / n_nonemb, 1), 'chinchilla_ok': T / n_nonemb >= 20,
                     'train_flops_one_epoch': float(f'{flops:.3g}'), 'adam_state_gb': round(mem_gb, 3)})
    rate = tokens_per_s_measured
    if rate:
        for r in rows:
            # швидкість виміряна для моделі «s» (d=192, 4 шари); для інших — пропорційно числу параметрів без вкладень
            scale = r['params_non_embedding'] / (4 * (4 * 192 * 192 + 2 * 192 * 768))
            r['hours_per_epoch_this_pc'] = round(T / (rate / scale) / 3600, 2)
            r['epochs_in_budget'] = round(hours_available / max(r['hours_per_epoch_this_pc'], 1e-9), 2)
    return {
        'corpus_tokens_train': T, 'compute_optimal_params_non_embedding': int(opt_params),
        'measured_tokens_per_s_size_s': rate, 'cpu_threads': cpu_threads, 'ram_total_mb': ram_total_mb,
        'hours_available': hours_available, 'sizes': rows,
        'real_supervision_available': {
            'question_answer_pairs': 0,
            'note': 'реальних пар «запит людини → перевірена відповідь» немає; збираються лише через legal26.annotation '
                    '(добровільно, анонімно, після схвалення протоколу); генерувати їх ШІ заборонено'},
        'conclusion': [
            f'корпус ≈ {T / 1e6:.1f} млн токенів → обчислювально-оптимальна модель ≈ {opt_params / 1e6:.1f} млн параметрів без '
            'вкладень; це рівень «tiny/small» — вона може вивчити статистику мови рішень, але не здатність міркувати й відповідати',
            'авторегресивна модель, навчена продовжувати тексти рішень, відповідала б «у стилі суду» без зв\'язку з фактами '
            'запиту — для юридичної відповіді неприйнятно (ризик вигаданих обставин, статей, результатів)',
            'encoder-decoder потребує реальних пар вхід → вихід; єдині природні пари в корпусі (мотивувальна → резолютивна '
            'частина) навчали б «передбачати рішення суду», що виходить за межі дослідження й несе ризик витоку мітки',
            'отже: відповідь формується доказово (дослівні фрагменти підтверджених рішень + обчислені величини + гіпотези '
            'перевірених моделей); генеративна модель — лише дослідницький експеримент (перплексія), не для відповідей',
        ],
        'research_experiment_if_run': {
            'model': 'JM-Causal tiny/small (той самий токенізатор BPE, каузальна маска), навчання з нуля на train-документах',
            'metrics': 'перплексія на відкладених документах проти частотної моделі та тієї самої мережі з випадковими вагами',
            'forbidden_use': 'вихід моделі не показується як відповідь і не подається в Cognitive Engine'},
    }


def run(work_lm: Path, out: Path, *, hours_available: float = 6.0) -> dict:
    work_lm, out = Path(work_lm), Path(out)
    meta = json.loads((work_lm / 'tokens' / 'tokens_meta.json').read_text(encoding='utf-8'))
    res_p = work_lm / 'resources.json'
    rate = threads = ram = None
    if res_p.is_file():
        r = json.loads(res_p.read_text(encoding='utf-8'))
        rate = ((r.get('sizes') or {}).get('s') or {}).get('tokens_per_s')
        threads, ram = r.get('cpu_threads'), r.get('ram_total_mb')
    res = estimate(meta['train']['tokens'], tokens_per_s_measured=rate, cpu_threads=threads, ram_total_mb=ram,
                   hours_available=hours_available)
    res['source_files'] = {'tokens_meta': str(work_lm / 'tokens' / 'tokens_meta.json'),
                           'resources': str(res_p) if res_p.is_file() else None}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'generation_feasibility.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    return res
