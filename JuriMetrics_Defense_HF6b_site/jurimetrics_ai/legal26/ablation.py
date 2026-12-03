"""V26.2 P1: абляційне дослідження — чи залежить результат від НАВЧЕНИХ ваг, а не від прихованих правил / підстановок.

На тих самих підтверджених документах тесту кандидата (його dataset_manifest.json: доступ лише до test-частини для оцінки,
до train — лише для контрольних моделей, що навчаються заново) порівнюються:
  1. повна навчена модель (гібрид LR ⊕ TextCNN, як в inference програми);
  2. лише навчена логістична регресія (та сама, що в гібриді);
  3. лише навчена TextCNN (та сама, що в гібриді);
  4. ті самі архітектури з ВИПАДКОВО ініціалізованими вагами (5 зерен) — контроль, не production;
  5. навчені ваги, переставлені між ознаками / словами (розподіл ваг той самий, навчений зв'язок зруйновано);
  6. LR, навчена на ПЕРЕМІШАНИХ мітках (контроль «чи може модель вивчити шум»);
  7. словниковий алгоритм: збіг основ слів документа з назвою офіційної категорії (без навчання);
  8. TF-IDF-центроїд (базовий у критерії), 9. найчастіший клас;
  10. чутливість TextCNN до порядку слів (перемішані основи — n-грамна інформація зникає).
Для кожного: точність з бутстреп-ДІ, macro-F1, top-3, парна бутстреп-різниця з повною моделлю й точний тест Мак-Немара.
Синтетичних документів немає: змінюються ВАГИ або МІТКИ контролю, документи — справжні.
"""
from __future__ import annotations

import gzip
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jurimetrics_ai.legal26 import deep as D
from jurimetrics_ai.legal26.factlaw_experiments import SoftmaxLR, Tfidf, macro_f1


def _boot(corr, B=1000, seed=7):
    rng = random.Random(seed)
    n = len(corr)
    s = sorted(float(np.mean([corr[rng.randrange(n)] for _ in range(n)])) for _ in range(B))
    return [round(s[int(0.025 * (B - 1))], 4), round(s[int(0.975 * (B - 1))], 4)]


def _paired(ca, cb, B=1000, seed=11):
    rng = random.Random(seed)
    n = len(ca)
    d = np.asarray(ca, float) - np.asarray(cb, float)
    s = sorted(float(d[[rng.randrange(n) for _ in range(n)]].mean()) for _ in range(B))
    return round(float(d.mean()), 4), [round(s[int(0.025 * (B - 1))], 4), round(s[int(0.975 * (B - 1))], 4)]


def mcnemar_exact(ca, cb) -> dict:
    b = int(sum(1 for x, y in zip(ca, cb) if x and not y))
    c = int(sum(1 for x, y in zip(ca, cb) if y and not x))
    n = b + c
    if n == 0:
        return {'b': b, 'c': c, 'p': 1.0}
    k = min(b, c)
    # двосторонній точний біноміальний тест (p = 0.5); log-гамма — без scipy
    def lp(i):
        return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * math.log(0.5)
    p = min(1.0, 2 * sum(math.exp(lp(i)) for i in range(0, k + 1)))
    return {'b': b, 'c': c, 'p': p}


def _row(name, kind, P, y, k, full_corr=None, note=''):
    pred = P.argmax(1)
    corr = (pred == y).astype(int)
    top3 = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    r = {'model': name, 'type': kind, 'n': int(len(y)), 'accuracy': round(float(corr.mean()), 4), 'accuracy_ci95': _boot(corr),
         'macro_f1': round(macro_f1(y, pred, k), 4), 'top3': round(top3, 4), 'note': note}
    if full_corr is not None:
        d, ci = _paired(corr, full_corr)
        r['diff_vs_full'] = d
        r['diff_vs_full_ci95'] = ci
        r['mcnemar_vs_full'] = mcnemar_exact(full_corr, corr)
    return r, corr


def run(candidate_dir: Path, export_path: Path, out: Path, *, profile: Path | None = None, seeds=(1, 2, 3, 4, 5),
        log=print) -> dict:
    from jurimetrics_ai.legal23 import neural23 as nn
    from jurimetrics_ai.legal26.deep_kinds import Loaded
    t0 = time.time()
    candidate_dir, out = Path(candidate_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((candidate_dir / 'meta.json').read_text(encoding='utf-8'))
    man = json.loads((candidate_dir / 'dataset_manifest.json').read_text(encoding='utf-8'))
    M = Loaded(candidate_dir, meta)
    classes = M.classes
    cidx = {c: i for i, c in enumerate(classes)}
    k = len(classes)
    want = {p: {str(x['doc_id']): x for x in man[p]} for p in ('train', 'test')}
    texts = {}
    with gzip.open(export_path, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            did = str(r['doc_id'])
            if did in want['train'] or did in want['test']:
                if r.get('text_sha256') not in (None, (want['train'].get(did) or want['test'].get(did))['text_sha256']):
                    continue     # текст змінився після навчання — у порівнянні не використовується
                texts[did] = r['text']
    docs = {p: [(d, cidx[x['label']]) for d, x in want[p].items() if d in texts and x['label'] in cidx] for p in want}
    log(f'абляція: test {len(docs["test"])} з {len(want["test"])}, train {len(docs["train"])} з {len(want["train"])}')
    stems = {d: nn.stems_of(texts[d]) for p in docs for d, _ in docs[p]}
    yte = np.array([c for _, c in docs['test']])
    yte_docs = [d for d, _ in docs['test']]
    ytr = np.array([c for _, c in docs['train']])
    rows = []
    # 1–3: навчені компоненти рівно так, як в inference
    tf, W, b, Tl = M.lin
    X = np.vstack([tf(stems[d]) for d in yte_docs])
    P_lin = D.softmax(X @ W + b, Tl)
    m, voc, Td, cfg = M.deep
    ml = cfg.get('max_len', 512)
    seqs = [D.encode(stems[d], voc, ml) for d in yte_docs]
    P_cnn = D.softmax(D.logits(m, seqs, seq=True, max_len=ml), Td)
    w = float(M.cfg.get('w_linear', 0.5))
    P_full = w * P_lin + (1 - w) * P_cnn
    full, fc = _row('1. Повна навчена модель (LR ⊕ TextCNN, як у програмі)', 'нейромережа + статистична модель', P_full, yte, k)
    rows.append(full)
    rows.append(_row('2. Лише навчена логістична регресія', 'статистична модель', P_lin, yte, k, fc)[0])
    rows.append(_row('3. Лише навчена TextCNN', 'нейромережа', P_cnn, yte, k, fc)[0])
    # 4: випадкові ваги (та сама архітектура, жодного навчання)
    accs = defaultdict(list)
    for s in seeds:
        import torch
        torch.manual_seed(s)
        mr = D.build('textcnn', k=k, vocab_size=cfg['vocab_size'], **cfg['hp'])
        mr.eval()
        Pr_cnn = D.softmax(D.logits(mr, seqs, seq=True, max_len=ml), Td)
        rs = np.random.RandomState(s)
        Wr = rs.normal(0, float(W.std()), size=W.shape).astype(np.float32)
        br = rs.normal(0, float(b.std()) or 1e-3, size=b.shape).astype(np.float32)
        Pr_lin = D.softmax(X @ Wr + br, Tl)
        for nm, P in (('cnn', Pr_cnn), ('lin', Pr_lin), ('full', w * Pr_lin + (1 - w) * Pr_cnn)):
            accs[nm].append(float((P.argmax(1) == yte).mean()))
        if s == seeds[0]:
            rows.append(_row('4. Та сама архітектура, ВИПАДКОВІ ваги (контроль; зерно 1)', 'контроль', w * Pr_lin + (1 - w) * Pr_cnn,
                             yte, k, fc, note='не production; середнє за 5 зернами — нижче')[0])
    rows[-1]['random_seeds_accuracy'] = {nm: {'mean': round(float(np.mean(v)), 4), 'min': round(min(v), 4), 'max': round(max(v), 4)}
                                         for nm, v in accs.items()}
    # 5: перестановка навчених ваг (той самий розподіл, зруйнований зв'язок «ознака → клас»)
    rs = np.random.RandomState(99)
    Wp = W[rs.permutation(W.shape[0])]
    P_lin_p = D.softmax(X @ Wp + b, Tl)
    import torch
    sd = {kk: v.clone() for kk, v in m.state_dict().items()}
    emb = sd['emb.weight']
    perm = torch.randperm(emb.shape[0] - 2, generator=torch.Generator().manual_seed(99)) + 2
    emb[2:] = emb[perm]
    mp = D.build('textcnn', k=k, vocab_size=cfg['vocab_size'], **cfg['hp'])
    mp.load_state_dict(sd)
    mp.eval()
    P_cnn_p = D.softmax(D.logits(mp, seqs, seq=True, max_len=ml), Td)
    rows.append(_row('5. Навчені ваги, переставлені між ознаками / словами', 'контроль', w * P_lin_p + (1 - w) * P_cnn_p, yte, k, fc,
                     note='ті самі числа, інший зв\'язок «ознака → клас»')[0])
    # 10: порядок слів (лише TextCNN; LR — мішок слів, нечутлива)
    rs = random.Random(5)
    sh = []
    for d in yte_docs:
        st = list(stems[d][:ml])
        rs.shuffle(st)
        sh.append(D.encode(st, voc, ml))
    P_cnn_sh = D.softmax(D.logits(m, sh, seq=True, max_len=ml), Td)
    rows.append(_row('10. Навчена TextCNN, слова документа перемішано', 'контроль чутливості', P_cnn_sh, yte, k,
                     (P_cnn.argmax(1) == yte).astype(int), note='порівняння — з TextCNN на справжньому порядку')[0])
    # 6–9: моделі, що навчаються заново / без навчання, на тій самій train-частині
    tr_docs = [{'stems': stems[d]} for d, _ in docs['train']]
    te_docs = [{'stems': stems[d]} for d in yte_docs]
    tfn = Tfidf('word', 2, 15000)
    tfn.fit(tr_docs)
    Xtr, Xte = tfn.transform(tr_docs), tfn.transform(te_docs)
    yperm = np.random.RandomState(3).permutation(ytr)
    lr_perm = SoftmaxLR(l2=1e-4, class_weight=True)
    nva = max(200, len(ytr) // 10)
    lr_perm.fit(Xtr[nva:], yperm[nva:], k, Xtr[:nva], yperm[:nva])
    rows.append(_row('6. LR, навчена на ПЕРЕМІШАНИХ мітках (контроль)', 'контроль', D.softmax(lr_perm.scores(Xte)), yte, k, fc,
                     note='документи справжні; мітки train випадково переставлено')[0])
    names = {}
    if profile is not None:
        names = meta.get('names') or {}
    names = names or (meta.get('names') or {})
    if names:
        idf = nn._idf([d['stems'] for d in tr_docs])
        dict_stems = {c: set(nn.stems_of(names.get(c, ''))) for c in classes}
        Pd = np.zeros((len(yte_docs), k))
        for i, d in enumerate(yte_docs):
            s = set(stems[d])
            for j, c in enumerate(classes):
                Pd[i, j] = sum(idf.get(t, 0.0) for t in dict_stems[c] & s) / (1 + len(dict_stems[c]))
        Pd = Pd + 1e-9
        Pd = Pd / Pd.sum(1, keepdims=True)
        rows.append(_row('7. Словниковий алгоритм (збіг із назвою категорії)', 'система правил', Pd, yte, k, fc,
                         note='без навчання; словник — офіційні назви категорій')[0])
    cent = defaultdict(lambda: defaultdict(float))
    idf2 = nn._idf([d['stems'] for d in tr_docs])
    for (d, c) in docs['train']:
        for t, x in nn._tfidf_vec(stems[d], idf2).items():
            cent[c][t] += x
    for v in cent.values():
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        for t in v:
            v[t] /= nrm
    Pc = np.zeros((len(yte_docs), k))
    for i, d in enumerate(yte_docs):
        q = nn._tfidf_vec(stems[d], idf2)
        for c in range(k):
            Pc[i, c] = sum(x * cent[c].get(t, 0.0) for t, x in q.items()) if c in cent else 0.0
    Pc = D.softmax(Pc * 20)
    rows.append(_row('8. TF-IDF-центроїд (базовий у критерії)', 'математичний алгоритм', Pc, yte, k, fc)[0])
    maj = Counter(ytr.tolist()).most_common(1)[0][0]
    Pm = np.zeros((len(yte), k))
    Pm[:, maj] = 1
    rows.append(_row('9. Найчастіший клас', 'контроль', Pm, yte, k, fc)[0])
    agree = float((P_full.argmax(1) == P_lin.argmax(1)).mean())
    res = {'candidate': meta.get('model_id'), 'weights_sha256': meta.get('weights_sha256'), 'classes': k,
           'test_docs': int(len(yte)), 'train_docs_for_controls': int(len(ytr)), 'rows': rows,
           'agreement_full_vs_lr': round(agree, 4), 'seconds': round(time.time() - t0, 1),
           'conclusion_inputs': {
               'trained_full_minus_random_mean': round(full['accuracy'] - rows[3]['random_seeds_accuracy']['full']['mean'], 4),
               'chance_level': round(1 / k, 4)}}
    (out / 'ablation.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    with open(out / 'ablation.md', 'w', encoding='utf-8') as f:
        f.write(f'# Абляція {meta.get("model_id")} ({len(yte)} тестових документів, {k} класів)\n\n')
        f.write('| Модель | Тип | Точність [95 % ДІ] | macro-F1 | top-3 | Різниця з повною [ДІ] | Мак-Немар p |\n|---|---|---|---|---|---|---|\n')
        for r in rows:
            mc = r.get('mcnemar_vs_full') or {}
            f.write(f'| {r["model"]} | {r["type"]} | {r["accuracy"]} {r["accuracy_ci95"]} | {r["macro_f1"]} | {r["top3"]} | '
                    f'{r.get("diff_vs_full", "—")} {r.get("diff_vs_full_ci95", "")} | {mc.get("p", "—") if mc else "—"} |\n')
    log(f'абляція завершена за {res["seconds"]} с → {out / "ablation.md"}')
    return res
