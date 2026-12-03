"""V27 · JM-Dialogue V2 — структурований стан діалогу + підготовлені НАВЧУВАНІ компоненти (поки НЕ навчені).

Стан (локально в пам'яті процесу, нічого не зберігається на диск):
  • історія повідомлень з номерами;
  • факти поточної справи: значення, номер повідомлення, з якого взято, історія змін (провенанс кожного факту);
  • виправлення («не X, а Y», «насправді…»), суперечності (факт стверджувався й заперечувався без явного виправлення —
    не вирішується мовчки, а стає уточнювальним запитанням);
  • посилання на попередні повідомлення («як я писав у першому повідомленні», «вище»);
  • зміна теми (явна фраза або новий опис без спільних обставин з поточною справою);
  • невідомі обставини і кілька правових гіпотез (з JM-Reasoning) — зберігаються між кроками;
  • уточнювальні запитання: лише про обставини, що найбільше змінили б розподіл гіпотез (з JM-Reasoning), або
    про суперечності; шаблонне формулювання (позначено як правила).

Навчувані компоненти (IntentClassifier, EntityTagger) — архітектура на енкодері JM-Language і цикл навчання з
ЕКСПЕРТНОЇ розмітки legal26.annotation. Поки розмітки немає (READINESS), вони мають статус «НЕ НАВЧЕНО»; намір і
сутності визначають правила, і це показується в трасі. Правила не видаються за навчене розуміння.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict

RULES = 'система правил'
UNTRAINED = 'НЕ НАВЧЕНО — немає експертної розмітки'
_REF = re.compile(r'(як\s+я\s+(?:писав|писала|казав|казала|зазначав|зазначала)|у\s+(першому|другому|третьому|попередньому)\s+'
                  r'повідомленні|вище|раніше\s+я)', re.I)
_ORD = {'першому': 1, 'другому': 2, 'третьому': 3}
_CORR = re.compile(r'\b(насправді|точніше|виправлю|помилився|помилилася|не\s+[\w\'’ -]{2,40}?\s*,\s*а\s+)', re.I)
_NEW = re.compile(r'^\s*(нове\s+питання|інше\s+питання|інша\s+ситуація|забудь|почнемо\s+спочатку)', re.I)
_SESS: 'OrderedDict[int, dict]' = OrderedDict()
MAX_SESS = 50


def _facts(text: str) -> tuple[dict, dict]:
    from jurimetrics_ai.legal27.reasoning import query_facts
    q = query_facts(text)
    return q['yes'], q['no']


def _new_state():
    return {'turns': [], 'facts': {}, 'corrections': [], 'contradictions': [], 'hypotheses': [], 'unknown': [],
            'questions': [], 'started': time.strftime('%H:%M:%S')}


def update(owner_id: int, text: str, *, reasoning: dict | None = None) -> dict:
    s = _SESS.get(owner_id)
    yes, no = _facts(text)
    explicit_new = bool(_NEW.search(text))
    if s is not None and not explicit_new and s['facts'] and (yes or no):
        shared = (set(yes) | set(no)) & set(s['facts'])
        topic_change = not shared and len(set(yes) | set(no)) >= 3 and len(text.split()) >= 15
    else:
        topic_change = explicit_new
    prev_exists = s is not None
    if s is None or topic_change:
        s = _new_state()
    k = len(s['turns']) + 1
    ref = None
    m = _REF.search(text)
    if m and s['turns']:
        o = re.search(r'у\s+(першому|другому|третьому)\s+повідомленні', text, re.I)
        ref = _ORD.get(o.group(1).lower(), max(1, k - 1)) if o else max(1, k - 1)
    corr = bool(_CORR.search(text))
    events = []
    for f, lbl in list(yes.items()) + list(no.items()):
        val = 'так' if f in yes else 'ні'
        old = s['facts'].get(f)
        if old is None:
            s['facts'][f] = {'label': lbl, 'value': val, 'turn': k, 'history': [(k, val)]}
        elif old['value'] != val:
            old['history'].append((k, val))
            if corr:
                s['corrections'].append({'fact': f, 'label': lbl, 'from': old['value'], 'to': val, 'turn': k})
                old.update(value=val, turn=k)
                events.append(f'виправлено: {lbl} → {val}')
            else:
                s['contradictions'].append({'fact': f, 'label': lbl, 'values': [old['value'], val], 'turns': [old['turn'], k]})
                old.update(value='суперечливо', turn=k)
                events.append(f'суперечність: {lbl}')
    s['turns'].append({'n': k, 'text': text, 'facts_yes': sorted(yes), 'facts_no': sorted(no), 'refers_to': ref,
                       'correction': corr, 'at': time.strftime('%H:%M:%S')})
    if reasoning:
        s['hypotheses'] = [{'norm': h['norm'], 'p_association': h['p_association'], 'status': h['argumentation']['status'],
                            'turn': k} for h in reasoning.get('hypotheses') or []]
        s['unknown'] = reasoning.get('unknown_facts_to_clarify') or []
    s['questions'] = questions(s)
    _SESS[owner_id] = s
    _SESS.move_to_end(owner_id)
    while len(_SESS) > MAX_SESS:
        _SESS.popitem(last=False)
    return {'turn': k, 'topic_changed': bool(prev_exists and topic_change), 'refers_to_turn': ref,
            'events': events, 'facts': {f: {kk: v for kk, v in x.items() if kk != 'history'} for f, x in s['facts'].items()},
            'contradictions': s['contradictions'], 'corrections': s['corrections'], 'hypotheses': s['hypotheses'],
            'questions': s['questions'],
            'components': {'стан діалогу': RULES, 'визначення наміру': f'{RULES} (IntentClassifier: {UNTRAINED})',
                           'сутності / обставини': f'{RULES} — онтологія тверджень (EntityTagger: {UNTRAINED})'}}


def facts_sets(owner_id: int) -> tuple[dict, dict] | None:
    """Поточні факти справи з урахуванням виправлень: ({факт: назва} «так», {факт: назва} «ні»); суперечливі — ні там, ні там."""
    s = _SESS.get(owner_id)
    if not s:
        return None
    yes = {f: x['label'] for f, x in s['facts'].items() if x['value'] == 'так'}
    no = {f: x['label'] for f, x in s['facts'].items() if x['value'] == 'ні'}
    return yes, no


def attach_reasoning(owner_id: int, reasoning: dict | None) -> dict | None:
    s = _SESS.get(owner_id)
    if not s or not reasoning:
        return None
    k = len(s['turns'])
    s['hypotheses'] = [{'norm': h['norm'], 'p_association': h['p_association'], 'status': h['argumentation']['status'], 'turn': k}
                       for h in reasoning.get('hypotheses') or []]
    s['unknown'] = reasoning.get('unknown_facts_to_clarify') or []
    s['questions'] = questions(s)
    return {'hypotheses': s['hypotheses'], 'questions': s['questions']}


def questions(s: dict, *, top: int = 3) -> list[dict]:
    from jurimetrics_ai.legal22.assertions import AssertionEngine
    onto = AssertionEngine().onto

    def label(f):
        c = onto.get(f)
        return getattr(c, 'label', None) or f
    out = []
    for c in s['contradictions'][-2:]:
        out.append({'question': f'Уточніть, будь ласка: «{c["label"]}» — так чи ні? (повідомлення {c["turns"][0]} і {c["turns"][1]} '
                                f'суперечать одне одному)', 'why': 'суперечність у діалозі', 'kind': RULES})
    for u in s['unknown']:
        f = u['fact']
        if f in s['facts']:
            continue
        out.append({'question': f'Чи було в цій ситуації: «{label(f)}»?', 'fact': f,
                    'why': f'очікуване зменшення невизначеності гіпотез {u["expected_entropy_reduction"]} (JM-Reasoning)',
                    'kind': RULES + ' (формулювання) + статистика (вибір)'})
        if len(out) >= top:
            break
    return out[:top]


def reset(owner_id: int) -> None:
    _SESS.pop(owner_id, None)


# ───────────────────────── навчувані компоненти (поки не навчені) ─────────────────────────
def trainable_status(profile=None) -> dict:
    """Чи можна навчити IntentClassifier / EntityTagger: лише з експертної розмітки legal26.annotation."""
    from jurimetrics_ai.legal26 import annotation as A
    n = 0
    try:
        if profile is not None and A.db_path(profile).is_file():
            con = A.connect(profile)
            n = (A.stats(con).get('reviewed_queries') or 0)
    except Exception:  # noqa: BLE001
        n = 0
    need = A.READINESS['min_reviewed']
    return {'IntentClassifier': 'готовий до навчання' if n >= need else f'{UNTRAINED} ({n} із {need} перевірених записів)',
            'EntityTagger': 'готовий до навчання' if n >= need else f'{UNTRAINED} ({n} із {need} перевірених записів)',
            'reviewed': n, 'required': need}


try:
    import torch
    import torch.nn as tnn

    class IntentClassifier(tnn.Module):
        """Енкодер JM-Language (усереднення) → лінійна голова над INTENTS з legal26.annotation. Навчання — train_intents."""

        def __init__(self, encoder, n_intents: int):
            super().__init__()
            self.encoder = encoder
            self.head = tnn.Linear(encoder.cfg['d'], n_intents)

        def forward(self, X):
            h, pad = self.encoder.hidden(X)
            m = (~pad).unsqueeze(2).float()
            return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))

    class EntityTagger(tnn.Module):
        """Пословна розмітка BIO обставин (класи — поняття онтології), голова над кожним підсловом."""

        def __init__(self, encoder, n_tags: int):
            super().__init__()
            self.encoder = encoder
            self.head = tnn.Linear(encoder.cfg['d'], n_tags)

        def forward(self, X):
            h, _ = self.encoder.hidden(X)
            return self.head(h)
except Exception:  # noqa: BLE001
    pass


def train_intents(profile, encoder_path, out, *, epochs: int = 8) -> dict:
    """Навчання наміру з експертних анотацій. Без достатньої розмітки — відмова (не підміна правилами)."""
    st = trainable_status(profile)
    if st['reviewed'] < st['required']:
        return {'status': 'refused', 'reason': st['IntentClassifier']}
    import numpy as np
    import torch.nn.functional as F
    from jurimetrics_ai.legal26 import annotation as A
    from jurimetrics_ai.legal26.semantic import load_encoder
    con = A.connect(profile)
    rows = [r for r in con.execute("SELECT q.text, a.intent FROM queries q JOIN annotations a ON a.query_id=q.id "
                                   "WHERE a.status='reviewed'")]
    enc, _ = load_encoder(encoder_path)
    from jurimetrics_ai.legal26.language.tokenizer import BPE
    tok = BPE.load(__import__('pathlib').Path(encoder_path).parent / 'tokenizer.json')
    from jurimetrics_ai.legal26.language.probe_study import _batch
    X = torch.from_numpy(_batch([tok.encode(t, max_len=126)[:126] for t, _ in rows]))
    y = torch.tensor([A.INTENTS.index(i) if i in A.INTENTS else len(A.INTENTS) - 1 for _, i in rows])
    rng = np.random.default_rng(27)
    idx = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    tr, va = idx[:cut], idx[cut:]
    m = IntentClassifier(enc, len(A.INTENTS))
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5)
    best = (-1, None)
    for ep in range(epochs):
        m.train()
        for i in range(0, len(tr), 16):
            j = torch.from_numpy(tr[i:i + 16])
            loss = F.cross_entropy(m(X[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            acc = float((m(X[torch.from_numpy(va)]).argmax(1) == y[torch.from_numpy(va)]).float().mean())
        if acc > best[0]:
            best = (acc, ep)
            torch.save({'state_dict': m.state_dict(), 'cfg': enc.cfg, 'intents': A.INTENTS}, __import__('pathlib').Path(out) / 'intent.pt')
    return {'status': 'trained', 'val_accuracy': round(best[0], 4), 'epoch': best[1], 'n': len(y)}
