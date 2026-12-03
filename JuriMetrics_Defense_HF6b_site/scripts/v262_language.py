"""JuriMetrics V26.2 P3 — JM-Language: власний токенізатор і самокерований мовний енкодер з нуля.

  python scripts/v262_language.py prepare  --export verified_corpus_v261.jsonl.gz --holdout-manifest <dataset_manifest.json> --work W
  python scripts/v262_language.py estimate --work W [--hours 4]
  python scripts/v262_language.py pretrain --work W [--size s] [--hours 4] [--max-steps 20000]   (продовжує з checkpoint.pt)
  python scripts/v262_language.py evaluate --work W --export ... --holdout-manifest ...

Відкладені документи = тестова частина чистої JM-Category: енкодер їх не бачить ні при навчанні токенізатора, ні при
самокерованому навчанні — на них оцінюються MLM і лінійна проба. Лише реальні тексти; без сторонніх ваг і LLM API.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _docs(export):
    with gzip.open(export, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            yield str(r['doc_id']), r['text']


def prepare(a) -> dict:
    from jurimetrics_ai.legal26.language import encoder as E
    from jurimetrics_ai.legal26.language.tokenizer import BPE, pretokenize
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.holdout_manifest).read_text(encoding='utf-8'))
    hold = {str(x['doc_id']) for x in man['test']}
    docs = list(_docs(a.export))
    train_texts = [t for d, t in docs if d not in hold]
    rnd = random.Random(2611)
    sample = rnd.sample(train_texts, min(a.tokenizer_docs, len(train_texts)))
    t0 = time.time()
    tok = BPE.train(sample, vocab_size=a.vocab, log=print)
    tok.meta.update(trained_on='лише документи поза відкладеним тестом', export_sha256=hashlib.sha256(Path(a.export).read_bytes()).hexdigest(),
                    seconds=round(time.time() - t0, 1))
    tok.save(work / 'tokenizer.json')
    ho_texts = [t for d, t in docs if d in hold][:300]
    ru_sent = []
    for _, t in docs:
        for s in re.split(r'(?<=[.!?])\s+', t):
            if len(re.findall('[ыэъё]', s, re.I)) >= 2 and len(s) > 40:
                ru_sent.append(s)
        if len(ru_sent) > 400:
            break
    stats = {'tokenizer': tok.meta, 'ukrainian_heldout': tok.stats(ho_texts),
             'russian_real_sentences_from_corpus': dict(tok.stats(ru_sent), sentences=len(ru_sent)),
             'docs_with_russian_fragments_note': 'російськомовні фрагменти в корпусі рідкісні (цитати показань); '
                                                 'токенізатор їх кодує, але якість для російської окремо не досліджена'}
    meta = E.tokenize_corpus(docs, tok, work / 'tokens', holdout_ids=hold, log=print)
    stats['corpus'] = meta
    (work / 'prepare.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'estimate', 'pretrain', 'evaluate'])
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--holdout-manifest', type=Path)
    ap.add_argument('--vocab', type=int, default=16000)
    ap.add_argument('--tokenizer-docs', type=int, default=3000)
    ap.add_argument('--size', default=None)
    ap.add_argument('--hours', type=float, default=4.0)
    ap.add_argument('--max-steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args(argv)
    from jurimetrics_ai.legal26.language import encoder as E
    if a.cmd == 'prepare':
        prepare(a)
    elif a.cmd == 'estimate':
        r = E.estimate_resources(a.work, hours=a.hours)
        (a.work / 'resources.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print('рекомендований розмір:', r['recommended'])
    elif a.cmd == 'pretrain':
        size = a.size
        if not size:
            rp = a.work / 'resources.json'
            size = json.loads(rp.read_text(encoding='utf-8'))['recommended'] if rp.is_file() else 's'
        r = E.pretrain(a.work, size=size, time_budget_s=a.hours * 3600, max_steps=a.max_steps, batch=a.batch)
        (a.work / 'pretrain.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    else:
        man = json.loads(Path(a.holdout_manifest).read_text(encoding='utf-8'))
        r = {'mlm': E.full_eval(a.work), 'probe_category': E.probe_category(a.work, a.export, man)}
        (a.work / 'evaluation.json').write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
