"""JM-Language: власний BPE-токенізатор (з нуля, без сторонніх словників / моделей).

* Нормалізація: Unicode NFC, апострофи ’ʼ` → ', тире → -, пробіли згорнуто; регістр зберігається окремою позначкою
  не потрібно — текст переводиться в нижній регістр (корпус малий, регістр мало інформативний).
* Попередній поділ: слова (літери кирилиці / латиниці з апострофом), числа, окремі знаки пунктуації.
* BPE навчається на частотах слів (інкрементальний підрахунок пар — швидко й без зовнішніх бібліотек).
* Резерв байтів: символи, яких немає в словнику (рідкісна кирилиця, російські «ы/э/ъ/ё», емодзі), кодуються байтами
  <0xNN>, тож ЖОДЕН текст не дає [UNK] — українська й російська токенізуються завжди.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SPECIALS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
PAD, UNK, CLS, SEP, MASK = range(5)
_PRE = re.compile(r"[a-zа-яіїєґёыэъ']+|\d+|[^\sa-zа-яіїєґёыэъ'\d]", re.I)
EOW = '▁'      # позначка кінця слова (як у SentencePiece / BPE-EOW)


def normalize(text: str) -> str:
    t = unicodedata.normalize('NFC', text or '')
    t = t.replace('’', "'").replace('ʼ', "'").replace('`', "'").replace('‘', "'")
    t = re.sub(r'[‐-―−]', '-', t)
    return ' '.join(t.split()).lower()


def pretokenize(text: str) -> list[str]:
    return _PRE.findall(normalize(text))


class BPE:
    def __init__(self, vocab: dict | None = None, merges: list | None = None, meta: dict | None = None):
        self.vocab = vocab or {}
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.meta = meta or {}
        self.inv = {i: t for t, i in self.vocab.items()}
        self._cache: dict = {}

    # ── навчання ──
    @classmethod
    def train(cls, texts, *, vocab_size: int = 16000, min_word_freq: int = 2, max_words: int = 400_000, log=None) -> 'BPE':
        wc = Counter()
        nt = 0
        for t in texts:
            wc.update(pretokenize(t))
            nt += 1
        words = [(w, c) for w, c in wc.most_common(max_words) if c >= min_word_freq]
        chars = Counter()
        for w, c in words:
            for ch in w:
                chars[ch] += c
        base = SPECIALS + [EOW] + [f'<0x{b:02X}>' for b in range(256)] + sorted(ch for ch, c in chars.items() if c >= 5)
        base += sorted({ch + EOW for ch in chars if chars[ch] >= 5})
        vocab = {t: i for i, t in enumerate(dict.fromkeys(base))}
        seqs = []
        for w, c in words:
            s = [ch for ch in w[:-1]] + [w[-1] + EOW]
            seqs.append([s, c])
        pair_cnt = Counter()
        where = defaultdict(set)
        for i, (s, c) in enumerate(seqs):
            for a, b in zip(s, s[1:]):
                pair_cnt[(a, b)] += c
                where[(a, b)].add(i)
        import heapq
        heap = [(-c, pr) for pr, c in pair_cnt.items()]
        heapq.heapify(heap)
        merges = []
        while len(vocab) < vocab_size and heap:
            negc, pr = heapq.heappop(heap)
            cur = pair_cnt.get(pr, 0)
            if cur <= 0:
                continue
            if -negc != cur:                        # застарілий запис купи
                heapq.heappush(heap, (-cur, pr))
                continue
            if cur < 2:
                break
            a, b = pr
            new = a + b
            merges.append((a, b))
            vocab.setdefault(new, len(vocab))
            changed = set()
            for i in list(where.pop((a, b), ())):
                s, c = seqs[i]
                for x, y in zip(s, s[1:]):          # прибрати старі пари слова
                    pair_cnt[(x, y)] -= c
                    changed.add((x, y))
                    where[(x, y)].discard(i)
                j, ns = 0, []
                while j < len(s):
                    if j < len(s) - 1 and s[j] == a and s[j + 1] == b:
                        ns.append(new)
                        j += 2
                    else:
                        ns.append(s[j])
                        j += 1
                seqs[i][0] = ns
                for x, y in zip(ns, ns[1:]):
                    pair_cnt[(x, y)] = pair_cnt.get((x, y), 0) + c
                    changed.add((x, y))
                    where[(x, y)].add(i)
            pair_cnt.pop((a, b), None)
            for q in changed:
                v = pair_cnt.get(q, 0)
                if v > 0:
                    heapq.heappush(heap, (-v, q))
                else:
                    pair_cnt.pop(q, None)
            if log and len(merges) % 2000 == 0:
                log(f'  BPE: {len(merges)} злиттів, словник {len(vocab)}')
        meta = {'docs': nt, 'unique_words_used': len(words), 'vocab_size': len(vocab), 'merges': len(merges),
                'normalization': 'NFC + lower + апострофи/тире', 'byte_fallback': True, 'pretrained': False}
        return cls(vocab, merges, meta)

    # ── кодування ──
    def _word(self, w: str) -> list[str]:
        if w in self._cache:
            return self._cache[w]
        s = [ch for ch in w[:-1]] + [w[-1] + EOW]
        while len(s) > 1:
            best = min(((self.ranks.get((x, y), 1 << 30), k) for k, (x, y) in enumerate(zip(s, s[1:]))))
            if best[0] == 1 << 30:
                break
            k = best[1]
            s = s[:k] + [s[k] + s[k + 1]] + s[k + 2:]
        if len(self._cache) < 200_000:
            self._cache[w] = s
        return s

    def encode(self, text: str, *, max_len: int | None = None, add_special: bool = False) -> list[int]:
        ids = [CLS] if add_special else []
        for w in pretokenize(text):
            for p in self._word(w):
                i = self.vocab.get(p)
                if i is not None:
                    ids.append(i)
                    continue
                piece = p[:-1] if p.endswith(EOW) else p
                for ch in piece:                    # символ поза словником → байти UTF-8
                    j = self.vocab.get(ch)
                    if j is not None:
                        ids.append(j)
                    else:
                        ids.extend(self.vocab[f'<0x{b:02X}>'] for b in ch.encode('utf-8'))
                if p.endswith(EOW) and EOW in self.vocab:
                    ids.append(self.vocab[EOW])
            if max_len and len(ids) >= max_len:
                break
        if add_special:
            ids.append(SEP)
        return ids[:max_len] if max_len else ids

    def decode(self, ids) -> str:
        out, buf = [], bytearray()
        for i in ids:
            t = self.inv.get(int(i), '')
            if t.startswith('<0x') and t.endswith('>'):
                buf.append(int(t[3:5], 16))
                continue
            if buf:
                out.append(buf.decode('utf-8', 'replace'))
                buf = bytearray()
            if t in SPECIALS:
                continue
            out.append(t.replace(EOW, ' '))
        if buf:
            out.append(buf.decode('utf-8', 'replace'))
        return ''.join(out).strip()

    def stats(self, texts) -> dict:
        n_words = n_tok = n_byte = 0
        byte_ids = {self.vocab[f'<0x{b:02X}>'] for b in range(256)}
        for t in texts:
            w = pretokenize(t)
            ids = self.encode(t)
            n_words += len(w)
            n_tok += len(ids)
            n_byte += sum(1 for i in ids if i in byte_ids)
        return {'words': n_words, 'tokens': n_tok, 'tokens_per_word': round(n_tok / max(n_words, 1), 3),
                'byte_fallback_share': round(n_byte / max(n_tok, 1), 4)}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({'vocab': self.vocab, 'merges': self.merges, 'meta': self.meta}, ensure_ascii=False),
                              encoding='utf-8')

    @classmethod
    def load(cls, path: Path) -> 'BPE':
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(d['vocab'], d['merges'], d.get('meta'))
