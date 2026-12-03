"""JuriMetrics v10: evidence-first offline retrieval with optional pretrained multilingual E5.

Search is not legal adjudication. This module never trains on unverified labels,
never downloads a model at query time, and never uses outcome in fact similarity.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import math
import re
import unicodedata
from functools import lru_cache
from .factual_constraints import evidence_flags, possible_fact_conflicts

VERSION = "10.4.0"
MAX_CASES = 25_000
MAX_INPUT = 4_000
MAX_FACTS = 12_000
MAX_RESULTS = 30
MAX_INDEX_JSON_BYTES = 96 * 1024 * 1024
MAX_VECTORS_BYTES = 512 * 1024 * 1024
SAFE_ID = re.compile(r"^[\w.:-]{1,100}$", re.UNICODE)
DISPOSITION = re.compile(r"\b(?:ПОСТАНОВИВ|УХВАЛИВ|ВИРІШИВ|ПРИГОВОРИВ|РЕЗОЛЮТИВНА\s+ЧАСТИНА)\b\s*:?,?", re.I)
# Disposition language must never become evidence of factual similarity.
COURT_SENTENCE = re.compile(
    r"\b(?:суд\s+)?(?:дав|дали|призначив\w*|назначил\w*|"
    r"засудив\w*|осудил\w*|присудив\w*)\s+"
    r"(?:(?:їй|йому|ей|ему|особі|підсудн\w*|обвинувачен\w*)\s+)?"
    r"(?:до\s+)?(?:\d{1,2}|один|два|дві|три|чотири|четыре|п'ять|пять)\s*"
    r"(?:рок\w*|год\w*|лет)\b(?:\s+(?:позбавлення\s+волі|тюрм\w*|колон\w*|ув[’'\s]*язнен\w*))*", re.I)
SENTENCE = re.compile(
    r"\b(?:їй|йому|ей|ему|особі|й|її|его|её)?\s*"
    r"(?:дали|далися|дав|дали|призначили|назначили|отримала|отримав|получила|получил|"
    r"засудили|осудили|приговорили|дали срок|призначено)\s*"
    r"(?:до\s*)?(?:\d{1,2}|дв[аіе]|три|чотири|четыре|п'ять|пять)\s*"
    r"(?:рок\w*|год\w*|лет)\b", re.I)
NEGATED_COLLISION = re.compile(
    r"\b(?:не\s+(?:збив\w*|збила|сбил\w*|сбила|наїха\w*|наеха\w*)|"
    r"(?:нібито|якобы)\s+(?:збив\w*|збила|сбил\w*|сбила|наїха\w*|наеха\w*))\b", re.I)
PUNISHMENT_CLAUSE = re.compile(
    r"\b(?:засуджен\w*|осужден\w*|приговорен\w*|призначен\w*|назначен\w*)"
    r"\s+(?:до\s+)?\d{1,2}\s*(?:рок\w*|год\w*|лет)\b", re.I)
LEGAL_NUM = re.compile(r"^(?:ст\.?\s*)?(\d{1,4})(?:\s*(?:куап|купап|кк|ук|кку|ккукраїни))?$", re.I)
STOP = set("і й та або але же ж на за у в по від до із з для про при що щоб коли як яка який це цей цей ті та тій що був була було були вона він її его они она суд рішення справа справи дали роки років года лет".split())


def canonical(text: object) -> str:
    s = unicodedata.normalize('NFKC', str(text or '')).casefold().replace('ё', 'е')
    s = s.replace('’', "'").replace('ʼ', "'")
    return ' '.join(re.findall(r"[\w']+", s, flags=re.UNICODE))


def fact_only(text: str) -> str:
    """Deliberately conservative: exclude dispositive text and simple sentencing clauses."""
    text = str(text or '')[:MAX_FACTS]
    text = DISPOSITION.split(text, maxsplit=1)[0]
    text = COURT_SENTENCE.sub(' ', text)
    text = SENTENCE.sub(' ', text)
    text = PUNISHMENT_CLAUSE.sub(' ', text)
    return text.strip()


def words(text: str) -> set[str]:
    return {w for w in canonical(text).split() if len(w) >= 3 and w not in STOP}


def grams(text: str) -> set[str]:
    return {word[i:i+3] for word in words(text) for i in range(max(0, len(word)-2))}


# Conservative bilingual lexical bridge; unlike E5, this is NOT general language understanding.
CONCEPTS = {
    'road_person': (r"\b(?:збил\w*|збив\w*|збила|сбил\w*|наїзд\w*|наезд\w*|наїха\w*|наеха\w*)\b", r"\b(?:пішох[оі]д\w*|пешеход\w*|потерпіл\w*|постраждал\w*|пострадавш\w*|дівчин\w*|девушк\w*|жінк\w*|женщин\w*|людин\w*|чувіх\w*)\b"),
    'vehicle': (r"\b(?:водій\w*|водител\w*|керманич\w*|автомобіл\w*|автомобил\w*|авто|машин\w*|легковик\w*|транспорт\w*)\b",),
    'injury': (r"\b(?:травм\w*|ушкоджен\w*|поврежден\w*|перелом\w*|госпіталіз\w*|госпитализ\w*|постраждал\w*|пострадавш\w*)\b",),
    'alcohol': (r"\b(?:сп\s*янін\w*|опьянен\w*|алкогол\w*|пьян\w*|нетверез\w*|драгер\w*)\b",),
    'refusal': (r"\b(?:відмов\w*|отказ\w*|відмовив\w*)\b",r"\b(?:огляд\w*|освідчен\w*|освидетельств\w*)\b"),
    'theft': (r"\b(?:вкрав\w*|вкрал\w*|викрал\w*|украв\w*|украл\w*|крадіж\w*|краж\w*|похит\w*)\b",),
    'fraud': (r"\b(?:шахрай\w*|мошенн\w*|обман\w*)\b",),
}

def concepts(text: str) -> set[str]:
    text=canonical(text)
    found=set()
    for name, patterns in CONCEPTS.items():
        if all(re.search(pattern,text,re.I) for pattern in patterns):
            if name=='road_person' and NEGATED_COLLISION.search(text):
                continue
            found.add(name)
    return found


def legal_value(value: str, key: str) -> str:
    """Conservative normalization for explicitly supplied legal metadata."""
    value=canonical(value).strip()
    if key == 'article':
        match=LEGAL_NUM.fullmatch(value.replace(' ', ''))
        if match: return match.group(1)
        # 'ст. 130 КУпАП' and '130' should match, but '130' must NOT match '130-1'.
        match=re.fullmatch(r'(?:ст\s*)?(\d{1,4})\s*(?:купап|куап|кк|ук)?',value)
        if match: return match.group(1)
    if key == 'part':
        match=re.fullmatch(r'(?:ч\s*)?(\d{1,2})\s*',value)
        if match: return match.group(1)
    return value


def negated_collision(text: str) -> bool:
    return bool(NEGATED_COLLISION.search(canonical(text)))


def hash_docs(rows: list[dict]) -> str:
    """Hash immutable canonicalized inputs; detects edited/removed records."""
    data = [{k:r.get(k, '') for k in ('id','facts','statute','article','part','law_version','stage','group','verified','synthetic')}
            for r in sorted(rows,key=lambda x:x['id'])]
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def clean_rows(rows: list[dict], *, scope: str) -> list[dict]:
    if scope not in ('verified','preliminary','synthetic'):
        raise ValueError('Unknown scope')
    if len(rows) > MAX_CASES:
        raise ValueError('Corpus exceeds supported record limit')
    cleaned=[]; seen=set()
    for raw in rows:
        sid=str(raw.get('id',''))
        if not SAFE_ID.fullmatch(sid) or sid in seen:
            raise ValueError('Unsafe or duplicate case ID')
        seen.add(sid)
        if scope == 'verified' and (not raw.get('verified') or raw.get('synthetic')):
            raise ValueError(f'{sid}: unverified or synthetic record in verified index')
        if scope == 'preliminary' and (raw.get('verified') or raw.get('synthetic')):
            raise ValueError(f'{sid}: mixed provenance')
        if scope == 'synthetic' and (not raw.get('synthetic') or raw.get('verified')):
            raise ValueError(f'{sid}: demonstration corpus must be entirely synthetic')
        value=raw.get('facts','')
        if not isinstance(value,str) or len(value)>MAX_FACTS:
            raise ValueError('Facts field exceeds allowed size or is not text')
        facts=fact_only(value)
        if not facts: continue
        record={'id':sid,'facts':facts,'statute':str(raw.get('statute',''))[:100],
                'article':str(raw.get('article',''))[:50],'part':str(raw.get('part',''))[:30],
                'law_version':str(raw.get('law_version',''))[:150],
                'stage':str(raw.get('stage',''))[:150], 'group':str(raw.get('group',''))[:100],
                'verified':bool(raw.get('verified')),'synthetic':bool(raw.get('synthetic'))}
        cleaned.append(record)
    if not cleaned: raise ValueError('No nonempty fact narratives to index')
    return cleaned


def chunks(text: str, max_words=250, overlap=35, max_chunks=12) -> list[str]:
    terms=text.split()
    if not terms: return []
    out=[]
    for start in range(0,len(terms),max_words-overlap):
        out.append(' '.join(terms[start:start+max_words]))
        if len(out)>=max_chunks or start+max_words>=len(terms): break
    return out


@lru_cache(maxsize=1)
def _e5_model(model_dir: Path):
    # V26.3: застарілий шлях V10 (SentenceTransformers / E5) — явна відмова, не тиха заміна
    raise RuntimeError('сторонні попередньо навчені ваги заборонені політикою JuriMetrics V26 '
                       '(лише моделі, навчені з нуля на підтверджених рішеннях)')


@dataclass
class RetrievalIndex:
    rows: list[dict]
    scope: str
    digest: str
    backend: str
    # Optional: one embedding per document chunk, with source row index
    vectors: object = None
    owners: list[int] | None = None

    @classmethod
    def build(cls, data: list[dict], scope='preliminary', backend='lexical', model_dir=None, encoder=None):
        rows=clean_rows(data,scope=scope)
        if backend not in ('lexical','e5'): raise ValueError('Unknown backend')
        vectors=owners=None
        if backend=='e5':
            import numpy as np
            if encoder is None:
                if model_dir is None: raise ValueError('Local model directory required')
                encoder=_e5_model(Path(model_dir))
            items=[];owners=[]
            for ix,row in enumerate(rows):
                for segment in chunks(row['facts']):
                    items.append('passage: '+segment)
                    owners.append(ix)
            vectors=np.asarray(encoder.encode(items,batch_size=16,show_progress_bar=False,normalize_embeddings=True,
                                               convert_to_numpy=True),dtype=np.float32)
            if vectors.ndim!=2 or vectors.shape[0]!=len(owners) or not np.isfinite(vectors).all():
                raise ValueError('Invalid embedding matrix')
        return cls(rows,scope,hash_docs(rows),backend,vectors,owners)

    def save(self,root: Path):
        root=Path(root);root.mkdir(parents=True,exist_ok=True)
        payload={'version':VERSION,'scope':self.scope,'backend':self.backend,'digest':self.digest,
                 'rows':self.rows,'owners':self.owners}
        # Save vectors first and bind them cryptographically to the JSON metadata.
        # Never load pickle; never accept an unmatched/corrupted embedding matrix.
        if self.backend=='e5':
            import numpy as np
            target=root/'vectors.npy'
            with (root/'vectors.npy.tmp').open('wb') as fp:
                np.save(fp,self.vectors,allow_pickle=False)
            if (root/'vectors.npy.tmp').stat().st_size > MAX_VECTORS_BYTES:
                (root/'vectors.npy.tmp').unlink(missing_ok=True)
                raise ValueError('Embedding file too large')
            (root/'vectors.npy.tmp').replace(target)
            payload['vectors_sha256']=sha256(target.read_bytes()).hexdigest()
        else:
            (root/'vectors.npy').unlink(missing_ok=True)
        encoded=json.dumps(payload,ensure_ascii=False,sort_keys=True).encode('utf-8')
        if len(encoded) > MAX_INDEX_JSON_BYTES:
            raise ValueError('Index metadata too large')
        tmp=root/'index.json.tmp'
        tmp.write_bytes(encoded)
        tmp.replace(root/'index.json')

    @classmethod
    def load(cls,root: Path,current_rows: list[dict]):
        root=Path(root)
        file=root/'index.json'
        if file.stat().st_size > MAX_INDEX_JSON_BYTES: raise ValueError('Oversized index metadata')
        payload=json.loads(file.read_text(encoding='utf-8'))
        if payload.get('version') != VERSION: raise ValueError('Outdated index version: rebuild with ai_build_index_v10')
        if payload.get('scope') not in ('verified','preliminary','synthetic') or payload.get('backend') not in ('lexical','e5'):
            raise ValueError('Invalid index configuration')
        rows=clean_rows(current_rows,scope=payload['scope'])
        digest=hash_docs(rows)
        if (payload['digest']!=digest or not isinstance(payload.get('rows'),list)
            or hash_docs(payload['rows'])!=digest):
            raise ValueError('Index is stale: source text or metadata changed. Rebuild it.')
        vectors=None
        owners=payload.get('owners')
        if payload['backend']=='e5':
            import numpy as np
            vecfile=root/'vectors.npy'
            if vecfile.stat().st_size > MAX_VECTORS_BYTES: raise ValueError('Oversized embedding file')
            if sha256(vecfile.read_bytes()).hexdigest() != payload.get('vectors_sha256'):
                raise ValueError('Embedding index integrity mismatch; rebuild index')
            vectors=np.load(vecfile,allow_pickle=False)
            if (vectors.ndim!=2 or vectors.shape[1]<2 or not np.isfinite(vectors).all() or not isinstance(owners,list)
                or len(owners)!=vectors.shape[0] or any(type(v)!=int or v<0 or v>=len(rows) for v in owners)):
                raise ValueError('Corrupted embedding index')
        return cls(rows,payload['scope'],digest,payload['backend'],vectors,owners)

    def search(self,query: str,*,article='',part='',statute='',law_version='',stage='',top=10,model_dir=None,encoder=None):
        if not isinstance(query,str) or not query.strip() or len(query)>MAX_INPUT:
            raise ValueError('Describe the factual situation (1–4000 characters)')
        if type(top) is not int or not 1<=top<=MAX_RESULTS:
            raise ValueError('Invalid result count')
        clean=fact_only(query)
        negated=negated_collision(clean)
        query_polarities=evidence_flags(clean)
        qwords=words(clean); qgrams=grams(clean); qconcepts=concepts(clean)
        major={'road_person','refusal','theft','fraud'} & qconcepts
        if not qwords: raise ValueError('Not enough factual keywords')
        # Corpus IDF: terms common to most decisions cannot dominate ranking.
        corpus=[words(row['facts']) for row in self.rows]
        df=Counter(w for ws in corpus for w in ws)
        n=len(corpus)
        denominator=sum(math.log(1+(n+1)/(1+df[w])) for w in qwords)
        lexical=[]
        for row, docwords in zip(self.rows,corpus):
            token=(sum(math.log(1+(n+1)/(1+df[w])) for w in (qwords & docwords)) / denominator) if denominator else 0.
            char=len(qgrams & grams(row['facts']))/len(qgrams) if qgrams else 0.
            found=concepts(row['facts'])
            concept=len(qconcepts & found)/len(qconcepts) if qconcepts else 0.
            lexical.append((max(0.,min(1.,token)),max(0.,min(1.,char)),concept,found))
        sem_scores=[None]*n
        if self.backend=='e5':
            import numpy as np
            if encoder is None:
                if model_dir is None: raise ValueError('Local semantic model directory missing')
                encoder=_e5_model(Path(model_dir))
            qvec=np.asarray(encoder.encode(['query: '+clean[:MAX_INPUT]],normalize_embeddings=True,
                                           convert_to_numpy=True),dtype=np.float32)
            if qvec.ndim!=2 or qvec.shape[0]!=1 or not np.isfinite(qvec).all() or qvec.shape[1]!=self.vectors.shape[1]:
                raise ValueError('Invalid query embedding')
            raw=self.vectors@qvec[0]
            sem_scores=[0.]*n
            for idx,owner in enumerate(self.owners or []):
                sem_scores[owner]=max(sem_scores[owner],max(0.,min(1.,float(raw[idx]))))

        filters={'statute':statute,'article':article,'part':part,'law_version':law_version,'stage':stage}
        filters={k:str(v).strip()[:150] for k,v in filters.items() if v}
        results=[]
        excluded_conflicts=0
        for i,row in enumerate(self.rows):
            token,char,concept,found=lexical[i]
            doc_negated=negated_collision(row['facts'])
            fact_conflicts=possible_fact_conflicts(clean, row['facts'])
            if fact_conflicts:
                excluded_conflicts+=1
                continue
            doc_major={'road_person','refusal','theft','fraud'} & found
            # Strong event mismatch: a high-dimensional embedding or common generic
            # words must not override a known contradiction of the primary event.
            if major and not (major & doc_major):continue
            if negated and 'road_person' in found and not doc_negated:
                continue
            if 'road_person' in qconcepts and doc_negated:
                continue
            known_mismatch=[key for key,val in filters.items()
                            if row.get(key) and legal_value(val,key)!=legal_value(row[key],key)]
            if known_mismatch:continue
            missing=[key for key in filters if not row.get(key)]
            # An index advertised as VERIFIED must not silently bypass explicit
            # legal filters due to missing key metadata.
            if self.scope=='verified' and missing:continue
            lexical_score=min(1.,0.45*token+0.25*char+0.30*concept)
            semantic_score=sem_scores[i]
            if semantic_score is None:
                score=lexical_score
                if score<0.12:continue
            else:
                # The E5 score is NOT a calibrated probability. Always include
                # independent lexical/legal evidence rather than ranking by cosine alone.
                score=min(1.,0.60*semantic_score+0.40*lexical_score)
                if semantic_score<0.40 and lexical_score<0.12:continue
                if major and concept==0.:continue
            if missing:score*=0.85
            flags=[]
            if missing:flags.append('Невідомі реквізити: '+', '.join(missing))
            if negated:flags.append('Заперечення або сумнівний факт у запиті; необхідна ручна перевірка')
            if doc_negated:flags.append('Заперечення в тексті кандидата; необхідна ручна перевірка')
            if not row['verified']:flags.append('Джерело не перевірене')
            if row['synthetic']:flags.append('Синтетичний приклад, не рішення суду')
            if not qconcepts:flags.append('Ключову юридичну подію не розпізнано: лише текстовий пошук')
            overlap=sorted(qwords & words(row['facts']))[:8]
            results.append({'id':row['id'],'score':round(score,4),'matched_terms':overlap,
                            'score_components':{'lexical':round(lexical_score,4),
                                                'semantic':round(semantic_score,4) if semantic_score is not None else None,
                                                'concepts':sorted(qconcepts & found)},
                            'flags':flags,'verified':row['verified'],'synthetic':row['synthetic'],
                            'article':row['article'],'part':row['part'],'facts_excerpt':row['facts'][:350],
                            'group':row['group']})
        results.sort(key=lambda r:(-r['score'],r['id']))
        # Dedup display only if same confirmed group ID, never delete source rows.
        seen_groups=set(); output=[]; skipped=0
        for item in results:
            group=item['group']
            if group and group in seen_groups:
                skipped+=1
                continue
            if group: seen_groups.add(group)
            output.append(item)
            if len(output)>=top:break
        return {'backend':self.backend,'scope':self.scope,'indexed':len(self.rows),
                'query_diagnostics':{'concepts':sorted(qconcepts),'has_negation':negated,
                                    'polarities':query_polarities, 'excluded_fact_conflicts':excluded_conflicts,
                                    'legal_filters':filters,'display_deduplicated':skipped},
                'hits':output,'warning':'Пошук лише в локальному корпусі. Бал не є юридичною ймовірністю.' +
                (' Запит містить заперечення; необхідна перевірка вихідного твердження.' if negated else '')}
