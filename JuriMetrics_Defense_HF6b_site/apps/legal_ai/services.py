"""Seed/export with provenance gating; no network calls or untrusted code execution."""
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import transaction
from .models import LegalPair, LegalRecord
from jurimetrics_ai.preflight import split_preflight

SEED_DIR = Path(settings.BASE_DIR)/'data'/'legal_ai_seed'
DEFAULT_EXPORT = Path(getattr(settings, 'JURIMETRICS_DATA_HOME', Path(settings.BASE_DIR) / 'data')) / 'ai_training'


def record_edit_token(record):
    """Optimistic-concurrency token: changes on any previous save invalidate stale forms."""
    value = f"{record.case_id}|{record.evidence_digest}|{record.updated_at.isoformat() if record.updated_at else ''}|{record.verification_note}|{record.verified_by_id}|{record.verified_at}"
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def pair_edit_token(pair):
    value = (f"{pair.pk}|{pair.left.evidence_digest}|{pair.right.evidence_digest}|"
             f"{pair.status}|{pair.rationale}|{pair.reviewer_id}|{pair.reviewed_at}")
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def vote_evidence_token(pair):
    """Detect any source changes between opening and submitting a blind vote."""
    key = f'{pair.pk}|{pair.left.evidence_digest}|{pair.right.evidence_digest}'
    return hashlib.sha256(key.encode('utf-8')).hexdigest()


def group_from_case_number(case_number):
    """One proceeding ID -> one group; all decisions in same proceeding share group."""
    normalized = ' '.join(str(case_number).lower().split())
    return 'G-'+hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:24] if normalized else ''


def seed_legal_dataset():
    """Append-only (idempotent). Never overwrites reviews or verified text."""
    cases_file=SEED_DIR/'cases.jsonl'
    pairs_file=SEED_DIR/'candidate_pairs_review.csv'
    suggestions_file=SEED_DIR/'ai_suggestions.csv'
    if any(p.stat().st_size>10_000_000 for p in (cases_file,pairs_file,suggestions_file)):
        raise ValueError('Завеликий seed-файл')
    cases=[]
    for line in cases_file.read_text(encoding='utf-8-sig').splitlines():
        if line.strip(): cases.append(json.loads(line))
    if len(cases)>10000: raise ValueError('Забагато карток')
    with pairs_file.open(encoding='utf-8-sig', newline='') as f: pairs=list(csv.DictReader(f))
    with suggestions_file.open(encoding='utf-8-sig',newline='') as f:
        suggestions={tuple(sorted((r['left'],r['right']))):r for r in csv.DictReader(f)}
    ids=[str(r['case_id']) for r in cases]
    if len(set(ids))!=len(ids):raise ValueError('Дублікати ID у seed')
    known=set(ids)
    keys=[]
    for p in pairs:
        a,b=str(p['left']),str(p['right'])
        if a not in known or b not in known or a==b: raise ValueError('Некоректні ID пари')
        keys.append(tuple(sorted((a,b))))
    if len(set(keys))!=len(keys):raise ValueError('Повторення пари у seed')
    created_cases=created_pairs=0
    with transaction.atomic():
        for obj in cases:
            _,created=LegalRecord.objects.get_or_create(case_id=obj['case_id'],defaults={
                'case_group':'',  # Pending actual proceeding number verification.
                'text':obj.get('text',''), 'facts':obj.get('facts',''),
                'procedure':obj.get('procedure',''), 'statute':obj.get('statute',''),
                'article':obj.get('article',''), 'part':obj.get('part',''),
                'law_version':obj.get('law_version',''), 'stage':'',
                'outcome':obj.get('outcome',''),'court':obj.get('court',''),
                'decision_date':obj.get('date') or None,'source_url':obj.get('source_url',''),
                'source_verified':False,'full_text_verified':False,'facts_verified':False,
                'is_synthetic':obj.get('kind')=='synthetic'})
            created_cases+=int(created)
        for (a,b) in keys:
            hint=suggestions.get((a,b),{})
            score=None
            try:
                if hint.get('similarity','').strip():
                    score=float(hint['similarity'])
                    if not 0<=score<=1: score=None
            except ValueError: pass
            _,created=LegalPair.objects.get_or_create(left_id=a,right_id=b,defaults={
                'similarity_hint':score,
                'priority':hint.get('priority','СЕРЕДНІЙ')[:20],
                'assistant_reason':hint.get('reason','')[:3000]})
            created_pairs+=int(created)
    return {'created_cases':created_cases,'created_pairs':created_pairs,
            'total_cases':LegalRecord.objects.count(),'total_pairs':LegalPair.objects.count()}


def progress():
    all_pairs=LegalPair.objects.select_related('left','right','reviewer').prefetch_related('votes').all()
    stats=Counter()
    for p in all_pairs:
        stats[p.status]+=1
        if p.vote_summary['votes']>0:stats['current_reviews']+=1
        if p.training_ready:stats['training_pairs']+=1
        summary=p.vote_summary
        stats['vote_'+summary['state']]+=1
        stats['total_votes']+=summary['votes']
        if p.label is not None and not p.current_review:stats['stale_reviews']+=1
    total=LegalRecord.objects.count()
    source=LegalRecord.objects.filter(source_verified=True).count()
    ready=sum(r.training_ready for r in LegalRecord.objects.select_related('verified_by').all())
    return {'cases':total,'pairs':all_pairs.count(),'source_verified':source,
            'training_ready_cases':ready,'training_ready_pairs':stats['training_pairs'],
            'current_reviews':stats['current_reviews'],'stale_reviews':stats['stale_reviews'],
            'pending':stats['pending'],'dual_agreed':stats['vote_agreed'],
            'dual_disputed':stats['vote_disputed'], 'dual_adjudicated':stats['vote_adjudicated'],
            'dual_waiting':stats['vote_need_two'], 'total_current_votes':stats['total_votes'],
            'similar':stats['similar'],
            'different':stats['different'],'unknown':stats['unknown']}


def get_training_objects(*, seed=42):
    pairs=list(LegalPair.objects.select_related('left','right','reviewer','left__verified_by','right__verified_by').prefetch_related('votes').all())
    eligible=[p for p in pairs if p.training_ready]
    if not eligible:
        raise ValueError('Немає жодної пари з ручною міткою та перевіреними двома оригіналами. Навчання заблоковано.')
    for p in eligible:
        if p.training_label==1 and p.left.stage.strip().casefold()!=p.right.stage.strip().casefold():
            raise ValueError(f'Зіставна пара {p.left_id}/{p.right_id} має різні стадії провадження; перевірте розмітку.')
    if len({p.training_label for p in eligible})<2:
        raise ValueError('Для навчання потрібні обидві мітки: 0 та 1 на перевірених парах.')
    ids={value for p in eligible for value in (p.left_id,p.right_id)}
    cases=list(LegalRecord.objects.filter(case_id__in=ids).select_related('verified_by').order_by('case_id'))
    if len({c.case_group for c in cases})<12:
        raise ValueError('Потрібно щонайменше 12 незалежних підтверджених проваджень.')
    diagnosis=split_preflight(
        {c.case_id:c.case_group for c in cases},
        [(p.left_id,p.right_id,p.training_label) for p in eligible], seed=seed)
    if not diagnosis['ready']:
        raise ValueError('Розподіл train/validation/test не готовий: '+ '; '.join(diagnosis['blockers']))
    return cases,eligible


def _case_as_ai(c):
    return {'case_id':c.case_id,'case_group':c.case_group,'kind':'real',
            'text':c.text,'facts':c.facts,'procedure':c.procedure,
            'statute':c.statute,'article':c.article,'part':c.part,'law_version':c.law_version,
            'stage':c.stage,
            'outcome':c.outcome,'date':c.decision_date.isoformat(),
            'court':c.court,'source_url':c.source_url,'source_verified':True,
            'human_reviewed': bool(c.training_ready)}


def _pair_as_ai(p):
    return {'left':p.left_id,'right':p.right_id,'label':p.training_label,
            'annotated_by':'independent_blind_review', 'kind':'real',
            'human_reviewed': bool(p.training_ready),
            'notes':'Згода незалежних рецензентів або окремий розгляд розбіжностей',
            'reviewed_at':datetime.now(timezone.utc).isoformat(),
            'left_digest':p.left_digest,'right_digest':p.right_digest}


def _atomic_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    try:
        with tmp.open('w',encoding='utf-8',newline='\n') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
            stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def export_for_training(folder=None, *, seed=42):
    cases,pairs=get_training_objects(seed=seed)
    directory=Path(folder) if folder else DEFAULT_EXPORT
    directory=directory.resolve()
    allowed_roots = [Path(settings.BASE_DIR).resolve(), DEFAULT_EXPORT.resolve()]
    if not any(directory.is_relative_to(root) for root in allowed_roots):
        raise ValueError('Експорт дозволений лише у папці проєкту або приватній папці ai_training')
    directory.mkdir(parents=True,exist_ok=True)
    # Snapshot in distinct folder to avoid overwriting a completed training dataset.
    snapshot=directory / ('snapshot-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    snapshot.mkdir()
    try:
        cases_file=snapshot/'cases.jsonl'; pairs_file=snapshot/'pairs.jsonl'
        _atomic_write(cases_file,[_case_as_ai(x) for x in cases])
        _atomic_write(pairs_file,[_pair_as_ai(x) for x in pairs])
        manifest={'cases':len(cases),'pairs':len(pairs),
                  'labels':dict(Counter(str(p.training_label) for p in pairs)),
                  'snapshot':snapshot.name,'seed':seed,
                  'split_preflight':split_preflight(
                      {c.case_id:c.case_group for c in cases},
                      [(p.left_id,p.right_id,p.training_label) for p in pairs],seed=seed),
                  'cases_sha256':hashlib.sha256(cases_file.read_bytes()).hexdigest(),
                  'pairs_sha256':hashlib.sha256(pairs_file.read_bytes()).hexdigest(),
                  'annotation_policy':'v7_independent_double_blind_or_external_adjudication',
                  'warning':'Verification flags are human declarations, not independent registry checks.'}
        (snapshot/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return snapshot,manifest
    except Exception:
        import shutil
        shutil.rmtree(snapshot,ignore_errors=True)
        raise


def latest_trained_model():
    """Only use a local model created by the training management command."""
    pointer=DEFAULT_EXPORT/'latest.json'
    if not pointer.is_file():return None
    try:
        info=json.loads(pointer.read_text(encoding='utf-8'))
        path=(DEFAULT_EXPORT/info['snapshot']/'model').resolve()
        if not path.is_relative_to(DEFAULT_EXPORT.resolve()) or not (path/'metadata.json').is_file():return None
        if not (path/'network_weights.pt').is_file() or not (path/'facts_vocab.json').is_file():return None
        snapshot=path.parent
        manifest=json.loads((snapshot/'manifest.json').read_text(encoding='utf-8'))
        for name in ('cases','pairs'):
            payload=(snapshot/f'{name}.jsonl')
            if not payload.is_file() or hashlib.sha256(payload.read_bytes()).hexdigest()!=manifest[f'{name}_sha256']:
                return None
        model_files=manifest.get('model_files_sha256')
        if not isinstance(model_files,dict) or not model_files:return None
        for name,expected in model_files.items():
            if name not in {'network_weights.pt','metadata.json','facts_vocab.json','facts_idf.npy',
                            'procedure_vocab.json','procedure_idf.npy','split.json','evaluation.json'}:
                return None
            file=path/name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
                return None
        metadata=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('dataset_type')!='self_declared_source_verified_real':return None
        return path
    except (ValueError,KeyError,TypeError,OSError):return None


def compare_using_trained_model(pair):
    if not pair.left.training_ready or not pair.right.training_ready:
        raise ValueError('Модель оцінює тільки пари з підтвердженими текстами та фактами.')
    if pair.left.stage.strip().casefold()!=pair.right.stage.strip().casefold():
        return {'status':'incompatible','reasons':['Відмінні процесуальні стадії. Модель не оцінює цю пару.'], 'model_score':None}
    from jurimetrics_ai.records import Case
    from jurimetrics_ai.legal_compatibility import legal_gate
    from jurimetrics_ai.custom_engine.inference import rank_candidates
    from legal_ai.custom_service import model_directory
    a=Case.from_dict(_case_as_ai(pair.left))
    b=Case.from_dict(_case_as_ai(pair.right))
    state, reasons = legal_gate(a, b)
    if state != 'eligible':
        return {'status': state, 'reasons': reasons, 'model_score': None}
    values = rank_candidates(a.facts, [(b.case_id, b.facts)], model_directory())
    if not values:
        raise ValueError('Власної моделі з прийнятною незалежною оцінкою немає. Виконайте ai_prepare_dataset та ai_train_custom на перевірених даних.')
    return {'status': 'eligible', 'model_score': float(values[0][1]),
            'reasons': ['Власний JuriMetrics BiGRU encoder; дослідницький бал, не юридична ймовірність.']}


def custom_model_available():
    from jurimetrics_ai.custom_engine.inference import engine_status
    from legal_ai.custom_service import model_directory
    return engine_status(model_directory())['ready']
