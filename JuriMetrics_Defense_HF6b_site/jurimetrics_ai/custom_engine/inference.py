"""Offline inference. Missing, synthetic, unevaluated or inferior models use honest lexical fallback."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import os
from .checkpoint import read_manifest,verify_checkpoint_files
from .evaluator import BM25
from .fact_extractor import extract_facts


def default_model_dir():
    explicit=os.environ.get('JURIMETRICS_CUSTOM_MODEL_DIR')
    if explicit:return Path(explicit)
    try:
        from django.conf import settings
        value=getattr(settings,'JURIMETRICS_CUSTOM_MODEL_DIR',None) if settings.configured else None
        if value:return Path(value)
        home=(getattr(settings,'JURIMETRICS_DATA_HOME',None) or getattr(settings,'DATA_HOME',None)) if settings.configured else None
        if home:return Path(home)/'custom_engine'
    except (ImportError,RuntimeError):
        pass
    if os.environ.get('JURIMETRICS_DESKTOP_HOME'):
        return Path(os.environ['JURIMETRICS_DESKTOP_HOME'])/'custom_engine'
    # No repository data/model folder is silently reused as a private desktop model.
    return Path(os.environ.get('LOCALAPPDATA',Path.home()/'.local'/'share'))/'JuriMetricsDesktop'/'custom_engine'


def engine_status(model_dir=None):
    folder=Path(model_dir) if model_dir is not None else default_model_dir()
    status={'evaluation_scope':'internal_group_heldout_only; external expert validation unconfirmed','ready':False,'trained':False,'scientific_ready':False,'mode':'lexical','model_dir':str(folder),
            'reason':'No locally trained custom checkpoint; lexical baseline is active'}
    try:
        resolved,manifest=read_manifest(folder)
        status['trained']=manifest.get('trained') is True
        status['dataset_type']=manifest['dataset_type']
        if manifest['dataset_type']!='human_reviewed_real':
            status['reason']='Synthetic smoke checkpoint is excluded from production inference'
        elif manifest.get('inference_eligible') is not True:
            status['reason']=manifest.get('eligibility_reason','Checkpoint lacks independent held-out evaluation')
        elif importlib.util.find_spec('torch') is None:
            status['reason']='PyTorch is not installed; lexical baseline is active'
        else:
            verify_checkpoint_files(resolved,manifest)
            status.update(ready=True,scientific_ready=True,mode='hybrid',reason='Local from-scratch encoder; reviewed held-out evaluation meets baseline')
    except (OSError,ValueError,KeyError,TypeError) as exc:
        if folder.exists():
            status['reason']=f'Checkpoint unavailable: {type(exc).__name__}; lexical baseline is active'
    return status


def rank_candidates(query,candidates,model_dir=None):
    """Return learned pair scores only for eligible checkpoints. Never downloads artifacts."""
    status=engine_status(model_dir)
    if not status['ready'] or not candidates:return []
    try:
        from .checkpoint import load_checkpoint
        from .trainer import predict
        import torch
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model,vocabulary,config,_=load_checkpoint(status['model_dir'])
        ids,texts=zip(*candidates)
        values=predict(model,vocabulary,config,[query]*len(texts),list(texts))
        return sorted(zip(ids,values),key=lambda item:(-item[1],str(item[0])))
    except (ImportError,OSError,ValueError,RuntimeError,KeyError,TypeError):
        return []


class Engine:
    def __init__(self,model_dir=None):
        self.model_dir=model_dir

    def status(self):return engine_status(self.model_dir)

    def search(self,query,documents,limit=20):
        if not 1 <= limit <= 1000:raise ValueError('Invalid result limit')
        facts=extract_facts(query)
        documents=[d for d in documents if d.get('text','').strip()]
        baseline=BM25([d['text'] for d in documents])
        neural=dict(rank_candidates(query,[(d['id'],d['text']) for d in documents],self.model_dir))
        rows=[]
        for document in documents:
            raw=baseline.score(query,document['text'])
            lexical=raw/(raw+1)
            score=(lexical+neural[document['id']])/2 if document['id'] in neural else lexical
            if score>0:
                rows.append({'id':document['id'],'score':score,'lexical_score':lexical,'neural_score':neural.get(document['id']),
                             'explanation':'BM25 lexical overlap + trained local encoder' if neural else 'BM25 lexical baseline'})
        rows.sort(key=lambda row:(-row['score'],str(row['id'])))
        return {'mode':'hybrid' if neural else 'lexical','results':rows[:limit],'reason':self.status()['reason'],
                'corpus_size':len(documents),'facts':facts}
