"""Reproducible local pair training; test cases never drive optimization or vocabulary."""
from collections import defaultdict
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import json
import math
import random
import time
import tracemalloc
from .config import EngineConfig
from .dataset import load_dataset,split_groups
from .evaluator import BM25,classification_metrics,retrieval_metrics,keyword_similarity
from .fact_extractor import pair_fact_features
from .vocabulary import Vocabulary


def predict(model,vocabulary,config,left_texts,right_texts,device='cpu'):
    import torch
    from .neural_network import batch_tokens
    if len(left_texts)!=len(right_texts):
        raise ValueError('Mismatched pair batches')
    model.eval()
    values=[]
    with torch.no_grad():
        for start in range(0,len(left_texts),32):
            a,b=left_texts[start:start+32],right_texts[start:start+32]
            features=torch.tensor([pair_fact_features(x,y) for x,y in zip(a,b)],dtype=torch.float32,device=device)
            output=model(batch_tokens(a,vocabulary,config.max_length,device),batch_tokens(b,vocabulary,config.max_length,device),features)
            values.extend(torch.sigmoid(output).cpu().tolist())
    return values


def _scores(model,vocabulary,config,cases,pairs,baseline,device='cpu'):
    left=[cases[p.left].facts for p in pairs]
    right=[cases[p.right].facts for p in pairs]
    neural=predict(model,vocabulary,config,left,right,device)
    lexical=[baseline.score(a,b) for a,b in zip(left,right)]
    lexical=[x/(x+1) for x in lexical]
    return {'keyword':[keyword_similarity(a,b) for a,b in zip(left,right)],'bm25':lexical,'neural':neural,
            'hybrid':[(a+b)/2 for a,b in zip(lexical,neural)]}


def evaluate_model(model,vocabulary,config,cases,pairs,baseline,thresholds=None,device='cpu'):
    if not pairs:
        raise ValueError('No held-out annotated pairs')
    own_tracing=not tracemalloc.is_tracing()
    if own_tracing:tracemalloc.start()
    def rss_bytes():
        try:
            import psutil
            return psutil.Process().memory_info().rss
        except (ImportError,OSError):
            return None
    rss_before=rss_bytes()
    start=time.perf_counter()
    scores=_scores(model,vocabulary,config,cases,pairs,baseline,device)
    duration=time.perf_counter()-start
    rss_after=rss_bytes()
    _,peak=tracemalloc.get_traced_memory()
    if own_tracing:tracemalloc.stop()
    labels=[p.label for p in pairs]
    results={}
    for method,values in scores.items():
        by_query=defaultdict(list)
        for p,value in zip(pairs,values):
            by_query[p.left].append((p.right,p.label,value))
            by_query[p.right].append((p.left,p.label,value))
        ranks=[]
        for query,rows in by_query.items():
            relevant=[r[0] for r in rows if r[1]]
            if relevant:
                ranked=[r[0] for r in sorted(rows,key=lambda r:(-r[2],r[0]))]
                ranks.append(retrieval_metrics(ranked,relevant,k=10))
        retrieval={key:sum(r[key] for r in ranks)/len(ranks) if ranks else None for key in ('precision_at_k','recall_at_k','mrr','ndcg_at_k')}
        results[method]={'classification':classification_metrics(labels,values,(thresholds or {}).get(method,.5)),
                         'retrieval':retrieval,'queries_with_positive_judgments':len(ranks),'retrieval_k':10}
    return {'methods':results,'latency_seconds':duration,'seconds_per_pair':duration/len(pairs),
            'rss_before_bytes':rss_before,'rss_after_bytes':rss_after,
            'rss_delta_bytes':rss_after-rss_before if rss_after is not None and rss_before is not None else None,
            'rss_scope':'Whole process resident memory sampled before/after; not a native peak',
            'python_peak_memory_bytes':peak,'memory_scope':'Python allocations; native tensor allocator excluded',
            'retrieval_scope':'Only annotated candidate pairs; unjudged documents excluded, not full-corpus retrieval',
            'n_pairs':len(pairs)}


def train(cases_path,pairs_path,output_dir,*,epochs=40,seed=42,allow_synthetic=False,batch_size=16,
          patience=6,learning_rate=.002,device='cpu',config=None):
    if not 1 <= epochs <= 1000 or not 1 <= batch_size <= 256 or not 1 <= patience <= 100 or not 0 < learning_rate <= .1:
        raise ValueError('Invalid training bounds')
    # Validate provenance before importing any optional ML runtime.
    cases,pairs,digest=load_dataset(cases_path,pairs_path,allow_synthetic=allow_synthetic)
    split,allocation,crossing=split_groups(cases,pairs,seed,minimum_groups=6 if allow_synthetic else 12)
    import torch
    from torch.nn import functional as F
    from .checkpoint import save_checkpoint
    from .neural_network import SiameseLegalNetwork,batch_tokens
    if device not in ('cpu','cuda') or device=='cuda' and not torch.cuda.is_available():
        raise ValueError('Requested device is unavailable')
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    config=(config or EngineConfig()).validate()
    training_texts=[c.facts for c in cases.values() if allocation[c.case_group]=='train']
    vocabulary=Vocabulary.fit(training_texts)
    model=SiameseLegalNetwork(len(vocabulary),config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.001)
    baseline=BM25(training_texts)
    history=[]
    best_state=None
    best_loss=math.inf
    wait=0
    best_epoch=0
    rng=random.Random(seed)
    for epoch in range(1,epochs+1):
        model.train()
        indices=list(range(len(split['train'])))
        rng.shuffle(indices)
        total=0.
        for start in range(0,len(indices),batch_size):
            batch=[split['train'][i] for i in indices[start:start+batch_size]]
            left=[cases[p.left].facts for p in batch]
            right=[cases[p.right].facts for p in batch]
            a=batch_tokens(left,vocabulary,config.max_length,device)
            b=batch_tokens(right,vocabulary,config.max_length,device)
            features=torch.tensor([pair_fact_features(x,y) for x,y in zip(left,right)],dtype=torch.float32,device=device)
            labels=torch.tensor([p.label for p in batch],dtype=torch.float32,device=device)
            optimizer.zero_grad()
            logits=model(a,b,features)
            # Shared encoder gets supervised distance gradients as well as pair-head gradients.
            cosine=(model.encode(a)*model.encode(b)).sum(1)
            contrastive=(labels*(1-cosine).pow(2)+(1-labels)*F.relu(cosine-.2).pow(2)).mean()
            loss=F.binary_cross_entropy_with_logits(logits,labels)+.3*contrastive
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        validation=split['validation']
        predicted=predict(model,vocabulary,config,[cases[p.left].facts for p in validation],[cases[p.right].facts for p in validation],device)
        val_loss=-sum(p.label*math.log(max(s,1e-8))+(1-p.label)*math.log(max(1-s,1e-8)) for p,s in zip(validation,predicted))/len(validation)
        history.append({'epoch':epoch,'training_loss':total/len(indices),'validation_bce':val_loss})
        if val_loss < best_loss-1e-5:
            best_loss,best_epoch,wait=val_loss,epoch,0
            best_state=deepcopy(model.state_dict())
        else:
            wait+=1
            if wait>=patience:break
    model.load_state_dict(best_state)
    # Threshold selection uses validation only for every comparator, never the test set.
    valid_scores=_scores(model,vocabulary,config,cases,split['validation'],baseline,device)
    valid_labels=[p.label for p in split['validation']]
    thresholds={}
    for method,scores in valid_scores.items():
        candidates=[i/20 for i in range(1,20)]
        thresholds[method]=max(candidates,key=lambda t:(classification_metrics(valid_labels,scores,t)['f1'],-abs(t-.5)))
    test=evaluate_model(model,vocabulary,config,cases,split['test'],baseline,thresholds,device)
    validation=evaluate_model(model,vocabulary,config,cases,split['validation'],baseline,thresholds,device)
    methods=test['methods']
    beats_baseline=(methods['neural']['classification']['f1']>=methods['bm25']['classification']['f1']
                    and methods['hybrid']['retrieval']['ndcg_at_k']>=methods['bm25']['retrieval']['ndcg_at_k'])
    improves=(methods['neural']['classification']['f1']>methods['bm25']['classification']['f1']
              or methods['hybrid']['retrieval']['ndcg_at_k']>methods['bm25']['retrieval']['ndcg_at_k'])
    eligible=not allow_synthetic and len(split['test'])>=20 and beats_baseline and improves
    report={'dataset_sha256':digest,'dataset_type':'synthetic_smoke' if allow_synthetic else 'human_reviewed_real',
            'seed':seed,'split_sizes':{k:len(v) for k,v in split.items()},'case_group_allocation':allocation,
            'discarded_cross_partition_pairs':crossing,'vocabulary_training_only':True,'history':history,'best_epoch':best_epoch,
            'early_stopped':len(history)<epochs,'thresholds':thresholds,'validation':validation,'test':test,
            'inference_eligible':eligible,'scientific_ready':eligible,'primary_mode':'hybrid' if eligible else 'lexical',
            'eligibility_reason':'Reviewed held-out evaluation meets baseline' if eligible else 'Synthetic smoke, insufficient test pairs, or neural metrics below baseline',
            'warnings':['Metadata flags require genuine external review; software cannot authenticate a reviewer.',
                        'Scores are not calibrated legal probabilities. No court outcome enters encoder or fact features.',
                        'A held-out test comparison is not external validation; selection should be confirmed on a new corpus.']}
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    version=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+digest[:10]
    folder=output/version
    model=model.cpu()
    save_checkpoint(folder,model,vocabulary,config,report)
    report['checkpoint_path']=str(folder)
    (folder/'training_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    promote=True
    if allow_synthetic and (output/'latest.json').exists():
        try:
            from .checkpoint import read_manifest
            _,active=read_manifest(output)
            promote=active.get('dataset_type')!='human_reviewed_real'
        except (ValueError,OSError,KeyError,TypeError):
            promote=False
    if promote:
        pointer=output/'latest.json.tmp'
        pointer.write_text(json.dumps({'checkpoint':version}),encoding='utf-8')
        pointer.replace(output/'latest.json')
    return report
