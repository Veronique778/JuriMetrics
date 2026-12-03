"""Measured classification, retrieval, calibration and evidence extraction metrics."""
import math
from collections import Counter
from .tokenizer import tokenize


def classification_metrics(labels, scores, threshold=.5):
    if len(labels) != len(scores) or not labels:
        raise ValueError('Nonempty aligned labels and scores required')
    if any(type(y) is not int or y not in (0,1) for y in labels):
        raise ValueError('Expected binary integer labels')
    if any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError('Expected finite scores in [0,1]')
    tp = sum(y == 1 and s >= threshold for y,s in zip(labels,scores))
    fp = sum(y == 0 and s >= threshold for y,s in zip(labels,scores))
    fn = sum(y == 1 and s < threshold for y,s in zip(labels,scores))
    tn = len(labels)-tp-fp-fn
    precision, recall = tp/max(tp+fp,1), tp/max(tp+fn,1)
    bins = []
    for i in range(10):
        indices = [j for j,s in enumerate(scores) if i/10 <= s and (s < (i+1)/10 or i==9)]
        if indices:
            confidence = sum(scores[j] for j in indices)/len(indices)
            frequency = sum(labels[j] for j in indices)/len(indices)
            bins.append({'lower':i/10, 'n':len(indices), 'mean_score':confidence, 'positive_frequency':frequency})
    return {'n':len(labels),'precision':precision,'recall':recall,'f1':2*precision*recall/max(precision+recall,1e-15),
            'accuracy':(tp+tn)/len(labels),'confusion_matrix':[[tn,fp],[fn,tp]],
            'brier':sum((s-y)**2 for y,s in zip(labels,scores))/len(labels),
            'ece':sum(b['n']*abs(b['mean_score']-b['positive_frequency']) for b in bins)/len(labels),
            'calibration_bins':bins,'threshold':threshold,'score_is_calibrated_probability':False}


def retrieval_metrics(ranked_ids, relevant_ids, k=10):
    if k < 1 or len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError('Positive K and unique candidate IDs required')
    relevant = set(relevant_ids)
    if not relevant:
        return {'precision_at_k':None,'recall_at_k':None,'mrr':None,'ndcg_at_k':None,'k':k,'reason':'No positive relevance judgments'}
    hits = [int(i in relevant) for i in ranked_ids[:k]]
    dcg = sum(hit/math.log2(i+2) for i,hit in enumerate(hits))
    ideal = sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    first = next((i+1 for i,c in enumerate(ranked_ids) if c in relevant),None)
    return {'precision_at_k':sum(hits)/k, 'recall_at_k':sum(hits)/len(relevant),
            'mrr':1/first if first else 0.,'ndcg_at_k':dcg/ideal,'k':k}


def fact_metrics(extracted, gold):
    """Evaluate annotated fact states; unknown gold entries are omitted, never guessed."""
    if len(extracted) != len(gold):
        raise ValueError('Mismatched gold and extracted fact documents')
    tp=fp=fn=0
    for actual, expected in zip(extracted,gold):
        for key, value in expected.items():
            if type(value) is not bool:
                continue
            pred = actual.get(key,{}).get('value')
            tp += pred is value
            fp += pred is not None and pred is not value
            fn += pred is not value
    precision,recall=tp/max(tp+fp,1),tp/max(tp+fn,1)
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/max(precision+recall,1e-15),'tp':tp,'fp':fp,'fn':fn}


class BM25:
    """Explicit lexical baseline; token statistics are fitted on training facts only."""
    def __init__(self,texts):
        documents = [tokenize(t) for t in texts]
        self.n = len(documents)
        self.avg_length = sum(map(len,documents))/max(self.n,1)
        self.df = Counter(t for doc in documents for t in set(doc))

    def score(self, query, document):
        words = tokenize(document)
        counts=Counter(words)
        score=0.
        for word in set(tokenize(query)):
            count=counts[word]
            if count:
                # Unseen terms receive no training-derived evidential weight.
                df=self.df.get(word,0)
                if df:
                    idf=math.log(1+(self.n-df+.5)/(df+.5))
                    score+=idf*count*2.2/(count+1.2*(.25+.75*len(words)/max(self.avg_length,1)))
        return score


def keyword_similarity(left,right):
    a,b=set(tokenize(left)),set(tokenize(right))
    return len(a&b)/max(len(a|b),1)


def evaluate_checkpoint(model_dir,cases_path,pairs_path):
    from .checkpoint import load_checkpoint
    from .dataset import load_dataset,split_groups
    from .trainer import evaluate_model
    model,vocab,config,manifest=load_checkpoint(model_dir)
    synthetic=manifest['dataset_type']=='synthetic_smoke'
    cases,pairs,digest=load_dataset(cases_path,pairs_path,allow_synthetic=synthetic)
    if digest != manifest['dataset_sha256']:
        raise ValueError('Dataset version differs from frozen checkpoint test partition')
    split,allocation,_=split_groups(cases,pairs,manifest['seed'],minimum_groups=6 if synthetic else 12)
    texts=[c.facts for c in cases.values() if allocation[c.case_group]=='train']
    baseline=BM25(texts)
    report=evaluate_model(model,vocab,config,cases,split['test'],baseline,manifest.get('thresholds'))
    report['dataset_type']=manifest['dataset_type']
    report['partition']='held_out_test'
    report['scientific_claim']='synthetic_smoke_only' if synthetic else 'self_declared_reviewed_data_only'
    return report
