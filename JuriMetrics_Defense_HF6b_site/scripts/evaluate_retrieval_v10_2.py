"""Command-line offline evaluation: Python scripts/evaluate_retrieval_v10_2.py --help"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from jurimetrics_ai.retrieval_v10 import RetrievalIndex
from jurimetrics_ai.evaluation_v10_2 import evaluate_retrieval


def load_jsonl(path: Path, limit: int):
    if not path.is_file() or path.stat().st_size > 48*1024*1024:
        raise ValueError(f'Missing or oversized input: {path}')
    out=[]
    for lineno,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if line.strip():
            try:out.append(json.loads(line))
            except json.JSONDecodeError as e:raise ValueError(f'{path.name} line {lineno}: malformed JSON') from e
        if len(out)>limit:raise ValueError(f'{path.name}: record limit exceeded')
    return out


def main():
    parser=argparse.ArgumentParser(description='Evaluate retrieval using independently annotated query-relevance labels (no training).')
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--queries',type=Path,required=True)
    parser.add_argument('--scope',choices=('synthetic','preliminary','verified'),required=True)
    parser.add_argument('--backend', choices=('lexical','e5','both'),default='lexical')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'models'/'semantic_e5')
    parser.add_argument('--output',type=Path,default=ROOT/'data'/'quality_reports'/'retrieval_eval_v10_2.json')
    args=parser.parse_args()
    try:
        rows=load_jsonl(args.cases,25_000)
        qs=load_jsonl(args.queries,5_000)
        ix=RetrievalIndex.build(rows,scope=args.scope,backend='lexical')
        baseline=evaluate_retrieval(ix,qs)
        report=baseline
        if args.backend in ('e5','both'):
            semantic=RetrievalIndex.build(rows,scope=args.scope,backend='e5',model_dir=args.model_dir)
            neural=evaluate_retrieval(semantic,qs,model_dir=args.model_dir)
            if args.backend=='e5':
                report=neural
            else:
                report={'schema':'jurimetrics_retrieval_comparison_v10_2',
                        'corpus_size':len(ix.rows),'query_count':len(qs),'scope':args.scope,
                        'lexical':baseline,'e5':neural,
                        'delta_e5_minus_lexical':{
                            k:round(neural['metrics_macro'][k]-baseline['metrics_macro'][k],6)
                            for k in baseline['metrics_macro']},
                        'caution':'Both models evaluated on exactly the same user-provided independent qrels; no training performed.'}

        path=args.output.resolve()
        # Prevent accidental arbitrary overwrites on a user's PC.
        allowed=(ROOT/'data'/'quality_reports').resolve()
        if not path.is_relative_to(allowed) or path.suffix.lower()!='.json':
            raise ValueError(f'Output must be a JSON file inside {allowed}')
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name('.'+path.name+'.tmp')
        temp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        temp.replace(path)
        print(json.dumps({'status':'OK','output':str(path),'scope':args.scope,
                          'queries':report['query_count'],'metrics':report.get('metrics_macro',{'comparison':report.get('delta_e5_minus_lexical',{})}),
                          'caution':report['caution']},ensure_ascii=False,indent=2))
    except (ValueError,OSError,TypeError,KeyError,RuntimeError) as e:
        parser.exit(2,f'ERROR: {e}\n')

if __name__=='__main__':main()
