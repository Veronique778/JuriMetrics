"""CLI: python -m jurimetrics_ai --help"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import LegalAI, analyze, train
from .records import Case, clean_prose, extract_facts, load_cases, metadata_hint, redact


def pretty(item):
    print(json.dumps(item, indent=2, ensure_ascii=False))


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m jurimetrics_ai", description="JuriMetrics text-based, research-only Legal AI v0.2")
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train", help="Train on explicitly annotated pairs (real data checked by default)")
    tr.add_argument("--cases", type=Path, required=True)
    tr.add_argument("--pairs", type=Path, required=True)
    tr.add_argument("--output", type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=90)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--semantic-model", help="Local SentenceTransformers model directory, optional")

    co = sub.add_parser("compare", help="Explain and score an eligible pair of cases")
    co.add_argument("--cases", type=Path, required=True)
    co.add_argument("--model", type=Path, required=True)
    co.add_argument("--left", required=True)
    co.add_argument("--right", required=True)
    co.add_argument("--semantic-model")

    se = sub.add_parser("search", help="Search same-statute, same-version candidates in a local JSONL corpus")
    se.add_argument("--cases", type=Path, required=True)
    se.add_argument("--model", type=Path, required=True)
    q = se.add_mutually_exclusive_group(required=True)
    q.add_argument("--case-id")
    q.add_argument("--query-json", type=Path, help="Single case JSON object, no HTML")
    se.add_argument("--top", type=int, default=5)
    se.add_argument("--semantic-model")

    an = sub.add_parser("analyze", help="Descriptive statistics (verified real records only)")
    an.add_argument("--cases", type=Path, required=True)
    for key in ("statute", "article", "part", "law-version"):
        an.add_argument(f"--{key}", required=True)

    ex = sub.add_parser("extract", help="Preview heuristic metadata/facts extraction from local UTF-8 text")
    ex.add_argument("--file", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == "train":
            pretty(train(args.cases, args.pairs, args.output, epochs=args.epochs, seed=args.seed,
                         semantic_model=args.semantic_model))
        elif args.command in ("compare", "search"):
            cases = load_cases(args.cases)
            ai = LegalAI(args.model, semantic_model=args.semantic_model)
            ai.prepare(cases)
            if args.command == "compare":
                if args.left not in cases or args.right not in cases or args.left == args.right:
                    raise ValueError("Choose two different existing case IDs")
                pretty(ai.compare(cases[args.left], cases[args.right]))
            elif args.case_id:
                if args.case_id not in cases:
                    raise ValueError("Unknown query case ID")
                pretty(ai.search(cases[args.case_id], cases, top_k=args.top))
            else:
                if args.query_json.stat().st_size > 100_000:
                    raise ValueError("Query JSON exceeds 100kB")
                query = Case.from_dict(json.loads(args.query_json.read_text(encoding="utf-8")))
                if query.case_id in cases:
                    raise ValueError("External query must use a unique case ID")
                pretty(ai.search(query, cases, top_k=args.top))
        elif args.command == "analyze":
            pretty(analyze(load_cases(args.cases), statute=args.statute, article=args.article,
                           part=args.part, law_version=args.law_version))
        elif args.command == "extract":
            if args.file.stat().st_size > 300_000:
                raise ValueError("Plain text input exceeds 300kB")
            contents = clean_prose(args.file.read_text(encoding="utf-8"))
            pretty({"metadata_hints_unverified": metadata_hint(contents),
                    "facts_excerpt_unverified": redact(extract_facts(contents)[:500]),
                    "warning": "Rule-based text extraction only; law version is NOT inferred."})
    except (ValueError, FileNotFoundError, KeyError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
