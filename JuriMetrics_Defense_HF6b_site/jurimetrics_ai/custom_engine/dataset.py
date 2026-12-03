"""JSONL/CSV provenance validation and disjoint case-family partitions."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import random
from urllib.parse import urlsplit
from jurimetrics_ai.records import Case, Annotation, read_jsonl, MAX_FILE_BYTES


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() != '.csv':
        return read_jsonl(path, max_records=100_000)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('Dataset is too large')
    with path.open(encoding='utf-8-sig', newline='') as src:
        result = list(csv.DictReader(src))
    if len(result) > 100_000:
        raise ValueError('Too many rows')
    for row in result:
        for key in ('source_verified', 'human_reviewed'):
            if key in row:
                if row[key].lower() not in ('true','false','1','0',''):
                    raise ValueError(f'Invalid boolean {key}')
                row[key] = row[key].lower() in ('true','1')
        if 'label' in row:
            if row['label'] not in ('0','1'):
                raise ValueError('Invalid binary label')
            row['label'] = int(row['label'])
    return result


def load_dataset(cases_path, pairs_path, *, allow_synthetic=False):
    from jurimetrics_ai.legal24.synthetic_guard import forbid_synthetic
    forbid_synthetic(allow_synthetic, 'custom_engine.load_dataset(allow_synthetic=True)')
    raw_cases, raw_pairs = read_rows(cases_path), read_rows(pairs_path)
    cases, pairs, seen = {}, [], set()
    for row in raw_cases:
        case = Case.from_dict(row)
        if case.case_id in cases:
            raise ValueError(f'Duplicate decision: {case.case_id}')
        if not case.facts:
            raise ValueError(f'{case.case_id}: explicit factual narrative is required; outcomes are not encoder input')
        if allow_synthetic:
            if case.kind != 'synthetic':
                raise ValueError('Smoke mode accepts only synthetic cases')
        elif not case.provenance_ok or row.get('human_reviewed') is not True:
            raise ValueError('Real training requires verified sources and explicit human_reviewed=true; no labels are invented')
        cases[case.case_id] = case
    for row in raw_pairs:
        pair = Annotation.from_dict(row)
        if pair.left not in cases or pair.right not in cases:
            raise ValueError('Annotation references missing decision')
        key = tuple(sorted((pair.left, pair.right)))
        if key in seen:
            raise ValueError('Duplicate or contradictory pair annotation')
        seen.add(key)
        if allow_synthetic:
            if pair.kind != 'synthetic':
                raise ValueError('Smoke mode accepts only synthetic labels')
        elif (pair.kind != 'real' or row.get('human_reviewed') is not True
              or pair.annotated_by.casefold() in ('synthetic_generator','unknown','auto','model','')):
            raise ValueError('Real labels require a human reviewer and human_reviewed=true')
        pairs.append(pair)
    if not cases or not pairs:
        raise ValueError('Insufficient data: nonempty factual cases and reviewed pairs are required')
    payload = {'cases':raw_cases, 'pairs':raw_pairs}
    digest = sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()
    return cases, pairs, digest


def split_groups(cases, pairs, seed=42, *, minimum_groups=12):
    groups = sorted({c.case_group for c in cases.values()})
    if len(groups) < minimum_groups:
        raise ValueError(f'Insufficient independent case groups: need at least {minimum_groups}, got {len(groups)}')
    random.Random(seed).shuffle(groups)
    n = max(1, round(len(groups)*.2))
    allocation = {g: 'test' if i < n else 'validation' if i < 2*n else 'train' for i,g in enumerate(groups)}
    split, crossing = {'train':[], 'validation':[], 'test':[]}, 0
    for pair in pairs:
        left, right = allocation[cases[pair.left].case_group], allocation[cases[pair.right].case_group]
        if left == right:
            split[left].append(pair)
        else:
            crossing += 1
    # Detect duplicates across family IDs, a common source of evaluation leakage.
    texts = {}
    for case in cases.values():
        from .preprocessing import normalize_text
        key = normalize_text(case.facts)
        partition = allocation[case.case_group]
        if key in texts and texts[key] != partition:
            raise ValueError('Identical factual narratives occur across splits; correct case_group assignments')
        texts[key] = partition
    for name, subset in split.items():
        if {p.label for p in subset} != {0,1}:
            raise ValueError(f'Insufficient {name} pairs: both positive and negative annotations are required after group split')
    return split, allocation, crossing


def prepare_dataset(cases_path, pairs_path, output_dir, *, seed=42, allow_synthetic=False):
    cases, pairs, digest = load_dataset(cases_path,pairs_path,allow_synthetic=allow_synthetic)
    split, allocation, crossing = split_groups(cases,pairs,seed,minimum_groups=6 if allow_synthetic else 12)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = {'schema':1,'seed':seed,'dataset_sha256':digest,'dataset_type':'synthetic_smoke' if allow_synthetic else 'human_reviewed_real',
                'case_group_allocation':allocation,'split_sizes':{k:len(v) for k,v in split.items()},'discarded_cross_group_pairs':crossing,
                'case_ids':sorted(cases),'no_human_verification_implied_by_flags':True}
    target = dest/'dataset_manifest.json'
    if target.exists():
        old = json.loads(target.read_text(encoding='utf-8'))
        if old != manifest:
            raise ValueError('Output contains another dataset version; choose a new output directory')
    else:
        target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
