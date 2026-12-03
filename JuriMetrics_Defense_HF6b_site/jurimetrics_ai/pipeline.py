"""Leakage-aware supervised research pipeline and guarded similarity search."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import math
import random

import numpy as np
import torch

from .features import FEATURE_NAMES, FeatureEngine, legal_gate
from .network import LegalSimilarityNet, metrics, probabilities, train_network
from .records import Annotation, Case, load_annotations, load_cases
from .scientific import evaluate_test_pairs, write_report

MODEL_VERSION = "0.2.0"


def split_by_case_group(cases: dict[str, Case], pairs: list[Annotation], seed: int = 42):
    """No family of related decisions appears in multiple evaluation partitions."""
    groups = sorted({c.case_group for c in cases.values()})
    if len(groups) < 12:
        raise ValueError("Need >=12 distinct case_groups for meaningful non-overlapping train/validation/test partitions")
    random.Random(seed).shuffle(groups)
    n_test = max(2, round(0.20 * len(groups)))
    n_val = max(2, round(0.20 * len(groups)))
    allocation = {g: "test" for g in groups[:n_test]}
    allocation.update({g: "validation" for g in groups[n_test:n_test + n_val]})
    allocation.update({g: "train" for g in groups[n_test + n_val:]})
    split = {"train": [], "validation": [], "test": []}
    crossing = 0
    for p in pairs:
        left = allocation[cases[p.left].case_group]
        right = allocation[cases[p.right].case_group]
        if left == right:
            split[left].append(p)
        else:
            crossing += 1
    if not split["train"] or not split["test"]:
        raise ValueError("Too few within-partition annotated pairs; annotate more independent cases")
    if len({p.label for p in split["train"]}) != 2:
        raise ValueError("Training partition needs both comparable and non-comparable examples")
    return split, allocation, crossing


def pair_arrays(engine: FeatureEngine, cases: dict[str, Case], pairs: list[Annotation]):
    x = np.vstack([engine.vector(cases[p.left], cases[p.right]) for p in pairs]).astype(np.float32)
    y = np.asarray([p.label for p in pairs], dtype=np.float32)
    return x, y


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _fingerprint(cases: dict[str, Case], pairs: list[Annotation]) -> str:
    records = [(p.left, p.right, p.label, p.annotated_by) for p in pairs]
    cases_data = [(c.case_id, c.case_group, c.statute, c.article, c.part, c.law_version, c.stage, c.facts, c.procedure) for c in cases.values()]
    return sha256(json.dumps([sorted(records), sorted(cases_data)], ensure_ascii=False).encode("utf-8")).hexdigest()


def _baseline_thresholds(engine, cases, split):
    """Choose lexical cutoff on validation only; never tune on the test sample."""
    valid = split.get('validation', [])
    if not valid:
        return {'facts_tfidf': 0.5, 'procedure_tfidf': 0.5}, 'fixed_0.5_no_validation_pairs'
    x, y = pair_arrays(engine, cases, valid)
    out = {}
    for name, idx in (('facts_tfidf', 0), ('procedure_tfidf', 1)):
        candidates = [round(i * 0.05, 2) for i in range(1, 20)]
        ranked = [(metrics(y, x[:, idx], threshold=t)['f1'], -abs(t - .5), t) for t in candidates]
        out[name] = max(ranked)[2]
    return out, 'validation_only'


def train(cases_path: Path, pairs_path: Path, dest: Path, *, epochs=90, seed=42, allow_demo=False,
          semantic_model: str | None = None, class_weight_search: bool = True) -> dict:
    if epochs < 1 or epochs > 1000:
        raise ValueError("epochs must be between 1 and 1000")
    from jurimetrics_ai.legal24.synthetic_guard import forbid_synthetic
    forbid_synthetic(allow_demo, 'pipeline.train(allow_demo=True)')
    cases = load_cases(cases_path)
    pairs = load_annotations(pairs_path, cases)
    if allow_demo:
        if not all(c.kind == "synthetic" for c in cases.values()) or not all(p.kind == "synthetic" for p in pairs):
            raise ValueError("--allow-demo accepts ONLY synthetic data; cannot bypass real-data provenance rules")
    else:
        if not all(c.provenance_ok for c in cases.values()):
            raise ValueError("Real training requires kind=real, source_verified=true and HTTPS source URL on every case")
        if not all(p.kind == "real" and p.annotated_by != "synthetic_generator" for p in pairs):
            raise ValueError("Real training requires actual expert-annotated, non-synthetic pairs")
    for ann in pairs:
        a, b = cases[ann.left], cases[ann.right]
        gate, _ = legal_gate(a, b)
        if ann.label == 1 and gate == "incompatible":
            raise ValueError(f"Positive annotation conflicts with a known legal incompatibility: {ann.left}, {ann.right}")
        if not allow_demo and gate == "needs_review":
            raise ValueError(f"Real annotations need complete comparable legal metadata and facts: {ann.left}, {ann.right}")
    split, allocation, crossing = split_by_case_group(cases, pairs, seed)
    training_cases = [c for c in cases.values() if allocation[c.case_group] == "train"]
    engine = FeatureEngine(semantic_model).fit(training_cases)
    engine.prepare(list(cases.values()))
    x_train, y_train = pair_arrays(engine, cases, split["train"])
    validation_split = pair_arrays(engine,cases,split['validation']) if split['validation'] else None
    # Experiment v10.4: consider different class-imbalance corrections using
    # ONLY the validation split; never tune weighting or thresholds on test.
    # A full inverse-prevalence weight often causes false positives in a
    # majority-negative legal-pair corpus.
    can_select = (class_weight_search and epochs >= 40 and validation_split is not None and
                  len(validation_split[1]) >= 30 and
                  len(np.unique(validation_split[1])) == 2)
    weight_candidates = (0.0, 0.5, 1.0) if can_select else (1.0,)
    weight_trials = []
    best = None
    trial_thresholds = [round(i * .025, 3) for i in range(2, 39)]
    for power in weight_candidates:
        candidate, diagnostics = train_network(x_train, y_train, epochs=epochs, seed=seed,
                       validation=validation_split, return_diagnostics=True,
                       class_weight_power=power)
        threshold = 0.5
        f1 = None
        if validation_split is not None and len(np.unique(validation_split[1])) == 2:
            vy = validation_split[1]
            valid_scores = probabilities(candidate, validation_split[0])
            threshold = max(trial_thresholds,
                key=lambda t: (metrics(vy,valid_scores,threshold=t)['f1'],
                               -abs(t-.5)))
            f1 = metrics(vy,valid_scores,threshold=threshold)['f1']
        weight_trials.append({'class_weight_power':power,'validation_f1':f1,
                              'validation_threshold':threshold,
                              'epochs_executed':diagnostics['epochs_executed']})
        rank = ((f1 if f1 is not None else -1),-abs(power-.5),-abs(threshold-.5))
        if best is None or rank > best[0]:
            best=(rank,candidate,diagnostics,power,threshold)
    _,model,training_diagnostics,selected_power,model_threshold=best
    training_diagnostics['class_weight_selection']='validation_only' if can_select else 'fixed_full_weight'
    training_diagnostics['class_weight_candidates']=weight_trials
    report = {"version": MODEL_VERSION,
              "dataset_type": "synthetic_demo" if allow_demo else "self_declared_source_verified_real",
              "cases": len(cases), "annotations": len(pairs), "discarded_cross_partition_pairs": crossing,
              "training_diagnostics": training_diagnostics,
              "split_sizes": {k: len(v) for k, v in split.items()},
              "warnings": ["No independent legal expert validation is implied by these metadata flags.",
                           "Network outputs are NOT calibrated legal probabilities; not evidence of misconduct."]}
    # Independent reference methods make it possible to judge whether the MLP
    # improves on straightforward lexical similarity. No test-set tuning.
    baseline_thresholds, baseline_selection = _baseline_thresholds(engine, cases, split)
    report['baseline_method'] = 'Single TF-IDF feature + validation-selected threshold'
    report['baseline_threshold_source'] = baseline_selection
    report['baselines'] = {}
    for feature, idx in (('facts_tfidf', 0), ('procedure_tfidf', 1)):
        report['baselines'][feature] = {'threshold': baseline_thresholds[feature]}
        for partition in ('validation', 'test'):
            subset = split.get(partition, [])
            if subset:
                features, labels = pair_arrays(engine, cases, subset)
                report['baselines'][feature][partition] = metrics(
                    labels, features[:, idx], threshold=baseline_thresholds[feature])
            else:
                report['baselines'][feature][partition] = {'n': 0, 'caution': 'Insufficient within-group pairs'}
    # The classification threshold was selected alongside class weight on
    # validation above. The held-out test split is still untouched.
    report['model_threshold'] = model_threshold
    report['model_threshold_source'] = 'validation_only' if (validation_split is not None and len(np.unique(validation_split[1]))==2) else 'fixed_0.5'
    for name in ("validation", "test"):
        if split[name]:
            x, y = pair_arrays(engine, cases, split[name])
            report[name] = metrics(y, probabilities(model, x), threshold=model_threshold)
        else:
            report[name] = {"n": 0, "caution": "No pairs in this partition; cannot calculate metrics"}
    # Science v6: store ONLY held-out pair predictions, never train-pair results.
    # IDs and group references are sufficient for reproducibility; no judgment
    # texts, outcomes, reviewer names or personal data are exported here.
    test_rows = []
    if split["test"]:
        features, labels = pair_arrays(engine, cases, split["test"])
        net_scores = probabilities(model, features)
        for i, pair in enumerate(split["test"]):
            a, b = cases[pair.left], cases[pair.right]
            test_rows.append({
                "partition": "test", "left": pair.left, "right": pair.right,
                "left_group": a.case_group, "right_group": b.case_group,
                "label": pair.label, "model_score": float(net_scores[i]),
                "baselines": {
                    name: {"score": float(features[i, ix]), "threshold":baseline_thresholds[name]}
                    for name, ix in (("facts_tfidf", 0), ("procedure_tfidf", 1))},
                "article": a.article if a.article == b.article else "різні",
                "stage": a.stage if a.stage and a.stage.casefold() == b.stage.casefold() else "невідомо",
            })
    science_report = evaluate_test_pairs(
        test_rows, seed=seed, bootstrap=400, protocol="JuriMetrics-research-v6/1",
        provenance="synthetic_demo" if allow_demo else "self_declared_source_verified_real")
    report["science"] = {
        "test_pairs": science_report["test_pairs"],
        "independent_test_components": science_report["independent_test_components"],
        "model_f1_interval_95_percent": science_report["metrics"]["model"]["f1_interval_95_percent"],
        "warning": "Descriptive only; real-data sources are self-declared verified."}
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "evaluation_pairs.jsonl").open("w", encoding="utf-8", newline="\n") as fp:
        for row in test_rows:
            fp.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    write_report(dest, science_report)
    engine.save(dest)
    torch.save(model.state_dict(), dest / "network_weights.pt")
    _write_json(dest / "metadata.json", {"model_version": MODEL_VERSION, "feature_names": FEATURE_NAMES,
                                         "semantic_enabled": bool(semantic_model), "dataset_type": report["dataset_type"],
                                         "model_threshold": model_threshold, "model_threshold_source": report['model_threshold_source'],
                                         "train_data_sha256": _fingerprint(cases, pairs),
                                         "note": "Never infer wrongdoing, corruption or legal invalidity from this model."})
    _write_json(dest / "split.json", {"seed": seed, "case_groups": allocation,
                                      "pair_partitions": {name: [[p.left, p.right, p.label] for p in arr] for name, arr in split.items()}})
    _write_json(dest / "evaluation.json", report)
    return report


class LegalAI:
    def __init__(self, model_dir: Path, *, semantic_model: str | None = None):
        model_dir = Path(model_dir)
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("model_version") != MODEL_VERSION or metadata.get("feature_names") != FEATURE_NAMES[:len(metadata.get("feature_names", []))] or len(metadata.get("feature_names", [])) < 11:
            raise ValueError("Incompatible model metadata / feature schema")
        if metadata.get("semantic_enabled") != bool(semantic_model):
            raise ValueError("Model requires the same semantic-vector mode used during training")
        self.n_model_features = len(metadata["feature_names"])
        self.dataset_type = metadata["dataset_type"]
        self.model_threshold = float(metadata.get('model_threshold', 0.5))
        self.engine = FeatureEngine.load(model_dir, semantic_model)
        self.model = LegalSimilarityNet(input_dim=self.n_model_features)
        # Only tensor weights; do not load Python-pickle objects from checkpoints.
        state = torch.load(model_dir / "network_weights.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def prepare(self, cases: dict[str, Case]):
        self.engine.prepare(list(cases.values()))

    def compare(self, a: Case, b: Case) -> dict:
        if self.dataset_type == 'synthetic_demo' and (a.kind != 'synthetic' or b.kind != 'synthetic'):
            raise ValueError('DEMO model cannot evaluate real court cases; train a verified real model first')
        if self.dataset_type != 'synthetic_demo' and (a.kind == 'synthetic' or b.kind == 'synthetic'):
            raise ValueError('Real model cannot evaluate synthetic case as legal evidence')
        state, why = legal_gate(a, b)
        x = self.engine.vector(a, b)
        common = {"case_a": a.case_id, "case_b": b.case_id, "status": state,
                  "reasons": why, "facts_tfidf": round(float(x[0]), 4),
                  "procedure_tfidf": round(float(x[1]), 4),
                  "semantic_facts": round(float(x[FEATURE_NAMES.index("semantic_facts")]), 4) if self.engine.semantic else None,
                  "model_score": None, "case_a_source": a.source_url, "case_b_source": b.source_url,
                  "case_a_verified_flag": a.source_verified, "case_b_verified_flag": b.source_verified,
                  "warning": "Research score only; not calibrated legal probability or evidence of wrongdoing."}
        if state == "eligible":
            common["model_score"] = round(float(probabilities(self.model, x[:self.n_model_features].reshape(1, -1))[0]), 4)
        return common

    def search(self, query: Case, cases: dict[str, Case], *, top_k=5) -> dict:
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be 1..100")
        self.engine.prepare([query, *cases.values()])
        results = []
        excluded, review = 0, 0
        for case in cases.values():
            if case.case_id == query.case_id:
                continue
            comp = self.compare(query, case)
            if comp["status"] == "eligible":
                results.append({"case": case.safe_summary(), **comp})
            elif comp["status"] == "incompatible":
                excluded += 1
            else:
                review += 1
        results.sort(key=lambda row: row["model_score"], reverse=True)
        return {"query_case_id": query.case_id, "total_considered": len(cases),
                "eligible_candidates": len(results), "excluded_incompatible": excluded,
                "needs_manual_review": review, "results": results[:top_k],
                "limitation": "Search covers ONLY the supplied local corpus, not the full Ukrainian court register."}


def analyze(cases: dict[str, Case], *, statute: str, article: str, part: str, law_version: str) -> dict:
    if not all([statute, article, part, law_version]):
        raise ValueError("statute, article, part and law_version must be explicit")
    subset = [c for c in cases.values() if (c.statute, c.article, c.part, c.law_version) ==
              (statute, article, part, law_version)]
    eligible = [c for c in subset if c.source_verified and c.kind == "real" and c.outcome]
    counts = Counter(c.outcome for c in eligible)
    n = len(eligible)
    categories = len(counts)
    entropy = -sum((v / n) * math.log(v / n) for v in counts.values()) / math.log(categories) if categories > 1 else 0.
    return {"group": {"statute": statute, "article": article, "part": part, "law_version": law_version},
            "matched_records": len(subset), "eligible_outcomes": n,
            "excluded_not_verified_or_unknown_outcome": len(subset) - n,
            "distribution": dict(counts), "normalized_entropy": round(entropy, 4) if n >= 10 else None,
            "low_sample_warning": n < 10,
            "interpretation": "Descriptive outcome heterogeneity; never a corruption, unlawfulness or judge-risk score."
                              " More legal controls are necessary before drawing conclusions."}
