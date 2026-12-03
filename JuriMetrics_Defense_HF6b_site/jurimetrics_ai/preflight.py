"""Dependency-free data-split readiness inspection; does not claim legal correctness.

Grouping and allocation intentionally mirror pipeline.split_by_case_group so that
Django can check data quality before importing PyTorch or exporting a snapshot.
"""
from __future__ import annotations

from collections import Counter
import random


def split_preflight(groups_by_case: dict[str, str], labeled_pairs, *, seed: int = 42) -> dict:
    """Return partition diagnostics and actionable blockers.

    labeled_pairs is an iterable of (left_id, right_id, label) triples.
    No text is transferred, and no model training occurs.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    labels = list(labeled_pairs)
    groups = sorted(set(groups_by_case.values()))
    problems = []
    warnings = []
    if any(not g for g in groups):
        problems.append("Є справи без підтвердженої групи провадження")
    if len(groups) < 12:
        problems.append(f"Потрібно ≥12 незалежних проваджень; зараз {len(groups)}")
    random.Random(seed).shuffle(groups)
    n_test = max(2, round(.2 * len(groups)))
    n_val = max(2, round(.2 * len(groups)))
    allocations = {g: "test" for g in groups[:n_test]}
    allocations.update({g: "validation" for g in groups[n_test:n_test+n_val]})
    allocations.update({g: "train" for g in groups[n_test+n_val:]})
    counts = {k: Counter() for k in ("train", "validation", "test")}
    crossing = 0
    seen = set()
    for left, right, label in labels:
        if left == right or left not in groups_by_case or right not in groups_by_case:
            problems.append("Мітка посилається на невідому або однакову справу")
            continue
        if type(label) is not int or label not in (0, 1):
            problems.append("Є некоректна мітка — потрібні 0 або 1")
            continue
        key = tuple(sorted((left, right)))
        if key in seen:
            problems.append("Повторення розміченої пари")
            continue
        seen.add(key)
        x = allocations.get(groups_by_case[left])
        y = allocations.get(groups_by_case[right])
        if x is None or y is None:
            continue
        if x != y:
            crossing += 1
        else:
            counts[x][label] += 1
    if not counts["train"]:
        problems.append("Немає пар усередині навчальної вибірки після групового розподілу")
    elif len(counts["train"]) < 2:
        problems.append("У навчальній вибірці немає обох класів 0 та 1")
    if not counts["test"]:
        problems.append("Немає пар усередині тестової вибірки після групового розподілу")
    if not counts["validation"]:
        warnings.append("Валідаційна вибірка порожня — порівняння налаштувань буде ненадійним")
    for part in ("validation", "test"):
        if counts[part] and len(counts[part]) < 2:
            warnings.append(f"У вибірці {part} є лише один клас; precision/recall можуть вводити в оману")
        if sum(counts[part].values()) < 10:
            warnings.append(f"У вибірці {part} менше 10 пар — метрики нестійкі")
    counts_out = {part: {"0": v[0], "1": v[1], "total": sum(v.values())} for part, v in counts.items()}
    return {"ready": not problems, "groups": len(groups), "pairs_submitted": len(labels),
            "discarded_cross_partition_pairs": crossing, "split_sizes": counts_out,
            "seed": seed, "blockers": list(dict.fromkeys(problems)), "warnings": warnings}
