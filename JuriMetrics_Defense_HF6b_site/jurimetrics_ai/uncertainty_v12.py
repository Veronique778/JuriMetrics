"""JuriMetrics v12: cohort-safe descriptive heterogeneity on independent proceedings.

Does NOT quantify wrongdoing, corruption or the likelihood of a particular judgment.
Requires independently confirmed legal metadata. No labels fabricated or inferred.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import random
from urllib.parse import urlparse

VERSION = "12.0.0"
# Fixed PREDECLARED taxonomy: never fitted post hoc to the observed data.
OUTCOMES = (
    ("fine", "Штраф"),
    ("license_suspension", "Позбавлення права керування"),
    ("fine_plus_suspension", "Штраф і позбавлення права керування"),
    ("imprisonment", "Позбавлення волі"),
    ("suspended_imprisonment", "Позбавлення волі з випробуванням"),
    ("case_closed", "Закриття провадження"),
    ("acquittal", "Виправдання / відсутність відповідальності"),
    ("other", "Інший заздалегідь визначений результат"),
)
OUTCOME_LABEL = dict(OUTCOMES)
MIN_INDEPENDENT = 20
BOOTSTRAP_REPEATS = 400
FIELDS = ("article", "article_part", "law_version", "procedural_stage", "facts_group")


def _present(v):
    return v is not None and str(v).strip() != ""


def _source_ok(url):
    p = urlparse(str(url or ""))
    return p.scheme == "https" and bool(p.hostname) and not p.username and not p.password


def _cohort_label(key):
    return " | ".join(str(value) for value in key)


def _id(key):
    return sha256(json.dumps(key, ensure_ascii=False).encode("utf-8")).hexdigest()[:14]


def normalized_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return max(0.0, -sum((n / total) * math.log(n / total) for n in counts.values() if n) / math.log(len(OUTCOMES)))


def _quantile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    i = int(position)
    j = min(i + 1, len(sorted_values) - 1)
    return sorted_values[i] + (sorted_values[j] - sorted_values[i]) * (position - i)


def _wilson(success, total, z=1.96):
    if not total:
        return None
    p = success / total
    den = 1 + z*z/total
    mid = (p + z*z/(2*total))/den
    d = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return [round(max(0.0,mid-d),4), round(min(1.0,mid+d),4)]


def _bootstrap(values, seed=42):
    rng = random.Random(seed)
    n = len(values)
    results = []
    for _ in range(BOOTSTRAP_REPEATS):
        sample = [values[rng.randrange(n)] for i in range(n)]
        results.append(normalized_entropy(Counter(sample)))
    results.sort()
    return [round(_quantile(results, .025), 4), round(_quantile(results, .975), 4)]


def inspect_record(record: dict, mode: str) -> list[str]:
    issues=[]
    if mode not in ("verified", "synthetic"):
        raise ValueError("Невідомий режим аналізу.")
    synthetic = record.get("source_synthetic") is True
    if mode == "verified":
        if record.get("source_synthetic") is not False or record.get("verification_status") != "verified":
            issues.append("not_verified_real_record")
        if not _source_ok(record.get("source_url")): issues.append("no_https_source")
        if record.get("facts_reviewed") is not True: issues.append("facts_not_expert_reviewed")
        if record.get("full_text_reviewed") is not True or len(str(record.get("full_text") or "")) < 200:
            issues.append("full_text_not_reviewed")
        if record.get("case_verification_status") != "verified":
            issues.append("proceeding_not_verified")
    else:
        if not synthetic: issues.append("not_explicitly_synthetic")
    for f in FIELDS:
        if not _present(record.get(f)): issues.append("missing_" + f)
    if not _present(record.get("court_case_id")): issues.append("missing_proceeding_identifier")
    if not _present(record.get("decision_date")): issues.append("missing_decision_date")
    if record.get("outcome_category") not in OUTCOME_LABEL: issues.append("unclassified_outcome")
    # A known analysis stage is mandatory; UNKNOWN is not silently pooled.
    if record.get("procedural_stage") not in {"first_instance", "appeal", "cassation"}:
        issues.append("unknown_procedural_stage")
    if record.get("final_for_analysis") is not True:
        issues.append("not_marked_as_analysis_decision")
    return issues


def prepare(records: list[dict], *, mode="verified", selected_cohort=None, minimum=MIN_INDEPENDENT, seed=42) -> dict:
    if mode not in ("verified", "synthetic"): raise ValueError("Невідомий режим.")
    if not isinstance(records, list): raise ValueError("Очікується список записів.")
    if len(records) > 10_000: raise ValueError("Ліміт 10 000 записів на інтерактивний аналіз.")
    if not 2 <= minimum <= 1000: raise ValueError("Неприпустимий розмір мінімальної вибірки.")
    reasons=Counter()
    valid=defaultdict(list)
    for record in records:
        problems=inspect_record(record, mode)
        if problems:
            reasons.update(problems)
            continue
        key=tuple(str(record[f]).strip() for f in FIELDS)
        valid[key].append(record)
    groups=[]
    for key, rows in sorted(valid.items()):
        by_case=defaultdict(list)
        for row in rows:
            by_case[str(row['court_case_id']).strip()].append(row)
        independent=[]
        duplicates=0
        for group in by_case.values():
            if len(group) != 1:
                duplicates += len(group)
                continue  # no assumption about appeal/order/independence
            independent.append(group[0])
        if duplicates: reasons['multiple_decisions_same_proceeding']+=duplicates
        counts=Counter(row['outcome_category'] for row in independent)
        group_id=_id(key)
        eligible = len(independent)>=minimum
        result={"id":group_id,"label":_cohort_label(key),"keys":dict(zip(FIELDS,key)),
                "n":len(independent),"eligible":eligible,"counts":dict(counts),
                "excluded_duplicate_rows":duplicates,
                "source_scope":mode, "evidence_manifest_sha256": sha256(json.dumps(sorted([
                    {"identity": str(r.get("fingerprint") or r.get("id") or ""),
                     "verification": r.get("verification_status"), "source_synthetic": r.get("source_synthetic"),
                     "facts_reviewed": r.get("facts_reviewed"), "full_text_reviewed": r.get("full_text_reviewed"),
                     "case_verification_status": r.get("case_verification_status"),
                     "outcome_category": r.get("outcome_category"),
                     "final_for_analysis": r.get("final_for_analysis")}
                    for r in independent],key=lambda item:item["identity"]),
                    ensure_ascii=False,sort_keys=True).encode("utf-8")).hexdigest()}
        if eligible and (selected_cohort is None or selected_cohort == group_id):
            dist=[]
            n=len(independent)
            for outcome,label in OUTCOMES:
                count=counts.get(outcome,0)
                dist.append({"key":outcome,"label":label,"count":count,"share":round(count/n,4),
                             "wilson_interval":_wilson(count,n)})
            h=normalized_entropy(counts)
            result['index']={"normalized_entropy":round(h,4),"bootstrap_percentile_95":_bootstrap(
                [r['outcome_category'] for r in independent],seed=seed),
                "classification_taxonomy_size":len(OUTCOMES),"distribution":dist,
                "method":"Shannon normalized by ln(K), K predeclared; percentile bootstrap by independent proceeding",
                "interpretation":"Descriptive variation only, not evidence of wrongdoing or probability of a future ruling."}
            result['cautions']=["Довірчі інтервали описові; перевіряйте часовий та правовий контекст."]
            if n<30:result['cautions'].append("Невелика вибірка; оцінка може бути нестійкою.")
            if counts.get('other',0):result['cautions'].append("Категорія 'інше' потребує окремої експертної перевірки.")
        groups.append(result)
    return {"version":VERSION,"mode":mode,"input_count":len(records),
            "accepted_decisions":sum(len(v) for v in valid.values()),
            "exclusion_reasons":dict(sorted(reasons.items())),
            "groups":groups,"eligible_groups":sum(g['eligible'] for g in groups),
            "selected_cohort":selected_cohort,
            "warning":"Не вимірює корупцію, законність рішень чи ймовірність вироку. "
                      "Не змішуйте стадії, редакції норм та залежні рішення. "
                      "Статус 'verified' означає стан локальної розмітки, а не незалежну онлайн-перевірку реєстру."}
