"""Reproducible, dependency-free held-out evaluation for JuriMetrics.

NOT a corruption detector, legal advice or proof of generalization. Inputs must
be reserved, independently labeled pairs; never pass training pairs here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import html
import json
import math
import random

SCHEMA = "jurimetrics-science-report/1.0"
BASELINES = ("facts_tfidf", "procedure_tfidf")
MAX_ROWS = 100_000


def _label(v):
    if type(v) is not int or v not in (0, 1):
        raise ValueError("Expert labels must be the integer 0 or 1")
    return v


def _score(v):
    if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or not -1e-5 <= v <= 1 + 1e-5:
        raise ValueError("Invalid or non-finite score; expected a number between 0 and 1")
    return max(0.0, min(1.0, float(v)))  # Tolerate tiny cosine floating-point drift


def _clean_text(v, *, maximum=160):
    if not isinstance(v, str) or not v or len(v) > maximum or any(ord(c) < 32 for c in v):
        raise ValueError("Invalid identifier / metadata string")
    return v


def _sanitize_rows(rows):
    seen = set()
    clean = []
    for r in rows:
        if len(clean) >= MAX_ROWS:
            raise ValueError("Evaluation dataset too large")
        if not isinstance(r, dict) or r.get("partition") != "test":
            raise ValueError("Only pre-reserved test pairs can be included in the scientific report")
        left = _clean_text(r.get("left"))
        right = _clean_text(r.get("right"))
        if left == right:
            raise ValueError("Cannot evaluate a decision against itself")
        key = tuple(sorted((left, right)))
        if key in seen:
            raise ValueError("Duplicate or reversed duplicate test pair")
        seen.add(key)
        groups = [_clean_text(r.get(k)) for k in ("left_group", "right_group")]
        baseline = r.get("baselines", {})
        if not isinstance(baseline, dict) or set(baseline) != set(BASELINES):
            raise ValueError("Both predefined baselines are required")
        clean_b = {}
        for name in BASELINES:
            b = baseline[name]
            if not isinstance(b, dict):
                raise ValueError("Baseline must have score and validation threshold")
            clean_b[name] = {"score": _score(b.get("score")), "threshold": _score(b.get("threshold"))}
        clean.append({"left":left, "right":right, "left_group":groups[0],"right_group":groups[1],
                      "label":_label(r.get("label")),"model_score":_score(r.get("model_score")),
                      "baselines":clean_b,
                      "article":_clean_text(r.get("article", "невідомо"), maximum=80),
                      "stage":_clean_text(r.get("stage", "невідомо"), maximum=160)})
    if not clean:
        raise ValueError("No held-out test examples")
    return clean


def _metrics(rows, method="model", threshold=.5):
    counts = Counter()
    for r in rows:
        truth = r["label"]
        value = r["model_score"] if method == "model" else r["baselines"][method]["score"]
        t = threshold if method == "model" else r["baselines"][method]["threshold"]
        predicted = int(value >= t)
        counts[(truth, predicted)] += 1
    tp, fp, tn, fn = counts[(1, 1)], counts[(0, 1)], counts[(0, 0)], counts[(1, 0)]
    n = len(rows)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "positives": tp + fn, "negatives": tn + fp,
            "accuracy":round((tp + tn) / n, 5),"balanced_accuracy":round((recall + specificity) / 2, 5),
            "precision":round(precision, 5),"recall":round(recall, 5),
            "specificity":round(specificity, 5),"f1":round(f1, 5)}


def _connected_clusters(rows):
    """Resample connected components of test *pairs*, not correlated pair rows."""
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for row in rows:
        union(row["left_group"], row["right_group"])
    clusters = defaultdict(list)
    for row in rows:
        clusters[find(row["left_group"])].append(row)
    return [clusters[key] for key in sorted(clusters)]


def _percentiles(values):
    vals = sorted(values)
    if not vals:
        return None
    return [round(vals[int((len(vals) - 1) * p)], 5) for p in (.025, .975)]


def evaluate_test_pairs(rows, *, seed=42, bootstrap=400, provenance="unverified", protocol="JuriMetrics/1"):
    """Evaluate fixed predictions with paired, component-cluster bootstrap intervals.

    A numerical interval is omitted when the test corpus has fewer than 5
    independent connected components. Report always says provenance is an
    assertion, not an independently confirmed registry result.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(bootstrap) is not int or not 100 <= bootstrap <= 5000:
        raise ValueError("bootstrap must be 100..5000")
    if provenance not in ("synthetic_demo", "self_declared_source_verified_real"):
        raise ValueError("Unrecognized provenance; do not pass unverified records as real")
    cleaned = _sanitize_rows(rows)
    clusters = _connected_clusters(cleaned)
    methods = ["model", *BASELINES]
    headline = {method:_metrics(cleaned, method) for method in methods}
    warnings = ["Тестові метрики не є доказом юридичної коректності або корупції.",
                "Оцінка моделі не калібрована як ймовірність юридичної зіставності.",
                "Прапорці перевірки джерел є заявами перевіряльника, а не незалежним аудитом ЄДРСР.",
                "Результат не узагальнюється на всі судові рішення України без репрезентативної вибірки."]
    if provenance == "synthetic_demo":
        warnings.insert(0, "ДЕМО: усі приклади вигадані. Заборонено представляти ці результати як реальні дані МАН.")
    positives = sum(r["label"] for r in cleaned)
    if positives == 0 or positives == len(cleaned):
        warnings.append("У тестовій вибірці лише один клас; F1 та баланс можуть вводити в оману.")
    if len(cleaned) < 30:
        warnings.append("Менше 30 тестових пар: статистична оцінка дуже нестабільна.")
    if min(positives, len(cleaned)-positives) < 5:
        warnings.append("Один із класів представлений менш ніж п'ятьма парами: показники F1 нестабільні.")
    if len(clusters) < 5:
        warnings.append("Менше п'яти незалежних компонентів справ: довірчі інтервали не обчислюємо.")
    bounds = {m:None for m in methods}
    diffs = {b: None for b in BASELINES}
    if len(clusters) >= 5:
        rng = random.Random(seed)
        draws = {m:[] for m in methods}
        deltas = {b:[] for b in BASELINES}
        for _ in range(bootstrap):
            chosen = [clusters[rng.randrange(len(clusters))] for __ in range(len(clusters))]
            sample = [r for component in chosen for r in component]
            scores = {m:_metrics(sample,m)["f1"] for m in methods}
            for m in methods:
                draws[m].append(scores[m])
            for b in BASELINES:
                deltas[b].append(scores["model"] - scores[b])
        bounds = {m:_percentiles(draws[m]) for m in methods}
        diffs = {m:{"point":round(headline["model"]["f1"]-headline[m]["f1"],5),
                    "interval_95_percent":_percentiles(deltas[m])} for m in BASELINES}
    for m in methods:
        headline[m]["f1_interval_95_percent"] = bounds[m]
    errors = []
    for r in cleaned:
        predicted = int(r["model_score"] >= .5)
        if predicted != r["label"]:
            errors.append({"left":r["left"],"right":r["right"],
                           "error":"false_positive" if predicted else "false_negative",
                           "score":r["model_score"]})
    errors.sort(key=lambda x:(x["error"],x["left"],x["right"]))
    subgroup = {}
    for dimension in ("article", "stage"):
        groups = defaultdict(list)
        for row in cleaned:
            groups[row[dimension]].append(row)
        subgroup[dimension] = {
            k:{"n":len(v),"f1":_metrics(v)["f1"],"positives":sum(x["label"] for x in v)}
            for k,v in sorted(groups.items()) if len(v)>=5
        }
    digest = sha256(json.dumps(cleaned, ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    return {"schema":SCHEMA,"protocol":_clean_text(protocol),"provenance":provenance,
            "dataset_sha256":digest,"seed":seed,"bootstrap_iterations":bootstrap,
            "test_pairs":len(cleaned),"independent_test_components":len(clusters),
            "metrics":headline,"model_minus_baseline_f1":diffs,
            "error_examples":errors[:30],"total_errors":len(errors),"subgroups":subgroup,
            "warnings":warnings,"methodology":{
                "holdout":"Only test-partition pair predictions; thresholds fixed without test labels",
                "bootstrap":"Paired percentile cluster bootstrap over connected components of proceedings",
                "interval_note":"Descriptive intervals conditional on observed corpus; not population-wide confidence guarantees",
                "scores":"Uncalibrated model scores, not probabilities of legal wrongdoing"}}


def render_html(report):
    """Offline report: escaped text, no scripts, no external network, no personal texts."""
    def esc(v):return html.escape(str(v), quote=True)
    m = report["metrics"]
    rows = "".join(f"<tr><td>{esc(k)}</td><td>{v['n']}</td><td>{v['f1']:.3f}</td>"
                   f"<td>{esc(v['f1_interval_95_percent'] if v['f1_interval_95_percent'] is not None else 'немає')}</td>"
                   f"<td>{v['precision']:.3f}</td><td>{v['recall']:.3f}</td></tr>" for k,v in m.items())
    notices = "".join(f"<li>{esc(w)}</li>" for w in report["warnings"])
    mistakes = "".join(f"<tr><td>{esc(x['left'])}</td><td>{esc(x['right'])}</td><td>{esc(x['error'])}</td><td>{x['score']:.3f}</td></tr>" for x in report["error_examples"])
    return ("<!doctype html><html lang='uk'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
            "<title>JuriMetrics · Протокол оцінювання</title><style>"
            ":root{color-scheme:dark}body{font:16px/1.55 system-ui,sans-serif;color:#eef4ff;background:#0d1423;margin:0;padding:clamp(20px,4vw,54px)}"
            "main{max-width:1000px;margin:auto}.lede{color:#b6c6da}h1{font-size:clamp(30px,5vw,50px)}"
            "section{margin:26px 0;padding:22px;border:1px solid #314056;border-radius:14px;background:#152036}"
            "table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #314056;text-align:left}"
            "th{color:#98bee9}small,footer{color:#9fb5cf}li{margin:.6em 0}</style></head><body><main>"
            "<p>JURIMETRICS / SCIENCE VALIDATION</p><h1>Науковий звіт оцінювання</h1>"
            f"<p class='lede'>Корпус: {esc(report['provenance'])} · Тестових пар: {report['test_pairs']}"
            f" · Незалежних компонентів: {report['independent_test_components']}</p>"
            "<section><h2>Відкладене порівняння</h2><table><thead><tr><th>Метод</th><th>n</th><th>F1</th>"
            f"<th>95% інтервал</th><th>Precision</th><th>Recall</th></tr></thead><tbody>{rows}</tbody></table></section>"
            f"<section><h2>Застереження</h2><ul>{notices}</ul></section>"
            "<section><h2>Приклади помилок моделі (ID, без текстів)</h2><table><thead><tr>"
            f"<th>Перша справа</th><th>Друга справа</th><th>Помилка</th><th>Бал</th></tr></thead><tbody>{mistakes}</tbody></table></section>"
            f"<footer>Протокол {esc(report['protocol'])} · SHA-256 {esc(report['dataset_sha256'])}</footer>"
            "</main></body></html>")


def independent_agreement(annotation_rows):
    """Cohen's kappa for exactly two independent reviewers per common pair.

    Returns no kappa when fewer than ten overlapping pairs or zero chance variance.
    No automated label may be treated as a reviewer.
    """
    by_pair = defaultdict(dict)
    all_reviewers = set()
    for row in annotation_rows:
        a, b = _clean_text(row["left"]), _clean_text(row["right"])
        reviewer = _clean_text(row["reviewer"])
        if reviewer.lower() in ("ai", "auto", "synthetic_generator") or reviewer.lower().startswith(("ai_", "ai-", "auto_", "auto-", "synthetic_")):
            raise ValueError("Automatic model is not an independent expert reviewer")
        all_reviewers.add(reviewer)
        label = _label(row["label"])
        key = tuple(sorted((a,b)))
        if reviewer in by_pair[key]:
            raise ValueError("Duplicate annotation for the same reviewer and pair")
        by_pair[key][reviewer] = label
    if len(all_reviewers) > 2:
        raise ValueError("Select exactly two named reviewers before measuring Cohen's kappa")
    raters = sorted(all_reviewers)
    shared = [[r[raters[0]], r[raters[1]]] for r in by_pair.values()
              if len(raters) == 2 and all(k in r for k in raters)]
    n = len(shared)
    if n < 10:
        return {"pairs":n,"kappa":None,"agreement":None,
                "warning":"Потрібно ≥10 незалежно двічі оцінених пар"}
    agreement=sum(a==b for a,b in shared)/n
    p1=sum(r[0] for r in shared)/n
    p2=sum(r[1] for r in shared)/n
    pe=p1*p2+(1-p1)*(1-p2)
    kappa=(agreement-pe)/(1-pe) if pe<1 else None
    return {"pairs":n,"agreement":round(agreement,4),"kappa":round(kappa,4) if kappa is not None else None,
            "warning":"Каппа описує узгодженість розмітки, а не правильність правового висновку"}


def outcome_heterogeneity(rows, *, categories):
    """Descriptive entropy only within legally homogeneous, human-verified strata.

    No causal or misconduct inference. Abstains for small groups and missing
    metadata. Categories form a predefined ontology and must not be invented.
    """
    categories = list(categories)
    if len(categories)<2 or len(categories)!=len(set(categories)) or any(not isinstance(c,str) or not c for c in categories):
        raise ValueError("Predefine >=2 unique outcomes in a research protocol")
    groups = defaultdict(list)
    for r in rows:
        if r.get("verified") is not True:
            continue
        if not all(r.get(k) for k in ("article","law_version","stage","comparison_group")):
            continue
        if r.get("outcome") not in categories:
            continue
        key = (r["article"],r["law_version"],r["stage"],r["comparison_group"])
        groups[key].append(r["outcome"])
    out=[]
    for key, outcomes in sorted(groups.items()):
        n=len(outcomes)
        if n<10:
            continue
        counts=Counter(outcomes)
        entropy=-sum((v/n)*math.log(v/n) for v in counts.values())/math.log(len(categories))
        out.append({"stratum":list(key),"n":n,"normalized_entropy":round(entropy,5),
                    "distribution":{c:counts[c] for c in categories},
                    "interpretation":"Лише різноманітність результатів, не індикатор корупції"})
    return out


def write_report(directory, report):
    """Writes only self-contained JSON + HTML. Caller must supply trusted path."""
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for name, content in (("science_report.json",json.dumps(report,ensure_ascii=False,indent=2)),
                          ("science_report.html",render_html(report))):
        tmp=directory/("."+name+".tmp")
        tmp.write_text(content,encoding="utf-8")
        tmp.replace(directory/name)
