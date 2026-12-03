from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from typing import Any

from django.db.models import Q

from decisions.models import CourtDecision


def _normalise_label(value: Any) -> str:
    if value is None:
        return "Не вказано"
    return str(value).strip() or "Не вказано"


def _split_filter_values(raw_value):
    if raw_value is None:
        return []
    parts = [part.strip() for part in str(raw_value).replace(";", ",").split(",") if part.strip()]
    return [part for part in parts if part]


def _decision_queryset(project=None, **filters):
    queryset = CourtDecision.objects.select_related("court_case", "source")

    def append_keyword_filter(queryset_obj, raw_values, field_names):
        values = []
        for raw_value in raw_values:
            values.extend(_split_filter_values(raw_value))
        values = [value.strip() for value in values if str(value).strip()]
        if not values:
            return queryset_obj
        query = Q()
        for value in values:
            clause = Q()
            for field_name in field_names:
                clause |= Q(**{f"{field_name}__icontains": value})
            query |= clause
        return queryset_obj.filter(query)

    if project is not None:
        if project.article:
            queryset = queryset.filter(article__icontains=project.article)
        if project.legal_topic:
            queryset = queryset.filter(
                Q(article__icontains=project.legal_topic)
                | Q(court_name__icontains=project.legal_topic)
                | Q(circumstances__icontains=project.legal_topic)
                | Q(case_number__icontains=project.legal_topic)
            )
        if project.date_from:
            queryset = queryset.filter(decision_date__gte=project.date_from)
        if project.date_to:
            queryset = queryset.filter(decision_date__lte=project.date_to)
        if project.courts:
            court_values = _split_filter_values(project.courts)
            queryset = append_keyword_filter(queryset, court_values, ["court_name"])
        if project.factual_criteria:
            criteria_values = _split_filter_values(project.factual_criteria)
            queryset = append_keyword_filter(queryset, criteria_values, ["circumstances", "features"])
        if project.procedural_criteria:
            criteria_values = _split_filter_values(project.procedural_criteria)
            queryset = append_keyword_filter(queryset, criteria_values, ["procedural_context", "circumstances"])
        if project.inclusion_rules:
            inclusion_values = _split_filter_values(project.inclusion_rules)
            queryset = append_keyword_filter(queryset, inclusion_values, ["circumstances", "full_text", "search_text"])
        if project.exclusion_rules:
            exclusion_values = _split_filter_values(project.exclusion_rules)
            queryset = queryset.exclude(
                Q(circumstances__icontains=exclusion_values[0]) if len(exclusion_values) == 1 else Q()
            )
            if len(exclusion_values) > 1:
                for value in exclusion_values:
                    queryset = queryset.exclude(circumstances__icontains=value)
        if project.outcome_categories:
            outcome_values = _split_filter_values(project.outcome_categories)
            queryset = append_keyword_filter(queryset, outcome_values, ["outcome"])
        if getattr(project, "selected_case_ids", None):
            candidate_ids = [
                int(case_id)
                for case_id in project.selected_case_ids
                if str(case_id).isdigit()
            ]
            if candidate_ids:
                queryset = queryset.filter(court_case_id__in=candidate_ids)
    if filters.get("article"):
        queryset = queryset.filter(article__icontains=filters["article"])
    if filters.get("court"):
        queryset = queryset.filter(court_name__icontains=filters["court"])
    if filters.get("date_from"):
        queryset = queryset.filter(decision_date__gte=filters["date_from"])
    if filters.get("date_to"):
        queryset = queryset.filter(decision_date__lte=filters["date_to"])
    if filters.get("search"):
        search_term = filters["search"].strip()
        if search_term:
            queryset = queryset.filter(search_text__icontains=search_term)
    return queryset.order_by("-decision_date", "-pk")


def build_decision_graph(project=None, **filters):
    decisions = list(_decision_queryset(project, **filters)[:200])
    nodes = []
    edges = []
    node_index = {}

    def add_node(node_id: str, label: str, node_type: str, metadata: dict | None = None):
        if node_id not in node_index:
            entry = {
                "id": node_id,
                "label": label,
                "type": node_type,
                "metadata": metadata or {},
            }
            node_index[node_id] = entry
            nodes.append(entry)
        return node_index[node_id]

    def add_edge(source: str, target: str, edge_type: str, label: str, weight: float = 1.0):
        edges.append(
            {
                "source": source,
                "target": target,
                "type": edge_type,
                "label": label,
                "weight": round(weight, 3),
            }
        )

    for decision in decisions:
        decision_id = f"decision-{decision.pk}"
        add_node(decision_id, f"{decision.case_number or 'Рішення'}", "decision", {
            "article": decision.article,
            "court": decision.court_name,
            "decision_date": str(decision.decision_date) if decision.decision_date else None,
            "outcome": decision.outcome,
            "source": decision.source_identifier,
        })

        if decision.court_case_id:
            case_id = f"case-{decision.court_case_id}"
            add_node(case_id, decision.court_case.case_number if hasattr(decision.court_case, "case_number") else f"Справа {decision.court_case_id}", "case")
            add_edge(decision_id, case_id, "verified", "belongs to case", 1.0)

        if decision.court_name:
            court_id = f"court-{decision.court_name}"
            add_node(court_id, decision.court_name, "court")
            add_edge(decision_id, court_id, "verified", "issued by court", 1.0)

        if decision.article:
            provision_id = f"article-{decision.article_key or decision.article}"
            add_node(provision_id, decision.article, "legal_provision")
            add_edge(decision_id, provision_id, "verified", "references provision", 1.0)

        if decision.outcome:
            outcome_id = f"outcome-{decision.outcome}"
            add_node(outcome_id, decision.outcome, "outcome")
            add_edge(decision_id, outcome_id, "verified", "has recorded outcome", 1.0)

        if decision.source_id:
            source_id = f"source-{decision.source_id}"
            add_node(source_id, decision.source.name if hasattr(decision.source, "name") else f"Джерело {decision.source_id}", "source")
            add_edge(decision_id, source_id, "verified", "comes from source", 1.0)

        if decision.decision_date:
            date_id = f"date-{decision.decision_date.isoformat()}"
            add_node(date_id, decision.decision_date.isoformat(), "date")
            add_edge(decision_id, date_id, "verified", "issued on date", 1.0)

    for left, right in combinations(decisions, 2):
        if not left.article or not right.article:
            continue
        if left.article != right.article:
            continue
        if left.court_name and right.court_name and left.court_name != right.court_name:
            continue
        similarity_score = SequenceMatcher(
            None,
            (left.circumstances or "")[:200],
            (right.circumstances or "")[:200],
        ).ratio()
        if similarity_score >= 0.55:
            add_edge(
                f"decision-{left.pk}",
                f"decision-{right.pk}",
                "similarity_candidate",
                "similarity-based candidate relationship",
                round(similarity_score, 3),
            )

    return {
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "decision_count": len(decisions),
            "court_count": len({node["id"] for node in nodes if node["type"] == "court"}),
            "relationship_count": len(edges),
            "relationship_types": sorted({edge["type"] for edge in edges}),
        },
    }


def evaluate_research_hypothesis(form_data, project=None):
    article = (form_data.get("article") or "").strip()
    comparison_groups = (form_data.get("comparison_group") or "").strip()
    legal_topic = (form_data.get("legal_topic") or "").strip()
    date_from = form_data.get("date_from")
    date_to = form_data.get("date_to")
    minimum_sample_size = int(form_data.get("minimum_sample_size") or 0)
    outcome_variable = (form_data.get("outcome_variable") or "outcome").strip()

    queryset = _decision_queryset(
        project,
        article=article,
        date_from=date_from,
        date_to=date_to,
    )
    if legal_topic:
        queryset = queryset.filter(
            case_number__icontains=legal_topic
        ) | queryset.filter(
            court_name__icontains=legal_topic
        )

    decisions = list(queryset[: minimum_sample_size * 2 or 200])
    sample_size = len(decisions)
    missing = []
    if not decisions:
        return {
            "status": "insufficient_data",
            "message": "Недостатньо записів для перевірки гіпотези.",
            "missing": ["dataset"],
        }

    if not article:
        missing.append("legal provision")
    if not comparison_groups:
        missing.append("comparison groups")
    if not outcome_variable:
        missing.append("outcome variable")

    outcome_counts = Counter(
        _normalise_label(decision.outcome) for decision in decisions if getattr(decision, "outcome", "")
    )
    grouped_by_period = defaultdict(Counter)
    for decision in decisions:
        if decision.decision_date:
            grouped_by_period[str(decision.decision_date.year)][_normalise_label(decision.outcome)] += 1

    return {
        "status": "analysis_ready" if sample_size >= minimum_sample_size else "insufficient_sample",
        "sample_size": sample_size,
        "minimum_sample_size": minimum_sample_size,
        "null_hypothesis": "У вибірці відсутній системний різниця між групами після контролю за критеріями.",
        "alternative_hypothesis": "Між групами є відмінність у зафіксованих результатах (outcome), що відповідає дослідницькому питання.",
        "missing": missing,
        "outcome_distribution": dict(sorted(outcome_counts.items())),
        "by_period": {key: dict(sorted(value.items())) for key, value in sorted(grouped_by_period.items())},
        "observations": [
            {
                "label": f"Розподіл результатів для {article or 'вибірки'}",
                "value": outcome_counts,
            }
        ],
        "limitations": [
            "Результат описує спостережувані відмінності, а не юридичну істинність.",
            "Порівняння вимагає перевірки на рівність критеріїв включення та виключення.",
        ],
    }


def build_research_assistant(project=None, **filters):
    decisions = list(_decision_queryset(project, **filters)[:50])
    court_counter = Counter(_normalise_label(decision.court_name) for decision in decisions if decision.court_name)
    article_counter = Counter(_normalise_label(decision.article) for decision in decisions if decision.article)
    outcomes = Counter(_normalise_label(decision.outcome) for decision in decisions if decision.outcome)

    observed_facts = [
        f"У поточній вибірці {len(decisions)} рішень.",
        f"Найбільше рішень у суді: {court_counter.most_common(1)[0][0] if court_counter else 'невідомо'}.",
        f"Найчастіше зазначена стаття: {article_counter.most_common(1)[0][0] if article_counter else 'невідомо'}.",
    ]

    recommendation = [
        "Перевірте, чи відповідають групи однаковим критеріям включення та виключення.",
        "Порівняйте результати між періодами або судами з однаковим процесуальним контекстом.",
        "Підтримайте висновки джерельними записами та метаданими розгляду.",
    ]

    return {
        "observed_facts": observed_facts,
        "computed_statistics": {
            "decision_count": len(decisions),
            "court_distribution": dict(court_counter.most_common(5)),
            "article_distribution": dict(article_counter.most_common(5)),
            "outcome_distribution": dict(outcomes.most_common(5)),
        },
        "interpretations": [
            "Наведені статистики відображають фактичний розподіл у поточній вибірці, а не юридичну оцінку.",
            "Різниця в частотах потребує перевірки на повноту даних, критерії відбору та процесуальний контекст.",
        ],
        "suggestions": recommendation,
        "limitations": [
            "Не всі записи мають повну інформацію про суд або результат.",
            "Можливі відмінності можуть бути причиною відмінностей у метаданих, а не змісту справ.",
        ],
    }
