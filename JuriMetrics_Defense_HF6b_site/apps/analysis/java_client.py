import logging

import requests
from django.conf import settings


logger = logging.getLogger(__name__)
METHODOLOGY_VERSION = "1.0.0"


class AnalyticsServiceError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def analyze_cases(payload):
    url = f"{settings.ANALYTICS_SERVICE_URL}/api/v1/analytics/analyze"
    timeout = (settings.ANALYTICS_CONNECT_TIMEOUT, settings.ANALYTICS_READ_TIMEOUT)
    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.Timeout as exc:
        logger.warning("Java analytics service timed out at %s", url)
        raise AnalyticsServiceError(
            "analytics_timeout", "Сервіс аналітики не відповів у встановлений час."
        ) from exc
    except requests.ConnectionError as exc:
        logger.warning("Java analytics service is unavailable at %s", url)
        raise AnalyticsServiceError(
            "analytics_unavailable", "Сервіс аналітики зараз недоступний."
        ) from exc
    except requests.RequestException as exc:
        logger.warning("Could not call Java analytics service: %s", exc)
        raise AnalyticsServiceError(
            "analytics_request_failed", "Не вдалося надіслати запит до сервісу аналітики."
        ) from exc

    if not response.ok:
        error_code = "analytics_calculation_failed"
        try:
            body = response.json()
            error_code = body.get("code", error_code) if isinstance(body, dict) else error_code
        except ValueError:
            pass
        logger.warning("Java analytics service returned HTTP %s", response.status_code)
        raise AnalyticsServiceError(
            error_code, "Сервіс не зміг виконати розрахунок для вибраних даних."
        )
    try:
        result = response.json()
    except ValueError as exc:
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Сервіс аналітики повернув некоректну відповідь."
        ) from exc

    required = {
        "status",
        "methodologyVersion",
        "sampleSize",
        "eligibleSampleSize",
        "metrics",
        "warnings",
        "exclusions",
        "candidateDiscrepancies",
        "serviceVersion",
    }
    if not isinstance(result, dict) or not required.issubset(result):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Відповідь сервісу не відповідає API-контракту."
        )
    if result["status"] != "completed" or not isinstance(result["metrics"], dict):
        raise AnalyticsServiceError(
            "analytics_calculation_failed", "Сервіс не підтвердив завершення розрахунку."
        )
    if result["methodologyVersion"] != METHODOLOGY_VERSION:
        raise AnalyticsServiceError(
            "incompatible_methodology_version",
            "Версія методики у відповіді не відповідає запитаній.",
        )
    if (
        type(result["sampleSize"]) is not int
        or type(result["eligibleSampleSize"]) is not int
        or result["sampleSize"] < 0
        or result["eligibleSampleSize"] < 0
        or result["eligibleSampleSize"] > result["sampleSize"]
        or not isinstance(result["serviceVersion"], str)
        or not result["serviceVersion"]
    ):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Відповідь сервісу містить некоректні підсумки."
        )
    metrics = result["metrics"]
    if (
        not isinstance(metrics.get("outcomeCounts"), dict)
        or not isinstance(metrics.get("relativeFrequencies"), dict)
        or not all(
            isinstance(outcome, str) and type(count) is int and count >= 0
            for outcome, count in metrics["outcomeCounts"].items()
        )
        or not all(
            isinstance(outcome, str)
            and isinstance(value, (int, float))
            and 0 <= value <= 1
            for outcome, value in metrics["relativeFrequencies"].items()
        )
        or sum(metrics["outcomeCounts"].values()) != result["eligibleSampleSize"]
        or set(metrics["outcomeCounts"]) != set(metrics["relativeFrequencies"])
        or not all(
            (
                isinstance(metrics.get(field), (int, float))
                and 0 <= metrics[field] <= 1
            )
            or metrics.get(field) is None
            for field in (
                "normalizedEntropy",
                "modalDisagreement",
                "pairwiseDisagreement",
            )
        )
    ):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Відповідь сервісу містить некоректні метрики."
        )
    if (
        not isinstance(result["warnings"], list)
        or not all(isinstance(warning, str) for warning in result["warnings"])
        or not isinstance(result["exclusions"], dict)
        or not all(type(count) is int and count >= 0 for count in result["exclusions"].values())
    ):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Відповідь сервісу містить некоректні поля."
        )
    if not isinstance(result["candidateDiscrepancies"], list):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Список потенційних розбіжностей некоректний."
        )
    pair_fields = {
        "caseAId",
        "caseBId",
        "sourceUrlA",
        "sourceUrlB",
        "outcomeA",
        "outcomeB",
        "similarity",
        "sharedFeatures",
        "differingFeatures",
        "unknownFeatures",
    }
    if any(
        not isinstance(pair, dict)
        or not pair_fields.issubset(pair)
        or not isinstance(pair["similarity"], (int, float))
        or not 0 <= pair["similarity"] <= 1
        or not all(
            isinstance(pair[field], list)
            and all(isinstance(item, str) for item in pair[field])
            for field in ("sharedFeatures", "differingFeatures", "unknownFeatures")
        )
        for pair in result["candidateDiscrepancies"]
    ):
        raise AnalyticsServiceError(
            "analytics_invalid_response", "Потенційна розбіжність має некоректний формат."
        )
    return result
