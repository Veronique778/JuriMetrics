# JuriMetrics Analytics API

The Spring Boot service listens on `127.0.0.1:8081` by default. All endpoints use JSON, methodology version `1.0.0`, and the request envelope below. Django calls `/api/v1/analytics/analyze`; the other routes are available for focused integrations and evaluation. `GET /api/v1/health` reports service readiness and both versions.

## Request envelope

```json
{
  "methodologyVersion": "1.0.0",
  "similarityThreshold": 0.8,
  "cases": [
    {
      "id": "decision-123",
      "sourceIdentifier": "optional-source-id",
      "sourceName": "optional dataset name",
      "datasetVersion": "optional dataset version",
      "sourceUrl": "https://example.org/decision/123",
      "article": "ст. 191",
      "articlePart": "1",
      "category": "кримінальна",
      "proceduralContext": "перша інстанція",
      "circumstances": {"amount": "1000", "harm_repaid": "так"},
      "outcome": "штраф",
      "isSynthetic": false
    }
  ]
}
```

`cases` must contain 1–500 observations with unique non-empty IDs. `/analytics/compare` requires exactly two cases; other endpoints accept the request bounds. The similarity threshold is between 0 and 1 and is an experimental parameter, not a legal standard. Outcomes are never used to calculate similarity. Unknown features are reported rather than counted as matches. Empty outcome strings are omitted from outcome statistics.

## Endpoints

| Method and path | Result |
|---|---|
| `GET /api/v1/health` | `status`, `serviceVersion`, `methodologyVersion` |
| `POST /api/v1/analytics/analyze` | Combined outcome metrics and similar-pair discrepancy candidates (the Django UI uses this route) |
| `POST /api/v1/analytics/similarity` | Input `sampleSize`, generated `pairCount`, threshold, and explanation for every pair: score, shared, differing, and unknown features |
| `POST /api/v1/analytics/compare` | `sampleSize: 2` and nested similarity explanation/outcomes for exactly two cases |
| `POST /api/v1/analytics/outcome-distribution` | Counts, frequencies, Shannon entropy, normalized entropy, missing outcomes and warnings |
| `POST /api/v1/analytics/uncertainty` | Wilson 95% confidence intervals for each observed outcome proportion and normalized entropy |
| `POST /api/v1/analytics/inconsistencies` | Combined analysis response with candidate pairs whose known outcomes differ and whose feature similarity meets the requested threshold |

Pairwise disagreement is based only on directly comparable pairs with known outcomes. Normalized entropy is `null` if there are fewer than two observed outcome categories because the `ln(k)` denominator is then zero; Shannon entropy remains zero for one observed category. Distribution-level entropy is descriptive and may pool the requested sample; it does not establish legal uncertainty, inconsistency, error, bias, or misconduct. Wilson intervals describe sampling uncertainty under a proportion model and do not adjust for case selection or dependence.

## Errors

Malformed or bean-validation-invalid requests return HTTP 400. Structurally valid requests that violate an analytics rule return HTTP 422. Both use a stable JSON code and message, for example:

```json
{"code":"invalid_request","message":"Request validation failed."}
```

Other codes include `incompatible_methodology_version`, `duplicate_case_id`, and `comparison_requires_two_cases`. Clients should treat service errors as failures and must not substitute fabricated analytics.
