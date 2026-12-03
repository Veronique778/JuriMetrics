package ua.jurimetrics.analytics.api;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

public record CaseObservation(
        @NotBlank @Size(max = 80) String id,
        @Size(max = 160) String sourceIdentifier,
        @Size(max = 200) String sourceName,
        @Size(max = 120) String datasetVersion,
        @Size(max = 1000) String sourceUrl,
        @NotBlank @Size(max = 100) String article,
        @Size(max = 80) String articlePart,
        @Size(max = 160) String category,
        @Size(max = 255) String proceduralContext,
        @Size(max = 100) Map<@NotBlank @Size(max = 80) String, @Size(max = 500) String> circumstances,
        @Size(max = 255) String outcome,
        boolean isSynthetic
) {
    public CaseObservation {
        circumstances = circumstances == null
                ? Map.of()
                : Collections.unmodifiableMap(new HashMap<>(circumstances));
        sourceIdentifier = sourceIdentifier == null ? "" : sourceIdentifier;
        sourceName = sourceName == null ? "" : sourceName;
        datasetVersion = datasetVersion == null ? "" : datasetVersion;
        sourceUrl = sourceUrl == null ? "" : sourceUrl;
        articlePart = articlePart == null ? "" : articlePart;
        category = category == null ? "" : category;
        proceduralContext = proceduralContext == null ? "" : proceduralContext;
        outcome = outcome == null ? "" : outcome;
    }
}
