package ua.jurimetrics.analytics;

import org.junit.jupiter.api.Test;
import ua.jurimetrics.analytics.api.AnalysisRequest;
import ua.jurimetrics.analytics.api.AnalysisResponse;
import ua.jurimetrics.analytics.api.CaseObservation;
import ua.jurimetrics.analytics.service.AnalyticsException;
import ua.jurimetrics.analytics.service.AnalyticsService;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AnalyticsServiceTest {
    private final AnalyticsService service = new AnalyticsService();

    @Test
    void emptySampleHasNoEntropyOrDisagreement() {
        AnalysisResponse result = service.analyze(
                new AnalysisRequest("1.0.0", 0.8, List.of())
        );
        assertEquals(0, result.sampleSize());
        assertNull(result.metrics().normalizedEntropy());
        assertNull(result.metrics().pairwiseDisagreement());
    }

    @Test
    void oneObservedOutcomeHasZeroEntropyButIsNotCalledCertain() {
        AnalysisResponse result = service.analyze(new AnalysisRequest(
                "1.0.0",
                0.8,
                List.of(observation("a", "same"), observation("b", "same"))
        ));
        assertNull(result.metrics().normalizedEntropy());
        assertEquals(0.0, result.metrics().modalDisagreement());
        assertEquals(0.0, result.metrics().pairwiseDisagreement());
        assertTrue(result.warnings().stream()
                .anyMatch(warning -> warning.contains("не означає правової визначеності")));
    }

    @Test
    void unknownFeaturesDoNotCountAsMatches() {
        CaseObservation first = observation("a", "same");
        CaseObservation second = new CaseObservation(
                "b", "", "", "", "", "ст. 1", "1", "категорія", "перша", Map.of(), "other", false
        );
        AnalysisResponse result = service.analyze(new AnalysisRequest(
                "1.0.0", 0.8, List.of(first, second)
        ));
        assertEquals(0, result.eligibleSampleSize());
        assertEquals(2, result.exclusions().get("no_comparable_partner"));
    }

    @Test
    void differentOutcomesAreFlaggedWithFeatureBreakdown() {
        AnalysisResponse result = service.analyze(new AnalysisRequest(
                "1.0.0",
                0.8,
                List.of(observation("b", "other"), observation("a", "same"))
        ));
        assertEquals(1, result.candidateDiscrepancies().size());
        assertEquals("a", result.candidateDiscrepancies().getFirst().caseAId());
        assertEquals(1.0, result.candidateDiscrepancies().getFirst().similarity());
        assertEquals(1.0, result.metrics().pairwiseDisagreement());
    }

    @Test
    void distributionUsesKnownOutcomeDenominatorAndCorrectEntropy() {
        AnalysisResponse.OutcomeDistributionResponse result = service.outcomeDistribution(
                new AnalysisRequest(
                        "1.0.0",
                        0.8,
                        List.of(
                                observation("a", "same"),
                                observation("b", "same"),
                                observation("c", "other"),
                                observation("d", "")
                        )
                )
        );
        assertEquals(3, result.sampleSize());
        assertEquals(1, result.missingOutcomeCount());
        assertEquals(2, result.counts().get("same"));
        assertEquals(2.0 / 3.0, result.relativeFrequencies().get("same"), 0.000000000001);
        assertEquals(1.0, result.relativeFrequencies().values().stream()
                .mapToDouble(Double::doubleValue).sum(), 0.000000000001);
        assertEquals(0.636514, result.entropy(), 0.000001);
        assertEquals(0.918296, result.normalizedEntropy(), 0.000001);
    }

    @Test
    void singleOutcomeHasZeroShannonButUndefinedNormalizedEntropy() {
        AnalysisResponse.OutcomeDistributionResponse result = service.outcomeDistribution(
                new AnalysisRequest(
                        "1.0.0",
                        0.8,
                        List.of(observation("a", "same"), observation("b", "same"))
                )
        );
        assertEquals(0.0, result.entropy());
        assertNull(result.normalizedEntropy());
    }

    @Test
    void rejectsAnUnsupportedMethodologyVersion() {
        AnalyticsException exception = assertThrows(
                AnalyticsException.class,
                () -> service.analyze(new AnalysisRequest(
                        "9.9", 0.8, List.of(observation("a", "x"))
                ))
        );
        assertEquals("incompatible_methodology_version", exception.code());
    }

    private CaseObservation observation(String id, String outcome) {
        return new CaseObservation(
                id,
                "source-" + id,
                "test source",
                "demo-v1",
                "https://example.test/" + id,
                "ст. 1",
                "1",
                "категорія",
                "перша",
                Map.of("amount", "1000"),
                outcome,
                false
        );
    }
}
