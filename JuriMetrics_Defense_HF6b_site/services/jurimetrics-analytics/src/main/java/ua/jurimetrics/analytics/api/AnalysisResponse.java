package ua.jurimetrics.analytics.api;

import java.util.List;
import java.util.Map;

public record AnalysisResponse(
        String status,
        String methodologyVersion,
        String serviceVersion,
        int sampleSize,
        int eligibleSampleSize,
        Map<String, Integer> exclusions,
        Metrics metrics,
        List<CandidateDiscrepancy> candidateDiscrepancies,
        List<String> warnings
) {
    public record PairSimilarity(
            String caseAId,
            String caseBId,
            String sourceUrlA,
            String sourceUrlB,
            String outcomeA,
            String outcomeB,
            double similarity,
            List<String> sharedFeatures,
            List<String> differingFeatures,
            List<String> unknownFeatures
    ) {
    }

    public record SimilarityResponse(
            String methodologyVersion,
            String serviceVersion,
            int sampleSize,
            int pairCount,
            double threshold,
            List<PairSimilarity> pairs
    ) {
    }

    public record ComparisonResponse(
            String methodologyVersion,
            String serviceVersion,
            int sampleSize,
            PairSimilarity comparison
    ) {
    }

    public record OutcomeDistributionResponse(
            String methodologyVersion,
            String serviceVersion,
            int sampleSize,
            int missingOutcomeCount,
            Map<String, Integer> counts,
            Map<String, Double> relativeFrequencies,
            Double entropy,
            Double normalizedEntropy,
            List<String> warnings
    ) {
    }

    public record OutcomeInterval(
            int count,
            double proportion,
            double lower95,
            double upper95
    ) {
    }

    public record UncertaintyResponse(
            String methodologyVersion,
            String serviceVersion,
            int sampleSize,
            Map<String, OutcomeInterval> outcomeIntervals,
            Double normalizedEntropy,
            List<String> warnings
    ) {
    }

    public record Metrics(
            Map<String, Integer> outcomeCounts,
            Map<String, Double> relativeFrequencies,
            Double normalizedEntropy,
            Double modalDisagreement,
            Double pairwiseDisagreement
    ) {
    }

    public record CandidateDiscrepancy(
            String caseAId,
            String caseBId,
            String sourceUrlA,
            String sourceUrlB,
            String outcomeA,
            String outcomeB,
            double similarity,
            List<String> sharedFeatures,
            List<String> differingFeatures,
            List<String> unknownFeatures
    ) {
    }
}
