package ua.jurimetrics.analytics.service;

import org.springframework.stereotype.Service;
import ua.jurimetrics.analytics.api.AnalysisRequest;
import ua.jurimetrics.analytics.api.AnalysisResponse;
import ua.jurimetrics.analytics.api.CaseObservation;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

@Service
public class AnalyticsService {
    public static final String METHODOLOGY_VERSION = "1.0.0";
    public static final String SERVICE_VERSION = "1.0.0";
    private static final List<FeatureWeight> SCALAR_WEIGHTS = List.of(
            new FeatureWeight("article", 0.25),
            new FeatureWeight("articlePart", 0.15),
            new FeatureWeight("category", 0.15),
            new FeatureWeight("proceduralContext", 0.15)
    );
    private static final double CIRCUMSTANCE_WEIGHT = 0.30;

    public AnalysisResponse analyze(AnalysisRequest request) {
        List<CaseObservation> cases = validatedCases(request);

        Set<String> comparableCaseIds = new HashSet<>();
        List<AnalysisResponse.CandidateDiscrepancy> discrepancies = new ArrayList<>();
        Set<String> unknownObserved = new TreeSet<>();
        int comparableOutcomePairs = 0;
        int differingOutcomePairs = 0;
        for (int leftIndex = 0; leftIndex < cases.size(); leftIndex++) {
            for (int rightIndex = leftIndex + 1; rightIndex < cases.size(); rightIndex++) {
                CaseObservation left = cases.get(leftIndex);
                CaseObservation right = cases.get(rightIndex);
                Similarity similarity = similarity(left, right);
                unknownObserved.addAll(similarity.unknownFeatures());
                if (similarity.score() == null || similarity.score() < request.similarityThreshold()) {
                    continue;
                }
                comparableCaseIds.add(left.id());
                comparableCaseIds.add(right.id());
                if (!isBlank(left.outcome()) && !isBlank(right.outcome())) {
                    comparableOutcomePairs++;
                    if (!left.outcome().trim().equals(right.outcome().trim())) {
                        differingOutcomePairs++;
                        discrepancies.add(new AnalysisResponse.CandidateDiscrepancy(
                                left.id(),
                                right.id(),
                                left.sourceUrl(),
                                right.sourceUrl(),
                                left.outcome().trim(),
                                right.outcome().trim(),
                                round(similarity.score()),
                                similarity.sharedFeatures(),
                                similarity.differingFeatures(),
                                similarity.unknownFeatures()
                        ));
                    }
                }
            }
        }

        Map<String, Integer> exclusions = new TreeMap<>();
        Map<String, Integer> outcomeCounts = new TreeMap<>();
        for (CaseObservation observation : cases) {
            if (!comparableCaseIds.contains(observation.id())) {
                exclusions.merge("no_comparable_partner", 1, Integer::sum);
            } else if (isBlank(observation.outcome())) {
                exclusions.merge("missing_outcome", 1, Integer::sum);
            } else {
                outcomeCounts.merge(observation.outcome().trim(), 1, Integer::sum);
            }
        }
        int eligibleCount = outcomeCounts.values().stream().mapToInt(Integer::intValue).sum();
        AnalysisResponse.Metrics metrics = calculateMetrics(
                outcomeCounts, eligibleCount, comparableOutcomePairs, differingOutcomePairs
        );
        List<String> warnings = new ArrayList<>();
        warnings.add("Порогове значення є дослідницьким параметром; його потрібно оцінити на вручну перевірених справах.");
        if (eligibleCount < 5) {
            warnings.add("Порівнювана вибірка мала; оцінки є описовими та невизначеними.");
        }
        if (!unknownObserved.isEmpty()) {
            warnings.add("Деякі значення ознак невідомі; їх не зараховано як збіг.");
        }
        if (outcomeCounts.size() == 1) {
            warnings.add("Одна спостережувана категорія має нульову ентропію; це не означає правової визначеності.");
        }
        if (eligibleCount == 0) {
            warnings.add("Немає порівнюваних записів із відомими результатами для обчислення метрик.");
        }
        if (comparableCaseIds.size() > 2 && comparableOutcomePairs < eligibleCount * (eligibleCount - 1) / 2) {
            warnings.add("Парна розбіжність обчислюється лише для безпосередньо порівнюваних пар; об'єднані метрики можуть охоплювати окремі групи.");
        }

        return new AnalysisResponse(
                "completed",
                METHODOLOGY_VERSION,
                SERVICE_VERSION,
                cases.size(),
                eligibleCount,
                Collections.unmodifiableMap(exclusions),
                metrics,
                List.copyOf(discrepancies),
                List.copyOf(warnings)
        );
    }

    public AnalysisResponse.SimilarityResponse similarity(AnalysisRequest request) {
        List<CaseObservation> cases = validatedCases(request);
        List<AnalysisResponse.PairSimilarity> pairs = new ArrayList<>();
        for (int leftIndex = 0; leftIndex < cases.size(); leftIndex++) {
            for (int rightIndex = leftIndex + 1; rightIndex < cases.size(); rightIndex++) {
                CaseObservation left = cases.get(leftIndex);
                CaseObservation right = cases.get(rightIndex);
                Similarity score = similarity(left, right);
                pairs.add(toPair(left, right, score));
            }
        }
        return new AnalysisResponse.SimilarityResponse(
                METHODOLOGY_VERSION,
                SERVICE_VERSION,
                cases.size(),
                pairs.size(),
                request.similarityThreshold(),
                List.copyOf(pairs)
        );
    }

    public AnalysisResponse.ComparisonResponse compare(AnalysisRequest request) {
        List<CaseObservation> cases = validatedCases(request);
        if (cases.size() != 2) {
            throw new AnalyticsException(
                    "comparison_requires_two_cases", "Exactly two cases are required for comparison."
            );
        }
        return new AnalysisResponse.ComparisonResponse(
                METHODOLOGY_VERSION,
                SERVICE_VERSION,
                cases.size(),
                toPair(cases.get(0), cases.get(1), similarity(cases.get(0), cases.get(1)))
        );
    }

    public AnalysisResponse.OutcomeDistributionResponse outcomeDistribution(AnalysisRequest request) {
        List<CaseObservation> cases = validatedCases(request);
        Map<String, Integer> counts = new TreeMap<>();
        int missing = 0;
        for (CaseObservation observation : cases) {
            if (isBlank(observation.outcome())) {
                missing++;
            } else {
                counts.merge(observation.outcome().trim(), 1, Integer::sum);
            }
        }
        int sampleSize = counts.values().stream().mapToInt(Integer::intValue).sum();
        Map<String, Double> frequencies = new TreeMap<>();
        counts.forEach((outcome, count) ->
                frequencies.put(outcome, sampleSize == 0 ? 0.0 : (double) count / sampleSize));
        Double entropy = entropy(counts, sampleSize);
        Double normalizedEntropy = normalizedEntropy(counts, sampleSize);
        List<String> warnings = new ArrayList<>();
        if (missing > 0) {
            warnings.add("Рішення без зазначеного результату виключено з розподілу.");
        }
        if (sampleSize < 5) {
            warnings.add("Вибірка мала; частки є описовими та невизначеними.");
        }
        if (counts.size() == 1) {
            warnings.add("Одна категорія результату не означає правової визначеності.");
        }
        return new AnalysisResponse.OutcomeDistributionResponse(
                METHODOLOGY_VERSION, SERVICE_VERSION, sampleSize, missing, counts, frequencies,
                entropy, normalizedEntropy, List.copyOf(warnings)
        );
    }

    public AnalysisResponse.UncertaintyResponse uncertainty(AnalysisRequest request) {
        AnalysisResponse.OutcomeDistributionResponse distribution = outcomeDistribution(request);
        Map<String, AnalysisResponse.OutcomeInterval> intervals = new TreeMap<>();
        int sampleSize = distribution.sampleSize();
        if (sampleSize > 0) {
            distribution.counts().forEach((outcome, count) -> {
                double proportion = (double) count / sampleSize;
                double denominator = 1.0 + 1.96 * 1.96 / sampleSize;
                double center = (proportion + 1.96 * 1.96 / (2.0 * sampleSize)) / denominator;
                double margin = 1.96 * Math.sqrt(
                        proportion * (1.0 - proportion) / sampleSize
                                + 1.96 * 1.96 / (4.0 * sampleSize * sampleSize)
                ) / denominator;
                intervals.put(outcome, new AnalysisResponse.OutcomeInterval(
                        count, round(proportion), round(Math.max(0.0, center - margin)),
                        round(Math.min(1.0, center + margin))
                ));
            });
        }
        List<String> warnings = new ArrayList<>(distribution.warnings());
        warnings.add("Інтервали Вілсона 95% описують невизначеність частки за вибіркою, а не правову оцінку.");
        if (sampleSize == 0) {
            warnings.add("Немає результатів для оцінювання часток.");
        }
        return new AnalysisResponse.UncertaintyResponse(
                METHODOLOGY_VERSION, SERVICE_VERSION, sampleSize, intervals,
                distribution.normalizedEntropy(), List.copyOf(warnings)
        );
    }

    private List<CaseObservation> validatedCases(AnalysisRequest request) {
        if (!METHODOLOGY_VERSION.equals(request.methodologyVersion())) {
            throw new AnalyticsException(
                    "incompatible_methodology_version",
                    "Unsupported methodology version: " + request.methodologyVersion()
            );
        }
        List<CaseObservation> cases = request.cases().stream()
                .sorted((left, right) -> left.id().compareTo(right.id()))
                .toList();
        Set<String> ids = new HashSet<>();
        for (CaseObservation observation : cases) {
            if (!ids.add(observation.id())) {
                throw new AnalyticsException(
                        "duplicate_case_id", "Case identifiers must be unique in an analysis."
                );
            }
        }
        return cases;
    }

    private AnalysisResponse.PairSimilarity toPair(
            CaseObservation left, CaseObservation right, Similarity similarity
    ) {
        return new AnalysisResponse.PairSimilarity(
                left.id(), right.id(), left.sourceUrl(), right.sourceUrl(), left.outcome(), right.outcome(),
                round(similarity.score()), similarity.sharedFeatures(), similarity.differingFeatures(),
                similarity.unknownFeatures()
        );
    }

    private Double entropy(Map<String, Integer> counts, int sampleSize) {
        if (sampleSize == 0) {
            return null;
        }
        return round(entropyValue(counts, sampleSize));
    }

    private double entropyValue(Map<String, Integer> counts, int sampleSize) {
        double value = 0.0;
        for (int count : counts.values()) {
            double probability = (double) count / sampleSize;
            value -= probability * Math.log(probability);
        }
        return value;
    }

    private Double normalizedEntropy(Map<String, Integer> counts, int sampleSize) {
        if (sampleSize == 0 || counts.size() < 2) {
            return null;
        }
        return round(entropyValue(counts, sampleSize) / Math.log(counts.size()));
    }

    private AnalysisResponse.Metrics calculateMetrics(
            Map<String, Integer> outcomeCounts,
            int sampleSize,
            int comparableOutcomePairs,
            int differingOutcomePairs
    ) {
        Map<String, Integer> counts = new TreeMap<>(outcomeCounts);
        Map<String, Double> frequencies = new TreeMap<>();
        counts.forEach((outcome, count) -> frequencies.put(
                outcome, sampleSize == 0 ? 0.0 : (double) count / sampleSize
        ));
        if (sampleSize == 0) {
            return new AnalysisResponse.Metrics(counts, frequencies, null, null, null);
        }
        int modalCount = 0;
        for (int count : counts.values()) {
            modalCount = Math.max(modalCount, count);
        }
        Double normalizedEntropy = normalizedEntropy(counts, sampleSize);
        Double pairwiseDisagreement = comparableOutcomePairs == 0
                ? null
                : round((double) differingOutcomePairs / comparableOutcomePairs);
        return new AnalysisResponse.Metrics(
                counts,
                frequencies,
                normalizedEntropy,
                round(1.0 - (double) modalCount / sampleSize),
                pairwiseDisagreement
        );
    }

    private Similarity similarity(CaseObservation left, CaseObservation right) {
        double matchingWeight = 0.0;
        List<String> shared = new ArrayList<>();
        List<String> differing = new ArrayList<>();
        List<String> unknown = new ArrayList<>();
        Map<String, String> leftScalars = scalarValues(left);
        Map<String, String> rightScalars = scalarValues(right);
        for (FeatureWeight feature : SCALAR_WEIGHTS) {
            String key = feature.name();
            String leftValue = leftScalars.get(key);
            String rightValue = rightScalars.get(key);
            if (isBlank(leftValue) || isBlank(rightValue)) {
                unknown.add(key);
                continue;
            }
            if (normalize(leftValue).equals(normalize(rightValue))) {
                matchingWeight += feature.weight();
                shared.add(key);
            } else {
                differing.add(key);
            }
        }
        Set<String> featureKeys = new TreeSet<>();
        featureKeys.addAll(left.circumstances().keySet());
        featureKeys.addAll(right.circumstances().keySet());
        if (featureKeys.isEmpty()) {
            unknown.add("circumstances");
        }
        double circumstanceKeyWeight = featureKeys.isEmpty()
                ? 0.0
                : CIRCUMSTANCE_WEIGHT / featureKeys.size();
        for (String key : featureKeys) {
            String leftValue = left.circumstances().get(key);
            String rightValue = right.circumstances().get(key);
            if (isBlank(leftValue) || isBlank(rightValue)) {
                unknown.add("circumstances." + key);
                continue;
            }
            if (normalize(leftValue).equals(normalize(rightValue))) {
                matchingWeight += circumstanceKeyWeight;
                shared.add("circumstances." + key);
            } else {
                differing.add("circumstances." + key);
            }
        }
        Double score = matchingWeight;
        return new Similarity(
                score,
                List.copyOf(shared),
                List.copyOf(differing),
                List.copyOf(unknown)
        );
    }

    private Map<String, String> scalarValues(CaseObservation observation) {
        Map<String, String> values = new LinkedHashMap<>();
        values.put("article", observation.article());
        values.put("articlePart", observation.articlePart());
        values.put("category", observation.category());
        values.put("proceduralContext", observation.proceduralContext());
        return values;
    }

    private String normalize(String value) {
        return Normalizer.normalize(value.trim(), Normalizer.Form.NFKC)
                .toLowerCase(java.util.Locale.ROOT);
    }

    private boolean isBlank(String value) {
        return value == null || value.isBlank();
    }

    private double round(double value) {
        return BigDecimal.valueOf(value).setScale(6, RoundingMode.HALF_UP).doubleValue();
    }

    private record Similarity(
            Double score,
            List<String> sharedFeatures,
            List<String> differingFeatures,
            List<String> unknownFeatures
    ) {
    }

    private record FeatureWeight(String name, double weight) {
    }
}
