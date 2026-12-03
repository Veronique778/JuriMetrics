package ua.jurimetrics.analytics.api;

import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import ua.jurimetrics.analytics.service.AnalyticsService;

import java.util.Map;

@RestController
@RequestMapping("/api/v1")
public class AnalyticsController {
    private final AnalyticsService analyticsService;

    public AnalyticsController(AnalyticsService analyticsService) {
        this.analyticsService = analyticsService;
    }

    @GetMapping("/health")
    public Map<String, String> health() {
        return Map.of(
                "status", "ok",
                "serviceVersion", AnalyticsService.SERVICE_VERSION,
                "methodologyVersion", AnalyticsService.METHODOLOGY_VERSION
        );
    }

    @PostMapping("/analytics/analyze")
    public AnalysisResponse analyze(@Valid @RequestBody AnalysisRequest request) {
        return analyticsService.analyze(request);
    }

    @PostMapping("/analytics/similarity")
    public AnalysisResponse.SimilarityResponse similarity(@Valid @RequestBody AnalysisRequest request) {
        return analyticsService.similarity(request);
    }

    @PostMapping("/analytics/compare")
    public AnalysisResponse.ComparisonResponse compare(@Valid @RequestBody AnalysisRequest request) {
        return analyticsService.compare(request);
    }

    @PostMapping("/analytics/outcome-distribution")
    public AnalysisResponse.OutcomeDistributionResponse outcomeDistribution(
            @Valid @RequestBody AnalysisRequest request
    ) {
        return analyticsService.outcomeDistribution(request);
    }

    @PostMapping("/analytics/uncertainty")
    public AnalysisResponse.UncertaintyResponse uncertainty(@Valid @RequestBody AnalysisRequest request) {
        return analyticsService.uncertainty(request);
    }

    @PostMapping("/analytics/inconsistencies")
    public AnalysisResponse inconsistencies(@Valid @RequestBody AnalysisRequest request) {
        return analyticsService.analyze(request);
    }
}
