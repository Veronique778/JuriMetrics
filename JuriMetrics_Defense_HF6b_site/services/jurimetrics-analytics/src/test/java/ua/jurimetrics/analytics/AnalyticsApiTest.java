package ua.jurimetrics.analytics;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@SpringBootTest
@AutoConfigureMockMvc
class AnalyticsApiTest {
    @Autowired
    private MockMvc mockMvc;

    @Test
    void healthReportsServiceAndMethodologyVersions() throws Exception {
        mockMvc.perform(get("/api/v1/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ok"))
                .andExpect(jsonPath("$.methodologyVersion").value("1.0.0"));
    }

    @Test
    void calculatesEntropyAndCandidateDiscrepancy() throws Exception {
        String request = """
                {
                  "methodologyVersion": "1.0.0",
                  "similarityThreshold": 0.8,
                  "cases": [
                    {"id":"a","sourceIdentifier":"registry:a","sourceName":"test","datasetVersion":"demo","article":"ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"штраф","sourceUrl":"https://example.test/a","isSynthetic":true},
                    {"id":"b","sourceIdentifier":"registry:b","sourceName":"test","datasetVersion":"demo","article":"Ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"позбавлення волі","sourceUrl":"https://example.test/b","isSynthetic":true}
                  ]
                }
                """;
        mockMvc.perform(post("/api/v1/analytics/analyze")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.eligibleSampleSize").value(2))
                .andExpect(jsonPath("$.metrics.normalizedEntropy").value(1.0))
                .andExpect(jsonPath("$.candidateDiscrepancies.length()").value(1))
                .andExpect(jsonPath("$.candidateDiscrepancies[0].similarity").value(1.0));
    }

    @Test
    void rejectsInvalidThreshold() throws Exception {
        mockMvc.perform(post("/api/v1/analytics/analyze")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"methodologyVersion":"1.0.0","similarityThreshold":1.2,"cases":[]}
                                """))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.code").value("invalid_request"));
    }

    @Test
    void exposesFocusedSimilarityAndComparisonEndpoints() throws Exception {
        String request = sampleRequest("""
                {"id":"a","article":"ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"штраф","sourceUrl":"https://example.test/a"},
                {"id":"b","article":"Ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"інший результат","sourceUrl":"https://example.test/b"}
                """);
        mockMvc.perform(post("/api/v1/analytics/similarity")
                        .contentType(MediaType.APPLICATION_JSON).content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.sampleSize").value(2))
                .andExpect(jsonPath("$.pairCount").value(1))
                .andExpect(jsonPath("$.pairs.length()").value(1))
                .andExpect(jsonPath("$.pairs[0].similarity").value(1.0))
                .andExpect(jsonPath("$.pairs[0].sharedFeatures.length()").value(5));
        mockMvc.perform(post("/api/v1/analytics/compare")
                        .contentType(MediaType.APPLICATION_JSON).content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.sampleSize").value(2))
                .andExpect(jsonPath("$.comparison.caseAId").value("a"))
                .andExpect(jsonPath("$.comparison.caseBId").value("b"))
                .andExpect(jsonPath("$.comparison.outcomeA").value("штраф"));
    }

    @Test
    void providesOutcomeDistributionAndWilsonUncertainty() throws Exception {
        String request = sampleRequest("""
                {"id":"a","article":"ст. 1","outcome":"штраф"},
                {"id":"b","article":"ст. 1","outcome":"штраф"},
                {"id":"c","article":"ст. 1","outcome":"інший результат"},
                {"id":"d","article":"ст. 1"}
                """);
        mockMvc.perform(post("/api/v1/analytics/outcome-distribution")
                        .contentType(MediaType.APPLICATION_JSON).content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.sampleSize").value(3))
                .andExpect(jsonPath("$.missingOutcomeCount").value(1))
                .andExpect(jsonPath("$.relativeFrequencies['штраф']").value(2.0 / 3.0))
                .andExpect(jsonPath("$.normalizedEntropy").exists());
        mockMvc.perform(post("/api/v1/analytics/uncertainty")
                        .contentType(MediaType.APPLICATION_JSON).content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.outcomeIntervals['штраф'].count").value(2))
                .andExpect(jsonPath("$.outcomeIntervals['штраф'].lower95").value(0.207655))
                .andExpect(jsonPath("$.outcomeIntervals['штраф'].upper95").value(0.93851))
                .andExpect(jsonPath("$.warnings.length()").value(3));
    }

    @Test
    void inconsistencyEndpointReturnsOnlyComparableOutcomeCandidates() throws Exception {
        String request = sampleRequest("""
                {"id":"a","article":"ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"штраф"},
                {"id":"b","article":"Ст. 1","articlePart":"1","category":"кримінальна","proceduralContext":"перша","circumstances":{"amount":"100"},"outcome":"інший результат"}
                """);
        mockMvc.perform(post("/api/v1/analytics/inconsistencies")
                        .contentType(MediaType.APPLICATION_JSON).content(request))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.candidateDiscrepancies.length()").value(1))
                .andExpect(jsonPath("$.metrics.pairwiseDisagreement").value(1.0));
    }

    @Test
    void compareRequiresExactlyTwoUniqueCases() throws Exception {
        mockMvc.perform(post("/api/v1/analytics/compare")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(sampleRequest("""
                                {"id":"a","article":"ст. 1"},
                                {"id":"b","article":"ст. 1"},
                                {"id":"c","article":"ст. 1"}
                                """)))
                        .andExpect(status().isUnprocessableEntity())
                .andExpect(jsonPath("$.code").value("comparison_requires_two_cases"));
    }

    private String sampleRequest(String cases) {
        return """
                {"methodologyVersion":"1.0.0","similarityThreshold":0.8,"cases":[%s]}
                """.formatted(cases);
    }
}
