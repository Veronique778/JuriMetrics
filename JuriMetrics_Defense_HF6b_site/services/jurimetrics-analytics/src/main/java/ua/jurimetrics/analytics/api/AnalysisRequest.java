package ua.jurimetrics.analytics.api;

import jakarta.validation.Valid;
import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.Size;

import java.util.List;

public record AnalysisRequest(
        @NotBlank @Size(max = 40) String methodologyVersion,
        @DecimalMin("0.0") @DecimalMax("1.0") double similarityThreshold,
        @NotEmpty @Size(max = 500) List<@Valid CaseObservation> cases
) {
}
