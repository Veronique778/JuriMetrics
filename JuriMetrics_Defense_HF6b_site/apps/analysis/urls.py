from django.urls import path

from analysis import views
from analysis import intelligence_v12_views, quick_v17_views


urlpatterns = [
    path("quick/<int:pk>/evidence.json", quick_v17_views.quick_analysis_export, name="quick-analysis-export"),
    path("quick/", quick_v17_views.quick_jurimetry, name="quick-jurimetry-v17"),
    path("intelligence/", intelligence_v12_views.intelligence_v12, name="legal-intelligence-v12"),
    path("uncertainty-v12/", intelligence_v12_views.uncertainty_v12, name="uncertainty-index-v12"),
    path("", views.research_project_list, name="research-project-list"),
    path("graph/", views.research_knowledge_graph, name="research-knowledge-graph"),
    path("hypotheses/", views.research_hypothesis_lab, name="research-hypothesis-lab"),
    path("assistant/", views.research_assistant, name="research-assistant"),
    path("new/", views.research_project_create, name="research-project-create"),
    path("<int:pk>/", views.research_project_detail, name="research-project-detail"),
    path("<int:pk>/edit/", views.research_project_edit, name="research-project-edit"),
    path(
        "<int:pk>/duplicate/",
        views.research_project_duplicate,
        name="research-project-duplicate",
    ),
    path("<int:pk>/delete/", views.research_project_delete, name="research-project-delete"),
    path("<int:pk>/compare/", views.compare_project_runs, name="research-run-compare"),
    path(
        "<int:project_pk>/runs/<int:run_pk>/report.csv",
        views.analysis_report_csv,
        name="analysis-report-csv",
    ),
    path(
        "<int:project_pk>/runs/<int:run_pk>/reproduce/",
        views.reproduce_analysis_run,
        name="analysis-run-reproduce",
    ),
    path(
        "<int:project_pk>/runs/<int:run_pk>/sensitivity/",
        views.analysis_sensitivity,
        name="analysis-sensitivity",
    ),
    path(
        "<int:project_pk>/runs/<int:run_pk>/review/",
        views.review_candidate_discrepancy,
        name="analysis-discrepancy-review",
    ),
]
