from django.urls import path

from decisions import views, smart_views_v17
from decisions import ai_views


urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("search/export.csv", views.export_search_csv, name="decision-export"),
    path("search/", smart_views_v17.search_v17, name="decision-search"),
    path("search/ai-summary/", ai_views.ai_summary, name="ai-summary"),
    path("search/classic/", views.search_decisions, name="decision-search-classic"),
    path("search/load-preliminary/", views.load_preliminary_corpus, name="load-preliminary-corpus"),
    path("decisions/<int:pk>/", views.decision_detail, name="decision-detail"),
    path("cases/<int:pk>/", views.case_detail, name="case-detail"),
    path("analysis/", views.analysis_page, name="analysis"),
    path("system/", views.system_status_v11, name="system-status-v11"),
    path("analysis/seed-demo/", views.seed_analysis_demo, name="analysis-seed-demo"),
    path("imports/", views.import_page, name="decision-import"),
    path("imports/history/", views.import_history, name="import-history"),
    path("recognize-text/", views.recognize_decision_text, name="decision-recognition"),
    path("sources/", views.data_sources, name="data-sources"),
    path("data-quality/", views.data_quality, name="data-quality"),
    path("methodology/", views.methodology, name="methodology"),
    path("about/", views.about, name="about"),
]
