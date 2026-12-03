from django.urls import path
from . import views
from . import claim_views
app_name='legal_ai'
urlpatterns=[
    path('',views.index,name='index'),
    path('claim-report/',claim_views.claim_report,name='claim_report'),
    path('training/',views.training_status,name='training'),
    path('quality/',views.quality_lab_v10_2,name='quality_lab'),
    path('semantic/',views.semantic_v10,name='semantic'),
    path('pairs/<int:pk>/',views.pair_detail,name='pair'),
    path('pairs/<int:pk>/vote/', views.independent_vote, name='independent_vote'),
    path('records/<str:case_id>/',views.record_detail,name='record'),
]
