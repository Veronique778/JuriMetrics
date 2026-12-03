from django.urls import path
from . import views
app_name = 'control_center'
urlpatterns = [
    path('', views.home, name='home'),
    path('records/', views.records, name='records'),
    path('audit/', views.audit, name='audit'),
    path('audit/export/', views.audit_export, name='audit_export'),
    path('quality/', views.quality, name='quality'),
    path('models/', views.models, name='models'),
    path('diagnostic/', views.diagnostic, name='diagnostic'),
    path('science/', views.science, name='science'),
    path('review-quality/', views.review_quality, name='review_quality'),
    path('defense/', views.defense, name='defense'),
    path('science/download/', views.science_download, name='science_download'),
]
