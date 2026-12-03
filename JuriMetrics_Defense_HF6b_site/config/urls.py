from django.contrib import admin
from django.urls import include, path
from django.contrib.auth.views import LogoutView

urlpatterns = [
    path("admin/", admin.site.urls),
    path("account/", include("workspace.urls")),
    path("logout/", LogoutView.as_view(next_page="dashboard"), name="logout"),
    path("control/", include("control_center.urls")),
    path("", include("decisions.urls")),
    path("research/", include("analysis.urls")),
    path("legal-ai/", include("legal_ai.urls")),
]

admin.site.site_header = "JuriMetrics · Адміністрування"
admin.site.site_title = "JuriMetrics Admin"
admin.site.index_title = "Моделі даних та користувачі"

from desktop_app.status import desktop_status
urlpatterns += [path("desktop/status/", desktop_status, name="desktop-status-v16")]
