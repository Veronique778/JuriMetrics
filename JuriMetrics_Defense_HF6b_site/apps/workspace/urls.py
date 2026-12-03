from django.urls import path
from . import views

app_name = "workspace"
urlpatterns = [
    path("", views.home, name="home"),
    path("login/", views.AccountLoginView.as_view(), name="login"),
    path("register/", views.register, name="register"),
    path("profile/", views.profile, name="profile"),
    path("password/", views.AccountPasswordChangeView.as_view(), name="password"),
    path("history/", views.history, name="history"),
    path("history/clear/", views.clear_history, name="clear_history"),
    path("history/export.json", views.export_history, name="export_history"),
    path("history/import/", views.import_history, name="import_history"),
    path("history/<int:pk>/favorite/", views.toggle_favorite, name="favorite"),
    path("cases/<int:pk>/favorite/", views.save_case, name="save-case"),
    path("history/<int:pk>/delete/", views.delete_activity, name="delete"),
    path("history/<int:pk>/replay/", views.replay, name="replay"),
    path("api/suggestions/", views.suggestions, name="suggestions"),
]
