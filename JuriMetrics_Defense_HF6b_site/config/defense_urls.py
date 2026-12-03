from django.http import JsonResponse
from django.urls import path

from .urls import urlpatterns as application_urls


def ready(request):
    return JsonResponse({"service": "jurimetrics-defense-hf6b"})


urlpatterns = [path("__defense_ready__/", ready), *application_urls]