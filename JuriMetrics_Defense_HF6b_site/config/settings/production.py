import os

from .base import *

from django.core.exceptions import ImproperlyConfigured

DEBUG = False
if SECRET_KEY == "dev-only-not-for-production":
    raise ImproperlyConfigured("DJANGO_SECRET_KEY must be set in production.")
if not ALLOWED_HOSTS:
    raise ImproperlyConfigured("DJANGO_ALLOWED_HOSTS must be set in production.")
ON_RENDER = bool(os.environ.get("RENDER")) or bool(
    os.environ.get("RENDER_EXTERNAL_HOSTNAME")
)
# Render terminates TLS and redirects public HTTP traffic to HTTPS at its edge.
# Redirecting again inside Django creates a loop because the edge-to-app hop is HTTP.
SECURE_SSL_REDIRECT = os.environ.get(
    "SECURE_SSL_REDIRECT", "false" if ON_RENDER else "true"
).lower() in {
    "1",
    "true",
    "yes",
}
SESSION_COOKIE_SECURE = True
CSRF_COOKIE_SECURE = True
SECURE_HSTS_SECONDS = int(os.environ.get("SECURE_HSTS_SECONDS", "31536000"))
SECURE_HSTS_INCLUDE_SUBDOMAINS = True
SECURE_HSTS_PRELOAD = True
if os.environ.get(
    "TRUST_PROXY_HEADERS", "true" if ON_RENDER else "false"
).lower() in {"1", "true", "yes"}:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
# Production static assets served through WhiteNoise behind HTTPS reverse proxy.
STATIC_ROOT = BASE_DIR / "staticfiles"
MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")
