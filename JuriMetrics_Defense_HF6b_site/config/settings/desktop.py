"""Windows pywebview profile: private SQLite, loopback Waitress and WhiteNoise."""
import os
from pathlib import Path

from .base import *  # noqa: F403

DEBUG = False
ALLOWED_HOSTS = ['127.0.0.1', 'localhost']
STATIC_ROOT = Path(os.environ['JURIMETRICS_DESKTOP_STATIC_ROOT'])
MIDDLEWARE.insert(1, 'whitenoise.middleware.WhiteNoiseMiddleware')
# Serving from loopback HTTP, not a public internet endpoint; do not force HTTPS.
SECURE_SSL_REDIRECT = False
SESSION_COOKIE_SECURE = False
CSRF_COOKIE_SECURE = False
SECURE_HSTS_SECONDS = 0
SECURE_HSTS_PRELOAD = False
SECURE_HSTS_INCLUDE_SUBDOMAINS = False
SESSION_COOKIE_SAMESITE = 'Lax'
# Persistent pywebview profile must keep login across desktop restarts.
SESSION_EXPIRE_AT_BROWSER_CLOSE = False
CSRF_COOKIE_SAMESITE = 'Lax'
# Desktop is not public hosting; never accept user-configurable arbitrary hosts.
CSRF_TRUSTED_ORIGINS = []

JURIMETRICS_DATA_HOME = Path(os.environ["JURIMETRICS_DESKTOP_HOME"])

JURIMETRICS_DESKTOP_MODE = True
