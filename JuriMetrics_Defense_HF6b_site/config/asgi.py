"""ASGI entrypoint; ensure local apps/ layout resolves outside manage.py too."""
import os
import sys
from pathlib import Path
from django.core.asgi import get_asgi_application

ROOT = Path(__file__).resolve().parents[1]
APPS_DIR = str(ROOT / 'apps')
if APPS_DIR not in sys.path:
    sys.path.insert(0, APPS_DIR)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.base')
application = get_asgi_application()
