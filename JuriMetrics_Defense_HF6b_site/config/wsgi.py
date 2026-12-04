"""WSGI entrypoint; ensure local apps/ layout resolves outside manage.py too."""
import os
import sys
from pathlib import Path
from django.core.wsgi import get_wsgi_application

ROOT = Path(__file__).resolve().parents[1]
APPS_DIR = str(ROOT / 'apps')
if APPS_DIR not in sys.path:
    sys.path.insert(0, APPS_DIR)
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings.base')
application = get_wsgi_application()

# Render is the public demonstration host for this project, so seed fictional
# sample rows there by default. Other hosts remain opt-in. The command is
# idempotent and never imports the private desktop profile.
demo_seed = os.environ.get('JURIMETRICS_DEMO_SEED')
if demo_seed is None:
    demo_seed = 'true' if (
        os.environ.get('RENDER') or os.environ.get('RENDER_EXTERNAL_HOSTNAME')
    ) else 'false'
if demo_seed.strip().lower() in {'1', 'true', 'yes'}:
    from django.core.management import call_command

    call_command('seed_demo', verbosity=0)
