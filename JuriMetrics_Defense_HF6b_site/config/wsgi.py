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

# Optional public source sample. The manifest contains only DSA metadata and
# official URLs; Render retrieves each selected RTF, masks identifiers, and
# stores the sanitized text in its demo database. No local profile DB is read.
if (
    (os.environ.get('RENDER') or os.environ.get('RENDER_EXTERNAL_HOSTNAME'))
    and (
        os.environ.get('JURIMETRICS_EDRSR_SAMPLE_B64')
        or os.path.exists(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'public_demo_sample.json'))
    )
):
    import logging
    from django.core.management import call_command

    try:
        call_command('seed_public_sample', verbosity=0)
    except Exception:
        logging.getLogger(__name__).exception(
            'Could not refresh the selected public EDRSR demo sample.'
        )
