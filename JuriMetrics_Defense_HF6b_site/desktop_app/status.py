"""Authenticated read-only desktop status dashboard.

No debugging endpoints/actions that allow unauthenticated local browsers to read files,
run shell commands or change the SQLite database.
"""
from __future__ import annotations

import json
from urllib.request import urlopen

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import connection
from django.http import Http404
from django.shortcuts import render

from .recovery import list_snapshots
from .runtime import profile_root


def desktop_context(request):
    return {'jurimetrics_desktop_mode': bool(getattr(settings, 'JURIMETRICS_DESKTOP_MODE', False))}


def _java_ready() -> bool:
    # URL is from process-managed local settings, not an untrusted request argument.
    origin = settings.ANALYTICS_SERVICE_URL
    if not origin.startswith('http://127.0.0.1:'):
        return False
    try:
        with urlopen(origin + '/api/v1/health', timeout=.6) as response:
            return response.status == 200 and json.load(response).get('status') == 'ok'
    except (OSError, ValueError):
        return False


@login_required
def desktop_status(request):
    if not getattr(settings, 'JURIMETRICS_DESKTOP_MODE', False):
        raise Http404
    from workspace.models import SavedActivity
    home = profile_root()
    from jurimetrics_ai.custom_engine.inference import engine_status
    neural = engine_status()
    status = {
        'version': '17.1.0',
        'history_count': SavedActivity.objects.filter(user=request.user).count(),
        'java_ready': _java_ready(),
        'neural': neural,
        'local_only': True,
    }
    if request.user.is_staff:
        try:
            with connection.cursor() as cursor:
                cursor.execute('PRAGMA quick_check')
                status['database_integrity'] = cursor.fetchone()[0]
        except Exception:
            status['database_integrity'] = 'unknown'
        status['backup_count'] = len(list_snapshots(home))
    response = render(request, 'desktop/status.html', {'status': status})
    response['Cache-Control'] = 'private, no-store'
    return response
