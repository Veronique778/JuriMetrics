"""Desktop profile integrity + Django migrations for the *live* private SQLite."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from desktop_app.runtime import configure_environment, profile_root, project_root, desktop_instance_lock,backup_database


def main():
    import os
    home=profile_root()
    with desktop_instance_lock(home):
        configure_environment(home,project_root())
        from django.conf import settings
        import django
        django.setup()
        from django.core.management import call_command
        from django.db import connections
        actual=Path(settings.DATABASES['default']['NAME']).resolve()
        assert actual==(home/'db.sqlite3').resolve(), 'Unexpected database path'
        print('Active Desktop database:',actual)
        if actual.exists():
            backup=backup_database(actual,home/'backups',prefix='startup')
            print('Protected snapshot:',backup)
        call_command('check')
        call_command('migrate',interactive=False,verbosity=1)
        connections.close_all()
        print('Desktop profile is ready. Court decisions and saved history are local to:',home)


if __name__=='__main__':
    main()
