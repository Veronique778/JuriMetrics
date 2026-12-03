"""Run official DSA metadata import inside *the actual desktop profile database*.

Run with desktop closed. This never downloads or scrapes the court registry.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desktop_app.runtime import configure_environment, profile_root, project_root, desktop_instance_lock, DesktopError


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Offline DSA CSV/ZIP metadata -> JuriMetrics Desktop profile")
    parser.add_argument("file", type=Path)
    parser.add_argument("--year", type=int, required=True, choices=(2025, 2026))
    parser.add_argument("--max-rows", type=int, default=10000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.file.is_file():
        parser.error("Файл не існує")
    home=profile_root()
    with desktop_instance_lock(home):
        configure_environment(home, project_root())
        import django
        django.setup()
        from django.core.management import call_command
        from django.db import connections
        from pathlib import Path
        # Do not silently initialize the schema into an unexpected empty file.
        from django.conf import settings
        expected=(home/'db.sqlite3').resolve()
        actual=Path(settings.DATABASES['default']['NAME']).resolve()
        if actual != expected:
            raise DesktopError(f'Wrong SQLite target: {actual}')
        if not args.dry_run and not actual.exists():
            raise DesktopError('Спершу запусти десктопну програму один раз, щоб створити базу й міграції.')
        try:
            call_command('import_edrsr_metadata_v17',str(args.file.resolve()),
                         year=args.year,max_rows=args.max_rows,dry_run=args.dry_run)
        finally:
            connections.close_all()


if __name__=='__main__':
    main()
