from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "apps"))

if __name__ == "__main__":
    import os
    from desktop_app.management import select_desktop_profile
    from desktop_app.runtime import DesktopError
    try:
        select_desktop_profile(sys.argv, BASE_DIR)
    except DesktopError as exc:
        print(f"JuriMetrics Desktop CLI error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.base")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)
