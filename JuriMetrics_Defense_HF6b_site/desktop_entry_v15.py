"""PyInstaller entrypoint (run from any working directory)."""
from desktop_app.launcher import main

if __name__ == '__main__':
    raise SystemExit(main())
