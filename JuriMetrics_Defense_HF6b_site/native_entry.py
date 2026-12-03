"""Packaging entry point for the self-contained Windows native edition."""
from desktop_app.native_tk import main

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()   # v22: паралельна обробка текстів у зібраному .exe
    raise SystemExit(main())
