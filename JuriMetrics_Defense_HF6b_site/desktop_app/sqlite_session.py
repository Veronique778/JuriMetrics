"""Short-lived SQLite transactions for desktop files, including Windows backups."""
from contextlib import closing, contextmanager
import sqlite3


@contextmanager
def transaction(*args, **kwargs):
    with closing(sqlite3.connect(*args, **kwargs)) as connection, connection:
        yield connection
