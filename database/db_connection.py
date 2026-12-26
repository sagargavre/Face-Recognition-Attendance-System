"""
SQLite database connection manager with foreign key enforcement,
row dictionary access, and safe context management.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from config import DB_PATH


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


def get_connection(db_path: Optional[Path | str] = None) -> sqlite3.Connection:
    """
    Create and configure a new SQLite connection.

    Enables:
    - Foreign key cascade constraints
    - WAL journal mode for better concurrent read/write stability
    - Dict-like Row factory
    """
    target_path = Path(db_path) if db_path else DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        conn = sqlite3.connect(
            str(target_path),
            timeout=15.0,
            detect_types=sqlite3.PARSE_DECLTYPES,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to connect to database at {target_path}: {exc}") from exc


@contextmanager
def db_session(db_path: Optional[Path | str] = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager providing a transactional SQLite connection.
    Commits on clean exit, rolls back on exception, and always closes cleanly.
    """
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database transaction error: {exc}") from exc
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
