"""Tiny versioned-SQL migration runner: db/migrations/NNNN_name.sql applied once, in order, each in a transaction."""

from __future__ import annotations

import os
from pathlib import Path

import psycopg

DEFAULT_DIR = Path(os.environ.get("MIGRATIONS_DIR", Path(__file__).resolve().parents[3] / "db" / "migrations"))
LOCK_KEY = 726_011  # advisory lock so concurrent starters do not race


def migrate(dsn: str, directory: Path = DEFAULT_DIR) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
            for path in sorted(directory.glob("*.sql")):
                if path.stem in done:
                    continue
                with conn.transaction():
                    conn.execute(path.read_text(encoding="utf-8"))
                    conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
                applied.append(path.stem)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_KEY,))
    return applied
