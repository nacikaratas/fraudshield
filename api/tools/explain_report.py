"""Builds a scratch database, loads synthetic volume with generate_series and prints the sizes + EXPLAIN ANALYZE
evidence quoted in docs/database.md.   usage: python tools/explain_report.py <admin-dsn>"""

from __future__ import annotations

import sys

import psycopg

from fraudshield.infrastructure.migrate import migrate

ROWS = 1_000_000
OPEN_CASES = 400  # of ~40k cases ever opened: the queue is tiny, history is not


def show(conn: psycopg.Connection, title: str, sql: str) -> None:
    print(f"\n=== {title}\n{sql.strip()}\n")
    for (line,) in conn.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) " + sql).fetchall():
        print(line)


def main(admin_dsn: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE IF EXISTS fs_explain")
        admin.execute("CREATE DATABASE fs_explain")
    dsn = admin_dsn.rsplit("/", 1)[0] + "/fs_explain"
    migrate(dsn)
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute(
            f"""INSERT INTO transactions (txn_id, card_id, merchant_id, mcc, amount, channel, country, lat, lon, ts)
                SELECT 't' || g, 'c' || (g % 50000), 'm' || (g % 900), 5411, 10 + (g % 500), 'pos', 'TR', 41, 29,
                       timestamptz '2026-09-01' + (g * interval '2 seconds')
                FROM generate_series(1, {ROWS}) g"""
        )
        c.execute(
            """INSERT INTO decisions (txn_id, decision, score, reasons, features, model_version, latency_ms, decided_at)
                SELECT txn_id, CASE WHEN g % 25 = 0 THEN 'review' ELSE 'approve' END, random()::real,
                       CASE WHEN g % 25 = 0 THEN ARRAY['MODEL_SCORE_ELEVATED'] ELSE '{}' END, '{}', 'v', random() * 5, ts
                FROM (SELECT txn_id, ts, row_number() OVER () AS g FROM transactions) s"""
        )
        # resolve most cases so only a few are open: this is what production looks like (the queue is small, history is large)
        c.execute(
            f"""UPDATE cases SET status = 'legit', analyst = 'a', resolved_at = now() WHERE id NOT IN
                (SELECT id FROM cases ORDER BY id DESC LIMIT {OPEN_CASES})"""
        )
        c.execute("CREATE INDEX transactions_ts_btree ON transactions (ts)")
        c.execute("CREATE INDEX cases_all_queue ON cases (priority DESC, created_at)")
        c.execute(
            "REINDEX INDEX cases_open_queue"
        )  # fair size comparison: drop the dead entries left by the bulk UPDATE
        c.execute("REINDEX INDEX cases_all_queue")
        c.execute("VACUUM (ANALYZE) transactions")  # also summarises the BRIN ranges
        c.execute("VACUUM (ANALYZE) decisions")
        c.execute("ANALYZE cases")
        print(
            f"rows: {ROWS:,} transactions, {c.execute('SELECT count(*) FROM cases').fetchone()[0]:,} cases, {OPEN_CASES} open"
        )
        print("\n=== index sizes")
        for name, size in c.execute(
            """SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) FROM pg_stat_user_indexes
               WHERE indexrelname IN ('transactions_ts_brin','transactions_ts_btree','transactions_card_ts','cases_open_queue','cases_all_queue','decisions_recent')
               ORDER BY pg_relation_size(indexrelid)"""
        ):
            print(f"{name:26s} {size}")
        c.execute("DROP INDEX transactions_ts_btree")
        show(
            c,
            "range scan over one hour of transactions with the BRIN index",
            "SELECT count(*), sum(amount) FROM transactions WHERE ts >= '2026-09-05 10:00' AND ts < '2026-09-05 11:00'",
        )
        c.execute("CREATE INDEX transactions_ts_btree ON transactions (ts)")
        c.execute("DROP INDEX transactions_ts_brin")
        show(
            c,
            "same query with a B-tree instead",
            "SELECT count(*), sum(amount) FROM transactions WHERE ts >= '2026-09-05 10:00' AND ts < '2026-09-05 11:00'",
        )
        c.execute("DROP INDEX cases_all_queue")
        show(
            c,
            "analyst queue (partial index cases_open_queue)",
            "SELECT id FROM cases WHERE status = 'open' ORDER BY priority DESC, created_at LIMIT 1",
        )
        show(
            c,
            "claim the next case: FOR UPDATE SKIP LOCKED",
            "SELECT id FROM cases WHERE status = 'open' AND (lease_until IS NULL OR lease_until < now()) ORDER BY priority DESC, created_at LIMIT 1 FOR UPDATE SKIP LOCKED",
        )
        show(
            c,
            "card history for the case view (transactions_card_ts)",
            "SELECT txn_id, amount, ts FROM transactions WHERE card_id = 'c4242' AND ts <= '2026-09-20' ORDER BY ts DESC LIMIT 8",
        )
        latency_sql = "SELECT percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) FROM (SELECT latency_ms FROM decisions ORDER BY decided_at DESC LIMIT 5000) r"
        c.execute("DROP INDEX decisions_recent")
        show(c, "BEFORE migration 0002: latency percentiles for the dashboard (no index on decided_at)", latency_sql)
        c.execute("CREATE INDEX decisions_recent ON decisions (decided_at DESC)")
        show(c, "AFTER migration 0002: same query with decisions_recent", latency_sql)
    with psycopg.connect(admin_dsn, autocommit=True) as admin:
        admin.execute("DROP DATABASE fs_explain")


if __name__ == "__main__":
    main(sys.argv[1])
