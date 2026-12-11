-- Found with EXPLAIN ANALYZE (docs/explain-queries.txt): the dashboard's "last 5000 decisions" latency percentiles and the
-- live feed did a parallel sequential scan + top-N sort of the whole decisions table (127 ms at 1M rows, polled every 2.5 s).
-- A descending index on decided_at turns it into an index scan that stops after 5000 rows.
CREATE INDEX decisions_recent ON decisions (decided_at DESC);
