# Database design

PostgreSQL 16. Plain versioned SQL migrations (`db/migrations/*.sql`, applied by a 20-line runner under an advisory
lock). Business rules are enforced **in the database as well as in code**.

## ER diagram

```mermaid
erDiagram
    TRANSACTIONS ||--o| DECISIONS : "is decided by"
    DECISIONS    ||--o| CASES     : "review opens (trigger)"
    TRANSACTIONS {
        text txn_id PK
        text card_id
        text merchant_id
        int  mcc
        numeric_14_2 amount "CHECK > 0"
        text channel "CHECK pos|online|atm"
        char2 country
        float lat "CHECK -90..90"
        float lon "CHECK -180..180"
        timestamptz ts
    }
    DECISIONS {
        text txn_id PK_FK
        text decision "CHECK approve|review|decline"
        real score "CHECK 0..1"
        text_array reasons "CHECK non-approve has a reason"
        jsonb rule_hits
        jsonb features
        jsonb contributions "TreeSHAP"
        text model_version
        real latency_ms
        timestamptz decided_at
    }
    CASES {
        bigserial id PK
        text txn_id UK_FK
        text status "open|confirmed_fraud|legit"
        real priority
        text claimed_by
        timestamptz lease_until
        text analyst
        text analyst_note
        text summary
        text summary_source
        int version "optimistic lock"
        timestamptz resolved_at
    }
```

## Constraints and triggers (what the database refuses on its own)

| Rule | Mechanism |
|---|---|
| amount > 0, coordinates in range, channel / decision / status from a closed set | `CHECK` |
| A non-approve decision must carry a reason | `CHECK (decision = 'approve' OR cardinality(reasons) > 0)` |
| A transaction has at most one decision, a decision at most one case | PK on `decisions.txn_id`, `UNIQUE cases.txn_id` |
| Decisions are an audit record: never edited | `BEFORE UPDATE` trigger raises `integrity_constraint_violation` |
| A `review` decision opens a case atomically with the insert | `AFTER INSERT … WHEN (NEW.decision = 'review')` trigger |
| A case is either open (no analyst, no `resolved_at`) or resolved (both set) | `CHECK ((status = 'open') = (resolved_at IS NULL AND analyst IS NULL))` |
| A lease has an owner and an expiry, or neither | `CHECK ((claimed_by IS NULL) = (lease_until IS NULL))` |
| A resolved case is final (the verdict is a future training label) | `BEFORE UPDATE` trigger |
| Re-delivered messages never duplicate rows | `INSERT … ON CONFLICT (txn_id) DO NOTHING` |

All of these have a test that attacks them with raw SQL, bypassing the application (`tests/test_pg_repository.py`).

## Indexes and why

Measured by `api/tools/explain_report.py` on 1 000 000 transactions, 1 000 000 decisions and 40 000 cases of which 400
are open (full output: [`explain-queries.txt`](explain-queries.txt)).

| Index | Size | Purpose |
|---|---|---|
| `cases_open_queue (priority DESC, created_at) WHERE status = 'open'` | **32 kB** (a full index on the same columns: 1 248 kB) | The analyst queue. Resolved cases are the vast majority and never need to be found by priority, so they are left out. |
| `transactions_ts_brin (ts)` BRIN | **32 kB** (B-tree: 21 MB, ~650× smaller) | Append-only, naturally time-ordered table: BRIN stores one min/max per 32 pages. |
| `transactions_card_ts (card_id, ts DESC)` | 43 MB | "Previous transactions on this card" in the case view: `LIMIT 8` index scan. |
| `decisions_decision_time (decision, decided_at DESC)` | – | Filtered live feed (`decision = 'decline'`). |
| `decisions_recent (decided_at DESC)` (migration 0002) | 39 MB | Dashboard percentiles + unfiltered feed. Added after EXPLAIN showed the problem (below). |

### Evidence: the claim query

`SELECT id FROM cases WHERE status = 'open' AND (lease_until IS NULL OR lease_until < now()) ORDER BY priority DESC, created_at LIMIT 1 FOR UPDATE SKIP LOCKED`

```
Limit (actual rows=1 loops=1)
  ->  LockRows (actual rows=1 loops=1)
        ->  Index Scan using cases_open_queue on cases (actual rows=1 loops=1)
              Filter: ((status = 'open') AND ((lease_until IS NULL) OR (lease_until < now())))
Execution Time: 0.054 ms
```

`FOR UPDATE SKIP LOCKED` is why twelve analysts hammering the queue neither block nor receive the same case (tested with
12 threads over 24 cases: every case handled exactly once).

### Evidence: BRIN vs B-tree, honestly

| Query: one hour of transactions out of 1 M | Index | Execution time |
|---|---|---|
| `ts >= … AND ts < …` | BRIN (32 kB) | 1.04 ms (lossy bitmap heap scan, 5 216 rows rechecked) |
| same | B-tree (21 MB) | 0.44 ms |

The B-tree is 2× faster and 650× larger. For a table that grows by millions of rows a day, and where range scans are
reporting queries rather than the hot path, BRIN is the better trade. The hot path (point lookups by `txn_id`, by card)
uses B-trees.

### Evidence: a missing index found with EXPLAIN (migration 0002)

The dashboard computes latency percentiles over the last 5 000 decisions every 2.5 s:

```
-- before: no index on decided_at
Gather Merge → Sort (top-N heapsort) → Parallel Seq Scan on decisions (333333 rows x3 workers)
Execution Time: 121.872 ms
-- after: decisions_recent (decided_at DESC)
Limit → Index Scan using decisions_recent ... (rows=5000)
Execution Time: 1.770 ms          (69x faster)
```

## Other notes
* `NUMERIC(14,2)` for money: no floating point in storage. (The feature pipeline uses `double` because the model does.)
* `jsonb` stores the exact feature vector and the TreeSHAP contributions used for each decision, so any decision can
  be explained or re-scored months later even after the model changes (`model_version` is stored with it).
* Out of scope for a one-day build (see README roadmap): range-partitioning `transactions` by month and detaching old
  partitions instead of `DELETE`.
