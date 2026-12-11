# ADR 0002 — One feature definition, and an atomic Lua feature store

**Status:** accepted · **Date:** 2026-12-11

## Context
Training/serving skew is the classic way fraud models silently fail: the notebook computes `txn_count_1h` one way, the
service another. Velocity features also have a concurrency trap: if two transactions of the same card are scored at
the same moment and each does *read history → score → write itself*, neither sees the other, and a burst of 20
parallel card-testing charges looks like 20 isolated ones.

## Decision
1. **A single pure function** `compute_features(txn, snapshot)` (`domain/features.py`) is the only definition of every
   feature. A `CardSnapshot` is "what we knew about the card strictly before this transaction".
2. A **feature store port** returns that snapshot *and records the transaction in the same step*:
   `snapshot_and_record(txn)`. Two implementations: `InMemoryFeatureStore` (training replay, unit tests) and
   `RedisFeatureStore`.
3. The Redis implementation is **one Lua script = one atomic round trip**: read the 24 h sorted set + card hash, then
   write the new event, update running mean/count, prune old events and set TTLs.
4. **Training builds its dataset by replaying history through the same store/function** in event-time order, so the
   model is trained on exactly what serving will compute. A parity test runs 4 000+ generated transactions through
   both stores and requires identical feature vectors; a concurrency test fires 60 parallel transactions of one card
   at one timestamp and requires that each one sees a different number of predecessors (a permutation of 0…59).
5. The whole system uses **event time** (the transaction timestamp), never wall-clock, so replays are deterministic.

## Consequences
* (+) Skew can only come from the snapshot, and the snapshot is covered by the parity test.
* (+) Velocity cannot be evaded by parallelism. The hot path is one Redis round trip (≈0.5 ms locally).
* (+) Re-delivered messages are idempotent: `fs:seen:{txn_id}` makes the script skip the write.
* (−) Business logic is *not* in Lua: it only moves data. That keeps the script small (30 lines) and testable.
* (−) Known edge: if a worker crashes *after* the Redis write but *before* the PostgreSQL insert, the retry is scored
  with a snapshot that already contains the transaction itself (one extra event). The decision is still persisted once;
  we accept a marginally inflated velocity on a rare retry rather than a two-phase protocol across Redis and PostgreSQL.
