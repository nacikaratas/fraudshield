# ADR 0003 — Redis Streams, at-least-once delivery, idempotent effects

**Status:** accepted · **Date:** 2026-12-11

## Context
Transactions arrive as a stream. We need back-pressure, horizontal scaling of scorers, crash recovery, and a place for
messages that can never be processed — without adding Kafka to a one-day project or a docker-compose that needs 8 GB.

## Decision
* Producers `XADD` to `fs:transactions`; scorers are workers in the consumer group `scorers` (`XREADGROUP`). Adding a
  worker (`docker compose up --scale worker=3`) splits the load; a test proves two consumers never overlap.
* A message is `XACK`ed only **after** the decision is persisted. If the worker dies first, the message stays in the
  pending list and any other worker takes it over with `XAUTOCLAIM` once it has been idle long enough.
* **Poison messages** (malformed JSON, missing fields, negative amount) can never succeed, so they go to
  `fs:transactions:dead` immediately instead of burning retries. **Transient failures** (database down) are retried;
  after `max_deliveries` (3, read from `XPENDING`'s delivery counter) they are dead-lettered with the reason.
* Delivery is therefore **at-least-once**, and exactly-once *effects* come from idempotency further down:
  the feature store ignores a `txn_id` it has recorded, and PostgreSQL inserts `ON CONFLICT DO NOTHING`. A redelivered
  transaction returns the originally stored verdict (`duplicate: true`) instead of being re-scored.
* A synchronous `POST /v1/score` bypasses the stream for callers that need the decision in the HTTP response; both
  paths share the same `ScoringService`.

## Consequences
* (+) No data loss on worker crashes (tested by leaving 5 messages delivered-but-unacked and letting another consumer finish them).
* (+) The dead-letter stream keeps the original payload plus a reason, so an operator can fix and re-publish.
* (−) Redis is not a durable log like Kafka (AOF/RDB trade-offs); for real payments traffic the stream would be
  Kafka/Pulsar with the same worker contract. Only `streams.py` would change.
* (−) Ordering across cards is not guaranteed and the feature store tolerates it (late events do not move the card's
  "last position" backwards); strict per-card ordering would need partitioning by `card_id`.
