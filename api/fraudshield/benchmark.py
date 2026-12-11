"""Latency benchmark of the real serving path (Redis Lua feature store + LightGBM + rules + PostgreSQL write)."""

from __future__ import annotations

import statistics
import time

from fraudshield.application.scoring import LATENCY_BUDGET_MS
from fraudshield.composition import build
from fraudshield.config import Settings
from fraudshield.domain.generator import generate
from fraudshield.infrastructure.migrate import migrate


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main(settings: Settings, n: int) -> int:
    migrate(settings.database_url)
    c = build(settings)
    c.scoring._store.reset()
    data = generate(seed=99, cards=max(200, n // 20), days=14, id_prefix=f"bench{int(time.time())}-")[:n]
    decision_ms: list[float] = []
    total_ms: list[float] = []
    for item in data[:50]:  # warm-up: connection pool, LightGBM first call, Lua script load
        c.scoring.score(item.txn)
    for item in data[50:]:
        t0 = time.perf_counter()
        scored = c.scoring.score(item.txn)
        total_ms.append((time.perf_counter() - t0) * 1000)
        decision_ms.append(scored.latency_ms)
    print(f"{len(decision_ms)} transactions through Redis + LightGBM + rules + PostgreSQL")
    for label, series in (
        ("decision (features+model+rules)", decision_ms),
        ("end-to-end (+ PostgreSQL write)", total_ms),
    ):
        print(
            f"{label:34s} p50 {statistics.median(series):6.2f} ms   p95 {percentile(series, 0.95):6.2f} ms   "
            f"p99 {percentile(series, 0.99):6.2f} ms   max {max(series):6.2f} ms   (budget {LATENCY_BUDGET_MS:.0f} ms)"
        )
    c.close()
    return 0
