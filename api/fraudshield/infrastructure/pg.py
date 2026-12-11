from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, cast

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from fraudshield.application.errors import AlreadyResolved, NotFound, NotLeaseHolder, VersionConflict
from fraudshield.application.ports import CaseView, Scored
from fraudshield.domain.rules import RuleHit, Severity
from fraudshield.domain.transaction import Channel, Decision, Transaction

VERDICTS = ("confirmed_fraud", "legit")
LEASE_SECONDS_DEFAULT = 300
HISTORY_LIMIT = 8

_CASE_SQL = """
SELECT c.id, c.txn_id, c.status, c.priority, c.analyst, c.analyst_note, c.summary, c.summary_source, c.version,
       c.created_at, c.resolved_at, c.claimed_by, c.lease_until,
       d.decision, d.score, d.reasons, d.rule_hits, d.features, d.contributions, d.model_version,
       t.card_id, t.merchant_id, t.mcc, t.amount, t.channel, t.country, t.lat, t.lon, t.ts
FROM cases c
JOIN decisions d ON d.txn_id = c.txn_id
JOIN transactions t ON t.txn_id = c.txn_id
"""


class PgDecisionRepository:
    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size, kwargs={"row_factory": dict_row}, open=True
        )
        self._pool.wait()

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        """A pooled connection whose rows are dicts (psycopg's static typing cannot express row_factory per pool)."""
        with self._pool.connection() as conn:
            yield conn

    def close(self) -> None:
        self._pool.close()

    # ---- decisions -------------------------------------------------------------------------------------------------
    def save(self, scored: Scored) -> bool:
        t = scored.txn
        with self._conn() as conn, conn.transaction():
            inserted = conn.execute(
                """INSERT INTO transactions (txn_id, card_id, merchant_id, mcc, amount, channel, country, lat, lon, ts)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (txn_id) DO NOTHING""",
                (t.txn_id, t.card_id, t.merchant_id, t.mcc, t.amount, t.channel.value, t.country, t.lat, t.lon, t.ts),
            ).rowcount
            if not inserted:
                return False
            conn.execute(
                """INSERT INTO decisions (txn_id, decision, score, reasons, rule_hits, features, contributions, model_version, latency_ms)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    t.txn_id,
                    scored.decision.value,
                    scored.score,
                    list(scored.reasons),
                    Jsonb(
                        [
                            {"rule_id": h.rule_id, "description": h.description, "severity": h.severity.value}
                            for h in scored.rule_hits
                        ]
                    ),
                    Jsonb(scored.features),
                    Jsonb(scored.contributions),
                    scored.model_version,
                    scored.latency_ms,
                ),
            )
        return True

    def get_decision(self, txn_id: str) -> Scored | None:
        with self._conn() as conn:
            row = conn.execute(
                """SELECT t.*, d.decision, d.score, d.reasons, d.rule_hits, d.features, d.contributions, d.model_version, d.latency_ms
                   FROM decisions d JOIN transactions t USING (txn_id) WHERE d.txn_id = %s""",
                (txn_id,),
            ).fetchone()
        if row is None:
            return None
        return Scored(
            txn=_txn(row),
            decision=Decision(row["decision"]),
            score=float(row["score"]),
            reasons=tuple(row["reasons"]),
            rule_hits=tuple(RuleHit(h["rule_id"], h["description"], Severity(h["severity"])) for h in row["rule_hits"]),
            features=row["features"],
            contributions=row["contributions"],
            model_version=row["model_version"],
            latency_ms=float(row["latency_ms"]),
        )

    def recent_decisions(self, *, decision: str | None, limit: int) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT d.txn_id, d.decision, d.score, d.reasons, d.latency_ms, d.decided_at, t.card_id, t.merchant_id, t.amount,
                          t.channel, t.country, t.ts
                   FROM decisions d JOIN transactions t USING (txn_id)
                   WHERE (%(decision)s::text IS NULL OR d.decision = %(decision)s)
                   ORDER BY d.decided_at DESC, d.txn_id LIMIT %(limit)s""",
                {"decision": decision, "limit": limit},
            ).fetchall()
        return [{**r, "amount": float(r["amount"])} for r in rows]

    # ---- cases -----------------------------------------------------------------------------------------------------
    def list_cases(self, *, status: str, limit: int) -> list[CaseView]:
        with self._conn() as conn:
            rows = conn.execute(
                _CASE_SQL + " WHERE c.status = %s ORDER BY c.priority DESC, c.created_at LIMIT %s", (status, limit)
            ).fetchall()
        return [_case(r, []) for r in rows]

    def get_case(self, case_id: int) -> CaseView:
        with self._conn() as conn:
            row = conn.execute(_CASE_SQL + " WHERE c.id = %s", (case_id,)).fetchone()
            if row is None:
                raise NotFound(f"case {case_id}")
            history = conn.execute(
                """SELECT txn_id, merchant_id, mcc, amount, channel, country, ts FROM transactions
                   WHERE card_id = %s AND ts <= %s AND txn_id <> %s ORDER BY ts DESC LIMIT %s""",
                (row["card_id"], row["ts"], row["txn_id"], HISTORY_LIMIT),
            ).fetchall()
        return _case(row, [{**h, "amount": float(h["amount"])} for h in history])

    def claim_next(self, analyst: str, lease_seconds: int = LEASE_SECONDS_DEFAULT) -> CaseView | None:
        """Hand the riskiest open case that nobody holds to this analyst.

        FOR UPDATE SKIP LOCKED makes concurrent analysts pass over each other's rows instead of queueing on them,
        so two analysts can never be given the same case and never block each other.
        """
        with self._conn() as conn, conn.transaction():
            row = conn.execute(
                """SELECT id FROM cases
                   WHERE status = 'open' AND (lease_until IS NULL OR lease_until < now() OR claimed_by = %s)
                   ORDER BY (claimed_by = %s) DESC NULLS LAST, priority DESC, created_at
                   LIMIT 1 FOR UPDATE SKIP LOCKED""",
                (analyst, analyst),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE cases SET claimed_by = %s, lease_until = now() + make_interval(secs => %s) WHERE id = %s",
                (analyst, lease_seconds, row["id"]),
            )
            case_id = cast(int, row["id"])
        return self.get_case(case_id)

    def resolve_case(
        self, case_id: int, *, analyst: str, verdict: str, note: str | None, expected_version: int
    ) -> CaseView:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        with self._conn() as conn, conn.transaction():
            cur = conn.execute(
                "SELECT status, version, claimed_by, lease_until FROM cases WHERE id = %s FOR UPDATE", (case_id,)
            ).fetchone()
            if cur is None:
                raise NotFound(f"case {case_id}")
            if cur["status"] != "open":
                raise AlreadyResolved(f"case {case_id} is already {cur['status']}")
            if cur["version"] != expected_version:
                raise VersionConflict(f"case {case_id} is at version {cur['version']}, you sent {expected_version}")
            held_by_other = (
                cur["claimed_by"] is not None and cur["claimed_by"] != analyst and cur["lease_until"] > _now(conn)
            )
            if held_by_other:
                raise NotLeaseHolder(f"case {case_id} is leased by {cur['claimed_by']}")
            conn.execute(
                """UPDATE cases SET status = %s, analyst = %s, analyst_note = %s, resolved_at = now(),
                          claimed_by = NULL, lease_until = NULL, version = version + 1 WHERE id = %s""",
                (verdict, analyst, note, case_id),
            )
        return self.get_case(case_id)

    def set_summary(self, case_id: int, summary: str, source: str) -> None:
        with self._conn() as conn:
            # a summary is a derived cache; it does not bump the optimistic-lock version
            conn.execute(
                "UPDATE cases SET summary = %s, summary_source = %s WHERE id = %s AND status = 'open'",
                (summary, source, case_id),
            )

    # ---- stats -----------------------------------------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            counts = {
                r["decision"]: r["n"]
                for r in conn.execute("SELECT decision, count(*) AS n FROM decisions GROUP BY decision")
            }
            latency = conn.execute(
                """SELECT count(*) AS n,
                          percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms) AS p50,
                          percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95,
                          percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99,
                          max(latency_ms) AS max
                   FROM (SELECT latency_ms FROM decisions ORDER BY decided_at DESC LIMIT 5000) recent"""
            ).fetchone()
            cases = {
                r["status"]: r["n"] for r in conn.execute("SELECT status, count(*) AS n FROM cases GROUP BY status")
            }
        confirmed, legit = cases.get("confirmed_fraud", 0), cases.get("legit", 0)
        return {
            "decisions": {d.value: counts.get(d.value, 0) for d in Decision},
            "latency_ms": {k: (float(v) if v is not None else None) for k, v in (latency or {}).items() if k != "n"},
            "latency_sample": (latency or {}).get("n", 0),
            "cases": {"open": cases.get("open", 0), "confirmed_fraud": confirmed, "legit": legit},
            "review_precision": confirmed / (confirmed + legit) if confirmed + legit else None,
        }


def _now(conn: Any) -> datetime:
    return cast(datetime, conn.execute("SELECT now() AS n").fetchone()["n"])


def _txn(row: dict[str, Any]) -> Transaction:
    return Transaction(
        txn_id=row["txn_id"],
        card_id=row["card_id"],
        merchant_id=row["merchant_id"],
        mcc=row["mcc"],
        amount=float(row["amount"]),
        channel=Channel(row["channel"]),
        country=row["country"],
        lat=row["lat"],
        lon=row["lon"],
        ts=row["ts"],
    )


def _case(row: dict[str, Any], history: list[dict[str, Any]]) -> CaseView:
    return CaseView(
        case_id=row["id"],
        txn_id=row["txn_id"],
        status=row["status"],
        priority=float(row["priority"]),
        decision=row["decision"],
        score=float(row["score"]),
        reasons=list(row["reasons"]),
        features=row["features"],
        contributions=row["contributions"],
        rule_hits=row["rule_hits"],
        model_version=row["model_version"],
        txn={
            "card_id": row["card_id"],
            "merchant_id": row["merchant_id"],
            "mcc": row["mcc"],
            "amount": float(row["amount"]),
            "channel": row["channel"],
            "country": row["country"],
            "lat": row["lat"],
            "lon": row["lon"],
            "ts": row["ts"],
        },
        summary=row["summary"],
        summary_source=row["summary_source"],
        analyst=row["analyst"],
        analyst_note=row["analyst_note"],
        created_at=row["created_at"],
        resolved_at=row["resolved_at"],
        version=row["version"],
        history=history,
    )
