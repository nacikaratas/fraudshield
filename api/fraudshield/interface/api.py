from __future__ import annotations

import random
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, Field

from fraudshield.application.errors import AlreadyResolved, NotFound, NotLeaseHolder, VersionConflict
from fraudshield.application.ports import CaseView, Scored
from fraudshield.application.scoring import LATENCY_BUDGET_MS
from fraudshield.composition import Container
from fraudshield.domain.generator import generate
from fraudshield.domain.transaction import Channel, InvalidTransaction, Transaction

MAX_BATCH = 1000
MAX_SIMULATION = 5000


class TransactionIn(BaseModel):
    txn_id: str = Field(min_length=1, max_length=64, examples=["t-0001"])
    card_id: str = Field(min_length=1, max_length=64, examples=["c-4242"])
    merchant_id: str = Field(min_length=1, max_length=64, examples=["m-0007"])
    mcc: int = Field(ge=0, le=9999, examples=[5732])
    amount: float = Field(gt=0, examples=[1899.90])
    channel: Channel
    country: str = Field(min_length=2, max_length=2, examples=["TR"])
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    ts: AwareDatetime

    def to_domain(self) -> Transaction:
        return Transaction(**self.model_dump())


class BatchIn(BaseModel):
    transactions: list[TransactionIn] = Field(min_length=1, max_length=MAX_BATCH)


class SimulateIn(BaseModel):
    count: int = Field(default=200, ge=1, le=MAX_SIMULATION)
    fraud_share: float = Field(
        default=0.25, ge=0.0, le=1.0, description="share of simulated cards that get a fraud episode"
    )


class ClaimIn(BaseModel):
    analyst: str = Field(min_length=1, max_length=64)


class ResolveIn(BaseModel):
    analyst: str = Field(min_length=1, max_length=64)
    verdict: str = Field(pattern="^(confirmed_fraud|legit)$")
    note: str | None = Field(default=None, max_length=2000)
    version: int = Field(ge=1, description="the case version you read (optimistic lock)")


def scored_out(s: Scored) -> dict[str, Any]:
    return {
        "txn_id": s.txn.txn_id,
        "decision": s.decision.value,
        "score": s.score,
        "reasons": list(s.reasons),
        "rule_hits": [
            {"rule_id": h.rule_id, "description": h.description, "severity": h.severity.value} for h in s.rule_hits
        ],
        "contributions": s.contributions,
        "features": s.features,
        "model_version": s.model_version,
        "decision_latency_ms": round(s.latency_ms, 3),
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "duplicate": s.duplicate,
    }


def case_out(c: CaseView) -> dict[str, Any]:
    return {
        "id": c.case_id,
        "txn_id": c.txn_id,
        "status": c.status,
        "priority": c.priority,
        "decision": c.decision,
        "score": c.score,
        "reasons": c.reasons,
        "rule_hits": c.rule_hits,
        "features": c.features,
        "contributions": c.contributions,
        "model_version": c.model_version,
        "transaction": c.txn,
        "summary": c.summary,
        "summary_source": c.summary_source,
        "analyst": c.analyst,
        "analyst_note": c.analyst_note,
        "created_at": c.created_at,
        "resolved_at": c.resolved_at,
        "version": c.version,
        "card_history": c.history,
    }


def create_app(container: Container, *, now: Callable[[], datetime] | None = None) -> FastAPI:
    app = FastAPI(
        title="fraudshield",
        version="1.0.0",
        description="Real-time card fraud scoring. Rules + LightGBM hybrid, Redis feature store, decisions well under 50 ms.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=container.settings.cors_list,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Process-Time-Ms"],
    )

    @app.middleware("http")
    async def timing(request: Request, call_next: Callable[..., Any]) -> Response:
        start = time.perf_counter()
        response: Response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.exception_handler(InvalidTransaction)
    async def _invalid(_: Request, exc: InvalidTransaction) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound) -> Response:
        return JSONResponse({"detail": f"not found: {exc}"}, status_code=404)

    @app.exception_handler(VersionConflict)
    @app.exception_handler(AlreadyResolved)
    @app.exception_handler(NotLeaseHolder)
    async def _conflict(_: Request, exc: Exception) -> Response:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, Any]:
        container.redis.ping()
        container.repo.stats()
        return {"status": "ok", "model_version": container.model.version}

    @app.post("/v1/score", tags=["scoring"], summary="Score one transaction synchronously (the real-time path)")
    def score(body: TransactionIn) -> dict[str, Any]:
        return scored_out(container.scoring.score(body.to_domain()))

    @app.post("/v1/transactions", status_code=202, tags=["scoring"], summary="Enqueue transactions on the Redis stream")
    def enqueue(body: BatchIn) -> dict[str, Any]:
        txns = [t.to_domain() for t in body.transactions]
        return {"enqueued": container.publisher.publish_many(txns)}

    @app.post(
        "/v1/simulate",
        status_code=202,
        tags=["demo"],
        summary="Replay synthetic traffic (with injected fraud) through the stream",
    )
    def simulate(body: SimulateIn) -> dict[str, Any]:
        seed = random.SystemRandom().randrange(1, 10**9)
        start = (now or datetime.now().astimezone)() - timedelta(days=2)
        cards = max(20, body.count // 6)
        batch = generate(
            seed=seed,
            cards=cards,
            days=2,
            per_card=body.count / cards / 2 + 1,
            fraud_card_rate=body.fraud_share,
            id_prefix=f"s{seed}-",
            start=start,
        )
        txns = [x.txn for x in batch][: body.count] if len(batch) > body.count else [x.txn for x in batch]
        injected = sum(1 for x in batch[: len(txns)] if x.is_fraud)
        container.publisher.publish_many(txns)
        return {"enqueued": len(txns), "injected_fraud": injected}

    @app.get("/v1/decisions", tags=["decisions"])
    def decisions(
        decision: Annotated[str | None, Query(pattern="^(approve|review|decline)$")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict[str, Any]]:
        return container.repo.recent_decisions(decision=decision, limit=limit)

    @app.get("/v1/decisions/{txn_id}", tags=["decisions"])
    def decision(txn_id: str) -> dict[str, Any]:
        found = container.repo.get_decision(txn_id)
        if found is None:
            raise HTTPException(404, "unknown transaction")
        return scored_out(found)

    @app.get("/v1/cases", tags=["cases"])
    def cases(
        status: Annotated[str, Query(pattern="^(open|confirmed_fraud|legit)$")] = "open",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[dict[str, Any]]:
        return [case_out(c) for c in container.cases.list(status, limit)]

    @app.post("/v1/cases/claim", tags=["cases"], summary="Lease the riskiest unclaimed case (FOR UPDATE SKIP LOCKED)")
    def claim(body: ClaimIn) -> dict[str, Any]:
        case = container.cases.claim_next(body.analyst)
        if case is None:
            raise HTTPException(404, "the queue is empty")
        return case_out(case)

    @app.get("/v1/cases/{case_id}", tags=["cases"])
    def case(case_id: int) -> dict[str, Any]:
        return case_out(container.cases.get(case_id))

    @app.post("/v1/cases/{case_id}/resolve", tags=["cases"])
    def resolve(case_id: int, body: ResolveIn) -> dict[str, Any]:
        return case_out(
            container.cases.resolve(
                case_id, analyst=body.analyst, verdict=body.verdict, note=body.note, version=body.version
            )
        )

    @app.get("/v1/stats", tags=["ops"])
    def stats() -> dict[str, Any]:
        s = container.settings
        r = container.redis
        pending: Any = 0
        try:
            pending = r.xpending(s.stream_name, s.consumer_group)["pending"]
        except Exception:
            pending = 0
        return {
            **container.repo.stats(),
            "latency_budget_ms": LATENCY_BUDGET_MS,
            "stream": {
                "queued": r.xlen(s.stream_name) if r.exists(s.stream_name) else 0,
                "pending": pending,
                "dead_letters": r.xlen(s.dead_letter_stream) if r.exists(s.dead_letter_stream) else 0,
            },
            "model_version": container.model.version,
        }

    @app.get("/v1/model", tags=["ops"], summary="Model card (training data, metrics, thresholds, limitations)")
    def model_card() -> dict[str, Any]:
        return container.model_card

    return app
