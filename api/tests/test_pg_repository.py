from __future__ import annotations

import threading
from dataclasses import replace

import psycopg
import pytest

from fraudshield.application.errors import AlreadyResolved, NotFound, NotLeaseHolder, VersionConflict
from fraudshield.application.ports import Scored
from fraudshield.domain.transaction import Decision
from fraudshield.infrastructure.pg import PgDecisionRepository
from tests.helpers import make_txn

pytestmark = pytest.mark.integration


def scored(n: int, decision: Decision = Decision.REVIEW, score: float = 0.6, **kw: object) -> Scored:
    return Scored(
        txn=make_txn(n, **kw),  # type: ignore[arg-type]
        decision=decision,
        score=score,
        reasons=() if decision is Decision.APPROVE else ("MODEL_SCORE_ELEVATED",),
        rule_hits=(),
        features={"amount": 100.0},
        contributions={"amount": 0.5},
        model_version="v-test",
        latency_ms=1.5,
    )


def test_save_is_idempotent(repo: PgDecisionRepository) -> None:
    assert repo.save(scored(1)) is True
    assert repo.save(scored(1)) is False
    assert len(repo.recent_decisions(decision=None, limit=10)) == 1


def test_roundtrip_preserves_the_decision(repo: PgDecisionRepository) -> None:
    original = scored(1, Decision.DECLINE, 0.93)
    repo.save(original)
    loaded = repo.get_decision(original.txn.txn_id)
    assert loaded is not None
    assert loaded.decision is Decision.DECLINE and loaded.score == pytest.approx(0.93, abs=1e-6)
    assert loaded.txn == original.txn and loaded.features == {"amount": 100.0} and loaded.reasons == original.reasons
    assert repo.get_decision("nope") is None


def test_only_review_decisions_open_a_case_via_trigger(repo: PgDecisionRepository) -> None:
    repo.save(scored(1, Decision.APPROVE, 0.01))
    repo.save(scored(2, Decision.DECLINE, 0.95))
    repo.save(scored(3, Decision.REVIEW, 0.5))
    cases = repo.list_cases(status="open", limit=10)
    assert [c.txn_id for c in cases] == ["t-card-1-3"]
    assert cases[0].priority == pytest.approx(0.5)


def test_queue_is_ordered_by_risk(repo: PgDecisionRepository) -> None:
    for n, s in enumerate((0.3, 0.9, 0.6), start=1):
        repo.save(scored(n, score=s))
    assert [round(c.priority, 1) for c in repo.list_cases(status="open", limit=10)] == [0.9, 0.6, 0.3]


def test_decisions_are_append_only(dsn: str, repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    with psycopg.connect(dsn, autocommit=True) as conn, pytest.raises(psycopg.errors.IntegrityConstraintViolation):
        conn.execute("UPDATE decisions SET decision = 'approve'")


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE decisions SET score = 2",  # CHECK score BETWEEN 0 AND 1 (the trigger fires first, either way it is refused)
        "INSERT INTO decisions (txn_id, decision, score, features, model_version, latency_ms) VALUES ('t-card-1-1', 'decline', 0.9, '{}', 'v', 1)",
        "INSERT INTO transactions (txn_id, card_id, merchant_id, mcc, amount, channel, country, lat, lon, ts) VALUES ('x','c','m',1,-5,'pos','TR',1,1,now())",
        "INSERT INTO transactions (txn_id, card_id, merchant_id, mcc, amount, channel, country, lat, lon, ts) VALUES ('y','c','m',1,5,'fax','TR',1,1,now())",
        "INSERT INTO transactions (txn_id, card_id, merchant_id, mcc, amount, channel, country, lat, lon, ts) VALUES ('z','c','m',1,5,'pos','TR',99,1,now())",
    ],
)
def test_database_rejects_invalid_rows(dsn: str, repo: PgDecisionRepository, sql: str) -> None:
    repo.save(scored(1, Decision.APPROVE, 0.1))
    with psycopg.connect(dsn, autocommit=True) as conn, pytest.raises(psycopg.Error):
        conn.execute(sql)


def test_non_approve_decision_without_reason_is_rejected_by_the_database(dsn: str, repo: PgDecisionRepository) -> None:
    bad = replace(scored(1, Decision.DECLINE), reasons=())
    with pytest.raises(psycopg.errors.CheckViolation):
        repo.save(bad)
    assert repo.get_decision(bad.txn.txn_id) is None  # the transaction insert was rolled back with it


def test_claim_is_exclusive_and_highest_risk_first(repo: PgDecisionRepository) -> None:
    for n, s in enumerate((0.3, 0.9, 0.6), start=1):
        repo.save(scored(n, score=s))
    first = repo.claim_next("ana")
    second = repo.claim_next("bob")
    assert first is not None and second is not None
    assert (round(first.priority, 1), round(second.priority, 1)) == (0.9, 0.6)
    resumed = repo.claim_next("ana")
    assert resumed is not None and resumed.case_id == first.case_id  # an analyst resumes her own leased case first
    third = repo.claim_next("cy")
    assert third is not None and round(third.priority, 1) == 0.3
    assert repo.claim_next("dave") is None  # all three are leased now
    assert repo.get_case(first.case_id).status == "open"


def test_concurrent_analysts_never_receive_the_same_case(repo: PgDecisionRepository) -> None:
    n_cases, n_analysts = 24, 12
    for n in range(1, n_cases + 1):
        repo.save(scored(n, score=0.3 + n / 100))
    got: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_analysts)

    def work(i: int) -> None:
        barrier.wait()
        while (case := repo.claim_next(f"analyst-{i}")) is not None:
            with lock:
                got.append(case.case_id)
            repo.resolve_case(
                case.case_id, analyst=f"analyst-{i}", verdict="legit", note=None, expected_version=case.version
            )

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n_analysts)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(got) == list(range(1, n_cases + 1))  # every case handled exactly once, none twice, none lost


def test_expired_lease_can_be_taken_over(dsn: str, repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    case = repo.claim_next("ana")
    assert case is not None
    assert repo.claim_next("bob") is None  # leased to ana
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("UPDATE cases SET lease_until = now() - interval '1 second'")
    taken = repo.claim_next("bob")
    assert taken is not None and taken.case_id == case.case_id


def test_resolve_flow_and_optimistic_lock(repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    case = repo.claim_next("ana")
    assert case is not None
    with pytest.raises(VersionConflict):
        repo.resolve_case(
            case.case_id, analyst="ana", verdict="confirmed_fraud", note=None, expected_version=case.version + 5
        )
    done = repo.resolve_case(
        case.case_id,
        analyst="ana",
        verdict="confirmed_fraud",
        note="called the customer",
        expected_version=case.version,
    )
    assert (
        done.status == "confirmed_fraud"
        and done.analyst == "ana"
        and done.resolved_at is not None
        and done.version == case.version + 1
    )
    with pytest.raises(AlreadyResolved):
        repo.resolve_case(case.case_id, analyst="ana", verdict="legit", note=None, expected_version=done.version)
    assert repo.list_cases(status="open", limit=10) == []


def test_someone_elses_lease_blocks_resolution(repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    case = repo.claim_next("ana")
    assert case is not None
    with pytest.raises(NotLeaseHolder):
        repo.resolve_case(case.case_id, analyst="bob", verdict="legit", note=None, expected_version=case.version)


def test_resolved_cases_are_final_even_for_raw_sql(dsn: str, repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    case = repo.claim_next("ana")
    assert case is not None
    repo.resolve_case(case.case_id, analyst="ana", verdict="legit", note=None, expected_version=case.version)
    with psycopg.connect(dsn, autocommit=True) as conn, pytest.raises(psycopg.errors.IntegrityConstraintViolation):
        conn.execute("UPDATE cases SET status = 'confirmed_fraud'")


def test_case_row_cannot_be_half_resolved(dsn: str, repo: PgDecisionRepository) -> None:
    repo.save(scored(1))
    with psycopg.connect(dsn, autocommit=True) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("UPDATE cases SET status = 'legit'")  # no analyst, no resolved_at


def test_unknown_case_is_not_found(repo: PgDecisionRepository) -> None:
    with pytest.raises(NotFound):
        repo.get_case(999)
    with pytest.raises(NotFound):
        repo.resolve_case(999, analyst="a", verdict="legit", note=None, expected_version=1)


def test_case_view_carries_card_history_and_summary_cache(repo: PgDecisionRepository) -> None:
    for n in range(1, 5):
        repo.save(scored(n, Decision.REVIEW if n == 4 else Decision.APPROVE, minutes=n))
    case = repo.list_cases(status="open", limit=1)[0]
    full = repo.get_case(case.case_id)
    assert [h["txn_id"] for h in full.history] == ["t-card-1-3", "t-card-1-2", "t-card-1-1"]
    repo.set_summary(case.case_id, "cached text", "template")
    assert repo.get_case(case.case_id).summary == "cached text"


def test_stats_summarise_decisions_latency_and_reviewer_precision(repo: PgDecisionRepository) -> None:
    for n in range(1, 4):
        repo.save(scored(n, Decision.REVIEW, 0.5 + n / 10))
    repo.save(scored(10, Decision.APPROVE, 0.01))
    for case in repo.list_cases(status="open", limit=2):
        claimed = repo.claim_next("ana")
        assert claimed is not None
        repo.resolve_case(
            claimed.case_id,
            analyst="ana",
            verdict="confirmed_fraud" if case.priority > 0.75 else "legit",
            note=None,
            expected_version=claimed.version,
        )
    stats = repo.stats()
    assert stats["decisions"] == {"approve": 1, "review": 3, "decline": 0}
    assert stats["cases"] == {"open": 1, "confirmed_fraud": 1, "legit": 1}
    assert stats["review_precision"] == pytest.approx(0.5)
    assert stats["latency_ms"]["p50"] == pytest.approx(1.5)
