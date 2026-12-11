from __future__ import annotations

from collections import Counter

from fraudshield.domain.generator import generate


def test_generator_is_deterministic() -> None:
    a = generate(seed=5, cards=150, days=10)
    b = generate(seed=5, cards=150, days=10)
    assert [x.txn for x in a] == [x.txn for x in b]
    assert [x.is_fraud for x in a] == [x.is_fraud for x in b]
    assert generate(seed=6, cards=150, days=10)[0].txn != a[0].txn


def test_output_is_time_ordered_with_unique_ids() -> None:
    data = generate(seed=1, cards=200, days=10)
    stamps = [x.txn.ts for x in data]
    assert stamps == sorted(stamps)
    assert len({x.txn.txn_id for x in data}) == len(data)


def test_fraud_rate_is_realistically_low_and_every_scenario_appears() -> None:
    data = generate(seed=2, cards=1500, days=20)
    fraud = [x for x in data if x.is_fraud]
    assert 0.005 < len(fraud) / len(data) < 0.05
    assert set(Counter(x.scenario for x in fraud)) == {"card_testing", "geo_jump", "takeover", "stealth", "cash_out"}
    assert all(x.scenario is None for x in data if not x.is_fraud)


def test_prefix_and_start_shift_the_population() -> None:
    from datetime import UTC, datetime

    data = generate(seed=1, cards=30, days=2, id_prefix="s1-", start=datetime(2030, 1, 1, tzinfo=UTC))
    assert all(x.txn.txn_id.startswith("s1-") and x.txn.card_id.startswith("s1-") for x in data)
    assert min(x.txn.ts for x in data).year == 2029 or min(x.txn.ts for x in data).year == 2030


def test_all_generated_transactions_are_valid() -> None:
    from fraudshield.domain.transaction import validate

    for x in generate(seed=4, cards=100, days=5):
        validate(x.txn)
