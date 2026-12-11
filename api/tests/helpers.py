from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fraudshield.domain.transaction import Channel, Transaction

T0 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)  # 15:00 in Istanbul
ISTANBUL = (41.01, 28.97)
ANKARA = (39.93, 32.86)
BERLIN = (52.52, 13.40)


def make_txn(
    n: int = 1,
    *,
    card: str = "card-1",
    merchant: str = "m-1",
    amount: float = 100.0,
    at: datetime | None = None,
    minutes: float = 0.0,
    channel: Channel = Channel.POS,
    country: str = "TR",
    where: tuple[float, float] = ISTANBUL,
    mcc: int = 5411,
    txn_id: str | None = None,
) -> Transaction:
    return Transaction(
        txn_id=txn_id or f"t-{card}-{n}",
        card_id=card,
        merchant_id=merchant,
        mcc=mcc,
        amount=amount,
        channel=channel,
        country=country,
        lat=where[0],
        lon=where[1],
        ts=(at or T0) + timedelta(minutes=minutes),
    )
