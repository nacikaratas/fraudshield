"""The unit of work flowing through the system: one card transaction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class Channel(StrEnum):
    POS = "pos"
    ONLINE = "online"
    ATM = "atm"


class Decision(StrEnum):
    APPROVE = "approve"
    REVIEW = "review"
    DECLINE = "decline"


@dataclass(frozen=True, slots=True)
class Transaction:
    txn_id: str
    card_id: str
    merchant_id: str
    mcc: int  # ISO 18245 merchant category code
    amount: float  # in the card currency (TRY)
    channel: Channel
    country: str  # ISO 3166 alpha-2 of the acquiring side
    lat: float
    lon: float
    ts: datetime  # event time (tz-aware); the whole system runs on event time, never wall-clock

    @property
    def ts_ms(self) -> int:
        return int(self.ts.timestamp() * 1000)


class InvalidTransaction(ValueError):
    """Raised for payloads that can never be scored (they go to the dead-letter stream, not into a retry loop)."""


def validate(txn: Transaction) -> Transaction:
    if not txn.txn_id or not txn.card_id or not txn.merchant_id:
        raise InvalidTransaction("txn_id, card_id and merchant_id are required")
    if any("|" in v for v in (txn.txn_id, txn.card_id, txn.merchant_id)):
        raise InvalidTransaction("identifiers must not contain '|'")  # it is the feature-store member separator
    if txn.amount <= 0:
        raise InvalidTransaction("amount must be positive")
    if not (-90 <= txn.lat <= 90 and -180 <= txn.lon <= 180):
        raise InvalidTransaction("coordinates out of range")
    if txn.ts.tzinfo is None:
        raise InvalidTransaction("timestamp must be timezone-aware")
    return txn
