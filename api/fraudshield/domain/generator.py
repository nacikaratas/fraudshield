"""Deterministic synthetic transaction generator with labelled fraud scenarios.

Public card-fraud datasets are anonymised PCA components, which cannot demonstrate velocity or geo features.
This generator produces raw transactions (card, merchant, geo, channel) so the *feature pipeline itself* is
exercised, and it deliberately contains traps for naive systems:

* legitimate frequent bursts (mall shopping), legitimate travel, legitimate large purchases, night owls;
* fraud that looks normal ("stealth": a moderately high amount at a new online merchant).

The label is the generator's ground truth; nothing here says "fraud" in a way a feature could read directly.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fraudshield.domain.transaction import Channel, Transaction

START = datetime(2026, 9, 1, tzinfo=UTC)

CITIES: tuple[tuple[str, float, float, str], ...] = (
    ("Istanbul", 41.01, 28.97, "TR"),
    ("Ankara", 39.93, 32.86, "TR"),
    ("Izmir", 38.42, 27.14, "TR"),
    ("Bursa", 40.18, 29.06, "TR"),
    ("Antalya", 36.90, 30.69, "TR"),
    ("Trabzon", 41.00, 39.72, "TR"),
    ("Berlin", 52.52, 13.40, "DE"),
    ("London", 51.51, -0.13, "GB"),
    ("New York", 40.71, -74.01, "US"),
    ("Dubai", 25.20, 55.27, "AE"),
    ("Lagos", 6.52, 3.38, "NG"),
)
HOME_CITIES = CITIES[:6]
FOREIGN_CITIES = CITIES[6:]

# (mcc, label, typical amount multiplier)
LEGIT_MCCS: tuple[tuple[int, float], ...] = (
    (5411, 1.0),
    (5812, 0.8),
    (5541, 1.4),
    (4111, 0.15),
    (5651, 1.6),
    (5732, 3.0),
    (5311, 1.5),
)
RISKY_MCCS: tuple[int, ...] = (5732, 5944, 6051, 7995, 4829, 5816)

# Only transactions of these scenarios are fraud.
SCENARIO_CARD_TESTING = "card_testing"
SCENARIO_GEO_JUMP = "geo_jump"
SCENARIO_TAKEOVER = "takeover"
SCENARIO_STEALTH = "stealth"
SCENARIO_CASH_OUT = "cash_out"


@dataclass(frozen=True, slots=True)
class LabeledTxn:
    txn: Transaction
    is_fraud: bool
    scenario: str | None


@dataclass(frozen=True, slots=True)
class _Card:
    card_id: str
    home: tuple[str, float, float, str]
    avg_amount: float
    merchants: tuple[tuple[str, int], ...]  # (merchant_id, mcc)
    online_share: float
    night_owl: bool


@dataclass(slots=True)
class _Raw:
    ts: datetime
    card: _Card
    merchant_id: str
    mcc: int
    amount: float
    channel: Channel
    city: tuple[str, float, float, str]
    fraud: bool = False
    scenario: str | None = None


def _jitter(rng: random.Random, lat: float, lon: float, km: float = 6.0) -> tuple[float, float]:
    dlat = rng.uniform(-km, km) / 111.0
    dlon = rng.uniform(-km, km) / (111.0 * max(0.2, math.cos(math.radians(lat))))
    return lat + dlat, lon + dlon


def _legit_amount(rng: random.Random, card: _Card, mcc: int) -> float:
    mult = dict(LEGIT_MCCS).get(mcc, 1.0)
    return round(max(1.0, rng.lognormvariate(math.log(card.avg_amount * mult), 0.55)), 2)


def _make_cards(rng: random.Random, count: int) -> list[_Card]:
    pool = [(f"m{i:04d}", rng.choice([m for m, _ in LEGIT_MCCS])) for i in range(400)]
    cards = []
    for i in range(count):
        merchants = tuple(rng.sample(pool, rng.randint(6, 14)))
        cards.append(
            _Card(
                card_id=f"c{i:05d}",
                home=rng.choice(HOME_CITIES),
                avg_amount=rng.lognormvariate(math.log(140), 0.5),
                merchants=merchants,
                online_share=rng.choice([0.05, 0.15, 0.3, 0.55]),
                night_owl=rng.random() < 0.08,
            )
        )
    return cards


def _day_time(rng: random.Random, day: int, night_owl: bool) -> datetime:
    """Local time of day weighted towards 09:00-22:00 (UTC+3)."""
    if night_owl and rng.random() < 0.4:
        local_hour = rng.uniform(0.0, 5.5)
    else:
        local_hour = min(23.9, max(7.0, rng.gauss(14.5, 4.0)))
    return START + timedelta(days=day, hours=local_hour - 3.0)


def _legit_events(rng: random.Random, card: _Card, days: int, per_card: float) -> list[_Raw]:
    out: list[_Raw] = []
    # a trip: another (far) city for 1-3 days, beginning a few hours after a home-city transaction
    trip = None
    if rng.random() < 0.05:
        start = rng.randint(2, max(3, days - 4))
        city = rng.choice([c for c in CITIES if c[0] != card.home[0]][:8])
        trip = (start, start + rng.randint(1, 3), city)
    n = max(3, int(rng.gauss(per_card, per_card * 0.35)))
    for _ in range(n):
        day = rng.randrange(days)
        ts = _day_time(rng, day, card.night_owl)
        city = card.home
        if trip and trip[0] <= day <= trip[1]:
            city = trip[2]
        online = rng.random() < card.online_share
        merchant_id, mcc = rng.choice(card.merchants)
        if rng.random() < 0.03:  # legit big purchase
            amount = round(card.avg_amount * rng.uniform(4.0, 11.0), 2)
        else:
            amount = _legit_amount(rng, card, mcc)
        if online and rng.random() < 0.12:  # sometimes a first-time merchant, perfectly normal
            merchant_id, mcc = f"mx{rng.randrange(900):04d}", rng.choice([5651, 5732, 5311, 5816])
            amount = _legit_amount(rng, card, mcc)
        out.append(_Raw(ts, card, merchant_id, mcc, amount, Channel.ONLINE if online else Channel.POS, city))
        roll = rng.random()
        if roll < 0.04:  # cash withdrawal at an ATM, perfectly normal
            out.append(
                _Raw(
                    ts + timedelta(minutes=30),
                    card,
                    f"atm{rng.randrange(40):03d}",
                    6011,
                    round(rng.uniform(200, 1500), 2),
                    Channel.ATM,
                    city,
                )
            )
        elif roll < 0.07 and online:  # tiny subscription / in-app purchases, sometimes several in a row
            for k in range(rng.randint(1, 4)):
                out.append(
                    _Raw(
                        ts + timedelta(minutes=3 * (k + 1)),
                        card,
                        f"mx{rng.randrange(900):04d}",
                        5816,
                        round(rng.uniform(1.0, 9.9), 2),
                        Channel.ONLINE,
                        city,
                    )
                )
        elif roll < 0.09 and online:  # legitimate foreign online shop, higher ticket, possibly late at night
            foreign_city = rng.choice(FOREIGN_CITIES)
            late = ts.replace(hour=rng.choice([0, 1, 2, 22, 23]))
            out.append(
                _Raw(
                    late,
                    card,
                    f"mx{rng.randrange(900):04d}",
                    rng.choice([5732, 5651, 5816]),
                    round(card.avg_amount * rng.uniform(2.0, 9.0), 2),
                    Channel.ONLINE,
                    foreign_city,
                )
            )
        if not online and rng.random() < 0.05:  # mall burst: many POS payments in ~90 minutes
            for k in range(rng.randint(3, 7)):
                mid, mmcc = rng.choice(card.merchants)
                out.append(
                    _Raw(
                        ts + timedelta(minutes=12 * (k + 1)),
                        card,
                        mid,
                        mmcc,
                        _legit_amount(rng, card, mmcc),
                        Channel.POS,
                        city,
                    )
                )
    return out


def _fraud_episode(rng: random.Random, card: _Card, day: int) -> list[_Raw]:
    base = _day_time(rng, day, card.night_owl)
    out: list[_Raw] = []
    kind = rng.choices(
        [SCENARIO_CARD_TESTING, SCENARIO_GEO_JUMP, SCENARIO_TAKEOVER, SCENARIO_STEALTH, SCENARIO_CASH_OUT],
        weights=[22, 22, 22, 24, 10],
    )[0]
    foreign = rng.choice(FOREIGN_CITIES)
    # every episode starts with a genuine home transaction shortly before, so geo features have a reference point
    anchor_mid, anchor_mcc = rng.choice(card.merchants)
    if rng.random() < 0.6:
        gap_minutes = math.exp(rng.uniform(math.log(8), math.log(20 * 60)))  # 8 minutes .. 20 hours, log-uniform
        out.append(
            _Raw(
                base - timedelta(minutes=gap_minutes),
                card,
                anchor_mid,
                anchor_mcc,
                _legit_amount(rng, card, anchor_mcc),
                Channel.POS,
                card.home,
            )
        )

    def fraud(
        ts: datetime, mid: str, mcc: int, amount: float, ch: Channel, city: tuple[str, float, float, str]
    ) -> None:
        out.append(_Raw(ts, card, mid, mcc, round(amount, 2), ch, city, True, kind))

    if kind == SCENARIO_CARD_TESTING:
        city = foreign if rng.random() < 0.5 else card.home
        for k in range(rng.randint(6, 12)):
            fraud(
                base + timedelta(seconds=40 * k + rng.randint(0, 20)),
                f"mx{rng.randrange(900):04d}",
                rng.choice([5816, 5732]),
                rng.uniform(1.0, 9.5),
                Channel.ONLINE,
                city,
            )
        fraud(
            base + timedelta(minutes=9),
            f"mx{rng.randrange(900):04d}",
            rng.choice(RISKY_MCCS),
            rng.uniform(400, 3500),
            Channel.ONLINE,
            city,
        )
    elif kind == SCENARIO_GEO_JUMP:
        city = rng.choice(FOREIGN_CITIES + tuple(c for c in HOME_CITIES if c[0] != card.home[0]))
        for k in range(rng.randint(1, 3)):
            fraud(
                base + timedelta(minutes=20 * k),
                f"mx{rng.randrange(900):04d}",
                rng.choice([5651, 5944, 5732]),
                card.avg_amount * rng.uniform(2.0, 7.0),
                Channel.POS,
                city,
            )
    elif kind == SCENARIO_TAKEOVER:
        night = (
            base.replace(hour=rng.choice([0, 1, 2, 3, 22]), minute=rng.randint(0, 59)) if rng.random() < 0.7 else base
        )
        if out:
            night = max(night, out[0].ts + timedelta(minutes=10))
        city = foreign if rng.random() < 0.4 else card.home
        for k in range(rng.randint(1, 3)):
            fraud(
                night + timedelta(minutes=4 * k),
                f"mx{rng.randrange(900):04d}",
                rng.choice(RISKY_MCCS),
                card.avg_amount * rng.uniform(4.0, 22.0),
                Channel.ONLINE,
                city,
            )
    elif kind == SCENARIO_STEALTH:
        fraud(
            base,
            f"mx{rng.randrange(900):04d}",
            rng.choice([5732, 5816, 5651]),
            card.avg_amount * rng.uniform(1.6, 4.0),
            Channel.ONLINE,
            card.home,
        )
    else:  # cash-out: a burst of ATM/POS withdrawals in the home city
        for k in range(rng.randint(5, 12)):
            ch = Channel.ATM if k % 2 == 0 else Channel.POS
            fraud(
                base + timedelta(minutes=5 * k),
                f"atm{rng.randrange(40):03d}" if ch is Channel.ATM else f"mx{rng.randrange(900):04d}",
                6011 if ch is Channel.ATM else 5944,
                rng.uniform(300, 1500),
                ch,
                card.home,
            )
    return out


def generate(
    *,
    seed: int = 7,
    cards: int = 3000,
    days: int = 30,
    per_card: float = 20.0,
    fraud_card_rate: float = 0.11,
    id_prefix: str = "",
    start: datetime = START,
) -> list[LabeledTxn]:
    """Return labelled transactions sorted by event time, with ids assigned in time order."""
    rng = random.Random(seed)
    population = _make_cards(rng, cards)
    shift = start - START
    raws: list[_Raw] = []
    for card in population:
        raws.extend(_legit_events(rng, card, days, per_card))
        if rng.random() < fraud_card_rate:
            raws.extend(_fraud_episode(rng, card, rng.randint(1, days - 1)))
    for r in raws:
        r.ts += shift
    raws.sort(key=lambda r: (r.ts, r.card.card_id))
    result = []
    for i, r in enumerate(raws):
        lat, lon = _jitter(rng, r.city[1], r.city[2])
        txn = Transaction(
            txn_id=f"{id_prefix}t{i:07d}",
            card_id=f"{id_prefix}{r.card.card_id}",
            merchant_id=r.merchant_id,
            mcc=r.mcc,
            amount=r.amount,
            channel=r.channel,
            country=r.city[3],
            lat=round(lat, 5),
            lon=round(lon, 5),
            ts=r.ts,
        )
        result.append(LabeledTxn(txn, r.fraud, r.scenario))
    return result
