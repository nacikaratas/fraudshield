"""Redis feature store.

One Lua script = one atomic round trip: read the card's history, then record the new transaction. That removes
the read-then-write race (two concurrent transactions of the same card would otherwise both miss each other,
which is exactly what a velocity feature must not do) and keeps the hot path at a single network hop.

Keys per card: ``fs:{card}:ev`` ZSET (score = event time), ``fs:{card}:st`` HASH, ``fs:{card}:mer`` SET,
plus ``fs:seen:{txn_id}`` for idempotent re-delivery.
"""

from __future__ import annotations

from typing import Any

import redis

from fraudshield.domain.features import DAY_MS, CardSnapshot, PastTxn
from fraudshield.domain.transaction import Transaction

SEEN_TTL_SECONDS = 2 * 24 * 3600
CARD_TTL_SECONDS = 35 * 24 * 3600  # idle cards expire; active ones are refreshed on every transaction

_LUA = """
local ev, st, mer, seen = KEYS[1], KEYS[2], KEYS[3], KEYS[4]
local now = tonumber(ARGV[1])
local member, amount, merchant, lat, lon = ARGV[2], tonumber(ARGV[3]), ARGV[4], ARGV[5], ARGV[6]
local day, seen_ttl, card_ttl = tonumber(ARGV[7]), tonumber(ARGV[8]), tonumber(ARGV[9])

local dup = redis.call('EXISTS', seen)
local recent = redis.call('ZRANGEBYSCORE', ev, now - day, now)
local h = redis.call('HMGET', st, 'last_ts', 'last_lat', 'last_lon', 'n', 'mean')
local merchant_seen = redis.call('SISMEMBER', mer, merchant)

if dup == 0 then
  redis.call('SET', seen, '1', 'EX', seen_ttl)
  redis.call('ZADD', ev, now, member)
  local last_ts = tonumber(h[1])
  local latest = now
  if last_ts == nil or now >= last_ts then
    redis.call('HSET', st, 'last_ts', ARGV[1], 'last_lat', lat, 'last_lon', lon)
  else
    latest = last_ts
  end
  local n = (tonumber(h[4]) or 0) + 1
  local mean = tonumber(h[5]) or 0
  mean = mean + (amount - mean) / n
  redis.call('HSET', st, 'n', tostring(n), 'mean', string.format('%.17g', mean))
  redis.call('SADD', mer, merchant)
  redis.call('ZREMRANGEBYSCORE', ev, '-inf', '(' .. tostring(latest - day))
  redis.call('EXPIRE', ev, card_ttl)
  redis.call('EXPIRE', st, card_ttl)
  redis.call('EXPIRE', mer, card_ttl)
end
return {recent, h, merchant_seen, dup}
"""


def _member(txn: Transaction) -> str:
    return f"{txn.txn_id}|{txn.ts_ms}|{txn.amount!r}|{txn.merchant_id}"


def _parse_member(member: str) -> PastTxn:
    _, ts, amount, merchant = member.split("|", 3)
    return PastTxn(int(ts), float(amount), merchant)


class RedisFeatureStore:
    def __init__(self, client: redis.Redis) -> None:
        self._r = client
        self._script = client.register_script(_LUA)

    def reset(self) -> None:
        for pattern in ("fs:*",):
            for key in self._r.scan_iter(match=pattern, count=500):
                self._r.delete(key)

    def snapshot_and_record(self, txn: Transaction) -> CardSnapshot:
        cid = txn.card_id
        raw: list[Any] = self._script(
            keys=[f"fs:{cid}:ev", f"fs:{cid}:st", f"fs:{cid}:mer", f"fs:seen:{txn.txn_id}"],
            args=[
                txn.ts_ms,
                _member(txn),
                repr(txn.amount),
                txn.merchant_id,
                repr(txn.lat),
                repr(txn.lon),
                DAY_MS,
                SEEN_TTL_SECONDS,
                CARD_TTL_SECONDS,
            ],
        )
        members, h, merchant_seen, dup = raw
        recent = sorted((_parse_member(m) for m in members), key=lambda p: (p.ts_ms, p.amount))
        last_ts, last_lat, last_lon, n, mean = h
        return CardSnapshot(
            recent=tuple(recent),
            last_ts_ms=int(last_ts) if last_ts is not None else None,
            last_lat=float(last_lat) if last_lat is not None else None,
            last_lon=float(last_lon) if last_lon is not None else None,
            lifetime_count=int(n) if n is not None else 0,
            lifetime_mean_amount=float(mean) if mean is not None else 0.0,
            merchant_seen_before=bool(merchant_seen),
            is_duplicate=bool(dup),
        )
