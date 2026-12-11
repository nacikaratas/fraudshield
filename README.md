# fraudshield

[![CI](https://github.com/nacikaratas/fraudshield/actions/workflows/ci.yml/badge.svg)](https://github.com/nacikaratas/fraudshield/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![Redis Streams](https://img.shields.io/badge/Redis-Streams-dc382d)
![LightGBM](https://img.shields.io/badge/LightGBM-model-2e8b57)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![Tests](https://img.shields.io/badge/tests-119%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Real-time card-fraud scoring: a transaction stream goes through a Redis feature store, a rules + LightGBM hybrid and comes out as *approve / review / decline* in ~1.5 ms (p50) and under 3 ms at p99 — against a 50 ms budget. Flagged transactions land in an analyst console with TreeSHAP explanations and a case summary.**

![Analyst console: review queue, case detail with model drivers](docs/screenshots/01-review-queue-and-case.png)

| Decision latency on the real stack (Redis + LightGBM + rules) | Model card: what each component contributes |
|---|---|
| ![latency](docs/screenshots/06-latency-benchmark.png) | ![model card](docs/screenshots/04-model-card.png) |

<details><summary>More screenshots</summary>

![resolved case](docs/screenshots/02-case-resolved.png)
![declined decisions](docs/screenshots/03-live-decisions-declined.png)
![swagger](docs/screenshots/05-swagger-ui.png)

</details>

## Why this is interesting

* **Latency is a feature, measured.** 4 950 transactions through *Redis (Lua) + LightGBM + rules*: decision **p50 1.5 ms · p95 2.3 ms · p99 2.9 ms**; end-to-end including the PostgreSQL write p99 14.6 ms (one 77 ms outlier in the run, reported as is). The same number is a test: p99 < 50 ms on the real stack, in CI.
* **No training/serving skew by construction.** One pure `compute_features()` is used by the offline replay that builds the training set *and* by the online path. A parity test pushes 4 000+ generated transactions through the in-memory and the Redis store and requires identical feature vectors.
* **Velocity can't be dodged by parallelism.** The feature store is one atomic Lua script (read history → write the transaction). 60 parallel transactions of the same card each see a different number of predecessors, a permutation of 0…59.
* **Rules + ML, measured separately.** Held-out last 20 % of time: rules alone catch 37.9 % of fraud, the model alone 94.3 %, the hybrid 94.3 % with a hard-rule safety net for attacks the model has never seen (ADR 0001).
* **Honest evaluation.** Chronological split, thresholds derived from a validation slice (decline precision ≥ 95 %, review queue sized to analyst capacity), per-scenario recall (stealth fraud: **42 %**, shown, not hidden), and the model card states that the data is synthetic.
* **Production-shaped stream processing.** Redis Streams consumer groups, ack-after-persist, `XAUTOCLAIM` takeover of a crashed worker's messages, poison messages straight to a dead-letter stream, retries capped by the pending-list delivery counter, idempotent effects (ADR 0003).
* **Database does real work.** Trigger opens a case per `review` decision, append-only decisions, check constraints, partial index (32 kB vs 1.2 MB), BRIN (650× smaller than a B-tree), `FOR UPDATE SKIP LOCKED` analyst queue, and a missing index found with `EXPLAIN` (122 ms → 1.8 ms). See [`docs/database.md`](docs/database.md).

## Architecture

```mermaid
flowchart LR
    P[Payment switch / simulator] -->|XADD| S[(Redis Stream<br/>fs:transactions)]
    P -.->|POST /v1/score sync| API
    S -->|XREADGROUP| W[Scoring workers<br/>consumer group]
    W --> SVC
    API[FastAPI] --> SVC[ScoringService]
    SVC -->|1 atomic Lua call| FS[(Redis feature store<br/>24h events + card state)]
    SVC --> F[compute_features<br/>pure function]
    F --> M[LightGBM score<br/>+ TreeSHAP]
    F --> R[Rule engine]
    M --> D{decide<br/>strictest signal wins}
    R --> D
    D -->|decision + reasons| PG[(PostgreSQL<br/>transactions, decisions, cases)]
    PG -->|trigger: review opens case| C[Analyst queue<br/>SKIP LOCKED leases]
    C --> UI[Next.js analyst console]
    C --> SUM[Case summary<br/>template or LLM]
    W -->|poison / gave up| DLQ[(dead-letter stream)]
    W -->|XACK after persist| S
```

Layers (hexagonal): `domain/` (features, rules, policy, generator — no framework) → `application/` (scoring, cases, training, ports) → `infrastructure/` (Redis, PostgreSQL, LightGBM, summarizers) → `interface/` (FastAPI). Wiring lives in `composition.py` only.

## Features

* Streaming ingestion (Redis Streams) and a synchronous scoring endpoint, one shared `ScoringService`
* 17 features: velocity (1 h / 24 h counts, amount sums, distinct merchants, tiny online charges), geo (haversine distance, implied speed), behaviour (amount vs card average, new merchant, local night time), context (channel, foreign, MCC risk)
* 7 rules (2 severity levels): extreme/high velocity, card testing, impossible/fast travel, amount spike, foreign night-time high value
* LightGBM with **TreeSHAP per-decision explanations**; thresholds derived from validation data; model card JSON with metrics, importance and limitations
* Analyst console: live stats and latency vs budget, review queue ordered by risk, case view (rules, SHAP bars, card activity, previous transactions), claim-next with leases, confirm fraud / mark legitimate with optimistic locking, live decision feed, model card tab, "simulate traffic" button
* Case summaries: deterministic template (offline, default) or any OpenAI-compatible LLM (Gemini / Groq / Ollama). The LLM only sees structured facts with the card id masked, treats merchant text as data, falls back to the template on failure, and never influences a decision
* Synthetic data generator with five labelled fraud scenarios and realistic legitimate noise (mall bursts, trips, ATM withdrawals, foreign online shopping, night owls)

## Tech stack

Python 3.11 · FastAPI · Pydantic v2 · Redis 7 (Streams + Lua) · LightGBM · scikit-learn (metrics only) · PostgreSQL 16 (psycopg 3, plain SQL migrations) · Next.js 15 / React 19 · Docker Compose · pytest + Testcontainers · ruff + `mypy --strict` · GitHub Actions

## Quick start

```bash
docker compose up --build        # db, redis, api (trains the model while building), worker, web
```

* Analyst console: http://localhost:3003 → press **Simulate traffic**, then **Claim next case**
* API + Swagger: http://localhost:8000/docs
* Scale scorers: `docker compose up --scale worker=3`
* Optional LLM summaries: `SUMMARIZER=openai LLM_API_KEY=… docker compose up` (see `.env.example`)

Without Docker for the app itself (Redis + Postgres from compose):

```bash
cd api && python -m venv .venv && .venv/Scripts/activate        # or source .venv/bin/activate
pip install -r requirements-dev.txt
python -m fraudshield train --out models                       # ~6 s: generate, replay, train, pick thresholds, write model card
python -m fraudshield serve & python -m fraudshield worker
python -m fraudshield bench --n 5000                           # latency benchmark of the real path
```

## API examples

```bash
# 1. Real-time decision (synchronous)
curl -s localhost:8000/v1/score -H 'content-type: application/json' -d '{
  "txn_id":"t-1","card_id":"card-4242","merchant_id":"shop-9","mcc":5732,"amount":1899.90,
  "channel":"online","country":"DE","lat":52.52,"lon":13.40,"ts":"2026-12-11T01:30:00+00:00"}'
# -> {"decision":"review","score":0.31,"reasons":["MODEL_SCORE_ELEVATED"],"contributions":{...TreeSHAP...},"decision_latency_ms":1.2,...}

# 2. Stream ingestion (async, 202) and synthetic traffic with injected fraud
curl -s localhost:8000/v1/transactions -H 'content-type: application/json' -d '{"transactions":[{...}]}'
curl -s localhost:8000/v1/simulate     -H 'content-type: application/json' -d '{"count":1000,"fraud_share":0.3}'

# 3. Analyst workflow
curl -s -X POST localhost:8000/v1/cases/claim -H 'content-type: application/json' -d '{"analyst":"ana"}'
curl -s -X POST localhost:8000/v1/cases/1/resolve -H 'content-type: application/json' \
     -d '{"analyst":"ana","verdict":"confirmed_fraud","note":"customer denied","version":1}'

# 4. Observability: decisions, latency percentiles, stream lag / dead letters, model card
curl -s localhost:8000/v1/stats ; curl -s localhost:8000/v1/model
```

## Tests

119 tests: **66 unit + 53 integration** (Testcontainers: real PostgreSQL 16 and Redis 7). Domain + application coverage 98 %.

```bash
cd api
pytest -m "not integration"      # no Docker needed, ~4 s
pytest -m integration            # needs Docker
ruff check . && ruff format --check . && mypy fraudshield tests
```

What the tests prove (not just exercise):

* feature store parity (memory vs Redis) over 4 000+ transactions; atomic concurrency permutation test; redelivery counted once; TTLs
* decision policy table (strictest signal wins), threshold derivation, rule boundaries
* PostgreSQL: trigger-opened cases, append-only, CHECKs attacked with raw SQL, 12 threads × 24 cases handled exactly once, lease expiry, optimistic lock, resolved-is-final
* Streams: end-to-end 400 transactions, duplicate publish → one decision, poison → DLQ, transient failure → retry → success, gave-up → DLQ with reason, crashed consumer's messages taken over, two consumers never overlap
* model: AUC on a seed it never saw, additivity of TreeSHAP (contributions + bias = log-odds), save/load roundtrip; summaries: masked card id, LLM failure falls back, hostile merchant text stays data
* latency budget: p99 < 50 ms on the real stack over 600 transactions

## Project structure

```
api/fraudshield/
  domain/          transaction, features (pure), rules, policy, generator   <- no framework imports
  application/     scoring (hot path), cases, training, ports
  infrastructure/  redis_features (Lua), memory_features, streams, pg, lightgbm_model, summarizer, migrate
  interface/       FastAPI app
  composition.py   the only place that knows every concrete class
  training_job.py  generate -> replay -> chronological split -> train -> thresholds -> model card
db/migrations/     0001_init.sql, 0002_recent_decisions_index.sql
web/               Next.js analyst console + Playwright screenshot script
docs/              adr/, database.md, explain-queries.txt, benchmark.txt, screenshots/
```

## Engineering decisions

* [ADR 0001 — Hybrid policy: rules and model, the strictest signal wins](docs/adr/0001-hybrid-rules-and-model-strictest-signal-wins.md)
* [ADR 0002 — One feature definition, and an atomic Lua feature store](docs/adr/0002-one-feature-definition-and-an-atomic-feature-store.md)
* [ADR 0003 — Redis Streams, at-least-once delivery, idempotent effects](docs/adr/0003-redis-streams-at-least-once-with-idempotent-effects.md)
* [Database design, indexes and EXPLAIN evidence](docs/database.md)

## Limits you should know about

* **The data is synthetic.** Numbers (ROC-AUC 0.9985, PR-AUC 0.963) show the harness works, not how it would fare on real card fraud. The generator contains legitimate look-alikes and a deliberately hard "stealth" scenario (recall 42 %), but real fraud is messier.
* The 50 ms budget is the *decision* path (features + model + rules, p99 2.9 ms locally). The synchronous API call adds a PostgreSQL write (p99 14.6 ms locally) and network.
* Redis Streams is not a durable log like Kafka; see ADR 0003.
* No labelled feedback loop into retraining yet (analyst verdicts are stored for it).

## Roadmap

* Retrain from analyst verdicts (`cases.status`) with a champion/challenger shadow comparison
* Per-merchant and per-device features; graph features (shared devices between cards)
* Partition `transactions` by month; Kafka transport behind the same worker contract
* Live demo deploy: Render/Koyeb free tier + Upstash Redis + Neon Postgres (api and worker as two services, `MODEL_PATH` baked into the image)

## Deploying a live demo (free tiers, step by step)

1. Create a free **Neon** PostgreSQL database and copy its connection string → `DATABASE_URL`.
2. Create a free **Upstash** Redis database (TLS) → `REDIS_URL=rediss://…`.
3. On **Render** or **Koyeb** create two services from this repo's `api/Dockerfile` (Docker context = repo root): a web service (default command) and a background worker (`python -m fraudshield worker`), both with the three env vars above and `CORS_ORIGINS=https://<your-web-host>`.
4. Deploy `web/` to **Vercel** with `NEXT_PUBLIC_API_URL=https://<your-api-host>`.
5. Open the web URL and press *Simulate traffic*.

## 🇹🇷 Türkçe Özet

**fraudshield**, kart işlemlerini gerçek zamanlı skorlayan bir dolandırıcılık tespit sistemidir. İşlemler Redis Streams ile akar; Redis'teki özellik deposu (tek bir atomik Lua betiği) kartın son 24 saatini döndürür; hız (velocity), coğrafi sıçrama ve tutar anomalisi gibi 17 özellik **tek bir saf fonksiyonla** hesaplanır (eğitim ve canlı sistem aynı kodu kullanır, yani "training/serving skew" yoktur). Karar, kural motoru ile LightGBM modelinin birleşimidir ve en sıkı sinyal kazanır: **onay / inceleme / ret**. Karar süresi bütçesi 50 ms'dir; ölçülen değer p50 1,5 ms, p99 2,9 ms'dir (PostgreSQL yazımı dahil uçtan uca p99 14,6 ms).

Şüpheli işlemler analist paneline düşer: her karar için TreeSHAP açıklaması, tetiklenen kurallar, kartın geçmişi ve (isteğe bağlı LLM ile üretilen) vaka özeti görünür; analist "dolandırıcılık" ya da "meşru" der. Veritabanı tarafında trigger ile otomatik vaka açma, değiştirilemez karar kaydı, CHECK kısıtları, kısmi index (32 kB'a karşı 1,2 MB), BRIN, `FOR UPDATE SKIP LOCKED` ile analist kuyruğu ve EXPLAIN ile bulunup giderilen eksik index (122 ms → 1,8 ms) vardır. 119 test (66 unit + 53 Testcontainers entegrasyon) geçer. Veriler **sentetiktir**; sonuçlar sistemin doğru çalıştığını gösterir, gerçek dünya başarımı iddiası değildir.

`docker compose up --build` ile çalışır; panel http://localhost:3003 adresindedir.

## License

MIT
