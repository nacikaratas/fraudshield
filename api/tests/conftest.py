from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
import redis
from testcontainers.postgres import PostgresContainer
from testcontainers.redis import RedisContainer

from fraudshield import training_job
from fraudshield.composition import Container
from fraudshield.infrastructure import lightgbm_model
from fraudshield.infrastructure.lightgbm_model import LightGBMModel
from fraudshield.infrastructure.migrate import migrate
from fraudshield.infrastructure.pg import PgDecisionRepository

# Ryuk (the reaper sidecar) cannot publish its port on some Docker Desktop setups; fixtures stop their own containers.
os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")


@pytest.fixture(scope="session")
def small_model(tmp_path_factory: pytest.TempPathFactory) -> LightGBMModel:
    """A real model trained by the real pipeline on a small synthetic history (a few seconds)."""
    out: Path = tmp_path_factory.mktemp("model")
    training_job.run(out, seed=3, cards=700, days=20)
    return lightgbm_model.load(out)


@pytest.fixture(scope="session")
def dsn() -> Iterator[str]:
    with PostgresContainer("postgres:16-alpine", username="postgres", password="postgres", dbname="fraudshield") as pg:
        url = pg.get_connection_url().replace("postgresql+psycopg2://", "postgresql://")
        migrate(url)
        yield url


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    with RedisContainer("redis:7-alpine") as r:
        yield f"redis://{r.get_container_host_ip()}:{r.get_exposed_port(6379)}/0"


@pytest.fixture
def redis_client(redis_url: str) -> Iterator[redis.Redis]:
    client: redis.Redis = redis.Redis.from_url(redis_url, decode_responses=True)
    client.flushall()
    yield client
    client.close()


@pytest.fixture(autouse=True)
def _clean_db(request: pytest.FixtureRequest) -> None:
    if "dsn" not in request.fixturenames:
        return
    url: str = request.getfixturevalue("dsn")
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("TRUNCATE cases, decisions, transactions RESTART IDENTITY CASCADE")


@pytest.fixture
def repo(dsn: str) -> Iterator[PgDecisionRepository]:
    r = PgDecisionRepository(dsn)
    yield r
    r.close()


@pytest.fixture
def container(
    dsn: str, redis_url: str, redis_client: redis.Redis, repo: PgDecisionRepository, small_model: LightGBMModel
) -> Iterator[Container]:
    from fraudshield.application.cases import CaseService
    from fraudshield.application.scoring import ScoringService
    from fraudshield.composition import Container
    from fraudshield.config import Settings
    from fraudshield.infrastructure.redis_features import RedisFeatureStore
    from fraudshield.infrastructure.streams import StreamPublisher
    from fraudshield.infrastructure.summarizer import TemplateSummarizer

    settings = Settings(database_url=dsn, redis_url=redis_url, claim_idle_ms=0, max_deliveries=3)
    yield Container(
        settings=settings,
        redis=redis_client,
        repo=repo,
        model=small_model,
        model_card={"version": small_model.version},
        scoring=ScoringService(RedisFeatureStore(redis_client), small_model, repo, small_model.thresholds),
        cases=CaseService(repo, TemplateSummarizer()),
        publisher=StreamPublisher(redis_client, settings.stream_name),
    )
