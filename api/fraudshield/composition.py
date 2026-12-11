"""Wiring: the only place that knows every concrete class."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import redis

from fraudshield.application.cases import CaseService
from fraudshield.application.ports import CaseSummarizer
from fraudshield.application.scoring import ScoringService
from fraudshield.config import Settings
from fraudshield.infrastructure import lightgbm_model
from fraudshield.infrastructure.lightgbm_model import LightGBMModel
from fraudshield.infrastructure.pg import PgDecisionRepository
from fraudshield.infrastructure.redis_features import RedisFeatureStore
from fraudshield.infrastructure.streams import StreamPublisher, StreamWorker
from fraudshield.infrastructure.summarizer import OpenAICompatSummarizer, TemplateSummarizer


@dataclass
class Container:
    settings: Settings
    redis: redis.Redis
    repo: PgDecisionRepository
    model: LightGBMModel
    model_card: dict[str, Any]
    scoring: ScoringService
    cases: CaseService
    publisher: StreamPublisher

    def worker(self, consumer: str) -> StreamWorker:
        s = self.settings
        return StreamWorker(
            self.redis,
            self.scoring,
            stream=s.stream_name,
            decisions_stream=s.decisions_stream,
            dead_letter_stream=s.dead_letter_stream,
            group=s.consumer_group,
            consumer=consumer,
            max_deliveries=s.max_deliveries,
            claim_idle_ms=s.claim_idle_ms,
        )

    def close(self) -> None:
        self.repo.close()
        self.redis.close()


def build_summarizer(settings: Settings) -> CaseSummarizer:
    if settings.summarizer == "openai" and settings.llm_api_key:
        return OpenAICompatSummarizer(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    return TemplateSummarizer()


def build(settings: Settings, *, model: LightGBMModel | None = None) -> Container:
    model = model or lightgbm_model.load(settings.model_path)
    card = (
        json.loads((settings.model_path / lightgbm_model.CARD_FILE).read_text(encoding="utf-8"))
        if (settings.model_path / lightgbm_model.CARD_FILE).exists()
        else {}
    )
    client: redis.Redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    repo = PgDecisionRepository(settings.database_url)
    scoring = ScoringService(RedisFeatureStore(client), model, repo, model.thresholds)
    return Container(
        settings=settings,
        redis=client,
        repo=repo,
        model=model,
        model_card=card,
        scoring=scoring,
        cases=CaseService(repo, build_summarizer(settings)),
        publisher=StreamPublisher(client, settings.stream_name),
    )
