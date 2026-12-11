from __future__ import annotations

from typing import Protocol

from fraudshield.application.errors import NotFound
from fraudshield.application.ports import CaseSummarizer, CaseView


class CaseRepository(Protocol):
    def list_cases(self, *, status: str, limit: int) -> list[CaseView]: ...
    def get_case(self, case_id: int) -> CaseView: ...
    def claim_next(self, analyst: str, lease_seconds: int = ...) -> CaseView | None: ...
    def resolve_case(
        self, case_id: int, *, analyst: str, verdict: str, note: str | None, expected_version: int
    ) -> CaseView: ...
    def set_summary(self, case_id: int, summary: str, source: str) -> None: ...


class CaseService:
    def __init__(self, repo: CaseRepository, summarizer: CaseSummarizer) -> None:
        self._repo = repo
        self._summarizer = summarizer

    def get(self, case_id: int) -> CaseView:
        case = self._repo.get_case(case_id)
        if case.summary is None and case.status == "open":
            case = self._with_summary(case)
        return case

    def claim_next(self, analyst: str) -> CaseView | None:
        case = self._repo.claim_next(analyst)
        return self._with_summary(case) if case and case.summary is None else case

    def list(self, status: str, limit: int) -> list[CaseView]:
        return self._repo.list_cases(status=status, limit=limit)

    def resolve(self, case_id: int, *, analyst: str, verdict: str, note: str | None, version: int) -> CaseView:
        return self._repo.resolve_case(case_id, analyst=analyst, verdict=verdict, note=note, expected_version=version)

    def _with_summary(self, case: CaseView) -> CaseView:
        text, source = self._summarizer.summarize(case)
        self._repo.set_summary(case.case_id, text, source)
        try:
            return self._repo.get_case(case.case_id)
        except NotFound:  # pragma: no cover - the case vanished between the two calls
            return case
