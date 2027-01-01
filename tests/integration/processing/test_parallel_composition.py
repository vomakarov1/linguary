"""Processing concurrency and rate limiting in real composition root (PRD § 25)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import pytest
from processing_scenario import BOOK_ID, SOURCE_TEXT, store_processing_book, translated_reply

from linguary.adapters.config import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    StorageSettings,
    WorkerPoolSettings,
)
from linguary.adapters.db.work_state import SqlAlchemyWorkRepository
from linguary.adapters.llm import FakeLLMClient
from linguary.adapters.runtime import WorkerSettings
from linguary.application.ports.llm import LLMClient, LLMPayload, LLMRequest, LLMResponse
from linguary.composition import Application, build_application, drain_tasks
from linguary.domain import BookStatus, TaskStatus

#: Six chapters of two paragraphs each: enough work for multiple workers.
SIX_CHAPTERS = tuple((SOURCE_TEXT, SOURCE_TEXT) for _ in range(6))


@dataclass(slots=True)
class TimedLLMClient(LLMClient):
    """Client recording timestamps of model calls."""

    inner: FakeLLMClient
    started: list[float] = field(default_factory=list)
    clock: Callable[[], float] = time.monotonic

    async def generate[PayloadT: LLMPayload](
        self, request: LLMRequest[PayloadT]
    ) -> LLMResponse[PayloadT]:
        self.started.append(self.clock())
        return await self.inner.generate(request)


def settings(
    tmp_path: Path, *, concurrency: int = 1, requests_per_minute: int | None = None
) -> AppSettings:
    """Application settings with specified concurrency and rate limit."""
    return AppSettings(
        llm=LLMSettings(
            model="fake-model",
            api_key="test-key",
            requests_per_minute=requests_per_minute,
        ),
        checks=CheckSettings(),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
        worker=WorkerPoolSettings(concurrency=concurrency),
    )


@pytest.fixture
def build(
    tmp_path: Path, processing_task_ids: Callable[[], str]
) -> Iterator[Callable[..., Application]]:
    """Application builder; all created applications are disposed after test."""
    built: list[Application] = []

    def make(app_settings: AppSettings, client: LLMClient, **overrides: object) -> Application:
        application = build_application(
            settings=app_settings,
            llm_client=client,
            task_id_factory=processing_task_ids,
            **overrides,  # type: ignore[arg-type]
        )
        built.append(application)
        return application

    yield make
    for application in built:
        application.dispose()


def test_worker_concurrency_comes_from_settings(
    tmp_path: Path, build: Callable[..., Application]
) -> None:
    """Worker concurrency is driven by `[worker]` section rather than hardcoded (PRD § 25)."""
    application = build(settings(tmp_path, concurrency=3), FakeLLMClient())

    assert application.worker_pool.concurrency == 3


def test_explicit_worker_settings_override_configuration(
    tmp_path: Path, build: Callable[..., Application]
) -> None:
    """Explicit worker settings override configuration file — used by tests and CLI."""
    application = build(
        settings(tmp_path, concurrency=3),
        FakeLLMClient(),
        worker_settings=WorkerSettings(concurrency=2),
    )

    assert application.worker_pool.concurrency == 2


async def test_configured_parallel_processing_finishes_the_book(
    tmp_path: Path, build: Callable[..., Application]
) -> None:
    """Application with configured concurrency finishes book processing."""
    application = build(
        settings(tmp_path, concurrency=4),
        FakeLLMClient.always(translated_reply()),
    )
    scenario = store_processing_book(application.unit_of_work, chapters=SIX_CHAPTERS)
    choose_fixture_conditions(application, tmp_path)
    await application.processing.start(BOOK_ID)

    finished = await drain_tasks(application)

    assert len(finished) == len(SIX_CHAPTERS)
    assert all(task.status is TaskStatus.SUCCEEDED for task in finished)
    with application.unit_of_work.transaction() as transaction:
        book = transaction.books.get(BOOK_ID)
        results = transaction.results.list_for_run(scenario.run_id)
    assert book is not None
    assert book.status is BookStatus.READY_TO_EXPORT
    assert len(results) == 2 * len(SIX_CHAPTERS)


async def test_requests_per_minute_spaces_calls_of_all_workers(
    tmp_path: Path, build: Callable[..., Application]
) -> None:
    """Rate limit is shared across all workers: model calls do not exceed specified rate."""
    client = TimedLLMClient(inner=FakeLLMClient.always(translated_reply()))
    application = build(
        settings(tmp_path, concurrency=3, requests_per_minute=600), client
    )
    store_processing_book(application.unit_of_work, chapters=SIX_CHAPTERS[:3])
    choose_fixture_conditions(application, tmp_path)
    await application.processing.start(BOOK_ID)

    await drain_tasks(application)

    assert len(client.started) == 3
    gaps = [later - earlier for earlier, later in pairwise(client.started)]
    assert all(gap >= 0.09 for gap in gaps), gaps


async def test_slow_send_record_does_not_shorten_model_call_interval(
    tmp_path: Path, build: Callable[..., Application], monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0

    def clock() -> float:
        return now

    async def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    client = TimedLLMClient(FakeLLMClient.always(translated_reply()), clock=clock)
    application = build(settings(tmp_path, concurrency=3, requests_per_minute=60), client)
    application.rate_limiter._clock = clock
    application.rate_limiter._sleep = sleep
    mark_attempt_sent = SqlAlchemyWorkRepository.mark_attempt_sent

    def mark_sent(repository, attempt_id, *, expected_root_generation):
        nonlocal now
        if len(client.started) == 1:
            now += 0.5
        return mark_attempt_sent(repository, attempt_id, expected_root_generation=expected_root_generation)

    monkeypatch.setattr(SqlAlchemyWorkRepository, 'mark_attempt_sent', mark_sent)
    store_processing_book(application.unit_of_work, chapters=SIX_CHAPTERS[:3])
    choose_fixture_conditions(application, tmp_path)
    await application.processing.start(BOOK_ID)

    await drain_tasks(application)

    assert client.started == [0.0, 1.5, 2.5]


def choose_fixture_conditions(application, tmp_path):
    from dataclasses import replace
    source = tmp_path / 'isolated-source.epub'
    source.write_bytes(b'synthetic isolated fixture source')
    with application.unit_of_work.transaction() as transaction:
        book = replace(transaction.books.get(BOOK_ID), source_epub_path=str(source))
        transaction.books.save(book)
        conditions = application.book_conditions.create(
            transaction, book, application.runtime_settings.revision
        )
        run = transaction.runs.active_for_book(BOOK_ID)
        if run is not None and transaction.work.get_binding('run', run.id) is None:
            transaction.work.bind('run', run.id, book_id=BOOK_ID, conditions_id=conditions.id)
