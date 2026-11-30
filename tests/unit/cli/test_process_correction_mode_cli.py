"""Unit tests for CLI `process --correction-mode` and container `correction_mode` resolution."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from linguary.adapters.config.settings import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    StorageSettings,
)
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.use_cases.approve_glossary import StartProcessingCommand
from linguary.cli.app import _parser, _process
from linguary.composition.container import build_application
from linguary.domain import (
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    ProcessingRun,
    SourceReference,
)
from linguary.application.ports.persistence import BookRecord


@pytest.mark.parametrize("mode", ["full", "flagged_only", "off"])
def test_cli_process_parser_accepts_supported_correction_modes(mode: str) -> None:
    parser = _parser()
    args = parser.parse_args(["process", "book-42", "--correction-mode", mode])
    assert args.book_id == "book-42"
    assert args.correction_mode == mode


def test_cli_process_parser_defaults_correction_mode_to_none_and_rejects_invalid() -> None:
    parser = _parser()
    default_args = parser.parse_args(["process", "book-42"])
    assert default_args.correction_mode is None

    with pytest.raises(SystemExit):
        parser.parse_args(["process", "book-42", "--correction-mode", "partial"])


def test_cli_process_handler_forwards_correction_mode_to_application_start_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = _parser()
    args = parser.parse_args(["process", "book-99", "--correction-mode", "flagged_only"])

    seen_modes: list[str | None] = []

    class StubApp:
        def __init__(self) -> None:
            self.unit_of_work = MagicMock()
            self.processing = MagicMock()
            self._tasks = []

        def start_processing(self, *, correction_mode: str | None = None):
            seen_modes.append(correction_mode)

            def _call(cmd: StartProcessingCommand):
                assert cmd.book_id == "book-99"
                return MagicMock(id="run-99")

            return _call

        async def aclose(self) -> None:
            return None

    stub = StubApp()

    async def _fake_start(book_id: str):
        assert book_id == "book-99"
        return [MagicMock()]

    stub.processing.start = _fake_start
    monkeypatch.setattr("linguary.cli.app._application", lambda _args: stub)

    exit_code = _process(args)
    assert exit_code == 0
    assert seen_modes == ["flagged_only"]


async def test_container_start_processing_and_auto_start_resolve_correction_mode_identically(
    tmp_path: Path,
) -> None:
    """Application.start_processing() and auto-start _start_book_processing() both honor live checks.correction_mode."""
    epub_path = tmp_path / "story.epub"
    epub_path.write_bytes(b"fake-epub-content")

    # 1. Manual start_processing with live correction_mode="flagged_only" and explicit override "off".
    app_manual = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "manual")),
            llm=LLMSettings(provider="fake", model="fake-m", api_key="secret"),
            checks=CheckSettings(correction_mode="flagged_only"),
        ),
        llm_client=FakeLLMClient(),
    )
    try:
        use_case_default = app_manual.start_processing()
        assert use_case_default._correction_mode == "flagged_only"
        assert use_case_default._correction_snapshot is not None

        use_case_off = app_manual.start_processing(correction_mode="off")
        assert use_case_off._correction_mode == "off"
        assert use_case_off._correction_snapshot is None

        with pytest.raises(ValueError, match="неподдерживаемый режим коррекции"):
            app_manual.start_processing(correction_mode="invalid")
    finally:
        await app_manual.aclose()

    # 2. Auto-start path (_start_book_processing) uses the exact same live checks.correction_mode ("off").
    nar_reply = FakeReply.of_payload(
        {
            "translation_instructions": "Сохранять голос автора.",
            "chapter_summary": "Holmes opened the door.",
            "glossary_candidates": [],
            "context_facts": [],
            "scenes": [
                {
                    "start_block_id": "b1",
                    "end_block_id": "b1",
                    "summary": "Холмс открыл дверь.",
                    "location": "Hall",
                    "participants": ["Holmes"],
                    "visual_facts": [],
                    "visual_assumptions": [],
                }
            ],
        }
    )
    ped_reply = FakeReply.of_payload(
        {
            "treatment_plan": [{"source_block_id": "b1", "treatment": "TRANSLATE"}],
            "before_you_read": [],
            "difficulties": [],
            "before_you_read_evidence": [],
        }
    )
    class _StagedFake(FakeLLMClient):
        supports_staged_analysis = True

    app_auto = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(tmp_path / "auto")),
            llm=LLMSettings(
                provider="fake", model="fake-m", api_key="secret", staged_analysis=True
            ),
            checks=CheckSettings(
                correction_mode="off",
                auto_approve_glossary=True,
                auto_start_processing=True,
            ),
        ),
        llm_client=_StagedFake([nar_reply, ped_reply]),
    )
    try:
        block = DocumentBlock.create(
            document_id="book-auto",
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=0,
            text="Holmes opened the heavy wooden door.",
            source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
        )
        section = DocumentSection(
            id="sec-1",
            document_id="book-auto",
            title="Chapter 1",
            order=0,
            source_resource_path="ch1.xhtml",
            blocks=(block,),
        )
        doc = CanonicalDocument(
            id="book-auto",
            metadata=BookMetadata(title="Auto Book", authors=("Author",)),
            source_language="en",
            target_language="ru",
            sections=(section,),
        )
        with app_auto.unit_of_work.transaction() as tx:
            tx.books.add(
                BookRecord(
                    id="book-auto",
                    metadata=doc.metadata,
                    source_language="en",
                    target_language="ru",
                    status=BookStatus.IMPORTED,
                    source_epub_path=str(epub_path),
                    created_at=datetime.now(UTC),
                )
            )
            tx.documents.save(doc)

        task = await app_auto.analysis.start("book-auto")
        assert task is not None
        await app_auto.analysis.run_task(task)

        with app_auto.unit_of_work.read_transaction() as tx:
            run = tx.runs.active_for_book("book-auto")
            assert isinstance(run, ProcessingRun)
            binding = tx.work.get_binding("run", run.id)
            assert binding is not None
            payload = binding["payload_json"]
            assert payload["correction_mode"] == "off"
            assert "correction" not in payload
    finally:
        await app_auto.aclose()


def test_cli_status_reports_correction_mode_in_text_and_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    from contextlib import contextmanager
    from types import SimpleNamespace

    from linguary.application.book_overview import BookOverview, BookProgress
    from linguary.cli.app import _status

    book = BookRecord(
        id="book-st",
        metadata=BookMetadata(title="Status Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        status=BookStatus.PROCESSING,
        source_epub_path="/tmp/status.epub",
        created_at=datetime.now(UTC),
    )
    overview = BookOverview(
        book=book,
        progress=BookProgress(
            total_sections=1,
            analyzed_sections=1,
            planned_blocks=10,
            processed_blocks=5,
            pending_tasks=0,
            running_tasks=1,
            failures=(),
        ),
        correction_mode="flagged_only",
    )

    class _StubApp:
        class _UoW:
            @contextmanager
            def read_transaction(self):
                yield SimpleNamespace(tasks=SimpleNamespace(list_for_book=lambda _bid: ()))

        unit_of_work = _UoW()
        settings = SimpleNamespace(checks=SimpleNamespace(correction_mode="flagged_only"))

        async def aclose(self) -> None:
            return None

    seen_configured: list[str | None] = []

    def _fake_overview(_uow, _bid, *, configured_correction_mode: str | None = None):
        seen_configured.append(configured_correction_mode)
        return overview

    monkeypatch.setattr("linguary.cli.app._application", lambda _args: _StubApp())
    monkeypatch.setattr("linguary.cli.app.book_overview", _fake_overview)

    parser = _parser()
    text_args = parser.parse_args(["status", "book-st"])
    assert _status(text_args) == 0
    text_out = capsys.readouterr().out
    assert "Correction mode: flagged_only" in text_out

    json_args = parser.parse_args(["status", "book-st", "--json"])
    assert _status(json_args) == 0
    json_payload = json.loads(capsys.readouterr().out)
    assert json_payload["correction_mode"] == "flagged_only"
    assert seen_configured == ["flagged_only", "flagged_only"]


@pytest.mark.asyncio
async def test_web_process_route_accepts_optional_correction_mode_without_breaking_default() -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from linguary.web.dependencies import get_application
    from linguary.web.routes.processing import router

    seen_calls: list[tuple[str, str | None]] = []

    class _StubWebApp:
        class _UoW:
            @contextmanager
            def transaction(self):
                yield SimpleNamespace(work=SimpleNamespace(set_book_paused=lambda *_a: None))

        unit_of_work = _UoW()

        class _Processing:
            async def start(self, _book_id: str):
                return ()

        processing = _Processing()

        def start_processing(self, *, correction_mode: str | None = None):
            seen_calls.append(("start_processing", correction_mode))

            def _call(cmd: StartProcessingCommand):
                return SimpleNamespace(id=f"run-{cmd.book_id}", book_id=cmd.book_id)

            return _call

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_application] = lambda: _StubWebApp()
    client = TestClient(app)

    # 1. Default (empty body) preserves existing behavior -> calls start_processing() with no override
    resp_default = client.post("/books/b1/process")
    assert resp_default.status_code == 202
    assert seen_calls[-1] == ("start_processing", None)

    # 2. JSON body with explicit correction_mode
    resp_json = client.post("/books/b1/process", json={"correction_mode": "flagged_only"})
    assert resp_json.status_code == 202
    assert seen_calls[-1] == ("start_processing", "flagged_only")

    # 3. Form body with explicit correction_mode
    resp_form = client.post("/books/b1/process", data={"correction_mode": "off"})
    assert resp_form.status_code == 202
    assert seen_calls[-1] == ("start_processing", "off")

    # 4. Invalid correction_mode rejected with 422
    resp_bad = client.post("/books/b1/process", json={"correction_mode": "partial"})
    assert resp_bad.status_code == 422
