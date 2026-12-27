"""Unit and lightweight CLI tests for `status` and `diagnostics` common parent flags (WP7)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from linguary.application.book_overview import BookOverview, BookProgress
from linguary.application.ports.persistence import BookRecord
from linguary.cli import app as cli_app
from linguary.cli import main
from linguary.domain import BookMetadata, BookStatus, TaskStatus, TaskType

FIXTURE_EPUB = Path(__file__).resolve().parents[2] / "fixtures" / "epub" / "synthetic_story.epub"


def _write_config(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f"""
[storage]
data_root = {str(data_root)!r}

[server]
host = "127.0.0.1"
port = 8000

[llm]
provider = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
model = "test-model"
api_key = "test-key"

[reading]
reader_level = "b2"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return config_path


@pytest.mark.parametrize(
    "argv",
    [
        ["diagnostics", "list", "book-1", "--config", "/tmp/a.toml", "--reader-level", "a2"],
        ["diagnostics", "--config", "/tmp/a.toml", "--reader-level", "a2", "list", "book-1"],
        ["diagnostics", "show", "book-1", "call-1", "--config", "/tmp/a.toml", "--reader-level", "a2"],
        ["diagnostics", "purge", "book-1", "--call-id", "call-1", "--config", "/tmp/a.toml", "--reader-level", "a2"],
    ],
)
def test_diagnostics_accepts_config_and_reader_level_after_subcommand(argv: list[str]) -> None:
    parser = cli_app._parser()
    args = parser.parse_args(argv)
    assert args.command == "diagnostics"
    assert args.config == "/tmp/a.toml"
    assert args.reader_level == "a2"


def test_diagnostics_preserves_root_config_and_reader_level_with_suppress() -> None:
    parser = cli_app._parser()
    args = parser.parse_args(
        ["--config", "/tmp/root.toml", "--reader-level", "b1", "diagnostics", "list", "book-1"]
    )
    assert args.config == "/tmp/root.toml"
    assert args.reader_level == "b1"

    overridden = parser.parse_args(
        [
            "--config",
            "/tmp/root.toml",
            "--reader-level",
            "b1",
            "diagnostics",
            "list",
            "book-1",
            "--config",
            "/tmp/sub.toml",
            "--reader-level",
            "c1",
        ]
    )
    assert overridden.config == "/tmp/sub.toml"
    assert overridden.reader_level == "c1"


def test_status_parser_accepts_common_flags_before_and_after_subcommand() -> None:
    parser = cli_app._parser()

    before = parser.parse_args(
        ["--config", "/tmp/root.toml", "--reader-level", "a2", "status", "book-1", "--json"]
    )
    assert before.command == "status"
    assert before.book_id == "book-1"
    assert before.json_output is True
    assert before.config == "/tmp/root.toml"
    assert before.reader_level == "a2"

    after = parser.parse_args(
        ["status", "book-1", "--config", "/tmp/after.toml", "--reader-level", "c1"]
    )
    assert after.command == "status"
    assert after.book_id == "book-1"
    assert after.json_output is False
    assert after.config == "/tmp/after.toml"
    assert after.reader_level == "c1"


def test_diagnostics_list_runs_with_trailing_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_config(tmp_path)
    assert main(["import", str(FIXTURE_EPUB), "--book-id", "book-diag", "--config", str(config)]) == 0
    assert main(["worker", "--once", "--config", str(config)]) == 0
    capsys.readouterr()

    exit_code = main(["diagnostics", "list", "book-diag", "--config", str(config)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == []


def test_status_reports_real_imported_book_in_text_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    assert main(["--config", str(config), "import", str(FIXTURE_EPUB), "--book-id", "book-status"]) == 0
    assert main(["--config", str(config), "worker", "--once"]) == 0
    capsys.readouterr()

    text_code = main(["status", "book-status", "--config", str(config)])
    text_out = capsys.readouterr().out
    assert text_code == 0
    assert "Book: book-status" in text_out
    assert "Status: IMPORTED" in text_out
    assert "Sections:" in text_out
    assert "Awaiting human: 0" in text_out
    assert "Warnings:" in text_out
    assert "import_book: succeeded=1" in text_out

    json_code = main(["--config", str(config), "status", "book-status", "--json"])
    json_out = capsys.readouterr().out
    assert json_code == 0
    payload = json.loads(json_out)
    assert payload["book_id"] == "book-status"
    assert payload["status"] == "IMPORTED"
    assert payload["sections"]["total"] >= 1
    assert payload["sections"]["analyzed"] == 0
    assert payload["tasks"] == {"import_book": {"succeeded": 1}}
    assert payload["tasks_by_status"] == {"succeeded": 1}
    assert payload["awaiting_human"] == 0
    assert isinstance(payload["warnings"], int)


def test_status_reports_tasks_awaiting_human_and_warnings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    @dataclass
    class _FakeTask:
        task_type: TaskType
        status: TaskStatus

    fake_tasks = (
        _FakeTask(TaskType.IMPORT_BOOK, TaskStatus.SUCCEEDED),
        _FakeTask(TaskType.ANALYZE_CHAPTER, TaskStatus.SUCCEEDED),
        _FakeTask(TaskType.ANALYZE_CHAPTER, TaskStatus.RUNNING),
        _FakeTask(TaskType.PROCESS_TRANSLATION_UNIT, TaskStatus.PENDING),
        _FakeTask(TaskType.PROCESS_TRANSLATION_UNIT, TaskStatus.FAILED),
    )

    class _Tx:
        def __init__(self) -> None:
            self.tasks = SimpleNamespace(list_for_book=lambda _book_id: fake_tasks)

        def __enter__(self) -> _Tx:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    class _FakeApp:
        def __init__(self) -> None:
            self.unit_of_work = SimpleNamespace(read_transaction=lambda: _Tx())

        async def aclose(self) -> None:
            return None

    fake_overview = BookOverview(
        book=BookRecord(
            id="book-rich",
            metadata=BookMetadata(title="Test Novel"),
            source_language="en",
            target_language="ru",
            status=BookStatus.PROCESSING,
            source_epub_path="/tmp/book.epub",
            created_at=datetime.now(UTC),
        ),
        progress=BookProgress(
            total_sections=10,
            analyzed_sections=7,
            planned_blocks=100,
            processed_blocks=42,
            pending_tasks=1,
            running_tasks=1,
        ),
        warning_count=4,
        pending_corrections=3,
        pause_requested=True,
        is_paused=False,
        epub_ready=False,
    )

    monkeypatch.setattr(cli_app, "_application", lambda _args: _FakeApp())
    monkeypatch.setattr(cli_app, "book_overview", lambda _uow, _book_id: fake_overview)

    assert main(["status", "book-rich"]) == 0
    out_text = capsys.readouterr().out
    assert "Book: book-rich" in out_text
    assert "Status: PROCESSING" in out_text
    assert "Sections: 7/10" in out_text
    assert "Blocks: 42/100 (42%)" in out_text
    assert "Awaiting human: 3" in out_text
    assert "Warnings: 4" in out_text
    assert "analyze_chapter: running=1, succeeded=1" in out_text
    assert "process_translation_unit: failed=1, pending=1" in out_text

    assert main(["status", "book-rich", "--json"]) == 0
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["book_id"] == "book-rich"
    assert payload["status"] == "PROCESSING"
    assert payload["sections"] == {"analyzed": 7, "total": 10}
    assert payload["blocks"] == {"processed": 42, "planned": 100, "percent_complete": 42}
    assert payload["tasks"] == {
        "analyze_chapter": {"running": 1, "succeeded": 1},
        "import_book": {"succeeded": 1},
        "process_translation_unit": {"failed": 1, "pending": 1},
    }
    assert payload["tasks_by_status"] == {"failed": 1, "pending": 1, "running": 1, "succeeded": 2}
    assert payload["awaiting_human"] == 3
    assert payload["warnings"] == 4
    assert payload["pause_requested"] is True
    assert payload["paused"] is False


def test_status_reports_none_when_book_has_no_tasks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _Tx:
        def __init__(self) -> None:
            self.tasks = SimpleNamespace(list_for_book=lambda _book_id: ())

        def __enter__(self) -> _Tx:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    class _FakeApp:
        def __init__(self) -> None:
            self.unit_of_work = SimpleNamespace(read_transaction=lambda: _Tx())

        async def aclose(self) -> None:
            return None

    fake_overview = BookOverview(
        book=BookRecord(
            id="book-empty",
            metadata=BookMetadata(title="Empty Book"),
            source_language="en",
            target_language="ru",
            status=BookStatus.IMPORTED,
            source_epub_path="/tmp/empty.epub",
            created_at=datetime.now(UTC),
        ),
        progress=BookProgress(),
    )

    monkeypatch.setattr(cli_app, "_application", lambda _args: _FakeApp())
    monkeypatch.setattr(cli_app, "book_overview", lambda _uow, _book_id: fake_overview)

    assert main(["status", "book-empty"]) == 0
    out_text = capsys.readouterr().out
    assert "Tasks: none" in out_text


def test_status_unknown_book_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_config(tmp_path)
    code = main(["status", "missing-book", "--config", str(config), "--json"])
    captured = capsys.readouterr()
    assert code == 1
    detail = json.loads(captured.err)
    assert detail["detail"]["reason_code"] == "error"


def test_status_separates_primary_and_illustration_tasks_on_sqlite_book(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """MR2: `status --json` keeps primary BookProgress isolated while transparently reporting illustration_tasks."""
    import asyncio
    from linguary.adapters.config import load_settings
    from linguary.composition import build_application
    from linguary.domain import ErrorType, ProcessingTask, TaskError

    config = _write_config(tmp_path)
    assert main(["--config", str(config), "import", str(FIXTURE_EPUB), "--book-id", "book-ill-status"]) == 0
    assert main(["--config", str(config), "worker", "--once"]) == 0
    capsys.readouterr()

    # Without illustration tasks: illustration_tasks totals 0 and text omits `Illustrations tasks:`.
    assert main(["status", "book-ill-status", "--config", str(config)]) == 0
    text_before = capsys.readouterr().out
    assert "Illustrations tasks:" not in text_before

    assert main(["status", "book-ill-status", "--config", str(config), "--json"]) == 0
    json_before = json.loads(capsys.readouterr().out)
    assert json_before["primary_tasks_by_status"] == {"succeeded": 1}
    assert json_before["illustration_tasks"] == {
        "pending": 0,
        "running": 0,
        "failed": 0,
        "succeeded": 0,
        "superseded": 0,
        "total": 0,
    }

    # Seed active/failed/superseded illustration tasks alongside primary tasks in SQLite.
    app = build_application(settings=load_settings(config_path=str(config)))
    try:
        with app.unit_of_work.transaction() as tx:
            tx.tasks.add(
                ProcessingTask(
                    id="t-prim-pend",
                    book_id="book-ill-status",
                    task_type=TaskType.ANALYZE_CHAPTER,
                    scope_id="sec-1",
                    status=TaskStatus.PENDING,
                )
            )
            tx.tasks.add(
                ProcessingTask(
                    id="t-ill-pend",
                    book_id="book-ill-status",
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    scope_id="sc-pend",
                    status=TaskStatus.PENDING,
                    operation_id="g1:a1",
                    policy_version="illustration-character-anchors",
                )
            )
            tx.tasks.add(
                ProcessingTask(
                    id="t-ill-run",
                    book_id="book-ill-status",
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    scope_id="sc-run",
                    status=TaskStatus.RUNNING,
                    attempts=1,
                    operation_id="g1:a1",
                    policy_version="illustration-character-anchors",
                )
            )
            tx.tasks.add(
                ProcessingTask(
                    id="t-ill-fail",
                    book_id="book-ill-status",
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    scope_id="sc-fail",
                    status=TaskStatus.FAILED,
                    attempts=1,
                    last_error=TaskError(type=ErrorType.TRANSIENT, message="provider_error"),
                    operation_id="g1:a1",
                    policy_version="illustration-character-anchors",
                )
            )
            tx.tasks.add(
                ProcessingTask(
                    id="t-ill-ok",
                    book_id="book-ill-status",
                    task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                    scope_id="sc-ok",
                    status=TaskStatus.SUCCEEDED,
                    attempts=1,
                    operation_id="g1:a1",
                    policy_version="illustration-character-anchors",
                )
            )
            tx.tasks.add(
                ProcessingTask(
                    id="t-ill-sup",
                    book_id="book-ill-status",
                    task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                    scope_id="sc-sup",
                    status=TaskStatus.SUPERSEDED,
                    operation_id="g0:a1",
                    policy_version="illustration-v1",
                )
            )
    finally:
        asyncio.run(app.aclose())

    assert main(["status", "book-ill-status", "--config", str(config), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    # Primary pipeline counters remain strictly isolated from illustration tasks.
    assert payload["pending_tasks"] == 1
    assert payload["running_tasks"] == 0
    assert payload["failed_tasks"] == 0
    assert payload["primary_tasks_by_status"] == {"pending": 1, "succeeded": 1}
    assert payload["illustration_tasks"] == {
        "pending": 1,
        "running": 1,
        "failed": 1,
        "succeeded": 1,
        "superseded": 1,
        "total": 5,
    }
    for st in ("pending", "running", "failed", "succeeded", "superseded"):
        assert payload["tasks_by_status"].get(st, 0) == (
            payload["primary_tasks_by_status"].get(st, 0) + payload["illustration_tasks"][st]
        )

    assert main(["status", "book-ill-status", "--config", str(config)]) == 0
    text_after = capsys.readouterr().out
    assert (
        "Illustrations tasks: pending=1, running=1, failed=1, succeeded=1, superseded=1 (total=5)"
        in text_after
    )

