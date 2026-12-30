"""CLI tests for MR E3: `diagnostics purge --vacuum` and `maintenance compact`."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3

import pytest

from linguary.adapters.config import load_settings
from linguary.cli import app as cli_app
from linguary.cli import main
from linguary.composition import build_application
from linguary.domain import BookStatus, LLMCallLog, LLMCallStage, TokenUsage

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
        ["diagnostics", "purge", "book-1", "--vacuum", "--config", "/tmp/a.toml"],
        ["--config", "/tmp/a.toml", "diagnostics", "purge", "book-1", "--call-id", "c1", "--vacuum"],
        ["maintenance", "compact", "--json", "--config", "/tmp/a.toml"],
        ["maintenance", "--config", "/tmp/a.toml", "compact", "book-1", "--json"],
        ["--config", "/tmp/a.toml", "maintenance", "compact", "book-1"],
    ],
)
def test_parser_accepts_purge_vacuum_and_maintenance_compact_flags(argv: list[str]) -> None:
    args = cli_app._parser().parse_args(argv)
    assert args.config == "/tmp/a.toml"
    if args.command == "diagnostics":
        assert args.diagnostics_action == "purge"
        assert args.vacuum is True
    else:
        assert args.command == "maintenance"
        assert args.maintenance_action == "compact"


def _seed_cli_book_with_llm_bodies(
    config: Path,
    book_id: str,
    *,
    completed: bool,
    body_count: int = 25,
) -> Path:
    assert main(["import", str(FIXTURE_EPUB), "--book-id", book_id, "--config", str(config)]) == 0
    assert main(["worker", "--once", "--config", str(config)]) == 0

    app = build_application(settings=load_settings(config_path=str(config)))
    db_path = app.paths.database_path
    try:
        now = datetime.now(UTC)
        with app.unit_of_work.transaction() as tx:
            if completed:
                book = tx.books.get(book_id)
                assert book is not None
                tx.books.save(replace(book, status=BookStatus.COMPLETED))
            for idx in range(body_count):
                tx.llm_calls.add(
                    LLMCallLog(
                        id=f"cli-call-{book_id}-{idx}",
                        book_id=book_id,
                        stage=LLMCallStage.TRANSLATION_UNIT,
                        provider="fake",
                        model="test-model",
                        started_at=now - timedelta(seconds=body_count - idx),
                        duration_ms=10,
                        attempt=1,
                        success=True,
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=10),
                        diagnostic_meta={
                            "schema_version": 1,
                            "decision": "accepted",
                            "input_text": "Тяжёлый диагностический ввод " * 300,
                        },
                    ),
                    response_text="Тяжёлый диагностический ответ " * 300,
                )
    finally:
        asyncio.run(app.aclose())
    return db_path


def test_cli_diagnostics_purge_with_and_without_vacuum(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    _seed_cli_book_with_llm_bodies(config, "book-purge", completed=False, body_count=20)
    capsys.readouterr()

    # Without --vacuum: preserves legacy `{"purged": N}` output on a single call.
    code_plain = main(
        [
            "diagnostics",
            "purge",
            "book-purge",
            "--call-id",
            "cli-call-book-purge-0",
            "--config",
            str(config),
        ]
    )
    out_plain = json.loads(capsys.readouterr().out)
    assert code_plain == 0
    assert out_plain == {"purged": 1}

    # With --vacuum: purges remaining bodies, runs VACUUM, and reports saved bytes.
    code_vac = main(
        ["diagnostics", "purge", "book-purge", "--vacuum", "--config", str(config)]
    )
    out_vac = json.loads(capsys.readouterr().out)
    assert code_vac == 0
    assert out_vac["purged"] == 19
    assert out_vac["vacuumed"] is True
    assert out_vac["bytes_before"] > out_vac["bytes_after"]
    assert out_vac["saved_bytes"] == out_vac["bytes_before"] - out_vac["bytes_after"]


def test_cli_maintenance_compact_json_text_and_precondition_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    _seed_cli_book_with_llm_bodies(config, "book-done", completed=True, body_count=25)
    _seed_cli_book_with_llm_bodies(config, "book-open", completed=False, body_count=5)
    capsys.readouterr()

    # Non-COMPLETED book fails explicitly with exit code 1 and JSON error detail.
    bad_code = main(["maintenance", "compact", "book-open", "--json", "--config", str(config)])
    bad_cap = capsys.readouterr()
    assert bad_code == 1
    detail = json.loads(bad_cap.err)
    assert detail["detail"]["reason_code"] == "error"
    assert "COMPLETED" in detail["detail"]["message"]

    # COMPLETED book compacts cleanly in --json mode.
    ok_code = main(["maintenance", "compact", "book-done", "--json", "--config", str(config)])
    payload = json.loads(capsys.readouterr().out)
    assert ok_code == 0
    assert payload["book_id"] == "book-done"
    assert payload["compacted_book_ids"] == ["book-done"]
    assert payload["purged_llm_bodies"] == 25
    assert payload["bytes_before"] > payload["bytes_after"]
    assert payload["saved_bytes"] == payload["bytes_before"] - payload["bytes_after"]

    # Human-readable text mode without book_id skips non-COMPLETED book-open.
    text_code = main(["maintenance", "compact", "--config", str(config)])
    text_out = capsys.readouterr().out
    assert text_code == 0
    assert "Compacted books: book-done" in text_out
    assert "Skipped books: 1" in text_out
    assert "book-open" in text_out
    assert "Database size:" in text_out


def test_cli_maintenance_compact_reports_clear_error_when_database_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path)
    db_path = _seed_cli_book_with_llm_bodies(config, "book-lock", completed=True, body_count=5)
    capsys.readouterr()

    # Use short busy_timeout so the CLI test finishes quickly under an active RO lock.
    from linguary.composition import container as app_container

    orig_create = app_container.create_database_engine
    monkeypatch.setattr(
        app_container,
        "create_database_engine",
        lambda path, *, busy_timeout_ms=15_000, echo=False: orig_create(
            path, busy_timeout_ms=100, echo=echo
        ),
    )

    ro_conn = sqlite3.connect(str(db_path))
    try:
        ro_conn.execute("BEGIN")
        ro_conn.execute("SELECT count(*) FROM books").fetchall()
        code = main(["maintenance", "compact", "book-lock", "--json", "--config", str(config)])
        captured = capsys.readouterr()
    finally:
        ro_conn.rollback()
        ro_conn.close()

    assert code == 1
    err = json.loads(captured.err)
    assert err["detail"]["reason_code"] == "error"
    assert "занят" in err["detail"]["message"].lower() or "заблокирован" in err["detail"]["message"].lower()
