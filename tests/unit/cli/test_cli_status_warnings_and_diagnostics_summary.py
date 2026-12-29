"""CLI tests for transparent warnings in `status` and `diagnostics summary [--json]` (MR E4)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from linguary.adapters.config import load_settings
from linguary.adapters.db.repositories import SqlAlchemyBlockResultRepository
from linguary.cli import app as cli_app
from linguary.cli import main
from linguary.composition import build_application
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BookImportWarning,
    ErrorType,
    GlossarySnapshot,
    ImportWarningKind,
    LLMCallLog,
    LLMCallStage,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    ResultWarning,
    ResultWarningKind,
    TaskError,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import SourceAnchor
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence
from linguary.domain.recovery import CallAttempt, RecoveryRoot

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
reader_level = "a2"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return config_path


@pytest.mark.parametrize(
    "argv",
    [
        ["diagnostics", "summary", "book-1", "--json", "--config", "/tmp/a.toml", "--reader-level", "a2"],
        ["--config", "/tmp/a.toml", "--reader-level", "a2", "diagnostics", "summary", "book-1", "--json"],
        ["diagnostics", "--config", "/tmp/a.toml", "summary", "book-1", "--pretty"],
        ["diagnostics", "summary", "book-1"],
    ],
)
def test_diagnostics_summary_parser_flags(argv: list[str]) -> None:
    parser = cli_app._parser()
    args = parser.parse_args(argv)
    assert args.command == "diagnostics"
    assert args.diagnostics_action == "summary"
    assert args.book_id == "book-1"


def test_cli_status_prints_up_to_five_warning_lines_and_keeps_json_int_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`status` prints up to 5 warning lines under `Warnings: N`, keeps `"warnings": int`, and avoids `list_for_run`."""
    config = _write_config(tmp_path)
    assert main(["import", str(FIXTURE_EPUB), "--book-id", "book-warn", "--config", str(config)]) == 0
    assert main(["worker", "--once", "--config", str(config)]) == 0
    capsys.readouterr()

    app = build_application(settings=load_settings(config_path=str(config)))
    try:
        with app.unit_of_work.transaction() as tx:
            doc = tx.documents.get("book-warn")
            assert doc is not None
            first_section = doc.ordered_sections[0]
            textual = [b for b in first_section.ordered_blocks if b.text.strip()]
            assert len(textual) >= 2
            tx.documents.add_import_warnings(
                "book-warn",
                (
                    BookImportWarning(
                        kind=ImportWarningKind.DROPPED_BLOCK,
                        message="Import warning 1",
                        section_id=first_section.id,
                    ),
                    BookImportWarning(
                        kind=ImportWarningKind.TOC_MISMATCH,
                        message="Import warning 2",
                    ),
                ),
            )
            run = ProcessingRun(
                id="run-warn",
                book_id="book-warn",
                status=ProcessingRunStatus.ACTIVE,
                glossary_snapshot=GlossarySnapshot(),
                llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="m1"),
            )
            tx.runs.add(run)
            tx.results.replace_results(
                run.id,
                (
                    BlockProcessingResult(
                        block_id=textual[0].id,
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Перевод 1.",
                        warnings=(
                            ResultWarning(ResultWarningKind.QUALITY, "Result warning 1"),
                            ResultWarning(ResultWarningKind.REPETITION, "Result warning 2"),
                            ResultWarning(ResultWarningKind.QUALITY, "Result warning 3"),
                        ),
                    ),
                    BlockProcessingResult(
                        block_id=textual[1].id,
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Перевод 2.",
                        warnings=(
                            ResultWarning(ResultWarningKind.QUALITY, "Result warning 4"),
                            ResultWarning(ResultWarningKind.REPETITION, "Result warning 5"),
                        ),
                    ),
                ),
            )
    finally:
        asyncio.run(app.aclose())

    monkeypatch.setattr(
        SqlAlchemyBlockResultRepository,
        "list_for_run",
        lambda self, run_id: (_ for _ in ()).throw(
            AssertionError("CLI status must not call list_for_run")
        ),
    )

    assert main(["status", "book-warn", "--config", str(config)]) == 0
    text_out = capsys.readouterr().out
    assert "Warnings: 7" in text_out
    warning_bullet_lines = [
        line for line in text_out.splitlines() if line.startswith("- [import:") or line.startswith("- [result:")
    ]
    assert len(warning_bullet_lines) == 5
    assert "Import warning 1" in warning_bullet_lines[0]
    assert "Import warning 2" in warning_bullet_lines[1]
    assert "Result warning 1" in warning_bullet_lines[2]
    assert "Result warning 3" in warning_bullet_lines[4]
    assert "Result warning 4" not in text_out
    assert "... and 2 more" in text_out

    assert main(["status", "book-warn", "--config", str(config), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert type(payload["warnings"]) is int
    assert payload["warnings"] == 7
    assert len(payload["import_warnings"]) == 2
    assert len(payload["result_warnings"]) == 5
    assert payload["import_warnings"][0]["message"] == "Import warning 1"
    assert payload["result_warnings"][0]["chapter_number"] == 1
    assert payload["result_warnings"][4]["message"] == "Result warning 5"


def test_cli_status_prints_all_warnings_without_truncation_when_five_or_fewer(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _write_config(tmp_path)
    assert main(["import", str(FIXTURE_EPUB), "--book-id", "book-few", "--config", str(config)]) == 0
    assert main(["worker", "--once", "--config", str(config)]) == 0
    capsys.readouterr()

    app = build_application(settings=load_settings(config_path=str(config)))
    try:
        with app.unit_of_work.transaction() as tx:
            tx.documents.add_import_warnings(
                "book-few",
                (
                    BookImportWarning(
                        kind=ImportWarningKind.UNSUPPORTED_CONSTRUCT,
                        message="Single import note",
                    ),
                ),
            )
    finally:
        asyncio.run(app.aclose())

    assert main(["status", "book-few", "--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert "Warnings: 1" in out
    assert "- [import:unsupported_construct]: Single import note" in out
    assert "... and" not in out


def test_cli_diagnostics_summary_json_text_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`linguary diagnostics summary <book_id> [--json]` reports rejections (including attempt=1), IPA, roots, and errors."""
    config = _write_config(tmp_path)
    assert main(["import", str(FIXTURE_EPUB), "--book-id", "book-diag-sum", "--config", str(config)]) == 0
    assert main(["worker", "--once", "--config", str(config)]) == 0
    capsys.readouterr()

    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    cond_id = str(uuid4())
    root_id = str(uuid4())
    app = build_application(settings=load_settings(config_path=str(config)))
    try:
        with app.unit_of_work.transaction() as tx:
            doc = tx.documents.get("book-diag-sum")
            assert doc is not None
            sec = doc.ordered_sections[0]
            blk = next(b for b in sec.ordered_blocks if len(b.text.strip()) >= 5)
            word_end = blk.text.find(" ")
            if word_end <= 0:
                word_end = len(blk.text)
            word = blk.text[:word_end]

            run = ProcessingRun(
                id="run-diag",
                book_id="book-diag-sum",
                status=ProcessingRunStatus.ACTIVE,
                glossary_snapshot=GlossarySnapshot(),
                llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="m1"),
            )
            tx.runs.add(run)
            tx.results.replace_results(
                run.id,
                (
                    BlockProcessingResult(
                        block_id=blk.id,
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Перевод блока.",
                        warnings=(ResultWarning(ResultWarningKind.QUALITY, "Проверь имя"),),
                        pronunciation_assistances=(
                            PronunciationAssistance(
                                anchor=SourceAnchor(blk.id, 0, word_end, word),
                                form=word,
                                ipa="test",
                                variant="uk",
                                hint_id="ipa-1",
                                evidence=PronunciationEvidence(
                                    source_id="synthetic",
                                    source_version="v1",
                                    entry_id="e1",
                                    sense_id="s1",
                                    part_of_speech="noun",
                                    dictionary_form=word,
                                    dictionary_ipa="test",
                                    attribution="Test",
                                ),
                            ),
                        ),
                    ),
                ),
            )
            # 1 succeeded call + 1 validation rejection on attempt=1 (must be counted!)
            tx.llm_calls.add(
                LLMCallLog(
                    id="call-ok",
                    book_id="book-diag-sum",
                    stage=LLMCallStage.TRANSLATION_UNIT,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=100,
                    attempt=1,
                    success=True,
                )
            )
            tx.llm_calls.add(
                LLMCallLog(
                    id="call-rej-att1",
                    book_id="book-diag-sum",
                    stage=LLMCallStage.TRANSLATION_UNIT,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=150,
                    attempt=1,
                    success=False,
                    error=TaskError(type=ErrorType.VALIDATION, message="glossary hint ungrounded"),
                )
            )
            tx.work.add_conditions(
                BookConditions(
                    id=cond_id,
                    book_id="book-diag-sum",
                    revision=1,
                    payload={"schema_version": 1, "versions": {"validators": 1}},
                    created_at=now,
                )
            )
            tx.work.add_root(
                RecoveryRoot(
                    id=root_id,
                    book_id="book-diag-sum",
                    conditions_id=cond_id,
                    root_key=str(uuid4()),
                    manifest={
                        "schema_version": 1,
                        "active_run_id": run.id,
                        "ordered_blocks": [blk.id],
                        "policy": {"max_calls": 4},
                    },
                    status="complete",
                    calls_used=2,
                )
            )
            tx.work.add_attempt(
                CallAttempt(
                    str(uuid4()),
                    "book-diag-sum",
                    state="accepted",
                    conditions_id=cond_id,
                    run_id=run.id,
                    root_id=root_id,
                )
            )
    finally:
        asyncio.run(app.aclose())

    monkeypatch.setattr(
        SqlAlchemyBlockResultRepository,
        "list_for_run",
        lambda self, run_id: (_ for _ in ()).throw(
            AssertionError("diagnostics summary must not call list_for_run")
        ),
    )

    # 1. JSON mode
    code_json = main(
        ["diagnostics", "summary", "book-diag-sum", "--json", "--config", str(config)]
    )
    assert code_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["book_id"] == "book-diag-sum"
    assert payload["run_id"] == "run-diag"
    assert payload["warnings_total"] == 1
    assert payload["import_warnings"] == []
    assert len(payload["result_warnings"]) == 1
    assert payload["result_warnings"][0]["message"] == "Проверь имя"
    assert payload["llm_calls_total"] == 2
    assert payload["llm_retries"] == 0
    assert payload["llm_validation_rejections"] == 1
    assert payload["llm_failed_by_stage"] == {"translation_unit": 1}
    assert payload["corrections"] == {
        "auto_applied": 0,
        "auto_rejected": 0,
        "awaiting_human": 0,
        "awaiting_human_candidates": [],
    }
    assert payload["ipa"] == {"db_total": 1, "blocks_with_ipa": 1}
    assert len(payload["recovery_roots"]) == 1
    assert payload["recovery_roots"][0]["root_id"] == root_id
    assert payload["recovery_roots"][0]["has_unknown_or_sent_attempts"] is False

    # 2. Pretty JSON mode
    code_pretty = main(
        ["diagnostics", "summary", "book-diag-sum", "--pretty", "--config", str(config)]
    )
    assert code_pretty == 0
    pretty_out = capsys.readouterr().out
    assert "\n  " in pretty_out
    assert json.loads(pretty_out)["llm_validation_rejections"] == 1

    # 3. Human-readable text mode
    code_text = main(["diagnostics", "summary", "book-diag-sum", "--config", str(config)])
    assert code_text == 0
    text_out = capsys.readouterr().out
    assert "Book: book-diag-sum" in text_out
    assert "Warnings: 1 (import=0, result=1)" in text_out
    assert "Проверь имя" in text_out
    assert "LLM calls: 2 (retries=0, rejections=1)" in text_out
    assert "LLM failed by stage: translation_unit=1" in text_out
    assert "IPA: db_total=1, blocks_with_ipa=1" in text_out
    assert f"- {root_id}" in text_out

    # 4. Missing book error handling (JSON + text)
    code_missing_json = main(
        ["diagnostics", "summary", "no-such-book", "--json", "--config", str(config)]
    )
    err_json = capsys.readouterr()
    assert code_missing_json == 1
    assert json.loads(err_json.err)["detail"]["reason_code"] == "error"

    code_missing_text = main(
        ["diagnostics", "summary", "no-such-book", "--config", str(config)]
    )
    err_text = capsys.readouterr()
    assert code_missing_text == 1
    assert err_text.err.strip() != ""
