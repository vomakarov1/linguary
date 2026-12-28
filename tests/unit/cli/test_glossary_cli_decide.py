"""Unit tests for CLI `glossary decide` and `glossary note` subcommands (WS-4.1)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from linguary.adapters.config import load_settings
from linguary.application.ports.persistence import BookRecord
from linguary.cli import app as cli_app
from linguary.composition import build_application
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    ConceptType,
    CoverageStatus,
    DocumentBlock,
    DocumentSection,
    GlossaryCandidate,
    SourceReference,
    TreatmentPlan,
    TreatmentPlanItem,
)


def _seed_glossary_book(
    tmp_path: Path,
    *,
    book_id: str = "book-cli-gl",
    status: BookStatus = BookStatus.GLOSSARY_REVIEW,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    data_root = tmp_path / "data"
    config_path = tmp_path / "linguary.toml"
    config_path.write_text(
        f'[storage]\ndata_root = "{data_root.as_posix()}"\n',
        encoding="utf-8",
    )
    settings = load_settings(config_path=str(config_path))
    app = build_application(settings=settings)
    block = DocumentBlock.create(
        document_id=book_id,
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="Hogwarts welcomed Harry Potter, Harry Potter, Harry Potter, Harry Potter, Harry Potter.",
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-1",
        document_id=book_id,
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(block,),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="CLI Glossary Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    analysis = ChapterAnalysis(
        id="an-1",
        section_id="sec-1",
        coverage_status=CoverageStatus.COMPLETE,
        chapter_summary="Harry arrives at Hogwarts.",
        translation_instructions="Keep consistent names.",
        treatment_plan=TreatmentPlan(
            section_id="sec-1",
            items=(TreatmentPlanItem(block_id=block.id, treatment=BlockTreatment.TRANSLATE),),
        ),
        glossary_candidates=(
            GlossaryCandidate(
                id="cand-harry",
                analysis_id="an-1",
                source_text="Harry Potter",
                type=ConceptType.PERSON,
                suggested_translation="Гарри Поттер",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
            GlossaryCandidate(
                id="cand-hogwarts",
                analysis_id="an-1",
                source_text="Hogwarts",
                type=ConceptType.PLACE,
                suggested_translation="Хогвартс",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
        ),
    )
    try:
        with app.unit_of_work.transaction() as tx:
            tx.books.add(
                BookRecord(
                    id=book_id,
                    metadata=doc.metadata,
                    source_language="en",
                    target_language="ru",
                    status=status,
                    source_epub_path=str(tmp_path / "book.epub"),
                    created_at=datetime.now(UTC),
                )
            )
            tx.documents.save(doc)
            tx.analyses.save(book_id, analysis)
    finally:
        asyncio.run(app.aclose())
    return config_path


def test_cli_glossary_decide_with_config_after_subcommand_and_json_fields(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _seed_glossary_book(tmp_path, book_id="book-decide")

    # 1. Decide first item using concept_id with --config AFTER subcommand.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-decide",
            "cand-harry",
            "--action",
            "correct",
            "--translation",
            "Харри Поттер",
            "--type",
            "person",
            "--note",
            "мужской род",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert code == 0
    first = json.loads(capsys.readouterr().out)
    assert first == {
        "book_id": "book-decide",
        "concept_id": "cand-harry",
        "source_text": "Harry Potter",
        "type": "person",
        "status": "approved",
        "translation": "Харри Поттер",
        "note": "мужской род",
        "pronunciation_ipa": None,
        "pending_remaining": 1,
        "book_status": "GLOSSARY_REVIEW",
    }

    # 2. Decide second item via --source -> transitions book to ready_to_process.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-decide",
            "--source",
            "Hogwarts",
            "--action",
            "lock",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert code == 0
    second = json.loads(capsys.readouterr().out)
    assert second["book_id"] == "book-decide"
    assert isinstance(second["concept_id"], str) and second["concept_id"]
    assert second["source_text"] == "Hogwarts"
    assert second["type"] == "place"
    assert second["status"] == "locked"
    assert second["translation"] == "Хогвартс"
    assert second["note"] == ""
    assert second["pending_remaining"] == 0
    assert second["book_status"] == "READY_TO_PROCESS"

    # 3. Repeated call in READY_TO_PROCESS remains editable and succeeds cleanly.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-decide",
            "cand-harry",
            "--action",
            "accept",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert code == 0
    repeated = json.loads(capsys.readouterr().out)
    assert repeated["concept_id"] == "cand-harry"
    assert repeated["status"] == "approved"
    assert repeated["translation"] == "Гарри Поттер"
    assert repeated["pending_remaining"] == 0
    assert repeated["book_status"] == "READY_TO_PROCESS"


def test_cli_glossary_decide_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _seed_glossary_book(tmp_path, book_id="book-codes")

    # Missing both concept_id and --source -> explicit exit code 2.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-codes",
            "--action",
            "accept",
            "--config",
            str(config_path),
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert err.strip() != ""

    # --action correct without --translation -> business error exit code 1.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-codes",
            "cand-harry",
            "--action",
            "correct",
            "--config",
            str(config_path),
        ]
    )
    assert code == 1
    assert capsys.readouterr().err.strip() != ""

    # Unknown concept_id -> exit code 1.
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-codes",
            "no-such-concept",
            "--action",
            "accept",
            "--config",
            str(config_path),
        ]
    )
    assert code == 1
    assert capsys.readouterr().err.strip() != ""

    # Non-editable book status -> exit code 1.
    locked_config = _seed_glossary_book(
        tmp_path / "locked",
        book_id="book-processing",
        status=BookStatus.PROCESSING,
    )
    code = cli_app.main(
        [
            "glossary",
            "decide",
            "book-processing",
            "cand-harry",
            "--action",
            "accept",
            "--config",
            str(locked_config),
        ]
    )
    assert code == 1
    assert capsys.readouterr().err.strip() != ""


def test_cli_glossary_note_sets_and_clears_note_with_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _seed_glossary_book(tmp_path, book_id="book-note")

    # Set note with --config AFTER subcommand.
    code = cli_app.main(
        [
            "glossary",
            "note",
            "book-note",
            "cand-harry",
            "--note",
            "сохранять фамилию Поттер",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "book_id": "book-note",
        "concept_id": "cand-harry",
        "source_text": "Harry Potter",
        "type": "person",
        "status": "approved",
        "translation": "Гарри Поттер",
        "note": "сохранять фамилию Поттер",
        "book_status": "GLOSSARY_REVIEW",
    }

    # Clear note with --note "".
    code = cli_app.main(
        [
            "glossary",
            "note",
            "book-note",
            "cand-harry",
            "--note",
            "",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert code == 0
    cleared = json.loads(capsys.readouterr().out)
    assert cleared["concept_id"] == "cand-harry"
    assert cleared["note"] == ""
    assert cleared["book_status"] == "GLOSSARY_REVIEW"


def _seed_noted_glossary_book(tmp_path: Path, *, book_id: str = "book-mr2") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    data_root = tmp_path / "data"
    config_path = tmp_path / "linguary.toml"
    config_path.write_text(
        f'[storage]\ndata_root = "{data_root.as_posix()}"\n',
        encoding="utf-8",
    )
    settings = load_settings(config_path=str(config_path))
    app = build_application(settings=settings)
    block = DocumentBlock.create(
        document_id=book_id,
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text="Privet Drive and Hogwarts welcomed Harry Potter " * 5,
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-1",
        document_id=book_id,
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(block,),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="MR2 Glossary Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    analysis = ChapterAnalysis(
        id="an-1",
        section_id="sec-1",
        coverage_status=CoverageStatus.COMPLETE,
        chapter_summary="Summary.",
        translation_instructions="Keep consistent names.",
        treatment_plan=TreatmentPlan(
            section_id="sec-1",
            items=(TreatmentPlanItem(block_id=block.id, treatment=BlockTreatment.TRANSLATE),),
        ),
        glossary_candidates=(
            GlossaryCandidate(
                id="cand-privet",
                analysis_id="an-1",
                source_text="Privet Drive",
                type=ConceptType.PLACE,
                suggested_translation="Привит-драйв",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
                note="мужской род",
            ),
            GlossaryCandidate(
                id="cand-harry",
                analysis_id="an-1",
                source_text="Harry Potter",
                type=ConceptType.PERSON,
                suggested_translation="Гарри Поттер",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
                note="мужской род",
            ),
            GlossaryCandidate(
                id="cand-hogwarts",
                analysis_id="an-1",
                source_text="Hogwarts",
                type=ConceptType.PLACE,
                suggested_translation="Хогвартс",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
                note="школа волшебства",
            ),
        ),
    )
    try:
        with app.unit_of_work.transaction() as tx:
            tx.books.add(
                BookRecord(
                    id=book_id,
                    metadata=doc.metadata,
                    source_language="en",
                    target_language="ru",
                    status=BookStatus.GLOSSARY_REVIEW,
                    source_epub_path=str(tmp_path / "book.epub"),
                    created_at=datetime.now(UTC),
                )
            )
            tx.documents.save(doc)
            tx.analyses.save(book_id, analysis)
    finally:
        asyncio.run(app.aclose())
    return config_path


def test_cli_glossary_correct_clears_stale_note_and_list_shows_active_translation_and_note(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _seed_noted_glossary_book(tmp_path, book_id="book-list-mr2")

    # Correct Privet Drive without --note -> stale suggested_note ("мужской род") is cleared.
    rc = cli_app.main(
        [
            "glossary",
            "decide",
            "book-list-mr2",
            "cand-privet",
            "--action",
            "correct",
            "--translation",
            "Тисовая улица",
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert rc == 0
    decided = json.loads(capsys.readouterr().out)
    assert decided["translation"] == "Тисовая улица"
    assert decided["note"] == ""

    # glossary list --json exposes active `translation` & `note` while keeping suggested_* fields.
    assert (
        cli_app.main(
            ["glossary", "list", "book-list-mr2", "--config", str(config_path), "--json"]
        )
        == 0
    )
    listed = json.loads(capsys.readouterr().out)
    by_source = {item["source_text"]: item for item in listed["items"]}
    assert by_source["Privet Drive"]["translation"] == "Тисовая улица"
    assert by_source["Privet Drive"]["suggested_translation"] == "Привит-драйв"
    assert by_source["Privet Drive"]["note"] == ""
    assert by_source["Privet Drive"]["suggested_note"] == "мужской род"
    assert by_source["Harry Potter"]["translation"] == "Гарри Поттер"
    assert by_source["Harry Potter"]["note"] == "мужской род"

    # Text output shows corrected translation without stale note, and shows active note for others.
    assert cli_app.main(["glossary", "list", "book-list-mr2", "--config", str(config_path)]) == 0
    text_out = capsys.readouterr().out
    assert "- cand-privet: Privet Drive -> Тисовая улица (approved)\n" in text_out
    assert "Privet Drive -> Привит-драйв" not in text_out
    assert "- cand-harry: Harry Potter -> Гарри Поттер (pending) [review] — мужской род" in text_out


def test_cli_glossary_apply_batch_from_file_stdin_and_atomic_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import io

    config_path = _seed_noted_glossary_book(tmp_path, book_id="book-batch")

    # 1. Invalid element #2 rolls back entire SQLite transaction (item #1 is NOT saved).
    bad_file = tmp_path / "bad_batch.json"
    bad_file.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "concept_id": "cand-privet",
                        "action": "correct",
                        "translation": "Тисовая улица",
                    },
                    {
                        "concept_id": "missing-concept",
                        "action": "accept",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc_bad = cli_app.main(
        [
            "glossary",
            "apply",
            "book-batch",
            "--file",
            str(bad_file),
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert rc_bad == 1
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["detail"]["reason_code"] == "error"

    assert (
        cli_app.main(["glossary", "list", "book-batch", "--config", str(config_path), "--json"])
        == 0
    )
    after_bad = json.loads(capsys.readouterr().out)
    assert after_bad["pending"] == 3
    privet_after_bad = next(
        it for it in after_bad["items"] if it["source_text"] == "Privet Drive"
    )
    assert privet_after_bad["is_decided"] is False
    assert privet_after_bad["translation"] == "Привит-драйв"

    # 2. Valid batch via --file (list format) covering correct, note, lock, and skip.
    good_file = tmp_path / "good_batch.json"
    good_file.write_text(
        json.dumps(
            [
                {
                    "concept_id": "cand-privet",
                    "action": "correct",
                    "translation": "Тисовая улица",
                },
                {
                    "source_text": "Harry Potter",
                    "action": "accept",
                },
                {
                    "source_text": "Harry Potter",
                    "action": "note",
                    "note": "главный герой",
                },
                {
                    "concept_id": "cand-hogwarts",
                    "action": "lock",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc_good = cli_app.main(
        [
            "glossary",
            "apply",
            "book-batch",
            "--file",
            str(good_file),
            "--config",
            str(config_path),
            "--json",
        ]
    )
    assert rc_good == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["book_id"] == "book-batch"
    assert applied["applied_count"] == 4
    assert applied["pending_remaining"] == 0
    assert applied["book_status"] == "READY_TO_PROCESS"
    assert applied["items"][0]["translation"] == "Тисовая улица"
    assert applied["items"][0]["note"] == ""
    assert applied["items"][2]["note"] == "главный герой"
    assert applied["items"][3]["status"] == "locked"

    # 3. Stdin (`--file -`) with `{"items": [...]}` object format and text output.
    stdin_payload = json.dumps(
        {"items": [{"concept_id": "cand-privet", "action": "note", "note": "женский род"}]},
        ensure_ascii=False,
    )
    monkeypatch.setattr(cli_app.sys, "stdin", io.StringIO(stdin_payload))
    rc_stdin = cli_app.main(
        ["glossary", "apply", "book-batch", "--file", "-", "--config", str(config_path)]
    )
    assert rc_stdin == 0
    text_out = capsys.readouterr().out
    assert "Applied: 1" in text_out
    assert "Privet Drive -> Тисовая улица (approved) — женский род" in text_out

    # 4. Schema validation errors return exit code 1.
    invalid_schema = tmp_path / "invalid_schema.json"
    invalid_schema.write_text(
        json.dumps([{"concept_id": "cand-privet", "action": "note"}]), encoding="utf-8"
    )
    assert (
        cli_app.main(
            [
                "glossary",
                "apply",
                "book-batch",
                "--file",
                str(invalid_schema),
                "--config",
                str(config_path),
            ]
        )
        == 1
    )
    assert "note" in capsys.readouterr().err


def _seed_ipa_glossary_book(tmp_path: Path, *, book_id: str = "book-ipa-cli") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    data_root = tmp_path / "data"
    config_path = tmp_path / "linguary.toml"
    config_path.write_text(
        f'[storage]\ndata_root = "{data_root.as_posix()}"\n',
        encoding="utf-8",
    )
    settings = load_settings(config_path=str(config_path))
    app = build_application(settings=settings)
    names = ("McGonagall", "Hagrid", "Gryffindor", "Dumbledore")
    block = DocumentBlock.create(
        document_id=book_id,
        section_id="sec-1",
        type=BlockType.PARAGRAPH,
        order=0,
        text=" ".join(name for name in names for _ in range(5)) + ".",
        source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
    )
    section = DocumentSection(
        id="sec-1",
        document_id=book_id,
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=(block,),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="IPA Glossary Book", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(section,),
    )
    analysis = ChapterAnalysis(
        id="an-1",
        section_id="sec-1",
        coverage_status=CoverageStatus.COMPLETE,
        chapter_summary="Summary.",
        translation_instructions="Keep names consistent.",
        treatment_plan=TreatmentPlan(
            section_id="sec-1",
            items=(TreatmentPlanItem(block_id=block.id, treatment=BlockTreatment.TRANSLATE),),
        ),
        glossary_candidates=(
            GlossaryCandidate(
                id="cand-mcg",
                analysis_id="an-1",
                source_text="McGonagall",
                type=ConceptType.PERSON,
                suggested_translation="Макгонагалл",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
            GlossaryCandidate(
                id="cand-hag",
                analysis_id="an-1",
                source_text="Hagrid",
                type=ConceptType.PERSON,
                suggested_translation="Хагрид",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
            GlossaryCandidate(
                id="cand-gryf",
                analysis_id="an-1",
                source_text="Gryffindor",
                type=ConceptType.ORGANIZATION,
                suggested_translation="Гриффиндор",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
            GlossaryCandidate(
                id="cand-dumb",
                analysis_id="an-1",
                source_text="Dumbledore",
                type=ConceptType.PERSON,
                suggested_translation="Дамблдор",
                confidence=0.95,
                model_flagged_review=True,
                requires_review=True,
            ),
        ),
    )
    try:
        with app.unit_of_work.transaction() as tx:
            tx.books.add(
                BookRecord(
                    id=book_id,
                    metadata=doc.metadata,
                    source_language="en",
                    target_language="ru",
                    status=BookStatus.GLOSSARY_REVIEW,
                    source_epub_path=str(tmp_path / "book.epub"),
                    created_at=datetime.now(UTC),
                )
            )
            tx.documents.save(doc)
            tx.analyses.save(book_id, analysis)
    finally:
        asyncio.run(app.aclose())
    return config_path


def test_cli_glossary_ipa_decide_apply_list_and_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = _seed_ipa_glossary_book(tmp_path)

    # 1. Valid IPA via `glossary decide --action accept --ipa`.
    rc = cli_app.main(
        [
            "glossary", "decide", "book-ipa-cli", "cand-mcg",
            "--action", "accept", "--ipa", "/məˈɡɒnəɡəl/",
            "--config", str(config_path), "--json",
        ]
    )
    assert rc == 0
    decided = json.loads(capsys.readouterr().out)
    assert decided["pronunciation_ipa"] == "/məˈɡɒnəɡəl/"

    # Repeated decide without --ipa preserves saved IPA.
    rc = cli_app.main(
        [
            "glossary", "decide", "book-ipa-cli", "cand-mcg",
            "--action", "lock", "--config", str(config_path), "--json",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["pronunciation_ipa"] == "/məˈɡɒnəɡəl/"

    # 2. Invalid IPA (foreign symbol, stressed_schwa, spaces) and --ipa on skip are rejected.
    for bad_ipa in ("/bɑːx/", "/əˈhəm/", "   ", "/mə ɡɒnəɡəl/"):
        rc_bad = cli_app.main(
            [
                "glossary", "decide", "book-ipa-cli", "cand-hag",
                "--action", "accept", "--ipa", bad_ipa,
                "--config", str(config_path),
            ]
        )
        assert rc_bad == 1
        assert capsys.readouterr().err.strip() != ""

    rc_skip = cli_app.main(
        [
            "glossary", "decide", "book-ipa-cli", "cand-hag",
            "--action", "skip", "--ipa", "/ˈhæɡrɪd/",
            "--config", str(config_path),
        ]
    )
    assert rc_skip == 1
    assert "skip" in capsys.readouterr().err

    # 3. `glossary apply --file` rolls back atomically on invalid IPA, then succeeds for all 4 names.
    bad_batch = tmp_path / "bad_ipa_batch.json"
    bad_batch.write_text(
        json.dumps([
            {"concept_id": "cand-hag", "action": "accept", "ipa": "/ˈhæɡrɪd/"},
            {"concept_id": "cand-gryf", "action": "accept", "ipa": "/əˈhəm/"},
        ]),
        encoding="utf-8",
    )
    assert (
        cli_app.main(
            ["glossary", "apply", "book-ipa-cli", "--file", str(bad_batch), "--config", str(config_path)]
        )
        == 1
    )
    assert capsys.readouterr().err.strip() != ""

    # Confirm Hagrid stayed undecided after failed batch.
    assert (
        cli_app.main(["glossary", "list", "book-ipa-cli", "--config", str(config_path), "--json"])
        == 0
    )
    by_source = {
        it["source_text"]: it for it in json.loads(capsys.readouterr().out)["items"]
    }
    assert by_source["Hagrid"]["is_decided"] is False
    assert by_source["Hagrid"]["pronunciation_ipa"] is None

    good_batch = tmp_path / "good_ipa_batch.json"
    good_batch.write_text(
        json.dumps([
            {"source_text": "McGonagall", "action": "lock", "ipa": "/məˈɡɒnəɡəl/"},
            {"source_text": "Hagrid", "action": "accept", "ipa": "ˈhæɡrɪd"},
            {"source_text": "Gryffindor", "action": "accept", "ipa": "/ˈɡrɪfɪndɔː/"},
            {"source_text": "Dumbledore", "action": "accept", "ipa": "/ˈdʌmbəldɔː/"},
        ]),
        encoding="utf-8",
    )
    assert (
        cli_app.main(
            [
                "glossary", "apply", "book-ipa-cli", "--file", str(good_batch),
                "--config", str(config_path), "--json",
            ]
        )
        == 0
    )
    applied = json.loads(capsys.readouterr().out)
    assert applied["applied_count"] == 4
    assert applied["book_status"] == "READY_TO_PROCESS"
    assert {it["source_text"]: it["pronunciation_ipa"] for it in applied["items"]} == {
        "McGonagall": "/məˈɡɒnəɡəl/",
        "Hagrid": "/ˈhæɡrɪd/",
        "Gryffindor": "/ˈɡrɪfɪndɔː/",
        "Dumbledore": "/ˈdʌmbəldɔː/",
    }

    # 4. `glossary list` exposes `pronunciation_ipa` in both JSON and text output.
    assert (
        cli_app.main(["glossary", "list", "book-ipa-cli", "--config", str(config_path), "--json"])
        == 0
    )
    listed = json.loads(capsys.readouterr().out)
    assert {it["source_text"]: it["pronunciation_ipa"] for it in listed["items"]} == {
        "McGonagall": "/məˈɡɒnəɡəl/",
        "Hagrid": "/ˈhæɡrɪd/",
        "Gryffindor": "/ˈɡrɪfɪndɔː/",
        "Dumbledore": "/ˈdʌmbəldɔː/",
    }

    assert cli_app.main(["glossary", "list", "book-ipa-cli", "--config", str(config_path)]) == 0
    text_out = capsys.readouterr().out
    assert "McGonagall -> Макгонагалл (locked) /məˈɡɒnəɡəl/" in text_out
    assert "Hagrid -> Хагрид (approved) /ˈhæɡrɪd/" in text_out
    assert "Gryffindor -> Гриффиндор (approved) /ˈɡrɪfɪndɔː/" in text_out
    assert "Dumbledore -> Дамблдор (approved) /ˈdʌmbəldɔː/" in text_out

    # 5. `--ipa ""` clears IPA cleanly.
    assert (
        cli_app.main(
            [
                "glossary", "decide", "book-ipa-cli", "--source", "Hagrid",
                "--action", "accept", "--ipa", "",
                "--config", str(config_path), "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["pronunciation_ipa"] is None


def test_cli_glossary_decide_rejects_ipa_for_multiword_term_diagon_alley(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """MR 5b blocker 2: CLI rejects --ipa on multi-word terms like 'Diagon Alley'."""
    config_path = _seed_glossary_book(tmp_path / "multiword", book_id="book-multi")
    settings = load_settings(config_path=str(config_path))
    app = build_application(settings=settings)
    try:
        with app.unit_of_work.transaction() as tx:
            existing = tx.analyses.list_for_book("book-multi")[0]
            tx.analyses.save(
                "book-multi",
                ChapterAnalysis(
                    id=existing.id,
                    section_id=existing.section_id,
                    coverage_status=existing.coverage_status,
                    chapter_summary=existing.chapter_summary,
                    translation_instructions=existing.translation_instructions,
                    treatment_plan=existing.treatment_plan,
                    glossary_candidates=(
                        *existing.glossary_candidates,
                        GlossaryCandidate(
                            id="cand-diagon",
                            analysis_id=existing.id,
                            source_text="Diagon Alley",
                            type=ConceptType.PLACE,
                            suggested_translation="Косой переулок",
                            confidence=0.95,
                            model_flagged_review=True,
                            requires_review=True,
                        ),
                    ),
                ),
            )
    finally:
        asyncio.run(app.aclose())

    rc = cli_app.main(
        [
            "glossary", "decide", "book-multi", "--source", "Diagon Alley",
            "--action", "accept", "--ipa", "/daɪˈæɡən/",
            "--config", str(config_path),
        ]
    )
    assert rc == 1
    assert "однословных" in capsys.readouterr().err

    # Empty --ipa "" (clear) is still accepted for multi-word terms.
    rc_clear = cli_app.main(
        [
            "glossary", "decide", "book-multi", "--source", "Diagon Alley",
            "--action", "accept", "--ipa", "",
            "--config", str(config_path), "--json",
        ]
    )
    assert rc_clear == 0
    assert json.loads(capsys.readouterr().out)["pronunciation_ipa"] is None


def test_cli_glossary_list_full_and_apply_source_alias(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """WS-2.5: `glossary list --full` shows untruncated notes and `glossary apply --file` accepts `source` alias."""
    config_path = _seed_noted_glossary_book(tmp_path / "ux", book_id="book-ux")
    long_note = (
        "Очень подробная переводческая заметка для проверки вывода целиком без обрезки "
        "после восьмидесяти символов — КОНЕЦ_ЗАМЕТКИ"
    )
    assert len(long_note) > 80

    # Apply via `"source"` alias (both decision and note actions).
    batch_file = tmp_path / "source_alias_batch.json"
    batch_file.write_text(
        json.dumps([
            {"source": "Harry Potter", "action": "accept", "note": long_note},
            {"source": "Privet Drive", "action": "lock"},
            {"source": "Hogwarts", "action": "accept"},
            {"source": "Hogwarts", "action": "note", "note": "Школа чародейства"},
        ]),
        encoding="utf-8",
    )
    rc = cli_app.main(
        [
            "glossary", "apply", "book-ux", "--file", str(batch_file),
            "--config", str(config_path), "--json",
        ]
    )
    assert rc == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["applied_count"] == 4
    assert applied["book_status"] == "READY_TO_PROCESS"

    # Default `glossary list` truncates >80-char notes with ellipsis.
    assert cli_app.main(["glossary", "list", "book-ux", "--config", str(config_path)]) == 0
    short_out = capsys.readouterr().out
    assert "КОНЕЦ_ЗАМЕТКИ" not in short_out
    assert "…" in short_out

    # `glossary list --full` prints the complete note untruncated.
    assert cli_app.main(["glossary", "list", "book-ux", "--full", "--config", str(config_path)]) == 0
    full_out = capsys.readouterr().out
    assert long_note in full_out
    assert "Школа чародейства" in full_out

    # Invalid non-string `"source"` fails cleanly.
    bad_alias = tmp_path / "bad_source_alias.json"
    bad_alias.write_text(json.dumps([{"source": 42, "action": "accept"}]), encoding="utf-8")
    assert (
        cli_app.main(
            ["glossary", "apply", "book-ux", "--file", str(bad_alias), "--config", str(config_path)]
        )
        == 1
    )
    assert capsys.readouterr().err.strip() != ""


