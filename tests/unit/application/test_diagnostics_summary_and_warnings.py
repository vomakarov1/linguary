"""Unit and SQLite tests for lightweight warning queries, BookOverview warnings, and Diagnostics.summary (MR E4)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import event

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.repositories import SqlAlchemyBlockResultRepository
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.application.book_overview import (
    BookNotFoundError,
    book_overview,
    book_warnings,
)
from linguary.application.diagnostics import Diagnostics
from linguary.application.ports.persistence import BlockResultRepository, BookRecord
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BlockType,
    BookImportWarning,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    ErrorType,
    GlossarySnapshot,
    ImportWarningKind,
    LLMCallLog,
    LLMCallStage,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    ProcessingTask,
    ResultWarning,
    ResultWarningKind,
    SourceReference,
    SupportStatus,
    TaskError,
    TaskStatus,
    TaskType,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import SourceAnchor, canonical_sha
from linguary.domain.correction import (
    CORRECTION_POLICY_VERSION_V2,
    CorrectionCandidate,
)
from linguary.domain.pronunciation import PronunciationAssistance, PronunciationEvidence
from linguary.domain.recovery import CallAttempt, RecoveryRoot


def _make_document(book_id: str = "book-1") -> CanonicalDocument:
    sec1 = DocumentSection(
        id="sec-1",
        document_id=book_id,
        order=0,
        title="Chapter 1",
        source_resource_path="ch1.xhtml",
        blocks=(
            DocumentBlock(
                id="blk-1",
                section_id="sec-1",
                order=0,
                type=BlockType.PARAGRAPH,
                text="Colonel yawned loudly.",
                support_status=SupportStatus.SUPPORTED,
                source_reference=SourceReference("ch1.xhtml", "/html/body/p[1]"),
            ),
            DocumentBlock(
                id="blk-2",
                section_id="sec-1",
                order=1,
                type=BlockType.PARAGRAPH,
                text="Although quiet, he laughed.",
                support_status=SupportStatus.SUPPORTED,
                source_reference=SourceReference("ch1.xhtml", "/html/body/p[2]"),
            ),
        ),
    )
    sec2 = DocumentSection(
        id="sec-2",
        document_id=book_id,
        order=1,
        title="Chapter 2",
        source_resource_path="ch2.xhtml",
        blocks=(
            DocumentBlock(
                id="blk-3",
                section_id="sec-2",
                order=0,
                type=BlockType.PARAGRAPH,
                text="Third paragraph without hints.",
                support_status=SupportStatus.SUPPORTED,
                source_reference=SourceReference("ch2.xhtml", "/html/body/p[1]"),
            ),
        ),
    )
    return CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Sample", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec2),
    )


def _book_record(
    book_id: str = "book-1", *, status: BookStatus = BookStatus.COMPLETED
) -> BookRecord:
    return BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Sample", authors=("Author",)),
        source_language="en",
        target_language="ru",
        status=status,
        source_epub_path="/tmp/book.epub",
        created_at=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
    )


def _run(
    run_id: str = "run-1",
    book_id: str = "book-1",
    status: ProcessingRunStatus = ProcessingRunStatus.ACTIVE,
) -> ProcessingRun:
    return ProcessingRun(
        id=run_id,
        book_id=book_id,
        status=status,
        glossary_snapshot=GlossarySnapshot(entries=()),
        llm_settings_snapshot=LLMSettingsSnapshot(
            provider="openai",
            model="gpt-test",
            temperature=0.2,
            max_output_tokens=4096,
        ),
    )


def _ipa(block_id: str, start: int, end: int, form: str, ipa: str, hint_id: str) -> PronunciationAssistance:
    return PronunciationAssistance(
        anchor=SourceAnchor(block_id, start, end, form),
        form=form,
        ipa=ipa,
        variant="uk",
        hint_id=hint_id,
        evidence=PronunciationEvidence(
            source_id="synthetic",
            source_version="v1",
            entry_id=f"entry-{hint_id}",
            sense_id="s1",
            part_of_speech="noun",
            dictionary_form=form,
            dictionary_ipa=ipa,
            attribution="Test",
        ),
    )


def _make_candidate(
    *,
    tx,
    book_id: str,
    run_id: str,
    cond_id: str,
    section_id: str,
    block_id: str,
    attempt_id: str,
    state: str,
    review_reason: str | None = None,
) -> CorrectionCandidate:
    input_sha = "a" * 64
    source_binding = None
    fp = canonical_sha({"input_sha256": input_sha, "source_result_binding": source_binding})
    gen = tx.work.observe_correction_input(run_id, block_id, fp)
    cand_id = f"cand-{state}-{block_id}"
    payload = {
        "schema_version": 1,
        "book_id": book_id,
        "run_id": run_id,
        "conditions_id": cond_id,
        "section_id": section_id,
        "block_id": block_id,
        "input_sha256": input_sha,
        "input_generation": gen,
        "group_id": attempt_id,
        "proposal_attempt_id": attempt_id,
        "source_binding": source_binding,
        "evidence_valid": False if state == "awaiting_human" else True,
    }
    initial_state = "awaiting_human" if state == "awaiting_human" else "awaiting_review"
    initial_review = (
        {"verdict": "uncertain", "reason": review_reason}
        if state == "awaiting_human" and review_reason is not None
        else ({"verdict": "uncertain"} if state == "awaiting_human" else None)
    )
    cand = CorrectionCandidate(
        candidate_id=cand_id,
        run_id=run_id,
        book_id=book_id,
        section_id=section_id,
        block_id=block_id,
        conditions_id=cond_id,
        group_id=attempt_id,
        proposal_attempt_id=attempt_id,
        input_generation=gen,
        input_sha256=input_sha,
        proposal_sha256=canonical_sha(payload),
        state=initial_state,
        payload=payload,
        review=initial_review,
    )
    tx.work.add_correction_candidates((cand,))
    if state in {"auto_applied", "auto_rejected"}:
        review_att_id = str(uuid4())
        tx.work.add_attempt(
            CallAttempt(
                review_att_id,
                book_id,
                state="accepted",
                conditions_id=cond_id,
                run_id=run_id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction_review",
                    "policy_version": CORRECTION_POLICY_VERSION_V2,
                    "ordered_block_ids": [block_id],
                },
            )
        )
        if state == "auto_applied":
            review_payload = {
                "candidate_id": cand_id,
                "proposal_sha256": cand.proposal_sha256,
                "verdict": "confirmed",
                "error_supported": True,
                "evidence_valid": True,
                "minimal": True,
                "no_semantic_loss": True,
                "reason": "auto",
            }
        else:
            review_payload = {
                "candidate_id": cand_id,
                "proposal_sha256": cand.proposal_sha256,
                "verdict": "rejected",
                "error_supported": False,
                "evidence_valid": True,
                "reason": "auto",
            }
        tx.work.record_correction_verdict(
            cand_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=input_sha,
            review_attempt_id=review_att_id,
            review=review_payload,
            state=state,
        )
    elif state == "stale":
        tx.work.stale_correction_candidates(run_id, candidate_ids=(cand_id,))
    return cand


def test_list_warnings_for_run_reads_only_result_warnings_and_isolates_runs(tmp_path) -> None:
    """`list_warnings_for_run` queries only `result_warnings` and isolates runs."""
    assert hasattr(BlockResultRepository, "list_warnings_for_run")
    assert hasattr(BlockResultRepository, "pronunciation_summary_for_run")

    engine = create_database_engine(tmp_path / "warnings.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        with uow.transaction() as tx:
            tx.books.add(_book_record())
            tx.documents.save(_make_document())
            tx.runs.add(_run("run-1", status=ProcessingRunStatus.ACTIVE))
            tx.runs.add(_run("run-old", status=ProcessingRunStatus.CANCELLED))
            # Insert blk-3 (ch2) before blk-1 (ch1) to verify ordering behavior.
            tx.results.replace_results(
                "run-1",
                (
                    BlockProcessingResult(
                        block_id="blk-3",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Третий.",
                        warnings=(ResultWarning(ResultWarningKind.QUALITY, "Предупреждение гл. 2"),),
                    ),
                    BlockProcessingResult(
                        block_id="blk-1",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Первый.",
                        warnings=(
                            ResultWarning(ResultWarningKind.REPETITION, "Повтор 1"),
                            ResultWarning(ResultWarningKind.DROPPED_BLOCK, "Повтор 2"),
                        ),
                        pronunciation_assistances=(
                            _ipa("blk-1", 0, 7, "Colonel", "ˈkɜːnəl", "h1"),
                            _ipa("blk-1", 8, 14, "yawned", "jɔːnd", "h2"),
                        ),
                    ),
                    BlockProcessingResult(
                        block_id="blk-2",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Второй.",
                        pronunciation_assistances=(
                            _ipa("blk-2", 0, 8, "Although", "ɔːlˈðəʊ", "h3"),
                        ),
                    ),
                ),
            )
            tx.results.replace_results(
                "run-old",
                (
                    BlockProcessingResult(
                        block_id="blk-1",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Старый.",
                        warnings=(ResultWarning(ResultWarningKind.QUALITY, "Из старого запуска"),),
                        pronunciation_assistances=(
                            _ipa("blk-1", 0, 7, "Colonel", "ˈkɜːnəl", "h-old"),
                        ),
                    ),
                ),
            )

        executed_sql: list[str] = []

        def _record_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
            executed_sql.append(statement)

        event.listen(engine, "before_cursor_execute", _record_sql)
        try:
            with uow.read_transaction() as tx:
                pairs = tx.results.list_warnings_for_run("run-1")
                empty_pairs = tx.results.list_warnings_for_run("run-missing")
        finally:
            event.remove(engine, "before_cursor_execute", _record_sql)

        assert len(pairs) == 3
        assert [bid for bid, _ in pairs] == ["blk-3", "blk-1", "blk-1"]
        assert [w.message for _, w in pairs] == [
            "Предупреждение гл. 2",
            "Повтор 1",
            "Повтор 2",
        ]
        assert empty_pairs == ()
        # Must strictly read ONLY `result_warnings` and never touch `block_results`.
        assert any("result_warnings" in sql for sql in executed_sql)
        assert not any("block_results" in sql for sql in executed_sql)

        with uow.read_transaction() as tx:
            assert tx.results.pronunciation_summary_for_run("run-1") == (3, 2)
            assert tx.results.pronunciation_summary_for_run("run-old") == (1, 1)
            assert tx.results.pronunciation_summary_for_run("run-missing") == (0, 0)
    finally:
        engine.dispose()


def test_book_overview_include_warnings_toggle_preserves_web_ui_fast_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`include_warnings=False` skips `list_warnings_for_run`; `include_warnings=True` loads warnings without `list_for_run`."""
    engine = create_database_engine(tmp_path / "ov_warnings.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        with uow.transaction() as tx:
            tx.books.add(_book_record())
            tx.documents.save(_make_document())
            tx.documents.add_import_warnings(
                "book-1",
                (
                    BookImportWarning(
                        kind=ImportWarningKind.DROPPED_BLOCK,
                        message="Пропущен блок при импорте.",
                        section_id="sec-1",
                    ),
                ),
            )
            tx.runs.add(_run("run-1"))
            tx.results.replace_results(
                "run-1",
                (
                    BlockProcessingResult(
                        block_id="blk-3",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Третий.",
                        warnings=(ResultWarning(ResultWarningKind.QUALITY, "Глава 2."),),
                    ),
                    BlockProcessingResult(
                        block_id="blk-1",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Первый.",
                        warnings=(ResultWarning(ResultWarningKind.REPETITION, "Глава 1."),),
                    ),
                ),
            )

        monkeypatch.setattr(
            SqlAlchemyBlockResultRepository,
            "list_for_run",
            lambda self, run_id: (_ for _ in ()).throw(
                AssertionError("list_for_run must never be called")
            ),
        )

        # 1. Default (Web UI polling): must NOT call list_warnings_for_run either.
        orig_list_warnings = SqlAlchemyBlockResultRepository.list_warnings_for_run
        list_warnings_calls: list[str] = []

        def _tracked_list_warnings(self, run_id: str):
            list_warnings_calls.append(run_id)
            return orig_list_warnings(self, run_id)

        monkeypatch.setattr(
            SqlAlchemyBlockResultRepository,
            "list_warnings_for_run",
            _tracked_list_warnings,
        )

        fast_overview = book_overview(uow, "book-1")
        assert list_warnings_calls == []
        assert fast_overview.warning_count == 3
        assert len(fast_overview.import_warnings) == 1
        assert fast_overview.result_warnings == ()

        # 2. With include_warnings=True: uses list_warnings_for_run and returns reading-ordered warnings.
        full_overview = book_overview(uow, "book-1", include_warnings=True)
        assert list_warnings_calls == ["run-1"]
        assert full_overview.warning_count == 3
        assert len(full_overview.import_warnings) == 1
        assert [
            (e.chapter_number, e.section_id, e.block_id, e.warning.message)
            for e in full_overview.result_warnings
        ] == [
            (1, "sec-1", "blk-1", "Глава 1."),
            (2, "sec-2", "blk-3", "Глава 2."),
        ]

        # 3. book_warnings matches 1:1 without calling list_for_run.
        bw = book_warnings(uow, "book-1")
        assert bw.import_warnings == full_overview.import_warnings
        assert bw.result_warnings == full_overview.result_warnings
    finally:
        engine.dispose()


def test_book_overview_include_warnings_falls_back_when_list_warnings_missing() -> None:
    """Partial repositories without `list_warnings_for_run` fall back cleanly under `include_warnings=True`."""
    doc = _make_document()
    book = _book_record()
    run = _run()
    results = (
        BlockProcessingResult(
            block_id="blk-1",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Первый.",
            warnings=(ResultWarning(ResultWarningKind.QUALITY, "Fallback warning."),),
        ),
    )
    tx = SimpleNamespace(
        books=SimpleNamespace(get=lambda _bid: book),
        documents=SimpleNamespace(get=lambda _bid: doc, import_warnings=lambda _bid: ()),
        analyses=SimpleNamespace(list_for_book=lambda _bid: ()),
        tasks=SimpleNamespace(list_for_book=lambda _bid: ()),
        runs=SimpleNamespace(active_for_book=lambda _bid: run),
        results=SimpleNamespace(
            count_for_run=lambda _rid: 1,
            block_ids_for_run=lambda _rid: frozenset({"blk-1"}),
            list_for_run=lambda _rid: results,
        ),
        llm_calls=SimpleNamespace(list_for_book=lambda _bid: ()),
        work=SimpleNamespace(
            latest_conditions=lambda _bid: None,
            list_roots=lambda _bid, run_id=None: (),
            list_reviews=lambda _bid: (),
        ),
    )

    class _StubUoW:
        @contextmanager
        def read_transaction(self):
            yield tx

        @contextmanager
        def transaction(self):
            yield tx

    overview = book_overview(_StubUoW(), "book-1", include_warnings=True)  # type: ignore[arg-type]
    assert overview.warning_count == 1
    assert len(overview.result_warnings) == 1
    assert overview.result_warnings[0].warning.message == "Fallback warning."
    assert overview.result_warnings[0].chapter_number == 1


def test_diagnostics_summary_full_sqlite_metrics_and_no_list_for_run(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Diagnostics.summary` aggregates warnings, LLM rejections/retries, corrections, IPA, and recovery roots without `list_for_run`."""
    engine = create_database_engine(tmp_path / "diag_summary.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    cond_id = str(uuid4())
    root_active_id = str(uuid4())
    root_superseded_id = str(uuid4())
    root_regen_id = str(uuid4())
    corr_att_id = str(uuid4())
    try:
        with uow.transaction() as tx:
            tx.books.add(_book_record())
            tx.documents.save(_make_document())
            tx.documents.add_import_warnings(
                "book-1",
                (
                    BookImportWarning(
                        kind=ImportWarningKind.TOC_MISMATCH,
                        message="TOC differs.",
                        section_id="sec-1",
                    ),
                ),
            )
            tx.runs.add(_run("run-1", status=ProcessingRunStatus.ACTIVE))
            tx.runs.add(_run("run-old", status=ProcessingRunStatus.CANCELLED))
            tx.results.replace_results(
                "run-1",
                (
                    BlockProcessingResult(
                        block_id="blk-1",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Первый.",
                        warnings=(ResultWarning(ResultWarningKind.QUALITY, "Note check."),),
                        pronunciation_assistances=(
                            _ipa("blk-1", 0, 7, "Colonel", "ˈkɜːnəl", "h1"),
                            _ipa("blk-1", 8, 14, "yawned", "jɔːnd", "h2"),
                        ),
                    ),
                    BlockProcessingResult(
                        block_id="blk-2",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Второй.",
                        pronunciation_assistances=(
                            _ipa("blk-2", 0, 8, "Although", "ɔːlˈðəʊ", "h3"),
                        ),
                    ),
                    BlockProcessingResult(
                        block_id="blk-3",
                        treatment=BlockTreatment.TRANSLATE,
                        translated_text="Третий.",
                    ),
                ),
            )

            # LLM calls:
            # - c1: attempt=1, success=True (normal)
            # - c2: attempt=1, success=False (validation rejection on attempt 1!)
            # - c3: attempt=2, success=True (retry succeeded)
            # - c4: attempt=2, success=False (retry failed in another stage)
            tx.llm_calls.add(
                LLMCallLog(
                    id="c1",
                    book_id="book-1",
                    stage=LLMCallStage.CHAPTER_ANALYSIS,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=100,
                    attempt=1,
                    success=True,
                    cost=Decimal("0.01"),
                )
            )
            tx.llm_calls.add(
                LLMCallLog(
                    id="c2",
                    book_id="book-1",
                    stage=LLMCallStage.TRANSLATION_UNIT,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=120,
                    attempt=1,
                    success=False,
                    error=TaskError(type=ErrorType.VALIDATION, message="rejected attempt 1"),
                )
            )
            tx.llm_calls.add(
                LLMCallLog(
                    id="c3",
                    book_id="book-1",
                    stage=LLMCallStage.TRANSLATION_UNIT,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=130,
                    attempt=2,
                    success=True,
                )
            )
            tx.llm_calls.add(
                LLMCallLog(
                    id="c4",
                    book_id="book-1",
                    stage=LLMCallStage.CHAPTER_CORRECTION,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=140,
                    attempt=2,
                    success=False,
                    error=TaskError(type=ErrorType.VALIDATION, message="rejected attempt 2"),
                )
            )

            # Conditions, correction attempt, and candidates across states.
            tx.work.add_conditions(
                BookConditions(
                    id=cond_id,
                    book_id="book-1",
                    revision=1,
                    payload={"schema_version": 1, "versions": {"validators": 1}},
                    created_at=now,
                )
            )
            tx.work.add_attempt(
                CallAttempt(
                    corr_att_id,
                    "book-1",
                    state="accepted",
                    conditions_id=cond_id,
                    run_id="run-1",
                    context={
                        "schema_version": 1,
                        "stage": "chapter_correction",
                        "policy_version": CORRECTION_POLICY_VERSION_V2,
                        "ordered_block_ids": ["blk-1", "blk-2", "blk-3"],
                    },
                )
            )
            _make_candidate(
                tx=tx,
                book_id="book-1",
                run_id="run-1",
                cond_id=cond_id,
                section_id="sec-1",
                block_id="blk-1",
                attempt_id=corr_att_id,
                state="auto_applied",
            )
            _make_candidate(
                tx=tx,
                book_id="book-1",
                run_id="run-1",
                cond_id=cond_id,
                section_id="sec-1",
                block_id="blk-2",
                attempt_id=corr_att_id,
                state="auto_rejected",
            )
            cand_human = _make_candidate(
                tx=tx,
                book_id="book-1",
                run_id="run-1",
                cond_id=cond_id,
                section_id="sec-2",
                block_id="blk-3",
                attempt_id=corr_att_id,
                state="awaiting_human",
                review_reason="Нужна ручная проверка тональности",
            )

            # Recovery roots: 1 active stopped with unknown attempt, 1 complete regen, 1 superseded (excluded).
            tx.work.add_root(
                RecoveryRoot(
                    id=root_active_id,
                    book_id="book-1",
                    conditions_id=cond_id,
                    root_key=str(uuid4()),
                    manifest={
                        "schema_version": 1,
                        "active_run_id": "run-1",
                        "ordered_blocks": ["blk-1", "blk-2"],
                        "policy": {"max_calls": 6},
                    },
                    generation=2,
                    calls_used=3,
                    extra_calls=2,
                    status="stopped",
                    reason="unknown_outcome",
                    operation_kind="translation",
                )
            )
            tx.work.add_root(
                RecoveryRoot(
                    id=root_regen_id,
                    book_id="book-1",
                    conditions_id=cond_id,
                    root_key=str(uuid4()),
                    manifest={
                        "schema_version": 1,
                        "active_run_id": "run-1",
                        "ordered_blocks": ["blk-3"],
                        "policy": {"max_calls": 4},
                    },
                    generation=0,
                    calls_used=1,
                    extra_calls=0,
                    status="complete",
                    reason=None,
                    operation_kind="regeneration",
                )
            )
            tx.work.add_root(
                RecoveryRoot(
                    id=root_superseded_id,
                    book_id="book-1",
                    conditions_id=cond_id,
                    root_key=str(uuid4()),
                    manifest={
                        "schema_version": 1,
                        "active_run_id": "run-1",
                        "ordered_blocks": ["blk-1"],
                        "policy": {"max_calls": 6},
                    },
                    status="stopped",
                    reason="superseded",
                    superseded_by=root_active_id,
                )
            )
            tx.work.add_attempt(
                CallAttempt(
                    str(uuid4()),
                    "book-1",
                    state="unknown",
                    conditions_id=cond_id,
                    run_id="run-1",
                    root_id=root_active_id,
                )
            )
            tx.work.add_attempt(
                CallAttempt(
                    str(uuid4()),
                    "book-1",
                    state="accepted",
                    conditions_id=cond_id,
                    run_id="run-1",
                    root_id=root_regen_id,
                )
            )
            dispatch_task = ProcessingTask(
                id="task-dispatch-1",
                book_id="book-1",
                task_type=TaskType.PROCESS_TRANSLATION_UNIT,
                scope_id="sec-1",
                operation_id="dispatch:1",
                status=TaskStatus.FAILED,
                attempts=1,
                last_error=TaskError(type=ErrorType.TRANSIENT, message="timeout"),
            )
            regen_task = ProcessingTask(
                id="task-regen-1",
                book_id="book-1",
                task_type=TaskType.REGENERATE_BLOCK,
                scope_id="blk-3",
                operation_id=root_regen_id,
                status=TaskStatus.SUCCEEDED,
                attempts=1,
            )
            tx.tasks.add(dispatch_task)
            tx.tasks.add(regen_task)
            tx.work.bind(
                "task",
                dispatch_task.id,
                book_id="book-1",
                conditions_id=cond_id,
                payload={
                    "schema_version": 1,
                    "operation_refs": [{"root_id": root_active_id, "policy_version": "v1"}],
                },
            )

        monkeypatch.setattr(
            SqlAlchemyBlockResultRepository,
            "list_for_run",
            lambda self, run_id: (_ for _ in ()).throw(
                AssertionError("Diagnostics.summary must not call list_for_run")
            ),
        )

        diag = Diagnostics(uow)
        summary = diag.summary("book-1")
        # Must be JSON-serializable without custom encoders.
        json.dumps(summary, ensure_ascii=False)

        assert summary["book_id"] == "book-1"
        assert summary["run_id"] == "run-1"
        assert summary["warnings_total"] == 2
        assert summary["import_warnings"] == [
            {
                "kind": "toc_mismatch",
                "message": "TOC differs.",
                "section_id": "sec-1",
                "block_id": None,
            }
        ]
        assert summary["result_warnings"] == [
            {
                "kind": "quality",
                "message": "Note check.",
                "block_id": "blk-1",
                "section_id": "sec-1",
                "chapter_number": 1,
            }
        ]
        assert summary["llm_calls_total"] == 4
        assert summary["llm_retries"] == 2
        assert summary["llm_validation_rejections"] == 2
        assert summary["llm_failed_by_stage"] == {
            "chapter_correction": 1,
            "translation_unit": 1,
        }
        assert summary["corrections"] == {
            "auto_applied": 1,
            "auto_rejected": 1,
            "awaiting_human": 1,
            "awaiting_human_candidates": [
                {
                    "candidate_id": cand_human.candidate_id,
                    "section_id": "sec-2",
                    "block_id": "blk-3",
                    "proposal_sha256": cand_human.proposal_sha256,
                    "input_sha256": cand_human.input_sha256,
                    "review_reason": "Нужна ручная проверка тональности",
                }
            ],
        }
        assert summary["ipa"] == {"db_total": 3, "blocks_with_ipa": 2}
        assert summary["recovery_roots"] == [
            {
                "root_id": root_active_id,
                "generation": 2,
                "status": "stopped",
                "reason": "unknown_outcome",
                "operation_kind": "translation",
                "calls_used": 3,
                "limit": 8,
                "section_id": "sec-1",
                "has_unknown_or_sent_attempts": True,
                "task_ids": ["task-dispatch-1"],
            },
            {
                "root_id": root_regen_id,
                "generation": 0,
                "status": "complete",
                "reason": None,
                "operation_kind": "regeneration",
                "calls_used": 1,
                "limit": 4,
                "section_id": "sec-2",
                "has_unknown_or_sent_attempts": False,
                "task_ids": ["task-regen-1"],
            },
        ]
    finally:
        engine.dispose()


def test_diagnostics_summary_without_active_run_and_missing_book_and_read_only_tx(
    tmp_path,
) -> None:
    """Book without active run still reports import warnings and LLM calls; missing book raises `BookNotFoundError`; uses `read_transaction`."""
    engine = create_database_engine(tmp_path / "diag_no_run.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    try:
        with uow.transaction() as tx:
            tx.books.add(_book_record(status=BookStatus.ANALYZING))
            tx.documents.save(_make_document())
            tx.documents.add_import_warnings(
                "book-1",
                (
                    BookImportWarning(
                        kind=ImportWarningKind.MISSING_RESOURCE,
                        message="Missing font.",
                    ),
                ),
            )
            tx.llm_calls.add(
                LLMCallLog(
                    id="c-analysis-fail",
                    book_id="book-1",
                    stage=LLMCallStage.CHAPTER_ANALYSIS,
                    provider="fake",
                    model="m1",
                    started_at=now,
                    duration_ms=50,
                    attempt=1,
                    success=False,
                    error=TaskError(type=ErrorType.VALIDATION, message="bad json"),
                )
            )

        diag = Diagnostics(uow)
        summary = diag.summary("book-1")
        assert summary["run_id"] is None
        assert summary["warnings_total"] == 1
        assert summary["result_warnings"] == []
        assert summary["llm_calls_total"] == 1
        assert summary["llm_retries"] == 0
        assert summary["llm_validation_rejections"] == 1
        assert summary["llm_failed_by_stage"] == {"chapter_analysis": 1}
        assert summary["corrections"] == {
            "auto_applied": 0,
            "auto_rejected": 0,
            "awaiting_human": 0,
            "awaiting_human_candidates": [],
        }
        assert summary["ipa"] == {"db_total": 0, "blocks_with_ipa": 0}
        assert summary["recovery_roots"] == []

        with pytest.raises(BookNotFoundError):
            diag.summary("missing-book")
    finally:
        engine.dispose()

    # Verify read_transaction is preferred over write transaction().
    book = _book_record()
    tx_ns = SimpleNamespace(
        books=SimpleNamespace(get=lambda bid: book if bid == "book-1" else None),
        documents=SimpleNamespace(import_warnings=lambda _bid: ()),
        runs=SimpleNamespace(active_for_book=lambda _bid: None),
        results=SimpleNamespace(),
        llm_calls=SimpleNamespace(list_for_book=lambda _bid: ()),
        work=SimpleNamespace(),
        tasks=SimpleNamespace(list_for_book=lambda _bid: ()),
    )

    class _ReadOnlyUoW:
        @contextmanager
        def read_transaction(self):
            yield tx_ns

        @contextmanager
        def transaction(self):
            raise AssertionError("Diagnostics.summary must prefer read_transaction")

    ro_summary = Diagnostics(_ReadOnlyUoW()).summary("book-1")  # type: ignore[arg-type]
    assert ro_summary["warnings_total"] == 0
    assert ro_summary["llm_validation_rejections"] == 0


def test_diagnostics_summary_fallback_without_lightweight_result_methods() -> None:
    """Stub repositories without `list_warnings_for_run` / `pronunciation_summary_for_run` fall back to `list_for_run`."""
    doc = _make_document()
    book = _book_record()
    run = _run()
    results = (
        BlockProcessingResult(
            block_id="blk-1",
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Первый.",
            warnings=(ResultWarning(ResultWarningKind.REPETITION, "Повтор"),),
            pronunciation_assistances=(_ipa("blk-1", 0, 7, "Colonel", "ˈkɜːnəl", "h1"),),
        ),
    )
    list_calls = 0

    def _list_for_run(_rid: str):
        nonlocal list_calls
        list_calls += 1
        return results

    tx_ns = SimpleNamespace(
        books=SimpleNamespace(get=lambda bid: book if bid == "book-1" else None),
        documents=SimpleNamespace(get=lambda _bid: doc, import_warnings=lambda _bid: ()),
        runs=SimpleNamespace(active_for_book=lambda _bid: run),
        results=SimpleNamespace(list_for_run=_list_for_run),
        llm_calls=SimpleNamespace(list_for_book=lambda _bid: ()),
        work=SimpleNamespace(
            list_roots=lambda _bid, run_id=None: (),
            list_correction_candidates=lambda _rid: (),
        ),
        tasks=SimpleNamespace(list_for_book=lambda _bid: ()),
    )

    class _FallbackUoW:
        @contextmanager
        def transaction(self):
            yield tx_ns

    summary = Diagnostics(_FallbackUoW()).summary("book-1")  # type: ignore[arg-type]
    # Reuses stored_results from warnings fallback without calling list_for_run twice.
    assert list_calls == 1
    assert summary["warnings_total"] == 1
    assert summary["result_warnings"][0]["message"] == "Повтор"
    assert summary["ipa"] == {"db_total": 1, "blocks_with_ipa": 1}
    assert asdict(results[0])["block_id"] == "blk-1"
