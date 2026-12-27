"""Integration tests for primary queue priority and full product isolation (`P4.T2`)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from linguary.adapters.config import AppSettings, LLMSettings, StorageSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.runtime.task_store import SqliteTaskStore
from linguary.application.book_overview import book_overview, book_result
from linguary.application.ports.persistence import BookRecord
from linguary.application.use_cases.export_book import (
    ExportBook,
    ExportBookCommand,
    ExportMode,
)
from linguary.application.use_cases.retry_task import (
    RetryTask,
    RetryTaskCommand,
    RetryTaskError,
    evaluate_task_retryable,
    is_task_retryable_for_recovery,
)
from linguary.cli.app import main
from linguary.composition import build_application
from linguary.composition.migrations import apply_migrations
from linguary.domain import (
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    ErrorType,
    LLMCallLog,
    LLMCallStage,
    ProcessingTask,
    SourceReference,
    SupportStatus,
    TaskError,
    TaskIdentity,
    TaskStatus,
    TaskType,
    TokenUsage,
)
from linguary.domain.book_conditions import BookConditions


def _seed_basic_book(uow: SqlAlchemyUnitOfWork, book_id: str = "book-iso") -> tuple[str, str]:
    cond_id = str(uuid4())
    sec = DocumentSection(
        id=f"{book_id}-sec-0",
        document_id=book_id,
        title="Chapter 1",
        order=0,
        source_resource_path="Text/ch1.xhtml",
        blocks=(
            DocumentBlock(
                id=f"{book_id}:b0",
                section_id=f"{book_id}-sec-0",
                type=BlockType.PARAGRAPH,
                order=0,
                text="Alice opened the heavy door.",
                source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                support_status=SupportStatus.SUPPORTED,
            ),
        ),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Isolation Novel"),
        source_language="en",
        target_language="ru",
        sections=(sec,),
    )
    with uow.transaction() as tx:
        tx.books.add(
            BookRecord(
                id=book_id,
                metadata=doc.metadata,
                source_language="en",
                target_language="ru",
                status=BookStatus.READY_TO_EXPORT,
                source_epub_path="/tmp/fake.epub",
                created_at=datetime(2026, 11, 1, tzinfo=UTC),
            )
        )
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(
                id=cond_id,
                book_id=book_id,
                revision=1,
                payload={"schema_version": 1},
                created_at=datetime(2026, 11, 1, tzinfo=UTC),
            )
        )
    return sec.id, cond_id


def test_primary_tasks_claimed_before_illustrations(tmp_path: Path) -> None:
    db = tmp_path / "prio.db"
    apply_migrations(db)
    engine = create_database_engine(db)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    store = SqliteTaskStore.for_engine(engine)
    _seed_basic_book(uow, "book-prio")

    # Enqueue illustration tasks FIRST (earlier created_at), then primary task LATER.
    store.enqueue(
        TaskIdentity(
            book_id="book-prio",
            task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
            scope_id="scope-ref",
            operation_id="gen1:a1",
            policy_version="illustration-v1",
        )
    )
    store.enqueue(
        TaskIdentity(
            book_id="book-prio",
            task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
            scope_id="scope-ch",
            operation_id="gen1:a1",
            policy_version="illustration-v1",
        )
    )
    store.enqueue(
        TaskIdentity(
            book_id="book-prio",
            task_type=TaskType.ANALYZE_CHAPTER,
            scope_id="book-prio-sec-0",
        )
    )

    first = store.claim_next_pending()
    second = store.claim_next_pending()
    third = store.claim_next_pending()
    assert first is not None and first.task_type is TaskType.ANALYZE_CHAPTER
    assert second is not None and second.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
    assert third is not None and third.task_type is TaskType.PREPARE_CHAPTER_ILLUSTRATIONS


def test_book_overview_excludes_illustration_tasks_and_ordinary_cost(tmp_path: Path) -> None:
    db = tmp_path / "ov.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    _seed_basic_book(uow, "book-ov")

    with uow.transaction() as tx:
        # Pending, running, and failed illustration tasks
        tx.tasks.add(
            ProcessingTask(
                id="t-ill-pend",
                book_id="book-ov",
                task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                scope_id="sc-1",
                status=TaskStatus.PENDING,
                operation_id="g1:a1",
                policy_version="illustration-v1",
            )
        )
        tx.tasks.add(
            ProcessingTask(
                id="t-ill-fail",
                book_id="book-ov",
                task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                scope_id="sc-2",
                status=TaskStatus.FAILED,
                attempts=1,
                last_error=TaskError(type=ErrorType.TRANSIENT, message="provider_error"),
                operation_id="g1:a1",
                policy_version="illustration-v1",
            )
        )
        # LLM call logs: 1 ordinary ($0.10) + 2 illustration ($2.00 + $3.00)
        tx.llm_calls.add(
            LLMCallLog(
                id="c-ord",
                book_id="book-ov",
                stage=LLMCallStage.CHAPTER_ANALYSIS,
                provider="openai_compatible",
                model="gpt-5-mini",
                started_at=datetime(2026, 11, 1, tzinfo=UTC),
                duration_ms=100,
                attempt=1,
                success=True,
                usage=TokenUsage(prompt_tokens=100, completion_tokens=50),
                cost=Decimal("0.10"),
            )
        )
        tx.llm_calls.add(
            LLMCallLog(
                id="c-ill-ref",
                book_id="book-ov",
                stage=LLMCallStage.ILLUSTRATION_REFERENCE,
                provider="openai_compatible",
                model="gpt-5-mini",
                started_at=datetime(2026, 11, 1, tzinfo=UTC),
                duration_ms=100,
                attempt=1,
                success=True,
                usage=TokenUsage(prompt_tokens=1000, completion_tokens=500),
                cost=Decimal("2.00"),
            )
        )
        tx.llm_calls.add(
            LLMCallLog(
                id="c-ill-ch",
                book_id="book-ov",
                stage=LLMCallStage.ILLUSTRATION_CHAPTER,
                provider="openai_compatible",
                model="gpt-5-mini",
                started_at=datetime(2026, 11, 1, tzinfo=UTC),
                duration_ms=100,
                attempt=1,
                success=True,
                usage=TokenUsage(prompt_tokens=1000, completion_tokens=500),
                cost=Decimal("3.00"),
            )
        )

    ov = book_overview(uow, "book-ov")
    assert ov.progress.pending_tasks == 0
    assert ov.progress.running_tasks == 0
    assert ov.progress.failures == ()
    assert Decimal(ov.ordinary_cost["known_spent_usd"]) == Decimal("0.10")


def test_book_overview_and_result_is_paused_consistent_while_illustration_running(
    tmp_path: Path,
) -> None:
    db = tmp_path / "pause.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    _, cond_id = _seed_basic_book(uow, "book-p")

    with uow.transaction() as tx:
        tx.work.set_book_paused("book-p", cond_id, True)
        tx.tasks.add(
            ProcessingTask(
                id="t-ill-run",
                book_id="book-p",
                task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                scope_id="sc-run",
                status=TaskStatus.RUNNING,
                attempts=1,
                operation_id="g1:a1",
                policy_version="illustration-v1",
            )
        )

    ov = book_overview(uow, "book-p")
    res = book_result(uow, "book-p")
    # While an illustration task is still RUNNING, pause_requested=True but is_paused=False in BOTH views!
    assert ov.pause_requested is True
    assert ov.is_paused is False
    assert res.pause_requested is True
    assert res.is_paused is False


def test_generic_retry_task_and_helpers_reject_illustration_types(tmp_path: Path) -> None:
    db = tmp_path / "retry.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    _seed_basic_book(uow, "book-rt")

    for idx, ttype in enumerate(
        (TaskType.PREPARE_ILLUSTRATION_REFERENCE, TaskType.PREPARE_CHAPTER_ILLUSTRATIONS)
    ):
        task = ProcessingTask(
            id=f"t-ill-{idx}",
            book_id="book-rt",
            task_type=ttype,
            scope_id=f"sc-{idx}",
            status=TaskStatus.FAILED,
            attempts=1,
            last_error=TaskError(type=ErrorType.TRANSIENT, message="provider_error"),
            operation_id="g1:a1",
            policy_version="illustration-v1",
        )
        with uow.transaction() as tx:
            tx.tasks.add(task)

        allowed_eval, reason_eval, _ = evaluate_task_retryable(
            task, active_run=None, conditions=None, binding=None, roots_by_id={}
        )
        assert allowed_eval is False and reason_eval is not None

        with uow.read_transaction() as tx:
            allowed_rec, reason_rec = is_task_retryable_for_recovery(tx, task)
            assert allowed_rec is False and reason_rec is not None

        with pytest.raises(RetryTaskError):
            RetryTask(unit_of_work=uow)(RetryTaskCommand(task_id=task.id))


def test_failed_illustration_does_not_block_export(tmp_path: Path) -> None:
    db = tmp_path / "exp.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    _seed_basic_book(uow, "book-exp")

    with uow.transaction() as tx:
        tx.tasks.add(
            ProcessingTask(
                id="t-ill-failed",
                book_id="book-exp",
                task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                scope_id="sc-fail",
                status=TaskStatus.FAILED,
                attempts=1,
                last_error=TaskError(type=ErrorType.PERMANENT, message="provider_error"),
                operation_id="g1:a1",
                policy_version="illustration-v1",
            )
        )

    class _StubWriter:
        def write(self, request: Any) -> Any:
            from linguary.application.ports.epub import ExportedBook

            Path(request.target_path).write_bytes(b"epub-ok")
            return ExportedBook(path=request.target_path, warnings=())

    class _StubValidator:
        def validate(self, _request: Any) -> Any:
            from linguary.application.ports.export_validation import ExportValidationReport

            return ExportValidationReport(available=False, unavailable_reason="stub")

    out_path = tmp_path / "out.epub"
    exporter = ExportBook(unit_of_work=uow, writer=_StubWriter(), validator=_StubValidator())  # type: ignore[arg-type]
    result = exporter(
        ExportBookCommand(
            book_id="book-exp",
            target_path=str(out_path),
            mode=ExportMode.STRUCTURE_ONLY,
        )
    )
    assert result.book_id == "book-exp"
    assert out_path.exists()


def test_cli_worker_once_isolated_from_optional_illustration_failure(
    tmp_path: Path, capsys: Any
) -> None:
    import hashlib
    from linguary.application.analysis_pass_cache import encode_pass
    from linguary.application.context_builder import ContextBuilder
    from linguary.application.illustration_source import _pass_model_dependencies
    from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
    from linguary.application.token_budget import narrative_max_fragment_blocks_for
    from linguary.composition.book_runtime import conditions_payload
    from linguary.domain import AnalysisPassKind, AnalysisPassResult
    from linguary.domain.content_plan import canonical_sha
    from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy

    data_root = tmp_path / "data"
    epub_path = tmp_path / "book-cli-w.epub"
    epub_bytes = b"PK\x03\x04worker-isolation-epub"
    epub_path.write_bytes(epub_bytes)
    epub_sha = hashlib.sha256(epub_bytes).hexdigest()

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
[storage]
data_root = "{data_root.as_posix()}"

[llm]
provider = "openai_compatible"
base_url = "https://api.openai.com/v1"
model = "gpt-5-mini"
api_key = ""
staged_analysis = true

[checks]
sequential_analysis = false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = build_application(
        settings=AppSettings(
            storage=StorageSettings(data_root=str(data_root)),
            llm=LLMSettings(api_key="seed-key", model="gpt-5-mini", staged_analysis=True),
        ),
        content_plan_profile="content-plan-v3",
    )
    try:
        book_id = "book-cli-w"
        sec_id = f"{book_id}-sec-0"
        blk_id = f"{book_id}:b0"
        cond_id = str(uuid4())
        sec = DocumentSection(
            id=sec_id,
            document_id=book_id,
            title="Chapter 1",
            order=0,
            source_resource_path="Text/ch1.xhtml",
            blocks=(
                DocumentBlock(
                    id=blk_id,
                    section_id=sec_id,
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text="Alice opened the heavy door.",
                    source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            ),
        )
        doc = CanonicalDocument(
            id=book_id,
            metadata=BookMetadata(title="Isolation Novel"),
            source_language="en",
            target_language="ru",
            sections=(sec,),
        )
        book = BookRecord(
            id=book_id,
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.READY_TO_EXPORT,
            source_epub_path=str(epub_path),
            created_at=datetime(2026, 11, 1, tzinfo=UTC),
        )
        cond_payload = conditions_payload(book, app.settings, revision=1, profile="content-plan-v3")
        cond_payload["source_sha256"] = epub_sha
        cond_payload["staged_analysis"] = True
        cond_payload["llm_parameters"]["staged_analysis"] = True
        cond_payload["checks"]["sequential_analysis"] = False
        ctx_builder = ContextBuilder(
            content_plan_profile="content-plan-v3",
            name_translation_policy=NameTranslationPolicy(
                version=1,
                strategy=NameTranslationStrategy(app.settings.reading.name_translation_strategy),
            ),
            reader_level=app.settings.reading.normalized_level,
        )
        narrative = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй тон.",
            chapter_summary="Alice opens the heavy door.",
            scenes=(
                QuotedSceneResponse(
                    start_block_id=blk_id,
                    end_block_id=blk_id,
                    summary="Алиса открыла дверь.",
                    location="Холл",
                    participants=("Alice",),
                ),
            ),
        )
        encoded = encode_pass(narrative)
        encoded["input_suggestions"] = []
        encoded["input_context"] = {
            "schema_version": 1,
            "sequential_analysis": False,
            "parallel_batch": False,
            "seed_active": False,
            "user_decisions": [],
            "nonbinding_suggestions": [],
            "prompts_version": int(cond_payload["versions"]["prompts"]),
        }
        input_sha = ctx_builder.narrative_input_sha256(
            doc,
            sec,
            (),
            (),
            (),
            model_dependencies=_pass_model_dependencies(cond_payload),
            max_fragment_blocks=narrative_max_fragment_blocks_for(cond_payload["llm_parameters"]),
        )
        from linguary.domain.illustrations import IllustrationSettings

        with app.unit_of_work.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            tx.work.add_conditions(
                BookConditions(
                    id=cond_id,
                    book_id=book_id,
                    revision=1,
                    payload=cond_payload,
                    created_at=datetime(2026, 11, 1, tzinfo=UTC),
                )
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec_id}",
                    book_id=book_id,
                    section_id=sec_id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=cond_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )
            tx.illustrations.save_settings(
                book_id,
                expected_revision=0,
                settings=IllustrationSettings(
                    enabled=True,
                    max_per_chapter=3,
                    model_reference="gpt-5-mini",
                    model_prompts="gpt-5-mini",
                ),
            )
        asyncio.run(app.illustrations.prepare(book_id, expected_revision=1))
    finally:
        asyncio.run(app.aclose())

    rc = main(["--config", str(cfg), "worker", "--once"])
    out = capsys.readouterr().out
    # Exit code MUST be 0 because primary_failed == 0!
    assert rc == 0
    assert "Tasks failed: 0" in out
    assert "Optional illustration tasks failed: 1" in out


def test_stopped_v1_policy_and_v2_cards_do_not_leak_into_primary_overview_or_export(
    tmp_path: Path,
) -> None:
    from linguary.application.ports.epub import ExportedBook
    from linguary.application.ports.export_validation import ExportValidationReport
    from linguary.domain.illustrations import (
        ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
        LEGACY_ILLUSTRATION_POLICY_VERSION,
        IllustrationGenerationState,
        IllustrationPolicy,
        IllustrationReasonCode,
        IllustrationSettings,
    )
    from tests.integration.illustration_card_fixtures import seed_v2_mcgonagall_fixture

    db = tmp_path / "iso-v2.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    sec_id, _ = _seed_basic_book(uow, "book-iso-v2")
    blk_id = "book-iso-v2:b0"

    with uow.transaction() as tx:
        rev_v1 = tx.illustrations.save_settings(
            "book-iso-v2",
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
                policy=IllustrationPolicy(policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION),
            ),
        )
        gen_v1, _ = tx.illustrations.create_or_get_generation(
            "book-iso-v2",
            settings_id=rev_v1.id,
            request_key="iso-v1",
            source_sha256="a" * 64,
            source_authority={},
            requested_sections=(sec_id,),
        )
        tx.illustrations.update_generation_state(
            "book-iso-v2",
            gen_v1.id,
            state=IllustrationGenerationState.FAILED,
            reason_code=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
        )
        # Seed real stopped/failed/pending illustration tasks alongside v1 + v2 generations.
        tx.tasks.add(
            ProcessingTask(
                id="t-v1-stopped",
                book_id="book-iso-v2",
                task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                scope_id="sc-v1-extract",
                status=TaskStatus.FAILED,
                attempts=1,
                last_error=TaskError(
                    type=ErrorType.PERMANENT,
                    message=IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value,
                ),
                operation_id=f"{gen_v1.id}:a1",
                policy_version=LEGACY_ILLUSTRATION_POLICY_VERSION,
            )
        )
        rev_v2 = tx.illustrations.save_settings(
            "book-iso-v2",
            expected_revision=1,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-5-mini",
                model_prompts="gpt-5-mini",
            ),
        )
        gen_v2, _ = tx.illustrations.create_or_get_generation(
            "book-iso-v2",
            settings_id=rev_v2.id,
            request_key="iso-v2",
            source_sha256="a" * 64,
            source_authority={},
            requested_sections=(sec_id,),
        )
        tx.tasks.add(
            ProcessingTask(
                id="t-v2-pending",
                book_id="book-iso-v2",
                task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                scope_id="sc-v2-prompt",
                status=TaskStatus.PENDING,
                operation_id=f"{gen_v2.id}:a1",
                policy_version=ILLUSTRATION_CHARACTER_ANCHORS_POLICY,
            )
        )
        seed_v2_mcgonagall_fixture(
            tx,
            generation_id=gen_v2.id,
            section_id=sec_id,
            section_title="Chapter 1",
            block_id=blk_id,
            quote="Alice opened",
            include_cat_card=False,
            include_chapter_scope=False,
        )

    with uow.read_transaction() as tx:
        assert len(tx.tasks.list_for_book("book-iso-v2")) == 2
    ov = book_overview(uow, "book-iso-v2")
    assert ov.progress.failures == ()
    assert ov.progress.pending_tasks == 0
    assert ov.progress.running_tasks == 0

    class _FakeWriter:
        def write(self, request: Any) -> Any:
            Path(request.target_path).write_bytes(b"PK\x03\x04exported")
            return ExportedBook(path=request.target_path, warnings=())

    class _FakeValidator:
        def validate(self, _request: Any) -> Any:
            return ExportValidationReport(available=False, unavailable_reason="stub")

    out_epub = tmp_path / "out.epub"
    exported = ExportBook(
        unit_of_work=uow,
        writer=_FakeWriter(),  # type: ignore[arg-type]
        validator=_FakeValidator(),  # type: ignore[arg-type]
    )(
        ExportBookCommand(
            book_id="book-iso-v2",
            target_path=str(out_epub),
            mode=ExportMode.STRUCTURE_ONLY,
        )
    )
    assert exported.book_id == "book-iso-v2"
    assert out_epub.exists()
