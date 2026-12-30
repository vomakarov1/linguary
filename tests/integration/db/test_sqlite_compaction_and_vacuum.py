"""Integration tests for MR E3: UTF-8 JSON, manifest_sha256, offline compact, and VACUUM."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest
from persistence_factories import (
    SECTION_ID,
    make_analysis,
    make_book,
    make_document,
    make_llm_call,
    make_run,
    make_translated_result,
)
from sqlalchemy import text

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.epub import EpubExportWriter
from linguary.application.book_overview import BookNotFoundError
from linguary.application.correction import (
    CorrectionInputs,
    correction_coverage_complete,
    correction_manifest_sha256,
    correction_receipt_matches_manifest,
    reconcile_corrections,
    slice_correction_manifest,
    unchecked_blocks,
)
from linguary.application.correction_dto import (
    CORRECTION_VERSIONS_V2,
    ChapterCorrectionV2Response,
    CorrectionSnapshotV2,
    UnchangedBlockResponse,
)
from linguary.application.diagnostics import CompactionPreconditionError, Diagnostics
from linguary.application.ports.llm import LLMRequest
from linguary.application.ports.persistence import PersistenceError
from linguary.application.recovery import RecoveryError
from linguary.application.use_cases.correct_chapter import (
    CorrectChapterCommand,
    CorrectChapterV2,
)
from linguary.application.use_cases.export_book import ExportBook, ExportBookCommand
from linguary.application.validators import TranslationResultValidator
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BeforeYouReadEntry,
    BlockProcessingResult,
    BlockTreatment,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    DocumentSection,
    ErrorType,
    GlossaryHint,
    LLMCallStage,
    ProcessingTask,
    TaskError,
    TaskStatus,
    TaskType,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions, thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import (
    CORRECTION_POLICY_VERSION_V2,
    CorrectionCandidate,
    CorrectionCheck,
    correction_task_identity,
)
from linguary.domain.illustrations import (
    IllustrationGenerationState,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
)
from linguary.domain.recovery import CallAttempt

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def _uid() -> str:
    return str(uuid4())


def _snapshot_v2() -> CorrectionSnapshotV2:
    return CorrectionSnapshotV2(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Propose.",
        review_prompt="Review.",
        versions=CORRECTION_VERSIONS_V2,
        policy_version=CORRECTION_POLICY_VERSION_V2,
    )


def _validator() -> TranslationResultValidator:
    return TranslationResultValidator(
        target_language_min_share=0.5,
        language_check_min_length=10,
        repetition_ngram_size=4,
        repetition_min_repeats=3,
    )


def test_engine_stores_compact_utf8_json_without_ascii_escaping(
    engine, unit_of_work: SqlAlchemyUnitOfWork
) -> None:
    with unit_of_work.transaction() as tx:
        tx.books.add(make_book(title="Книга про драконов"))
        tx.documents.save(make_document())
        tx.analyses.save("book-1", make_analysis())
        cond = BookConditions(
            id=_uid(),
            book_id="book-1",
            revision=1,
            payload={"schema_version": 1, "note": "Проверка кириллицы без экранирования"},
            created_at=NOW,
        )
        tx.work.add_conditions(cond)

    with engine.connect() as conn:
        raw_cond = conn.execute(
            text("SELECT payload_json FROM book_conditions WHERE book_id = 'book-1'")
        ).scalar_one()
        raw_byr = conn.execute(
            text("SELECT before_you_read_json FROM chapter_analyses WHERE book_id = 'book-1'")
        ).scalar_one()

    assert "\\u" not in raw_cond
    assert ": " not in raw_cond
    assert "Проверка кириллицы" in raw_cond
    assert "\\u" not in raw_byr
    assert ": " not in raw_byr


def test_vacuum_reclaims_wal_and_rejects_in_transaction_and_locked_db(
    migrated_database, database_path: Path
) -> None:
    fast_engine = create_database_engine(database_path, busy_timeout_ms=100)
    try:
        uow = SqlAlchemyUnitOfWork.for_engine(fast_engine)
        with uow.transaction() as tx:
            tx.books.add(make_book(status=BookStatus.COMPLETED))
            for i in range(40):
                entry = replace(
                    make_llm_call(call_id=f"call-{i}"),
                    started_at=NOW + timedelta(seconds=i),
                    diagnostic_meta={
                        "schema_version": 1,
                        "decision": "accepted",
                        "input_text": "Большой входной текст " * 400,
                    },
                )
                tx.llm_calls.add(entry, response_text="Большой ответ модели " * 400)

        size_with_bodies = uow.database_size_bytes()
        with uow.transaction() as tx:
            purged = tx.llm_calls.purge_diagnostic_bodies("book-1")
            assert purged == 40
            with pytest.raises(PersistenceError, match="внутри активной транзакции"):
                uow.vacuum()

        with uow.read_transaction():
            with pytest.raises(PersistenceError, match="внутри активной транзакции"):
                uow.vacuum()

        # Active RO reader in WAL mode triggers busy != 0 on wal_checkpoint(TRUNCATE).
        ro_conn = sqlite3.connect(str(database_path))
        try:
            ro_conn.execute("BEGIN")
            ro_conn.execute("SELECT count(*) FROM books").fetchall()
            with pytest.raises(PersistenceError, match="занята"):
                uow.vacuum()
        finally:
            ro_conn.rollback()
            ro_conn.close()

        # Active writer lock triggers busy != 0 or database is locked.
        wr_conn = sqlite3.connect(str(database_path))
        try:
            wr_conn.execute("BEGIN IMMEDIATE")
            wr_conn.execute("UPDATE books SET title = 'Locked' WHERE id = 'book-1'")
            with pytest.raises(PersistenceError, match=r"занят|заблокирован"):
                uow.vacuum()
        finally:
            wr_conn.rollback()
            wr_conn.close()

        # Once unlocked, vacuum succeeds and shrinks DB + WAL dramatically.
        uow.vacuum()
        size_after_vacuum = uow.database_size_bytes()
        wal_path = Path(f"{database_path}-wal")
        assert not wal_path.exists() or wal_path.stat().st_size == 0
        assert size_after_vacuum < size_with_bodies // 2
    finally:
        fast_engine.dispose()


def test_vacuum_translates_operational_error_from_vacuum_statement(
    tmp_path: Path,
) -> None:
    """In DELETE journal mode wal_checkpoint returns busy=0, so VACUUM itself hits database is locked."""
    db_path = tmp_path / "delete_mode.db"
    init_conn = sqlite3.connect(str(db_path))
    init_conn.execute("CREATE TABLE items (x TEXT)")
    init_conn.execute("INSERT INTO items VALUES ('one')")
    init_conn.commit()
    init_conn.close()

    eng = create_database_engine(db_path, busy_timeout_ms=50)
    try:
        with eng.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(text("PRAGMA journal_mode=DELETE"))
        uow = SqlAlchemyUnitOfWork.for_engine(eng)
        blocker = sqlite3.connect(str(db_path))
        try:
            blocker.execute("BEGIN IMMEDIATE")
            blocker.execute("INSERT INTO items VALUES ('two')")
            with pytest.raises(PersistenceError, match="заблокирован"):
                uow.vacuum()
        finally:
            blocker.rollback()
            blocker.close()
    finally:
        eng.dispose()


def test_correction_receipt_helpers_and_v2_manifest_dedup_on_write(
    unit_of_work: SqlAlchemyUnitOfWork,
) -> None:
    """V2 `_call` writes `manifest_sha256` (preserving `candidate_refs`), `_owned_response` accepts both old/new."""
    snapshot = _snapshot_v2()
    handler = CorrectChapterV2(
        unit_of_work=unit_of_work,
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=_validator(),
    )
    bound_payloads: dict[tuple[str, str], dict] = {}
    tx = SimpleNamespace(
        work=SimpleNamespace(
            bind=lambda kind, aid, **kw: bound_payloads.__setitem__((kind, aid), kw["payload"])
        )
    )
    manifest = {
        "checksums": {"b1": "h1", "b2": "h2", "b3": "h3"},
        "bindings": {"b1": {"id": 1}, "b2": {"id": 2}, "b3": {"id": 3}},
        "input_generations": {"b1": 1, "b2": 1, "b3": 1},
    }
    cond_id, run_id, task_id = _uid(), _uid(), _uid()
    inputs = SimpleNamespace(
        conditions=SimpleNamespace(id=cond_id),
        section=SimpleNamespace(id=SECTION_ID),
        run=SimpleNamespace(id=run_id),
        manifest=manifest,
    )
    task = SimpleNamespace(id=task_id, book_id="book-1", attempts=1, operation_id="op-1")
    req = LLMRequest.for_chapter_correction_review(
        instructions=snapshot.review_prompt,
        input_text="{}",
        ordered_block_ids=("b1",),
        candidate_refs=(("cand-1", "a" * 64),),
    ).with_logging(
        book_id="book-1",
        stage=LLMCallStage.CHAPTER_CORRECTION_REVIEW,
        task_id=task_id,
        scope_id=SECTION_ID,
        run_id=run_id,
    )
    _, ctx = handler._call(
        tx,
        inputs,
        task,
        {"input_generation": "gen-1"},
        req,
        1,
        kind="correction_review_request",
        refs=(("cand-1", "a" * 64),),
    )
    written = bound_payloads[("correction_review_request", ctx.attempt_id)]
    assert "manifest" not in written
    assert written["manifest_sha256"] == correction_manifest_sha256(manifest)
    assert written["candidate_refs"] == [["cand-1", "a" * 64]]

    # Receipt matcher supports compact sha, legacy full manifest, and rejects mismatch/missing.
    assert correction_receipt_matches_manifest({"payload_json": written}, manifest)
    assert correction_receipt_matches_manifest({"payload_json": {"manifest": manifest}}, manifest)
    assert not correction_receipt_matches_manifest({"payload_json": {"manifest_sha256": "0" * 64}}, manifest)
    assert not correction_receipt_matches_manifest({"payload_json": {}}, manifest)
    assert not correction_receipt_matches_manifest(None, manifest)

    # Chunk slicing keeps only chunk block keys.
    sliced = slice_correction_manifest(manifest, ("b2",))
    assert sliced == {
        "checksums": {"b2": "h2"},
        "bindings": {"b2": {"id": 2}},
        "input_generations": {"b2": 1},
    }

    # `_owned_response` accepts compact `manifest_sha256` receipt and rejects tampered hash.
    attempt = CallAttempt(
        id=ctx.attempt_id,
        book_id="book-1",
        state="validated",
        conditions_id=cond_id,
        run_id=run_id,
        task_id=task_id,
        context={**ctx.to_dict(), "task_attempt": 1, "operation_id": "op-1"},
    )
    current = SimpleNamespace(
        manifest=manifest,
        run=SimpleNamespace(id=run_id),
        conditions=SimpleNamespace(id=cond_id),
    )
    handler._load = lambda _tx, _cmd, **_kw: (current, task, {})  # type: ignore[method-assign]
    tx_ok = SimpleNamespace(
        work=SimpleNamespace(
            get_attempt=lambda _id: attempt,
            get_binding=lambda _k, _id: {"payload_json": written},
        )
    )
    cur, att = handler._owned_response(
        tx_ok,
        CorrectChapterCommand("book-1", SECTION_ID, task_id),
        task,
        manifest,
        ctx,
        kind="correction_review_request",
    )
    assert cur is current and att is attempt

    tx_bad = SimpleNamespace(
        work=SimpleNamespace(
            get_attempt=lambda _id: attempt,
            get_binding=lambda _k, _id: {"payload_json": {**written, "manifest_sha256": "f" * 64}},
        )
    )
    with pytest.raises(RecoveryError, match="interrupted"):
        handler._owned_response(
            tx_bad,
            CorrectChapterCommand("book-1", SECTION_ID, task_id),
            task,
            manifest,
            ctx,
            kind="correction_review_request",
        )


async def test_propose_group_writes_chunk_scoped_correction_group_manifest(
    unit_of_work: SqlAlchemyUnitOfWork,
) -> None:
    """New `correction_group` bindings store only `block_ids` of that chunk while keeping unchanged checks valid."""
    doc = make_document()
    section = doc.ordered_sections[0]
    b1, b2 = section.ordered_blocks
    run = make_run()
    snap = _snapshot_v2()
    res1 = replace(make_translated_result(block_id=b1.id), language_notes=(), warnings=())
    res2 = replace(make_translated_result(block_id=b2.id), language_notes=(), warnings=())
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, res1.treatment), (b2.id, res2.treatment)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-chunk-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
    conditions = BookConditions(
        _uid(), doc.id, 1, {"schema_version": 1, "versions": {"validators": 1}}, NOW
    )
    trans_attempt = CallAttempt(
        _uid(),
        doc.id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={"schema_version": 1, "stage": "translate"},
    )
    with unit_of_work.transaction() as tx:
        tx.books.add(make_book(status=BookStatus.PROCESSING))
        tx.documents.save(doc)
        tx.analyses.save(doc.id, analysis)
        tx.runs.add(run)
        tx.work.add_conditions(conditions)
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snap.to_payload()},
        )
        tx.work.add_attempt(trans_attempt)
        art_ids = tx.work.archive_artifacts(
            [
                {
                    "book_id": doc.id,
                    "conditions_id": conditions.id,
                    "run_id": run.id,
                    "attempt_id": trans_attempt.id,
                    "kind": "block_result",
                    "scope_id": blk.id,
                    "body": {"schema_version": 1, "result": asdict(res)},
                }
                for blk, res in ((b1, res1), (b2, res2))
            ]
        )
        tx.results.replace_results(run.id, (res1, res2))
        for blk, art_id in zip((b1, b2), art_ids, strict=True):
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=trans_attempt.id,
                artifact_revision_id=art_id,
            )
        (task,) = reconcile_corrections(tx, doc.id)
        tx.tasks.save(replace(task, status=TaskStatus.RUNNING, attempts=1))

    class _StubClient:
        async def generate(self, request):
            ctx = request.call_context
            call_id = _uid()
            with unit_of_work.transaction() as tx:
                tx.work.add_attempt(
                    CallAttempt(
                        id=ctx.attempt_id,
                        book_id=doc.id,
                        state="validated",
                        conditions_id=conditions.id,
                        run_id=run.id,
                        task_id=task.id,
                        context={**ctx.to_dict(), "task_attempt": 1, "operation_id": task.operation_id},
                    )
                )
                tx.llm_calls.add(
                    replace(make_llm_call(call_id=call_id, book_id=doc.id), attempt_id=ctx.attempt_id)
                )
            return SimpleNamespace(
                payload=ChapterCorrectionV2Response(
                    blocks=(UnchangedBlockResponse(block_id=b1.id),)
                ),
                truncated=False,
                call_context=ctx,
                call_id=call_id,
                raw_content="{}",
                usage=None,
                cost=None,
                provider="stub",
                model=snap.model,
                body_meta=None,
            )

    use_case = CorrectChapterV2(
        unit_of_work=unit_of_work,
        llm_client=_StubClient(),
        snapshot=snap,
        validator=_validator(),
    )
    checked = await use_case._propose_group(
        CorrectChapterCommand(doc.id, section.id, task.id),
        (b1.id,),
    )
    assert checked == 1

    with unit_of_work.transaction() as tx:
        attempts = tx.work.list_task_attempts(task.id)
        assert len(attempts) == 1
        prop_id = attempts[0].id
        req_binding = tx.work.get_binding("correction_request", prop_id)
        assert req_binding is not None
        assert "manifest" not in req_binding["payload_json"]
        assert "manifest_sha256" in req_binding["payload_json"]

        grp_binding = tx.work.get_binding("correction_group", prop_id)
        assert grp_binding is not None
        grp_manifest = grp_binding["payload_json"]["manifest"]
        assert set(grp_manifest["checksums"]) == {b1.id}
        assert set(grp_manifest["bindings"]) == {b1.id}
        assert set(grp_manifest["input_generations"]) == {b1.id}

        # b1 is now checked via the chunk-scoped correction_group, while b2 remains unchecked.
        inputs = CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snap,
            blocks=(b1, b2),
            results={b1.id: res1, b2.id: res2},
            bindings={
                b1.id: tx.work.get_binding("result", f"{run.id}:{b1.id}"),
                b2.id: tx.work.get_binding("result", f"{run.id}:{b2.id}"),
            },
            input_generations=tx.work.correction_input_generations(run.id),
        )
        assert unchecked_blocks(tx, inputs) == (b2.id,)


def _seed_legacy_completed_book(
    engine,
    uow: SqlAlchemyUnitOfWork,
    *,
    book_id: str = "book-compact",
    status: BookStatus = BookStatus.COMPLETED,
    awaiting_human: bool = False,
    active_task: bool = False,
) -> dict[str, object]:
    """Seed a realistic COMPLETED book with legacy ASCII JSON and bloated bindings/scopes/logs."""
    base_doc = make_document(book_id=book_id)
    base_sec = base_doc.ordered_sections[0]
    sec_id = f"sec-{book_id}"
    b1 = replace(base_sec.ordered_blocks[0], id=f"b1-{book_id}", section_id=sec_id)
    b2 = replace(base_sec.ordered_blocks[1], id=f"b2-{book_id}", section_id=sec_id)
    section = DocumentSection(
        id=sec_id,
        document_id=book_id,
        title=base_sec.title,
        order=0,
        source_resource_path=base_sec.source_resource_path,
        blocks=(b1, b2),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=base_doc.metadata,
        source_language=base_doc.source_language,
        target_language=base_doc.target_language,
        sections=(section,),
        resources=(),
    )
    run = make_run(run_id=_uid(), book_id=book_id)
    snap = _snapshot_v2()
    res1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Был яркий холодный апрельский день, и часы били тринадцать. " * 6,
        glossary_hints=(GlossaryHint(original="April", translation="апрель — весенний месяц"),),
    )
    res2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Уинстон Смит быстро прошмыгнул внутрь через стеклянные двери. " * 6,
        glossary_hints=(GlossaryHint(original="Winston Smith", translation="Уинстон Смит — герой"),),
    )
    plan = TreatmentPlan.of_treatments(
        section.id, ((b1.id, res1.treatment), (b2.id, res2.treatment))
    )
    analysis = ChapterAnalysis.create(
        id=f"analysis-{book_id}",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="Сохраняй стиль оригинала.",
        chapter_summary="Краткое содержание главы на русском языке.",
        expected_block_ids=(b1.id, b2.id),
        before_you_read=(
            BeforeYouReadEntry(
                expression="bright cold day",
                explanation="Ясный холодный день — контрастное сочетание.",
            ),
        ),
    )
    conditions = BookConditions(
        id=_uid(),
        book_id=book_id,
        revision=1,
        payload={
            "schema_version": 1,
            "versions": {"validators": 1},
            "note": "Условия перевода с кириллицей " * 40,
        },
        created_at=NOW,
    )
    trans_attempt = CallAttempt(
        id=_uid(),
        book_id=book_id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={"schema_version": 1, "stage": "translate"},
    )
    prop_attempt = CallAttempt(
        id=_uid(),
        book_id=book_id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={
            "schema_version": 1,
            "stage": "chapter_correction",
            "policy_version": CORRECTION_POLICY_VERSION_V2,
            "ordered_block_ids": [b1.id, b2.id],
        },
    )
    rev_attempt = CallAttempt(
        id=_uid(),
        book_id=book_id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={
            "schema_version": 1,
            "stage": "chapter_correction_review",
            "policy_version": CORRECTION_POLICY_VERSION_V2,
            "ordered_block_ids": [b1.id],
        },
    )

    with uow.transaction() as tx:
        tx.books.add(make_book(book_id=book_id, status=status))
        tx.documents.save(doc)
        tx.analyses.save(book_id, analysis)
        tx.runs.add(run)
        tx.work.add_conditions(conditions)
        tx.analyses.save_pass(
            AnalysisPassResult(
                id=f"pass-{book_id}",
                book_id=book_id,
                section_id=section.id,
                pass_kind=AnalysisPassKind.NARRATIVE,
                scope_key="",
                input_sha256="a" * 64,
                output_sha256="b" * 64,
                conditions_id=conditions.id,
                attempt_id=trans_attempt.id,
                payload={"summary_ru": "Описание главы на русском языке " * 80},
            )
        )
        tx.work.bind(
            "run",
            run.id,
            book_id=book_id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snap.to_payload()},
        )
        tx.work.add_attempt(trans_attempt)
        tx.work.add_attempt(prop_attempt)
        tx.work.add_attempt(rev_attempt)

        art_ids = tx.work.archive_artifacts(
            [
                {
                    "book_id": book_id,
                    "conditions_id": conditions.id,
                    "run_id": run.id,
                    "attempt_id": trans_attempt.id,
                    "kind": "block_result",
                    "scope_id": blk.id,
                    "body": {
                        "schema_version": 1,
                        "result": asdict(res),
                        "comment_ru": "Архивный перевод блока " * 60,
                    },
                }
                for blk, res in ((b1, res1), (b2, res2))
            ]
        )
        tx.results.replace_results(run.id, (res1, res2))
        bindings_map = {}
        for blk, art_id in zip((b1, b2), art_ids, strict=True):
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=book_id,
                conditions_id=conditions.id,
                attempt_id=trans_attempt.id,
                artifact_revision_id=art_id,
            )
            bindings_map[blk.id] = tx.work.get_binding("result", f"{run.id}:{blk.id}")

        inputs = CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snap,
            blocks=(b1, b2),
            results={b1.id: res1, b2.id: res2},
            bindings=bindings_map,
            input_generations={b1.id: 1, b2.id: 1},
        )
        for blk in (b1, b2):
            fp = canonical_sha(
                dict(
                    input_sha256=inputs.checksums[blk.id],
                    source_result_binding=thaw(bindings_map[blk.id]),
                )
            )
            assert tx.work.observe_correction_input(run.id, blk.id, fp) == 1

        # Create correction task with full task.manifest (must stay untouched by compact!).
        input_gen = canonical_sha(dict(manifest=inputs.manifest, predecessor=None))
        task_id = f"task-corr-{book_id}"
        identity = correction_task_identity(
            book_id=book_id,
            run_id=run.id,
            section_id=section.id,
            input_generation=input_gen,
            policy_version=snap.policy_version,
        )
        corr_task = ProcessingTask(
            id=task_id,
            book_id=book_id,
            task_type=identity.task_type,
            scope_id=identity.scope_id,
            operation_id=identity.operation_id,
            policy_version=identity.policy_version,
            status=TaskStatus.SUCCEEDED,
        )
        tx.tasks.add(corr_task)
        tx.work.bind(
            "task",
            task_id,
            book_id=book_id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": input_gen,
                "manifest": inputs.manifest,
            },
        )

        # Attach prop_attempt and rev_attempt to task_id in DB.
        if active_task:
            tx.tasks.add(
                ProcessingTask(
                    id=f"task-active-{book_id}",
                    book_id=book_id,
                    task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                    scope_id="sc-active",
                    status=TaskStatus.PENDING,
                    operation_id="g1",
                    policy_version="illustration-character-anchors",
                )
            )

        # Create candidate on b1 (auto_rejected or awaiting_human) + unchanged b2.
        cand_id = _uid()
        cand_payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": book_id,
                    "run_id": run.id,
                    "conditions_id": conditions.id,
                    "section_id": section.id,
                    "block_id": b1.id,
                    "input_sha256": inputs.checksums[b1.id],
                    "input_generation": 1,
                    "group_id": prop_attempt.id,
                    "proposal_attempt_id": prop_attempt.id,
                    "context_sha256": inputs.context_sha256,
                    "source_binding": thaw(bindings_map[b1.id]),
                    "original": {"text": b1.text},
                    "current_result": asdict(res1),
                    "result": asdict(res1),
                    "proposal": {"issues": [], "note_ru": "Комментарий корректора " * 50},
                    "evidence_valid": True,
                }
            )
        )
        prop_sha = canonical_sha(cand_payload)
        candidate = CorrectionCandidate(
            candidate_id=cand_id,
            book_id=book_id,
            run_id=run.id,
            conditions_id=conditions.id,
            section_id=section.id,
            block_id=b1.id,
            input_sha256=inputs.checksums[b1.id],
            input_generation=1,
            proposal_sha256=prop_sha,
            payload=cand_payload,
            group_id=prop_attempt.id,
            proposal_attempt_id=prop_attempt.id,
            state="awaiting_review",
        )
        tx.work.add_correction_candidates((candidate,))
        verdict_body = {
            "candidate_id": cand_id,
            "proposal_sha256": prop_sha,
            "verdict": "needs_human",
            "error_supported": False,
            "evidence_valid": True,
            "minimal": True,
            "no_semantic_loss": True,
            "reason": "Текущий перевод точен, исправление не требуется.",
        }
        (rev_art_id,) = tx.work.archive_artifacts(
            [
                {
                    "book_id": book_id,
                    "conditions_id": conditions.id,
                    "run_id": run.id,
                    "attempt_id": rev_attempt.id,
                    "kind": "correction_review",
                    "scope_id": section.id,
                    "body": {"schema_version": 1, "response": {"candidates": [verdict_body]}},
                }
            ]
        )
        cand_state = "awaiting_human" if awaiting_human else "auto_rejected"
        tx.work.record_correction_verdict(
            cand_id,
            proposal_sha256=prop_sha,
            input_sha256=inputs.checksums[b1.id],
            review_attempt_id=rev_attempt.id,
            review={**verdict_body, "artifact_revision_id": rev_art_id},
            state=cand_state,
        )

        # Legacy correction_request & correction_review_request with full manifest,
        # and correction_group for 1-block chunk (b2) erroneously storing full-chapter manifest.
        tx.work.bind(
            "correction_request",
            prop_attempt.id,
            book_id=book_id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": inputs.manifest,
                "task_id": task_id,
                "task_attempt": 1,
                "input_generation": input_gen,
                "candidate_refs": [],
            },
        )
        tx.work.bind(
            "correction_review_request",
            rev_attempt.id,
            book_id=book_id,
            conditions_id=conditions.id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": inputs.manifest,
                "task_id": task_id,
                "task_attempt": 1,
                "input_generation": input_gen,
                "candidate_refs": [[cand_id, prop_sha]],
            },
        )
        tx.work.bind(
            "correction_group",
            prop_attempt.id,
            book_id=book_id,
            conditions_id=conditions.id,
            attempt_id=prop_attempt.id,
            payload={
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": inputs.manifest,
                "block_ids": [b2.id],
                "unchanged_block_ids": [b2.id],
                "candidate_ids": [cand_id],
            },
        )
        if not awaiting_human:
            tx.work.replace_correction_checks(
                run.id,
                section.id,
                (
                    CorrectionCheck(
                        run.id, b1.id, section.id, inputs.checksums[b1.id], prop_attempt.id, "rejected", cand_id
                    ),
                    CorrectionCheck(
                        run.id, b2.id, section.id, inputs.checksums[b2.id], prop_attempt.id, "unchanged"
                    ),
                ),
            )

        # LLM call logs: 10 accepted calls with huge bodies + 1 validation rejection (attempt=1, success=0).
        for idx in range(10):
            tx.llm_calls.add(
                replace(
                    make_llm_call(call_id=f"call-{book_id}-{idx}", book_id=book_id),
                    started_at=NOW + timedelta(seconds=idx),
                    diagnostic_meta={
                        "schema_version": 1,
                        "decision": "accepted",
                        "input_text": "Длинный запрос перевода с кириллицей " * 300,
                    },
                ),
                response_text="Длинный ответ перевода с кириллицей " * 300,
            )
        tx.llm_calls.add(
            replace(
                make_llm_call(call_id=f"call-{book_id}-rej", book_id=book_id),
                attempt=1,
                success=False,
                error=TaskError(type=ErrorType.VALIDATION, message="validation failed"),
                started_at=NOW + timedelta(seconds=99),
                diagnostic_meta={
                    "schema_version": 1,
                    "decision": "rejected",
                    "input_text": "Отклонённый запрос " * 200,
                },
            ),
            response_text="Отклонённый ответ " * 200,
        )

        # Illustrations: READY, REVOKED, and FAILED generations with bloated summary_json.
        settings_rev = tx.illustrations.save_settings(
            book_id,
            expected_revision=0,
            settings=IllustrationSettings(
                enabled=True,
                max_per_chapter=2,
                model_reference="gpt-ref",
                model_prompts="gpt-prompts",
            ),
        )
        gen_revoked, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=settings_rev.id,
            request_key=f"req-rev-{book_id}",
            source_sha256="1" * 64,
            source_authority={"source": "test"},
            requested_sections=[section.id],
        )
        tx.illustrations.upsert_scopes(
            gen_revoked.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.EXTRACT,
                    scope_key="extract:0",
                    input_sha256="e" * 64,
                    state=IllustrationScopeState.ACCEPTED,
                    payload={"entities": ["Герой"]},
                    output_sha256="f" * 64,
                    summary={
                        "extract_rules_version": 4,
                        "form_key_rules_version": 2,
                        "instructions_sha256": "i" * 64,
                        "request_input": {"units": [{"text": "Большой текст для извлечения " * 300}]},
                        "ordered_block_ids": [b1.id, b2.id],
                    },
                )
            ],
        )
        tx.illustrations.revoke_generation(book_id, gen_revoked.id, reason_code="settings_changed")

        gen_ready, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=settings_rev.id,
            request_key=f"req-ready-{book_id}",
            source_sha256="2" * 64,
            source_authority={"source": "test"},
            requested_sections=[section.id],
        )
        tx.illustrations.upsert_scopes(
            gen_ready.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.DESIGN,
                    scope_key="design:b0000",
                    input_sha256="d" * 64,
                    state=IllustrationScopeState.ACCEPTED,
                    payload={
                        "schema_version": 3,
                        "cards": [
                            {
                                "card_id": "c1",
                                "card_input_sha256": "c" * 64,
                                "card": {"description_ru": "Описание карточки " * 80},
                            }
                        ],
                    },
                    output_sha256="9" * 64,
                    summary={
                        "card_rules_version": 2,
                        "style": "ink_watercolor",
                        "cards": [
                            {
                                "card_id": "c1",
                                "card_input_sha256": "c" * 64,
                                "entity_names": ["Уинстон Смит"],
                                "request_input": {"facts": ["Огромный список фактов " * 300]},
                            }
                        ],
                        "request_input": {"cards": [{"facts": ["Огромный список " * 300]}]},
                    },
                ),
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.PROMPT,
                    scope_key="prompt:m1",
                    input_sha256="p" * 64,
                    section_id=section.id,
                    state=IllustrationScopeState.ACCEPTED,
                    payload={"prompt_en": "Scene prompt", "caption_en": "A bright cold day"},
                    output_sha256="8" * 64,
                    summary={
                        "instructions_sha256": "7" * 64,
                        "characters": [{"description_en": "Detailed anchor " * 200}],
                        "request_input": {"local_context_blocks": ["Контекст " * 300]},
                    },
                ),
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key=f"chapter:{section.id}",
                    input_sha256="5" * 64,
                    section_id=section.id,
                    section_order=0,
                    section_title=section.title,
                    state=IllustrationScopeState.ACCEPTED,
                    payload={"moments": []},
                    output_sha256="4" * 64,
                    summary={
                        "moment_count": 3,
                        "chapter_fingerprint": "fp-keep-intact",
                        "extra_chapter_meta": "должно сохраниться целиком",
                    },
                ),
            ],
        )
        tx.illustrations.update_generation_state(
            book_id, gen_ready.id, state=IllustrationGenerationState.READY
        )

        gen_failed, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=settings_rev.id,
            request_key=f"req-failed-{book_id}",
            source_sha256="3" * 64,
            source_authority={"source": "test"},
            requested_sections=[section.id],
        )
        tx.illustrations.upsert_scopes(
            gen_failed.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.PROMPT,
                    scope_key="prompt:failed",
                    input_sha256="6" * 64,
                    section_id=section.id,
                    state=IllustrationScopeState.FAILED,
                    reason_code="provider_error",
                    summary={"request_input": {"keep_for_retry": True}},
                )
            ],
        )
        tx.illustrations.update_generation_state(
            book_id,
            gen_failed.id,
            state=IllustrationGenerationState.FAILED,
            reason_code="provider_error",
        )

    # Simulate legacy SQLAlchemy (ensure_ascii=True, spaced) across all 7 large JSON tables.
    with engine.begin() as conn:
        for tbl, pk_col, json_cols, where_sql in (
            ("artifact_revisions", "id", ("body_json",), "book_id = :bid"),
            (
                "block_results",
                "id",
                ("glossary_hints_json",),
                "run_id IN (SELECT id FROM processing_runs WHERE book_id = :bid)",
            ),
            ("chapter_analyses", "id", ("before_you_read_json",), "book_id = :bid"),
            (
                "illustration_scopes",
                "id",
                ("payload_json", "summary_json"),
                "generation_id IN (SELECT id FROM illustration_generations WHERE book_id = :bid)",
            ),
            ("analysis_pass_results", "id", ("payload_json",), "book_id = :bid"),
            ("correction_candidates", "candidate_id", ("payload_json", "review_json"), "book_id = :bid"),
            ("book_conditions", "id", ("payload_json",), "book_id = :bid"),
        ):
            cols_sql = ", ".join((pk_col, *json_cols))
            rows = conn.execute(text(f"SELECT {cols_sql} FROM {tbl} WHERE {where_sql}"), {"bid": book_id}).fetchall()
            for r in rows:
                for i, col in enumerate(json_cols, start=1):
                    if isinstance(r[i], str):
                        legacy = json.dumps(json.loads(r[i]), ensure_ascii=True)
                        conn.execute(
                            text(f"UPDATE {tbl} SET {col} = :v WHERE {pk_col} = :pk"),
                            {"v": legacy, "pk": r[0]},
                        )

    return {
        "book_id": book_id,
        "run_id": run.id,
        "task_id": task_id,
        "prop_attempt_id": prop_attempt.id,
        "rev_attempt_id": rev_attempt.id,
        "cand_id": cand_id,
        "prop_sha": prop_sha,
        "manifest": inputs.manifest,
        "gen_ready_id": gen_ready.id,
        "gen_revoked_id": gen_revoked.id,
        "gen_failed_id": gen_failed.id,
        "b1_id": b1.id,
        "b2_id": b2.id,
    }


def test_diagnostics_compact_end_to_end_preserves_reconcile_export_and_idempotency(
    engine, unit_of_work: SqlAlchemyUnitOfWork, tmp_path: Path
) -> None:
    env = _seed_legacy_completed_book(engine, unit_of_work)
    book_id = str(env["book_id"])

    with engine.connect() as conn:
        artifacts_before = conn.execute(
            text("SELECT count(*) FROM artifact_revisions WHERE book_id = :bid"),
            {"bid": book_id},
        ).scalar_one()

    diagnostics = Diagnostics(unit_of_work, clock=lambda: NOW)
    report = diagnostics.compact(book_id)

    assert report["compacted_book_ids"] == [book_id]
    assert report["skipped_books"] == []
    assert report["purged_llm_bodies"] == 11
    assert report["compacted_request_bindings"] == 2
    assert report["compacted_group_bindings"] == 1
    assert report["compacted_illustration_summaries"] == 3
    assert report["reencoded_utf8_rows"] >= 7
    assert report["bytes_before"] > report["bytes_after"]
    assert report["saved_bytes"] == report["bytes_before"] - report["bytes_after"]
    assert report["saved_bytes"] / report["bytes_before"] >= 0.50

    with engine.connect() as conn:
        # Artifact revisions are NEVER deleted.
        artifacts_after = conn.execute(
            text("SELECT count(*) FROM artifact_revisions WHERE book_id = :bid"),
            {"bid": book_id},
        ).scalar_one()
        assert artifacts_after == artifacts_before

        # All 7 tables now store compact UTF-8 without ASCII \u escapes.
        for tbl, col, where_sql in (
            ("artifact_revisions", "body_json", "book_id = :bid"),
            (
                "block_results",
                "glossary_hints_json",
                "run_id IN (SELECT id FROM processing_runs WHERE book_id = :bid)",
            ),
            ("chapter_analyses", "before_you_read_json", "book_id = :bid"),
            (
                "illustration_scopes",
                "payload_json",
                "generation_id IN (SELECT id FROM illustration_generations WHERE book_id = :bid)",
            ),
            ("analysis_pass_results", "payload_json", "book_id = :bid"),
            ("correction_candidates", "payload_json", "book_id = :bid"),
            ("book_conditions", "payload_json", "book_id = :bid"),
        ):
            raw_vals = conn.execute(
                text(f"SELECT {col} FROM {tbl} WHERE {where_sql} AND {col} IS NOT NULL"),
                {"bid": book_id},
            ).scalars().all()
            assert raw_vals
            for raw in raw_vals:
                assert "\\u" not in raw, f"{tbl}.{col} still has ASCII escape"

    with unit_of_work.transaction() as tx:
        # task.manifest MUST NOT be touched.
        task_binding = tx.work.get_binding("task", str(env["task_id"]))
        assert task_binding is not None
        assert task_binding["payload_json"]["manifest"] == env["manifest"]

        # correction_request / correction_review_request replaced manifest with manifest_sha256, keeping candidate_refs.
        expected_sha = correction_manifest_sha256(env["manifest"])
        req_b = tx.work.get_binding("correction_request", str(env["prop_attempt_id"]))
        rev_b = tx.work.get_binding("correction_review_request", str(env["rev_attempt_id"]))
        assert req_b is not None and "manifest" not in req_b["payload_json"]
        assert req_b["payload_json"]["manifest_sha256"] == expected_sha
        assert rev_b is not None and "manifest" not in rev_b["payload_json"]
        assert rev_b["payload_json"]["manifest_sha256"] == expected_sha
        assert rev_b["payload_json"]["candidate_refs"] == [[env["cand_id"], env["prop_sha"]]]

        # correction_group manifest trimmed to chunk block_ids only (b2, not b1).
        grp_b = tx.work.get_binding("correction_group", str(env["prop_attempt_id"]))
        assert grp_b is not None
        assert set(grp_b["payload_json"]["manifest"]["checksums"]) == {env["b2_id"]}
        assert set(grp_b["payload_json"]["manifest"]["bindings"]) == {env["b2_id"]}
        assert set(grp_b["payload_json"]["manifest"]["input_generations"]) == {env["b2_id"]}

        # Illustration summaries: READY/REVOKED compacted, DESIGN.cards preserved, CHAPTER & FAILED untouched.
        ready_scopes = {
            s.stage: s for s in tx.illustrations.list_scopes(str(env["gen_ready_id"]))
        }
        assert thaw(ready_scopes[IllustrationScopeStage.DESIGN].summary) == {
            "card_rules_version": 2,
            "cards": [{"card_id": "c1", "card_input_sha256": "c" * 64}],
        }
        assert thaw(ready_scopes[IllustrationScopeStage.PROMPT].summary) == {
            "instructions_sha256": "7" * 64,
        }
        assert thaw(ready_scopes[IllustrationScopeStage.CHAPTER].summary) == {
            "moment_count": 3,
            "chapter_fingerprint": "fp-keep-intact",
            "extra_chapter_meta": "должно сохраниться целиком",
        }
        revoked_scopes = tx.illustrations.list_scopes(str(env["gen_revoked_id"]))
        assert thaw(revoked_scopes[0].summary) == {
            "extract_rules_version": 4,
            "form_key_rules_version": 2,
            "instructions_sha256": "i" * 64,
        }
        failed_scopes = tx.illustrations.list_scopes(str(env["gen_failed_id"]))
        assert thaw(failed_scopes[0].summary) == {"request_input": {"keep_for_retry": True}}

        # Post-compaction reconcile and coverage checks pass cleanly!
        assert reconcile_corrections(tx, book_id) == ()
        assert correction_coverage_complete(tx, book_id) is True
        assert tx.books.get(book_id).status is BookStatus.COMPLETED  # type: ignore[union-attr]

    # Diagnostics summary retains validation rejections and counts after compaction.
    summary = diagnostics.summary(book_id)
    assert summary["llm_calls_total"] == 11
    assert summary["llm_validation_rejections"] == 1
    assert summary["corrections"]["auto_rejected"] == 1

    # ExportBook still succeeds cleanly after compaction.
    out_epub = tmp_path / "after_compact.epub"
    ExportBook(unit_of_work=unit_of_work, writer=EpubExportWriter())(
        ExportBookCommand(book_id=book_id, target_path=str(out_epub))
    )
    assert out_epub.is_file()
    assert out_epub.stat().st_size > 0

    # Second compact call is completely idempotent (0 mutations).
    second = diagnostics.compact(book_id)
    assert second["purged_llm_bodies"] == 0
    assert second["compacted_request_bindings"] == 0
    assert second["compacted_group_bindings"] == 0
    assert second["compacted_illustration_summaries"] == 0
    assert second["reencoded_utf8_rows"] == 0


def test_diagnostics_compact_preconditions_and_multi_book_filtering(
    engine, unit_of_work: SqlAlchemyUnitOfWork
) -> None:
    diagnostics = Diagnostics(unit_of_work, clock=lambda: NOW)

    with pytest.raises(BookNotFoundError):
        diagnostics.compact("missing-book")

    _seed_legacy_completed_book(engine, unit_of_work, book_id="book-ok", status=BookStatus.COMPLETED)
    _seed_legacy_completed_book(
        engine, unit_of_work, book_id="book-processing", status=BookStatus.PROCESSING
    )
    _seed_legacy_completed_book(
        engine, unit_of_work, book_id="book-awaiting", status=BookStatus.COMPLETED, awaiting_human=True
    )
    _seed_legacy_completed_book(
        engine, unit_of_work, book_id="book-active-task", status=BookStatus.COMPLETED, active_task=True
    )

    with pytest.raises(CompactionPreconditionError, match="PROCESSING"):
        diagnostics.compact("book-processing")
    with pytest.raises(CompactionPreconditionError, match="awaiting_human"):
        diagnostics.compact("book-awaiting")
    with pytest.raises(CompactionPreconditionError, match="активные задачи"):
        diagnostics.compact("book-active-task")

    # Compact without book_id compacts ONLY book-ok and skips the 3 ineligible books without mutating them.
    report = diagnostics.compact()
    assert report["compacted_book_ids"] == ["book-ok"]
    skipped_ids = {item["book_id"] for item in report["skipped_books"]}
    assert skipped_ids == {"book-processing", "book-awaiting", "book-active-task"}

    # Verify skipped books were NOT touched (still have their LLM bodies).
    with unit_of_work.read_transaction() as tx:
        assert tx.llm_calls.diagnostic_record(call_id="call-book-ok-0")["body"] is None
        assert tx.llm_calls.diagnostic_record(call_id="call-book-processing-0")["body"] is not None
        assert tx.llm_calls.diagnostic_record(call_id="call-book-awaiting-0")["body"] is not None
        assert tx.llm_calls.diagnostic_record(call_id="call-book-active-task-0")["body"] is not None


async def test_legacy_v1_correct_chapter_writes_manifest_sha256_and_accepts_legacy_manifest(
    unit_of_work: SqlAlchemyUnitOfWork,
) -> None:
    """Legacy V1 `CorrectChapter._group` writes `manifest_sha256` and stays compatible with legacy `manifest`."""
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        CorrectedBlockResponse,
        CorrectionSnapshot,
    )
    from linguary.application.llm_dto import GlossaryHintResponse
    from linguary.application.use_cases.correct_chapter import CorrectChapter

    doc = make_document()
    section = doc.ordered_sections[0]
    b1, b2 = section.ordered_blocks
    run = make_run()
    snap = CorrectionSnapshot(
        model="gpt-test",
        route={
            "provider": "openai_compatible",
            "base_url": "https://example.test/v1",
            "proxy": "",
            "route_id": "route-1",
        },
        parameters={
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 1,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt="Correct.",
        versions=CORRECTION_VERSIONS,
    )
    res1 = replace(
        make_translated_result(block_id=b1.id),
        glossary_hints=(),
        language_notes=(),
        warnings=(),
    )
    res2 = replace(
        make_translated_result(block_id=b2.id),
        glossary_hints=(),
        language_notes=(),
        warnings=(),
    )
    plan = TreatmentPlan.of_treatments(
        section.id, ((b1.id, res1.treatment), (b2.id, res2.treatment))
    )
    analysis = ChapterAnalysis.create(
        id="analysis-v1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
    conditions = BookConditions(
        _uid(), doc.id, 1, {"schema_version": 1, "versions": {"validators": 1}}, NOW
    )
    trans_attempt = CallAttempt(
        _uid(),
        doc.id,
        state="accepted",
        conditions_id=conditions.id,
        run_id=run.id,
        context={
            "schema_version": 1,
            "stage": "translation_unit",
            "ordered_block_ids": [b1.id, b2.id],
        },
    )
    with unit_of_work.transaction() as tx:
        tx.books.add(make_book(status=BookStatus.PROCESSING))
        tx.documents.save(doc)
        tx.analyses.save(doc.id, analysis)
        tx.runs.add(run)
        tx.work.add_conditions(conditions)
        tx.work.bind(
            "run",
            run.id,
            book_id=doc.id,
            conditions_id=conditions.id,
            payload={"schema_version": 1, "correction": snap.to_payload()},
        )
        tx.work.add_attempt(trans_attempt)
        art_ids = tx.work.archive_artifacts(
            [
                {
                    "book_id": doc.id,
                    "conditions_id": conditions.id,
                    "run_id": run.id,
                    "attempt_id": trans_attempt.id,
                    "kind": "block_result",
                    "scope_id": blk.id,
                    "body": {"schema_version": 1, "result": asdict(res)},
                }
                for blk, res in ((b1, res1), (b2, res2))
            ]
        )
        tx.results.replace_results(run.id, (res1, res2))
        for blk, art_id in zip((b1, b2), art_ids, strict=True):
            tx.work.bind(
                "result",
                f"{run.id}:{blk.id}",
                book_id=doc.id,
                conditions_id=conditions.id,
                attempt_id=trans_attempt.id,
                artifact_revision_id=art_id,
            )
        (task,) = reconcile_corrections(tx, doc.id)
        tx.tasks.save(replace(task, status=TaskStatus.RUNNING, attempts=1))

    class _V1Client:
        async def generate(self, request):
            ctx = request.call_context
            call_id = _uid()
            with unit_of_work.transaction() as tx:
                tx.work.add_attempt(
                    CallAttempt(
                        id=ctx.attempt_id,
                        book_id=doc.id,
                        state="validated",
                        conditions_id=conditions.id,
                        run_id=run.id,
                        task_id=task.id,
                        context={**ctx.to_dict(), "task_attempt": 1, "operation_id": task.operation_id},
                    )
                )
                tx.llm_calls.add(
                    replace(make_llm_call(call_id=call_id, book_id=doc.id), attempt_id=ctx.attempt_id)
                )
            return SimpleNamespace(
                payload=ChapterCorrectionResponse(
                    blocks=(
                        CorrectedBlockResponse(
                            block_id=b1.id,
                            translated_text=res1.translated_text,
                            glossary_hints=tuple(
                                GlossaryHintResponse(
                                    original=h.original,
                                    translation=h.translation,
                                    note=h.note,
                                )
                                for h in res1.glossary_hints
                            ),
                            language_notes=(),
                        ),
                    )
                ),
                truncated=False,
                call_context=ctx,
                call_id=call_id,
                raw_content="{}",
                usage=None,
                cost=None,
                provider="stub",
                model=snap.model,
                body_meta=None,
            )

    use_case = CorrectChapter(
        unit_of_work=unit_of_work,
        llm_client=_V1Client(),
        snapshot=snap,
        validator=_validator(),
    )
    checked = await use_case._group(
        CorrectChapterCommand(doc.id, section.id, task.id),
        (b1.id,),
    )
    assert checked == 1

    with unit_of_work.read_transaction() as tx:
        attempts = tx.work.list_task_attempts(task.id)
        assert len(attempts) == 1
        binding = tx.work.get_binding("correction_request", attempts[0].id)
        assert binding is not None
        assert "manifest" not in binding["payload_json"]
        assert "manifest_sha256" in binding["payload_json"]

