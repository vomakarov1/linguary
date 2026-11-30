"""Integration tests for SqlAlchemyWorkRepository.list_retried_block_ids on real SQLite schema."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from persistence_factories import make_block, make_book, make_run

from linguary.domain import (
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentSection,
    ProcessingRunStatus,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.recovery import CallAttempt, RecoveryRoot, RecoveryScope


def _uid() -> str:
    return str(uuid4())


def _make_two_section_document(book_id: str) -> tuple[CanonicalDocument, DocumentSection, DocumentSection]:
    sec1_id = "sec-1"
    sec2_id = "sec-2"
    sec1_blocks = tuple(
        make_block(
            block_id=f"s1-b{idx}",
            section_id=sec1_id,
            order=idx,
            text=f"Chapter one sentence {idx}.",
        )
        for idx in range(1, 7)
    )
    sec2_blocks = tuple(
        make_block(
            block_id=f"s2-b{idx}",
            section_id=sec2_id,
            order=idx,
            text=f"Chapter two sentence {idx}.",
        )
        for idx in range(1, 5)
    )
    sec1 = DocumentSection(
        id=sec1_id,
        document_id=book_id,
        order=0,
        title="Chapter 1",
        source_resource_path="OEBPS/ch1.xhtml",
        blocks=sec1_blocks,
    )
    sec2 = DocumentSection(
        id=sec2_id,
        document_id=book_id,
        order=1,
        title="Chapter 2",
        source_resource_path="OEBPS/ch2.xhtml",
        blocks=sec2_blocks,
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Two Chapters", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec2),
        resources=(),
    )
    return doc, sec1, sec2


def _add_root_and_scope(
    tx,
    *,
    book_id: str,
    conditions_id: str,
    run_id: str,
    ordered_blocks: tuple[str, ...],
    operation_kind: str = "translation",
) -> tuple[RecoveryRoot, RecoveryScope]:
    root = RecoveryRoot(
        id=_uid(),
        book_id=book_id,
        conditions_id=conditions_id,
        root_key=f"rk-{_uid()}",
        manifest={
            "schema_version": 1,
            "active_run_id": run_id,
            "ordered_blocks": list(ordered_blocks),
            "historical_coverage": [],
            "policy": {"max_calls": 12, "max_scope_calls": 3, "max_depth": 3, "max_leaves": 8},
        },
        generation=1,
        calls_used=0,
        extra_calls=0,
        status="running",
        reason=None,
        policy_version="translation_recovery_v1",
        operation_kind=operation_kind,
    )
    tx.work.add_root(root)
    scope = RecoveryScope(
        id=_uid(),
        root_id=root.id,
        ordered_blocks=ordered_blocks,
        parent_id=None,
        generation=1,
        status="pending",
    )
    tx.work.add_scope(scope)
    return root, scope


def test_list_retried_block_ids_matches_retries_and_splits_and_filters_by_section(unit_of_work):
    book_id = _uid()
    doc, sec1, sec2 = _make_two_section_document(book_id)
    run_active = make_run(run_id=_uid(), book_id=book_id, status=ProcessingRunStatus.ACTIVE)
    run_other = make_run(run_id=_uid(), book_id=book_id, status=ProcessingRunStatus.CANCELLED)
    conditions = BookConditions(_uid(), book_id, 1, {"schema_version": 1}, datetime.now(UTC))

    with unit_of_work.transaction() as tx:
        tx.books.add(make_book(book_id=book_id, status=BookStatus.PROCESSING))
        tx.documents.save(doc)
        tx.work.add_conditions(conditions)
        tx.runs.add(run_active)
        tx.runs.add(run_other)

        # 1. Section 1: s1-b1 succeeds on 1st attempt without split -> NOT retried
        r_clean, sc_clean = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b1",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_clean.id,
                scope_id=sc_clean.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b1"],
                },
            )
        )

        # 2. Section 1: s1-b2 fails on ordinal=1, succeeds on ordinal=2 -> INCLUDED
        r_retry, sc_retry = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b2",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="rejected",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_retry.id,
                scope_id=sc_retry.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b2"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_retry.id,
                scope_id=sc_retry.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b2"],
                },
            )
        )

        # 3. Section 1: s1-b3 + s1-b4 split into child scopes (parent_id IS NOT NULL) -> INCLUDED
        #    Even with only ordinal=1 attempt on root, child scopes mark both blocks as split/retried.
        r_split, sc_split_parent = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b3", "s1-b4"),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="failed",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_split.id,
                scope_id=sc_split_parent.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b3", "s1-b4"],
                },
            )
        )
        tx.work.split_scope(
            sc_split_parent.id,
            expected_generation=sc_split_parent.generation,
            children=(("s1-b3",), ("s1-b4",)),
        )

        # 4. Section 1: s1-b5 has ordinal=2 attempt but state='cancelled' -> NOT included
        r_cancel, sc_cancel = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b5",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_cancel.id,
                scope_id=sc_cancel.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b5"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="cancelled",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_cancel.id,
                scope_id=sc_cancel.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s1-b5"],
                },
            )
        )

        # 5. Section 1: s1-b6 has chapter_correction, chapter_correction_review, and regenerate_block
        #    with ordinal=2 -> NOT included
        r_regen, sc_regen = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b6",),
            operation_kind="regeneration",
        )
        for idx, stage in enumerate(("regenerate_block", "chapter_correction", "chapter_correction_review"), start=1):
            tx.work.add_attempt(
                CallAttempt(
                    id=_uid(),
                    book_id=book_id,
                    state="accepted",
                    generation=1,
                    ordinal=idx + 1,
                    conditions_id=conditions.id,
                    run_id=run_active.id,
                    root_id=r_regen.id if stage == "regenerate_block" else None,
                    scope_id=sc_regen.id if stage == "regenerate_block" else None,
                    context={
                        "schema_version": 1,
                        "stage": stage,
                        "ordered_block_ids": ["s1-b6"],
                    },
                )
            )
        # Even a correction attempt attached to a root must be ignored by stage filter
        r_corr_stage, sc_corr_stage = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s1-b6",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_corr_stage.id,
                scope_id=sc_corr_stage.id,
                context={
                    "schema_version": 1,
                    "stage": "chapter_correction",
                    "ordered_block_ids": ["s1-b6"],
                },
            )
        )

        # 6. Section 2: s2-b1 retried on run_active (failed ordinal=1 -> accepted ordinal=2) -> INCLUDED
        r_s2, sc_s2 = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s2-b1",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="failed",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_s2.id,
                scope_id=sc_s2.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b1"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_s2.id,
                scope_id=sc_s2.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b1"],
                },
            )
        )

        # 7. Section 2: s2-b2 retried on run_other -> NOT included for run_active
        r_other, sc_other = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_other.id,
            ordered_blocks=("s2-b2",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="rejected",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_other.id,
                root_id=r_other.id,
                scope_id=sc_other.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b2"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_other.id,
                root_id=r_other.id,
                scope_id=sc_other.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b2"],
                },
            )
        )

        # 8. Section 2: s2-b3 had cancelled ordinal=1 followed by single accepted ordinal=2 -> NOT retried!
        r_cancel_first, sc_cancel_first = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s2-b3",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="cancelled",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_cancel_first.id,
                scope_id=sc_cancel_first.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b3"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=2,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_cancel_first.id,
                scope_id=sc_cancel_first.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b3"],
                },
            )
        )

        # 9. Section 2: s2-b4 had retries & split on a superseded root -> NOT included!
        r_superseded, sc_superseded = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s2-b4",),
        )
        r_successor, sc_successor = _add_root_and_scope(
            tx, book_id=book_id, conditions_id=conditions.id, run_id=run_active.id,
            ordered_blocks=("s2-b4",),
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="failed",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_superseded.id,
                scope_id=sc_superseded.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b4"],
                },
            )
        )
        tx.work.add_attempt(
            CallAttempt(
                id=_uid(),
                book_id=book_id,
                state="accepted",
                generation=1,
                ordinal=1,
                conditions_id=conditions.id,
                run_id=run_active.id,
                root_id=r_successor.id,
                scope_id=sc_successor.id,
                context={
                    "schema_version": 1,
                    "stage": "translation_unit",
                    "ordered_block_ids": ["s2-b4"],
                },
            )
        )
        from linguary.adapters.db.models import RecoveryRootRow

        superseded_row = tx.work._session.get(RecoveryRootRow, r_superseded.id)
        assert superseded_row is not None
        superseded_row.superseded_by = r_successor.id
        tx.work._session.flush()

    with unit_of_work.read_transaction() as tx:
        all_retried = tx.work.list_retried_block_ids(run_active.id)
        all_retried_by_book = tx.work.list_retried_block_ids(run_active.id, book_id=book_id)
        wrong_book = tx.work.list_retried_block_ids(run_active.id, book_id="other-book")
        sec1_retried = tx.work.list_retried_block_ids(run_active.id, section_id=sec1.id, book_id=book_id)
        sec2_retried = tx.work.list_retried_block_ids(run_active.id, section_id=sec2.id, book_id=book_id)
        other_retried = tx.work.list_retried_block_ids(run_other.id, book_id=book_id)

    assert all_retried == frozenset({"s1-b2", "s1-b3", "s1-b4", "s2-b1"})
    assert all_retried_by_book == all_retried
    assert wrong_book == frozenset()
    assert "s2-b3" not in all_retried
    assert "s2-b4" not in all_retried
    assert other_retried == frozenset({"s2-b2"})

    sec1_block_ids = frozenset(b.id for b in sec1.ordered_blocks)
    sec2_block_ids = frozenset(b.id for b in sec2.ordered_blocks)
    assert sec1_retried == (all_retried & sec1_block_ids) == frozenset({"s1-b2", "s1-b3", "s1-b4"})
    assert sec2_retried == (all_retried & sec2_block_ids) == frozenset({"s2-b1"})
