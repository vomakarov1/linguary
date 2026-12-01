"""Unit tests for Task 2.7: ProcessChapter unit-packing wiring, LPT ordering, and container wiring."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest

from linguary.adapters.config.settings import (
    AppSettings,
    CheckSettings,
    LLMSettings,
    StorageSettings,
    WorkerPoolSettings,
)
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient
from linguary.adapters.runtime import SqliteTaskQueue
from linguary.application.context_builder import ContextBuilder
from linguary.application.ports.persistence import BookRecord
from linguary.application.retry_policy import RetryPolicy
from linguary.application.use_cases import process_chapter as pc_mod
from linguary.application.use_cases.process_chapter import (
    ChapterProcessingSequence,
    ProcessChapter,
    ProcessChapterCommand,
)
from linguary.application.validators import TranslationResultValidator
from linguary.composition import build_application
from linguary.composition.book_runtime import conditions_payload
from linguary.composition.migrations import apply_migrations
from linguary.domain import (
    BlockTreatment,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    ChapterAnalysis,
    DocumentBlock,
    DocumentSection,
    GlossarySnapshot,
    LLMSettingsSnapshot,
    ProcessingRun,
    ProcessingRunStatus,
    SourceReference,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    HelpEvidence,
    RequiredPoint,
    SourceAnchor,
    artifact_key,
)


def _validator() -> TranslationResultValidator:
    return TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=25,
        repetition_ngram_size=4,
        repetition_min_repeats=3,
    )


@contextmanager
def _seed_chapter_for_packing(
    tmp_path: Path,
    *,
    block_count: int = 8,
    content_plan_factory: Any = None,
    notes_only: bool = False,
) -> Iterator[tuple[SqlAlchemyUnitOfWork, CanonicalDocument, tuple[DocumentBlock, ...]]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / f"speed_v2_{uuid4().hex[:8]}.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    try:
        uow = SqlAlchemyUnitOfWork.for_engine(engine)

        block_type = BlockType.FOOTNOTE if notes_only else BlockType.PARAGRAPH
        blocks = tuple(
            DocumentBlock.create(
                document_id="book-1",
                section_id="sec-1",
                type=block_type,
                order=i,
                text=f"Paragraph {i} mentions a peculiar artifact near the door.",
                source_reference=SourceReference("ch1.xhtml", f"/body/p[{i + 1}]"),
            )
            for i in range(block_count)
        )
        section = DocumentSection(
            id="sec-1",
            document_id="book-1",
            title="Notes" if notes_only else "Chapter 1",
            order=0,
            source_resource_path="ch1.xhtml",
            blocks=blocks,
        )
        doc = CanonicalDocument(
            id="book-1",
            metadata=BookMetadata(title="Packing Story", authors=("Author",)),
            source_language="en",
            target_language="ru",
            sections=(section,),
        )
        plan = content_plan_factory(blocks) if content_plan_factory is not None else None
        analysis = ChapterAnalysis.create(
            id="an-1",
            section_id="sec-1",
            treatment_plan=TreatmentPlan.of_treatments(
                "sec-1",
                tuple((block.id, BlockTreatment.READ_AS_IS) for block in blocks),
            ),
            translation_instructions="Keep tone.",
            chapter_summary="Summary.",
            expected_block_ids=[block.id for block in blocks],
            content_plan=plan,
        )
        epub_path = tmp_path / "book.epub"
        epub_path.write_bytes(b"fake-epub")
        book = BookRecord(
            id="book-1",
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.PROCESSING,
            source_epub_path=str(epub_path),
            created_at=datetime.now(UTC),
        )
        settings = AppSettings(
            llm=LLMSettings(provider="fake", model="fake-m", api_key="k"),
            checks=CheckSettings(extract_scene_visual_facts=False),
        )
        cond_payload = conditions_payload(book, settings, revision=1)
        cond_payload["source_sha256"] = sha256(epub_path.read_bytes()).hexdigest()
        cond = BookConditions(
            id=str(uuid4()),
            book_id="book-1",
            revision=1,
            payload=cond_payload,
            created_at=datetime.now(UTC),
        )
        run = ProcessingRun(
            id="run-1",
            book_id="book-1",
            status=ProcessingRunStatus.ACTIVE,
            glossary_snapshot=GlossarySnapshot(),
            llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-m"),
        )
        with uow.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            tx.analyses.save("book-1", analysis)
            tx.work.add_conditions(cond)
            tx.runs.add(run)

        yield uow, doc, blocks
    finally:
        engine.dispose()


@contextmanager
def _seed_multi_section_book(
    tmp_path: Path,
) -> Iterator[tuple[SqlAlchemyUnitOfWork, SqliteTaskQueue, CanonicalDocument]]:
    db_path = tmp_path / f"lpt_{uuid4().hex[:8]}.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    try:
        uow = SqlAlchemyUnitOfWork.for_engine(engine)
        queue = SqliteTaskQueue.for_engine(engine)

        def _make_section(section_id: str, order: int, texts: tuple[str, ...]) -> DocumentSection:
            blocks = tuple(
                DocumentBlock.create(
                    document_id="book-lpt",
                    section_id=section_id,
                    type=BlockType.PARAGRAPH if text else BlockType.IMAGE,
                    order=idx,
                    text=text,
                    source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{idx + 1}]"),
                )
                for idx, text in enumerate(texts)
            )
            return DocumentSection(
                id=section_id,
                document_id="book-lpt",
                title=f"Section {order}",
                order=order,
                source_resource_path=f"{section_id}.xhtml",
                blocks=blocks,
            )

        sections = (
            _make_section("sec-empty", 0, ("",)),
            _make_section("sec-short", 1, ("A" * 20,)),
            _make_section("sec-longest", 2, ("B" * 120, "C" * 130)),  # 250 chars
            _make_section("sec-tie-a", 3, ("D" * 100,)),  # 100 chars, order 3
            _make_section("sec-tie-b", 4, ("E" * 60, "F" * 40)),  # 100 chars, order 4
        )
        doc = CanonicalDocument(
            id="book-lpt",
            metadata=BookMetadata(title="LPT Book", authors=("Author",)),
            source_language="en",
            target_language="ru",
            sections=sections,
        )
        book = BookRecord(
            id="book-lpt",
            metadata=doc.metadata,
            source_language="en",
            target_language="ru",
            status=BookStatus.PROCESSING,
            source_epub_path=str(tmp_path / "lpt.epub"),
            created_at=datetime.now(UTC),
        )
        run = ProcessingRun(
            id="run-lpt",
            book_id="book-lpt",
            status=ProcessingRunStatus.ACTIVE,
            glossary_snapshot=GlossarySnapshot(),
            llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-m"),
        )
        with uow.transaction() as tx:
            tx.books.add(book)
            tx.documents.save(doc)
            tx.runs.add(run)

        yield uow, queue, doc
    finally:
        engine.dispose()


def test_process_chapter_prepare_forwards_packing_params_and_uncovered_full_weight_blocks(
    tmp_path: Path,
) -> None:
    """ProcessChapter.prepare forwards scene_boundary_min_fill, read_as_is_block_weight, and uncovered difficulty owners."""

    def _make_plan(blocks: tuple[DocumentBlock, ...]) -> ContentPlan:
        # b1: uncovered single-point difficulty -> MUST be full-weight
        b1 = blocks[1]
        # b2: fully covered by before_you_read_evidence -> MUST NOT be full-weight
        b2 = blocks[2]
        # b3: partially covered (1 of 2 points covered) -> MUST be full-weight
        b3 = blocks[3]
        word = "peculiar"
        return ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=(
                Difficulty(
                    id="d-uncovered",
                    anchors=(
                        SourceAnchor(
                            b1.id, b1.text.index(word), b1.text.index(word) + len(word), word
                        ),
                    ),
                    owner_block_id=b1.id,
                    kind="vocabulary",
                    priority="useful",
                    help_kind="lexical_hint",
                    required_points=(RequiredPoint("p1", "странный"),),
                ),
                Difficulty(
                    id="d-covered",
                    anchors=(
                        SourceAnchor(
                            b2.id, b2.text.index(word), b2.text.index(word) + len(word), word
                        ),
                    ),
                    owner_block_id=b2.id,
                    kind="vocabulary",
                    priority="useful",
                    help_kind="lexical_hint",
                    required_points=(RequiredPoint("p1", "странный"),),
                ),
                Difficulty(
                    id="d-partial",
                    anchors=(
                        SourceAnchor(
                            b3.id, b3.text.index(word), b3.text.index(word) + len(word), word
                        ),
                    ),
                    owner_block_id=b3.id,
                    kind="idiom",
                    priority="critical",
                    help_kind="explanation",
                    required_points=(
                        RequiredPoint("p1", "первый аспект"),
                        RequiredPoint("p2", "второй аспект"),
                    ),
                ),
            ),
            before_you_read_evidence=(
                HelpEvidence(
                    difficulty_id="d-covered",
                    point_id="p1",
                    artifact_kind="before_you_read.explanation",
                    block_id=b2.id,
                    artifact_key=artifact_key("before_you_read.explanation", b2.id, "peculiar"),
                    body_excerpt="странный",
                ),
                HelpEvidence(
                    difficulty_id="d-partial",
                    point_id="p1",
                    artifact_kind="before_you_read.explanation",
                    block_id=b3.id,
                    artifact_key=artifact_key("before_you_read.explanation", b3.id, "peculiar"),
                    body_excerpt="первый аспект",
                ),
            ),
        )

    with _seed_chapter_for_packing(
        tmp_path, block_count=8, content_plan_factory=_make_plan
    ) as (uow, doc, blocks):
        captured_kwargs: list[dict[str, Any]] = []
        real_plan = pc_mod.plan_translation_units

        def spy_plan(*args: Any, **kwargs: Any):
            captured_kwargs.append(dict(kwargs))
            return real_plan(*args, **kwargs)

        # 8 READ_AS_IS blocks, 2 full-weight (b1, b3) -> total weight = 6*0.5 + 2*1.0 = 5.0
        # With max_unit_blocks=4 -> must split into 2 units (whereas if all 8 had weight 0.5 -> 4.0 -> 1 unit!).
        proc = ProcessChapter(
            unit_of_work=uow,
            llm_client=FakeLLMClient([]),
            retry_policy=RetryPolicy(max_attempts=1),
            validator=_validator(),
            max_unit_blocks=4,
            max_unit_source_chars=8000,
            scene_boundary_min_fill=0.65,
            read_as_is_block_weight=0.5,
            context_builder=ContextBuilder(max_unit_blocks=4),
        )

        with patch.object(pc_mod, "plan_translation_units", side_effect=spy_plan):
            _work, roots = proc.prepare(ProcessChapterCommand(book_id=doc.id, section_id="sec-1"))

        assert len(captured_kwargs) == 1
        kwargs = captured_kwargs[0]
        assert kwargs["scene_boundary_min_fill"] == pytest.approx(0.65)
        assert kwargs["read_as_is_block_weight"] == pytest.approx(0.5)
        assert frozenset(kwargs["full_weight_block_ids"]) == frozenset({blocks[1].id, blocks[3].id})
        # Because b1 and b3 retain full weight 1.0, total weight is 5.0 > max_unit_blocks=4 -> 2 roots.
        assert len(roots) == 2


def test_process_chapter_prepare_handles_none_content_plan_and_notes_only_section(
    tmp_path: Path,
) -> None:
    """None content_plan passes empty full_weight_block_ids; notes-only ignores BYR coverage."""
    # Case 1: content_plan is None
    real_plan = pc_mod.plan_translation_units
    with _seed_chapter_for_packing(
        tmp_path / "none_plan", block_count=4, content_plan_factory=None
    ) as (uow_none, doc_none, _blocks_none):
        captured_none: list[dict[str, Any]] = []

        def spy_none(*args: Any, **kwargs: Any):
            captured_none.append(dict(kwargs))
            return real_plan(*args, **kwargs)

        proc_none = ProcessChapter(
            unit_of_work=uow_none,
            llm_client=FakeLLMClient([]),
            retry_policy=RetryPolicy(max_attempts=1),
            validator=_validator(),
            read_as_is_block_weight=0.5,
        )
        with patch.object(pc_mod, "plan_translation_units", side_effect=spy_none):
            proc_none.prepare(ProcessChapterCommand(book_id=doc_none.id, section_id="sec-1"))
        assert len(captured_none) == 1
        assert frozenset(captured_none[0]["full_weight_block_ids"]) == frozenset()

    # Case 2: notes-only section ignores before_you_read_evidence (matching _process_unit)
    def _covered_plan(blocks: tuple[DocumentBlock, ...]) -> ContentPlan:
        b0 = blocks[0]
        word = "peculiar"
        return ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=(
                Difficulty(
                    id="d-note",
                    anchors=(
                        SourceAnchor(
                            b0.id, b0.text.index(word), b0.text.index(word) + len(word), word
                        ),
                    ),
                    owner_block_id=b0.id,
                    kind="vocabulary",
                    priority="useful",
                    help_kind="lexical_hint",
                    required_points=(RequiredPoint("p1", "странный"),),
                ),
            ),
            before_you_read_evidence=(
                HelpEvidence(
                    difficulty_id="d-note",
                    point_id="p1",
                    artifact_kind="before_you_read.explanation",
                    block_id=b0.id,
                    artifact_key=artifact_key("before_you_read.explanation", b0.id, "peculiar"),
                    body_excerpt="странный",
                ),
            ),
        )

    with _seed_chapter_for_packing(
        tmp_path / "notes_only",
        block_count=2,
        content_plan_factory=_covered_plan,
        notes_only=True,
    ) as (uow_notes, doc_notes, blocks_notes):
        captured_notes: list[dict[str, Any]] = []

        def spy_notes(*args: Any, **kwargs: Any):
            captured_notes.append(dict(kwargs))
            return real_plan(*args, **kwargs)

        proc_notes = ProcessChapter(
            unit_of_work=uow_notes,
            llm_client=FakeLLMClient([]),
            retry_policy=RetryPolicy(max_attempts=1),
            validator=_validator(),
            read_as_is_block_weight=0.5,
        )
        with patch.object(pc_mod, "plan_translation_units", side_effect=spy_notes):
            proc_notes.prepare(ProcessChapterCommand(book_id=doc_notes.id, section_id="sec-1"))
        assert len(captured_notes) == 1
        assert frozenset(captured_notes[0]["full_weight_block_ids"]) == frozenset({blocks_notes[0].id})


@pytest.mark.parametrize(
    "bad_value",
    [0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.5"],
)
def test_process_chapter_rejects_invalid_packing_ratios(tmp_path: Path, bad_value: Any) -> None:
    """ProcessChapter.__init__ rejects out-of-range, non-finite, or bool packing ratios."""
    with _seed_chapter_for_packing(tmp_path, block_count=1) as (uow, _, _):
        for field_name in ("scene_boundary_min_fill", "read_as_is_block_weight"):
            with pytest.raises(ValueError, match=field_name):
                ProcessChapter(
                    unit_of_work=uow,
                    llm_client=FakeLLMClient([]),
                    retry_policy=RetryPolicy(max_attempts=1),
                    validator=_validator(),
                    **{field_name: bad_value},
                )


def test_processing_sequence_section_ids_lpt_when_concurrent_and_reading_order_when_sequential(
    tmp_path: Path,
) -> None:
    """LPT order (longest first, tie-break by section.order) when max_concurrent_units > 1; reading order when == 1."""
    with _seed_multi_section_book(tmp_path) as (uow, queue, doc):
        seq_single = ChapterProcessingSequence(
            unit_of_work=uow,
            queue=queue,
            process_chapter=ProcessChapter(
                unit_of_work=uow,
                llm_client=FakeLLMClient([]),
                retry_policy=RetryPolicy(max_attempts=1),
                validator=_validator(),
                max_concurrent_units=1,
            ),
        )
        assert seq_single._section_ids_with_text(doc.id) == (
            "sec-short",
            "sec-longest",
            "sec-tie-a",
            "sec-tie-b",
        )

        seq_parallel = ChapterProcessingSequence(
            unit_of_work=uow,
            queue=queue,
            process_chapter=ProcessChapter(
                unit_of_work=uow,
                llm_client=FakeLLMClient([]),
                retry_policy=RetryPolicy(max_attempts=1),
                validator=_validator(),
                max_concurrent_units=4,
            ),
        )
        assert seq_parallel._section_ids_with_text(doc.id) == (
            "sec-longest",
            "sec-tie-a",
            "sec-tie-b",
            "sec-short",
        )


async def test_build_application_wires_packing_settings_into_process_chapter(
    tmp_path: Path,
) -> None:
    """build_application forwards LLMSettings.scene_boundary_min_fill and read_as_is_block_weight to ProcessChapter."""
    custom_settings = AppSettings(
        storage=StorageSettings(data_root=str(tmp_path / "custom")),
        llm=LLMSettings(
            provider="fake",
            model="fake-m",
            api_key="k",
            scene_boundary_min_fill=0.6,
            read_as_is_block_weight=0.5,
        ),
        worker=WorkerPoolSettings(concurrency=6),
    )
    app_custom = build_application(settings=custom_settings, llm_client=FakeLLMClient([]))
    try:
        proc = app_custom.runtime_settings.current.processing._process_chapter
        assert proc._scene_boundary_min_fill == pytest.approx(0.6)
        assert proc._read_as_is_block_weight == pytest.approx(0.5)
        assert proc._max_concurrent_units == 6
    finally:
        await app_custom.aclose()

    default_settings = AppSettings(
        storage=StorageSettings(data_root=str(tmp_path / "default")),
        llm=LLMSettings(provider="fake", model="fake-m", api_key="k"),
    )
    app_default = build_application(settings=default_settings, llm_client=FakeLLMClient([]))
    try:
        proc_default = app_default.runtime_settings.current.processing._process_chapter
        assert proc_default._scene_boundary_min_fill == pytest.approx(0.4)
        assert proc_default._read_as_is_block_weight == pytest.approx(1.0)
        assert proc_default._max_concurrent_units == 1
    finally:
        await app_default.aclose()
