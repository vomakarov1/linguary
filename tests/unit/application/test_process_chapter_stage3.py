"""Unit tests for Stage 3 wiring in `ProcessChapter` and `RegenerateBlock`."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply, LoggingLLMClient
from linguary.application.context_builder import ContextBuilder
from linguary.application.ports.persistence import BookRecord
from linguary.application.retry_policy import RetryPolicy
from linguary.application.use_cases.process_chapter import (
    ProcessChapter,
    ProcessChapterCommand,
)
from linguary.application.use_cases.regenerate_block import (
    RegenerateBlock,
    RegenerateBlockCommand,
)
from linguary.application.validators import TranslationResultValidator
from linguary.composition.book_runtime import (
    ProvenanceClient,
    conditions_payload,
)
from linguary.application.book_conditions import BookConditionsService
from linguary.composition.migrations import apply_migrations
from linguary.adapters.config.settings import AppSettings, CheckSettings, LLMSettings
from linguary.domain import (
    BeforeYouReadEntry,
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
from linguary.domain.content_plan import ContentPlan, Difficulty, RequiredPoint, SourceAnchor


def _seed_two_chapter_book(
    tmp_path: Path,
    *,
    ch2_block_count: int = 2,
) -> tuple[SqlAlchemyUnitOfWork, CanonicalDocument, ProcessingRun, str, str, Path]:
    db_path = tmp_path / "stage3_proc.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)

    ch1_blocks = (
        DocumentBlock.create(
            document_id="book-1",
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=0,
            text="Harry bought two cauldrons and muttered softly.",
            source_reference=SourceReference("ch1.xhtml", "/body/p[1]"),
        ),
    )
    ch2_blocks = tuple(
        DocumentBlock.create(
            document_id="book-1",
            section_id="sec-2",
            type=BlockType.PARAGRAPH,
            order=i,
            text=(
                "The cauldron steamed while Ron muttered in surprise."
                if i == 0
                else f"Short dialogue turn {i}."
            ),
            source_reference=SourceReference("ch2.xhtml", f"/body/p[{i + 1}]"),
        )
        for i in range(ch2_block_count)
    )
    ch3_blocks = (
        DocumentBlock.create(
            document_id="book-1",
            section_id="sec-3",
            type=BlockType.PARAGRAPH,
            order=0,
            text="A broomstick leaned beside the owl.",
            source_reference=SourceReference("ch3.xhtml", "/body/p[1]"),
        ),
    )
    sec1 = DocumentSection(
        id="sec-1",
        document_id="book-1",
        title="Chapter 1",
        order=0,
        source_resource_path="ch1.xhtml",
        blocks=ch1_blocks,
    )
    sec2 = DocumentSection(
        id="sec-2",
        document_id="book-1",
        title="Chapter 2",
        order=1,
        source_resource_path="ch2.xhtml",
        blocks=ch2_blocks,
    )
    sec3 = DocumentSection(
        id="sec-3",
        document_id="book-1",
        title="Chapter 3",
        order=2,
        source_resource_path="ch3.xhtml",
        blocks=ch3_blocks,
    )
    doc = CanonicalDocument(
        id="book-1",
        metadata=BookMetadata(title="Test Story", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec2, sec3),
    )

    an1 = ChapterAnalysis.create(
        id="an-1",
        section_id="sec-1",
        treatment_plan=TreatmentPlan.of_treatments(
            "sec-1", ((ch1_blocks[0].id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="Keep tone.",
        chapter_summary="Harry bought cauldrons.",
        expected_block_ids=[ch1_blocks[0].id],
        before_you_read=(BeforeYouReadEntry(expression="cauldrons", explanation="котлы"),),
        content_plan=ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=(
                Difficulty(
                    id="d-ch1",
                    anchors=(SourceAnchor(ch1_blocks[0].id, 31, 39, "muttered"),),
                    owner_block_id=ch1_blocks[0].id,
                    kind="vocabulary",
                    priority="useful",
                    help_kind="lexical_hint",
                    required_points=(RequiredPoint("p1", "бормотал"),),
                ),
            ),
        ),
    )
    an2 = ChapterAnalysis.create(
        id="an-2",
        section_id="sec-2",
        treatment_plan=TreatmentPlan.of_treatments(
            "sec-2", tuple((b.id, BlockTreatment.TRANSLATE) for b in ch2_blocks)
        ),
        translation_instructions="Keep tone.",
        chapter_summary="The cauldron steamed.",
        expected_block_ids=[b.id for b in ch2_blocks],
        content_plan=ContentPlan(version=3, profile="content-plan-v3"),
    )
    # Chapter 3 is AFTER Chapter 2 — its lemmas MUST NOT leak into Chapter 2!
    an3 = ChapterAnalysis.create(
        id="an-3",
        section_id="sec-3",
        treatment_plan=TreatmentPlan.of_treatments(
            "sec-3", ((ch3_blocks[0].id, BlockTreatment.TRANSLATE),)
        ),
        translation_instructions="Keep tone.",
        chapter_summary="A broomstick leaned.",
        expected_block_ids=[ch3_blocks[0].id],
        before_you_read=(BeforeYouReadEntry(expression="broomstick", explanation="метла"),),
        content_plan=ContentPlan(version=3, profile="content-plan-v3"),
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
        llm=LLMSettings(provider="fake", model="fake-m", api_key="k", max_unit_blocks=36),
        checks=CheckSettings(extract_scene_visual_facts=False),
    )
    from hashlib import sha256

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
        tx.analyses.save("book-1", an1)
        tx.analyses.save("book-1", an2)
        tx.analyses.save("book-1", an3)
        tx.work.add_conditions(cond)
        tx.runs.add(run)

    return uow, doc, run, ch2_blocks[0].id, cond.id, epub_path


def _provenance_client(
    uow: SqlAlchemyUnitOfWork,
    inner: FakeLLMClient,
    cond_id: str,
) -> ProvenanceClient:
    from hashlib import sha256

    service = BookConditionsService(
        uow,
        lambda _book, _rev: {},
        lambda: 1,
        lambda path: sha256(Path(path).read_bytes()).hexdigest(),
    )
    logged = LoggingLLMClient(
        inner=inner,
        unit_of_work=uow,
        provider="fake",
        model="fake-m",
        debug_payloads=False,
    )
    return ProvenanceClient(logged, service, cond_id)


async def test_process_chapter_forwards_max_unit_blocks_36_to_plan_translation_units(
    tmp_path: Path,
) -> None:
    """ProcessChapter(max_unit_blocks=36) passes max_blocks=36 to plan_translation_units and packs 30 short blocks into 1 unit."""
    uow, doc, _run, _, cond_id, _ = _seed_two_chapter_book(tmp_path, ch2_block_count=30)
    replies = [
        FakeReply.of_payload(
            {
                "blocks": [
                    {
                        "source_block_id": f"b{i}",
                        "treatment": "TRANSLATE",
                        "translated_text": f"Короткая реплика {i}.",
                        "glossary_hints": [],
                    }
                    for i in range(1, 31)
                ],
                "language_notes": [],
            }
        )
    ]
    client = FakeLLMClient(replies)
    seen_max_blocks: list[int] = []
    from linguary.application.use_cases import process_chapter as pc_mod

    real_plan = pc_mod.plan_translation_units

    def spy_plan(*args, **kwargs):
        seen_max_blocks.append(kwargs.get("max_blocks", -1))
        return real_plan(*args, **kwargs)

    proc = ProcessChapter(
        unit_of_work=uow,
        llm_client=_provenance_client(uow, client, cond_id),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=TranslationResultValidator(
            target_language_min_share=0.6,
            language_check_min_length=25,
            repetition_ngram_size=4,
            repetition_min_repeats=3,
        ),
        max_unit_blocks=36,
        context_builder=ContextBuilder(max_unit_blocks=36),
    )
    with patch.object(pc_mod, "plan_translation_units", side_effect=spy_plan):
        result = await proc(ProcessChapterCommand(book_id=doc.id, section_id="sec-2"))

    assert seen_max_blocks == [36]
    assert result.units == 1
    assert result.saved_blocks == 30
    assert len(client.requests) == 1


async def test_process_chapter_and_regenerate_block_deterministically_pass_prior_glossed_lemmas(
    tmp_path: Path,
) -> None:
    """Both ProcessChapter and RegenerateBlock collect previously_glossed_lemmas from earlier story chapters in all_analyses."""
    uow, doc, _run, target_block_id, cond_id, _ = _seed_two_chapter_book(
        tmp_path, ch2_block_count=2
    )

    # Translate Chapter 2 WITHOUT translating Chapter 1 first -> still deterministically sees Chapter 1's lemmas!
    proc_client = FakeLLMClient(
        [
            FakeReply.of_payload(
                {
                    "blocks": [
                        {
                            "source_block_id": "b1",
                            "treatment": "TRANSLATE",
                            "translated_text": "Котёл дымился, пока Рон удивлённо бормотал.",
                            "glossary_hints": [],
                        },
                        {
                            "source_block_id": "b2",
                            "treatment": "TRANSLATE",
                            "translated_text": "Короткая реплика.",
                            "glossary_hints": [],
                        },
                    ],
                    "language_notes": [],
                }
            )
        ]
    )
    proc = ProcessChapter(
        unit_of_work=uow,
        llm_client=_provenance_client(uow, proc_client, cond_id),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=TranslationResultValidator(
            target_language_min_share=0.6,
            language_check_min_length=25,
            repetition_ngram_size=4,
            repetition_min_repeats=3,
        ),
        max_unit_blocks=36,
        context_builder=ContextBuilder(max_unit_blocks=36),
    )
    res = await proc(ProcessChapterCommand(book_id=doc.id, section_id="sec-2"))
    assert res.saved_blocks == 2
    assert len(proc_client.requests) == 1
    proc_prompt = proc_client.requests[0].input_text
    assert "Лексика, уже объяснённая в прошлых главах" in proc_prompt
    assert "cauldron" in proc_prompt and "mutter" in proc_prompt
    assert "broomstick" not in proc_prompt

    # Now run RegenerateBlock on the first block of Chapter 2 -> also receives the exact same prior lemmas!
    regen_client = FakeLLMClient(
        [
            FakeReply.of_payload(
                {
                    "blocks": [
                        {
                            "source_block_id": "b1",
                            "treatment": "TRANSLATE",
                            "translated_text": "Котёл кипел, а Рон удивлённо пробормотал.",
                            "glossary_hints": [],
                        }
                    ],
                    "language_notes": [],
                }
            )
        ]
    )
    regen = RegenerateBlock(
        unit_of_work=uow,
        llm_client=_provenance_client(uow, regen_client, cond_id),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=TranslationResultValidator(
            target_language_min_share=0.6,
            language_check_min_length=25,
            repetition_ngram_size=4,
            repetition_min_repeats=3,
        ),
        context_builder=ContextBuilder(max_unit_blocks=36),
    )
    regen_res = await regen(
        RegenerateBlockCommand(book_id=doc.id, block_id=target_block_id)
    )
    assert regen_res.saved is True
    assert len(regen_client.requests) == 1
    regen_prompt = regen_client.requests[0].input_text
    assert "Лексика, уже объяснённая в прошлых главах" in regen_prompt
    assert "cauldron" in regen_prompt and "mutter" in regen_prompt
    assert "broomstick" not in regen_prompt


def test_process_chapter_rejects_invalid_max_unit_blocks(tmp_path: Path) -> None:
    import pytest

    uow, _, _, _, _, _ = _seed_two_chapter_book(tmp_path, ch2_block_count=1)
    validator = TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=25,
        repetition_ngram_size=4,
        repetition_min_repeats=3,
    )
    for bad in (0, -3, True, False):
        with pytest.raises(ValueError, match="max_unit_blocks"):
            ProcessChapter(
                unit_of_work=uow,
                llm_client=FakeLLMClient(),
                retry_policy=RetryPolicy(max_attempts=1),
                validator=validator,
                max_unit_blocks=bad,  # type: ignore[arg-type]
            )
