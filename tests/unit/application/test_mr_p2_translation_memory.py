"""MR P2 tests: cross-chapter translation memory (`book_false_friends`, `prior_speech_markers`) and `prior_chapter_topics`."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from linguary.adapters.config.settings import AppSettings, CheckSettings, LLMSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply, LoggingLLMClient
from linguary.application.block_processing import (
    book_false_friends_from_analyses,
    prior_speech_markers_from_analyses,
)
from linguary.application.book_conditions import BookConditionsService
from linguary.application.context_builder import ContextBuilder
from linguary.application.ports.persistence import BookRecord
from linguary.application.retry_policy import RetryPolicy
from linguary.application.translation_policy import CURRENT_TRANSLATION_POLICY
from linguary.application.use_cases.analyze_chapter import (
    DEFAULT_MAX_PRIOR_CHAPTER_TOPICS,
    _prior_chapter_topics,
)
from linguary.application.use_cases.process_chapter import (
    ProcessChapter,
    ProcessChapterCommand,
)
from linguary.application.use_cases.regenerate_block import (
    RegenerateBlock,
    RegenerateBlockCommand,
)
from linguary.application.validators import TranslationResultValidator
from linguary.composition.book_runtime import ProvenanceClient, conditions_payload
from linguary.composition.migrations import apply_migrations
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
    TranslationUnit,
    TreatmentPlan,
)
from linguary.domain.book_conditions import BookConditions
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
)


def _block(
    section_id: str,
    order: int,
    text: str,
    *,
    kind: BlockType = BlockType.PARAGRAPH,
) -> DocumentBlock:
    return DocumentBlock.create(
        document_id="book-p2",
        section_id=section_id,
        type=kind,
        order=order,
        text=text,
        source_reference=SourceReference(f"{section_id}.xhtml", f"/body/p[{order + 1}]"),
    )


def _section(
    section_id: str,
    order: int,
    title: str,
    blocks: tuple[DocumentBlock, ...],
) -> DocumentSection:
    return DocumentSection(
        id=section_id,
        document_id="book-p2",
        title=title,
        order=order,
        source_resource_path=f"{section_id}.xhtml",
        blocks=blocks,
    )


def _anchor(block: DocumentBlock, quote: str) -> SourceAnchor:
    start = block.text.index(quote)
    return SourceAnchor(block.id, start, start + len(quote), quote)


def _analysis(
    analysis_id: str,
    section: DocumentSection,
    *,
    treatments: tuple[BlockTreatment, ...] | None = None,
    difficulties: tuple[Difficulty, ...] = (),
    before_you_read: tuple[BeforeYouReadEntry, ...] = (),
) -> ChapterAnalysis:
    modes = treatments or (BlockTreatment.TRANSLATE,) * len(section.blocks)
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((blk.id, mode) for blk, mode in zip(section.blocks, modes, strict=True)),
    )
    return ChapterAnalysis.create(
        id=analysis_id,
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="Keep natural tone.",
        chapter_summary=f"Summary of {section.title}.",
        expected_block_ids=[blk.id for blk in section.blocks],
        before_you_read=before_you_read,
        content_plan=ContentPlan(
            version=3,
            profile="content-plan-v3",
            difficulties=difficulties,
        ),
    )


def test_book_false_friends_and_prior_speech_markers_from_analyses_boundaries() -> None:
    """`book_false_friends` spans chapters 1..N deterministically; `prior_speech_markers` spans only 1..current-1."""
    front_blk = _block("titlepage", 0, "Actual foreword text.")
    notes_blk = _block("notes-1", 0, "Footnote sympathetic remark.", kind=BlockType.FOOTNOTE)
    ch1_blk = _block("ch-1", 0, "‘Yeh’re late, an’ yeh’re holding a magazine,’ he grunted.")
    ch2_blk1 = _block("ch-2", 0, "He had never been that nervous before.")
    ch2_blk2 = _block("ch-2", 1, "She looked nervous and muttered ‘fer sure’.")
    ch3_blk = _block("ch-3", 0, "Later she realised the nervous truth and cried ‘blimey’.")

    titlepage = _section("titlepage", 0, "Title Page", (front_blk,))
    notes_sec = _section("notes-1", 1, "Notes", (notes_blk,))
    ch1 = _section("ch-1", 2, "Chapter 1", (ch1_blk,))
    ch2 = _section("ch-2", 3, "Chapter 2", (ch2_blk1, ch2_blk2))
    ch3 = _section("ch-3", 4, "Chapter 3", (ch3_blk,))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(titlepage, notes_sec, ch1, ch2, ch3),
    )

    nervous_desc = "«nervous» здесь значит «взволнованный, встревоженный», а не «нервный»."
    an_front = _analysis(
        "an-front",
        titlepage,
        difficulties=(
            Difficulty(
                "d-front",
                (_anchor(front_blk, "Actual"),),
                front_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Не должен попадать из титула."),),
            ),
        ),
    )
    an_notes = _analysis(
        "an-notes",
        notes_sec,
        difficulties=(
            Difficulty(
                "d-notes",
                (_anchor(notes_blk, "sympathetic"),),
                notes_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Не должен попадать из примечаний."),),
            ),
        ),
    )
    an1 = _analysis(
        "an-1",
        ch1,
        difficulties=(
            Difficulty(
                "d-mag",
                (_anchor(ch1_blk, "magazine"),),
                ch1_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«magazine» — «журнал», а не «магазин»."),),
            ),
            Difficulty(
                "d-sp1",
                (_anchor(ch1_blk, "Yeh’re"), _anchor(ch1_blk, "an’"), _anchor(ch1_blk, "yeh’re")),
                ch1_blk.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Разговорные сокращения персонажа."),),
            ),
        ),
    )
    an2 = _analysis(
        "an-2",
        ch2,
        difficulties=(
            Difficulty(
                "d-nerv",
                (_anchor(ch2_blk2, "nervous"),),
                ch2_blk2.id,
                "false_friend",
                "critical",
                "explanation",
                (RequiredPoint("p1", nervous_desc),),
            ),
            Difficulty(
                "d-sp2",
                (_anchor(ch2_blk2, "fer sure"),),
                ch2_blk2.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Диалектное «fer» = «for»."),),
            ),
        ),
    )
    an3 = _analysis(
        "an-3",
        ch3,
        difficulties=(
            Difficulty(
                "d-real",
                (_anchor(ch3_blk, "realised"),),
                ch3_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«realise» — «понять, осознать»."),),
            ),
            Difficulty(
                "d-nerv-dup",
                (_anchor(ch3_blk, "nervous"),),
                ch3_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Повтор из более поздней главы."),),
            ),
            Difficulty(
                "d-sp3",
                (_anchor(ch3_blk, "blimey"),),
                ch3_blk.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Разговорное восклицание."),),
            ),
        ),
    )

    # Shuffled all_analyses order must yield identical reading-order output.
    shuffled = (an3, an_notes, an1, an_front, an2)
    false_friends = book_false_friends_from_analyses(doc, shuffled)
    assert false_friends == (
        ("magazine", "«magazine» — «журнал», а не «магазин»."),
        ("nervous", nervous_desc),
        ("realise", "«realise» — «понять, осознать»."),
    )
    assert false_friends == book_false_friends_from_analyses(
        doc, (an_front, an_notes, an1, an2, an3)
    )

    # Chapter 1 has no prior story chapters -> empty prior_speech_markers.
    assert prior_speech_markers_from_analyses(doc, ch1, shuffled) == ()
    # Chapter 2 sees ONLY Chapter 1's speech markers (case/apostrophe deduplicated), NOT its own or Ch3's.
    assert prior_speech_markers_from_analyses(doc, ch2, shuffled) == ("Yeh’re", "an’")
    # Chapter 3 sees Ch1 + Ch2 markers, respecting max_markers cap.
    assert prior_speech_markers_from_analyses(doc, ch3, shuffled) == ("Yeh’re", "an’", "fer sure")
    assert prior_speech_markers_from_analyses(doc, ch3, shuffled, max_markers=2) == ("Yeh’re", "an’")


def test_context_builder_filters_book_false_friends_and_preserves_through_lazy_input() -> None:
    """`book_false_friends` filters by unit text (incl. UK/US & wrapped anchors); neighbours never leak; `_LazyTranslationInput` keeps both."""
    b_before = _block("ch-5", 0, "A thick magazine lay on the oak table.")
    b_target = _block("ch-5", 1, "He had never been that nervous, and she realized why.")
    b_after = _block("ch-5", 2, "Another sympathetic neighbour waved.")
    sec = _section("ch-5", 4, "Chapter 5", (b_before, b_target, b_after))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec,),
    )
    analysis = _analysis(
        "an-5",
        sec,
        treatments=(
            BlockTreatment.READ_AS_IS,
            BlockTreatment.GLOSSARY_ONLY,
            BlockTreatment.READ_AS_IS,
        ),
    )
    unit = TranslationUnit.of_blocks(
        id="u-1",
        blocks=(b_target,),
        plan=analysis.treatment_plan,
    )
    nervous_desc = "Ложный друг: здесь «взволнованный, встревоженный» (без кавычек в шаблоне)."
    realise_desc = "«realise» — «понять, осознать»."
    book_ff = (
        ("magazine", "«magazine» — «журнал»."),
        ("nervous", nervous_desc),
        ("didn't realise", realise_desc),
        ("realize", "Дубликат US-написания."),
        ("sympathetic", "«sympathetic» — «сочувствующий»."),
    )
    speech_markers = ("Yeh’re", "o’", "yeh're", "fer")

    builder = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2")
    tr_ctx = builder.for_translation_unit(
        document=doc,
        section=sec,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(),
        policy_version=CURRENT_TRANSLATION_POLICY,
        book_false_friends=book_ff,
        prior_speech_markers=speech_markers,
    )
    regen_ctx = builder.for_block_regeneration(
        document=doc,
        section=sec,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(),
        policy_version=CURRENT_TRANSLATION_POLICY,
        book_false_friends=book_ff,
        prior_speech_markers=speech_markers,
    )

    for ctx in (tr_ctx, regen_ctx, tr_ctx.without_optional_neighbours(), regen_ctx.without_optional_neighbours()):
        prompt = ctx.request.input_text
        assert "Ложные друзья переводчика по этой книге" in prompt
        assert f"- nervous: {nervous_desc}" in prompt
        assert realise_desc in prompt
        # Neighbour-only false friends MUST NOT be injected into the false-friends block.
        ff_section = prompt.split("Ложные друзья переводчика по этой книге", 1)[1].split("\n\n", 1)[0]
        assert "magazine" not in ff_section
        assert "sympathetic" not in ff_section
        assert "Дубликат US-написания" not in ff_section
        # Prior speech markers deduplicated across case/apostrophe variants.
        assert "Особенности разговорной речи, уже объяснённые в прошлых главах" in prompt
        speech_line = prompt.split("Особенности разговорной речи, уже объяснённые в прошлых главах", 1)[1].splitlines()[0]
        assert "Yeh’re, o’, fer" in speech_line

    # When no false friends match and no speech markers exist, neither section is emitted.
    clean_ctx = builder.for_translation_unit(
        document=doc,
        section=sec,
        unit=unit,
        analysis=analysis,
        glossary=GlossarySnapshot(),
        book_false_friends=(("magazine", "«magazine» — «журнал»."),),
        prior_speech_markers=(),
    )
    assert "Ложные друзья переводчика по этой книге" not in clean_ctx.request.input_text
    assert "Особенности разговорной речи, уже объяснённые в прошлых главах" not in clean_ctx.request.input_text


async def test_process_chapter_and_regenerate_block_pass_book_false_friends_and_prior_speech_markers(
    tmp_path: Path,
) -> None:
    """End-to-end: block #1 (`that nervous`, GLOSSARY_ONLY) receives same-chapter block #2's `false_friend(nervous)` and Ch1 speech markers in both ProcessChapter and RegenerateBlock."""
    db_path = tmp_path / "mr_p2_e2e.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)

    ch1_b0 = _block("sec-1", 0, "‘Yeh’re reading a magazine fer fun?’ he asked.")
    ch2_b0 = _block("sec-2", 0, "He had never been that nervous in his whole life.")
    ch2_b1 = _block("sec-2", 1, "She looked nervous and muttered ‘summat strange’.")

    sec1 = _section("sec-1", 0, "Chapter 1", (ch1_b0,))
    sec2 = _section("sec-2", 1, "Chapter 2", (ch2_b0, ch2_b1))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec1, sec2),
    )

    nervous_desc = "Ложный друг: здесь «nervous» означает «взволнованный, встревоженный», а не «нервный»."
    an1 = _analysis(
        "an-1",
        sec1,
        difficulties=(
            Difficulty(
                "d-ch1-mag",
                (_anchor(ch1_b0, "magazine"),),
                ch1_b0.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«magazine» — «журнал», а не «магазин»."),),
            ),
            Difficulty(
                "d-ch1-sp",
                (_anchor(ch1_b0, "Yeh’re"), _anchor(ch1_b0, "fer")),
                ch1_b0.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Разговорные сокращения речи."),),
            ),
        ),
    )
    an2 = _analysis(
        "an-2",
        sec2,
        treatments=(BlockTreatment.GLOSSARY_ONLY, BlockTreatment.TRANSLATE),
        difficulties=(
            Difficulty(
                "d-ch2-nerv",
                (_anchor(ch2_b1, "nervous"),),
                ch2_b1.id,
                "false_friend",
                "critical",
                "explanation",
                (RequiredPoint("p1", nervous_desc),),
            ),
            Difficulty(
                "d-ch2-sp",
                (_anchor(ch2_b1, "summat"),),
                ch2_b1.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Диалектное «summat» = «something»."),),
            ),
        ),
    )

    epub_path = tmp_path / "book.epub"
    epub_path.write_bytes(b"fake-epub")
    book = BookRecord(
        id="book-p2",
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.PROCESSING,
        source_epub_path=str(epub_path),
        created_at=datetime.now(UTC),
    )
    settings = AppSettings(
        llm=LLMSettings(provider="fake", model="fake-m", api_key="k", max_unit_blocks=1),
        checks=CheckSettings(extract_scene_visual_facts=False),
    )
    cond_payload = conditions_payload(book, settings, revision=1)
    cond_payload["source_sha256"] = sha256(epub_path.read_bytes()).hexdigest()
    cond = BookConditions(
        id=str(uuid4()),
        book_id="book-p2",
        revision=1,
        payload=cond_payload,
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id="run-p2",
        book_id="book-p2",
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=GlossarySnapshot(),
        llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-m"),
    )
    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.analyses.save("book-p2", an1)
        tx.analyses.save("book-p2", an2)
        tx.work.add_conditions(cond)
        tx.runs.add(run)

    def _wrap_client(inner: FakeLLMClient) -> ProvenanceClient:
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
        return ProvenanceClient(logged, service, cond.id)

    validator = TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=25,
        repetition_ngram_size=4,
        repetition_min_repeats=3,
    )

    # Process Chapter 2 with max_unit_blocks=1 so ch2_b0 (GLOSSARY_ONLY, "that nervous") is in its own unit BEFORE ch2_b1!
    proc_client = FakeLLMClient(
        [
            FakeReply.of_payload(
                {
                    "blocks": [
                        {
                            "source_block_id": "b1",
                            "treatment": "GLOSSARY_ONLY",
                            "translated_text": None,
                            "glossary_hints": [
                                {
                                    "original": "that nervous",
                                    "translation": "настолько взволнованный",
                                    "note": None,
                                }
                            ],
                        }
                    ],
                    "language_notes": [],
                }
            ),
            FakeReply.of_payload(
                {
                    "blocks": [
                        {
                            "source_block_id": "b1",
                            "treatment": "TRANSLATE",
                            "translated_text": "Она выглядела взволнованной и пробормотала что-то странное.",
                            "glossary_hints": [],
                        }
                    ],
                    "language_notes": [
                        {
                            "source_block_id": "b1",
                            "original_excerpt": "nervous",
                            "translated_excerpt": "взволнованной",
                            "note": nervous_desc,
                        },
                        {
                            "source_block_id": "b1",
                            "original_excerpt": "summat",
                            "translated_excerpt": "что-то",
                            "note": "Диалектное «summat» означает «something».",
                        },
                    ],
                    "content_evidence": [
                        {
                            "difficulty_id": "d1",
                            "point_id": "p1",
                            "artifact_kind": "language_note.note",
                            "source_block_id": "b1",
                            "artifact_index": 0,
                            "body_excerpt": nervous_desc,
                        },
                        {
                            "difficulty_id": "d2",
                            "point_id": "p1",
                            "artifact_kind": "language_note.note",
                            "source_block_id": "b1",
                            "artifact_index": 1,
                            "body_excerpt": "Диалектное «summat» означает «something».",
                        },
                    ],
                }
            ),
        ]
    )
    proc = ProcessChapter(
        unit_of_work=uow,
        llm_client=_wrap_client(proc_client),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=validator,
        max_unit_blocks=1,
        max_concurrent_units=1,
        context_builder=ContextBuilder(max_unit_blocks=1),
    )
    proc_res = await proc(ProcessChapterCommand(book_id=doc.id, section_id="sec-2"))
    assert proc_res.saved_blocks == 2
    assert len(proc_client.requests) == 2

    # Unit 1 (ch2_b0: "that nervous") received raw RequiredPoint.description of ch2_b1's false_friend(nervous)!
    unit1_prompt = proc_client.requests[0].input_text
    assert f"- nervous: {nervous_desc}" in unit1_prompt
    unit1_ff_section = unit1_prompt.split("Ложные друзья переводчика по этой книге", 1)[1].split("\n\n", 1)[0]
    assert "magazine" not in unit1_ff_section
    assert "Yeh’re, fer" in unit1_prompt
    # Current chapter's own speech_style ("summat") MUST NOT appear in prior_speech_markers!
    speech_line_1 = unit1_prompt.split("Особенности разговорной речи, уже объяснённые в прошлых главах", 1)[1].splitlines()[0]
    assert "summat" not in speech_line_1

    # Now RegenerateBlock on ch2_b0 -> receives exact same false_friend(nervous) and Ch1 prior_speech_markers!
    regen_client = FakeLLMClient(
        [
            FakeReply.of_payload(
                {
                    "blocks": [
                        {
                            "source_block_id": "b1",
                            "treatment": "GLOSSARY_ONLY",
                            "translated_text": None,
                            "glossary_hints": [
                                {
                                    "original": "that nervous",
                                    "translation": "таким взволнованным",
                                    "note": None,
                                }
                            ],
                        }
                    ],
                    "language_notes": [],
                }
            )
        ]
    )
    regen = RegenerateBlock(
        unit_of_work=uow,
        llm_client=_wrap_client(regen_client),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=validator,
        context_builder=ContextBuilder(max_unit_blocks=1),
    )
    regen_res = await regen(RegenerateBlockCommand(book_id=doc.id, block_id=ch2_b0.id))
    assert regen_res.saved is True
    assert len(regen_client.requests) == 1
    regen_prompt = regen_client.requests[0].input_text
    assert f"- nervous: {nervous_desc}" in regen_prompt
    regen_ff_section = regen_prompt.split("Ложные друзья переводчика по этой книге", 1)[1].split("\n\n", 1)[0]
    assert "magazine" not in regen_ff_section
    assert "Yeh’re, fer" in regen_prompt
    regen_speech_line = regen_prompt.split("Особенности разговорной речи, уже объяснённые в прошлых главах", 1)[1].splitlines()[0]
    assert "summat" not in regen_speech_line
    engine.dispose()


def test_prior_chapter_topics_includes_and_preserves_false_friends_and_speech_style() -> None:
    """`_prior_chapter_topics` emits `false_friend:` and `speech_style:` lines, preserves them under topic cap, and updates pedagogical prompt/SHA."""
    ch1_b0 = _block("ch-1", 0, "‘Yeh’re looking nervous, fer sure,’ he said nervously. I realised what realizing and realise meant.")
    ch1 = _section("ch-1", 0, "Chapter 1", (ch1_b0,))
    mid_chapters = tuple(
        _section(f"ch-{idx}", idx - 1, f"Chapter {idx}", (_block(f"ch-{idx}", 0, f"Story text {idx}."),))
        for idx in range(2, 7)
    )
    target = _section("ch-7", 6, "Chapter 7", (_block("ch-7", 0, "Final chapter text."),))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(ch1, *mid_chapters, target),
    )

    an1 = _analysis(
        "an-1",
        ch1,
        difficulties=(
            Difficulty(
                "d-ff",
                (_anchor(ch1_b0, "nervous"), _anchor(ch1_b0, "nervously")),
                ch1_b0.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«nervous» — «взволнованный», а не «нервный»."),),
            ),
            Difficulty(
                "d-realise",
                tuple(_anchor(ch1_b0, word) for word in ("realised", "realizing", "realise")),
                ch1_b0.id, "false_friend", "useful", "explanation",
                (RequiredPoint("p1", "Здесь глагол означает «осознать»."),),
            ),
            Difficulty(
                "d-sp",
                (_anchor(ch1_b0, "Yeh’re"), _anchor(ch1_b0, "fer")),
                ch1_b0.id,
                "speech_style",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Разговорные сокращения речи."),),
            ),
        ),
    )
    mid_analyses = tuple(
        _analysis(
            f"an-{idx}",
            sec,
            before_you_read=tuple(
                BeforeYouReadEntry(expression=f"ch{idx}-word-{j:02d}", explanation="пояснение")
                for j in range(15)
            ),
        )
        for idx, sec in enumerate(mid_chapters, start=2)
    )
    all_analyses = (an1, *mid_analyses)

    # Sequential mode with > 60 total topics: Ch1 false_friend & speech_style MUST survive the 60-topic cap!
    seq_topics = _prior_chapter_topics(
        doc, target, all_analyses, parallel_batch=False, seed_active=False
    )
    assert len(seq_topics) == DEFAULT_MAX_PRIOR_CHAPTER_TOPICS
    assert any(t.startswith("false_friend: realize — ") for t in seq_topics)
    assert any(t.startswith("false_friend: nervous — ") for t in seq_topics)
    assert any(t.startswith("speech_style: Yeh’re, fer — ") for t in seq_topics)

    # Parallel + seed_active=True uses Ch1 seed and emits both structured lines; seed_active=False returns ().
    seed_topics = _prior_chapter_topics(
        doc, target, all_analyses, parallel_batch=True, seed_active=True
    )
    assert any(t.startswith("false_friend: nervous — ") for t in seed_topics)
    assert any(t.startswith("speech_style: Yeh’re, fer — ") for t in seed_topics)
    assert (
        _prior_chapter_topics(doc, target, all_analyses, parallel_batch=True, seed_active=False)
        == ()
    )

    # ContextBuilder pedagogical prompt + SHA-256 sensitivity.
    builder = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2")
    ctx = builder.for_chapter_pedagogical_analysis(
        doc,
        target,
        narrative_summary="Final chapter summary.",
        prior_chapter_topics=seed_topics,
    )
    assert "для false_friend соблюдай установленное значение" in ctx.request.input_text
    assert "для speech_style не дублируй уже разобранные маркеры" in ctx.request.input_text
    assert "- false_friend: nervous — " in ctx.request.input_text
    assert "- speech_style: Yeh’re, fer — " in ctx.request.input_text

    sha_plain = builder.pedagogical_input_sha256(
        doc, target, narrative_output_sha256="nsha", narrative_summary="Final chapter summary.",
        prior_chapter_topics=("used to",),
    )
    sha_with_ff = builder.pedagogical_input_sha256(
        doc, target, narrative_output_sha256="nsha", narrative_summary="Final chapter summary.",
        prior_chapter_topics=("used to", *seed_topics),
    )
    assert sha_plain != sha_with_ff


def test_book_false_friends_from_analyses_folds_safe_adverb_forms() -> None:
    """MR P1: `book_false_friends_from_analyses` deduplicates `nervously`/`nervous` via `adverb_dedup_key`."""
    ch1_blk = _block("ch-1", 0, "He laughed nervously.")
    ch2_blk = _block("ch-2", 0, "She felt nervous and could hardly speak.")
    ch1 = _section("ch-1", 0, "Chapter 1", (ch1_blk,))
    ch2 = _section("ch-2", 1, "Chapter 2", (ch2_blk,))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(ch1, ch2),
    )
    an1 = _analysis(
        "an-1",
        ch1,
        difficulties=(
            Difficulty(
                "d-nerv-1",
                (_anchor(ch1_blk, "nervously"),),
                ch1_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«nervously» — взволнованно, а не нервно."),),
            ),
        ),
    )
    an2 = _analysis(
        "an-2",
        ch2,
        difficulties=(
            Difficulty(
                "d-nerv-2",
                (_anchor(ch2_blk, "nervous"),),
                ch2_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "Повтор из главы 2."),),
            ),
            Difficulty(
                "d-hardly",
                (_anchor(ch2_blk, "hardly"),),
                ch2_blk.id,
                "false_friend",
                "useful",
                "explanation",
                (RequiredPoint("p1", "«hardly» — едва ли, а не «тяжело»."),),
            ),
        ),
    )
    assert book_false_friends_from_analyses(doc, (an1, an2)) == (
        ("nervous", "«nervously» — взволнованно, а не нервно."),
        ("hardly", "«hardly» — едва ли, а не «тяжело»."),
    )


async def test_mr_q2_prior_address_rules_in_context_builder_process_chapter_and_regenerate_block(
    tmp_path: Path,
) -> None:
    """MR Q2: parallel Ch. 4 (`Гарри → Хагрид: вы`) propagates above Ch. 5 local instructions and suppresses Ch. 5 conflicts in ProcessChapter, RegenerateBlock, and lazy context."""
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    ch4_b0 = _block("sec-4", 0, "‘Who are you?’ Harry asked politely.")
    ch5_b0 = _block("sec-5", 0, "‘Where are we going?’ Harry asked Hagrid.")
    ch5_b1 = _block("sec-5", 1, "‘Not far now,’ Hagrid grunted cheerfully.")
    ch6_b0 = _block("sec-6", 0, "‘Hello again,’ Ron said to Harry.")
    sec4 = _section("sec-4", 0, "Chapter 4", (ch4_b0,))
    sec5 = _section("sec-5", 1, "Chapter 5", (ch5_b0, ch5_b1))
    sec6 = _section("sec-6", 2, "Chapter 6", (ch6_b0,))
    doc = CanonicalDocument(
        id="book-p2",
        metadata=BookMetadata(title="Test Novel", authors=("Author",)),
        source_language="en",
        target_language="ru",
        sections=(sec4, sec5, sec6),
    )

    def _an_with_instr(aid: str, sec: DocumentSection, instr: str) -> ChapterAnalysis:
        plan = TreatmentPlan.of_treatments(
            sec.id, tuple((blk.id, BlockTreatment.TRANSLATE) for blk in sec.ordered_blocks)
        )
        return ChapterAnalysis.create(
            id=aid,
            section_id=sec.id,
            treatment_plan=plan,
            translation_instructions=instr,
            chapter_summary=f"Summary of {sec.title}.",
            expected_block_ids=tuple(blk.id for blk in sec.ordered_blocks),
        )

    an4 = _an_with_instr(
        "an-4",
        sec4,
        "- Хагрид обращается к Гарри на «ты», Гарри к Хагриду — на «вы».\n- «vault» — «сейф».",
    )
    an5 = _an_with_instr(
        "an-5",
        sec5,
        "- Сохранять живой просторечный регистр Хагрида.\n"
        "- Гарри → Хагрид: на «ты».\n"
        "- Мадам Малкин → Гарри: на «ты».",
    )
    an6 = _an_with_instr("an-6", sec6, "- Рон ↔ Гарри: на «ты».")

    glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Harry",
                translation="Гарри",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
            ),
            GlossarySnapshotEntry(
                source_text="Hagrid",
                translation="Хагрид",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
            ),
        )
    )

    # 1) Direct ContextBuilder check (including future chapter exclusion with unknown section_id & real _LazyTranslationInput)
    builder = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2")
    unit5 = TranslationUnit.of_blocks(id="u-5", blocks=(ch5_b0,), plan=an5.treatment_plan)
    unknown_an = ChapterAnalysis.create(
        id="an-unknown",
        section_id="sec-unknown",
        treatment_plan=TreatmentPlan.of_treatments("sec-unknown", (("unk-b0", BlockTreatment.TRANSLATE),)),
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=("unk-b0",),
    )
    ctx5 = builder.for_translation_unit(
        document=doc,
        section=sec5,
        unit=unit5,
        analysis=an5,
        glossary=glossary,
        policy_version=CURRENT_TRANSLATION_POLICY,
        prior_analyses=(unknown_an, an6, an5, an4),  # Unordered + unknown + self & future -> must still drop an5/an6!
    )
    english = ContextBuilder(content_plan_profile="content-plan-v3", reader_level="a2", prompt_templates={"english_help": True})
    english_ctx = english.for_translation_unit(
        document=doc, section=sec5, unit=unit5, analysis=an5, glossary=glossary,
        policy_version=CURRENT_TRANSLATION_POLICY, prior_analyses=(an4,),
    )
    assert "Установленные в предыдущих главах переводы терминов" not in english_ctx.request.input_text
    assert ctx5._input_without_optional_neighbours is not None
    assert ctx5.has_optional_neighbours is True
    for prompt in (ctx5.request.input_text, ctx5.without_optional_neighbours().request.input_text):
        header_pos = prompt.index("Установленные в предыдущих главах обращения «ты/вы»")
        local_pos = prompt.index("Указания переводчику этой главы:")
        assert "Установленные в предыдущих главах переводы терминов:\n«vault» — «сейф»" in prompt
        assert header_pos < local_pos
        assert "- Гарри → Хагрид: на «вы»" in prompt
        assert "- Хагрид → Гарри: на «ты»" in prompt
        assert "- Гарри → Хагрид: на «ты»." not in prompt
        assert "- Сохранять живой просторечный регистр Хагрида." in prompt
        assert "- Мадам Малкин → Гарри: на «ты»." in prompt
        assert "Рон → Гарри" not in prompt  # Future Ch. 6 never leaks into Ch. 5!

    # 2) Real SQLite end-to-end check for ProcessChapter (Ch. 4 and Ch. 5) and RegenerateBlock (Ch. 5)
    db_path = tmp_path / "mr_q2_e2e.db"
    apply_migrations(db_path)
    engine = create_database_engine(db_path)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    epub_path = tmp_path / "book.epub"
    epub_path.write_bytes(b"fake-epub")
    book = BookRecord(
        id=doc.id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.PROCESSING,
        source_epub_path=str(epub_path),
        created_at=datetime.now(UTC),
    )
    settings = AppSettings(
        llm=LLMSettings(provider="fake", model="fake-m", api_key="k", max_unit_blocks=1),
        checks=CheckSettings(extract_scene_visual_facts=False),
    )
    cond_payload = conditions_payload(book, settings, revision=1)
    cond_payload["source_sha256"] = sha256(epub_path.read_bytes()).hexdigest()
    cond = BookConditions(
        id=str(uuid4()),
        book_id=doc.id,
        revision=1,
        payload=cond_payload,
        created_at=datetime.now(UTC),
    )
    run = ProcessingRun(
        id="run-q2",
        book_id=doc.id,
        status=ProcessingRunStatus.ACTIVE,
        glossary_snapshot=glossary,
        llm_settings_snapshot=LLMSettingsSnapshot(provider="fake", model="fake-m"),
    )
    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.analyses.save(doc.id, an4)
        tx.analyses.save(doc.id, an5)
        tx.analyses.save(doc.id, an6)
        tx.work.add_conditions(cond)
        tx.runs.add(run)

    def _wrap_client(inner: FakeLLMClient) -> ProvenanceClient:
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
        return ProvenanceClient(logged, service, cond.id)

    validator = TranslationResultValidator(
        target_language_min_share=0.6,
        language_check_min_length=25,
        repetition_ngram_size=4,
        repetition_min_repeats=3,
    )
    reply_payload = {
        "blocks": [
            {
                "source_block_id": "b1",
                "treatment": "TRANSLATE",
                "translated_text": "— Куда мы идём? — вежливо спросил Гарри у Хагрида.",
                "glossary_hints": [],
            }
        ],
        "language_notes": [],
    }
    proc_client = FakeLLMClient(
        [
            FakeReply.of_payload(reply_payload),
            FakeReply.of_payload(reply_payload),
            FakeReply.of_payload(reply_payload),
        ]
    )
    proc = ProcessChapter(
        unit_of_work=uow,
        llm_client=_wrap_client(proc_client),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=validator,
        max_unit_blocks=1,
        context_builder=ContextBuilder(max_unit_blocks=1),
    )
    await proc(ProcessChapterCommand(book_id=doc.id, section_id="sec-4"))
    await proc(ProcessChapterCommand(book_id=doc.id, section_id="sec-5"))

    # Ch. 4 has no prior chapters -> no inherited block and no leak from Ch. 5/6.
    ch4_prompt = proc_client.requests[0].input_text
    assert "Установленные в предыдущих главах обращения «ты/вы»" not in ch4_prompt
    assert "Мадам Малкин" not in ch4_prompt

    # Ch. 5 receives Ch. 4 matrix above local instructions, suppresses conflict, ignores Ch. 6.
    ch5_prompt = proc_client.requests[1].input_text
    assert ch5_prompt.index("Установленные в предыдущих главах обращения «ты/вы»") < ch5_prompt.index(
        "Указания переводчику этой главы:"
    )
    assert "- Гарри → Хагрид: на «вы»" in ch5_prompt
    assert "- Гарри → Хагрид: на «ты»." not in ch5_prompt
    assert "Рон → Гарри" not in ch5_prompt

    # RegenerateBlock on Ch. 5 receives the exact same canonical matrix and suppression.
    regen_client = FakeLLMClient([FakeReply.of_payload(reply_payload)])
    regen = RegenerateBlock(
        unit_of_work=uow,
        llm_client=_wrap_client(regen_client),
        retry_policy=RetryPolicy(max_attempts=1),
        validator=validator,
        context_builder=ContextBuilder(max_unit_blocks=1),
    )
    regen_res = await regen(RegenerateBlockCommand(book_id=doc.id, block_id=ch5_b0.id))
    assert regen_res.saved is True
    regen_prompt = regen_client.requests[0].input_text
    assert regen_prompt.index("Установленные в предыдущих главах обращения «ты/вы»") < regen_prompt.index(
        "Указания переводчику этой главы:"
    )
    assert "- Гарри → Хагрид: на «вы»" in regen_prompt
    assert "- Гарри → Хагрид: на «ты»." not in regen_prompt
    assert "Рон → Гарри" not in regen_prompt
    engine.dispose()

