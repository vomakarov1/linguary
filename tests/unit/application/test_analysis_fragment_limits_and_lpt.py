"""Unit tests for Task 2.2: analysis fragment limits, LPT wave ordering, and CHAPTER_CORRECTION queue priority."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from analysis_fakes import (
    BOOK_ID,
    FakeLanguageDetector,
    FakeTaskQueue,
    FakeUnitOfWork,
    make_analysis_document,
    make_analysis_section,
    make_book_record,
    make_chapter_analysis,
)

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.runtime.task_store import SqliteTaskStore
from linguary.application.context_builder import ContextBuilder, snapshot_prompt_templates
from linguary.application.retry_policy import RetryPolicy
from linguary.application.token_budget import (
    narrative_max_fragment_blocks_for,
    pedagogical_max_fragment_blocks_for,
)
from linguary.application.use_cases.analyze_chapter import (
    DEFAULT_MAX_NARRATIVE_FRAGMENT_CHARS,
    DEFAULT_MAX_NARRATIVE_FRAGMENT_WEIGHT,
    DEFAULT_MAX_PEDAGOGICAL_FRAGMENT_WEIGHT,
    AnalyzeChapter,
    AnalyzeChapterCommand,
    ChapterAnalysisSequence,
)
from linguary.domain import LLMCallStage, TaskIdentity, TaskType

NARRATIVE = LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE
COMMAND = AnalyzeChapterCommand(BOOK_ID, "section-1")


def _nar_reply(aliases: tuple[str, ...]) -> FakeReply:
    return FakeReply.of_payload(
        dict(
            translation_instructions="Сохранять авторский голос.",
            chapter_summary="Allie and Nick walk along the stone path.",
            glossary_candidates=[],
            context_facts=[],
            scenes=[
                dict(
                    start_block_id=aliases[0],
                    end_block_id=aliases[-1],
                    summary="Элли и Ник идут по каменной тропе.",
                    location="Stone Path",
                    participants=["Allie", "Nick"],
                    visual_facts=[],
                    visual_assumptions=[],
                )
            ],
        )
    )


def _ped_reply(aliases: tuple[str, ...]) -> FakeReply:
    return FakeReply.of_payload(
        dict(
            treatment_plan=[
                dict(source_block_id=alias, treatment="READ_AS_IS") for alias in aliases
            ],
            before_you_read=[],
            difficulties=[],
            before_you_read_evidence=[],
        )
    )


def _make_analyzer(
    uow: FakeUnitOfWork | SqlAlchemyUnitOfWork,
    client: FakeLLMClient,
    *,
    english_help: bool = False,
    max_fragment_blocks: int = 160,
    max_output_tokens: int = 32_768,
    extract_scene_visual_facts: bool = False,
    max_concurrency: int = 1,
    staged_analysis: bool = True,
) -> AnalyzeChapter:
    context = ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level="b2",
        prompt_templates=snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level="b2",
            profile="content-plan-v3",
            english_help=english_help,
        ),
    )
    return AnalyzeChapter(
        unit_of_work=uow,  # type: ignore[arg-type]
        llm_client=client,
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=0.85,
        context_builder=context,
        max_fragment_blocks=max_fragment_blocks,
        max_output_tokens=max_output_tokens,
        extract_scene_visual_facts=extract_scene_visual_facts,
        max_concurrency=max_concurrency,
        staged_analysis=staged_analysis,
    )


def test_pedagogical_max_fragment_blocks_bilingual_and_english_help() -> None:
    """Bilingual pedagogical scales up to 150 blocks (//210, floor 45); english_help scales up to 100 (//330, floor 30)."""
    uow = FakeUnitOfWork(
        document=make_analysis_document((make_analysis_section(texts=("Hello world.",)),)),
        book=make_book_record(),
    )
    client = FakeLLMClient([])

    assert (
        _make_analyzer(
            uow, client, english_help=False, max_fragment_blocks=160, max_output_tokens=32_768
        )._pedagogical_max_fragment_blocks()
        == 150
    )
    assert (
        _make_analyzer(
            uow, client, english_help=False, max_fragment_blocks=160, max_output_tokens=25_600
        )._pedagogical_max_fragment_blocks()
        == 121
    )
    assert (
        _make_analyzer(
            uow, client, english_help=False, max_fragment_blocks=160, max_output_tokens=10_000
        )._pedagogical_max_fragment_blocks()
        == 47
    )
    assert (
        _make_analyzer(
            uow, client, english_help=False, max_fragment_blocks=160, max_output_tokens=8_000
        )._pedagogical_max_fragment_blocks()
        == 45
    )
    assert (
        _make_analyzer(
            uow, client, english_help=False, max_fragment_blocks=30, max_output_tokens=32_768
        )._pedagogical_max_fragment_blocks()
        == 30
    )

    assert (
        _make_analyzer(
            uow, client, english_help=True, max_fragment_blocks=160, max_output_tokens=32_768
        )._pedagogical_max_fragment_blocks()
        == 99
    )
    assert (
        _make_analyzer(
            uow, client, english_help=True, max_fragment_blocks=160, max_output_tokens=10_000
        )._pedagogical_max_fragment_blocks()
        == 30
    )
    for eh in (False, True):
        for max_output in (8_000, 10_000, 25_600, 32_768, 100_000):
            analyzer = _make_analyzer(
                uow, client, english_help=eh, max_fragment_blocks=160, max_output_tokens=max_output
            )
            assert analyzer._pedagogical_max_fragment_blocks() == pedagogical_max_fragment_blocks_for(
                {"max_fragment_blocks": 160, "max_output_tokens": max_output},
                english_help=eh,
            )
    assert DEFAULT_MAX_NARRATIVE_FRAGMENT_CHARS == 32_000
    assert DEFAULT_MAX_NARRATIVE_FRAGMENT_WEIGHT == 48_000
    assert DEFAULT_MAX_PEDAGOGICAL_FRAGMENT_WEIGHT == 48_000


def test_narrative_max_fragment_blocks_stays_synced_with_token_budget() -> None:
    """_narrative_max_fragment_blocks stays 140 at 32K and matches token_budget to prevent SHA drift."""
    uow = FakeUnitOfWork(
        document=make_analysis_document((make_analysis_section(texts=("Hello world.",)),)),
        book=make_book_record(),
    )
    client = FakeLLMClient([])

    for extract_visual in (False, True):
        for max_output in (10_000, 32_768, 100_000):
            analyzer = _make_analyzer(
                uow,
                client,
                max_fragment_blocks=160,
                max_output_tokens=max_output,
                extract_scene_visual_facts=extract_visual,
            )
            expected = narrative_max_fragment_blocks_for(
                {"max_fragment_blocks": 160, "max_output_tokens": max_output},
                extract_scene_visual_facts=extract_visual,
            )
            assert analyzer._narrative_max_fragment_blocks() == expected

    assert (
        _make_analyzer(
            uow,
            client,
            max_fragment_blocks=160,
            max_output_tokens=32_768,
            extract_scene_visual_facts=False,
        )._narrative_max_fragment_blocks()
        == 140
    )


async def test_bilingual_180_block_chapter_splits_into_two_pedagogical_fragments_and_preserves_english_help(
    tmp_path: Path,
) -> None:
    """A 180-block / ~25 KB bilingual chapter splits into 2 pedagogical fragments; english_help keeps 24K char cap."""

    class RecordingStagedClient(FakeLLMClient):
        supports_staged_analysis = True

        def __init__(self) -> None:
            super().__init__([])
            self.narrative_sizes: list[int] = []
            self.pedagogical_sizes: list[int] = []

        async def generate(self, request):
            aliases = tuple(f"b{i}" for i in range(1, len(request.ordered_block_ids) + 1))
            if request.stage == NARRATIVE:
                self.narrative_sizes.append(len(aliases))
                reply = _nar_reply(aliases)
            else:
                self.pedagogical_sizes.append(len(aliases))
                reply = _ped_reply(aliases)
            return await FakeLLMClient([reply]).generate(request)

    def _run_db(name: str, texts: tuple[str, ...]):
        engine = create_database_engine(tmp_path / f"{name}.db")
        Base.metadata.create_all(engine)
        uow = SqlAlchemyUnitOfWork.for_engine(engine)
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(make_analysis_document((make_analysis_section(texts=texts),)))
        return engine, uow

    # 180 blocks * ~145 chars = ~26 KB total.
    texts_180 = tuple(
        f"Paragraph {i + 1:03d}: Allie and Nick walked quietly along the stone path under a pale lantern as the cold evening mist rolled across the meadow."
        for i in range(180)
    )
    engine_180, uow_180 = _run_db("b180", texts_180)
    try:
        client_180 = RecordingStagedClient()
        result_180 = await _make_analyzer(
            uow_180, client_180, english_help=False, max_fragment_blocks=160, max_output_tokens=32_768
        )(COMMAND)
        assert result_180.analysis.is_complete
        assert client_180.pedagogical_sizes == [90, 90]
        assert client_180.narrative_sizes == [90, 90]
    finally:
        engine_180.dispose()

    # 70 blocks * ~435 chars = ~30.5 KB, weight = 30.5K + 70*120 = 38.9K <= 48K:
    # fits in 1 narrative fragment (under 32K chars / 48K weight / overhead 120) and 1 bilingual pedagogical fragment.
    texts_70 = tuple(
        f"Block {i + 1:02d}: " + ("The long corridor stretched onward into shadow. " * 9)
        for i in range(70)
    )
    engine_70, uow_70 = _run_db("b70", texts_70)
    try:
        client_70 = RecordingStagedClient()
        result_70 = await _make_analyzer(
            uow_70, client_70, english_help=False, max_fragment_blocks=160, max_output_tokens=32_768
        )(COMMAND)
        assert result_70.analysis.is_complete
        assert client_70.narrative_sizes == [70]
        assert client_70.pedagogical_sizes == [70]
    finally:
        engine_70.dispose()

    # 30 blocks * ~860 chars = ~25.8 KB: exceeds english_help max_chars=24_000 (splits into 2),
    # while bilingual max_chars=32_000 keeps it in 1 fragment.
    texts_30_long = tuple(
        f"Long {i + 1:02d}: " + ("The quiet lantern glowed beside the oak doorframe. " * 17)
        for i in range(30)
    )
    engine_eh, uow_eh = _run_db("b30_eh", texts_30_long)
    try:
        client_eh = RecordingStagedClient()
        result_eh = await _make_analyzer(
            uow_eh, client_eh, english_help=True, max_fragment_blocks=160, max_output_tokens=32_768
        )(COMMAND)
        assert result_eh.analysis.is_complete
        assert client_eh.pedagogical_sizes == [15, 15]
    finally:
        engine_eh.dispose()


def test_chapter_analysis_sequence_lpt_orders_story_sections_only_in_parallel_wave() -> None:
    """In parallel waves with max_concurrency > 1, only story sections use LPT; non-story stay in place."""
    titlepage = make_analysis_section(
        section_id="titlepage",
        title="Title Page",
        order=0,
        texts=("Novel Title",),
    )
    ch1 = make_analysis_section(
        section_id="section-1",
        title="Chapter 1",
        order=1,
        texts=("Short seed chapter.",),
    )
    part2 = make_analysis_section(
        section_id="part-2",
        title="PART TWO",
        order=2,
        texts=("PART TWO", "Into the Mist"),
    )
    ch2 = make_analysis_section(
        section_id="section-2",
        title="Chapter 2",
        order=3,
        texts=("A" * 50,),
    )
    ch3 = make_analysis_section(
        section_id="section-3",
        title="Chapter 3",
        order=4,
        texts=("B" * 600,),
    )
    ch4 = make_analysis_section(
        section_id="section-4",
        title="Chapter 4",
        order=5,
        texts=("C" * 250,),
    )
    part3 = make_analysis_section(
        section_id="part-3",
        title="PART THREE",
        order=6,
        texts=("PART THREE", "The Return"),
    )
    ch5 = make_analysis_section(
        section_id="section-5",
        title="Chapter 5",
        order=7,
        texts=("D" * 400,),
    )
    ch6 = make_analysis_section(
        section_id="section-6",
        title="Chapter 6",
        order=8,
        texts=("E" * 250,),
    )

    document = make_analysis_document(
        (titlepage, ch1, part2, ch2, ch3, ch4, part3, ch5, ch6)
    )
    assert document.is_non_story_section(titlepage) is True
    assert document.is_non_story_section(part2) is True
    assert document.is_non_story_section(part3) is True
    for story in (ch1, ch2, ch3, ch4, ch5, ch6):
        assert document.is_non_story_section(story) is False

    # Case 1: seed_first_chapter=True, sequential_analysis=False, max_concurrency=4.
    uow = FakeUnitOfWork(document=document, book=make_book_record())
    uow.work = SimpleNamespace(
        latest_conditions=lambda _: SimpleNamespace(
            id="cond-parallel",
            payload={"checks": {"seed_first_chapter": True, "sequential_analysis": False}},
        )
    )  # type: ignore[attr-defined]
    analyzer_par = _make_analyzer(uow, FakeLLMClient([]), max_concurrency=4)
    seq_par = ChapterAnalysisSequence(
        unit_of_work=uow,  # type: ignore[arg-type]
        queue=FakeTaskQueue(),  # type: ignore[arg-type]
        analyze_chapter=analyzer_par,
        seed_first_chapter=True,
        sequential_analysis=False,
    )
    # Seed wave stays untouched: titlepage + section-1.
    assert seq_par._section_ids_for_wave(BOOK_ID) == ["titlepage", "section-1"]

    # After titlepage and section-1 are analyzed, Wave 2 applies LPT to story sections only,
    # keeping part-2 (index 0) and part-3 (index 4) at their exact positions, breaking ties by order.
    uow.analyses.save(BOOK_ID, make_chapter_analysis(id="a-tp", section_id=titlepage.id))
    uow.analyses.save(BOOK_ID, make_chapter_analysis(id="a-1", section_id=ch1.id))
    assert seq_par._section_ids_for_wave(BOOK_ID) == [
        "part-2",
        "section-3",  # 600
        "section-5",  # 400
        "section-4",  # 250 (order 5)
        "part-3",
        "section-6",  # 250 (order 8)
        "section-2",  # 50
    ]

    # Case 2: max_concurrency == 1 keeps exact reading order even in parallel wave.
    analyzer_seq_conc = _make_analyzer(uow, FakeLLMClient([]), max_concurrency=1)
    seq_conc1 = ChapterAnalysisSequence(
        unit_of_work=uow,  # type: ignore[arg-type]
        queue=FakeTaskQueue(),  # type: ignore[arg-type]
        analyze_chapter=analyzer_seq_conc,
        seed_first_chapter=True,
        sequential_analysis=False,
    )
    assert seq_conc1._section_ids_for_wave(BOOK_ID) == [
        "part-2",
        "section-2",
        "section-3",
        "section-4",
        "part-3",
        "section-5",
        "section-6",
    ]

    # Case 3: seed_first_chapter=False, sequential_analysis=False, max_concurrency=4.
    uow_no_seed = FakeUnitOfWork(document=document, book=make_book_record())
    uow_no_seed.work = SimpleNamespace(
        latest_conditions=lambda _: SimpleNamespace(
            id="cond-no-seed",
            payload={"checks": {"seed_first_chapter": False, "sequential_analysis": False}},
        )
    )  # type: ignore[attr-defined]
    seq_no_seed = ChapterAnalysisSequence(
        unit_of_work=uow_no_seed,  # type: ignore[arg-type]
        queue=FakeTaskQueue(),  # type: ignore[arg-type]
        analyze_chapter=_make_analyzer(uow_no_seed, FakeLLMClient([]), max_concurrency=4),
        seed_first_chapter=False,
        sequential_analysis=False,
    )
    assert seq_no_seed._section_ids_for_wave(BOOK_ID) == [
        "titlepage",
        "section-3",  # 600
        "part-2",
        "section-5",  # 400
        "section-4",  # 250 (order 5)
        "section-6",  # 250 (order 8)
        "part-3",
        "section-2",  # 50
        "section-1",  # 19
    ]

    # Case 4: sequential_analysis=True with max_concurrency > 1 keeps strict reading order (next section only).
    uow_seq = FakeUnitOfWork(document=document, book=make_book_record())
    uow_seq.work = SimpleNamespace(
        latest_conditions=lambda _: SimpleNamespace(
            id="cond-seq",
            payload={"checks": {"seed_first_chapter": False, "sequential_analysis": True}},
        )
    )  # type: ignore[attr-defined]
    uow_seq.analyses.save(BOOK_ID, make_chapter_analysis(id="a-tp", section_id=titlepage.id))
    uow_seq.analyses.save(BOOK_ID, make_chapter_analysis(id="a-1", section_id=ch1.id))
    uow_seq.analyses.save(BOOK_ID, make_chapter_analysis(id="a-p2", section_id=part2.id))
    seq_strict = ChapterAnalysisSequence(
        unit_of_work=uow_seq,  # type: ignore[arg-type]
        queue=FakeTaskQueue(),  # type: ignore[arg-type]
        analyze_chapter=_make_analyzer(uow_seq, FakeLLMClient([]), max_concurrency=4),
        seed_first_chapter=False,
        sequential_analysis=True,
    )
    assert seq_strict._section_ids_for_wave(BOOK_ID) == ["section-2"]
    uow_seq.analyses.save(BOOK_ID, make_chapter_analysis(id="a-2", section_id=ch2.id))
    assert seq_strict._section_ids_for_wave(BOOK_ID) == ["section-3"]


def test_sqlite_task_store_prioritizes_chapter_correction_ahead_of_translation_and_illustrations(
    tmp_path: Path,
) -> None:
    """CHAPTER_CORRECTION (-1) is claimed before PROCESS_TRANSLATION_UNIT (0) and illustrations (+1)."""
    engine = create_database_engine(tmp_path / "priority.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    store = SqliteTaskStore.for_engine(engine)
    try:
        with uow.transaction() as tx:
            tx.books.add(make_book_record())

        ill_ref = store.enqueue(
            TaskIdentity(
                book_id=BOOK_ID,
                task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
                scope_id="char-1",
            )
        )
        ill_ch = store.enqueue(
            TaskIdentity(
                book_id=BOOK_ID,
                task_type=TaskType.PREPARE_CHAPTER_ILLUSTRATIONS,
                scope_id="section-1",
            )
        )
        unit_1 = store.enqueue(
            TaskIdentity(
                book_id=BOOK_ID,
                task_type=TaskType.PROCESS_TRANSLATION_UNIT,
                scope_id="section-1:unit-1",
            )
        )
        unit_2 = store.enqueue(
            TaskIdentity(
                book_id=BOOK_ID,
                task_type=TaskType.PROCESS_TRANSLATION_UNIT,
                scope_id="section-1:unit-2",
            )
        )
        correction = store.enqueue(
            TaskIdentity(
                book_id=BOOK_ID,
                task_type=TaskType.CHAPTER_CORRECTION,
                scope_id="section-1",
            )
        )

        claimed = [store.claim_next_pending() for _ in range(6)]
        assert [task.id if task is not None else None for task in claimed] == [
            correction.id,
            unit_1.id,
            unit_2.id,
            ill_ref.id,
            ill_ch.id,
            None,
        ]
    finally:
        engine.dispose()


def test_sqlite_task_store_paused_book_chapter_correction_does_not_block_unpaused_book_unit(
    tmp_path: Path,
) -> None:
    """A paused book's high-priority CHAPTER_CORRECTION does not block another book's PROCESS_TRANSLATION_UNIT."""
    from dataclasses import replace
    from datetime import UTC, datetime
    from uuid import uuid4

    from linguary.domain.book_conditions import BookConditions

    engine = create_database_engine(tmp_path / "paused_priority.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    store = SqliteTaskStore.for_engine(engine)
    try:
        paused_book_id = "book-paused"
        active_book_id = "book-active"
        paused_conditions_id = str(uuid4())
        with uow.transaction() as tx:
            tx.books.add(replace(make_book_record(), id=paused_book_id))
            tx.books.add(replace(make_book_record(), id=active_book_id))
            tx.work.add_conditions(
                BookConditions(
                    id=paused_conditions_id,
                    book_id=paused_book_id,
                    revision=1,
                    payload={"schema_version": 1, "source_language": "en"},
                    created_at=datetime.now(UTC),
                )
            )
            tx.work.set_book_paused(paused_book_id, paused_conditions_id, True)

        paused_correction = store.enqueue(
            TaskIdentity(
                book_id=paused_book_id,
                task_type=TaskType.CHAPTER_CORRECTION,
                scope_id="section-1",
            )
        )
        active_unit = store.enqueue(
            TaskIdentity(
                book_id=active_book_id,
                task_type=TaskType.PROCESS_TRANSLATION_UNIT,
                scope_id="section-1:unit-1",
            )
        )

        claimed = store.claim_next_pending()
        assert claimed is not None
        assert claimed.id == active_unit.id
        assert store.claim_next_pending() is None

        # Once unpaused, the CHAPTER_CORRECTION becomes claimable.
        with uow.transaction() as tx:
            tx.work.set_book_paused(paused_book_id, paused_conditions_id, False)
        resumed_claim = store.claim_next_pending()
        assert resumed_claim is not None
        assert resumed_claim.id == paused_correction.id
    finally:
        engine.dispose()
