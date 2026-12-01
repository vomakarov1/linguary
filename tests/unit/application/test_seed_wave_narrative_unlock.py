"""Unit tests for WS-5.4: safe seed_first_chapter unlock via narrative_done_ids and PEDAGOGICAL barrier."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from analysis_fakes import (
    BOOK_ID,
    CONFIDENCE_THRESHOLD,
    FakeLanguageDetector,
    make_analysis_document,
    make_analysis_section,
    make_book_record,
)
from linguary.adapters.db import Base, SqlAlchemyUnitOfWork, create_database_engine
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.adapters.runtime.task_queue import SqliteTaskQueue
from linguary.application.context_builder import ContextBuilder
from linguary.application.ports.llm import LLMTransportError
from linguary.application.retry_policy import RetryPolicy
from linguary.application.task_runner import TaskRunner
from linguary.application.use_cases.analyze_chapter import (
    AnalyzeChapter,
    AnalyzeChapterCommand,
    ChapterAnalysisSequence,
)
from linguary.domain import (
    AnalysisPassKind,
    BookStatus,
    LLMCallStage,
    TaskIdentity,
    TaskStatus,
    TaskType,
)
from linguary.domain.book_conditions import BookConditions


def _builder() -> ContextBuilder:
    return ContextBuilder(
        reader_level="a2",
        content_plan_profile="content-plan-v3",
    )


def _narrative_reply(
    block_ids: tuple[str, ...],
    *,
    summary: str = "Chapter events unfold in the hall.",
    candidate_term: str | None = None,
) -> FakeReply:
    candidates = []
    if candidate_term is not None:
        candidates.append(
            {
                "source_text": candidate_term,
                "type": "person",
                "suggested_translation": f"{candidate_term}-ru",
                "confidence": 0.95,
                "model_flagged_review": False,
                "note": "",
            }
        )
    return FakeReply.of_payload(
        {
            "glossary_candidates": candidates,
            "translation_instructions": "Сохранять стиль автора.",
            "chapter_summary": summary,
            "scenes": [
                {
                    "start_block_id": block_ids[0],
                    "end_block_id": block_ids[-1],
                    "summary": "Сцена в зале.",
                    "location": "Hall",
                    "participants": [],
                    "visual_facts": [],
                    "visual_assumptions": [],
                }
            ],
            "context_facts": [],
        }
    )


def _pedagogical_reply(
    block_ids: tuple[str, ...],
    *,
    summary: str = "Events unfold in the hall.",
    difficulty_quote: str | None = None,
) -> FakeReply:
    difficulties = []
    if difficulty_quote is not None:
        difficulties.append(
            {
                "id": "d1",
                "anchors": [{"block_id": block_ids[0], "quote": difficulty_quote}],
                "owner_block_id": block_ids[0],
                "kind": "vocabulary",
                "priority": "useful",
                "help_kind": "explanation",
                "required_points": [{"id": "p1", "description": "Пояснить слово."}],
            }
        )
    return FakeReply.of_payload(
        {
            "treatment_plan": [
                {"source_block_id": bid, "treatment": "TRANSLATE"} for bid in block_ids
            ],
            "before_you_read": [],
            "before_you_read_evidence": [],
            "difficulties": difficulties,
            "reader_chapter_summary": summary,
        }
    )


def _setup_seed_db(tmp_path, db_name: str, *, include_frontmatter: bool = True):
    engine = create_database_engine(tmp_path / db_name)
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    queue = SqliteTaskQueue.for_engine(engine)
    sections_list = []
    order = 0
    if include_frontmatter:
        sections_list.append(
            make_analysis_section(
                section_id="section-front",
                title="Copyright",
                order=order,
                texts=("Copyright 2026 Publisher.",),
            )
        )
        order += 1
    sections_list.extend(
        [
            make_analysis_section(
                section_id="section-1",
                title="Chapter 1",
                order=order,
                texts=("Arthur noticed a mysterious brass lantern near the tall oak door.",),
            ),
            make_analysis_section(
                section_id="section-2",
                title="Chapter 2",
                order=order + 1,
                texts=("Nora examined the antique silver key beside the narrow staircase.",),
            ),
            make_analysis_section(
                section_id="section-3",
                title="Chapter 3",
                order=order + 2,
                texts=("They crossed the quiet wooden bridge before midnight fell.",),
            ),
        ]
    )
    document = make_analysis_document(tuple(sections_list))
    cond_id = str(uuid4())
    conditions = BookConditions(
        id=cond_id,
        book_id=BOOK_ID,
        revision=1,
        payload={
            "schema_version": 1,
            "checks": {
                "sequential_analysis": False,
                "seed_first_chapter": True,
            },
        },
        created_at=datetime.now(UTC),
    )
    with uow.transaction() as tx:
        tx.books.add(replace(make_book_record(), status=BookStatus.ANALYZING))
        tx.documents.save(document)
        tx.work.add_conditions(conditions)
    return engine, uow, queue, document, cond_id


@pytest.mark.asyncio
async def test_seed_first_chapter_unlocks_narrative_wave_on_ch1_narrative_and_waits_for_pedagogical(
    tmp_path,
):
    """WS-5.4: ch1 NARRATIVE unlocks ch2..N without duplicating ch1, survives restart, gates ch2 PEDAGOGICAL on ch1, and handles ch1 PEDAGOGICAL retry cleanly."""
    # --- Part A & B: _on_narrative_persisted unlocks ch2..N, ignores non-story, and survives restart ---
    engine, uow, queue, _doc, cond_id = _setup_seed_db(tmp_path, "seed_unlock.db", include_frontmatter=True)
    try:
        ac = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=FakeLLMClient([]),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=_builder(),
            conditions_id=cond_id,
            max_concurrency=2,
            sequential_analysis=False,
            seed_first_chapter=True,
            staged_analysis=True,
        )
        sequence = ChapterAnalysisSequence(
            unit_of_work=uow,
            queue=queue,
            analyze_chapter=ac,
            sequential_analysis=False,
            seed_first_chapter=True,
        )

        # Initial wave enqueues frontmatter + chapter 1 only (NOT chapter 2 or 3).
        initial = sequence._section_ids_for_wave(BOOK_ID)
        assert initial == ["section-front", "section-1"]

        # Start chapter 1 task (RUNNING)
        task1 = await queue.enqueue(
            TaskIdentity(book_id=BOOK_ID, task_type=TaskType.ANALYZE_CHAPTER, scope_id="section-1")
        )
        await queue.save(task1.start())

        # Non-story section narrative callback must NOT unlock chapters 2..3.
        await sequence._on_narrative_persisted(BOOK_ID, "section-front", cond_id)
        with uow.transaction() as tx:
            assert sorted(t.scope_id for t in tx.tasks.list_for_book(BOOK_ID)) == ["section-1"]

        # Content chapter 1 NARRATIVE callback unlocks chapters 2..3 immediately WITHOUT duplicating active section-1!
        await sequence._on_narrative_persisted(BOOK_ID, "section-1", cond_id)
        with uow.transaction() as tx:
            tasks = tx.tasks.list_for_book(BOOK_ID)
            scopes = [t.scope_id for t in tasks]
        assert scopes.count("section-1") == 1
        assert "section-2" in scopes
        assert "section-3" in scopes

        # Calling _section_ids_for_wave again is idempotent (active chapters are excluded).
        assert sequence._section_ids_for_wave(BOOK_ID) == []
    finally:
        engine.dispose()

    # --- Part B: Restart with active_tasks == [] but NARRATIVE(ch1) persisted in DB ---
    engine2, uow2, queue2, _doc2, cond_id2 = _setup_seed_db(tmp_path, "seed_restart.db", include_frontmatter=False)
    try:
        # Persist NARRATIVE(section-1) then fail PEDAGOGICAL so no ChapterAnalysis row exists and no active task exists.
        first_client = FakeLLMClient([
            _narrative_reply(("b1",), candidate_term="Arthur"),
            LLMTransportError("simulated crash before pedagogical"),
        ])
        ac_crash = AnalyzeChapter(
            unit_of_work=uow2,
            llm_client=first_client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=_builder(),
            conditions_id=cond_id2,
            max_concurrency=2,
            sequential_analysis=False,
            seed_first_chapter=True,
            staged_analysis=True,
        )
        with pytest.raises(LLMTransportError):
            await ac_crash(AnalyzeChapterCommand(BOOK_ID, "section-1"))

        # Fresh sequence after restart (empty in-memory _session_narrative_ready, empty active_tasks!)
        ac_restarted = AnalyzeChapter(
            unit_of_work=uow2,
            llm_client=FakeLLMClient([]),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=_builder(),
            conditions_id=cond_id2,
            max_concurrency=2,
            sequential_analysis=False,
            seed_first_chapter=True,
            staged_analysis=True,
        )
        seq_restarted = ChapterAnalysisSequence(
            unit_of_work=uow2,
            queue=queue2,
            analyze_chapter=ac_restarted,
            sequential_analysis=False,
            seed_first_chapter=True,
        )
        with uow2.transaction() as tx:
            assert tx.tasks.list_for_book(BOOK_ID) == ()
            assert tx.analyses.list_for_book(BOOK_ID) == ()
            assert tx.analyses.get_pass(BOOK_ID, "section-1", AnalysisPassKind.NARRATIVE) is not None

        wave_after_restart = seq_restarted._section_ids_for_wave(BOOK_ID)
        assert set(wave_after_restart) == {"section-1", "section-2", "section-3"}
    finally:
        engine2.dispose()

    # --- Part C: ch2 NARRATIVE runs immediately while ch1 PEDAGOGICAL is in flight, but ch2 PEDAGOGICAL waits for ch1 ---
    engine3, uow3, queue3, _doc3, cond_id3 = _setup_seed_db(tmp_path, "seed_barrier.db", include_frontmatter=False)
    try:
        events: list[str] = []
        ch2_nar_started = asyncio.Event()
        release_ch1_ped = asyncio.Event()
        ch2_ped_input_texts: list[str] = []

        class _BarrierClient:
            async def generate(self, request):
                scope = request.scope_id
                if request.stage is LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE:
                    events.append(f"nar_start:{scope}")
                    if scope == "section-2":
                        ch2_nar_started.set()
                        release_ch1_ped.set()
                    reply = _narrative_reply(
                        ("b1",),
                        summary=f"Summary of {scope}.",
                        candidate_term="Arthur" if scope == "section-1" else None,
                    )
                    return await FakeLLMClient([reply]).generate(request)
                if request.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL:
                    events.append(f"ped_start:{scope}")
                    if scope == "section-1":
                        # Wait until section-2's NARRATIVE has already started in parallel!
                        await asyncio.wait_for(release_ch1_ped.wait(), timeout=3.0)
                        reply = _pedagogical_reply(
                            ("b1",),
                            summary="Arthur found a lantern.",
                            difficulty_quote="lantern",
                        )
                        resp = await FakeLLMClient([reply]).generate(request)
                        events.append("ped_done:section-1")
                        return resp
                    if scope == "section-2":
                        ch2_ped_input_texts.append(request.input_text)
                    reply = _pedagogical_reply(("b1",), summary="Nora found a key.")
                    return await FakeLLMClient([reply]).generate(request)
                raise AssertionError(f"unexpected stage: {request.stage}")

        ac3 = AnalyzeChapter(
            unit_of_work=uow3,
            llm_client=_BarrierClient(),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=_builder(),
            conditions_id=cond_id3,
            max_concurrency=3,
            sequential_analysis=False,
            seed_first_chapter=True,
            staged_analysis=True,
        )
        seq3 = ChapterAnalysisSequence(
            unit_of_work=uow3,
            queue=queue3,
            analyze_chapter=ac3,
            sequential_analysis=False,
            seed_first_chapter=True,
        )
        # Seed only section-1 initially via start()
        with uow3.transaction() as tx:
            tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.IMPORTED))
        await seq3.start(BOOK_ID)

        runner = TaskRunner(queue=queue3, handlers={TaskType.ANALYZE_CHAPTER: seq3.run_task})

        async def _worker():
            idle = 0
            while idle < 15:
                task = await runner.run_next()
                if task is not None:
                    idle = 0
                    continue
                if await queue3.list_running():
                    await asyncio.sleep(0.01)
                    continue
                idle += 1
                await asyncio.sleep(0.01)

        await asyncio.wait_for(
            asyncio.gather(_worker(), _worker(), _worker()),
            timeout=10.0,
        )
        # section-2 NARRATIVE started BEFORE section-1 PEDAGOGICAL finished (proving parallel NARRATIVE unlock!)
        assert events.index("nar_start:section-2") < events.index("ped_done:section-1")
        # section-2 PEDAGOGICAL started STRICTLY AFTER section-1 PEDAGOGICAL finished (proving barrier!)
        assert events.index("ped_done:section-1") < events.index("ped_start:section-2")
        # section-2 PEDAGOGICAL saw chapter 1's glossed lemma ("lantern") from persisted ChapterAnalysis!
        assert ch2_ped_input_texts
        assert "lantern" in ch2_ped_input_texts[0]
    finally:
        engine3.dispose()

    # --- Part D: If ch1 PEDAGOGICAL fails and goes to retry, retry finishes only ch1 PEDAGOGICAL without re-enqueuing ch2..N ---
    engine4, uow4, queue4, _doc4, cond_id4 = _setup_seed_db(tmp_path, "seed_retry.db", include_frontmatter=False)
    try:
        ch1_ped_attempts = 0
        calls_during_retry: list[tuple[str, str]] = []
        in_retry_phase = False

        class _FailCh1PedOnceClient:
            async def generate(self, request):
                nonlocal ch1_ped_attempts
                scope = request.scope_id
                if in_retry_phase:
                    calls_during_retry.append((scope, request.stage.value))
                if request.stage is LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE:
                    return await FakeLLMClient([_narrative_reply(("b1",))]).generate(request)
                if request.stage is LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL:
                    if scope == "section-1":
                        ch1_ped_attempts += 1
                        if ch1_ped_attempts == 1:
                            raise LLMTransportError("transient ch1 pedagogical error")
                    return await FakeLLMClient([_pedagogical_reply(("b1",))]).generate(request)
                raise AssertionError(f"unexpected stage: {request.stage}")

        ac4 = AnalyzeChapter(
            unit_of_work=uow4,
            llm_client=_FailCh1PedOnceClient(),
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=CONFIDENCE_THRESHOLD,
            context_builder=_builder(),
            conditions_id=cond_id4,
            max_concurrency=3,
            sequential_analysis=False,
            seed_first_chapter=True,
            staged_analysis=True,
        )
        seq4 = ChapterAnalysisSequence(
            unit_of_work=uow4,
            queue=queue4,
            analyze_chapter=ac4,
            sequential_analysis=False,
            seed_first_chapter=True,
        )
        with uow4.transaction() as tx:
            tx.books.save(replace(tx.books.get(BOOK_ID), status=BookStatus.IMPORTED))
        await seq4.start(BOOK_ID)

        runner4 = TaskRunner(queue=queue4, handlers={TaskType.ANALYZE_CHAPTER: seq4.run_task})

        async def _drain():
            idle = 0
            while idle < 15:
                task = await runner4.run_next()
                if task is not None:
                    idle = 0
                    continue
                if await queue4.list_running():
                    await asyncio.sleep(0.01)
                    continue
                idle += 1
                await asyncio.sleep(0.01)

        # First pass: ch1 NARRATIVE succeeds & unlocks ch2..ch3; ch1 PEDAGOGICAL fails; ch2..ch3 are unblocked and complete!
        await asyncio.wait_for(asyncio.gather(_drain(), _drain(), _drain()), timeout=10.0)
        with uow4.transaction() as tx:
            analyses_after_first = {a.section_id for a in tx.analyses.list_for_book(BOOK_ID)}
            tasks_by_scope = {t.scope_id: t for t in tx.tasks.list_for_book(BOOK_ID)}
        assert analyses_after_first == {"section-2", "section-3"}
        assert tasks_by_scope["section-1"].status is TaskStatus.FAILED

        # Retry: start() should only re-queue section-1 (NOT section-2 or section-3), and section-1 only runs PEDAGOGICAL!
        in_retry_phase = True
        wave_for_retry = seq4._section_ids_for_wave(BOOK_ID)
        assert wave_for_retry == ["section-1"]
        retried_task = await seq4.start(BOOK_ID)
        assert retried_task is not None
        assert retried_task.scope_id == "section-1"
        assert retried_task.status is TaskStatus.PENDING

        await asyncio.wait_for(_drain(), timeout=10.0)
        assert calls_during_retry == [("section-1", LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL.value)]
        with uow4.transaction() as tx:
            analyses_final = {a.section_id for a in tx.analyses.list_for_book(BOOK_ID)}
            assert analyses_final == {"section-1", "section-2", "section-3"}
            assert tx.books.get(BOOK_ID).status is BookStatus.GLOSSARY_REVIEW
    finally:
        engine4.dispose()
