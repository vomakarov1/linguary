"""Tests for WS-5: unified Phase 1 fragment sizing, pipeline depth, and correction auto-reject audit."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.models import Base
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import FakeLLMClient, FakeReply
from linguary.application.context_builder import ContextBuilder, snapshot_prompt_templates
from linguary.application.correction import CorrectionInputs
from linguary.application.correction_dto import (
    CORRECTION_VERSIONS_V2,
    ChapterCorrectionReviewResponse,
    CorrectionSnapshotV2,
    CorrectionVerdict,
)
from linguary.application.ports.llm import LLMResponse
from linguary.application.retry_policy import RetryPolicy
from linguary.application.token_budget import (
    narrative_max_fragment_blocks_for,
    pedagogical_max_fragment_blocks_for,
)
from linguary.application.use_cases.analyze_chapter import (
    AnalyzeChapter,
    AnalyzeChapterCommand,
    ChapterAnalysisSequence,
    _sequential_pipeline_depth,
)
import linguary.application.use_cases.correct_chapter as correct_chapter_module
from linguary.application.use_cases.correct_chapter import (
    CorrectChapterCommand,
    CorrectChapterV2,
)
from linguary.application.validators import TranslationResultValidator
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    BookStatus,
    ChapterAnalysis,
    GlossarySnapshot,
    LLMCallStage,
    ProcessingTask,
    TaskStatus,
    TaskType,
    TreatmentPlan,
)
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import (
    CorrectionCandidate,
    CorrectionCheck,
    correction_task_identity,
)
from tests.unit.application.analysis_fakes import (
    BOOK_ID,
    FakeLanguageDetector,
    FakeTaskQueue,
    FakeUnitOfWork,
    make_analysis_document,
    make_analysis_section,
    make_book_record,
)

NARRATIVE = LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE
PEDAGOGICAL = LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL


def _builder(reader_level: str = "a2", *, english_help: bool = False) -> ContextBuilder:
    return ContextBuilder(
        content_plan_profile="content-plan-v3",
        reader_level=reader_level,
        prompt_templates=snapshot_prompt_templates(
            source_language="en",
            target_language="ru",
            reader_level=reader_level,
            profile="content-plan-v3",
            english_help=english_help,
        ),
    )


def _nar_reply(aliases: tuple[str, ...], *, summary: str = "Allie and Nick walk along the path.") -> FakeReply:
    return FakeReply.of_payload(
        dict(
            translation_instructions="Сохранять авторский голос.",
            chapter_summary=summary,
            glossary_candidates=[],
            context_facts=[],
            scenes=[
                dict(
                    start_block_id=aliases[0],
                    end_block_id=aliases[-1],
                    summary="Элли и Ник идут по тропе.",
                    location="Stone Path",
                    participants=["Allie", "Nick"],
                    visual_facts=[],
                    visual_assumptions=[],
                )
            ],
        )
    )


def _ped_reply(aliases: tuple[str, ...], *, summary: str | None = None) -> FakeReply:
    payload: dict[str, Any] = dict(
        treatment_plan=[
            dict(source_block_id=alias, treatment="READ_AS_IS") for alias in aliases
        ],
        before_you_read=[],
        difficulties=[],
        before_you_read_evidence=[],
    )
    if summary is not None:
        payload["reader_chapter_summary"] = summary
    return FakeReply.of_payload(payload)


def test_unified_fragment_limits_fit_run1_chapter_3_in_single_chunk() -> None:
    # 32_768 // 230 = 142 -> capped at 140 (>= 139 blocks of Run 1 Chapter 3!)
    assert narrative_max_fragment_blocks_for({}, extract_scene_visual_facts=False) == 140
    assert (
        narrative_max_fragment_blocks_for({"max_output_tokens": 32_768}, extract_scene_visual_facts=False)
        == 140
    )
    assert narrative_max_fragment_blocks_for({}, extract_scene_visual_facts=True) == 50
    # 32_768 // 210 = 156 -> capped at 150
    assert pedagogical_max_fragment_blocks_for({}, english_help=False) == 150
    # 32_768 // 330 = 99
    assert pedagogical_max_fragment_blocks_for({}, english_help=True) == 99

    # AnalyzeChapter delegates both limits to token_budget.py (single source of truth).
    uow = FakeUnitOfWork(
        document=make_analysis_document((make_analysis_section(texts=("Hello world.",)),)),
        book=make_book_record(),
    )
    for extract_visual in (False, True):
        for max_output in (8_000, 10_000, 32_768, 100_000):
            ac = AnalyzeChapter(
                unit_of_work=uow,  # type: ignore[arg-type]
                llm_client=FakeLLMClient([]),
                language_detector=FakeLanguageDetector(),
                retry_policy=RetryPolicy(max_attempts=1),
                glossary_confidence_threshold=0.8,
                context_builder=_builder("b2", english_help=False),
                max_fragment_blocks=160,
                max_output_tokens=max_output,
                extract_scene_visual_facts=extract_visual,
                staged_analysis=True,
            )
            assert ac._narrative_max_fragment_blocks() == narrative_max_fragment_blocks_for(
                {"max_fragment_blocks": 160, "max_output_tokens": max_output},
                extract_scene_visual_facts=extract_visual,
            )
    for english_help in (False, True):
        for max_output in (8_000, 10_000, 32_768, 100_000):
            ac = AnalyzeChapter(
                unit_of_work=uow,  # type: ignore[arg-type]
                llm_client=FakeLLMClient([]),
                language_detector=FakeLanguageDetector(),
                retry_policy=RetryPolicy(max_attempts=1),
                glossary_confidence_threshold=0.8,
                context_builder=_builder("b2", english_help=english_help),
                max_fragment_blocks=160,
                max_output_tokens=max_output,
                staged_analysis=True,
            )
            assert ac._pedagogical_max_fragment_blocks() == pedagogical_max_fragment_blocks_for(
                {"max_fragment_blocks": 160, "max_output_tokens": max_output},
                english_help=english_help,
            )


async def test_139_block_chapter_fits_in_single_narrative_and_pedagogical_chunk(tmp_path: Path) -> None:
    """A 139-block (~21 KB) chapter like Run 1 Chapter 3 runs in 1 narrative + 1 pedagogical chunk."""
    engine = create_database_engine(tmp_path / "ch3_single_chunk.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        texts_139 = tuple(
            f"Block {i + 1:03d}: Allie and Nick walked quietly along the stone path under a pale lantern as evening mist rose over the fields."
            for i in range(139)
        )
        section = make_analysis_section(section_id="section-1", title="Chapter 3", order=0, texts=texts_139)
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(make_analysis_document((section,)))

        class RecordingClient(FakeLLMClient):
            def __init__(self) -> None:
                super().__init__([])
                self.narrative_sizes: list[int] = []
                self.pedagogical_sizes: list[int] = []

            async def generate(self, request):
                aliases = tuple(f"b{i}" for i in range(1, len(request.ordered_block_ids) + 1))
                if request.stage is NARRATIVE:
                    self.narrative_sizes.append(len(aliases))
                    reply = _nar_reply(aliases)
                else:
                    self.pedagogical_sizes.append(len(aliases))
                    reply = _ped_reply(aliases)
                return await FakeLLMClient([reply]).generate(request)

        client = RecordingClient()
        analyzer = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=0.8,
            context_builder=_builder("b2"),
            max_fragment_blocks=160,
            max_output_tokens=32_768,
            extract_scene_visual_facts=False,
            staged_analysis=True,
        )
        result = await analyzer(AnalyzeChapterCommand(BOOK_ID, "section-1"))
        assert result.analysis.is_complete
        assert client.narrative_sizes == [139]
        assert client.pedagogical_sizes == [139]
    finally:
        engine.dispose()


def test_sequential_pipeline_depth_bounds() -> None:
    assert _sequential_pipeline_depth(1) == 2
    assert _sequential_pipeline_depth(2) == 2
    assert _sequential_pipeline_depth(3) == 3
    assert _sequential_pipeline_depth(4) == 4
    assert _sequential_pipeline_depth(8) == 4


async def test_chapter_analysis_sequence_uses_bounded_pipeline_depth_and_fifo_order() -> None:
    """With max_concurrency=4, staged sequential pipeline allows up to 4 active chapters in FIFO order."""
    sections = tuple(
        make_analysis_section(
            section_id=f"section-{idx}",
            title=f"Chapter {idx}",
            order=idx - 1,
            texts=(f"Chapter {idx} story paragraph.",),
        )
        for idx in range(1, 6)
    )
    document = make_analysis_document(sections)
    uow = FakeUnitOfWork(
        document=document,
        book=replace(make_book_record(), status=BookStatus.ANALYZING),
    )
    tasks_list: list[ProcessingTask] = []
    uow.tasks = SimpleNamespace(list_for_book=lambda _book_id: list(tasks_list))  # type: ignore[attr-defined]
    uow.work = SimpleNamespace(
        latest_conditions=lambda _book_id: SimpleNamespace(
            id="cond-1",
            payload={"checks": {"sequential_analysis": True, "seed_first_chapter": False}},
        ),
        is_book_paused=lambda _book_id: False,
    )  # type: ignore[attr-defined]
    queue = FakeTaskQueue()
    analyzer = AnalyzeChapter(
        unit_of_work=uow,  # type: ignore[arg-type]
        llm_client=FakeLLMClient([]),
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=0.8,
        context_builder=_builder("b2"),
        max_concurrency=4,
        staged_analysis=True,
        sequential_analysis=True,
    )
    sequence = ChapterAnalysisSequence(
        unit_of_work=uow,  # type: ignore[arg-type]
        queue=queue,  # type: ignore[arg-type]
        analyze_chapter=analyzer,
        sequential_analysis=True,
    )

    def _add_active_task(section_id: str) -> None:
        tasks_list.append(
            ProcessingTask(
                id=f"task-{section_id}",
                book_id=BOOK_ID,
                task_type=TaskType.ANALYZE_CHAPTER,
                scope_id=section_id,
                status=TaskStatus.RUNNING,
            )
        )

    # Start with section-1 active; while its narrative is pending, nothing else enqueues.
    _add_active_task("section-1")
    assert sequence._section_ids_for_wave(BOOK_ID) == []

    # section-1 narrative completes -> section-2 enqueued (2 active).
    await sequence._on_narrative_persisted(BOOK_ID, "section-1", "cond-1")
    assert [t.scope_id for t in queue.tasks] == ["section-2"]
    _add_active_task("section-2")

    # section-2 narrative completes -> section-3 enqueued (3 active, exceeding old hard cap of 2!).
    await sequence._on_narrative_persisted(BOOK_ID, "section-2", "cond-1")
    assert [t.scope_id for t in queue.tasks] == ["section-2", "section-3"]
    _add_active_task("section-3")

    # section-3 narrative completes -> section-4 enqueued (4 active == depth cap).
    await sequence._on_narrative_persisted(BOOK_ID, "section-3", "cond-1")
    assert [t.scope_id for t in queue.tasks] == ["section-2", "section-3", "section-4"]
    _add_active_task("section-4")

    # section-4 narrative completes, but 4 tasks are already active -> section-5 MUST wait (depth cap 4).
    await sequence._on_narrative_persisted(BOOK_ID, "section-4", "cond-1")
    assert [t.scope_id for t in queue.tasks] == ["section-2", "section-3", "section-4"]


async def test_wait_for_previous_story_section_uses_250ms_poll_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """_wait_for_previous_story_section polls at 0.25s instead of 0.05s to reduce idle SQLite polling."""
    sec1 = make_analysis_section(section_id="section-1", title="Chapter 1", order=0, texts=("First chapter.",))
    sec2 = make_analysis_section(section_id="section-2", title="Chapter 2", order=1, texts=("Second chapter.",))
    document = make_analysis_document((sec1, sec2))
    uow = FakeUnitOfWork(document=document, book=make_book_record())
    analyzer = AnalyzeChapter(
        unit_of_work=uow,  # type: ignore[arg-type]
        llm_client=FakeLLMClient([]),
        language_detector=FakeLanguageDetector(),
        retry_policy=RetryPolicy(max_attempts=1),
        glossary_confidence_threshold=0.8,
        context_builder=_builder("b2"),
        staged_analysis=True,
        sequential_analysis=True,
    )

    checks = iter([True, False])
    monkeypatch.setattr(analyzer, "_is_section_analysis_pending", lambda _bid, _sid: next(checks, False))

    observed_timeouts: list[float | None] = []

    async def fake_wait_for(coro, *, timeout: float | None = None):
        observed_timeouts.append(timeout)
        coro.close()
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)
    await analyzer._wait_for_previous_story_section(
        AnalyzeChapterCommand(BOOK_ID, "section-2"),
        document,
        sec2,
    )
    assert observed_timeouts == [0.25]


async def test_pedagogical_fragment_2_reuses_validated_fragment_1_a2_summary(tmp_path: Path) -> None:
    """Regression test: A2 pedagogical fragment 2 reuses validated fragment 1 summary without spurious failure."""
    engine = create_database_engine(tmp_path / "a2_summary_reuse.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    try:
        section = make_analysis_section(
            section_id="section-1",
            title="Chapter 1",
            order=0,
            texts=(
                "Nick woke up in Everlost.",
                "Allie met Lief in the green forest.",
            ),
        )
        with uow.transaction() as tx:
            tx.books.add(make_book_record())
            tx.documents.save(make_analysis_document((section,)))

        nar_summary = "Nick wakes up in Everlost and Allie meets Lief in the green forest."
        accepted_a2 = "Nick woke up in Everlost. Allie met Lief in the green forest."
        client = FakeLLMClient(
            [
                _nar_reply(("b1",), summary="Nick wakes up in Everlost."),
                _nar_reply(("b1",), summary=nar_summary),
                _ped_reply(("b1",), summary=accepted_a2),
                # Fragment 2 returns an invalid A2 summary (present tense + semicolon);
                # AnalyzeChapter must substitute the already-validated fragment 1 summary.
                _ped_reply(("b1",), summary="Nick wakes up; Allie meets Lief!"),
            ]
        )
        analyzer = AnalyzeChapter(
            unit_of_work=uow,
            llm_client=client,
            language_detector=FakeLanguageDetector(),
            retry_policy=RetryPolicy(max_attempts=1),
            glossary_confidence_threshold=0.8,
            context_builder=_builder("a2"),
            max_fragment_blocks=1,
            staged_analysis=True,
        )
        result = await analyzer(AnalyzeChapterCommand(BOOK_ID, "section-1"))
        assert result.analysis.is_complete
        assert result.analysis.chapter_summary == accepted_a2
        ped_requests = [req for req in client.requests if req.stage is PEDAGOGICAL]
        assert len(ped_requests) == 2
        assert f"Пересказ: {accepted_a2}" in ped_requests[1].input_text
    finally:
        engine.dispose()


async def test_correct_chapter_v2_auto_rejected_records_audit_fields_in_review_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When needs_human is auto-rejected (error_supported=False, evidence_valid=True), review_json records audit fields."""
    section = make_analysis_section(texts=("First sentence.", "Second sentence.", "Third sentence."))
    doc = make_analysis_document((section,))
    b1, b2, b3 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        (
            (b1.id, BlockTreatment.TRANSLATE),
            (b2.id, BlockTreatment.TRANSLATE),
            (b3.id, BlockTreatment.TRANSLATE),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-audit",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id, b3.id),
    )
    res1 = BlockProcessingResult(b1.id, BlockTreatment.TRANSLATE, translated_text="Первое предложение.")
    res2 = BlockProcessingResult(b2.id, BlockTreatment.TRANSLATE, translated_text="Второе предложение.")
    res3 = BlockProcessingResult(b3.id, BlockTreatment.TRANSLATE, translated_text="Третье предложение.")
    snapshot = CorrectionSnapshotV2(
        model="gpt-test",
        route={"provider": "openai_compatible", "base_url": "https://example.test/v1", "proxy": "", "route_id": "r1"},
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
    )
    results = {b1.id: res1, b2.id: res2, b3.id: res3}
    cond_id, run_id, task_id, group_id = str(uuid4()), str(uuid4()), str(uuid4()), str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for b in section.blocks
    }
    generations = {b1.id: 1, b2.id: 1, b3.id: 1}
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs() -> CorrectionInputs:
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,  # type: ignore[arg-type]
            conditions=conditions,  # type: ignore[arg-type]
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()

    def _make_candidate(block: Any, current_res: BlockProcessingResult, proposed_text: str) -> CorrectionCandidate:
        proposed_res = replace(current_res, translated_text=proposed_text)
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": doc.id,
                    "run_id": run.id,
                    "conditions_id": conditions.id,
                    "section_id": section.id,
                    "block_id": block.id,
                    "input_sha256": initial_inputs.checksums[block.id],
                    "input_generation": 1,
                    "group_id": group_id,
                    "proposal_attempt_id": group_id,
                    "context_sha256": initial_inputs.context_sha256,
                    "source_binding": bindings[block.id],
                    "original": {"text": block.text},
                    "current_result": asdict(current_res),
                    "result": asdict(proposed_res),
                    "proposal": {
                        "block_id": block.id,
                        "status": "corrected",
                        "translated_text": proposed_text,
                        "glossary_hints": [],
                        "language_notes": [],
                        "issues": [
                            {
                                "field_path": "translated_text",
                                "source_quote": block.text.split()[0],
                                "current_evidence": {
                                    "kind": "quote",
                                    "field_path": "translated_text",
                                    "quote": (current_res.translated_text or "").split()[0],
                                },
                                "problem": "Неточность",
                                "minimal_fix_reason": "Правка",
                            }
                        ],
                    },
                    "evidence_valid": True,
                }
            )
        )
        return CorrectionCandidate(
            candidate_id=str(uuid4()),
            book_id=doc.id,
            run_id=run.id,
            conditions_id=conditions.id,
            section_id=section.id,
            block_id=block.id,
            input_sha256=initial_inputs.checksums[block.id],
            input_generation=1,
            proposal_sha256=canonical_sha(payload),
            payload=payload,
            group_id=group_id,
            proposal_attempt_id=group_id,
        )

    cand_reject = _make_candidate(b2, res2, "Второй вариант.")
    cand_human = _make_candidate(b3, res3, "Третий вариант.")
    identity = correction_task_identity(
        book_id=doc.id,
        run_id=run.id,
        section_id=section.id,
        input_generation="gen-1",
        policy_version=snapshot.policy_version,
    )
    task = SimpleNamespace(
        id=task_id,
        book_id=doc.id,
        task_type=TaskType.CHAPTER_CORRECTION,
        scope_id=section.id,
        status=TaskStatus.RUNNING,
        attempts=1,
        operation_id=identity.operation_id,
        identity=identity,
    )
    bindings_store: dict[tuple[str, str], dict[str, Any]] = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
                "manifest": initial_inputs.manifest,
            },
        },
        ("correction_group", group_id): {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "manifest": initial_inputs.manifest,
                "block_ids": [b1.id, b2.id, b3.id],
                "unchanged_block_ids": [b1.id],
                "candidate_ids": [cand_reject.candidate_id, cand_human.candidate_id],
            },
        },
    }
    attempts_store: dict[str, Any] = {}
    recorded_states: dict[str, str] = {}
    recorded_reviews: dict[str, dict[str, Any]] = {}
    saved_checks: list[CorrectionCheck] = []
    candidates_store = {
        cand_reject.candidate_id: cand_reject,
        cand_human.candidate_id: cand_human,
    }

    class FakeWork:
        def get_binding(self, kind: str, entity_id: str) -> dict[str, Any] | None:
            return bindings_store.get((kind, entity_id))

        def bind(self, kind: str, entity_id: str, *, book_id: str, conditions_id: str, payload: Any = None, **kwargs: Any) -> None:
            bindings_store[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def get_correction_candidate(self, cid: str) -> CorrectionCandidate | None:
            return candidates_store.get(cid)

        def get_attempt(self, aid: str) -> Any:
            return attempts_store.get(aid)

        def archive_artifacts(self, items: Any) -> tuple[str, ...]:
            return tuple(str(uuid4()) for _ in items)

        def transition_attempt(self, aid: str, state: str, *, expected_state: str) -> None:
            attempts_store[aid].state = state

        def record_correction_verdict(
            self,
            candidate_id: str,
            *,
            state: str,
            review: dict[str, Any],
            **kwargs: Any,
        ) -> None:
            recorded_states[candidate_id] = state
            recorded_reviews[candidate_id] = dict(review)
            candidates_store[candidate_id] = replace(
                candidates_store[candidate_id],
                state=state,
                review=dict(review),
            )

        def replace_correction_checks(self, run_id_arg: str, section_id_arg: str, checks: Any) -> None:
            saved_checks.extend(checks)

    fake_tx = SimpleNamespace(tasks=SimpleNamespace(get=lambda _tid: task), work=FakeWork())
    monkeypatch.setattr(correct_chapter_module, "correction_inputs", lambda _tx, _bid, _sid: build_inputs())
    monkeypatch.setattr(correct_chapter_module, "task_matches_inputs", lambda *a, **kw: True)
    monkeypatch.setattr(correct_chapter_module, "finalize_response", lambda *a, **kw: None)

    class FakeReviewClient:
        async def generate(self, request: Any) -> LLMResponse:
            ctx = request.call_context
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=cond_id,
                context={**ctx.to_dict(), "task_attempt": task.attempts, "operation_id": task.operation_id},
            )
            payload = ChapterCorrectionReviewResponse(
                candidates=(
                    CorrectionVerdict(
                        candidate_id=cand_reject.candidate_id,
                        proposal_sha256=cand_reject.proposal_sha256,
                        verdict="needs_human",
                        error_supported=False,
                        evidence_valid=True,
                        minimal=True,
                        no_semantic_loss=True,
                        reason="Ошибка не подтверждена оригиналом.",
                    ),
                    CorrectionVerdict(
                        candidate_id=cand_human.candidate_id,
                        proposal_sha256=cand_human.proposal_sha256,
                        verdict="needs_human",
                        error_supported=True,
                        evidence_valid=True,
                        minimal=False,
                        no_semantic_loss=True,
                        reason="Правка избыточна, нужна ручная проверка.",
                    ),
                )
            )
            return LLMResponse(
                payload=payload, raw_content="{}", provider="test", model="gpt-test", call_context=ctx
            )

    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),  # type: ignore[arg-type]
        llm_client=FakeReviewClient(),  # type: ignore[arg-type]
        snapshot=snapshot,
        validator=TranslationResultValidator(
            target_language_min_share=0.7,
            language_check_min_length=40,
            repetition_ngram_size=5,
            repetition_min_repeats=4,
        ),
    )
    count = await handler._review_group(
        CorrectChapterCommand(doc.id, section.id, task.id),
        (cand_reject.candidate_id, cand_human.candidate_id),
    )
    assert count == 2
    assert recorded_states == {
        cand_reject.candidate_id: "auto_rejected",
        cand_human.candidate_id: "awaiting_human",
    }
    # Auto-rejected candidate records explicit audit fields while keeping decision=None.
    reject_review = recorded_reviews[cand_reject.candidate_id]
    assert reject_review["verdict"] == "needs_human"
    assert reject_review["auto_rejected"] is True
    assert reject_review["auto_rejected_reason"] == "error_not_supported"
    assert candidates_store[cand_reject.candidate_id].decision is None

    # Awaiting-human candidate does NOT get auto_rejected audit markers.
    human_review = recorded_reviews[cand_human.candidate_id]
    assert "auto_rejected" not in human_review
    assert "auto_rejected_reason" not in human_review
