"""Unit tests for WS-5.1..5.3: exact correction byte budget, preflight max_request_bytes, and deadlock-free parallel split."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from analysis_fakes import make_analysis_document, make_analysis_section
from processing_fakes import make_validator

from linguary.application.correction import CorrectionInputs
from linguary.application.correction_dto import (
    CORRECTION_VERSIONS,
    CORRECTION_VERSIONS_V2,
    ChapterCorrectionResponse,
    ChapterCorrectionReviewResponse,
    ChapterCorrectionV2Response,
    CorrectedBlockResponse,
    CorrectionSnapshot,
    CorrectionSnapshotV2,
    CorrectionVerdict,
    UnchangedBlockResponse,
)
from linguary.application.ports.llm import (
    LLMProviderError,
    LLMRequestTooLargeError,
    LLMResponse,
)
from linguary.application.use_cases.correct_chapter import (
    CorrectChapter,
    CorrectChapterCommand,
    CorrectChapterV2,
    _chunk_correction_blocks,
)
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    ChapterAnalysis,
    GlossarySnapshot,
    TaskStatus,
    TaskType,
    TreatmentPlan,
)
from linguary.domain.content_plan import (
    ContentPlan,
    Difficulty,
    RequiredPoint,
    SourceAnchor,
    canonical_sha,
)
from linguary.domain.correction import (
    CORRECTION_POLICY_VERSION,
    CorrectionCandidate,
)
from linguary.domain.recovery import CallAttempt


def _make_v2_snapshot(*, prompt: str = "Propose instructions.", review_prompt: str = "Review instructions.") -> CorrectionSnapshotV2:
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
            "max_unit_source_chars": 20_000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt=prompt,
        review_prompt=review_prompt,
        versions=CORRECTION_VERSIONS_V2,
    )


def _make_v1_snapshot(*, prompt: str = "Legacy propose instructions.") -> CorrectionSnapshot:
    return CorrectionSnapshot(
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
            "max_unit_source_chars": 20_000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        },
        prompt=prompt,
        versions=CORRECTION_VERSIONS,
        policy_version=CORRECTION_POLICY_VERSION,
    )


def _make_sparse_fixture(total_blocks: int = 60, stride: int = 4):
    section = make_analysis_section(
        texts=tuple(
            f"Paragraph {i}: The lantern cast a long shadow across the quiet stone corridor while travelers whispered."
            for i in range(total_blocks)
        ),
    )
    doc = make_analysis_document((section,))
    blocks = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((b.id, BlockTreatment.TRANSLATE) for b in blocks),
    )
    difficulties = tuple(
        Difficulty(
            id=f"df-{i:04d}",
            anchors=(SourceAnchor(block_id=b.id, start=0, end=9, quote="Paragraph"),),
            owner_block_id=b.id,
            kind="idiom",
            priority="critical",
            help_kind="explanation",
            required_points=(
                RequiredPoint(
                    id="p1",
                    description="Подробное пояснение контекста и стилистической точности " * 8,
                ),
            ),
        )
        for i, b in enumerate(blocks)
    )
    analysis = ChapterAnalysis.create(
        id="an-sparse",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="Keep literary register consistent.",
        chapter_summary="Travelers walk down a stone corridor.",
        expected_block_ids=tuple(b.id for b in blocks),
        content_plan=ContentPlan(version=3, profile="content-plan-v3", difficulties=difficulties),
    )
    results = {
        b.id: BlockProcessingResult(
            block_id=b.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text=f"Абзац {i}: Фонарь отбрасывал длинную тень на тихий каменный коридор, пока путники перешёптывались.",
        )
        for i, b in enumerate(blocks)
    }
    snapshot = _make_v2_snapshot(
        prompt="Propose prompt " * 80,
        review_prompt="Review prompt " * 80,
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-sparse", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(id=str(uuid4()), payload={"schema_version": 1, "versions": {"validators": 3}}),
        snapshot=snapshot,
        blocks=blocks,
        results=results,
        bindings={b.id: None for b in blocks},
        input_generations={b.id: 1 for b in blocks},
    )
    flagged_ids = tuple(blocks[i].id for i in range(0, total_blocks, stride))
    return doc, section, inputs, flagged_ids


def test_chunk_correction_blocks_real_window_bytes_propose_and_review():
    """On 60 blocks with 15 sparse flagged blocks and 25KB budget, every multi-block chunk stays <= budget in propose & review."""
    from linguary.application.use_cases.correct_chapter import (
        _measure_propose_request_bytes,
        _measure_review_request_bytes,
    )

    _doc, _section, inputs, flagged_ids = _make_sparse_fixture(total_blocks=60, stride=4)
    assert len(flagged_ids) == 15
    budget = 25_000

    propose_chunks = _chunk_correction_blocks(
        flagged_ids,
        inputs,
        max_chars=20_000,
        max_request_bytes=budget,
    )
    assert tuple(bid for chunk in propose_chunks for bid in chunk) == flagged_ids
    assert len(propose_chunks) >= 2
    for chunk in propose_chunks:
        if len(chunk) > 1:
            measured = _measure_propose_request_bytes(
                inputs,
                chunk,
                instructions=inputs.snapshot.prompt,
                is_v2=True,
            )
            assert measured <= budget, f"propose chunk of {len(chunk)} blocks exceeded budget: {measured} > {budget}"

    candidates_by_block = {
        bid: SimpleNamespace(
            candidate_id=f"cand-{idx}",
            block_id=bid,
            payload={
                "current_result": asdict(inputs.results[bid]),
                "result": asdict(
                    replace(
                        inputs.results[bid],
                        translated_text=inputs.results[bid].translated_text + " Уточнённый вариант перевода. " * 10,
                    )
                ),
                "proposal": {
                    "issues": [
                        {
                            "field_path": "translated_text",
                            "problem": "Подробное описание стилистической проблемы и обоснование правки. " * 10,
                        }
                    ]
                },
            },
        )
        for idx, bid in enumerate(flagged_ids)
    }

    review_chunks = _chunk_correction_blocks(
        flagged_ids,
        inputs,
        max_chars=20_000,
        max_request_bytes=budget,
        candidates_by_block=candidates_by_block,
    )
    assert tuple(bid for chunk in review_chunks for bid in chunk) == flagged_ids
    assert len(review_chunks) >= len(propose_chunks)
    for chunk in review_chunks:
        if len(chunk) > 1:
            measured = _measure_review_request_bytes(
                inputs,
                chunk,
                candidates_by_block,
                instructions=inputs.snapshot.review_prompt,
            )
            assert measured <= budget, f"review chunk of {len(chunk)} blocks exceeded budget: {measured} > {budget}"

    # Indivisible single block whose wire bytes exceed budget must return (bid,) without infinite recursion.
    single_id = (flagged_ids[0],)
    indivisible = _chunk_correction_blocks(
        single_id,
        inputs,
        max_chars=20_000,
        max_request_bytes=1_000,
        measure_bytes=lambda _chunk: 50_000,
    )
    assert indivisible == (single_id,)


def _make_memory_correction_env(
    *,
    num_blocks: int,
    snapshot,
    max_concurrent_chunks: int = 1,
    max_request_bytes: int = 25_000,
):
    section = make_analysis_section(
        section_id=str(uuid4()),
        texts=tuple(f"Sentence number {i} in the courtyard." for i in range(num_blocks)),
    )
    doc = make_analysis_document((section,))
    blocks = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((b.id, BlockTreatment.TRANSLATE) for b in blocks),
    )
    analysis = ChapterAnalysis.create(
        id="an-env",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in blocks),
    )
    run_id = str(uuid4())
    cond_id = str(uuid4())
    task_id = str(uuid4())
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(
        id=cond_id,
        payload={"schema_version": 1, "versions": {"validators": 3}},
    )
    results = {
        b.id: BlockProcessingResult(
            block_id=b.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text=f"Предложение номер {i} во дворе.",
        )
        for i, b in enumerate(blocks)
    }
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for b in blocks
    }
    generations = {b.id: 1 for b in blocks}

    state: dict = {
        "attempts": {},
        "bindings": {},
        "artifacts": [],
        "candidates": {},
        "checks": {},
        "results": dict(results),
    }

    task = SimpleNamespace(
        id=task_id,
        book_id=doc.id,
        scope_id=section.id,
        task_type=TaskType.CHAPTER_CORRECTION,
        status=TaskStatus.RUNNING,
        attempts=1,
        operation_id="op-1",
    )

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=blocks,
            results=dict(state["results"]),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    class _FakeWork:
        def bind(self, kind, entity_id, *, book_id, conditions_id, attempt_id=None, artifact_revision_id=None, payload=None):
            state["bindings"][(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "attempt_id": attempt_id,
                "artifact_revision_id": artifact_revision_id,
                "payload_json": dict(payload or {}),
            }

        def get_binding(self, kind, entity_id):
            return state["bindings"].get((kind, entity_id))

        def get_attempt(self, attempt_id):
            return state["attempts"].get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state=None):
            att = state["attempts"][attempt_id]
            if expected_state is not None:
                assert att.state == expected_state
            state["attempts"][attempt_id] = replace(att, state=new_state)

        def archive_artifacts(self, items):
            ids = []
            for item in items:
                aid = str(uuid4())
                state["artifacts"].append((aid, item))
                ids.append(aid)
            return tuple(ids)

        def add_correction_candidates(self, candidates):
            for c in candidates:
                state["candidates"][c.candidate_id] = c

        def get_correction_candidate(self, candidate_id):
            return state["candidates"].get(candidate_id)

        def list_correction_candidates(self, _run_id, *, section_id=None, states=None):
            return tuple(
                c
                for c in state["candidates"].values()
                if (section_id is None or c.section_id == section_id)
                and (states is None or c.state in states)
            )

        def record_correction_verdict(self, candidate_id, *, proposal_sha256, input_sha256, review_attempt_id, review, state: str):
            cand = state_map["candidates"][candidate_id]
            state_map["candidates"][candidate_id] = replace(cand, state=state, review=review)

        def correction_checks(self, _run_id, _section_id):
            return tuple(state["checks"].values())

        def replace_correction_checks(self, _run_id, _section_id, checks):
            for ch in checks:
                state["checks"][ch.block_id] = ch

        def stale_reviews(self, _book_id):
            return None

        def replace_result_binding(self, entity_id, **kwargs):
            return None

        def advance_correction_input(self, _run_id, _block_id, *, expected_generation, fingerprint):
            return None

    state_map = state

    class _FakeResults:
        def replace_results(self, _run_id, updated):
            for r in updated:
                state["results"][r.block_id] = r

    class _FakeLLMCalls:
        def finalize(self, *args, **kwargs):
            return None

    fake_tx = SimpleNamespace(
        work=_FakeWork(),
        results=_FakeResults(),
        llm_calls=_FakeLLMCalls(),
    )
    uow = SimpleNamespace(transaction=lambda: nullcontext(fake_tx))

    def record_validated_attempt(request):
        ctx = request.call_context
        assert ctx is not None
        att_ctx = {
            "schema_version": 1,
            **ctx.to_dict(),
            "task_attempt": task.attempts,
            "operation_id": task.operation_id,
            "ordered_block_ids": list(request.ordered_block_ids),
        }
        state["attempts"][ctx.attempt_id] = CallAttempt(
            id=ctx.attempt_id,
            book_id=doc.id,
            conditions_id=cond_id,
            scope_id=ctx.scope_id,
            run_id=run_id,
            task_id=task.id,
            state="validated",
            context=att_ctx,
        )

    return SimpleNamespace(
        doc=doc,
        section=section,
        blocks=blocks,
        task=task,
        run=run,
        conditions=conditions,
        state=state,
        uow=uow,
        build_inputs=build_inputs,
        record_validated_attempt=record_validated_attempt,
        command=CorrectChapterCommand(doc.id, section.id, task.id),
        max_concurrent_chunks=max_concurrent_chunks,
        max_request_bytes=max_request_bytes,
    )


@pytest.mark.asyncio
async def test_preflight_max_request_bytes_applies_only_above_single_block_and_splits_on_request_too_large(
    monkeypatch,
):
    """max_request_bytes is set only when len > 1, None for len == 1; LLMRequestTooLargeError splits V1/V2 propose & review; V1 __call__ passes max_request_bytes & measure_bytes."""
    import linguary.application.use_cases.correct_chapter as mod

    v1_snap = _make_v1_snapshot()
    v2_snap = _make_v2_snapshot()
    env_v1 = _make_memory_correction_env(num_blocks=4, snapshot=v1_snap, max_request_bytes=22_000)
    env_v2 = _make_memory_correction_env(num_blocks=4, snapshot=v2_snap, max_request_bytes=22_000)

    # 1. Check _request max_request_bytes for len > 1 vs len == 1 (V1 and V2)
    h_v1 = CorrectChapter(
        unit_of_work=env_v1.uow,
        llm_client=SimpleNamespace(),
        snapshot=v1_snap,
        validator=make_validator(),
        max_request_bytes=22_000,
    )
    inputs_v1 = env_v1.build_inputs()
    all_v1 = tuple(b.id for b in env_v1.blocks)
    req_multi_v1 = h_v1._request(inputs_v1, env_v1.task, all_v1)
    req_single_v1 = h_v1._request(inputs_v1, env_v1.task, (all_v1[0],))
    assert req_multi_v1.max_request_bytes == 22_000
    assert req_single_v1.max_request_bytes is None

    h_v2 = CorrectChapterV2(
        unit_of_work=env_v2.uow,
        llm_client=SimpleNamespace(),
        snapshot=v2_snap,
        validator=make_validator(),
        max_request_bytes=22_000,
    )
    inputs_v2 = env_v2.build_inputs()
    all_v2 = tuple(b.id for b in env_v2.blocks)
    req_multi_v2 = h_v2._request(inputs_v2, env_v2.task, all_v2)
    req_single_v2 = h_v2._request(inputs_v2, env_v2.task, (all_v2[0],))
    assert req_multi_v2.max_request_bytes == 22_000
    assert req_single_v2.max_request_bytes is None

    # Check _review_request max_request_bytes for len > 1 vs len == 1
    def _make_cand(env, b):
        old_res = env.state["results"][b.id]
        new_res = replace(old_res, translated_text=old_res.translated_text + " (испр.)")
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": env.doc.id,
                    "run_id": env.run.id,
                    "conditions_id": env.conditions.id,
                    "section_id": env.section.id,
                    "block_id": b.id,
                    "input_sha256": inputs_v2.checksums[b.id],
                    "input_generation": 1,
                    "group_id": "g-1",
                    "proposal_attempt_id": "g-1",
                    "context_sha256": inputs_v2.context_sha256,
                    "source_binding": inputs_v2.bindings[b.id],
                    "original": {"text": b.text},
                    "current_result": asdict(old_res),
                    "result": asdict(new_res),
                    "proposal": {"block_id": b.id, "status": "proposed", "issues": []},
                    "evidence_valid": True,
                }
            )
        )
        cid = str(uuid4())
        return CorrectionCandidate(
            cid,
            env.doc.id,
            env.run.id,
            env.conditions.id,
            env.section.id,
            b.id,
            inputs_v2.checksums[b.id],
            1,
            canonical_sha(payload),
            payload,
            "g-1",
            "g-1",
        )

    cands_v2 = tuple(_make_cand(env_v2, b) for b in env_v2.blocks[:2])
    rev_multi = h_v2._review_request(inputs_v2, env_v2.task, cands_v2)
    rev_single = h_v2._review_request(inputs_v2, env_v2.task, (cands_v2[0],))
    assert rev_multi.max_request_bytes == 22_000
    assert rev_single.max_request_bytes is None

    # 2. V1 CorrectChapter.__call__ passes max_request_bytes & measure_bytes to _chunk_correction_blocks
    captured_chunk_calls: list[dict] = []
    real_chunker = mod._chunk_correction_blocks

    def _spy_chunker(*args, **kwargs):
        captured_chunk_calls.append(dict(kwargs))
        return real_chunker(*args, **kwargs)

    monkeypatch.setattr(mod, "_chunk_correction_blocks", _spy_chunker)

    v1_calls: list[tuple[str, ...]] = []

    class _V1SplitClient:
        async def generate(self, request):
            v1_calls.append(tuple(request.ordered_block_ids))
            if len(request.ordered_block_ids) > 2:
                raise LLMRequestTooLargeError("too large", size_bytes=30_000, max_bytes=22_000)
            env_v1.record_validated_attempt(request)
            blocks_resp = tuple(
                CorrectedBlockResponse(
                    block_id=bid,
                    translated_text=env_v1.state["results"][bid].translated_text,
                    glossary_hints=(),
                    language_notes=(),
                )
                for bid in request.ordered_block_ids
            )
            return LLMResponse(
                payload=ChapterCorrectionResponse(blocks=blocks_resp),
                provider="test",
                model="gpt-test",
                call_context=request.call_context,
            )

    h_v1.client = _V1SplitClient()
    h_v1._load = lambda _tx, _cmd, **_kw: (env_v1.build_inputs(), env_v1.task, {"input_generation": "g1"})
    checked_v1 = await h_v1(env_v1.command)
    assert checked_v1.checked_blocks == 4
    assert captured_chunk_calls
    assert captured_chunk_calls[0].get("max_request_bytes") == 22_000
    assert callable(captured_chunk_calls[0].get("measure_bytes"))
    # Split occurred: 4 -> 2 + 2
    assert len(v1_calls[0]) == 4
    assert [len(c) for c in v1_calls[1:]] == [2, 2]

    # 3. V2 _review_group splits on LLMRequestTooLargeError
    monkeypatch.setattr(mod, "_chunk_correction_blocks", real_chunker)
    for c in cands_v2:
        env_v2.state["candidates"][c.candidate_id] = c

    review_calls: list[tuple[str, ...]] = []

    class _V2ReviewSplitClient:
        async def generate(self, request):
            review_calls.append(tuple(request.ordered_block_ids))
            if len(request.ordered_block_ids) > 1:
                raise LLMRequestTooLargeError("review too large", size_bytes=30_000, max_bytes=22_000)
            env_v2.record_validated_attempt(request)
            verdicts = tuple(
                CorrectionVerdict(
                    candidate_id=cid,
                    proposal_sha256=sha,
                    verdict="needs_human",
                    error_supported=False,
                    evidence_valid=True,
                    minimal=True,
                    no_semantic_loss=True,
                    reason="Not needed.",
                )
                for cid, sha in request.correction_candidate_refs
            )
            return LLMResponse(
                payload=ChapterCorrectionReviewResponse(candidates=verdicts),
                provider="test",
                model="gpt-test",
                call_context=request.call_context,
            )

    h_v2.client = _V2ReviewSplitClient()
    h_v2._load = lambda _tx, _cmd, **_kw: (env_v2.build_inputs(), env_v2.task, {"input_generation": "g1"})
    reviewed = await h_v2._review_group(env_v2.command, tuple(c.candidate_id for c in cands_v2))
    assert reviewed == 2
    assert [len(c) for c in review_calls] == [2, 1, 1]


@pytest.mark.asyncio
async def test_propose_group_cascading_parallel_split_from_single_chunk_no_deadlock_and_cancels_sibling():
    """Cascading 8 -> 4+4 -> 2+2+2+2 split from len(chunks)==1 has no deadlock with max_in_flight==2, and cancels sibling on error."""
    # Part 1: cascading double split (8 -> 4+4 -> 2+2+2+2) starting from single chunk
    snap = _make_v2_snapshot()
    env = _make_memory_correction_env(
        num_blocks=8,
        snapshot=snap,
        max_concurrent_chunks=2,
        max_request_bytes=95_000,
    )
    in_flight = 0
    max_in_flight = 0
    two_in_flight_reached = asyncio.Event()
    calls_by_len: list[int] = []

    class _CascadingSplitClient:
        async def generate(self, request):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            if in_flight > max_in_flight:
                max_in_flight = in_flight
            if in_flight >= 2:
                two_in_flight_reached.set()
            try:
                calls_by_len.append(len(request.ordered_block_ids))
                if len(request.ordered_block_ids) > 2:
                    await asyncio.sleep(0.01)
                    raise LLMRequestTooLargeError(
                        "payload too large",
                        size_bytes=120_000,
                        max_bytes=95_000,
                    )
                # Hold briefly so concurrent sibling overlaps on the semaphore
                try:
                    await asyncio.wait_for(two_in_flight_reached.wait(), timeout=0.2)
                except TimeoutError:
                    pass
                await asyncio.sleep(0.01)
                env.record_validated_attempt(request)
                unchanged = tuple(
                    UnchangedBlockResponse(block_id=bid)
                    for bid in request.ordered_block_ids
                )
                return LLMResponse(
                    payload=ChapterCorrectionV2Response(blocks=unchanged),
                    provider="test",
                    model="gpt-test",
                    call_context=request.call_context,
                )
            finally:
                in_flight -= 1

    handler = CorrectChapterV2(
        unit_of_work=env.uow,
        llm_client=_CascadingSplitClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=2,
        max_request_bytes=95_000,
    )
    handler._load = lambda _tx, _cmd, **_kw: (env.build_inputs(), env.task, {"input_generation": "g1"})

    # Confirm initial chunking produces a single chunk of 8 blocks (starts in len(chunks) == 1 branch!)
    initial_chunks = _chunk_correction_blocks(
        tuple(b.id for b in env.blocks),
        env.build_inputs(),
        snap.parameters["max_unit_source_chars"],
        max_request_bytes=95_000,
    )
    assert len(initial_chunks) == 1
    assert len(initial_chunks[0]) == 8

    res = await asyncio.wait_for(handler(env.command), timeout=5.0)
    assert res.checked_blocks == 8
    assert max_in_flight == 2
    assert calls_by_len.count(8) == 1
    assert calls_by_len.count(4) == 2
    assert calls_by_len.count(2) == 4

    # Part 2: when left sibling raises an exception, right sibling is immediately cancelled
    env2 = _make_memory_correction_env(
        num_blocks=4,
        snapshot=snap,
        max_concurrent_chunks=2,
        max_request_bytes=95_000,
    )
    right_started = asyncio.Event()
    right_cancelled = False
    first_two_ids = tuple(b.id for b in env2.blocks[:2])

    class _SiblingCancelClient:
        async def generate(self, request):
            nonlocal right_cancelled
            if len(request.ordered_block_ids) > 2:
                raise LLMRequestTooLargeError("split 4->2+2", size_bytes=120_000, max_bytes=95_000)
            if tuple(request.ordered_block_ids) == first_two_ids:
                # Wait until right sibling is definitely running, then fail
                await asyncio.wait_for(right_started.wait(), timeout=2.0)
                raise LLMProviderError("left branch fatal failure")
            right_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                right_cancelled = True
                raise
            raise AssertionError("right sibling should have been cancelled")

    handler2 = CorrectChapterV2(
        unit_of_work=env2.uow,
        llm_client=_SiblingCancelClient(),
        snapshot=snap,
        validator=make_validator(),
        max_concurrent_chunks=2,
        max_request_bytes=95_000,
    )
    handler2._load = lambda _tx, _cmd, **_kw: (env2.build_inputs(), env2.task, {"input_generation": "g1"})

    with pytest.raises(LLMProviderError, match="left branch fatal failure"):
        await asyncio.wait_for(
            handler2._propose_group(env2.command, tuple(b.id for b in env2.blocks)),
            timeout=5.0,
        )
    assert right_cancelled is True
