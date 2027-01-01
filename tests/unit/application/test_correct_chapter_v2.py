"""Unit tests for CorrectChapterV2 review group persistence and chunking."""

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
    CORRECTION_VERSIONS_V2,
    ChapterCorrectionReviewResponse,
    CorrectionSnapshotV2,
    CorrectionVerdict,
)
from linguary.application.ports.llm import LLMResponse, LLMResponseKind
from linguary.application.use_cases.correct_chapter import CorrectChapterCommand, CorrectChapterV2
from linguary.domain import (
    BlockProcessingResult,
    BlockTreatment,
    ChapterAnalysis,
    GlossarySnapshot,
    TaskStatus,
    TaskType,
    TreatmentPlan,
)
from linguary.domain.content_plan import canonical_sha
from linguary.domain.correction import CorrectionCandidate, correction_task_identity


@pytest.mark.asyncio
async def test_review_group_persists_checks_for_unchanged_and_accepted_when_peer_awaits_human():
    section = make_analysis_section(
        texts=("First unchanged.", "Second auto applied.", "Third needs human."),
    )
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
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id, b3.id),
    )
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
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый.")
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй старый.")
    res3 = BlockProcessingResult(block_id=b3.id, treatment=BlockTreatment.TRANSLATE, translated_text="Третий старый.")
    results = {b1.id: res1, b2.id: res2, b3.id: res3}
    cond_id = str(uuid4())
    run_id = str(uuid4())
    task_id = str(uuid4())
    group_id = str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for idx, b in enumerate(section.blocks, start=1)
    }
    generations = {b1.id: 1, b2.id: 1, b3.id: 1}
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()

    def make_candidate(cand_id: str, block, old_res, new_text: str):
        proposed_res = replace(old_res, translated_text=new_text)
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
                    "current_result": asdict(old_res),
                    "result": asdict(proposed_res),
                    "proposal": {
                        "block_id": block.id,
                        "status": "corrected",
                        "translated_text": new_text,
                        "glossary_hints": [],
                        "language_notes": [],
                        "issues": [
                            {
                                "field_path": "translated_text",
                                "source_quote": block.text.split()[0],
                                "current_evidence": {
                                    "kind": "quote",
                                    "field_path": "translated_text",
                                    "quote": old_res.translated_text.split()[0],
                                },
                                "problem": "Точность",
                                "minimal_fix_reason": "Минимальная правка",
                            }
                        ],
                    },
                    "evidence_valid": True,
                }
            )
        )
        return CorrectionCandidate(
            candidate_id=cand_id,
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

    cand2 = make_candidate("cand-2", b2, res2, "Второй новый.")
    cand3 = make_candidate("cand-3", b3, res3, "Третий спорный.")
    candidates_store = {cand2.candidate_id: cand2, cand3.candidate_id: cand3}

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
    work_bindings = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
                "manifest": initial_inputs.manifest,
            },
        },
        ("correction_group", group_id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "schema_version": 1,
                "run_id": run.id,
                "section_id": section.id,
                "manifest": initial_inputs.manifest,
                "block_ids": [b1.id, b2.id, b3.id],
                "unchanged_block_ids": [b1.id],
                "candidate_ids": [cand2.candidate_id, cand3.candidate_id],
            },
        },
    }
    attempts_store: dict[str, SimpleNamespace] = {}
    saved_checks: list = []
    verdicts_recorded: dict[str, str] = {}

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return work_bindings.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload, **kwargs):
            work_bindings[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def get_correction_candidate(self, cid):
            # Intentionally return candidate as stored without mutating .review in-place
            # unless explicitly updated, testing unconditional check persistence.
            return candidates_store.get(cid)

        def list_correction_candidates(self, run_id, *, section_id=None, states=None):
            return tuple(
                c for c in candidates_store.values()
                if states is None or c.state in states
            )

        def correction_checks(self, run_id, section_id):
            return tuple(saved_checks)

        def get_attempt(self, attempt_id):
            return attempts_store.get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state):
            attempts_store[attempt_id].state = new_state

        def archive_artifacts(self, items):
            return tuple(f"art-{i}" for i in range(len(items)))

        def record_correction_verdict(self, candidate_id, *, state, **kwargs):
            verdicts_recorded[candidate_id] = state

        def replace_result_binding(self, key, *, book_id, conditions_id, attempt_id, artifact_revision_id, **kwargs):
            block_id = key.split(":", 1)[1]
            bindings[block_id] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "attempt_id": attempt_id,
                "artifact_revision_id": artifact_revision_id,
            }

        def advance_correction_input(self, run_id, block_id, **kwargs):
            pass

        def replace_correction_checks(self, run_id, section_id, checks):
            saved_checks.extend(checks)

        def stale_reviews(self, book_id):
            pass

    class FakeResults:
        def replace_results(self, run_id, updated):
            for r in updated:
                results[r.block_id] = r

    fake_tx = SimpleNamespace(
        tasks=SimpleNamespace(get=lambda tid: task),
        work=FakeWork(),
        results=FakeResults(),
    )

    import linguary.application.use_cases.correct_chapter as module
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(module, "correction_inputs", lambda tx, bid, sid: build_inputs())
    monkeypatch.setattr(module, " finalize_response", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)

    class FakeClient:
        async def generate(self, request):
            ctx = request.call_context
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task.attempts,
                    "operation_id": task.operation_id,
                },
            )
            payload = ChapterCorrectionReviewResponse(
                candidates=(
                    CorrectionVerdict(
                        candidate_id=cand2.candidate_id,
                        proposal_sha256=cand2.proposal_sha256,
                        verdict="confirmed",
                        error_supported=True,
                        evidence_valid=True,
                        minimal=True,
                        no_semantic_loss=True,
                        reason="Точно.",
                    ),
                    CorrectionVerdict(
                        candidate_id=cand3.candidate_id,
                        proposal_sha256=cand3.proposal_sha256,
                        verdict="needs_human",
                        error_supported=True,
                        evidence_valid=True,
                        minimal=False,
                        no_semantic_loss=True,
                        reason="Спорно.",
                    ),
                )
            )
            return LLMResponse(
                payload=payload,
                raw_content="{}",
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    try:
        handler = CorrectChapterV2(
            unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
            llm_client=FakeClient(),
            snapshot=snapshot,
            validator=make_validator(),
        )
        count = await handler._review_group(
            CorrectChapterCommand(doc.id, section.id, task.id),
            (cand2.candidate_id, cand3.candidate_id),
        )
        assert count == 2
        assert verdicts_recorded == {
            cand2.candidate_id: "auto_applied",
            cand3.candidate_id: "awaiting_human",
        }
        check_by_block = {c.block_id: c for c in saved_checks}
        assert set(check_by_block) == {b1.id, b2.id}
        assert check_by_block[b1.id].basis == "unchanged"
        assert check_by_block[b2.id].basis == "confirmed"
        assert check_by_block[b2.id].candidate_id == cand2.candidate_id
    finally:
        monkeypatch.undo()


def test_review_request_filters_chapter_context_for_candidate_window():
    from linguary.domain.content_plan import (
        ContentPlan,
        ContextFact,
        Difficulty,
        RequiredPoint,
        SourceAnchor,
    )

    section = make_analysis_section(
        texts=("Block one.", "Block two.", "Block three.", "Block four.", "Block five.", "Block six."),
    )
    doc = make_analysis_document((section,))
    b1, _b2, b3, _b4, _b5, b6 = section.blocks

    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((b.id, BlockTreatment.TRANSLATE) for b in section.blocks),
    )
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(
            Difficulty(
                id="d1",
                anchors=(SourceAnchor(block_id=b1.id, start=0, end=5, quote="Block"),),
                owner_block_id=b1.id,
                kind="idiom",
                priority="critical",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p1", description="meaning 1"),),
            ),
            Difficulty(
                id="d3",
                anchors=(SourceAnchor(block_id=b3.id, start=0, end=5, quote="Block"),),
                owner_block_id=b3.id,
                kind="idiom",
                priority="critical",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p3", description="meaning 3"),),
            ),
            Difficulty(
                id="d6",
                anchors=(SourceAnchor(block_id=b6.id, start=0, end=5, quote="Block"),),
                owner_block_id=b6.id,
                kind="idiom",
                priority="critical",
                help_kind="explanation",
                required_points=(RequiredPoint(id="p6", description="meaning 6"),),
            ),
        ),
        context_facts=(
            ContextFact(
                id="cf1",
                kind="speaker",
                anchors=(SourceAnchor(block_id=b1.id, start=0, end=5, quote="Block"),),
                subject_anchor=SourceAnchor(block_id=b1.id, start=6, end=9, quote="one"),
                value="Speaker 1",
                certainty="explicit",
            ),
            ContextFact(
                id="cf3",
                kind="speaker",
                anchors=(SourceAnchor(block_id=b3.id, start=0, end=5, quote="Block"),),
                subject_anchor=SourceAnchor(block_id=b3.id, start=6, end=11, quote="three"),
                value="Speaker 3",
                certainty="explicit",
            ),
            ContextFact(
                id="cf6",
                kind="speaker",
                anchors=(SourceAnchor(block_id=b6.id, start=0, end=5, quote="Block"),),
                subject_anchor=SourceAnchor(block_id=b6.id, start=6, end=9, quote="six"),
                value="Speaker 6",
                certainty="explicit",
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="Keep tone.",
        chapter_summary="Summary.",
        expected_block_ids=tuple(b.id for b in section.blocks),
        content_plan=content_plan,
    )
    results = {
        b.id: BlockProcessingResult(
            block_id=b.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text=f"Перевод {idx}.",
        )
        for idx, b in enumerate(section.blocks, start=1)
    }
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results=results,
        bindings={b.id: None for b in section.blocks},
    )
    checksums_before = dict(inputs.checksums)
    context_sha_before = inputs.context_sha256
    chapter_blocks_before = list(inputs.context["chapter_blocks"])

    candidate_payload = json.loads(json.dumps({
        "schema_version": 1,
        "book_id": doc.id,
        "run_id": "run",
        "conditions_id": "cond-1",
        "section_id": section.id,
        "block_id": b1.id,
        "input_sha256": inputs.checksums[b1.id],
        "input_generation": 1,
        "group_id": "group-1",
        "proposal_attempt_id": "att-1",
        "original": {"text": b1.text},
        "current_result": asdict(results[b1.id]),
        "result": asdict(replace(results[b1.id], translated_text="Перевод 1 уточнён.")),
        "proposal": {"issues": [{"kind": "note", "quote": "Block", "explanation": "Уточнить"}]},
    }))
    candidate = CorrectionCandidate(
        candidate_id="cand-1",
        book_id=doc.id,
        run_id="run",
        conditions_id="cond-1",
        section_id=section.id,
        block_id=b1.id,
        input_sha256=inputs.checksums[b1.id],
        input_generation=1,
        proposal_sha256=canonical_sha(candidate_payload),
        payload=candidate_payload,
        group_id="group-1",
        proposal_attempt_id="att-1",
    )
    snapshot = SimpleNamespace(
        prompt="Propose.",
        review_prompt="Review proposals.",
        parameters={"max_attempts": 1, "max_output_tokens": None},
    )
    correct_v2 = CorrectChapterV2(unit_of_work=None, llm_client=None, snapshot=snapshot, validator=None)
    task = SimpleNamespace(book_id=doc.id, id="task", scope_id=section.id)

    request = correct_v2._review_request(inputs, task, (candidate,))
    body = json.loads(request.input_text)

    assert "proposal_sha256" not in body["candidates"][0]
    assert request.correction_candidate_refs == ((candidate.candidate_id, candidate.proposal_sha256),)
    assert [cb["block_id"] for cb in body["chapter_blocks"]] == ["b1", "b2", "b3"]
    assert [item["block_id"] for item in body["chapter_analysis"]["treatment_plan"]["items"]] == [
        "b1", "b2", "b3"
    ]
    assert [d["id"] for d in body["chapter_analysis"]["content_plan"]["difficulties"]] == [
        "d1", "d3"
    ]
    assert [f["id"] for f in body["chapter_analysis"]["content_plan"]["context_facts"]] == [
        "cf1", "cf3"
    ]
    assert inputs.checksums == checksums_before
    assert inputs.context_sha256 == context_sha_before
    assert inputs.context["chapter_blocks"] == chapter_blocks_before


@pytest.mark.asyncio
async def test_correct_chapter_v1_splits_group_on_truncated_response():
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        CorrectionSnapshot,
        UnchangedBlockResponse,
    )
    from linguary.application.use_cases.correct_chapter import (
        CorrectChapter,
        _filtered_chapter_context,
    )
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    section = make_analysis_section(texts=("Block one.", "Block two."))
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-v1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
    snapshot = CorrectionSnapshot(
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
        prompt="Correct v1.",
        versions=CORRECTION_VERSIONS,
    )
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый.")
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй.")
    results = {b1.id: res1, b2.id: res2}
    cond_id = str(uuid4())
    run_id = str(uuid4())
    task_id = str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for b in section.blocks
    }
    glossary_snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Block",
                translation="Блок",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
                note="",
            ),
        )
    )
    run = SimpleNamespace(id=run_id, glossary_snapshot=glossary_snapshot)
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
        )

    initial_inputs = build_inputs()
    checksums_before = dict(initial_inputs.checksums)
    orig_glossary = dict(initial_inputs.context["run_glossary"])
    filtered_ctx = _filtered_chapter_context(initial_inputs, (b1.id,))
    assert "note" not in filtered_ctx["run_glossary"]["entries"][0]
    assert initial_inputs.context["run_glossary"] == orig_glossary
    assert initial_inputs.checksums == checksums_before

    identity = correction_task_identity(
        book_id=doc.id,
        run_id=run.id,
        section_id=section.id,
        input_generation="gen-v1",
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
    work_bindings = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-v1",
                "manifest": initial_inputs.manifest,
            },
        }
    }
    attempts_store: dict[str, SimpleNamespace] = {}
    saved_checks: list = []

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return work_bindings.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload, **kwargs):
            work_bindings[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def get_attempt(self, attempt_id):
            return attempts_store.get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state):
            attempts_store[attempt_id].state = new_state

        def correction_checks(self, run_id, section_id):
            return tuple(saved_checks)

        def replace_correction_checks(self, run_id, section_id, checks):
            saved_checks.extend(checks)

        def stale_reviews(self, book_id):
            pass

    fake_tx = SimpleNamespace(
        tasks=SimpleNamespace(get=lambda tid: task),
        work=FakeWork(),
        results=SimpleNamespace(replace_results=lambda *a, **kw: None),
    )

    import linguary.application.use_cases.correct_chapter as module
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(module, "correction_inputs", lambda tx, bid, sid: build_inputs())
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)
    monkeypatch.setattr(module, "record_rejection", lambda *a, **kw: None)

    requested_groups: list[tuple[str, ...]] = []

    class TruncatingFirstCallClient:
        async def generate(self, request):
            ctx = request.call_context
            requested_groups.append(tuple(request.ordered_block_ids))
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task.attempts,
                    "operation_id": task.operation_id,
                },
            )
            payload = ChapterCorrectionResponse(
                blocks=tuple(UnchangedBlockResponse(block_id=bid) for bid in request.ordered_block_ids)
            )
            is_multi = len(request.ordered_block_ids) > 1
            return LLMResponse(
                payload=payload,
                raw_content="{}",
                provider="test",
                model="gpt-test",
                truncated=is_multi,
                call_context=ctx,
            )

    try:
        handler = CorrectChapter(
            unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
            llm_client=TruncatingFirstCallClient(),
            snapshot=snapshot,
            validator=make_validator(),
        )
        checked = await handler._group(
            CorrectChapterCommand(doc.id, section.id, task.id),
            (b1.id, b2.id),
        )
        assert checked == 2
        assert requested_groups == [
            (b1.id, b2.id),
            (b1.id,),
            (b2.id,),
        ]
        assert {c.block_id for c in saved_checks} == {b1.id, b2.id}
    finally:
        monkeypatch.undo()


def test_review_request_aliases_candidate_ids_and_resolves_verdicts():
    section = make_analysis_section(texts=("First block.", "Second block."))
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый старый.")
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй старый.")
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(id="cond-1", payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results={b1.id: res1, b2.id: res2},
        bindings={b1.id: None, b2.id: None},
        input_generations={b1.id: 1, b2.id: 1},
    )

    def make_candidate(cid: str, block, res, new_text: str):
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": doc.id,
                    "run_id": "run",
                    "conditions_id": "cond-1",
                    "section_id": section.id,
                    "block_id": block.id,
                    "input_sha256": inputs.checksums[block.id],
                    "input_generation": 1,
                    "group_id": "group-1",
                    "proposal_attempt_id": "att-1",
                    "original": {"text": block.text},
                    "current_result": asdict(res),
                    "result": asdict(replace(res, translated_text=new_text)),
                    "proposal": {"issues": [{"kind": "note", "quote": "First", "explanation": "Уточнить"}]},
                }
            )
        )
        return CorrectionCandidate(
            candidate_id=cid,
            book_id=doc.id,
            run_id="run",
            conditions_id="cond-1",
            section_id=section.id,
            block_id=block.id,
            input_sha256=inputs.checksums[block.id],
            input_generation=1,
            proposal_sha256=canonical_sha(payload),
            payload=payload,
            group_id="group-1",
            proposal_attempt_id="att-1",
        )

    c1 = make_candidate("cand-uuid-1", b1, res1, "Первый новый.")
    c2 = make_candidate("cand-uuid-2", b2, res2, "Второй новый.")
    snapshot = SimpleNamespace(
        prompt="Propose.",
        review_prompt="Review proposals.",
        parameters={"max_attempts": 1, "max_output_tokens": None},
    )
    correct_v2 = CorrectChapterV2(unit_of_work=None, llm_client=None, snapshot=snapshot, validator=None)
    task = SimpleNamespace(book_id=doc.id, id="task", scope_id=section.id)

    request = correct_v2._review_request(inputs, task, (c1, c2))
    body = json.loads(request.input_text)

    assert [item["candidate_id"] for item in body["candidates"]] == ["c1", "c2"]
    assert "cand-uuid-1" not in request.input_text
    assert "cand-uuid-2" not in request.input_text
    assert request.correction_candidate_refs == (
        (c1.candidate_id, c1.proposal_sha256),
        (c2.candidate_id, c2.proposal_sha256),
    )

    raw_review = ChapterCorrectionReviewResponse(
        candidates=(
            CorrectionVerdict(
                candidate_id="c1",
                verdict="confirmed",
                error_supported=True,
                evidence_valid=True,
                minimal=True,
                no_semantic_loss=True,
                reason="Подтверждено.",
            ),
            CorrectionVerdict(
                candidate_id="c2",
                verdict="needs_human",
                error_supported=False,
                evidence_valid=True,
                minimal=True,
                no_semantic_loss=True,
                reason="Спорно.",
            ),
        )
    )
    resolved = raw_review.with_resolved_proposal_shas(request.correction_candidate_refs)
    assert [(v.candidate_id, v.proposal_sha256) for v in resolved.candidates] == [
        (c1.candidate_id, c1.proposal_sha256),
        (c2.candidate_id, c2.proposal_sha256),
    ]
    resolved.validate_coverage(request.correction_candidate_refs)


@pytest.mark.asyncio
async def test_propose_group_skips_review_group_for_invalid_evidence_candidates(tmp_path):
    from linguary.application.correction_dto import (
        ChapterCorrectionV2Response,
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )

    section = make_analysis_section(
        texts=("First unchanged.", "Second with invalid evidence."),
    )
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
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
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый.")
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй старый.")
    results = {b1.id: res1, b2.id: res2}
    cond_id = str(uuid4())
    run_id = str(uuid4())
    task_id = str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for b in section.blocks
    }
    generations = {b1.id: 1, b2.id: 1}
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()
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
    work_bindings = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
                "manifest": initial_inputs.manifest,
            },
        },
    }
    attempts_store: dict[str, SimpleNamespace] = {}
    candidates_store: dict[str, CorrectionCandidate] = {}
    saved_checks: list = []

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return work_bindings.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload, **kwargs):
            work_bindings[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def add_correction_candidates(self, candidates):
            for c in candidates:
                candidates_store[c.candidate_id] = c

        def get_correction_candidate(self, cid):
            return candidates_store.get(cid)

        def list_correction_candidates(self, run_id, *, section_id=None, states=None):
            return tuple(
                c for c in candidates_store.values()
                if states is None or c.state in states
            )

        def correction_checks(self, run_id, section_id):
            return tuple(saved_checks)

        def replace_correction_checks(self, run_id, section_id, checks):
            saved_checks.extend(checks)

        def get_attempt(self, attempt_id):
            return attempts_store.get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state):
            attempts_store[attempt_id].state = new_state

        def archive_artifacts(self, items):
            return tuple(f"art-{i}" for i in range(len(items)))

    fake_tx = SimpleNamespace(
        document=doc,
        tasks=SimpleNamespace(get=lambda tid: task),
        work=FakeWork(),
        results=SimpleNamespace(replace_results=lambda *a, **kw: None),
    )

    import linguary.application.use_cases.correct_chapter as module
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(module, "correction_inputs", lambda tx, bid, sid: build_inputs())
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)

    class FakeClient:
        async def generate(self, request):
            if request.kind is LLMResponseKind.CHAPTER_CORRECTION_REVIEW:
                raise AssertionError("_review_group must not be called when all candidates have invalid evidence")
            ctx = request.call_context
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                book_id=doc.id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task.attempts,
                    "operation_id": task.operation_id,
                },
            )
            payload = ChapterCorrectionV2Response(
                blocks=(
                    UnchangedBlockResponse(block_id=b1.id),
                    ProposedBlockResponse(
                        block_id=b2.id,
                        translated_text="Второй новый.",
                        glossary_hints=(),
                        language_notes=(),
                        issues=(
                            CorrectionIssue(
                                field_path="translated_text",
                                source_quote="NonExistentSourceQuote",
                                current_evidence=CurrentQuoteEvidence(
                                    field_path="translated_text",
                                    quote="Второй",
                                ),
                                problem="Ошибка",
                                minimal_fix_reason="Правка",
                            ),
                        ),
                    ),
                )
            )
            return LLMResponse(
                payload=payload,
                raw_content="{}",
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    try:
        handler = CorrectChapterV2(
            unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
            llm_client=FakeClient(),
            snapshot=snapshot,
            validator=make_validator(),
        )
        result = await handler(CorrectChapterCommand(doc.id, section.id, task.id))
        assert result.checked_blocks == 2
        assert len(candidates_store) == 1
        saved_candidate, = candidates_store.values()
        assert saved_candidate.block_id == b2.id
        assert saved_candidate.state == "awaiting_human"
        assert saved_candidate.review is not None
        assert saved_candidate.review["verdict"] == "needs_human"
        assert saved_candidate.review["evidence_valid"] is False
        assert saved_candidate.review["reason"] == "Цитата или доказательство в предложении не подтверждены текстом блока."
        assert len(saved_checks) == 1
        assert saved_checks[0].block_id == b1.id
        assert saved_checks[0].basis == "unchanged"

        from datetime import UTC, datetime
        from linguary.adapters.db import Base, SqlAlchemyUnitOfWork, create_database_engine
        from linguary.adapters.db.models import (
            BookConditionsRow,
            BookRow,
            CorrectionInputRow,
            LLMAttemptRow,
            ProcessingRunRow,
        )
        from linguary.domain.book_conditions import WorkStateError, thaw

        engine = create_database_engine(tmp_path / "test.db")
        Base.metadata.create_all(engine)
        uow = SqlAlchemyUnitOfWork.for_engine(engine)
        now = datetime.now(UTC)
        with uow.transaction() as tx:
            session = tx.work._session
            session.add(
                BookRow(
                    id=doc.id,
                    title="Book",
                    authors_json=["Author"],
                    identifier=None,
                    publisher=None,
                    source_language="en",
                    target_language="ru",
                    status="processing",
                    source_epub_path="book.epub",
                    export_validation_status=None,
                    created_at=now,
                )
            )
            session.flush()
            tx.documents.save(doc)
            session.add(
                BookConditionsRow(
                    id=conditions.id,
                    book_id=doc.id,
                    revision=1,
                    schema_version=1,
                    payload_json=conditions.payload,
                    reproducibility="strict",
                    created_at=now,
                )
            )
            session.add(
                ProcessingRunRow(
                    id=run.id,
                    book_id=doc.id,
                    status="active",
                    glossary_snapshot_json=[],
                    llm_settings_json={},
                    created_at=now,
                )
            )
            session.flush()
            attempt_obj = attempts_store[saved_candidate.proposal_attempt_id]
            session.add(
                LLMAttemptRow(
                    id=attempt_obj.id,
                    book_id=doc.id,
                    conditions_id=conditions.id,
                    task_id=task.id,
                    run_id=run.id,
                    generation=0,
                    ordinal=1,
                    state="validated",
                    context_json=attempt_obj.context,
                    outcome_json={},
                )
            )
            session.add(
                CorrectionInputRow(
                    run_id=run.id,
                    block_id=b2.id,
                    generation=1,
                    fingerprint=canonical_sha(
                        dict(
                            input_sha256=saved_candidate.input_sha256,
                            source_result_binding=thaw(saved_candidate.payload["source_binding"]),
                        )
                    ),
                )
            )
            session.flush()
            tx.work.add_correction_candidates((saved_candidate,))
            persisted = tx.work.get_correction_candidate(saved_candidate.candidate_id)
            assert persisted is not None
            assert persisted.state == "awaiting_human"
            assert persisted.review == saved_candidate.review
            assert tx.work.list_correction_candidates(
                run.id, section_id=section.id, states=("awaiting_human",)
            ) == (persisted,)

            valid_evidence_payload = {**thaw(saved_candidate.payload), "evidence_valid": True}
            invalid_for_valid_evidence = replace(
                saved_candidate,
                candidate_id=str(uuid4()),
                payload=valid_evidence_payload,
                proposal_sha256=canonical_sha(valid_evidence_payload),
            )
            with pytest.raises(WorkStateError):
                tx.work.add_correction_candidates((invalid_for_valid_evidence,))
    finally:
        monkeypatch.undo()


def test_alias_error_for_retry_does_not_mutate_original_error():
    from linguary.application.retry_policy import (
        ExpectedBlock,
        ResultExpectation,
        ResultValidationError,
    )
    from linguary.application.use_cases.correct_chapter import _alias_error_for_retry

    err = ResultValidationError(
        "Unbalanced quote in block uuid-block-1",
        expectation=ResultExpectation(
            target_language="ru",
            blocks=(ExpectedBlock(block_id="uuid-block-1"),),
        ),
    )
    aliased = _alias_error_for_retry(err, {"uuid-block-1": "b1"})

    assert aliased is not err
    assert str(aliased) == "Unbalanced quote in block b1"
    assert [b.block_id for b in aliased.expectation.blocks] == ["b1"]
    assert str(err) == "Unbalanced quote in block uuid-block-1"
    assert [b.block_id for b in err.expectation.blocks] == ["uuid-block-1"]


@pytest.mark.asyncio
async def test_alias_error_for_retry_replaces_difficulty_and_fact_ids_in_single_pass():
    from linguary.application.retry_policy import ResultValidationError
    from linguary.application.use_cases.correct_chapter import _alias_error_for_retry

    diff_id = "df-" + "a" * 64
    fact_id = "cf-" + "b" * 64
    err = ResultValidationError(
        f"Block block-1 and block-10 failed on {diff_id}, {fact_id}, and sub-{diff_id}-tail"
    )
    aliased = _alias_error_for_retry(
        err,
        {"block-1": "b1", "block-10": "b10", "b1": "d99"},
        {diff_id: "d1"},
        {fact_id: "f1"},
    )
    assert str(aliased) == f"Block b1 and b10 failed on d1, f1, and sub-{diff_id}-tail"

    aliased_str = _alias_error_for_retry(
        f"Error in block-10 and {diff_id} and {fact_id}",
        {"block-1": "b1", "block-10": "b10"},
        {diff_id: "d1"},
        {fact_id: "f1"},
    )
    assert aliased_str == "Error in b10 and d1 and f1"


def test_correct_chapter_candidates_skips_unchanged_revalidation_and_allows_translated_blocks_with_english_help(
    monkeypatch,
):
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        CorrectedBlockResponse,
        CorrectionSnapshot,
        UnchangedBlockResponse,
    )
    from linguary.application.reader_text import ReaderTextPolicy
    from linguary.application.use_cases.correct_chapter import CorrectChapter
    from linguary.domain.content_plan import (
        ContentEvidence,
        ContentPlan,
        Difficulty,
        RequiredPoint,
        SourceAnchor,
    )
    from linguary.domain.learning import FragmentAssistance

    section = make_analysis_section(texts=("First unchanged.", "Second translated with help."))
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    anchor2 = SourceAnchor(block_id=b2.id, start=0, end=6, quote="Second")
    diff2 = Difficulty(
        id="df-" + "1" * 64,
        anchors=(anchor2,),
        owner_block_id=b2.id,
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint(id="p1", description="point"),),
    )
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(diff2,),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
        content_plan=content_plan,
    )
    assistance2 = FragmentAssistance(
        difficulty_id=diff2.id,
        point_ids=("p1",),
        kind="russian_explanation",
        text="Пояснение к фрагменту.",
        anchors=(anchor2,),
    )
    res1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Первый перевод.",
        content_evidence=ContentEvidence(plan_sha256=content_plan.sha256, version=3),
    )
    res2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Второй старый перевод.",
        fragment_assistances=(assistance2,),
        content_evidence=ContentEvidence(plan_sha256=content_plan.sha256, version=3),
    )
    snapshot = CorrectionSnapshot(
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
        prompt="Correct.",
        versions=CORRECTION_VERSIONS,
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(
            id="cond-1",
            payload={"schema_version": 1, "english_help": True, "versions": {"validators": 3}},
        ),
        snapshot=snapshot,
        blocks=section.blocks,
        results={b1.id: res1, b2.id: res2},
        bindings={b1.id: None, b2.id: None},
    )

    prepare_calls: list[tuple[str, ...]] = []
    orig_prepare = ReaderTextPolicy.prepare_results

    def spy_prepare(self, results, *args, **kwargs):
        prepare_calls.append(tuple(r.block_id for r in results))
        return orig_prepare(self, results, *args, **kwargs)

    monkeypatch.setattr(ReaderTextPolicy, "prepare_results", spy_prepare)

    handler = CorrectChapter(
        unit_of_work=None,
        llm_client=None,
        snapshot=snapshot,
        validator=make_validator(),
    )
    response = ChapterCorrectionResponse(
        blocks=(
            UnchangedBlockResponse(block_id=b1.id),
            CorrectedBlockResponse(
                block_id=b2.id,
                translated_text="Второй обновлённый перевод.",
                glossary_hints=(),
                language_notes=(),
            ),
        )
    )
    candidates = handler._candidates(None, inputs, response)
    assert len(candidates) == 2
    assert candidates[0] == res1
    assert candidates[1].translated_text == "Второй обновлённый перевод."
    assert (b1.id,) not in prepare_calls
    assert prepare_calls[0] == (b2.id,)


@pytest.mark.asyncio
async def test_correct_chapter_v2_counts_unchanged_blocks_and_skips_reload_in_review_group(monkeypatch):
    import linguary.application.use_cases.correct_chapter as module
    from linguary.application.correction_dto import (
        ChapterCorrectionV2Response,
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )
    from linguary.domain.content_plan import ContentEvidence, ContentPlan

    section = make_analysis_section(
        texts=("First unchanged.", "Second valid proposal.", "Third invalid evidence."),
    )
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
    content_plan = ContentPlan(version=3, profile="content-plan-v3", difficulties=())
    analysis = ChapterAnalysis.create(
        id="analysis-1",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id, b3.id),
        content_plan=content_plan,
    )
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
    ev = ContentEvidence(plan_sha256=content_plan.sha256, version=3)
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый.", content_evidence=ev)
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй старый.", content_evidence=ev)
    res3 = BlockProcessingResult(block_id=b3.id, treatment=BlockTreatment.TRANSLATE, translated_text="Третий старый.", content_evidence=ev)
    results = {b1.id: res1, b2.id: res2, b3.id: res3}
    cond_id = str(uuid4())
    run_id = str(uuid4())
    task_id = str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
            "payload_json": {"schema_version": 1},
        }
        for b in section.blocks
    }
    generations = {b1.id: 1, b2.id: 1, b3.id: 1}
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()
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
    work_bindings = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
                "manifest": initial_inputs.manifest,
            },
        },
    }
    attempts_store: dict[str, SimpleNamespace] = {}
    candidates_store: dict[str, CorrectionCandidate] = {}
    saved_checks: dict[str, object] = {}
    results_replaced = False

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return work_bindings.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload, **kwargs):
            work_bindings[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def add_correction_candidates(self, candidates):
            for c in candidates:
                candidates_store[c.candidate_id] = c

        def get_correction_candidate(self, cid):
            return candidates_store.get(cid)

        def list_correction_candidates(self, run_id, *, section_id=None, states=None):
            return tuple(
                c for c in candidates_store.values()
                if states is None or c.state in states
            )

        def correction_checks(self, run_id, section_id):
            return tuple(saved_checks.values())

        def replace_correction_checks(self, run_id, section_id, checks):
            for c in checks:
                saved_checks[c.block_id] = c

        def get_attempt(self, attempt_id):
            return attempts_store.get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state):
            attempts_store[attempt_id].state = new_state

        def archive_artifacts(self, items):
            return tuple(f"art-{len(attempts_store)}-{i}" for i in range(len(items)))

        def record_correction_verdict(self, candidate_id, *, state, review, review_attempt_id, **kwargs):
            old = candidates_store[candidate_id]
            candidates_store[candidate_id] = replace(
                old, state=state, review=review, review_attempt_id=review_attempt_id
            )

        def replace_result_binding(self, key, *, book_id, conditions_id, attempt_id, artifact_revision_id, **kwargs):
            block_id = key.split(":", 1)[1]
            bindings[block_id] = {
                **bindings[block_id],
                "book_id": book_id,
                "conditions_id": conditions_id,
                "attempt_id": attempt_id,
                "artifact_revision_id": artifact_revision_id,
                "payload_json": {"schema_version": 1},
            }

        def advance_correction_input(self, run_id, block_id, *, expected_generation, fingerprint):
            pass

        def stale_reviews(self, book_id):
            pass

    class FakeResults:
        def replace_results(self, run_id, updated):
            nonlocal results_replaced
            results_replaced = True
            for r in updated:
                results[r.block_id] = r

    fake_tx = SimpleNamespace(
        tasks=SimpleNamespace(get=lambda tid: task),
        work=FakeWork(),
        results=FakeResults(),
    )

    def guarded_correction_inputs(tx, bid, sid):
        if results_replaced:
            raise AssertionError("correction_inputs must not be called after results are replaced; use with_updated_state")
        return build_inputs()

    note_source_calls = 0
    orig_validate_note_sources = module.validate_note_sources

    def spy_validate_note_sources(results_arg, texts_arg, **kwargs):
        nonlocal note_source_calls
        note_source_calls += 1
        return orig_validate_note_sources(results_arg, texts_arg, **kwargs)

    monkeypatch.setattr(module, "correction_inputs", guarded_correction_inputs)
    monkeypatch.setattr(module, "validate_note_sources", spy_validate_note_sources)
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)

    class FakeClient:
        async def generate(self, request):
            ctx = request.call_context
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                book_id=doc.id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task.attempts,
                    "operation_id": task.operation_id,
                },
            )
            if request.kind is LLMResponseKind.CHAPTER_CORRECTION:
                payload = ChapterCorrectionV2Response(
                    blocks=(
                        UnchangedBlockResponse(block_id=b1.id),
                        ProposedBlockResponse(
                            block_id=b2.id,
                            translated_text="Второй новый.",
                            glossary_hints=(),
                            language_notes=(),
                            issues=(
                                CorrectionIssue(
                                    field_path="translated_text",
                                    source_quote="Second",
                                    current_evidence=CurrentQuoteEvidence(
                                        field_path="translated_text",
                                        quote="Второй",
                                    ),
                                    problem="Точность",
                                    minimal_fix_reason="Уточнить",
                                ),
                            ),
                        ),
                        ProposedBlockResponse(
                            block_id=b3.id,
                            translated_text="Третий спорный.",
                            glossary_hints=(),
                            language_notes=(),
                            issues=(
                                CorrectionIssue(
                                    field_path="translated_text",
                                    source_quote="MissingQuote",
                                    current_evidence=CurrentQuoteEvidence(
                                        field_path="translated_text",
                                        quote="Третий",
                                    ),
                                    problem="Ошибка",
                                    minimal_fix_reason="Правка",
                                ),
                            ),
                        ),
                    )
                )
            else:
                cand_id, prop_sha = request.correction_candidate_refs[0]
                payload = ChapterCorrectionReviewResponse(
                    candidates=(
                        CorrectionVerdict(
                            candidate_id=cand_id,
                            proposal_sha256=prop_sha,
                            verdict="confirmed",
                            error_supported=True,
                            evidence_valid=True,
                            minimal=True,
                            no_semantic_loss=True,
                            reason="Подтверждено.",
                        ),
                    )
                )
            return LLMResponse(
                payload=payload,
                raw_content="{}",
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
        llm_client=FakeClient(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    propose_checked = await handler._propose_group(
        CorrectChapterCommand(doc.id, section.id, task.id),
        (b1.id, b2.id, b3.id),
    )
    # b1 is unchanged and b3 went directly to awaiting_human; only b2 is awaiting_review
    assert propose_checked == 2
    assert note_source_calls == 0

    awaiting_review_ids = tuple(
        c.candidate_id for c in candidates_store.values() if c.state == "awaiting_review"
    )
    assert len(awaiting_review_ids) == 1
    review_checked = await handler._review_group(
        CorrectChapterCommand(doc.id, section.id, task.id),
        awaiting_review_ids,
    )
    assert review_checked == 1
    assert propose_checked + review_checked == 3


def test_correct_chapter_v2_rebinds_content_evidence_per_block_and_matches_prepare_candidates_sha():
    from linguary.application.correction_dto import (
        ChapterCorrectionV2Response,
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )
    from linguary.application.llm_dto import LanguageNoteResponse
    from linguary.application.retry_policy import ResultValidationError
    from linguary.application.use_cases.correct_chapter import (
        CorrectChapter,
        _alias_error_for_retry,
        prepare_correction_candidates,
    )
    from linguary.domain import LanguageNote
    from linguary.domain.book_conditions import thaw
    from linguary.domain.content_plan import (
        ContentEvidence,
        ContentPlan,
        Difficulty,
        HelpEvidence,
        RequiredPoint,
        SourceAnchor,
        artifact_key,
    )
    from linguary.domain.llm_log import Violation

    section = make_analysis_section(
        texts=(
            "Plain opening.",
            "Second idiom appears here.",
            "Third idiom appears here.",
        ),
    )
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
    anchor2 = SourceAnchor(block_id=b2.id, start=0, end=12, quote="Second idiom")
    anchor3 = SourceAnchor(block_id=b3.id, start=0, end=11, quote="Third idiom")
    diff2 = Difficulty(
        id="df-" + "2" * 64,
        anchors=(anchor2,),
        owner_block_id=b2.id,
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint(id="p2", description="explain second idiom"),),
    )
    diff3 = Difficulty(
        id="df-" + "3" * 64,
        anchors=(anchor3,),
        owner_block_id=b3.id,
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint(id="p3", description="explain third idiom"),),
    )
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(diff2, diff3),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-ev",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id, b3.id),
        content_plan=content_plan,
    )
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

    old_note2 = LanguageNote(
        id="n-1-1",
        block_id=b2.id,
        original_excerpt="Second idiom",
        note="Старое объяснение второй идиомы.",
        translated_excerpt=None,
    )
    old_note3 = LanguageNote(
        id="n-1-2",
        block_id=b3.id,
        original_excerpt="Third idiom",
        note="Старое объяснение третьей идиомы.",
        translated_excerpt=None,
    )
    ev1 = ContentEvidence(plan_sha256=content_plan.sha256, evidence=(), version=3)
    ev2 = ContentEvidence(
        plan_sha256=content_plan.sha256,
        evidence=(
            HelpEvidence(
                difficulty_id=diff2.id,
                point_id="p2",
                artifact_kind="language_note.note",
                block_id=b2.id,
                artifact_key=artifact_key(
                    "language_note.note",
                    b2.id,
                    {"original_excerpt": old_note2.original_excerpt, "note": old_note2.note, "translated_excerpt": None},
                ),
                body_excerpt=old_note2.note,
            ),
        ),
        version=3,
    )
    ev3 = ContentEvidence(
        plan_sha256=content_plan.sha256,
        evidence=(
            HelpEvidence(
                difficulty_id=diff3.id,
                point_id="p3",
                artifact_kind="language_note.note",
                block_id=b3.id,
                artifact_key=artifact_key(
                    "language_note.note",
                    b3.id,
                    {"original_excerpt": old_note3.original_excerpt, "note": old_note3.note, "translated_excerpt": None},
                ),
                body_excerpt=old_note3.note,
            ),
        ),
        version=3,
    )
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Простое начало.", content_evidence=ev1)
    res2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Вторая идиома здесь.",
        language_notes=(old_note2,),
        content_evidence=ev2,
    )
    res3 = BlockProcessingResult(
        block_id=b3.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Третья идиома здесь.",
        language_notes=(old_note3,),
        content_evidence=ev3,
    )
    results = {b1.id: res1, b2.id: res2, b3.id: res3}
    bindings = {
        b.id: {"book_id": doc.id, "conditions_id": "cond-1", "attempt_id": "att-0", "artifact_revision_id": f"art-{idx}"}
        for idx, b in enumerate(section.blocks, start=1)
    }
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(id="cond-1", payload={"schema_version": 1, "versions": {"validators": 3}}),
        snapshot=snapshot,
        blocks=section.blocks,
        results=results,
        bindings=bindings,
        input_generations={b1.id: 1, b2.id: 1, b3.id: 1},
    )
    fake_tx = SimpleNamespace(
        work=SimpleNamespace(list_correction_candidates=lambda *a, **kw: ()),
    )

    prop2 = ProposedBlockResponse(
        block_id=b2.id,
        translated_text="Вторая идиома здесь.",
        glossary_hints=(),
        language_notes=(
            LanguageNoteResponse(
                source_block_id=b2.id,
                original_excerpt="Second idiom",
                note="Уточнённое объяснение второй идиомы.",
                translated_excerpt=None,
            ),
        ),
        issues=(
            CorrectionIssue(
                field_path="language_notes[0].note",
                source_quote="Second idiom",
                current_evidence=CurrentQuoteEvidence(field_path="language_notes[0].note", quote="Старое"),
                problem="Неточное пояснение",
                minimal_fix_reason="Уточнить смысл идиомы",
            ),
        ),
    )
    prop3 = ProposedBlockResponse(
        block_id=b3.id,
        translated_text="Третья идиома здесь.",
        glossary_hints=(),
        language_notes=(
            LanguageNoteResponse(
                source_block_id=b3.id,
                original_excerpt="here",
                note="Дополнительная заметка о наречии.",
                translated_excerpt=None,
            ),
            LanguageNoteResponse(
                source_block_id=b3.id,
                original_excerpt="Third idiom",
                note="Уточнённое объяснение третьей идиомы.",
                translated_excerpt=None,
            ),
        ),
        issues=(
            CorrectionIssue(
                field_path="language_notes[0].note",
                source_quote="Third idiom",
                current_evidence=CurrentQuoteEvidence(field_path="language_notes[0].note", quote="Старое"),
                problem="Неточное пояснение",
                minimal_fix_reason="Уточнить смысл третьей идиомы",
            ),
        ),
    )
    validator = make_validator()
    handler = CorrectChapter(unit_of_work=None, llm_client=None, snapshot=snapshot, validator=validator)
    response = ChapterCorrectionV2Response((UnchangedBlockResponse(b1.id), prop2, prop3))
    cand_results = handler._candidates(fake_tx, inputs, response)

    assert cand_results[1].content_evidence.evidence[0].body_excerpt == "Уточнённое объяснение второй идиомы."
    assert cand_results[2].content_evidence.evidence[0].body_excerpt == "Уточнённое объяснение третьей идиомы."

    immutable_b3 = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": doc.id,
                "run_id": "run-1",
                "conditions_id": "cond-1",
                "section_id": section.id,
                "block_id": b3.id,
                "input_sha256": inputs.checksums[b3.id],
                "input_generation": 1,
                "group_id": "grp-1",
                "proposal_attempt_id": "att-1",
                "context_sha256": inputs.context_sha256,
                "source_binding": bindings[b3.id],
                "original": {"text": b3.text},
                "current_result": asdict(res3),
                "result": asdict(cand_results[2]),
                "proposal": asdict(prop3),
                "evidence_valid": True,
            }
        )
    )
    cand_b3 = CorrectionCandidate(
        candidate_id="cand-b3",
        book_id=doc.id,
        run_id="run-1",
        conditions_id="cond-1",
        section_id=section.id,
        block_id=b3.id,
        input_sha256=inputs.checksums[b3.id],
        input_generation=1,
        proposal_sha256=canonical_sha(immutable_b3),
        payload=immutable_b3,
        group_id="grp-1",
        proposal_attempt_id="att-1",
    )
    fake_tx_with_cand = SimpleNamespace(
        work=SimpleNamespace(list_correction_candidates=lambda *a, **kw: (cand_b3,)),
    )
    reprepared, = prepare_correction_candidates(fake_tx_with_cand, inputs, (cand_b3,), validator)
    assert canonical_sha(asdict(reprepared)) == canonical_sha(thaw(cand_b3.payload["result"]))

    # Missing coverage raises ResultValidationError with canonical violation; _alias_error_for_retry aliases on a copy only.
    broken_prop2 = replace(prop2, language_notes=())
    with pytest.raises(ResultValidationError) as exc_info:
        handler._candidates(
            fake_tx,
            inputs,
            ChapterCorrectionV2Response((UnchangedBlockResponse(b1.id), broken_prop2, UnchangedBlockResponse(b3.id))),
        )
    err = exc_info.value
    assert err.violation is not None
    assert err.violation.block_ids == (b2.id,)

    violation_only_err = ResultValidationError(
        "Ошибка без идентификатора в тексте",
        violation=Violation("content_plan", "chapter_correction", scope="local", block_ids=(b2.id,), safe_message="msg"),
    )
    aliased_err = _alias_error_for_retry(violation_only_err, {b2.id: "b2"})
    assert aliased_err is not violation_only_err
    assert aliased_err.violation.block_ids == ("b2",)
    assert violation_only_err.violation.block_ids == (b2.id,)

    # A2 with validators v4 resolves uncovered difficulty into partial coverage + unresolved fragment_assistances.
    a2_inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(
            id="cond-a2",
            payload={"schema_version": 1, "reader_level": "a2", "versions": {"validators": 4}},
        ),
        snapshot=snapshot,
        blocks=section.blocks,
        results=results,
        bindings=bindings,
        input_generations={b1.id: 1, b2.id: 1, b3.id: 1},
    )
    a2_results = handler._candidates(
        fake_tx,
        a2_inputs,
        ChapterCorrectionV2Response((UnchangedBlockResponse(b1.id), broken_prop2, UnchangedBlockResponse(b3.id))),
    )
    assert a2_results[1].content_evidence.structural_coverage == "partial"
    assert len(a2_results[1].fragment_assistances) == 1
    assert a2_results[1].fragment_assistances[0].difficulty_id == diff2.id
    assert a2_results[1].fragment_assistances[0].kind == "unresolved"


@pytest.mark.asyncio
async def test_correct_chapter_v2_materializes_null_lists_and_compacts_archive_preserving_confirmed_candidate(
    tmp_path,
    monkeypatch,
):
    from datetime import UTC, datetime
    from hashlib import sha256

    import linguary.application.use_cases.correct_chapter as module
    from linguary.adapters.db import Base, SqlAlchemyUnitOfWork, create_database_engine
    from linguary.adapters.db.models import (
        BookConditionsRow,
        BookRow,
        CorrectionInputRow,
        LLMAttemptRow,
        ProcessingRunRow,
    )
    from linguary.adapters.llm.correction_payloads import ChapterCorrectionV2Schema
    from linguary.application.correction_dto import (
        LLMPayloadError,
        proposed_block_from_payload,
    )
    from linguary.application.use_cases.correct_chapter import _filtered_chapter_context
    from linguary.domain import (
        ConceptType,
        GlossaryHint,
        GlossarySnapshotEntry,
        LanguageNote,
        TermStatus,
    )
    from linguary.domain.book_conditions import thaw

    section = make_analysis_section(
        texts=(
            "Lantern shines brightly.",
            "Second quiet sentence.",
            "Third quiet sentence.",
            "Fourth quiet sentence.",
            "Fifth quiet sentence.",
            "Harbor appears far away.",
        ),
    )
    doc = make_analysis_document((section,))
    b1, b2, b3, b4, b5, b6 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        (
            (b1.id, BlockTreatment.GLOSSARY_ONLY),
            *((b.id, BlockTreatment.TRANSLATE) for b in (b2, b3, b4, b5, b6)),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-null",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in section.blocks),
    )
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
    glossary_snapshot = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Lantern",
                translation="Фонарь",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
            GlossarySnapshotEntry(
                source_text="Harbor",
                translation="Гавань",
                type=ConceptType.PLACE,
                status=TermStatus.APPROVED,
            ),
        )
    )
    existing_hint = GlossaryHint(original="Lantern", translation="фонарь", note="светильник")
    existing_note = LanguageNote(
        id="n-1-1",
        block_id=b2.id,
        original_excerpt="Second quiet",
        note="Спокойная интонация.",
        translated_excerpt="Второе тихое",
    )
    results = {
        b1.id: BlockProcessingResult(
            block_id=b1.id,
            treatment=BlockTreatment.GLOSSARY_ONLY,
            translated_text=None,
            glossary_hints=(existing_hint,),
        ),
        b2.id: BlockProcessingResult(
            block_id=b2.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text="Второе старое предложение.",
            language_notes=(existing_note,),
        ),
        **{
            b.id: BlockProcessingResult(
                block_id=b.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=f"Перевод {idx}.",
            )
            for idx, b in enumerate((b3, b4, b5, b6), start=3)
        },
    }
    cond_id = str(uuid4())
    run_id = str(uuid4())
    task_id = str(uuid4())
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
            "payload_json": {"schema_version": 1},
        }
        for b in section.blocks
    }
    generations = {b.id: 1 for b in section.blocks}
    run = SimpleNamespace(id=run_id, glossary_snapshot=glossary_snapshot)
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()

    # Window around b1 includes b1..b3, so "Lantern" stays and "Harbor" (only in b6) is filtered out.
    filtered = _filtered_chapter_context(initial_inputs, (b1.id,))
    assert [e["source_text"] for e in filtered["run_glossary"]["entries"]] == ["Lantern"]

    # Schema -> DTO -> alias resolution -> proposed_block_from_payload preserves None before materialization.
    parsed_schema = ChapterCorrectionV2Schema.model_validate(
        {
            "blocks": [
                {"block_id": "b1", "status": "unchanged"},
                {
                    "block_id": "b2",
                    "status": "proposed",
                    "translated_text": "Второе тихое предложение.",
                    "glossary_hints": None,
                    "language_notes": None,
                    "issues": [
                        {
                            "field_path": "translated_text",
                            "source_quote": "Second quiet",
                            "current_evidence": {
                                "kind": "quote",
                                "field_path": "translated_text",
                                "quote": "старое",
                            },
                            "problem": "Неточный перевод",
                            "minimal_fix_reason": "Передать quiet точно",
                        }
                    ],
                },
                *[{"block_id": f"b{i}", "status": "unchanged"} for i in range(3, 7)],
            ]
        }
    )
    dto_with_aliases = parsed_schema.to_dto()
    resolved_dto = dto_with_aliases.with_resolved_block_ids(initial_inputs.alias_to_block_id)
    raw_b2 = resolved_dto.blocks[1]
    assert raw_b2.glossary_hints is None
    assert raw_b2.language_notes is None
    with pytest.raises(LLMPayloadError):
        raw_b2.validate_treatment(BlockTreatment.TRANSLATE)
    roundtrip_partial = proposed_block_from_payload(asdict(raw_b2))
    assert roundtrip_partial.glossary_hints is None
    assert roundtrip_partial.language_notes is None

    # Full _propose_group + _review_group and SQLite _confirmed_candidate check.
    engine = create_database_engine(tmp_path / "compact_archive.db")
    Base.metadata.create_all(engine)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    now = datetime.now(UTC)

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
    work_bindings = {
        ("task", task.id): {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
                "manifest": initial_inputs.manifest,
            },
        },
    }
    attempts_store: dict[str, SimpleNamespace] = {}
    candidates_store: dict[str, CorrectionCandidate] = {}
    archived_items: list[dict] = []
    saved_checks: dict[str, object] = {}
    captured_requests: list = []

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return work_bindings.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload, **kwargs):
            work_bindings[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def add_correction_candidates(self, candidates):
            for c in candidates:
                candidates_store[c.candidate_id] = c

        def get_correction_candidate(self, cid):
            return candidates_store.get(cid)

        def list_correction_candidates(self, run_id, *, section_id=None, states=None):
            return tuple(
                c for c in candidates_store.values()
                if states is None or c.state in states
            )

        def correction_checks(self, run_id, section_id):
            return tuple(saved_checks.values())

        def replace_correction_checks(self, run_id, section_id, checks):
            for c in checks:
                saved_checks[c.block_id] = c

        def get_attempt(self, attempt_id):
            return attempts_store.get(attempt_id)

        def transition_attempt(self, attempt_id, new_state, *, expected_state):
            attempts_store[attempt_id].state = new_state

        def archive_artifacts(self, items):
            ids = []
            for item in items:
                art_id = str(uuid4())
                archived_items.append({"id": art_id, **item})
                ids.append(art_id)
            return tuple(ids)

        def record_correction_verdict(self, candidate_id, *, state, review, review_attempt_id, **kwargs):
            old = candidates_store[candidate_id]
            candidates_store[candidate_id] = replace(
                old, state=state, review=review, review_attempt_id=review_attempt_id
            )

        def replace_result_binding(self, key, *, book_id, conditions_id, attempt_id, artifact_revision_id, **kwargs):
            block_id = key.split(":", 1)[1]
            bindings[block_id] = {
                **bindings[block_id],
                "book_id": book_id,
                "conditions_id": conditions_id,
                "attempt_id": attempt_id,
                "artifact_revision_id": artifact_revision_id,
                "payload_json": {"schema_version": 1},
            }

        def advance_correction_input(self, run_id, block_id, *, expected_generation, fingerprint):
            pass

        def stale_reviews(self, book_id):
            pass

    class FakeResults:
        def replace_results(self, run_id, updated):
            for r in updated:
                results[r.block_id] = r

    fake_tx = SimpleNamespace(
        tasks=SimpleNamespace(get=lambda tid: task),
        work=FakeWork(),
        results=FakeResults(),
    )

    monkeypatch.setattr(module, "correction_inputs", lambda tx, bid, sid: build_inputs())
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)

    class FakeClient:
        async def generate(self, request):
            captured_requests.append(request)
            ctx = request.call_context
            attempts_store[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                book_id=doc.id,
                state="validated",
                task_id=task.id,
                run_id=run.id,
                conditions_id=conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task.attempts,
                    "operation_id": task.operation_id,
                },
            )
            if request.kind is LLMResponseKind.CHAPTER_CORRECTION:
                return LLMResponse(
                    payload=resolved_dto,
                    raw_content='{"huge_raw_response": true}',
                    provider="test",
                    model="gpt-test",
                    call_context=ctx,
                )
            cand_id, prop_sha = request.correction_candidate_refs[0]
            return LLMResponse(
                payload=ChapterCorrectionReviewResponse(
                    candidates=(
                        CorrectionVerdict(
                            candidate_id=cand_id,
                            proposal_sha256=prop_sha,
                            verdict="confirmed",
                            error_supported=True,
                            evidence_valid=True,
                            minimal=True,
                            no_semantic_loss=True,
                            reason="Подтверждено.",
                        ),
                    )
                ),
                raw_content='{"huge_review_raw": true}',
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
        llm_client=FakeClient(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    all_block_ids = tuple(b.id for b in section.blocks)
    await handler._propose_group(CorrectChapterCommand(doc.id, section.id, task.id), all_block_ids)

    cand, = candidates_store.values()
    thawed_proposal = thaw(cand.payload["proposal"])
    assert thawed_proposal["glossary_hints"] == []
    assert len(thawed_proposal["language_notes"]) == 1
    assert thawed_proposal["language_notes"][0]["original_excerpt"] == "Second quiet"
    assert len(cand.payload["result"]["language_notes"]) == 1
    assert cand.payload["result"]["language_notes"][0]["id"] == "n-1-1"

    await handler._review_group(CorrectChapterCommand(doc.id, section.id, task.id), (cand.candidate_id,))
    reviewed_cand = candidates_store[cand.candidate_id]
    assert reviewed_cand.state == "auto_applied"

    # Review request filtered run_glossary to window around b2 (b1..b4) and omitted duplicate original/proposed_result.
    review_req = captured_requests[1]
    review_input = json.loads(review_req.input_text)
    assert [e["source_text"] for e in review_input["run_glossary"]["entries"]] == ["Lantern"]
    assert "original" not in review_input["candidates"][0]
    assert "proposed_result" not in review_input["candidates"][0]
    assert any(
        cb["block_id"] == "b2" and cb["text"] == b2.text
        for cb in review_input["chapter_blocks"]
    )

    # Verify compact archive structure for both proposal and review artifacts.
    proposal_art = next(a for a in archived_items if a["kind"] == "correction_proposal")
    review_art = next(a for a in archived_items if a["kind"] == "correction_review")
    expected_keys = {
        "schema_version",
        "response",
        "context_sha256",
        "input_checksums",
        "request_sha256",
        "ordered_block_ids",
        "candidate_refs",
    }
    for art, req in ((proposal_art, captured_requests[0]), (review_art, review_req)):
        assert set(art["body"].keys()) == expected_keys
        assert art["body"]["context_sha256"] == initial_inputs.context_sha256
        assert art["body"]["request_sha256"] == sha256(
            (req.instructions + "\n" + req.input_text).encode("utf-8")
        ).hexdigest()

    # Persist into real SQLite and verify SqlAlchemyWorkRepository._confirmed_candidate returns True.
    with uow.transaction() as tx:
        session = tx.work._session
        session.add(
            BookRow(
                id=doc.id,
                title="Book",
                authors_json=["Author"],
                identifier=None,
                publisher=None,
                source_language="en",
                target_language="ru",
                status="processing",
                source_epub_path="book.epub",
                export_validation_status=None,
                created_at=now,
            )
        )
        session.flush()
        tx.documents.save(doc)
        session.add(
            BookConditionsRow(
                id=conditions.id,
                book_id=doc.id,
                revision=1,
                schema_version=1,
                payload_json=conditions.payload,
                reproducibility="complete",
                created_at=now,
            )
        )
        session.add(
            ProcessingRunRow(
                id=run.id,
                book_id=doc.id,
                status="active",
                glossary_snapshot_json=[],
                llm_settings_json={},
                created_at=now,
            )
        )
        session.flush()
        for att in attempts_store.values():
            session.add(
                LLMAttemptRow(
                    id=att.id,
                    book_id=doc.id,
                    conditions_id=conditions.id,
                    task_id=task.id,
                    run_id=run.id,
                    generation=1,
                    ordinal=1,
                    state="accepted",
                    context_json=att.context,
                    outcome_json={},
                )
            )
        session.add(
            CorrectionInputRow(
                run_id=run.id,
                block_id=b2.id,
                generation=1,
                fingerprint=canonical_sha(
                    dict(
                        input_sha256=cand.input_sha256,
                        source_result_binding=thaw(cand.payload["source_binding"]),
                    )
                ),
            )
        )
        session.flush()
        tx.work.archive_artifacts([review_art])
        tx.work.add_correction_candidates((cand,))
        tx.work.record_correction_verdict(
            cand.candidate_id,
            proposal_sha256=cand.proposal_sha256,
            input_sha256=cand.input_sha256,
            review_attempt_id=reviewed_cand.review_attempt_id,
            review=reviewed_cand.review,
            state="auto_applied",
        )
        persisted = tx.work.get_correction_candidate(cand.candidate_id)
        assert tx.work._confirmed_candidate(persisted) is True


def test_correction_issue_and_note_id_preservation_match_normalized_typography():
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        ChapterCorrectionV2Response,
        CorrectedBlockResponse,
        CorrectionIssue,
        CorrectionSnapshot,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )
    from linguary.application.llm_dto import GlossaryHintResponse, LanguageNoteResponse
    from linguary.application.retry_policy import ResultValidationError
    from linguary.application.use_cases.correct_chapter import CorrectChapter
    from linguary.domain import GlossaryHint, LanguageNote
    from linguary.domain.content_plan import (
        ContentEvidence,
        ContentPlan,
        Difficulty,
        RequiredPoint,
        SourceAnchor,
    )
    from linguary.domain.learning import FragmentAssistance

    section = make_analysis_section(
        texts=(
            "“Don’t—wait,” she whispered.",
            "“Hold—on,” he muttered.",
        ),
    )
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks

    # 1. CurrentQuoteEvidence.valid_for and CorrectionIssue.valid_for use find_quote_span
    #    and exclude metadata keys {'id', 'block_id', 'source_block_id'}.
    current_note = LanguageNote(
        id="ln-ch01-007",
        block_id=b1.id,
        original_excerpt="“Don’t—wait”",
        note="Старая разговорная заметка.",
        translated_excerpt="«Не жди — останься»",
    )
    current_res = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="«Не жди — останься», — прошептала она.",
        language_notes=(current_note,),
    )
    current_dict = asdict(current_res)

    issue = CorrectionIssue(
        field_path="translated_text",
        source_quote="don't-wait",
        current_evidence=CurrentQuoteEvidence(
            field_path="translated_text",
            quote='"не жди - останься"',
        ),
        problem="Неточный перевод реплики",
        minimal_fix_reason="Уточнить смысл без лишних правок",
    )
    assert issue.valid_for(b1.text, current_dict) is True

    note_dict_with_meta = {
        "language_notes": [
            {
                "id": "ln-ch01-007",
                "block_id": b1.id,
                "source_block_id": "b1",
                "original_excerpt": "“Don’t—wait”",
                "note": "Старая разговорная заметка.",
                "translated_excerpt": None,
            }
        ]
    }
    assert CurrentQuoteEvidence("language_notes[0]", "ln-ch01-007").valid_for(note_dict_with_meta) is False
    assert CurrentQuoteEvidence("language_notes[0]", b1.id).valid_for(note_dict_with_meta) is False
    assert CurrentQuoteEvidence("language_notes[0]", "b1").valid_for(note_dict_with_meta) is False
    assert CurrentQuoteEvidence("language_notes[0]", "Don't-wait").valid_for(note_dict_with_meta) is True

    # 2. LanguageNote.id preservation in CorrectChapter._candidates matches normalized typography.
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.READ_AS_IS)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-typo",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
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
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.READ_AS_IS)
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(id="cond-1", payload={"schema_version": 1, "versions": {"validators": 3}}),
        snapshot=snapshot,
        blocks=section.blocks,
        results={b1.id: current_res, b2.id: res2},
        bindings={b1.id: None, b2.id: None},
    )
    fake_tx = SimpleNamespace(work=SimpleNamespace(list_correction_candidates=lambda *a, **kw: ()))
    validator = make_validator()
    handler = CorrectChapter(unit_of_work=None, llm_client=None, snapshot=snapshot, validator=validator)

    proposed_b1 = ProposedBlockResponse(
        block_id=b1.id,
        translated_text="— Не жди, — прошептала она.",
        glossary_hints=(),
        language_notes=(
            LanguageNoteResponse(
                source_block_id=b1.id,
                original_excerpt="whispered",
                note="Новая заметка о глаголе.",
            ),
            LanguageNoteResponse(
                source_block_id=b1.id,
                original_excerpt="Don't-wait",
                note="Обновлённая разговорная заметка.",
            ),
        ),
        issues=(issue,),
    )
    candidates = handler._candidates(
        fake_tx,
        inputs,
        ChapterCorrectionV2Response((proposed_b1, UnchangedBlockResponse(b2.id))),
    )
    assert len(candidates[0].language_notes) == 2
    assert candidates[0].language_notes[1].id == "ln-ch01-007"
    assert candidates[0].language_notes[0].id != "ln-ch01-007"

    # 3. fragment_assistances overlap check in CorrectChapter._candidates uses find_quote_span.
    eh_b1_anchor = SourceAnchor(block_id=b1.id, start=1, end=11, quote="Don’t—wait")
    eh_b1_diff = Difficulty(
        id="df-" + "8" * 64,
        anchors=(eh_b1_anchor,),
        owner_block_id=b1.id,
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint(id="p1", description="do not wait"),),
    )
    eh_anchor = SourceAnchor(block_id=b2.id, start=1, end=8, quote="Hold—on")
    eh_diff = Difficulty(
        id="df-" + "9" * 64,
        anchors=(eh_anchor,),
        owner_block_id=b2.id,
        kind="idiom",
        priority="critical",
        help_kind="explanation",
        required_points=(RequiredPoint(id="p1", description="wait briefly"),),
    )
    eh_content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        difficulties=(eh_b1_diff, eh_diff),
    )
    eh_plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.GLOSSARY_ONLY), (b2.id, BlockTreatment.READ_AS_IS)),
    )
    eh_analysis = ChapterAnalysis.create(
        id="analysis-eh",
        section_id=section.id,
        treatment_plan=eh_plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
        content_plan=eh_content_plan,
    )
    eh_assistance = FragmentAssistance(
        difficulty_id=eh_diff.id,
        point_ids=("p1",),
        kind="sentence_rephrase",
        text="Wait for a short moment.",
        anchors=(eh_anchor,),
    )
    eh_b1_assistance = FragmentAssistance(
        difficulty_id=eh_b1_diff.id,
        point_ids=("p1",),
        kind="sentence_rephrase",
        text="Do not wait.",
        anchors=(eh_b1_anchor,),
    )
    eh_res1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint(original="whispered", translation="прошептала"),),
        fragment_assistances=(eh_b1_assistance,),
        content_evidence=ContentEvidence(plan_sha256=eh_content_plan.sha256, version=3),
    )
    eh_res2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.READ_AS_IS,
        fragment_assistances=(eh_assistance,),
        content_evidence=ContentEvidence(plan_sha256=eh_content_plan.sha256, version=3),
    )
    v1_snapshot = CorrectionSnapshot(
        model="gpt-test",
        route={"provider": "openai_compatible", "base_url": "https://example.test/v1", "proxy": "", "route_id": "r1"},
        parameters=dict(snapshot.parameters),
        prompt="Correct.",
        versions=CORRECTION_VERSIONS,
    )
    eh_inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=eh_analysis,
        run=SimpleNamespace(id="run-eh", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(
            id="cond-eh",
            payload={"schema_version": 1, "english_help": True, "versions": {"validators": 3}},
        ),
        snapshot=v1_snapshot,
        blocks=section.blocks,
        results={b1.id: eh_res1, b2.id: eh_res2},
        bindings={b1.id: None, b2.id: None},
    )
    eh_handler = CorrectChapter(unit_of_work=None, llm_client=None, snapshot=v1_snapshot, validator=validator)

    with pytest.raises(ResultValidationError, match="дублирует защищённую помощь к фрагменту"):
        eh_handler._candidates(
            fake_tx,
            eh_inputs,
            ChapterCorrectionResponse(
                blocks=(
                    UnchangedBlockResponse(b1.id),
                    CorrectedBlockResponse(
                        block_id=b2.id,
                        translated_text=None,
                        glossary_hints=(),
                        language_notes=(
                            LanguageNoteResponse(
                                source_block_id=b2.id,
                                original_excerpt="hold-on",
                                note="Подожди.",
                            ),
                        ),
                    ),
                )
            ),
        )

    with pytest.raises(ResultValidationError, match="дублирует защищённую помощь к фрагменту"):
        eh_handler._candidates(
            fake_tx,
            eh_inputs,
            ChapterCorrectionResponse(
                blocks=(
                    CorrectedBlockResponse(
                        block_id=b1.id,
                        translated_text=None,
                        glossary_hints=(
                            GlossaryHintResponse(original="don't-wait", translation="не жди"),
                        ),
                        language_notes=(),
                    ),
                    UnchangedBlockResponse(b2.id),
                )
            ),
        )

    non_overlapping = eh_handler._candidates(
        fake_tx,
        eh_inputs,
        ChapterCorrectionResponse(
            blocks=(
                CorrectedBlockResponse(
                    block_id=b1.id,
                    translated_text=None,
                    glossary_hints=(
                        GlossaryHintResponse(original="whispered", translation="шепнула"),
                    ),
                    language_notes=(),
                ),
                UnchangedBlockResponse(b2.id),
            )
        ),
    )
    assert non_overlapping[0].glossary_hints[0].translation == "шепнула"


def test_llm_run_glossary_list_drops_service_fields_and_empty_note():
    from linguary.application.use_cases.correct_chapter import _llm_run_glossary

    cleaned = _llm_run_glossary([
        {
            'id': 'entry-1',
            'book_id': 'book-1',
            'created_at': '2020-01-01T00:00:00Z',
            'concept_id': 'concept-1',
            'note': '   ',
            'source_text': 'cat',
        },
        {'source_text': 'dog', 'note': None},
    ])

    assert cleaned == [{'source_text': 'cat'}, {'source_text': 'dog'}]


def test_materialize_for_rejects_null_translation_without_list_edits_on_translate_block():
    from linguary.application.correction_dto import (
        ChapterCorrectionV2Response,
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
    )
    from linguary.application.llm_dto import (
        GlossaryHintResponse,
        LLMPayloadError,
        LanguageNoteResponse,
    )
    from linguary.domain import GlossaryHint, LanguageNote

    b1 = "block-1"
    b2 = "block-2"
    previous_translate = BlockProcessingResult(
        block_id=b1,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Старый перевод предложения.",
        glossary_hints=(GlossaryHint(original="Lantern", translation="фонарь"),),
        language_notes=(
            LanguageNote(
                id="ln-ch01-001",
                block_id=b1,
                original_excerpt="Lantern",
                note="Старая заметка.",
            ),
        ),
    )
    note_issue = CorrectionIssue(
        field_path="language_notes[0].note",
        source_quote="Lantern",
        current_evidence=CurrentQuoteEvidence(field_path="language_notes[0].note", quote="Старая"),
        problem="Неточная заметка",
        minimal_fix_reason="Уточнить заметку",
    )
    translation_issue = CorrectionIssue(
        field_path="translated_text",
        source_quote="Lantern",
        current_evidence=CurrentQuoteEvidence(field_path="translated_text", quote="Старый"),
        problem="Неточный перевод",
        minimal_fix_reason="Исправить слово",
    )

    # 1. Rejects null translated_text when both glossary_hints and language_notes are None on TRANSLATE block.
    all_null_proposal = ProposedBlockResponse(
        block_id=b1,
        translated_text=None,
        glossary_hints=None,
        language_notes=None,
        issues=(note_issue,),
    )
    with pytest.raises(LLMPayloadError):
        all_null_proposal.materialize_for(previous_translate)
    with pytest.raises(LLMPayloadError):
        ChapterCorrectionV2Response((all_null_proposal,)).materialize_for({b1: previous_translate})

    # 2. Rejects null translated_text when any issue targets translated_text, even if list edits are provided.
    null_with_translation_issue = ProposedBlockResponse(
        block_id=b1,
        translated_text=None,
        glossary_hints=(GlossaryHintResponse(original="Lantern", translation="светильник"),),
        language_notes=(),
        issues=(translation_issue,),
    )
    with pytest.raises(LLMPayloadError):
        null_with_translation_issue.materialize_for(previous_translate)

    # 3. Allows null translated_text on TRANSLATE block when editing notes/hints only and issues do not target translated_text.
    valid_list_only_proposal = ProposedBlockResponse(
        block_id=b1,
        translated_text=None,
        glossary_hints=None,
        language_notes=(
            LanguageNoteResponse(
                source_block_id=b1,
                original_excerpt="Lantern",
                note="Обновлённая заметка.",
            ),
        ),
        issues=(note_issue,),
    )
    materialized = valid_list_only_proposal.materialize_for(previous_translate)
    assert materialized.translated_text == "Старый перевод предложения."
    assert materialized.glossary_hints == (
        GlossaryHintResponse(original="Lantern", translation="фонарь", note=None),
    )
    assert len(materialized.language_notes) == 1
    assert materialized.language_notes[0].note == "Обновлённая заметка."

    # 4. Non-translate blocks keep translated_text=None during materialization.
    previous_glossary_only = BlockProcessingResult(
        block_id=b2,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        translated_text=None,
        glossary_hints=(GlossaryHint(original="Lantern", translation="фонарь"),),
    )
    glossary_only_proposal = ProposedBlockResponse(
        block_id=b2,
        translated_text=None,
        glossary_hints=(GlossaryHintResponse(original="Lantern", translation="светильник"),),
        language_notes=None,
        issues=(
            CorrectionIssue(
                field_path="glossary_hints[0].translation",
                source_quote="Lantern",
                current_evidence=CurrentQuoteEvidence(
                    field_path="glossary_hints[0].translation",
                    quote="фонарь",
                ),
                problem="Уточнение подсказки",
                minimal_fix_reason="Заменить перевод",
            ),
        ),
    )
    materialized_go = glossary_only_proposal.materialize_for(previous_glossary_only)
    assert materialized_go.translated_text is None
    assert materialized_go.language_notes == ()


@pytest.mark.asyncio
async def test_wp4_batch_expectation_repair_on_10_blocks_3_blocks_and_payload_error(monkeypatch):
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        ChapterCorrectionV2Response,
        CorrectedBlockResponse,
        CorrectionIssue,
        CorrectionSnapshot,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )
    from linguary.application.use_cases import correct_chapter as cc_mod
    from linguary.application.use_cases.correct_chapter import CorrectChapter, _batch_expectation
    from linguary.domain import ProcessingTask

    def _build_env(num_blocks: int, *, v2: bool):
        texts = tuple(f"Sentence number {i}." for i in range(1, num_blocks + 1))
        section = make_analysis_section(texts=texts)
        doc = make_analysis_document((section,))
        blocks = section.blocks
        plan = TreatmentPlan.of_treatments(
            section.id,
            tuple((b.id, BlockTreatment.TRANSLATE) for b in blocks),
        )
        analysis = ChapterAnalysis.create(
            id=f"analysis-{num_blocks}",
            section_id=section.id,
            treatment_plan=plan,
            translation_instructions="",
            chapter_summary="",
            expected_block_ids=tuple(b.id for b in blocks),
        )
        params = {
            "temperature": 0.0,
            "max_output_tokens": 1000,
            "timeout_seconds": 30,
            "max_attempts": 2,
            "max_unit_source_chars": 8000,
            "input_price_per_mtok": 0,
            "output_price_per_mtok": 0,
        }
        if v2:
            snapshot = CorrectionSnapshotV2(
                model="gpt-test",
                route={
                    "provider": "openai_compatible",
                    "base_url": "https://example.test/v1",
                    "proxy": {"mode": "direct"},
                    "route_id": "r1",
                },
                parameters=params,
                prompt="Propose.",
                review_prompt="Review.",
                versions=CORRECTION_VERSIONS_V2,
            )
        else:
            snapshot = CorrectionSnapshot(
                model="gpt-test",
                route={
                    "provider": "openai_compatible",
                    "base_url": "https://example.test/v1",
                    "proxy": {"mode": "direct"},
                    "route_id": "r1",
                },
                parameters=params,
                prompt="Correct.",
                versions=CORRECTION_VERSIONS,
            )
        results = {
            b.id: BlockProcessingResult(
                block_id=b.id,
                treatment=BlockTreatment.TRANSLATE,
                translated_text=f"Предложение номер {i}.",
            )
            for i, b in enumerate(blocks, start=1)
        }
        cond_id = str(uuid4())
        run_id = str(uuid4())
        task_id = str(uuid4())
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
        run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
        conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})
        inputs = CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=blocks,
            results=results,
            bindings=bindings,
            input_generations=generations,
        )
        expected_identity = correction_task_identity(
            book_id=doc.id,
            run_id=run.id,
            section_id=section.id,
            input_generation="gen-1",
            policy_version=snapshot.policy_version,
        )
        task = ProcessingTask(
            id=task_id,
            book_id=doc.id,
            task_type=TaskType.CHAPTER_CORRECTION,
            scope_id=section.id,
            status=TaskStatus.RUNNING,
            attempts=1,
            operation_id=expected_identity.operation_id,
            policy_version=snapshot.policy_version,
        )
        task_binding = {
            "book_id": doc.id,
            "conditions_id": cond_id,
            "payload_json": {
                "run_id": run.id,
                "section_id": section.id,
                "input_generation": "gen-1",
            },
        }
        attempts: dict[str, SimpleNamespace] = {}
        stored_bindings: dict[tuple[str, str], dict] = {("task", task.id): task_binding}
        fake_tx = SimpleNamespace(
            tasks=SimpleNamespace(get=lambda tid: task if tid == task.id else None),
            results=SimpleNamespace(replace_results=lambda *_a, **_kw: None),
            work=SimpleNamespace(
                get_binding=lambda kind, eid: stored_bindings.get((kind, eid)),
                bind=lambda kind, eid, **kw: stored_bindings.__setitem__(
                    (kind, eid), {"payload_json": kw.get("payload", {}), **kw}
                ),
                get_attempt=lambda aid: attempts.get(aid),
                transition_attempt=lambda aid, state, **_kw: setattr(attempts[aid], "state", state),
                archive_artifacts=lambda items: tuple(str(uuid4()) for _ in items),
                replace_result_binding=lambda *_a, **_kw: None,
                stale_reviews=lambda *_a, **_kw: None,
                add_correction_candidates=lambda *_a, **_kw: None,
                replace_correction_checks=lambda *_a, **_kw: None,
                list_correction_candidates=lambda *_a, **_kw: (),
            ),
        )
        return doc, section, blocks, inputs, snapshot, task, attempts, fake_tx

    monkeypatch.setattr(cc_mod, "task_matches_inputs", lambda *_a, **_kw: True)
    monkeypatch.setattr(cc_mod, "record_rejection", lambda *_a, **_kw: None)
    monkeypatch.setattr(cc_mod, "finalize_response", lambda *_a, **_kw: None)

    # 1) 10-block V2 batch: validation error on 1 block (b3) -> repair asks for full batch array.
    doc10, sec10, blocks10, inputs10, snap10, task10, attempts10, tx10 = _build_env(10, v2=True)
    monkeypatch.setattr(cc_mod, "correction_inputs", lambda *_a, **_kw: inputs10)
    seen_requests_10: list = []

    class _Client10Validation:
        async def generate(self, request):
            seen_requests_10.append(request)
            ctx = request.call_context
            attempts10[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task10.id,
                run_id=inputs10.run.id,
                conditions_id=inputs10.conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task10.attempts,
                    "operation_id": task10.operation_id,
                },
            )
            if len(seen_requests_10) == 1:
                bad_issue = CorrectionIssue(
                    field_path="translated_text",
                    source_quote="Sentence number 3.",
                    current_evidence=CurrentQuoteEvidence(field_path="translated_text", quote="Предложение номер 3."),
                    problem="Опечатка",
                    minimal_fix_reason="Исправить",
                )
                payload = ChapterCorrectionV2Response(
                    blocks=tuple(
                        ProposedBlockResponse(
                            block_id=b.id,
                            translated_text="Первая строка.\nЛишняя вторая строка.",
                            glossary_hints=(),
                            language_notes=(),
                            issues=(bad_issue,),
                        )
                        if i == 2
                        else UnchangedBlockResponse(b.id)
                        for i, b in enumerate(blocks10)
                    )
                )
            else:
                payload = ChapterCorrectionV2Response(
                    blocks=tuple(UnchangedBlockResponse(b.id) for b in blocks10)
                )
            return LLMResponse(
                payload=payload,
                raw_content='{"blocks": []}',
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler10 = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(tx10)),
        llm_client=_Client10Validation(),
        snapshot=snap10,
        validator=make_validator(),
    )
    checked10 = await handler10._propose_group(
        CorrectChapterCommand(doc10.id, sec10.id, task10.id),
        tuple(b.id for b in blocks10),
    )
    assert checked10 == 10
    assert len(seen_requests_10) == 2
    repair10 = seen_requests_10[1].repair_instructions[-1]
    assert "верни полный массив всех блоков из исходного запроса" in repair10
    assert "- b3:" in repair10
    assert "Верни результат ровно для этих блоков" not in repair10

    # 2) 10-block V2 batch: LLMPayloadError from validate_for() -> repair lists all 10 blocks.
    seen_requests_payload: list = []

    class _Client10PayloadError:
        async def generate(self, request):
            seen_requests_payload.append(request)
            ctx = request.call_context
            attempts10[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task10.id,
                run_id=inputs10.run.id,
                conditions_id=inputs10.conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task10.attempts,
                    "operation_id": task10.operation_id,
                },
            )
            if len(seen_requests_payload) == 1:
                # Model returned only 1 block instead of 10 -> validate_for raises LLMPayloadError.
                payload = ChapterCorrectionV2Response(
                    blocks=(UnchangedBlockResponse(blocks10[2].id),)
                )
            else:
                payload = ChapterCorrectionV2Response(
                    blocks=tuple(UnchangedBlockResponse(b.id) for b in blocks10)
                )
            return LLMResponse(
                payload=payload,
                raw_content='{"blocks": [{"block_id": "b3", "status": "unchanged"}]}',
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler10_payload = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(tx10)),
        llm_client=_Client10PayloadError(),
        snapshot=snap10,
        validator=make_validator(),
    )
    checked_payload = await handler10_payload._propose_group(
        CorrectChapterCommand(doc10.id, sec10.id, task10.id),
        tuple(b.id for b in blocks10),
    )
    assert checked_payload == 10
    assert len(seen_requests_payload) == 2
    repair_payload = seen_requests_payload[1].repair_instructions[-1]
    assert "Верни результат ровно для этих блоков" in repair_payload
    for idx in range(1, 11):
        assert f"- b{idx}:" in repair_payload

    # 3) 3-block V2 batch: validation error on 1 of 3 blocks -> all 3 blocks listed in repair.
    doc3, sec3, blocks3, inputs3, snap3, task3, attempts3, tx3 = _build_env(3, v2=True)
    monkeypatch.setattr(cc_mod, "correction_inputs", lambda *_a, **_kw: inputs3)
    seen_requests_3: list = []

    class _Client3Validation:
        async def generate(self, request):
            seen_requests_3.append(request)
            ctx = request.call_context
            attempts3[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task3.id,
                run_id=inputs3.run.id,
                conditions_id=inputs3.conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task3.attempts,
                    "operation_id": task3.operation_id,
                },
            )
            if len(seen_requests_3) == 1:
                issue = CorrectionIssue(
                    field_path="translated_text",
                    source_quote="Sentence number 2.",
                    current_evidence=CurrentQuoteEvidence(field_path="translated_text", quote="Предложение номер 2."),
                    problem="Опечатка",
                    minimal_fix_reason="Исправить",
                )
                payload = ChapterCorrectionV2Response(
                    blocks=(
                        UnchangedBlockResponse(blocks3[0].id),
                        ProposedBlockResponse(
                            block_id=blocks3[1].id,
                            translated_text="Первая строка.\nВторая лишняя.",
                            glossary_hints=(),
                            language_notes=(),
                            issues=(issue,),
                        ),
                        UnchangedBlockResponse(blocks3[2].id),
                    )
                )
            else:
                payload = ChapterCorrectionV2Response(
                    blocks=tuple(UnchangedBlockResponse(b.id) for b in blocks3)
                )
            return LLMResponse(
                payload=payload,
                raw_content='{"blocks": []}',
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler3 = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(tx3)),
        llm_client=_Client3Validation(),
        snapshot=snap3,
        validator=make_validator(),
    )
    checked3 = await handler3._propose_group(
        CorrectChapterCommand(doc3.id, sec3.id, task3.id),
        tuple(b.id for b in blocks3),
    )
    assert checked3 == 3
    repair3 = seen_requests_3[1].repair_instructions[-1]
    assert "- b1:" in repair3 and "- b2:" in repair3 and "- b3:" in repair3

    # 4) V1 CorrectChapter._group: LLMPayloadError attaches full batch_expectation.
    doc_v1, sec_v1, blocks_v1, inputs_v1, snap_v1, task_v1, attempts_v1, tx_v1 = _build_env(3, v2=False)
    monkeypatch.setattr(cc_mod, "correction_inputs", lambda *_a, **_kw: inputs_v1)
    seen_requests_v1: list = []

    class _ClientV1Payload:
        async def generate(self, request):
            seen_requests_v1.append(request)
            ctx = request.call_context
            attempts_v1[ctx.attempt_id] = SimpleNamespace(
                id=ctx.attempt_id,
                state="validated",
                task_id=task_v1.id,
                run_id=inputs_v1.run.id,
                conditions_id=inputs_v1.conditions.id,
                context={
                    **ctx.to_dict(),
                    "task_attempt": task_v1.attempts,
                    "operation_id": task_v1.operation_id,
                },
            )
            if len(seen_requests_v1) == 1:
                payload = ChapterCorrectionResponse(
                    blocks=(
                        CorrectedBlockResponse(
                            block_id=blocks_v1[0].id,
                            translated_text="Предложение номер 1.",
                            glossary_hints=(),
                            language_notes=(),
                        ),
                    )
                )
            else:
                payload = ChapterCorrectionResponse(
                    blocks=tuple(UnchangedBlockResponse(b.id) for b in blocks_v1)
                )
            return LLMResponse(
                payload=payload,
                raw_content='{"blocks": []}',
                provider="test",
                model="gpt-test",
                call_context=ctx,
            )

    handler_v1 = CorrectChapter(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(tx_v1)),
        llm_client=_ClientV1Payload(),
        snapshot=snap_v1,
        validator=make_validator(),
    )
    checked_v1 = await handler_v1._group(
        CorrectChapterCommand(doc_v1.id, sec_v1.id, task_v1.id),
        tuple(b.id for b in blocks_v1),
    )
    assert checked_v1 == 3
    repair_v1 = seen_requests_v1[1].repair_instructions[-1]
    assert "- b1:" in repair_v1 and "- b2:" in repair_v1 and "- b3:" in repair_v1

    # 5) _batch_expectation fallback when inputs.analysis is None.
    no_analysis_inputs = SimpleNamespace(
        blocks=blocks3,
        document=doc3,
        analysis=None,
        results=inputs3.results,
    )
    fallback_exp = _batch_expectation(no_analysis_inputs, tuple(b.id for b in blocks3))
    assert fallback_exp.target_language == doc3.target_language
    assert fallback_exp.block_ids == tuple(b.id for b in blocks3)
    assert all(b.treatment is BlockTreatment.TRANSLATE for b in fallback_exp.blocks)


def test_candidate_changes_compact_diff_newlines_segments_and_review_request():
    from linguary.application.use_cases.correct_chapter import _candidate_changes
    from linguary.domain import GlossaryHint, LanguageNote

    # 1. Short translated_text with space -> newline replacement preserves visible \n and before/after.
    short_changes = _candidate_changes(
        {"translated_text": "— Привет! Он ушёл."},
        {"translated_text": "— Привет!\nОн ушёл."},
    )
    assert len(short_changes) == 1
    assert short_changes[0]["field_path"] == "translated_text"
    assert short_changes[0]["kind"] == "modified"
    assert "[- -][+\\n+]" in short_changes[0]["diff"]
    assert short_changes[0]["before"] == "— Привет! Он ушёл."
    assert short_changes[0]["after"] == "— Привет!\nОн ушёл."

    # 2. Long translated_text (> 120 chars) with two distant edits uses compact hunk diff without before/after.
    middle = " ".join(f"слово{i}" for i in range(1, 30))
    long_before = f"Начало два десятка {middle} конец починённый."
    long_after = f"Начало две дюжины {middle} конец починенный."
    assert len(long_before) > 120 and len(long_after) > 120
    long_changes = _candidate_changes(
        {"translated_text": long_before},
        {"translated_text": long_after},
    )
    assert len(long_changes) == 1
    assert long_changes[0]["kind"] == "modified"
    assert "before" not in long_changes[0]
    assert long_changes[0]["after"] == long_after
    assert " … " in long_changes[0]["diff"]
    assert "[-два десятка-][+две дюжины+]" in long_changes[0]["diff"]
    assert "[-починённый.-][+починенный.+]" in long_changes[0]["diff"]

    # 3. Multi-segment blocks match strictly by 1-based seg['index'] (not list position).
    seg_changes = _candidate_changes(
        {
            "translated_text": None,
            "segments": [
                {"index": 1, "translated_text": "Первый сегмент."},
                {"index": 3, "translated_text": "Третий старый."},
                {"index": 4, "translated_text": "Удалённый сегмент."},
            ],
        },
        {
            "translated_text": None,
            "segments": [
                {"index": 3, "translated_text": "Третий новый."},
                {"index": 1, "translated_text": "Первый сегмент."},
                {"index": 5, "translated_text": "Добавленный сегмент."},
            ],
        },
    )
    assert [c["field_path"] for c in seg_changes] == [
        "segments.3.translated_text",
        "segments.4.translated_text",
        "segments.5.translated_text",
    ]
    assert seg_changes[0]["kind"] == "modified"
    assert seg_changes[0]["before"] == "Третий старый."
    assert seg_changes[0]["after"] == "Третий новый."
    assert seg_changes[1] == {
        "field_path": "segments.4.translated_text",
        "kind": "removed",
        "value": "Удалённый сегмент.",
    }
    assert seg_changes[2] == {
        "field_path": "segments.5.translated_text",
        "kind": "added",
        "value": "Добавленный сегмент.",
    }

    # 4. glossary_hints and language_notes track field edits, optional add/remove, and list growth/shrink.
    list_changes = _candidate_changes(
        {
            "translated_text": "Текст.",
            "glossary_hints": [
                {"original": "two dozen", "translation": "два десятка", "note": None},
            ],
            "language_notes": [
                {
                    "source_block_id": "b1",
                    "original_excerpt": "First",
                    "translated_excerpt": "Первый",
                    "note": "Старая заметка.",
                },
                {
                    "source_block_id": "b1",
                    "original_excerpt": "Extra",
                    "translated_excerpt": None,
                    "note": "Лишняя заметка.",
                },
            ],
        },
        {
            "translated_text": "Текст.",
            "glossary_hints": [
                {"original": "two dozen", "translation": "две дюжины", "note": "Устойчивое число."},
                {"original": "owl", "translation": "сова", "note": None},
            ],
            "language_notes": [
                {
                    "source_block_id": "b1",
                    "original_excerpt": "First",
                    "translated_excerpt": None,
                    "note": "Новая заметка.",
                },
            ],
        },
    )
    by_path = {c["field_path"]: c for c in list_changes}
    assert by_path["glossary_hints.0.translation"]["kind"] == "modified"
    assert by_path["glossary_hints.0.translation"]["before"] == "два десятка"
    assert by_path["glossary_hints.0.translation"]["after"] == "две дюжины"
    assert by_path["glossary_hints.0.note"] == {
        "field_path": "glossary_hints.0.note",
        "kind": "added",
        "value": "Устойчивое число.",
    }
    assert by_path["glossary_hints.1"]["kind"] == "added"
    assert by_path["glossary_hints.1"]["value"]["original"] == "owl"
    assert by_path["language_notes.0.translated_excerpt"] == {
        "field_path": "language_notes.0.translated_excerpt",
        "kind": "removed",
        "value": "Первый",
    }
    assert by_path["language_notes.0.note"]["kind"] == "modified"
    assert by_path["language_notes.1"]["kind"] == "removed"
    assert by_path["language_notes.1"]["value"]["original_excerpt"] == "Extra"

    # 5. _review_request attaches `changes` to each candidate without leaking raw block UUIDs.
    section = make_analysis_section(texts=("Two dozen owls.",))
    doc = make_analysis_document((section,))
    b1, = section.blocks
    plan = TreatmentPlan.of_treatments(section.id, ((b1.id, BlockTreatment.TRANSLATE),))
    analysis = ChapterAnalysis.create(
        id="analysis-diff",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id,),
    )
    cur_res = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Два десятка сов.",
        glossary_hints=(GlossaryHint(original="two dozen", translation="два десятка"),),
        language_notes=(
            LanguageNote(id="ln-ch01-001", block_id=b1.id, original_excerpt="two dozen", note="Старое."),
        ),
    )
    prop_res = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Две дюжины сов.",
        glossary_hints=(GlossaryHint(original="two dozen", translation="две дюжины"),),
        language_notes=(
            LanguageNote(id="ln-ch01-001", block_id=b1.id, original_excerpt="two dozen", note="Новое."),
        ),
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results={b1.id: cur_res},
        bindings={b1.id: None},
    )
    cand_payload = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": doc.id,
                "run_id": "run",
                "conditions_id": "cond-1",
                "section_id": section.id,
                "block_id": b1.id,
                "input_sha256": inputs.checksums[b1.id],
                "input_generation": 1,
                "group_id": "g-1",
                "proposal_attempt_id": "a-1",
                "original": {"text": b1.text},
                "current_result": asdict(cur_res),
                "result": asdict(prop_res),
                "proposal": {"issues": []},
            }
        )
    )
    candidate = CorrectionCandidate(
        candidate_id="cand-diff-1",
        book_id=doc.id,
        run_id="run",
        conditions_id="cond-1",
        section_id=section.id,
        block_id=b1.id,
        input_sha256=inputs.checksums[b1.id],
        input_generation=1,
        proposal_sha256=canonical_sha(cand_payload),
        payload=cand_payload,
        group_id="g-1",
        proposal_attempt_id="a-1",
    )
    snapshot = SimpleNamespace(
        prompt="Propose.",
        review_prompt="Review.",
        parameters={"max_attempts": 1, "max_output_tokens": None},
    )
    req = CorrectChapterV2(
        unit_of_work=None, llm_client=None, snapshot=snapshot, validator=None
    )._review_request(inputs, SimpleNamespace(book_id=doc.id, id="t-1", scope_id=section.id), (candidate,))
    body = json.loads(req.input_text)
    cand_entry, = body["candidates"]
    assert [c["field_path"] for c in cand_entry["changes"]] == [
        "translated_text",
        "glossary_hints.0.translation",
        "language_notes.0.note",
    ]
    assert b1.id not in req.input_text

    # Non-breaking spaces (`\u00a0`) are preserved losslessly in `_compact_text_diff`.
    from linguary.application.use_cases.correct_chapter import _compact_text_diff

    nbsp_diff = _compact_text_diff("Он купил два\u00a0десятка сов.", "Он купил две\u00a0дюжины сов.")
    assert "два\u00a0десятка" in nbsp_diff
    assert "две\u00a0дюжины" in nbsp_diff
    assert "двадесятка" not in nbsp_diff
    nbsp_to_space = _compact_text_diff("два\u00a0десятка", "два десятка")
    assert "[-\u00a0-][+ +]" in nbsp_to_space


def test_llm_chapter_analysis_filters_instructions_without_shifting_context_sha256():
    from linguary.application.use_cases.correct_chapter import (
        _filtered_chapter_context,
        _llm_chapter_analysis,
    )
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    section = make_analysis_section(texts=("Hagrid called him a Muggle.",))
    doc = make_analysis_document((section,))
    (b1,) = section.blocks
    plan = TreatmentPlan.of_treatments(section.id, ((b1.id, BlockTreatment.TRANSLATE),))
    raw_instructions = (
        "1. Сохранять живой тон.\n"
        "2. Хагрид обращается к Гарри на «ты».\n"
        "3. Термин Muggle писать с заглавной буквы."
    )
    analysis = ChapterAnalysis.create(
        id="analysis-ctx-sha",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions=raw_instructions,
        chapter_summary="Summary.",
        expected_block_ids=(b1.id,),
    )
    glossary = GlossarySnapshot(
        entries=(
            GlossarySnapshotEntry(
                source_text="Hagrid",
                translation="Хагрид",
                type=ConceptType.PERSON,
                status=TermStatus.APPROVED,
                note="Обращение на «вы».",
            ),
            GlossarySnapshotEntry(
                source_text="Muggle",
                translation="магл",
                type=ConceptType.TERM,
                status=TermStatus.APPROVED,
            ),
        )
    )
    res1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Хагрид назвал его маглом.",
    )
    inputs_with_glossary = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=glossary),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results={b1.id: res1},
        bindings={b1.id: None},
    )
    # CorrectionInputs.context MUST keep raw translation_instructions unchanged (0 context_sha256 drift).
    assert inputs_with_glossary.context["chapter_analysis"]["translation_instructions"] == raw_instructions

    # Filtering happens only in _llm_chapter_analysis / _filtered_chapter_context.
    filtered_ctx = _filtered_chapter_context(inputs_with_glossary, (b1.id,))
    assert filtered_ctx["chapter_analysis"]["translation_instructions"] == "1. Сохранять живой тон."

    direct_filtered = _llm_chapter_analysis(
        inputs_with_glossary.context["chapter_analysis"],
        inputs_with_glossary.block_aliases,
        mandatory_glossary=glossary.mandatory_entries,
    )
    assert direct_filtered is not None
    assert direct_filtered["translation_instructions"] == "1. Сохранять живой тон."


def test_head_noun_glossary_alias_preserves_context_sha256_and_filters_llm_context():
    from linguary.application.correction import matches_glossary_entry_in_text
    from linguary.application.use_cases.correct_chapter import (
        _filter_llm_run_glossary,
        _filtered_chapter_context,
    )
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    stone_approved = GlossarySnapshotEntry(
        source_text="Philosopher's Stone",
        translation="Философский камень",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    stone_suggested = GlossarySnapshotEntry(
        source_text="Dark Wand",
        translation="Тёмная палочка",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )
    person_approved = GlossarySnapshotEntry(
        source_text="James Potter",
        translation="Джеймс Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
    )
    section = make_analysis_section(
        texts=(
            "Harry knew Snape was trying to steal the Stone.",
            "He also saw the Wand and met the Potter boy.",
        )
    )
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-head-noun",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
    results = {
        b1.id: BlockProcessingResult(b1.id, BlockTreatment.TRANSLATE, "Гарри знал про Камень."),
        b2.id: BlockProcessingResult(b2.id, BlockTreatment.TRANSLATE, "Он видел палочку и мальчика."),
    }
    baseline_inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot(entries=())),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results=results,
        bindings={b1.id: None, b2.id: None},
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(
            id="run-1",
            glossary_snapshot=GlossarySnapshot(
                entries=(stone_approved, stone_suggested, person_approved)
            ),
        ),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results=results,
        bindings={b1.id: None, b2.id: None},
    )
    # CorrectionInputs.__post_init__ disables head_noun_alias so existing DB checksums never drift.
    assert inputs.context["run_glossary"]["entries"] == []
    assert inputs.context_sha256 == baseline_inputs.context_sha256
    assert inputs.checksums == baseline_inputs.checksums

    # LLM context (_filtered_chapter_context) uses full run glossary with allow_head_noun_alias=True,
    # pulling approved TERM "Philosopher's Stone" on "the Stone", while excluding suggested "Dark Wand"
    # and ConceptType.PERSON "James Potter" on "the Potter boy".
    filtered_window = _filtered_chapter_context(inputs, (b1.id,))
    assert [e["source_text"] for e in filtered_window["run_glossary"]["entries"]] == [
        "Philosopher's Stone"
    ]
    filtered_full = _filtered_chapter_context(inputs)
    assert [e["source_text"] for e in filtered_full["run_glossary"]["entries"]] == [
        "Philosopher's Stone"
    ]

    # Direct matcher and _filter_llm_run_glossary checks.
    assert (
        matches_glossary_entry_in_text(
            stone_approved, "He guarded the Stone.", set(), allow_head_noun_alias=False
        )
        is False
    )
    assert (
        matches_glossary_entry_in_text(
            stone_approved, "He guarded the Stone.", set(), allow_head_noun_alias=True
        )
        is True
    )
    assert matches_glossary_entry_in_text(stone_approved, "He tripped over the stone.", set()) is False
    assert (
        matches_glossary_entry_in_text(
            person_approved, "He watched the Potter boy.", set(), allow_head_noun_alias=True
        )
        is False
    )
    filtered_hit = _filter_llm_run_glossary(
        filtered_full["run_glossary"], "Snape wants the Stone tonight."
    )
    assert [e["source_text"] for e in filtered_hit["entries"]] == ["Philosopher's Stone"]
    filtered_lower = _filter_llm_run_glossary(
        filtered_full["run_glossary"], "He tripped over the stone on the path."
    )
    assert filtered_lower["entries"] == []


def test_compact_llm_scenes_uses_bisect_left_and_skips_intermediate_scenes():
    from linguary.application.use_cases.correct_chapter import _compact_llm_scenes

    block_ids = [f"blk-{i}" for i in range(1, 21)]
    aliases = {bid: f"b{i}" for i, bid in enumerate(block_ids, start=1)}
    block_order = {bid: i for i, bid in enumerate(block_ids)}
    scenes = [
        {"start_block_id": "blk-1", "end_block_id": "blk-4", "summary": "Scene 1", "location": "A", "participants": []},
        {"start_block_id": "blk-5", "end_block_id": "blk-10", "summary": "Scene 2 middle", "location": "B", "participants": []},
        {"start_block_id": "blk-11", "end_block_id": "blk-15", "summary": "Scene 3 middle", "location": "C", "participants": []},
        {"start_block_id": "blk-16", "end_block_id": "blk-20", "summary": "Scene 4", "location": "D", "participants": []},
    ]
    # Distant candidates at blk-2 and blk-19 (windows blk-1..blk-4 and blk-17..blk-20).
    allowed = {"blk-1", "blk-2", "blk-3", "blk-4", "blk-17", "blk-18", "blk-19", "blk-20"}
    compacted = _compact_llm_scenes(
        scenes,
        aliases,
        allowed_block_ids=allowed,
        allowed_with_aliases=allowed | {aliases[b] for b in allowed},
        block_order=block_order,
    )
    assert [s["summary"] for s in compacted] == ["Scene 1", "Scene 4"]


def test_review_request_compact_payload_full_after_neighbor_translations_and_lightweight_refs():
    from linguary.domain.content_plan import ContentPlan, Scene

    texts = tuple(f"Sentence number {i} in the chapter." for i in range(1, 13))
    section = make_analysis_section(texts=texts)
    doc = make_analysis_document((section,))
    blocks = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        tuple((b.id, BlockTreatment.TRANSLATE) for b in blocks),
    )
    content_plan = ContentPlan(
        version=3,
        profile="content-plan-v3",
        scenes=(
            Scene(
                id="s1",
                order=1,
                start_block_id=blocks[0].id,
                end_block_id=blocks[4].id,
                summary="Opening scene",
                location="Hall",
                participants=("Harry",),
            ),
            Scene(
                id="s2",
                order=2,
                start_block_id=blocks[5].id,
                end_block_id=blocks[8].id,
                summary="Middle scene",
                location="Corridor",
                participants=("Ron",),
            ),
            Scene(
                id="s3",
                order=3,
                start_block_id=blocks[9].id,
                end_block_id=blocks[11].id,
                summary="Distant scene",
                location="Tower",
                participants=("Hermione",),
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-rev-compact",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="Summary.",
        expected_block_ids=tuple(b.id for b in blocks),
        content_plan=content_plan,
    )
    long_filler = " ".join(f"слово{i}" for i in range(1, 30))
    long_before = f"Два десятка {long_filler} конец."
    long_after = f"Две дюжины {long_filler} конец."
    assert len(long_before) > 120 and len(long_after) > 120

    results = {
        b.id: BlockProcessingResult(
            block_id=b.id,
            treatment=BlockTreatment.TRANSLATE,
            translated_text=long_before if i == 2 else f"Перевод блока {i + 1}.",
        )
        for i, b in enumerate(blocks)
    }
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=blocks,
        results=results,
        bindings={b.id: None for b in blocks},
    )
    b3 = blocks[2]
    prop_res = replace(results[b3.id], translated_text=long_after)
    cand_payload = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": doc.id,
                "run_id": "run-1",
                "conditions_id": "cond-1",
                "section_id": section.id,
                "block_id": b3.id,
                "input_sha256": inputs.checksums[b3.id],
                "input_generation": 1,
                "group_id": "g-1",
                "proposal_attempt_id": "a-1",
                "original": {"text": b3.text},
                "current_result": asdict(results[b3.id]),
                "result": asdict(prop_res),
                "proposal": {
                    "issues": [
                        {
                            "field_path": "translated_text",
                            "source_quote": "Sentence number 3",
                            "current_evidence": {
                                "kind": "quote",
                                "field_path": "translated_text",
                                "quote": "Два десятка",
                            },
                            "problem": "Несогласованность с обращением в b11.",
                            "minimal_fix_reason": "Уточнить по контексту b11.",
                        }
                    ]
                },
            }
        )
    )
    cand = CorrectionCandidate(
        candidate_id="cand-compact-1",
        book_id=doc.id,
        run_id="run-1",
        conditions_id="cond-1",
        section_id=section.id,
        block_id=b3.id,
        input_sha256=inputs.checksums[b3.id],
        input_generation=1,
        proposal_sha256=canonical_sha(cand_payload),
        payload=cand_payload,
        group_id="g-1",
        proposal_attempt_id="a-1",
    )
    snapshot = SimpleNamespace(
        prompt="Propose.",
        review_prompt="Review.",
        parameters={"max_attempts": 1, "max_output_tokens": None},
    )
    req = CorrectChapterV2(
        unit_of_work=None, llm_client=None, snapshot=snapshot, validator=None
    )._review_request(
        inputs, SimpleNamespace(book_id=doc.id, id="t-1", scope_id=section.id), (cand,)
    )
    body = json.loads(req.input_text)
    cand_entry, = body["candidates"]

    # No duplicate original or proposed_result.
    assert "original" not in cand_entry
    assert "proposed_result" not in cand_entry

    # changes ALWAYS includes full `after` even for long strings, without duplicating `before`.
    change_entry, = cand_entry["changes"]
    assert change_entry["field_path"] == "translated_text"
    assert change_entry["after"] == long_after
    assert "before" not in change_entry
    assert "[-Два десятка-][+Две дюжины+]" in change_entry["diff"]

    # chapter_blocks includes ±2 window (b1..b5) plus lightweight referenced b11 in order.
    assert [cb["block_id"] for cb in body["chapter_blocks"]] == [
        "b1", "b2", "b3", "b4", "b5", "b11",
    ]
    # neighbor_translations includes ±2 neighbors (b1, b2, b4, b5) + referenced b11, excluding candidate b3.
    assert body["neighbor_translations"] == {
        "b1": "Перевод блока 1.",
        "b2": "Перевод блока 2.",
        "b4": "Перевод блока 4.",
        "b5": "Перевод блока 5.",
        "b11": "Перевод блока 11.",
    }
    # Referenced b11 did NOT pull Distant scene or b11 treatment_plan into chapter_analysis!
    assert [s["summary"] for s in body["chapter_analysis"]["content_plan"]["scenes"]] == [
        "Opening scene"
    ]
    assert [
        item["block_id"] for item in body["chapter_analysis"]["treatment_plan"]["items"]
    ] == ["b1", "b2", "b3", "b4", "b5"]


def test_restrict_proposal_to_issue_fields_prefix_and_dependent_translated_excerpt():
    from linguary.application.correction_dto import (
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
    )
    from linguary.application.llm_dto import GlossaryHintResponse, LanguageNoteResponse
    from linguary.application.use_cases.correct_chapter import _restrict_proposal_to_issue_fields
    from linguary.domain import GlossaryHint, LanguageNote

    previous = BlockProcessingResult(
        block_id="blk-1",
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Он купил два десятка сов и ушёл.",
        glossary_hints=(
            GlossaryHint(original="two dozen", translation="два десятка", note="Старое примечание."),
        ),
        language_notes=(
            LanguageNote(
                id="ln-1",
                block_id="blk-1",
                original_excerpt="two dozen",
                translated_excerpt="два десятка",
                note="Буквально две дюжины.",
            ),
            LanguageNote(
                id="ln-2",
                block_id="blk-1",
                original_excerpt="and left",
                translated_excerpt="и ушёл",
                note="Остаётся прежней.",
            ),
        ),
    )
    issue_text = CorrectionIssue(
        field_path="translated_text",
        source_quote="two dozen",
        current_evidence=CurrentQuoteEvidence(field_path="translated_text", quote="два десятка"),
        problem="Ошибка числа",
        minimal_fix_reason="Исправить число",
    )

    # 1. Allowed translated_text: reverts unauthorized glossary_hints edit/addition and note body edit,
    #    ALLOWS dependent language_notes.0.translated_excerpt update (old gone, new present),
    #    REVERTS language_notes.1.translated_excerpt (old "и ушёл" is still in new translation!).
    proposal = ProposedBlockResponse(
        block_id="blk-1",
        translated_text="Он купил две дюжины сов и ушёл.",
        glossary_hints=(
            GlossaryHintResponse(original="two dozen", translation="две дюжины", note="Несанкц."),
            GlossaryHintResponse(original="owl", translation="сова", note=None),
        ),
        language_notes=(
            LanguageNoteResponse(
                source_block_id="blk-1",
                original_excerpt="two dozen",
                translated_excerpt="две дюжины",
                note="Несанкц. правка текста заметки.",
            ),
            LanguageNoteResponse(
                source_block_id="blk-1",
                original_excerpt="and left",
                translated_excerpt="ушёл",
                note="Остаётся прежней.",
            ),
            LanguageNoteResponse(
                source_block_id="blk-1",
                original_excerpt="extra",
                translated_excerpt=None,
                note="Лишняя добавленная заметка.",
            ),
        ),
        issues=(issue_text,),
    )
    restricted = _restrict_proposal_to_issue_fields(proposal, previous, {"translated_text"})
    assert restricted.translated_text == "Он купил две дюжины сов и ушёл."
    # Unauthorized hint edit and addition reverted.
    assert restricted.glossary_hints == (
        GlossaryHintResponse(original="two dozen", translation="два десятка", note="Старое примечание."),
    )
    # Unauthorized note addition dropped; note 0 dependent translated_excerpt kept, note body reverted;
    # note 1 translated_excerpt reverted because old excerpt "и ушёл" is still in new translation.
    assert len(restricted.language_notes) == 2
    assert restricted.language_notes[0] == LanguageNoteResponse(
        source_block_id="blk-1",
        original_excerpt="two dozen",
        translated_excerpt="две дюжины",
        note="Буквально две дюжины.",
    )
    assert restricted.language_notes[1] == LanguageNoteResponse(
        source_block_id="blk-1",
        original_excerpt="and left",
        translated_excerpt="и ушёл",
        note="Остаётся прежней.",
    )

    # 2. Prefix matching: language_notes[0] allows language_notes.0.note, reverts translated_text & note 1.
    proposal_note0 = ProposedBlockResponse(
        block_id="blk-1",
        translated_text="Несанкционированная правка перевода.",
        glossary_hints=(),  # unauthorized removal of glossary_hints[0]
        language_notes=(
            LanguageNoteResponse(
                source_block_id="blk-1",
                original_excerpt="two dozen",
                translated_excerpt="два десятка",
                note="Обновлённая заметка 0.",
            ),
            LanguageNoteResponse(
                source_block_id="blk-1",
                original_excerpt="and left",
                translated_excerpt="и ушёл",
                note="Несанкц. правка заметки 1.",
            ),
        ),
        issues=(issue_text,),
    )
    restricted_note0 = _restrict_proposal_to_issue_fields(
        proposal_note0, previous, {"language_notes[0]"}
    )
    assert restricted_note0.translated_text == previous.translated_text
    assert len(restricted_note0.glossary_hints) == 1
    assert restricted_note0.language_notes[0].note == "Обновлённая заметка 0."
    assert restricted_note0.language_notes[1].note == "Остаётся прежней."


def test_restrict_proposal_to_issue_fields_supports_zero_based_segment_fallback():
    from linguary.application.correction_dto import (
        CorrectionIssue,
        CurrentQuoteEvidence,
        ProposedBlockResponse,
    )
    from linguary.application.llm_dto import SegmentTranslationResponse
    from linguary.application.use_cases.correct_chapter import _restrict_proposal_to_issue_fields

    issue_seg0 = CorrectionIssue(
        field_path="segments.0.translated_text",
        source_quote="First sentence.",
        current_evidence=CurrentQuoteEvidence(
            field_path="segments.0.translated_text", quote="Старый первый."
        ),
        problem="Неточность",
        minimal_fix_reason="Поправить",
    )

    # Case 1: 1-based segments (1, 2) where issue cites 0-based segments.0.translated_text.
    previous = BlockProcessingResult(
        block_id="blk-multi",
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Старый первый. Старый второй.",
        segment_treatments=(BlockTreatment.TRANSLATE, BlockTreatment.TRANSLATE),
        segment_translations=("Старый первый.", "Старый второй."),
    )
    proposal = ProposedBlockResponse(
        block_id="blk-multi",
        translated_text=None,
        segments=(
            SegmentTranslationResponse(1, "Новый первый."),
            SegmentTranslationResponse(2, "Несанкц. второй."),
        ),
        issues=(issue_seg0,),
    )
    restricted = _restrict_proposal_to_issue_fields(
        proposal, previous, {"segments.0.translated_text"}
    )
    assert restricted.segments == (
        SegmentTranslationResponse(1, "Новый первый."),
        SegmentTranslationResponse(2, "Старый второй."),
    )

    # Case 2: segment 1 is READ_AS_IS (empty), so first translatable segment is index 2;
    # bracket syntax segments[0] maps to min(prev_seg_map) == 2 while keeping segment 3 reverted.
    previous_offset = BlockProcessingResult(
        block_id="blk-multi-offset",
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Второй старый. Третий старый.",
        segment_treatments=(
            BlockTreatment.READ_AS_IS,
            BlockTreatment.TRANSLATE,
            BlockTreatment.TRANSLATE,
        ),
        segment_translations=(None, "Второй старый.", "Третий старый."),
    )
    proposal_offset = ProposedBlockResponse(
        block_id="blk-multi-offset",
        translated_text=None,
        segments=(
            SegmentTranslationResponse(2, "Второй новый."),
            SegmentTranslationResponse(3, "Третий несанкц."),
        ),
        issues=(issue_seg0,),
    )
    restricted_offset = _restrict_proposal_to_issue_fields(
        proposal_offset, previous_offset, {"segments[0]"}
    )
    assert restricted_offset.segments == (
        SegmentTranslationResponse(2, "Второй новый."),
        SegmentTranslationResponse(3, "Третий старый."),
    )


@pytest.mark.asyncio
async def test_review_group_auto_rejects_unsupported_error_with_rejected_check():
    from typing import Any
    from linguary.domain.correction import CorrectionCheck

    section = make_analysis_section(texts=("First unchanged.", "Second unsupported."))
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id,
        ((b1.id, BlockTreatment.TRANSLATE), (b2.id, BlockTreatment.TRANSLATE)),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-auto-rej",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
    )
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
    res1 = BlockProcessingResult(block_id=b1.id, treatment=BlockTreatment.TRANSLATE, translated_text="Первый.")
    res2 = BlockProcessingResult(block_id=b2.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй старый.")
    results = {b1.id: res1, b2.id: res2}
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
    generations = {b1.id: 1, b2.id: 1}
    run = SimpleNamespace(id=run_id, glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=cond_id, payload={"schema_version": 1, "versions": {"validators": 3}})

    def build_inputs():
        return CorrectionInputs(
            document=doc,
            section=section,
            analysis=analysis,
            run=run,
            conditions=conditions,
            snapshot=snapshot,
            blocks=section.blocks,
            results=dict(results),
            bindings=dict(bindings),
            input_generations=dict(generations),
        )

    initial_inputs = build_inputs()
    proposed_res = replace(res2, translated_text="Второй вариант.")
    cand_id = str(uuid4())
    cand_payload = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "book_id": doc.id,
                "run_id": run.id,
                "conditions_id": conditions.id,
                "section_id": section.id,
                "block_id": b2.id,
                "input_sha256": initial_inputs.checksums[b2.id],
                "input_generation": 1,
                "group_id": group_id,
                "proposal_attempt_id": group_id,
                "context_sha256": initial_inputs.context_sha256,
                "source_binding": bindings[b2.id],
                "original": {"text": b2.text},
                "current_result": asdict(res2),
                "result": asdict(proposed_res),
                "proposal": {
                    "block_id": b2.id,
                    "status": "corrected",
                    "translated_text": "Второй вариант.",
                    "glossary_hints": [],
                    "language_notes": [],
                    "issues": [
                        {
                            "field_path": "translated_text",
                            "source_quote": "Second",
                            "current_evidence": {"kind": "quote", "field_path": "translated_text", "quote": "Второй"},
                            "problem": "Неточность",
                            "minimal_fix_reason": "Правка",
                        }
                    ],
                },
                "evidence_valid": True,
            }
        )
    )
    cand2 = CorrectionCandidate(
        candidate_id=cand_id,
        book_id=doc.id,
        run_id=run.id,
        conditions_id=conditions.id,
        section_id=section.id,
        block_id=b2.id,
        input_sha256=initial_inputs.checksums[b2.id],
        input_generation=1,
        proposal_sha256=canonical_sha(cand_payload),
        payload=cand_payload,
        group_id=group_id,
        proposal_attempt_id=group_id,
    )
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
    task_binding = {
        "book_id": doc.id,
        "conditions_id": cond_id,
        "payload_json": {
            "run_id": run.id,
            "section_id": section.id,
            "input_generation": "gen-1",
            "manifest": initial_inputs.manifest,
        },
    }
    group_binding = {
        "book_id": doc.id,
        "conditions_id": cond_id,
        "payload_json": {
            "run_id": run.id,
            "section_id": section.id,
            "manifest": initial_inputs.manifest,
            "block_ids": [b1.id, b2.id],
            "unchanged_block_ids": [b1.id],
            "candidate_ids": [cand2.candidate_id],
        },
    }
    bindings_store: dict[tuple[str, str], dict] = {
        ("task", task.id): task_binding,
        ("correction_group", group_id): group_binding,
    }
    attempts_store: dict[str, Any] = {}
    verdicts_recorded: dict[str, str] = {}
    saved_checks: list[CorrectionCheck] = []
    candidates_store = {cand2.candidate_id: cand2}

    class FakeWork:
        def get_binding(self, kind, entity_id):
            return bindings_store.get((kind, entity_id))

        def bind(self, kind, entity_id, *, book_id, conditions_id, payload=None, **kwargs):
            bindings_store[(kind, entity_id)] = {
                "book_id": book_id,
                "conditions_id": conditions_id,
                "payload_json": payload,
            }

        def get_correction_candidate(self, cid):
            return candidates_store.get(cid)

        def get_attempt(self, aid):
            return attempts_store.get(aid)

        def archive_artifacts(self, items):
            return tuple(str(uuid4()) for _ in items)

        def transition_attempt(self, aid, state, *, expected_state):
            attempts_store[aid].state = state

        def record_correction_verdict(self, candidate_id, *, state, **kwargs):
            verdicts_recorded[candidate_id] = state
            candidates_store[candidate_id] = replace(candidates_store[candidate_id], state=state)

        def replace_correction_checks(self, run_id_arg, section_id_arg, checks):
            saved_checks.extend(checks)

    fake_tx = SimpleNamespace(tasks=SimpleNamespace(get=lambda tid: task), work=FakeWork())
    import linguary.application.use_cases.correct_chapter as module

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(module, "correction_inputs", lambda tx, bid, sid: build_inputs())
    monkeypatch.setattr(module, "task_matches_inputs", lambda *a, **kw: True)
    monkeypatch.setattr(module, "finalize_response", lambda *a, **kw: None)

    class FakeClient:
        async def generate(self, request):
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
                        candidate_id=cand2.candidate_id,
                        proposal_sha256=cand2.proposal_sha256,
                        verdict="needs_human",
                        error_supported=False,
                        evidence_valid=True,
                        minimal=True,
                        no_semantic_loss=True,
                        reason="Ошибка не подтверждена оригиналом.",
                    ),
                )
            )
            return LLMResponse(
                payload=payload, raw_content="{}", provider="test", model="gpt-test", call_context=ctx
            )

    try:
        handler = CorrectChapterV2(
            unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
            llm_client=FakeClient(),
            snapshot=snapshot,
            validator=make_validator(),
        )
        count = await handler._review_group(
            CorrectChapterCommand(doc.id, section.id, task.id),
            (cand2.candidate_id,),
        )
        assert count == 1
        assert verdicts_recorded == {cand2.candidate_id: "auto_rejected"}
        check_by_block = {c.block_id: c for c in saved_checks}
        assert set(check_by_block) == {b1.id, b2.id}
        assert check_by_block[b1.id].basis == "unchanged"
        assert check_by_block[b2.id].basis == "rejected"
        assert check_by_block[b2.id].candidate_id == cand2.candidate_id
    finally:
        monkeypatch.undo()


def test_validate_response_forwards_covering_glossary_suppressing_subterm_warning() -> None:
    """WP3+WP5 wiring: `_validate_response` passes `covering_glossary` so a longer suggested term covers a shorter mandatory one."""
    from linguary.application.correction_dto import ChapterCorrectionResponse, CorrectedBlockResponse
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    section = make_analysis_section(texts=("Hagrid is the Keeper of the Keys at Hogwarts.",))
    doc = make_analysis_document((section,))
    (b1,) = section.blocks
    plan = TreatmentPlan.of_treatments(section.id, ((b1.id, BlockTreatment.TRANSLATE),))
    analysis = ChapterAnalysis.create(
        id="analysis-cov",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id,),
    )
    prev = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Хагрид — хранитель ключей в Хогвартсе.",
    )
    keeper = GlossarySnapshotEntry(
        source_text="Keeper",
        translation="Вратарь",
        type=ConceptType.TERM,
        status=TermStatus.APPROVED,
    )
    keeper_of_keys = GlossarySnapshotEntry(
        source_text="Keeper of the Keys",
        translation="Хранитель ключей",
        type=ConceptType.TERM,
        status=TermStatus.SUGGESTED,
    )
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
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(
            id="run-cov",
            glossary_snapshot=GlossarySnapshot(entries=(keeper, keeper_of_keys)),
        ),
        conditions=SimpleNamespace(
            id="cond-cov",
            payload={"schema_version": 1, "versions": {"validators": 3}, "reader_level": "a2"},
        ),
        snapshot=snapshot,
        blocks=section.blocks,
        results={b1.id: prev},
        bindings={b1.id: None},
    )
    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(None)),
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    response = ChapterCorrectionResponse(
        blocks=(
            CorrectedBlockResponse(
                block_id=b1.id,
                translated_text="Хагрид — хранитель ключей в Хогвартсе.",
                glossary_hints=(),
                language_notes=(),
            ),
        )
    )
    fake_tx = SimpleNamespace(
        work=SimpleNamespace(list_correction_candidates=lambda *a, **kw: ()),
    )
    candidates = handler._candidates(fake_tx, inputs, response, allocate_from_db=False)
    assert len(candidates) == 1
    assert candidates[0].warnings == ()


@pytest.mark.asyncio
async def test_review_group_respects_custom_max_request_bytes(monkeypatch):
    """_review_group passes self._max_request_bytes (not hardcoded constant) into _chunk_correction_blocks."""
    import linguary.application.use_cases.correct_chapter as mod

    section = make_analysis_section(
        texts=("First sentence " * 10, "Second sentence " * 10, "Third sentence " * 10),
    )
    doc = make_analysis_document((section,))
    blocks = section.blocks
    plan = TreatmentPlan.of_treatments(
        section.id, tuple((b.id, BlockTreatment.TRANSLATE) for b in blocks)
    )
    analysis = ChapterAnalysis.create(
        id="an-bytes",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=tuple(b.id for b in blocks),
    )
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
    run = SimpleNamespace(id="run-bytes", glossary_snapshot=GlossarySnapshot())
    conditions = SimpleNamespace(id=str(uuid4()), payload={"schema_version": 1, "versions": {"validators": 3}})
    results = {
        b.id: BlockProcessingResult(block_id=b.id, treatment=BlockTreatment.TRANSLATE, translated_text="Перевод " * 10)
        for b in blocks
    }
    bindings = {
        b.id: {
            "book_id": doc.id,
            "conditions_id": conditions.id,
            "attempt_id": str(uuid4()),
            "artifact_revision_id": str(uuid4()),
        }
        for b in blocks
    }
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=run,
        conditions=conditions,
        snapshot=snapshot,
        blocks=blocks,
        results=results,
        bindings=bindings,
        input_generations={b.id: 1 for b in blocks},
    )
    gid = str(uuid4())
    cands = {}
    for b in blocks:
        old_res = results[b.id]
        new_res = replace(old_res, translated_text="Новый перевод " * 10)
        payload = json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "book_id": doc.id,
                    "run_id": run.id,
                    "conditions_id": conditions.id,
                    "section_id": section.id,
                    "block_id": b.id,
                    "input_sha256": inputs.checksums[b.id],
                    "input_generation": 1,
                    "group_id": gid,
                    "proposal_attempt_id": gid,
                    "context_sha256": inputs.context_sha256,
                    "source_binding": bindings[b.id],
                    "original": {"text": b.text},
                    "current_result": asdict(old_res),
                    "result": asdict(new_res),
                    "proposal": {"block_id": b.id, "status": "proposed", "issues": []},
                    "evidence_valid": True,
                }
            )
        )
        cid = str(uuid4())
        cands[cid] = CorrectionCandidate(
            cid, doc.id, run.id, conditions.id, section.id, b.id,
            inputs.checksums[b.id], 1, canonical_sha(payload), payload, gid, gid,
        )

    observed_max_bytes: list[int | None] = []
    real_chunker = mod._chunk_correction_blocks

    def _spy_chunker(*args, **kwargs):
        observed_max_bytes.append(kwargs.get("max_request_bytes"))
        return real_chunker(*args, **kwargs)

    monkeypatch.setattr(mod, "_chunk_correction_blocks", _spy_chunker)

    task = SimpleNamespace(
        id="task-bytes",
        book_id=doc.id,
        scope_id=section.id,
        task_type=TaskType.CHAPTER_CORRECTION,
        status=TaskStatus.RUNNING,
        attempts=1,
        operation_id="op-bytes",
    )
    fake_tx = SimpleNamespace(
        work=SimpleNamespace(
            get_correction_candidate=lambda cid: cands.get(cid),
            bind=lambda *a, **kw: None,
        )
    )
    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(fake_tx)),
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=make_validator(),
        max_request_bytes=25_000,
    )
    monkeypatch.setattr(handler, "_load", lambda tx, cmd, **kw: (inputs, task, {"input_generation": "g1"}))

    async def _stop_after_chunk(_req):
        raise RuntimeError("stop-here")

    handler.client = SimpleNamespace(generate=_stop_after_chunk)
    with pytest.raises(RuntimeError, match="stop-here"):
        await handler._review_group(
            CorrectChapterCommand(doc.id, section.id, task.id),
            tuple(cands.keys()),
        )
    assert observed_max_bytes
    assert all(val == 25_000 for val in observed_max_bytes)


def test_owned_response_keeps_exact_receipt_check_and_relaxes_only_current_manifest_on_watched_blocks(
    monkeypatch,
):
    from linguary.application.recovery import RecoveryError
    from linguary.domain.llm_log import CallContext
    from linguary.domain.recovery import CallAttempt

    section = make_analysis_section(texts=("Alpha.", "Beta.", "Gamma."))
    doc = make_analysis_document((section,))
    b1, b2, b3 = section.blocks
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
    expected = {
        "checksums": {b1.id: "h1", b2.id: "h2", b3.id: "h3"},
        "bindings": {b1.id: {"v": 1}, b2.id: {"v": 1}, b3.id: {"v": 1}},
        "input_generations": {b1.id: 1, b2.id: 1, b3.id: 1},
    }
    changed_b3 = {
        "checksums": {b1.id: "h1", b2.id: "h2", b3.id: "h3-new"},
        "bindings": {b1.id: {"v": 1}, b2.id: {"v": 1}, b3.id: {"v": 2}},
        "input_generations": {b1.id: 1, b2.id: 1, b3.id: 1},
    }
    cond_id = str(uuid4())
    att_id = str(uuid4())
    task = SimpleNamespace(id="t1", attempts=1, operation_id="op1")
    ctx = CallContext(
        conditions_id=cond_id,
        stage="chapter_correction_review",
        scope_id=section.id,
        ordered_block_ids=(b1.id,),
        attempt_id=att_id,
        generation=1,
        assigned_model="gpt-test",
        prompt_hash="a" * 64,
        run_id="r1",
        task_id="t1",
        policy_version=snapshot.policy_version,
    )
    attempt = CallAttempt(
        id=att_id,
        book_id=doc.id,
        state="validated",
        conditions_id=cond_id,
        run_id="r1",
        task_id="t1",
        context={**ctx.to_dict(), "task_attempt": 1, "operation_id": "op1"},
    )
    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(transaction=lambda: nullcontext(None)),
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    cmd = CorrectChapterCommand(doc.id, section.id, task.id)

    current_state = SimpleNamespace(
        manifest=changed_b3,
        context_sha256="ctx-sha",
        run=SimpleNamespace(id="r1"),
        conditions=SimpleNamespace(id=cond_id),
    )
    monkeypatch.setattr(handler, "_load", lambda tx, c, **kw: (current_state, task, {}))

    # 1. Receipt manifest mismatch MUST still raise RecoveryError even with watched_block_ids!
    tx_bad_receipt = SimpleNamespace(
        work=SimpleNamespace(
            get_attempt=lambda _id: attempt,
            get_binding=lambda _k, _id: {"payload_json": {"manifest": changed_b3}},
        )
    )
    with pytest.raises(RecoveryError, match="interrupted"):
        handler._owned_response(
            tx_bad_receipt,
            cmd,
            task,
            expected,
            ctx,
            kind="correction_review_request",
            watched_block_ids=frozenset({b1.id}),
            expected_context_sha256="ctx-sha",
        )

    # 2. Valid receipt + b3 changed outside watched_block_ids={b1} -> succeeds
    tx_good_receipt = SimpleNamespace(
        work=SimpleNamespace(
            get_attempt=lambda _id: attempt,
            get_binding=lambda _k, _id: {"payload_json": {"manifest": expected}},
        )
    )
    cur, att = handler._owned_response(
        tx_good_receipt,
        cmd,
        task,
        expected,
        ctx,
        kind="correction_review_request",
        watched_block_ids=frozenset({b1.id, b2.id}),
        expected_context_sha256="ctx-sha",
    )
    assert cur is current_state and att is attempt

    # 3. Valid receipt + b3 IS in watched_block_ids -> raises RecoveryError
    with pytest.raises(RecoveryError, match="interrupted"):
        handler._owned_response(
            tx_good_receipt,
            cmd,
            task,
            expected,
            ctx,
            kind="correction_review_request",
            watched_block_ids=frozenset({b1.id, b3.id}),
            expected_context_sha256="ctx-sha",
        )


def test_correct_chapter_v2_call_assigns_effective_review_model_for_review_stage() -> None:
    """WS-2.4: CorrectChapterV2._call uses snapshot.effective_review_model for CHAPTER_CORRECTION_REVIEW."""
    from linguary.application.ports.llm import LLMRequest
    from linguary.domain import LLMCallStage

    section = make_analysis_section(texts=("Block one.",))
    doc = make_analysis_document((section,))
    b1 = section.blocks[0]
    snapshot = CorrectionSnapshotV2(
        model="gpt-corr",
        review_model="gpt-review",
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
    handler = CorrectChapterV2(
        unit_of_work=SimpleNamespace(),
        llm_client=SimpleNamespace(),
        snapshot=snapshot,
        validator=make_validator(),
    )
    bound: list[tuple[str, str]] = []
    tx = SimpleNamespace(work=SimpleNamespace(bind=lambda kind, aid, **kw: bound.append((kind, aid))))
    cond_id, run_id, task_id = str(uuid4()), str(uuid4()), str(uuid4())
    inputs = SimpleNamespace(
        conditions=SimpleNamespace(id=cond_id),
        section=section,
        run=SimpleNamespace(id=run_id),
        manifest="manifest-1",
    )
    task = SimpleNamespace(id=task_id, book_id=doc.id, attempts=1)
    payload = {"input_generation": 1}

    propose_req = LLMRequest.for_chapter_correction(
        instructions=snapshot.prompt,
        input_text="{}",
        ordered_block_ids=(b1.id,),
        contract_version=2,
    ).with_logging(book_id=doc.id, stage=LLMCallStage.CHAPTER_CORRECTION, task_id=task.id, scope_id=section.id, run_id=run_id)
    _, propose_ctx = handler._call(tx, inputs, task, payload, propose_req, 1, kind="correction_request")
    assert propose_ctx.assigned_model == "gpt-corr"

    review_req = LLMRequest.for_chapter_correction_review(
        instructions=snapshot.review_prompt,
        input_text="{}",
        ordered_block_ids=(b1.id,),
        candidate_refs=(("c1", "a" * 64),),
    ).with_logging(book_id=doc.id, stage=LLMCallStage.CHAPTER_CORRECTION_REVIEW, task_id=task.id, scope_id=section.id, run_id=run_id)
    _, review_ctx = handler._call(tx, inputs, task, payload, review_req, 1, kind="correction_review_request")
    assert review_ctx.assigned_model == "gpt-review"
    assert len(bound) == 2


@pytest.mark.parametrize("has_v3_plan", [True, False], ids=["v3_content_plan", "legacy_no_content_plan"])
def test_correct_chapter_candidates_rejects_ungrounded_glossary_hint_on_both_branches(
    has_v3_plan: bool,
) -> None:
    """MR P1: both `has_v3_content_plan` and `not has_v3_content_plan` branches enforce `check_glossary_hints=True`."""
    from linguary.application.correction_dto import (
        CORRECTION_VERSIONS,
        ChapterCorrectionResponse,
        ChapterCorrectionV2Response,
        CorrectedBlockResponse,
        CorrectionIssue,
        CorrectionSnapshot,
        CurrentAbsenceEvidence,
        ProposedBlockResponse,
        UnchangedBlockResponse,
    )
    from linguary.application.llm_dto import GlossaryHintResponse
    from linguary.application.retry_policy import ResultValidationError
    from linguary.application.use_cases.correct_chapter import CorrectChapter
    from linguary.domain import GlossaryHint
    from linguary.domain.content_plan import ContentEvidence, ContentPlan

    section = make_analysis_section(
        texts=(
            "He was knitting a bright yellow circus tent.",
            "He muttered as he counted stitches.",
        ),
    )
    doc = make_analysis_document((section,))
    b1, b2 = section.blocks
    tplan = TreatmentPlan.of_treatments(
        section.id,
        (
            (b1.id, BlockTreatment.TRANSLATE),
            (b2.id, BlockTreatment.GLOSSARY_ONLY),
        ),
    )
    content_plan = (
        ContentPlan(version=3, profile="content-plan-v3", difficulties=())
        if has_v3_plan
        else None
    )
    analysis = ChapterAnalysis.create(
        id="an-p1",
        section_id=section.id,
        treatment_plan=tplan,
        translation_instructions="",
        chapter_summary="",
        expected_block_ids=(b1.id, b2.id),
        content_plan=content_plan,
    )
    ev = ContentEvidence(plan_sha256=content_plan.sha256, version=3) if content_plan else ()
    prev1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Он вязал жёлтый шатёр.",
        content_evidence=ev,
    )
    # Pre-existing unchanged sibling block may carry a legacy hint without breaking corrections of other blocks.
    prev2 = BlockProcessingResult(
        block_id=b2.id,
        treatment=BlockTreatment.GLOSSARY_ONLY,
        glossary_hints=(GlossaryHint("stitches", "петли"),),
        content_evidence=ev,
    )
    snapshot = CorrectionSnapshot(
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
        prompt="Correct.",
        versions=CORRECTION_VERSIONS,
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id=str(uuid4()), glossary_snapshot=GlossarySnapshot()),
        conditions=SimpleNamespace(id=str(uuid4()), payload={"schema_version": 1, "versions": {"validators": 3}}),
        snapshot=snapshot,
        blocks=section.blocks,
        results={b1.id: prev1, b2.id: prev2},
        bindings={b1.id: None, b2.id: None},
    )
    handler = CorrectChapter(
        unit_of_work=None,
        llm_client=None,
        snapshot=snapshot,
        validator=make_validator(),
    )

    # 1. Corrected block b1 introduces phantom hint `stitches` -> rejected with local `hint_source_missing`.
    bad_response = ChapterCorrectionResponse(
        blocks=(
            CorrectedBlockResponse(
                block_id=b1.id,
                translated_text="Он вязал ярко-жёлтый цирковой шатёр.",
                glossary_hints=(
                    GlossaryHintResponse(
                        original="stitches",
                        translation="петли",
                        note="Петли при вязании.",
                    ),
                ),
                language_notes=(),
            ),
            UnchangedBlockResponse(block_id=b2.id),
        )
    )
    with pytest.raises(ResultValidationError) as exc_info:
        handler._candidates(SimpleNamespace(), inputs, bad_response, allocate_from_db=False)
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.rule_code == "hint_source_missing"
    assert exc_info.value.violation.scope == "local"
    assert exc_info.value.violation.block_ids == (b1.id,)

    # 2. v2 ProposedBlockResponse introducing phantom hint `stitches` -> rejected too!
    bad_v2_response = ChapterCorrectionV2Response(
        blocks=(
            ProposedBlockResponse(
                block_id=b1.id,
                translated_text="Он вязал ярко-жёлтый цирковой шатёр.",
                glossary_hints=(
                    GlossaryHintResponse(
                        original="stitches",
                        translation="петли",
                        note="Петли при вязании.",
                    ),
                ),
                language_notes=(),
                issues=(
                    CorrectionIssue(
                        field_path="glossary_hints",
                        source_quote="knitting",
                        current_evidence=CurrentAbsenceEvidence(
                            field_path="glossary_hints",
                            observed="empty_list",
                            missing_meaning="подсказка к вязанию",
                        ),
                        problem="Неточность",
                        minimal_fix_reason="Уточнить подсказку",
                    ),
                ),
            ),
            UnchangedBlockResponse(block_id=b2.id),
        )
    )
    with pytest.raises(ResultValidationError) as v2_exc:
        handler._candidates(SimpleNamespace(), inputs, bad_v2_response, allocate_from_db=False)
    assert v2_exc.value.violation is not None
    assert v2_exc.value.violation.rule_code == "hint_source_missing"
    assert v2_exc.value.violation.scope == "local"
    assert v2_exc.value.violation.block_ids == (b1.id,)

    # 3. Corrected block b2 with stem-grounded hint `stitch` on `counted stitches` -> passes!
    good_response = ChapterCorrectionResponse(
        blocks=(
            UnchangedBlockResponse(block_id=b1.id),
            CorrectedBlockResponse(
                block_id=b2.id,
                translated_text=None,
                glossary_hints=(
                    GlossaryHintResponse(original="stitch", translation="петля"),
                ),
                language_notes=(),
            ),
        )
    )
    corrected = handler._candidates(SimpleNamespace(), inputs, good_response, allocate_from_db=False)
    assert [h.original for h in corrected[1].glossary_hints] == ["stitch"]

    # 4. Pre-existing unchanged sibling block from an old DB with a legacy phantom hint
    #    must not block correcting a different block in the same batch.
    legacy_prev2 = replace(prev2, glossary_hints=(GlossaryHint("cauldron", "котёл"),))
    legacy_inputs = replace(inputs, results={b1.id: prev1, b2.id: legacy_prev2})
    sibling_fix = ChapterCorrectionResponse(
        blocks=(
            CorrectedBlockResponse(
                block_id=b1.id,
                translated_text="Он вязал ярко-жёлтый цирковой шатёр.",
                glossary_hints=(
                    GlossaryHintResponse(
                        original="knitting",
                        translation="вязание",
                        note="Процесс вязания спицами.",
                    ),
                ),
                language_notes=(),
            ),
            UnchangedBlockResponse(block_id=b2.id),
        )
    )
    kept = handler._candidates(SimpleNamespace(), legacy_inputs, sibling_fix, allocate_from_db=False)
    assert [h.original for h in kept[0].glossary_hints] == ["knitting"]
    assert kept[1] == legacy_prev2


def test_mr_q2_filtered_context_reconciles_glossary_notes_without_shifting_context_sha256():
    """MR Q2: correction LLM context applies note_respecting_glossary symmetrically with translation."""
    from linguary.application.use_cases.correct_chapter import _filtered_chapter_context
    from linguary.domain import ConceptType, GlossaryCandidate, GlossarySnapshotEntry, TermStatus

    section = make_analysis_section(
        texts=("Harry met Madam Malkin and Mr Ollivander near the marsh gate at Duskmere.",)
    )
    doc = make_analysis_document((section,))
    (b1,) = section.blocks
    plan = TreatmentPlan.of_treatments(section.id, ((b1.id, BlockTreatment.TRANSLATE),))
    analysis = ChapterAnalysis.create(
        id="analysis-note-sym",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="Summary.",
        expected_block_ids=(b1.id,),
        glossary_candidates=(
            GlossaryCandidate.create(
                id="cand-dusk",
                analysis_id="analysis-note-sym",
                source_text="Duskmere",
                type=ConceptType.PLACE,
                suggested_translation="Даскмир",
                confidence=0.9,
                model_flagged_review=False,
                confidence_threshold=0.5,
            ),
        ),
    )
    harry = GlossarySnapshotEntry(
        source_text="Harry Potter",
        translation="Гарри Поттер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Мужской род. С близкими и старшими — на «ты».",
    )
    malkin = GlossarySnapshotEntry(
        source_text="Madam Malkin",
        translation="мадам Малкин",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Женский род. К Гарри обращается на «ты», Гарри к ней — на «вы».",
    )
    ollivander = GlossarySnapshotEntry(
        source_text="Mr Ollivander",
        translation="мистер Олливандер",
        type=ConceptType.PERSON,
        status=TermStatus.APPROVED,
        note="Владелец лавки Олливандерс; титул «мистер» пишется со строчной.",
    )
    ollivanders_place = GlossarySnapshotEntry(
        source_text="Ollivanders",
        translation="Олливандерс",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    duskmere = GlossarySnapshotEntry(
        source_text="Duskmere",
        translation="Даскмер",
        type=ConceptType.PLACE,
        status=TermStatus.APPROVED,
    )
    marsh_gate = GlossarySnapshotEntry(
        source_text="marsh gate",
        translation="болотные ворота",
        type=ConceptType.FICTIONAL_CONCEPT,
        status=TermStatus.APPROVED,
        note="Пост стража у въезда в Даскмир; держать единый вариант.",
    )
    glossary = GlossarySnapshot(
        entries=(harry, malkin, ollivander, ollivanders_place, duskmere, marsh_gate)
    )
    res1 = BlockProcessingResult(
        block_id=b1.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="Гарри встретил мадам Малкин и мистера Олливандера у болотных ворот Даскмера.",
    )
    inputs = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=glossary),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results={b1.id: res1},
        bindings={b1.id: None},
    )
    # Persisted CorrectionInputs.context stays untouched (zero context_sha256 drift).
    raw_by_source = {e["source_text"]: e["note"] for e in inputs.context["run_glossary"]["entries"]}
    assert "Даскмир" in raw_by_source["marsh gate"]

    filtered = _filtered_chapter_context(inputs, (b1.id,))
    by_source = {e["source_text"]: e.get("note") for e in filtered["run_glossary"]["entries"]}
    assert by_source["Madam Malkin"] == malkin.note
    assert by_source["Mr Ollivander"] == ollivander.note
    assert "Даскмир" not in (by_source["marsh gate"] or "")
    assert by_source["marsh gate"] == "держать единый вариант."


def test_mr_q2_propose_input_propagates_segmented_dialogue_seam_warning_to_validator_warnings():
    """MR Q2: glued narration on contiguous TRANSLATE segments flows into v2 validator_warnings."""
    from linguary.application.use_cases.correct_chapter import _build_propose_input_text
    from linguary.domain import BlockSegment, TreatmentPlanItem

    parts = (
        "‘Nah – can’t spell it.",
        " All right – Voldemort.’",
        " Hagrid shuddered.",
        " ‘Don’ make me say it again.’",
    )
    text = "".join(parts)
    offset = 0
    spans = []
    for idx, part in enumerate(parts):
        spans.append(BlockSegment(offset, offset + len(part), idx))
        offset += len(part)

    section = make_analysis_section(texts=(text,))
    seg_block = replace(section.blocks[0], segments=tuple(spans))
    section = replace(section, blocks=(seg_block,))
    doc = make_analysis_document((section,))
    modes = (BlockTreatment.TRANSLATE,) * 4
    plan = TreatmentPlan(
        section_id=section.id,
        items=(
            TreatmentPlanItem(
                block_id=seg_block.id,
                treatment=BlockTreatment.TRANSLATE,
                segment_treatments=modes,
                sentence_indexes=(0, 1, 2, 3),
            ),
        ),
    )
    analysis = ChapterAnalysis.create(
        id="analysis-seam",
        section_id=section.id,
        treatment_plan=plan,
        translation_instructions="",
        chapter_summary="Summary.",
        expected_block_ids=(seg_block.id,),
    )
    glued_result = BlockProcessingResult(
        block_id=seg_block.id,
        treatment=BlockTreatment.TRANSLATE,
        translated_text="— Не-а. Ладно — <i>Волдеморт</i>. Хагрид вздрогнул. — Не заставляй…",
        segment_treatments=modes,
        segment_translations=(
            "— Не-а.",
            "Ладно — <i>Волдеморт</i>.",
            "Хагрид вздрогнул.",
            "— Не заставляй…",
        ),
        warnings=(),
    )
    inputs_glued = CorrectionInputs(
        document=doc,
        section=section,
        analysis=analysis,
        run=SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot(entries=())),
        conditions=SimpleNamespace(payload={"schema_version": 1}),
        snapshot=SimpleNamespace(to_payload=lambda: {"model": "correction"}),
        blocks=section.blocks,
        results={seg_block.id: glued_result},
        bindings={seg_block.id: None},
    )
    propose_glued = json.loads(
        _build_propose_input_text(inputs_glued, (seg_block.id,), is_v2=True)
    )
    block_entry = propose_glued["blocks"][0]
    assert block_entry["block_id"] == "b1"
    assert "validator_warnings" in block_entry
    assert any(
        "b1" in msg and "слиплось" in msg and seg_block.id not in msg
        for msg in block_entry["validator_warnings"]
    )

    # Valid inline dashed narration produces NO validator_warnings.
    fixed_result = replace(
        glued_result,
        translated_text="— Не-а. Ладно — <i>Волдеморт</i>. — Хагрид вздрогнул. — Не заставляй…",
        segment_translations=(
            "— Не-а.",
            "Ладно — <i>Волдеморт</i>.",
            "— Хагрид вздрогнул.",
            "— Не заставляй…",
        ),
    )
    inputs_fixed = replace(inputs_glued, results={seg_block.id: fixed_result})
    propose_fixed = json.loads(
        _build_propose_input_text(inputs_fixed, (seg_block.id,), is_v2=True)
    )
    assert "validator_warnings" not in propose_fixed["blocks"][0]


def test_mr_q2_correction_inputs_and_propose_review_prior_address_rules() -> None:
    """MR Q2: zero checksum drift without rules, `with_updated_state` preserves rules, Propose/Review place rules above analysis and suppress conflicts."""
    from linguary.application.correction import book_translation_rules_for_section
    from linguary.application.use_cases.correct_chapter import (
        _build_propose_input_text,
        _build_review_input_text,
        _filtered_chapter_context,
    )

    sec4 = make_analysis_section(section_id="sec-4", title="Chapter 4", order=0, texts=("Harry asked Hagrid.",))
    sec5 = make_analysis_section(section_id="sec-5", title="Chapter 5", order=1, texts=("Harry spoke to Hagrid.",))
    doc = make_analysis_document((sec4, sec5))
    (b4,) = sec4.ordered_blocks
    (b5,) = sec5.ordered_blocks
    an4 = ChapterAnalysis.create(
        id="an-4",
        section_id=sec4.id,
        treatment_plan=TreatmentPlan.of_treatments(sec4.id, ((b4.id, BlockTreatment.TRANSLATE),)),
        translation_instructions="- Гарри → Хагрид: на «вы».\n- Хагрид → Гарри: на «ты».",
        chapter_summary="Summary 4.",
        expected_block_ids=(b4.id,),
    )
    an5 = ChapterAnalysis.create(
        id="an-5",
        section_id=sec5.id,
        treatment_plan=TreatmentPlan.of_treatments(sec5.id, ((b5.id, BlockTreatment.TRANSLATE),)),
        translation_instructions="- Сохранять живой тон.\n- Гарри → Хагрид: на «ты».",
        chapter_summary="Summary 5.",
        expected_block_ids=(b5.id,),
    )
    run = SimpleNamespace(id="run-1", glossary_snapshot=GlossarySnapshot(entries=()))
    conditions = SimpleNamespace(id="cond-1", payload={"schema_version": 1})
    snapshot = SimpleNamespace(to_payload=lambda: {"model": "correction"})
    res4 = BlockProcessingResult(block_id=b4.id, treatment=BlockTreatment.TRANSLATE, translated_text="Гарри спросил.")
    res5 = BlockProcessingResult(block_id=b5.id, treatment=BlockTreatment.TRANSLATE, translated_text="Гарри сказал.")

    # Chapter 4 has no prior chapters -> empty rules, key omitted from context (zero checksum drift).
    rules_ch4 = book_translation_rules_for_section(doc, sec4, run, (an4, an5))  # type: ignore[arg-type]
    assert rules_ch4 == ()
    inputs4_default = CorrectionInputs(
        doc, sec4, an4, run, conditions, snapshot, sec4.ordered_blocks, {b4.id: res4}, {b4.id: None}  # type: ignore[arg-type]
    )
    inputs4_empty = CorrectionInputs(
        doc, sec4, an4, run, conditions, snapshot, sec4.ordered_blocks, {b4.id: res4}, {b4.id: None},  # type: ignore[arg-type]
        book_translation_rules=rules_ch4,
    )
    assert "book_translation_rules" not in inputs4_empty.context
    assert inputs4_empty.context_sha256 == inputs4_default.context_sha256
    assert inputs4_empty.checksums == inputs4_default.checksums

    # Chapter 5 inherits Ch. 4 rules; raw persisted chapter_analysis stays untouched; with_updated_state keeps rules.
    rules_ch5 = book_translation_rules_for_section(doc, sec5, run, (an4, an5))  # type: ignore[arg-type]
    assert rules_ch5 == ("Гарри → Хагрид: на «вы»", "Хагрид → Гарри: на «ты»")
    inputs5 = CorrectionInputs(
        doc, sec5, an5, run, conditions, snapshot, sec5.ordered_blocks, {b5.id: res5}, {b5.id: None},  # type: ignore[arg-type]
        book_translation_rules=rules_ch5,
    )
    assert inputs5.context["book_translation_rules"] == list(rules_ch5)
    assert "Гарри → Хагрид: на «ты»." in inputs5.context["chapter_analysis"]["translation_instructions"]
    updated5 = inputs5.with_updated_state(
        updated_results=(replace(res5, translated_text="Гарри ответил."),),
    )
    assert updated5.book_translation_rules == rules_ch5
    assert updated5.context_sha256 == inputs5.context_sha256
    assert updated5.context["book_translation_rules"] == list(rules_ch5)

    # LLM context filters Ch. 5 conflict even with empty mandatory_glossary, and places rules before chapter_analysis.
    filtered = _filtered_chapter_context(inputs5, (b5.id,))
    assert filtered["book_translation_rules"] == list(rules_ch5)
    assert filtered["chapter_analysis"]["translation_instructions"] == "- Сохранять живой тон."

    propose_raw = _build_propose_input_text(inputs5, (b5.id,), is_v2=True)
    assert propose_raw.index('"book_translation_rules"') < propose_raw.index('"chapter_analysis"')
    assert json.loads(propose_raw)["chapter_analysis"]["translation_instructions"] == "- Сохранять живой тон."

    cand = SimpleNamespace(
        block_id=b5.id,
        payload={
            "current_result": asdict(res5),
            "result": asdict(replace(res5, translated_text="Гарри обратился к Хагриду.")),
            "proposal": {"issues": [{"kind": "register", "message": "ты/вы"}]},
        },
    )
    review_raw = _build_review_input_text(inputs5, (cand,))
    assert review_raw.index('"book_translation_rules"') < review_raw.index('"chapter_analysis"')
    assert json.loads(review_raw)["book_translation_rules"] == list(rules_ch5)
    assert json.loads(review_raw)["chapter_analysis"]["translation_instructions"] == "- Сохранять живой тон."










def test_old_pending_candidate_survives_corrected_address_and_lexical_context():
    from linguary.application.chapter_instructions import prior_book_address_rules
    from linguary.application.correction import (
        book_lexical_rules_for_section,
        book_translation_rules_for_section,
        candidate_is_current,
    )
    from linguary.application.use_cases.correct_chapter import _filtered_chapter_context

    first = make_analysis_section(section_id="s1", texts=("First",))
    second = make_analysis_section(section_id="s2", order=1, texts=("Second",))
    document = make_analysis_document((first, second))
    run = SimpleNamespace(id="run", glossary_snapshot=GlossarySnapshot(entries=()))
    prior = SimpleNamespace(
        section_id=first.id,
        translation_instructions="Новые пары «ты/вы»: к Анне на «вы». «vault» — «сейф».",
    )
    analyses = {first.id: prior}
    block, = second.blocks
    rules = book_translation_rules_for_section(document, second, run, analyses)
    assert rules == ("Новые → Анне: на «вы»",)
    inputs = CorrectionInputs(
        document, second, None, run, SimpleNamespace(id="conditions"), SimpleNamespace(),
        second.blocks, {block.id: BlockProcessingResult(
            block_id=block.id, treatment=BlockTreatment.TRANSLATE, translated_text="Второй",
        )}, {block.id: None}, book_translation_rules=rules,
        prompt_address_rules=prior_book_address_rules((prior,)),
        book_lexical_rules=book_lexical_rules_for_section(document, second, run, analyses),
    )
    # Persisted by schema v1 before address extraction changed.
    candidate = SimpleNamespace(
        state="awaiting_human", book_id=document.id, section_id=second.id, block_id=block.id,
        run_id="run", conditions_id="conditions", input_generation=None,
        input_sha256="0469541d4108808e760afd77ead2aca3ffb1b9bfb592355fdbe30e2a99516d17",
        payload={"context_sha256": "3259ff110326ba0c8adf340d0903ec9a2659d6fa786ba48777fc07e77f97d9d5",
                 "source_binding": None},
    )
    assert candidate_is_current(None, inputs, candidate)
    request = _filtered_chapter_context(inputs, (block.id,))
    assert "book_translation_rules" not in request
    assert request["book_lexical_rules"] == ["«vault» — «сейф»"]


def test_suggested_short_term_in_correction_instructions():
    from linguary.application.use_cases.correct_chapter import _llm_chapter_analysis
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    entry = GlossarySnapshotEntry(
        source_text="house points", translation="очки", type=ConceptType.TERM,
        status=TermStatus.SUGGESTED, note="краткое «points» переводить как «очки»",
    )
    analysis = {"translation_instructions": "«points» — «баллы»; сохраняй темп."}
    result = _llm_chapter_analysis(analysis, {}, suggested_terms=(entry,))
    assert result["translation_instructions"] == "сохраняй темп."
    approved = replace(entry, source_text="points", translation="баллы", status=TermStatus.APPROVED, note="")
    result = _llm_chapter_analysis(analysis, {}, suggested_terms=(entry,), mandatory_glossary=(approved,))
    assert result["translation_instructions"].split() == analysis["translation_instructions"].split()


def test_correction_window_preserves_explicit_short_term_note():
    from linguary.application.use_cases.correct_chapter import _filtered_chapter_context
    from linguary.domain import ConceptType, GlossarySnapshotEntry, TermStatus

    section = make_analysis_section(texts=("Two marks.",))
    block, = section.blocks
    entry = GlossarySnapshotEntry(
        source_text="house points", translation="очки", type=ConceptType.TERM,
        status=TermStatus.SUGGESTED, note="краткое «marks» переводить как «очки»",
    )
    analysis = ChapterAnalysis.create(
        id="a", section_id=section.id,
        treatment_plan=TreatmentPlan.of_treatments(section.id, ((block.id, BlockTreatment.TRANSLATE),)),
        expected_block_ids=(block.id,), translation_instructions="«marks» — «баллы»; сохраняй темп.",
        chapter_summary="",
    )
    inputs = CorrectionInputs(
        make_analysis_document((section,)), section, analysis,
        SimpleNamespace(glossary_snapshot=GlossarySnapshot((entry,))),
        SimpleNamespace(), SimpleNamespace(), section.blocks, {}, {},
    )
    assert inputs.context["run_glossary"]["entries"] == []
    request = _filtered_chapter_context(inputs, (block.id,))
    assert request["run_glossary"]["entries"][0]["note"] == entry.note
    assert request["chapter_analysis"]["translation_instructions"] == "сохраняй темп."
