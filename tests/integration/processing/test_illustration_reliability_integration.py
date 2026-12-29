"""Integration tests for WP-2 (CHAPTER lifecycle) and WP-6 (LLM diagnostics & attempt outcomes)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import event, text

from linguary.adapters.config import AppSettings, CheckSettings, LLMSettings, ReadingSettings, StorageSettings
from linguary.adapters.db.engine import create_database_engine
from linguary.adapters.db.unit_of_work import SqlAlchemyUnitOfWork
from linguary.adapters.llm import LoggingLLMClient
from linguary.adapters.validation import Py3LangidDetector
from linguary.application.analysis_pass_cache import encode_pass
from linguary.application.context_builder import ContextBuilder
from linguary.application.diagnostics import Diagnostics, DiagnosticsPolicy
from linguary.application.illustration_chapter import IllustrationChapter
from linguary.application.illustration_coordinator import IllustrationCoordinator
from linguary.application.illustration_dto import (
    IllustrationAliasDecisionDTO,
    IllustrationAliasResponse,
    IllustrationCandidateEventV2DTO,
    IllustrationCandidatesV2Response,
    IllustrationDesignBatchItemDTO,
    IllustrationDesignBatchV2Response,
    IllustrationDesignV2Response,
    IllustrationExtractV2Response,
    IllustrationFactV2DTO,
    IllustrationFormEvidenceDTO,
    IllustrationMentionV2DTO,
    IllustrationPromptV2Response,
    IllustrationSelectionReasonDTO,
    IllustrationSelectionResponse,
    IllustrationVisualPartDTO,
    TextEvidenceDTO,
)
from linguary.application.illustration_reference import IllustrationReference
from linguary.application.illustration_source import (
    IllustrationSource,
    _pass_model_dependencies,
)
from linguary.application.illustrations import (
    IllustrationService,
    has_unfinished_illustration_work,
)
from linguary.application.llm_dto import NarrativeAnalysisResponse, QuotedSceneResponse
from linguary.application.ports.illustrations import IllustrationRuntimePort, RequestWireSizer
from linguary.application.ports.llm import (
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMResponseKind,
    LLMTransportError,
)
from linguary.application.ports.persistence import BookRecord
from linguary.application.token_budget import narrative_max_fragment_blocks_for
from linguary.composition.book_runtime import conditions_payload
from linguary.composition.illustration_runtime import IllustrationWireSizer
from linguary.composition.migrations import apply_migrations
from linguary.domain import (
    AnalysisPassKind,
    AnalysisPassResult,
    BlockType,
    BookMetadata,
    BookStatus,
    CanonicalDocument,
    DocumentBlock,
    DocumentSection,
    LLMCallStage,
    SourceReference,
    SupportStatus,
    TaskStatus,
    TaskType,
    TokenUsage,
)
from linguary.domain.book_conditions import BookConditions, thaw
from linguary.domain.content_plan import canonical_sha
from linguary.domain.name_translation import NameTranslationPolicy, NameTranslationStrategy
from linguary.domain.illustrations import (
    IllustrationAttemptState,
    IllustrationGenerationState,
    IllustrationPolicy,
    IllustrationReasonCode,
    IllustrationScopeSpec,
    IllustrationScopeStage,
    IllustrationScopeState,
    IllustrationSettings,
    IllustrationSettingsRevision,
)


class _LoggedStubRuntime(IllustrationRuntimePort):
    """Runtime wrapping a scripted handler inside real `LoggingLLMClient`."""

    def __init__(
        self,
        uow: SqlAlchemyUnitOfWork,
        handler: Callable[[LLMRequest[Any], int], Any],
        *,
        debug_payloads: bool = False,
    ) -> None:
        self._uow = uow
        self._handler = handler
        self._debug_payloads = debug_payloads
        self.calls = 0

    def is_provider_ready(self) -> bool:
        return True

    def default_model(self) -> str | None:
        return "gpt-5-mini"

    def route_id(self) -> str:
        return "test-route"

    def sizer_for(
        self,
        revision: IllustrationSettingsRevision,
        stage: LLMCallStage,
        scope_stage: IllustrationScopeStage | None = None,
    ) -> RequestWireSizer:
        model = (
            revision.settings.model_for_stage(scope_stage)
            if scope_stage is not None
            else (
                revision.settings.model_reference
                if stage is LLMCallStage.ILLUSTRATION_REFERENCE
                else revision.settings.model_prompts
            )
        ) or "gpt-5-mini"
        return IllustrationWireSizer(
            settings=LLMSettings(
                model=model,
                api_key="k",
                temperature=None,
                max_output_tokens=16384,
            ),
            include_openrouter_provider=False,
        )

    def client_for(
        self,
        revision: IllustrationSettingsRevision,
        stage: LLMCallStage,
        scope_stage: IllustrationScopeStage | None = None,
    ) -> Any:
        model = (
            revision.settings.model_for_stage(scope_stage)
            if scope_stage is not None
            else (
                revision.settings.model_reference
                if stage is LLMCallStage.ILLUSTRATION_REFERENCE
                else revision.settings.model_prompts
            )
        ) or "gpt-5-mini"
        parent = self

        class _Inner:
            async def generate(self, request: LLMRequest[Any]) -> LLMResponse[Any]:
                expected_contract = (
                    1
                    if request.kind in {LLMResponseKind.ILLUSTRATION_ALIAS, LLMResponseKind.ILLUSTRATION_SELECTION}
                    else (
                        3
                        if request.kind is LLMResponseKind.ILLUSTRATION_DESIGN
                        and "cards" in json.loads(request.input_text)
                        else 2
                    )
                )
                assert request.contract_version == expected_contract
                parent.calls += 1
                result = parent._handler(request, parent.calls)
                if isinstance(result, Exception):
                    raise result
                if isinstance(result, tuple):
                    payload, raw_content = result
                else:
                    payload = result
                    raw_content = '{"stub":"response"}'
                return LLMResponse(
                    payload=payload,
                    provider="fake",
                    model=model,
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=10),
                    raw_content=raw_content,
                    call_context=request.call_context,
                )

        return LoggingLLMClient(
            inner=_Inner(),  # type: ignore[arg-type]
            unit_of_work=self._uow,
            provider="fake",
            model=model,
            debug_payloads=self._debug_payloads,
        )


def _setup_two_chapter_app(
    tmp_path: Path,
    handler: Callable[[LLMRequest[Any], int], Any],
    *,
    policy: IllustrationPolicy | None = None,
    sec0_scenes: int = 1,
    debug_payloads: bool = False,
    sec0_text: str | None = None,
    sec1_text: str | None = None,
    narr0_candidates: tuple[Any, ...] = (),
    narr1_candidates: tuple[Any, ...] = (),
    sec0_participants: tuple[str, ...] = ("Alice",),
    sec1_participants: tuple[str, ...] = ("Alice",),
    sec0_summary: str = "Alice crosses the courtyard.",
    sec1_summary: str = "Alice reaches the river bank.",
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "integ.db"
    apply_migrations(db)
    engine = create_database_engine(db)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    Diagnostics(uow, policy=DiagnosticsPolicy())

    book_id = "book-wp2"
    sec0_blocks = tuple(
        DocumentBlock(
            id=f"sec0-b{i}",
            section_id="sec-0",
            type=BlockType.PARAGRAPH,
            order=i,
            text=sec0_text if (sec0_text is not None and i == 0) else f"Alice, a young woman, walks through courtyard scene {i}.",
            source_reference=SourceReference("Text/ch1.xhtml", f"p[{i}]"),
            support_status=SupportStatus.SUPPORTED,
        )
        for i in range(sec0_scenes)
    )
    sec1_blocks = (
        DocumentBlock(
            id="sec1-b0",
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=0,
            text=sec1_text if sec1_text is not None else "Alice, a young woman, reaches the calm river bank.",
            source_reference=SourceReference("Text/ch2.xhtml", "p[0]"),
            support_status=SupportStatus.SUPPORTED,
        ),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Two Chapters"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id="sec-0",
                document_id=book_id,
                title="Chapter 1",
                order=0,
                source_resource_path="Text/ch1.xhtml",
                blocks=sec0_blocks,
            ),
            DocumentSection(
                id="sec-1",
                document_id=book_id,
                title="Chapter 2",
                order=1,
                source_resource_path="Text/ch2.xhtml",
                blocks=sec1_blocks,
            ),
        ),
    )
    epub_file = tmp_path / "two.epub"
    epub_file.write_bytes(b"fake-two-epub")
    book = BookRecord(
        id=book_id,
        metadata=BookMetadata(title="Two Chapters"),
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=datetime(2026, 11, 25, tzinfo=UTC),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="test-key",
            max_output_tokens=16384,
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    conditions_id = str(uuid4())
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = "a" * 64
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(
            version=1, strategy=NameTranslationStrategy.SOUND
        ),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag_blocks = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(
                id=conditions_id,
                book_id=book_id,
                revision=1,
                payload=cond_payload,
                created_at=datetime(2026, 11, 25, tzinfo=UTC),
            )
        )
        narr0 = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй стиль.",
            chapter_summary=sec0_summary,
            glossary_candidates=narr0_candidates,
            context_facts=(),
            scenes=tuple(
                QuotedSceneResponse(
                    start_block_id=f"sec0-b{i}",
                    end_block_id=f"sec0-b{i}",
                    summary=f"Сцена {i}",
                    location="Двор",
                    participants=sec0_participants,
                    visual_facts=(),
                    visual_assumptions=(),
                    continues_previous_scene=False,
                )
                for i in range(sec0_scenes)
            ),
        )
        narr1 = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй стиль.",
            chapter_summary=sec1_summary,
            glossary_candidates=narr1_candidates,
            context_facts=(),
            scenes=(
                QuotedSceneResponse(
                    start_block_id="sec1-b0",
                    end_block_id="sec1-b0",
                    summary="Берег реки",
                    location="Река",
                    participants=sec1_participants,
                    visual_facts=(),
                    visual_assumptions=(),
                    continues_previous_scene=False,
                ),
            ),
        )
        for sec, narr in zip(doc.ordered_sections, (narr0, narr1), strict=True):
            encoded = encode_pass(narr)
            encoded["input_suggestions"] = []
            encoded["input_context"] = {
                "schema_version": 1,
                "sequential_analysis": False,
                "parallel_batch": bool(narr0_candidates),
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            input_sha = ctx_builder.narrative_input_sha256(
                doc,
                sec,
                (),
                (),
                (),
                model_dependencies=model_deps,
                max_fragment_blocks=max_frag_blocks,
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}",
                    book_id=book_id,
                    section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=conditions_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )

    source = IllustrationSource(
        language_detector=Py3LangidDetector(),
        source_digest_fn=lambda _p: "a" * 64,
    )
    runtime = _LoggedStubRuntime(uow, handler, debug_payloads=debug_payloads)
    async def _noop_sleep(_: float) -> None:
        return None

    chapter = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    reference = IllustrationReference(
        uow,
        source=source,
        runtime=runtime,
        sleep_fn=_noop_sleep,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    coordinator = IllustrationCoordinator(
        uow,
        source=source,
        plan_reference_scopes=reference.plan_scopes,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    service = IllustrationService(
        uow,
        provider_ready_fn=runtime.is_provider_ready,
        default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot,
        reconcile_in_tx_fn=coordinator.reconcile_in_transaction,
    )
    settings = IllustrationSettings(
        enabled=True,
        max_per_chapter=2,
        model_reference="gpt-5-mini",
        model_prompts="gpt-5-mini",
        policy=policy or IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=3),
    )
    rev = service.save_settings(book_id, expected_revision=0, settings=settings)
    return engine, uow, source, runtime, reference, chapter, coordinator, service, book_id, rev


async def _drain(
    uow: SqlAlchemyUnitOfWork,
    book_id: str,
    reference: IllustrationReference,
    chapter: IllustrationChapter,
    *,
    max_steps: int = 50,
) -> None:
    for _ in range(max_steps):
        with uow.read_transaction() as tx:
            pending = [t for t in tx.tasks.list_for_book(book_id) if t.status.value == "pending"]
        if not pending:
            return
        for task in pending:
            if task.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE:
                await reference.run_task(task)
            elif task.task_type is TaskType.PREPARE_CHAPTER_ILLUSTRATIONS:
                await chapter.run_task(task)


def _evidence(block: Mapping[str, str], excerpt: str) -> TextEvidenceDTO:
    return TextEvidenceDTO(block["block_id"], block["text"], excerpt, 1)


def _ok_extract_and_design(req: LLMRequest[Any]) -> Any | None:
    data = json.loads(req.input_text)
    if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
        units = data["units"]
        first_block = units[0]["blocks"][0]
        return IllustrationExtractV2Response(
            mentions=(
                IllustrationMentionV2DTO(
                    mention_id="m1",
                    name="Alice",
                    entity_kind="person",
                    alias_of_hint=None,
                    evidence=_evidence(first_block, "Alice"),
                    form=IllustrationFormEvidenceDTO(
                        "human", "woman", "adult", _evidence(first_block, "a young woman"),
                    ),
                ),
            ),
            facts=(),
            covered_source_unit_ids=tuple(u["source_unit_id"] for u in units),
            complete=True,
        )
    if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
        return IllustrationAliasResponse(
            decisions=tuple(
                IllustrationAliasDecisionDTO(
                    pair_id=p["pair_id"],
                    verdict="same_entity",
                    evidence_fact_ids=(),
                )
                for p in data.get("pairs", ())
            )
        )
    if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
        return IllustrationDesignV2Response(
            form_key=data["form_key"],
            parts=(
                IllustrationVisualPartDTO(
                    slots=("surface",),
                    description_en="High-contrast ink hatching",
                    origin="design_assumption",
                    fact_ids=(),
                    assumption_ru="Монохромный стиль",
                ),
            ),
        )
    if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
        return IllustrationSelectionResponse(
            selected_candidate_ids=(),
            zero_reason_ru="Спокойная сцена.",
        )
    return None


# ── WP-2 Integration Scenarios ──────────────────────────────────────────────


async def test_wp2_failed_candidate_marks_chapter_and_generation_failed_and_retry_recovers(
    tmp_path: Path,
) -> None:
    fail_sec0 = {"active": True}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            if data["blocks"][0]["block_id"] == "sec0-b0" and fail_sec0["active"]:
                raise LLMProviderError("провайдер отверг запрос: 404 - No endpoints found")
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(),
                zero_reason_ru="Нет яркого кадра.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        raise AssertionError(f"unexpected {req.kind}")

    engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen_id = view0.active_generation_id
    assert gen_id is not None

    await _drain(uow, book_id, ref, ch)

    # Generation is FAILED, chapter 1 is failed with route_unavailable, chapter 2 is ready.
    with uow.read_transaction() as tx:
        gen = tx.illustrations.get_generation(book_id, gen_id)
        assert gen is not None
        assert gen.state is IllustrationGenerationState.FAILED
        assert gen.reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value
        assert has_unfinished_illustration_work(tx, book_id) is False

    # SQL check: get_chapter_header_page must NOT select payload_json even with pending_sids!
    executed_sql: list[str] = []

    def _capture_sql(_conn, _cursor, statement, _params, _ctx, _execmany):
        executed_sql.append(statement)

    event.listen(engine, "before_cursor_execute", _capture_sql)
    try:
        view_failed = svc.get(book_id, section_id="sec-0")
    finally:
        event.remove(engine, "before_cursor_execute", _capture_sql)

    assert view_failed.state == "failed"
    assert view_failed.reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value
    headers_by_sid = {h.section_id: h for h in view_failed.chapter_headers}
    assert headers_by_sid["sec-0"].state == "failed"
    assert headers_by_sid["sec-0"].reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value
    assert headers_by_sid["sec-1"].state == "ready"
    assert view_failed.selected_chapter is not None
    assert view_failed.selected_chapter.state == "failed"
    assert view_failed.selected_chapter.reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value
    # Header queries must not select payload_json (only get_scope for selected_chapter loads payload)
    header_queries = [
        sql for sql in executed_sql if "illustration_scopes" in sql and "stage !=" in sql
    ]
    assert header_queries
    assert all("payload_json" not in sql for sql in header_queries)

    # Retry must requeue ONLY the failed CANDIDATES scope, never create a task for virtual CHAPTER.
    fail_sec0["active"] = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    with uow.read_transaction() as tx:
        ch_scope = tx.illustrations.list_scopes(
            gen_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-0"
        )[0]
        assert ch_scope.task_id is None
        pending_tasks = [t for t in tx.tasks.list_for_book(book_id) if t.status.value == "pending"]
        assert len(pending_tasks) == 1
        assert pending_tasks[0].scope_id != ch_scope.id

    await _drain(uow, book_id, ref, ch)
    view_ready = svc.get(book_id, section_id="sec-0")
    assert view_ready.state == "ready"
    assert view_ready.selected_chapter is not None
    assert view_ready.selected_chapter.state == "ready"


async def test_wp2_parallel_pending_scope_holds_chapter_queued_until_last_finishes(
    tmp_path: Path,
) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            if data["blocks"][0]["block_id"] == "sec0-b0":
                raise LLMProviderError("провайдер отверг запрос: 404 - No endpoints found")
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(),
                zero_reason_ru="Нет кадра.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        raise AssertionError(f"unexpected {req.kind}")

    _engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler, sec0_scenes=9
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen_id = view0.active_generation_id
    assert gen_id is not None

    # Finish reference phase so two CANDIDATES scopes exist for sec-0.
    for _ in range(10):
        with uow.read_transaction() as tx:
            ref_tasks = [
                t
                for t in tx.tasks.list_for_book(book_id)
                if t.status.value == "pending"
                and t.task_type is TaskType.PREPARE_ILLUSTRATION_REFERENCE
            ]
        if not ref_tasks:
            break
        for t in ref_tasks:
            await ref.run_task(t)

    with uow.read_transaction() as tx:
        cand_tasks = sorted(
            [
                t
                for t in tx.tasks.list_for_book(book_id)
                if t.status.value == "pending"
                and t.task_type is TaskType.PREPARE_CHAPTER_ILLUSTRATIONS
            ],
            key=lambda t: t.id,
        )
    assert len(cand_tasks) == 2

    # Run only the failing scene first; second scene is still PENDING -> chapter & generation stay active!
    with uow.read_transaction() as tx:
        scopes_by_id = {s.id: s for s in tx.illustrations.list_scopes(gen_id)}
    failing_task = next(
        t for t in cand_tasks if "sec0-b0" in scopes_by_id[t.scope_id].summary["ordered_block_ids"]  # type: ignore[index]
    )
    other_task = next(t for t in cand_tasks if t.id != failing_task.id)

    await ch.run_task(failing_task)
    mid_view = svc.get(book_id, section_id="sec-0")
    assert mid_view.state == "queued"
    assert mid_view.selected_chapter is not None
    assert mid_view.selected_chapter.state == "queued"

    # Now finish the second scene -> no active executable scopes remain -> both transition to failed!
    await ch.run_task(other_task)
    final_view = svc.get(book_id, section_id="sec-0")
    assert final_view.state == "failed"
    assert final_view.selected_chapter is not None
    assert final_view.selected_chapter.state == "failed"
    assert final_view.selected_chapter.reason_code == IllustrationReasonCode.ROUTE_UNAVAILABLE.value


async def test_wp2_prepare_cached_second_chapter_when_first_failed_returns_to_failed(
    tmp_path: Path,
) -> None:
    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            if data["blocks"][0]["block_id"] == "sec0-b0":
                raise LLMProviderError("провайдер отверг запрос: 404 - No endpoints found")
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(),
                zero_reason_ru="Нет кадра.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        raise AssertionError(f"unexpected {req.kind}")

    _engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler
    )
    # 1. Generate sec-1 cleanly in generation 1 so CHAPTER(sec-1) is cached in DB.
    v1 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-1")
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert v1.active_generation_id is not None

    # 2. Revoke gen 1 and start gen 2 with only sec-0 (which fails).
    with uow.transaction() as tx:
        tx.illustrations.revoke_generation(
            book_id, v1.active_generation_id, reason_code=IllustrationReasonCode.SETTINGS_CHANGED.value
        )
    v2 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen2_id = v2.active_generation_id
    assert gen2_id is not None
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "failed"

    # 3. Request sec-1 on gen 2 -> instantly reused from gen 1 cache (dispatched=False).
    # Generation MUST NOT stay stuck in QUEUED; finalize_generation_state_in_tx returns it to FAILED.
    v_after = await svc.prepare(
        book_id,
        expected_revision=rev.revision,
        expected_generation_id=gen2_id,
        section_id="sec-1",
    )
    assert v_after.state == "failed"
    with uow.read_transaction() as tx:
        gen2 = tx.illustrations.get_generation(book_id, gen2_id)
        assert gen2 is not None
        assert gen2.state is IllustrationGenerationState.FAILED


async def test_wp2_recover_interrupted_transitions_pending_chapter_with_failed_child_to_failed(
    tmp_path: Path,
) -> None:
    _engine, uow, source, _rt, _ref, _ch, coord, _svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, lambda _r, _n: None
    )
    with uow.transaction() as tx:
        snap = source.snapshot(tx, book_id)
        gen, _ = tx.illustrations.create_or_get_generation(
            book_id,
            settings_id=rev.id,
            request_key="req-rec",
            source_sha256=snap.source_sha256 or "",
            source_authority=snap.source_authority or {},
            requested_sections=("sec-0",),
        )
        assert snap.manifest is not None and snap.manifest_sha256 is not None
        tx.illustrations.seal_manifest(
            book_id, gen.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256
        )
        tx.illustrations.seal_registry(book_id, gen.id, registry_sha256="r" * 64)
        tx.illustrations.update_generation_state(
            book_id, gen.id, state=IllustrationGenerationState.RUNNING, reason_code=None
        )
        tx.illustrations.upsert_scopes(
            gen.id,
            [
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CHAPTER,
                    scope_key="chapter:sec-0",
                    input_sha256="c" * 64,
                    section_id="sec-0",
                    section_order=0,
                    section_title="Chapter 1",
                    state=IllustrationScopeState.PENDING,
                ),
                IllustrationScopeSpec(
                    stage=IllustrationScopeStage.CANDIDATES,
                    scope_key="cand:sec-0:s000:p000",
                    input_sha256="d" * 64,
                    section_id="sec-0",
                    section_order=0,
                    section_title="Chapter 1",
                    state=IllustrationScopeState.FAILED,
                    reason_code=IllustrationReasonCode.PROVIDER_ERROR.value,
                ),
            ],
        )
        gen_id = gen.id

    coord.recover_interrupted()
    with uow.read_transaction() as tx:
        gen_after = tx.illustrations.get_generation(book_id, gen_id)
        assert gen_after is not None
        assert gen_after.state is IllustrationGenerationState.FAILED
        assert gen_after.reason_code == IllustrationReasonCode.PROVIDER_ERROR.value


# ── WP-6 Integration Scenarios (Diagnostics & outcome_json) ─────────────────


async def test_wp6_diagnostics_rejected_accepted_stale_and_no_overwrite_after_transport_error(
    tmp_path: Path,
) -> None:
    # Scenario A: 1st EXTRACT attempt semantically rejected (bad covered_source_unit_ids),
    # 2nd attempt fails with LLMTransportError before receiving a response ->
    # 1st llm_call_log stays rejected (success=False, body retained even with debug_payloads=False),
    # attempt 1 outcome_json has reason_code + detail without "Исправь ответ: ".
    def _handler_reject_then_transport(req: LLMRequest[Any], call_no: int) -> Any:
        if call_no == 1:
            return (
                IllustrationExtractV2Response(
                    mentions=(),
                    facts=(),
                    covered_source_unit_ids=(),
                    complete=True,
                ),
                '{"contract_version":2,"mentions":[],"facts":[],"covered_source_unit_ids":[],"complete":true}',
            )
        raise LLMTransportError("connection dropped before response")

    _eng, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path / "case_a",
        _handler_reject_then_transport,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=2),
        debug_payloads=False,
    )
    view = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen_id = view.active_generation_id
    assert gen_id is not None
    await _drain(uow, book_id, ref, ch)

    with uow.read_transaction() as tx:
        calls = tx.llm_calls.list_for_book(book_id)
        extract_calls = [c for c in calls if c.stage is LLMCallStage.ILLUSTRATION_REFERENCE]
        assert len(extract_calls) >= 2
        first_call = extract_calls[0]
        assert first_call.success is False
        rec = tx.llm_calls.diagnostic_record(attempt_id=first_call.attempt_id)
        assert rec is not None
        assert rec["metadata"]["decision"] == "rejected"
        assert rec["body"] is not None and "covered_source_unit_ids" in rec["body"]

        extract_scope = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.EXTRACT)[0]
    with _eng.connect() as conn:
        attempt_rows = conn.execute(
            text(
                "SELECT state, outcome_json FROM illustration_attempts "
                "WHERE scope_id = :sid ORDER BY ordinal ASC"
            ),
            {"sid": extract_scope.id},
        ).all()
    assert len(attempt_rows) == 2
    att0_state, att0_outcome_raw = attempt_rows[0]
    assert att0_state == IllustrationAttemptState.REJECTED.value
    att0_outcome = (
        json.loads(att0_outcome_raw) if isinstance(att0_outcome_raw, str) else att0_outcome_raw
    )
    assert att0_outcome is not None
    assert att0_outcome["reason_code"] == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    assert "detail" in att0_outcome
    assert not att0_outcome["detail"].startswith("Исправь ответ:")
    assert len(att0_outcome["detail"].encode("utf-8")) <= 256

    # Scenario B: Accepted scope records decision == "accepted".
    def _handler_accept(req: LLMRequest[Any], _n: int) -> Any:
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(),
                zero_reason_ru="Нет событий.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        raise AssertionError(f"unexpected {req.kind}")

    _eng_b, uow_b, _src_b, _rt_b, ref_b, ch_b, _coord_b, svc_b, book_b, rev_b = (
        _setup_two_chapter_app(tmp_path / "case_b", _handler_accept, debug_payloads=False)
    )
    await svc_b.prepare(book_b, expected_revision=rev_b.revision, section_id="sec-0")
    await _drain(uow_b, book_b, ref_b, ch_b)
    with uow_b.read_transaction() as tx:
        calls_b = tx.llm_calls.list_for_book(book_b)
        assert calls_b
        for c in calls_b:
            rec_b = tx.llm_calls.diagnostic_record(attempt_id=c.attempt_id)
            assert rec_b is not None
            assert rec_b["metadata"]["decision"] == "accepted"

    # Scenario C: Stale attempt (generation revoked mid-call) records decision == "stale".
    gen_c_holder: dict[str, str] = {}

    def _handler_revoke_mid_call(req: LLMRequest[Any], _n: int) -> Any:
        with uow_c.transaction() as tx:
            tx.illustrations.revoke_generation(
                book_c,
                gen_c_holder["id"],
                reason_code=IllustrationReasonCode.SETTINGS_CHANGED.value,
            )
        return _ok_extract_and_design(req)

    _eng_c, uow_c, _src_c, _rt_c, ref_c, ch_c, _coord_c, svc_c, book_c, rev_c = (
        _setup_two_chapter_app(tmp_path / "case_c", _handler_revoke_mid_call, debug_payloads=False)
    )
    view_c = await svc_c.prepare(book_c, expected_revision=rev_c.revision, section_id="sec-0")
    assert view_c.active_generation_id is not None
    gen_c_holder["id"] = view_c.active_generation_id
    await _drain(uow_c, book_c, ref_c, ch_c)
    with uow_c.read_transaction() as tx:
        calls_c = tx.llm_calls.list_for_book(book_c)
        assert len(calls_c) == 1
        rec_c = tx.llm_calls.diagnostic_record(attempt_id=calls_c[0].attempt_id)
        assert rec_c is not None
        assert rec_c["metadata"]["decision"] == "stale"


# ── WP4 End-to-End Integration Scenario ─────────────────────────────────────


async def test_wp4_end_to_end_state_change_locations_anchored_participants_and_punctuation(
    tmp_path: Path,
) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "wp4.db"
    apply_migrations(db)
    engine = create_database_engine(db)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    Diagnostics(uow, policy=DiagnosticsPolicy())

    book_id = "book-wp4"
    sec_id = "sec-0"
    blocks = (
        DocumentBlock(
            id="b-0",
            section_id=sec_id,
            type=BlockType.PARAGRAPH,
            order=0,
            text=(
                "A tabby cat sat stiffly on the brick wall along Privet Drive. "
                "Earlier, Harry had touched the scar on his forehead."
            ),
            source_reference=SourceReference("Text/ch1.xhtml", "p[0]"),
            support_status=SupportStatus.SUPPORTED,
        ),
        DocumentBlock(
            id="b-1",
            section_id=sec_id,
            type=BlockType.PARAGRAPH,
            order=1,
            text=(
                "The tabby cat sprang down and became Professor McGonagall, "
                "a woman in a wool cloak, outside number four, Privet Drive."
            ),
            source_reference=SourceReference("Text/ch1.xhtml", "p[1]"),
            support_status=SupportStatus.SUPPORTED,
        ),
        DocumentBlock(
            id="b-2",
            section_id=sec_id,
            type=BlockType.PARAGRAPH,
            order=2,
            text="Professor McGonagall stood sternly on Privet Drive while Harry was nowhere to be seen.",
            source_reference=SourceReference("Text/ch1.xhtml", "p[2]"),
            support_status=SupportStatus.SUPPORTED,
        ),
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="WP4 Coherence Book"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection(
                id=sec_id,
                document_id=book_id,
                title="Chapter 1",
                order=0,
                source_resource_path="Text/ch1.xhtml",
                blocks=blocks,
            ),
        ),
    )
    epub_file = tmp_path / "wp4.epub"
    epub_file.write_bytes(b"fake-wp4-epub")
    book = BookRecord(
        id=book_id,
        metadata=BookMetadata(title="WP4 Coherence Book"),
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=datetime(2026, 11, 26, tzinfo=UTC),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="test-key",
            max_output_tokens=16384,
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    conditions_id = str(uuid4())
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = "a" * 64
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(
            version=1, strategy=NameTranslationStrategy.SOUND
        ),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag_blocks = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(
                id=conditions_id,
                book_id=book_id,
                revision=1,
                payload=cond_payload,
                created_at=datetime(2026, 11, 26, tzinfo=UTC),
            )
        )
        narr = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй стиль.",
            chapter_summary="A tabby cat transforms into Professor McGonagall on Privet Drive.",
            glossary_candidates=(),
            context_facts=(),
            scenes=(
                QuotedSceneResponse(
                    start_block_id="b-0",
                    end_block_id="b-2",
                    summary="Превращение на улице.",
                    location="Тисовая улица",
                    participants=("Professor McGonagall", "Harry"),
                    visual_facts=(),
                    visual_assumptions=(),
                    continues_previous_scene=False,
                ),
            ),
        )
        encoded = encode_pass(narr)
        encoded["input_suggestions"] = []
        encoded["input_context"] = {
            "schema_version": 1,
            "sequential_analysis": False,
            "parallel_batch": False,
            "seed_active": False,
            "user_decisions": [],
            "nonbinding_suggestions": [],
            "prompts_version": prompts_version,
        }
        sec = doc.ordered_sections[0]
        input_sha = ctx_builder.narrative_input_sha256(
            doc,
            sec,
            (),
            (),
            (),
            model_dependencies=model_deps,
            max_fragment_blocks=max_frag_blocks,
        )
        tx.analyses.save_pass(
            AnalysisPassResult(
                id="pass-sec-0",
                book_id=book_id,
                section_id=sec_id,
                pass_kind=AnalysisPassKind.NARRATIVE,
                scope_key="",
                input_sha256=input_sha,
                output_sha256=canonical_sha(encoded),
                conditions_id=conditions_id,
                attempt_id=None,
                payload=encoded,
            )
        )

    candidate_repairs: list[bool] = []
    prompt_inputs: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            units = data["units"]
            by_id = {block["block_id"]: block for unit in units for block in unit["blocks"]}
            first, second, third = (by_id[block.id] for block in blocks)
            return IllustrationExtractV2Response(
                mentions=(
                    IllustrationMentionV2DTO(
                        mention_id="m-cat",
                        name="tabby cat",
                        entity_kind="person",
                        alias_of_hint="Professor McGonagall",
                        evidence=_evidence(first, "tabby cat"),
                        form=IllustrationFormEvidenceDTO("nonhuman", "cat", None, _evidence(first, "A tabby cat")),
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-mc",
                        name="Professor McGonagall",
                        entity_kind="person",
                        alias_of_hint="tabby cat",
                        evidence=_evidence(second, "Professor McGonagall"),
                        form=IllustrationFormEvidenceDTO("human", "woman", "adult", _evidence(second, "a woman")),
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-mc-standing",
                        name="Professor McGonagall",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(third, "Professor McGonagall"),
                        form=None,
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-harry",
                        name="Harry",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(first, "Harry"),
                        form=None,
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-harry-absent",
                        name="Harry",
                        entity_kind="person",
                        alias_of_hint=None,
                        evidence=_evidence(third, "Harry"),
                        form=None,
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-street",
                        name="Privet Drive",
                        entity_kind="location",
                        alias_of_hint=None,
                        evidence=_evidence(first, "Privet Drive"),
                        form=None,
                    ),
                    IllustrationMentionV2DTO(
                        mention_id="m-house",
                        name="number four, Privet Drive",
                        entity_kind="location",
                        alias_of_hint=None,
                        evidence=_evidence(second, "number four, Privet Drive"),
                        form=None,
                    ),
                ),
                facts=(
                    IllustrationFactV2DTO(
                        fact_id="f-cat-form",
                        subject_mention_id="m-cat",
                        temporal_scope="episodic",
                        description_ru="Полосатая шерсть",
                        description_en="Striped fur",
                        slots=("surface",),
                        operation="set",
                        evidence=_evidence(first, "tabby cat"),
                    ),
                    IllustrationFactV2DTO(
                        fact_id="f-transform",
                        subject_mention_id="m-mc",
                        temporal_scope="state_change",
                        description_ru="Шерстяной плащ",
                        description_en="Wool cloak",
                        slots=("upper",),
                        operation="set",
                        evidence=_evidence(second, "wool cloak"),
                    ),
                    IllustrationFactV2DTO(
                        fact_id="f-harry-scar",
                        subject_mention_id="m-harry",
                        temporal_scope="permanent",
                        description_ru="Шрам на лбу",
                        description_en="Scar on forehead",
                        slots=("mark",),
                        operation="set",
                        evidence=_evidence(first, "scar on his forehead"),
                    ),
                    IllustrationFactV2DTO(
                        fact_id="f-street-wall",
                        subject_mention_id="m-street",
                        temporal_scope="permanent",
                        description_ru="Кирпичная стена",
                        description_en="Brick garden wall",
                        slots=("surface",),
                        operation="set",
                        evidence=_evidence(first, "brick wall along Privet Drive"),
                    ),
                ),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in units),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions = []
            for p in data["pairs"]:
                names = {p["left"]["name"], p["right"]["name"]}
                if names in ({"tabby cat", "Professor McGonagall"}, {"Professor McGonagall"}, {"Harry"}):
                    verdict = "same_entity"
                else:
                    verdict = "different"
                decisions.append(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict=verdict, evidence_fact_ids=()
                    )
                )
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            def _part(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                return (
                    IllustrationVisualPartDTO(("silhouette",), "Small feline silhouette", "design_assumption", (), "Деталь силуэта")
                    if card["family"] == "nonhuman"
                    else IllustrationVisualPartDTO(("face",), "Angular facial contours", "design_assumption", (), "Деталь лица"),
                )
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], _part(c)) for c in data["cards"]
                ))
            return IllustrationDesignV2Response(form_key=data["form_key"], parts=_part(data))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            candidate_repairs.append(bool(req.repair_turns))
            block = next(b for b in data["blocks"] if b["block_id"] == "b-2")
            participants = (_evidence(block, "Professor McGonagall"),)
            if not req.repair_turns:
                participants += (_evidence(block, "Harry"),)
            else:
                assert "нужна точная опора участника до конца действия" in req.repair_turns[0][1]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(
                    IllustrationCandidateEventV2DTO(
                        event_id="ev-street",
                        title_ru="Профессор на Тисовой улице",
                        event_ru="Профессор Макгонагалл строго стоит на Тисовой улице.",
                        significance_ru="Ключевая встреча на улице",
                        event_kind="encounter",
                        action=_evidence(block, "Professor McGonagall stood sternly on Privet Drive"),
                        participants=participants,
                        location_names=("Privet Drive",),
                        insert_after_block_id=block["block_id"],
                    ),
                ),
                zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевой кадр"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            prompt_inputs.append(data)
            return IllustrationPromptV2Response(
                action_en="Subject 1 stands sternly..",
                staging_en="Subject 1 stands alone in the foreground",
                setting_en="A quiet stretch of Privet Drive",
                camera_en="Street-level view",
                lighting_en="Soft evening shadows",
                caption_en="A figure stands on a quiet street",
            )
        raise AssertionError(f"unexpected {req.kind}")

    source = IllustrationSource(
        language_detector=Py3LangidDetector(),
        source_digest_fn=lambda _p: "a" * 64,
    )
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)
    async def _noop_sleep(_: float) -> None:
        return None

    chapter = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    reference = IllustrationReference(
        uow,
        source=source,
        runtime=runtime,
        sleep_fn=_noop_sleep,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    coordinator = IllustrationCoordinator(
        uow,
        source=source,
        plan_reference_scopes=reference.plan_scopes,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    service = IllustrationService(
        uow,
        provider_ready_fn=runtime.is_provider_ready,
        default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot,
        reconcile_in_tx_fn=coordinator.reconcile_in_transaction,
    )
    rev = service.save_settings(
        book_id,
        expected_revision=0,
        settings=IllustrationSettings(
            enabled=True,
            max_per_chapter=2,
            model_reference="gpt-5-mini",
            model_prompts="gpt-5-mini",
        ),
    )
    view0 = await service.prepare(book_id, expected_revision=rev.revision)
    assert view0.active_generation_id is not None
    await _drain(uow, book_id, reference, chapter)

    assert candidate_repairs == [False, True]
    with uow.read_transaction() as tx:
        candidate_scope, = tx.illustrations.list_scopes(
            view0.active_generation_id, stage=IllustrationScopeStage.CANDIDATES,
        )
        planned_input = candidate_scope.summary["request_input"]
        assert "Professor McGonagall" in planned_input["known_characters"]
        assert not planned_input["known_locations"]
        assert candidate_scope.payload is not None
        card, = candidate_scope.payload["cards"]
        assert tuple(card["location_names"]) == ("Privet Drive",)
        assert tuple(card["participant_names"]) == ("Professor McGonagall",)

    prompt_input, = prompt_inputs
    assert prompt_input["action_evidence"] == ["Professor McGonagall stood sternly on Privet Drive"]
    assert prompt_input["participants"] == {
        "Subject 1": {
            "source_name": "Professor McGonagall",
            "caption_name": "Professor McGonagall",
            "appearance_en": "Angular facial contours, Wool cloak.",
        }
    }

    final_view = service.get(book_id, section_id=sec_id)
    assert final_view.state == "ready"
    assert final_view.selected_chapter is not None
    moment, = final_view.selected_chapter.moments

    assert [c.name_ru for c in moment.character_descriptions] == ["Professor McGonagall"]
    assert "A quiet stretch of Privet Drive." in moment.prompt_en
    assert "Subject 1 (woman, adult): Angular facial contours, Wool cloak." in moment.prompt_en
    assert "Harry" not in moment.prompt_en
    assert "scar" not in moment.prompt_en.casefold()
    assert "Small feline silhouette" not in moment.prompt_en
    assert "Striped fur" not in moment.prompt_en
    assert ".;" not in moment.prompt_en
    assert ".." not in moment.prompt_en


async def test_failed_per_section_extract_blocks_prepare_for_other_section(tmp_path: Path) -> None:
    """WP3: failed per-section EXTRACT (sec-1) blocks prepare(section_id='sec-0') with GENERATION_CONFLICT."""
    import pytest
    from linguary.application.illustrations import IllustrationConflictError

    fail_sec1 = True

    def _fail_sec1_extract(req: LLMRequest[Any], _call_no: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT and fail_sec1:
            units = data["units"]
            if any(u["section_id"] == "sec-1" for u in units):
                raise LLMProviderError("boom", status_code=500)
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(),
                zero_reason_ru="Нет яркого кадра.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        raise AssertionError(f"unexpected {req.kind}")

    _eng, uow, _src, _rt, reference, chapter, _coord, service, book_id, rev = (
        _setup_two_chapter_app(tmp_path, _fail_sec1_extract)
    )
    view0 = await service.prepare(book_id, expected_revision=rev.revision)
    assert view0.active_generation_id is not None
    await _drain(uow, book_id, reference, chapter)

    with pytest.raises(IllustrationConflictError) as exc_info:
        await service.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    assert exc_info.value.reason_code == IllustrationReasonCode.GENERATION_CONFLICT.value

    # Book-wide retry requeues the failed per-section EXTRACT and finishes cleanly.
    fail_sec1 = False
    await service.retry(
        book_id,
        expected_revision=rev.revision,
        expected_generation_id=view0.active_generation_id,
    )
    await _drain(uow, book_id, reference, chapter)
    recovered = service.get(book_id)
    assert recovered.state == "ready"


async def test_wp2_end_to_end_anonymous_blocking_canonical_priority_aliases_and_glossary(
    tmp_path: Path,
) -> None:
    """WP2 integration: anonymous descriptor blocking, glossary canonical name, clean known_characters, localized name_ru."""
    from linguary.application.llm_dto import GlossaryCandidateResponse
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    db = tmp_path / "wp2_e2e.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    book_id = "book-wp2-e2e"
    conditions_id = str(uuid4())
    source_sha = "e" * 64

    sections = (
        DocumentSection(
            id="sec-0",
            document_id=book_id,
            title="Chapter 1",
            order=0,
            source_resource_path="ch1.xhtml",
            blocks=(
                DocumentBlock(
                    id="b-0",
                    section_id="sec-0",
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text="The boy woke up in the quiet forest. Nick wiped chocolate from his chin.",
                    source_reference=SourceReference("ch1.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
                DocumentBlock(
                    id="b-1",
                    section_id="sec-0",
                    type=BlockType.PARAGRAPH,
                    order=1,
                    text="Nick looked around and someone called him Chocolate Boy.",
                    source_reference=SourceReference("ch1.xhtml", "p[1]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            ),
        ),
        DocumentSection(
            id="sec-1",
            document_id=book_id,
            title="Chapter 2",
            order=1,
            source_resource_path="ch2.xhtml",
            blocks=(
                DocumentBlock(
                    id="b-2",
                    section_id="sec-1",
                    type=BlockType.PARAGRAPH,
                    order=0,
                    text="Nick walked past the misty harbor where The McGill watched silently.",
                    source_reference=SourceReference("ch2.xhtml", "p[0]"),
                    support_status=SupportStatus.SUPPORTED,
                ),
            ),
        ),
    )
    document = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Everlost Sample", authors=("Author",)),
        sections=sections,
        resources=(),
        source_language="en",
        target_language="ru",
    )
    book = BookRecord(
        id=book_id,
        metadata=document.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(tmp_path / "wp2.epub"),
        created_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key="test-key",
            max_output_tokens=16384,
            staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(
            version=1, strategy=NameTranslationStrategy.SOUND
        ),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(document)
        tx.work.add_conditions(
            BookConditions(
                id=conditions_id,
                book_id=book_id,
                revision=1,
                payload=cond_payload,
                created_at=datetime(2026, 11, 1, tzinfo=UTC),
            )
        )
        for cid, src, ru, ctype in (
            ("c-nick", "Nick", "Ник", ConceptType.PERSON),
            ("c-mcgill", "The McGill", "Макгилл", ConceptType.PERSON),
        ):
            tx.glossary.save(
                TermConcept(
                    id=cid,
                    book_id=book_id,
                    type=ctype,
                    canonical_source_text=src,
                    status=TermStatus.APPROVED,
                    variants=(
                        TermVariant(
                            concept_id=cid,
                            language="ru",
                            text=ru,
                            status=TermStatus.APPROVED,
                        ),
                    ),
                )
            )
        for sec, cand_src, cand_ru in (
            (sections[0], "Nick", "Ник"),
            (sections[1], "The McGill", "Макгилл"),
        ):
            narrative = NarrativeAnalysisResponse(
                translation_instructions="Спокойный стиль.",
                chapter_summary=f"Summary for {sec.title}.",
                glossary_candidates=(
                    GlossaryCandidateResponse(
                        source_text=cand_src,
                        type=ConceptType.PERSON,
                        suggested_translation=cand_ru,
                        confidence=0.95,
                        model_flagged_review=False,
                    ),
                ),
                context_facts=(),
                scenes=(
                    QuotedSceneResponse(
                        start_block_id=sec.blocks[0].id,
                        end_block_id=sec.blocks[-1].id,
                        summary=f"Сцена в {sec.title}.",
                        location="Лес",
                        participants=(),
                        visual_facts=(),
                        visual_assumptions=(),
                        continues_previous_scene=False,
                    ),
                ),
            )
            encoded = encode_pass(narrative)
            encoded["input_suggestions"] = []
            encoded["input_context"] = {
                "schema_version": 1,
                "sequential_analysis": False,
                "parallel_batch": True,
                "seed_active": False,
                "user_decisions": [],
                "nonbinding_suggestions": [],
                "prompts_version": cond_payload["versions"]["prompts"],
            }
            input_sha = ctx_builder.narrative_input_sha256(
                document,
                sec,
                (),
                (),
                (),
                model_dependencies=model_deps,
                max_fragment_blocks=max_frag,
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}",
                    book_id=book_id,
                    section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=input_sha,
                    output_sha256=canonical_sha(encoded),
                    conditions_id=conditions_id,
                    attempt_id=None,
                    payload=encoded,
                )
            )

    alias_pairs_seen: list[tuple[str, str]] = []
    candidates_wire_inputs: dict[str, dict[str, Any]] = {}
    prompt_inputs: dict[str, dict[str, Any]] = {}

    def _handler(req: LLMRequest[Any], _call_no: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            covered: list[str] = []
            for u in data["units"]:
                covered.append(u["source_unit_id"])
                for blk in u["blocks"]:
                    bid = blk["block_id"]
                    if bid == "b-0":
                        mentions.extend(
                            [
                                IllustrationMentionV2DTO(
                                    mention_id="m-boy",
                                    name="the boy",
                                    entity_kind="person",
                                    alias_of_hint=None,
                                    evidence=_evidence(blk, "The boy"),
                                    form=IllustrationFormEvidenceDTO(
                                        "human", "boy", "child", _evidence(blk, "The boy")
                                    ),
                                ),
                                IllustrationMentionV2DTO(
                                    mention_id="m-nick-0",
                                    name="Nick",
                                    entity_kind="person",
                                    alias_of_hint=None,
                                    evidence=_evidence(blk, "Nick"),
                                    form=None,
                                ),
                            ]
                        )
                        facts.append(
                            IllustrationFactV2DTO(
                                fact_id="f-choc",
                                subject_mention_id="m-nick-0",
                                temporal_scope="permanent",
                                description_ru="След шоколада на подбородке",
                                description_en="Chocolate smudge on chin",
                                slots=("mark",),
                                operation="set",
                                evidence=_evidence(blk, "chocolate from his chin"),
                            )
                        )
                    elif bid == "b-1":
                        mentions.extend(
                            [
                                IllustrationMentionV2DTO(
                                    mention_id="m-nick-1",
                                    name="Nick",
                                    entity_kind="person",
                                    alias_of_hint=None,
                                    evidence=_evidence(blk, "Nick"),
                                    form=None,
                                ),
                                IllustrationMentionV2DTO(
                                    mention_id="m-chocboy",
                                    name="Chocolate Boy",
                                    entity_kind="person",
                                    alias_of_hint="Nick",
                                    evidence=_evidence(blk, "Chocolate Boy"),
                                    form=None,
                                ),
                            ]
                        )
                    elif bid == "b-2":
                        mentions.extend(
                            [
                                IllustrationMentionV2DTO(
                                    mention_id="m-nick-2",
                                    name="Nick",
                                    entity_kind="person",
                                    alias_of_hint=None,
                                    evidence=_evidence(blk, "Nick"),
                                    form=None,
                                ),
                                IllustrationMentionV2DTO(
                                    mention_id="m-mcgill",
                                    name="The McGill",
                                    entity_kind="person",
                                    alias_of_hint=None,
                                    evidence=_evidence(blk, "The McGill"),
                                    form=None,
                                ),
                            ]
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions),
                facts=tuple(facts),
                covered_source_unit_ids=tuple(covered),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions: list[IllustrationAliasDecisionDTO] = []
            nick_names = {"the boy", "Nick", "Chocolate Boy"}
            for p in data["pairs"]:
                ln = p["left"]["name"]
                rn = p["right"]["name"]
                alias_pairs_seen.append((ln, rn))
                verdict = "same_entity" if (ln in nick_names and rn in nick_names) else "different"
                decisions.append(
                    IllustrationAliasDecisionDTO(
                        pair_id=p["pair_id"], verdict=verdict, evidence_fact_ids=()
                    )
                )
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            parts = [
                IllustrationVisualPartDTO(
                    tuple(f["slots"]),
                    f["description_en"],
                    "source_fact",
                    (f["fact_id"],),
                    None,
                )
                for f in data["facts"]
                if f["operation"] == "set" and f.get("description_en")
            ]
            if all("silhouette" not in f["slots"] for f in data["facts"]):
                parts.append(
                    IllustrationVisualPartDTO(
                        ("silhouette",),
                        "Small slender boy",
                        "design_assumption",
                        (),
                        "Уточнено для цельного силуэта.",
                    )
                )
            return IllustrationDesignV2Response(
                form_key=data["form_key"],
                parts=tuple(parts),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blocks = data["blocks"]
            b1 = next((b for b in blocks if b["block_id"] == "b-1"), None)
            if b1 is not None:
                candidates_wire_inputs["sec-0"] = data
                return IllustrationCandidatesV2Response(
                    scene_id=data["scene_id"],
                    events=(
                        IllustrationCandidateEventV2DTO(
                            event_id="ev-ch1",
                            title_ru="Ник в лесу",
                            event_ru="Ник оглядывается в лесу.",
                            significance_ru="Начало пути",
                            event_kind="encounter",
                            action=_evidence(b1, "Nick looked around"),
                            participants=(_evidence(b1, "Nick"),),
                            location_names=(),
                            insert_after_block_id="b-1",
                        ),
                    ),
                    zero_reason_ru=None,
                    covered_source_unit_ids=tuple(b["source_unit_id"] for b in blocks),
                    complete=True,
                )
            b2 = blocks[0]
            candidates_wire_inputs["sec-1"] = data
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(
                    IllustrationCandidateEventV2DTO(
                        event_id="ev-ch2",
                        title_ru="Ник в гавани",
                        event_ru="Ник проходит мимо туманной гавани.",
                        significance_ru="Встреча в гавани",
                        event_kind="encounter",
                        action=_evidence(b2, "Nick walked past"),
                        participants=(_evidence(b2, "Nick"),),
                        location_names=(),
                        insert_after_block_id="b-2",
                    ),
                ),
                zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in blocks),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(
                    IllustrationSelectionReasonDTO(candidate_id=cid, reason_ru="Ключевой кадр"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            sec_key = "sec-0" if "Nick looked around" in data["action_evidence"][0] else "sec-1"
            prompt_inputs[sec_key] = data
            return IllustrationPromptV2Response(
                action_en="Subject 1 steps forward attentively.",
                staging_en="Figure in the foreground.",
                setting_en=(
                    "Quiet forest clearing." if sec_key == "sec-0" else "Misty wooden harbor pier."
                ),
                camera_en="Medium shot.",
                lighting_en="Crisp ink linework and soft shadows.",
                caption_en="Nick steps forward in the quiet clearing",
            )
        raise AssertionError(f"unexpected {req.kind}")

    source = IllustrationSource(
        language_detector=Py3LangidDetector(),
        source_digest_fn=lambda _p: source_sha,
    )
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)

    async def _noop_sleep(_: float) -> None:
        return None

    chapter = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    reference = IllustrationReference(
        uow,
        source=source,
        runtime=runtime,
        sleep_fn=_noop_sleep,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    coordinator = IllustrationCoordinator(
        uow,
        source=source,
        plan_reference_scopes=reference.plan_scopes,
        plan_chapter_scopes=chapter.plan_chapter_scopes,
    )
    service = IllustrationService(
        uow,
        provider_ready_fn=runtime.is_provider_ready,
        default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot,
        reconcile_in_tx_fn=coordinator.reconcile_in_transaction,
    )
    rev = service.save_settings(
        book_id,
        expected_revision=0,
        settings=IllustrationSettings(
            enabled=True,
            max_per_chapter=2,
            model_reference="gpt-5-mini",
            model_prompts="gpt-5-mini",
        ),
    )
    view0 = await service.prepare(book_id, expected_revision=rev.revision)
    assert view0.active_generation_id is not None
    await _drain(uow, book_id, reference, chapter)

    # 1. Contextual blocking paired anonymous "the boy" with "Nick" in ALIAS!
    assert any(
        {ln, rn} == {"the boy", "Nick"} for ln, rn in alias_pairs_seen
    )

    # 2. v2 CANDIDATES wire carries spoiler-free entity/glossary context matching scope summaries!
    assert candidates_wire_inputs["sec-0"]["known_characters"] == ["Nick"]
    assert candidates_wire_inputs["sec-0"]["known_entity_aliases"] == {
        "Nick": ["the boy", "Chocolate Boy"]
    }
    assert candidates_wire_inputs["sec-0"]["glossary_terms_ru"] == {"Nick": "Ник"}
    assert "The McGill" not in candidates_wire_inputs["sec-0"]["glossary_terms_ru"]
    assert "Nick" in candidates_wire_inputs["sec-1"]["known_characters"]
    assert "The McGill" in candidates_wire_inputs["sec-1"]["known_characters"]
    assert candidates_wire_inputs["sec-1"]["glossary_terms_ru"] == {
        "Nick": "Ник",
        "The McGill": "Макгилл",
    }
    with uow.read_transaction() as tx:
        candidates_inputs = {
            scope.section_id: thaw(scope.summary["request_input"])
            for scope in tx.illustrations.list_scopes(
                view0.active_generation_id, stage=IllustrationScopeStage.CANDIDATES
            )
            if scope.section_id is not None
        }
    assert candidates_inputs["sec-0"]["known_characters"] == ["Nick"]
    assert candidates_inputs["sec-0"]["known_entity_aliases"] == {
        "Nick": ["the boy", "Chocolate Boy"]
    }
    assert candidates_inputs["sec-0"]["glossary_terms_ru"] == {"Nick": "Ник"}
    assert "The McGill" not in candidates_inputs["sec-0"]["glossary_terms_ru"]

    assert "Nick" in candidates_inputs["sec-1"]["known_characters"]
    assert "The McGill" in candidates_inputs["sec-1"]["known_characters"]
    assert candidates_inputs["sec-1"]["glossary_terms_ru"] == {
        "Nick": "Ник",
        "The McGill": "Макгилл",
    }

    # 3. Localized name_ru ("Ник") with grounded English source_name ("Nick"), NEVER reverted to "Chocolate Boy" in ch2!
    ch2_view = service.get(book_id, section_id="sec-1")
    assert ch2_view.state == "ready" and ch2_view.selected_chapter is not None
    ch2_moment = ch2_view.selected_chapter.moments[0]
    ch2_char = ch2_moment.character_descriptions[0]
    assert ch2_char.name_ru == "Ник"
    assert prompt_inputs["sec-1"]["participants"]["Subject 1"]["source_name"] == "Nick"
    assert "Chocolate smudge on chin" in ch2_moment.prompt_en
    assert "Chocolate Boy" not in ch2_moment.prompt_en


async def test_mr3a_six_chapter_v2_call_reduction_ge_2x_and_glossary_compliance(
    tmp_path: Path,
) -> None:
    """MR 3a benchmark: honest 6-chapter fixture (42 scenes, 18 chars, 10 locs) drops LLM calls >=2x & obeys glossary."""
    from collections import Counter
    from math import ceil

    from linguary.application.illustration_anchors import format_position_key
    from linguary.application.illustration_context import IllustrationContext
    from linguary.application.illustration_reference import (
        _MAX_EXTRACT_BLOCKS_PER_PAGE,
        _MAX_EXTRACT_SCENE_UNITS_PER_PAGE,
        _MAX_EXTRACT_TARGET_BYTES,
        _pack_extract_section_units,
        _section_extract_units,
        build_alias_candidate_pairs,
    )
    from linguary.domain import glossary_key
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    db = tmp_path / "mr3a_six_ch.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    book_id = "book-mr3a-6ch"
    source_sha = "7" * 64
    conditions_id = "77777777-7777-4777-8777-777777777777"

    recurring_chars: list[tuple[str, str]] = [
        ("Harry Potter", "Гарри Поттер"),
        ("Albus Dumbledore", "Альбус Дамблдор"),
        ("Professor McGonagall", "Профессор Макгонагалл"),
        ("Rubeus Hagrid", "Рубеус Хагрид"),
        ("Mr Dursley", "Мистер Дурсль"),
        ("Mrs Dursley", "Миссис Дурсль"),
        ("Dudley Dursley", "Дадли Дурсль"),
        ("Ron Weasley", "Рон Уизли"),
        ("Hermione Granger", "Гермиона Грейнджер"),
        ("Draco Malfoy", "Драко Малфой"),
        ("Severus Snape", "Северус Снейп"),
        ("Quirinus Quirrell", "Квиринус Квиррелл"),
    ]
    minor_chars = [
        "Mrs Figg", "Piers Polkiss", "Dedalus Diggle",
        "Madam Malkin", "Garrick Ollivander", "Griphook",
    ]
    locations = [
        "Privet Drive", "Leaky Cauldron", "Diagon Alley", "Gringotts", "Platform Nine",
        "Hogwarts Express", "Great Hall", "Cupboard", "London Zoo", "Stone Hut",
    ]
    glossary_ru = dict(recurring_chars)

    sections: list[DocumentSection] = []
    narratives: dict[str, NarrativeAnalysisResponse] = {}
    scenes_per_chapter = 7
    blocks_per_scene = 4

    for ch in range(6):
        sec_id = f"sec-{ch}"
        sec_blocks: list[DocumentBlock] = []
        sec_scenes: list[QuotedSceneResponse] = []
        b_ord = 0
        for sc in range(scenes_per_chapter):
            c1 = recurring_chars[(ch * 2 + sc) % len(recurring_chars)][0]
            c2 = recurring_chars[(ch * 2 + sc + 1) % len(recurring_chars)][0]
            minor = minor_chars[(ch + sc) % len(minor_chars)]
            loc = locations[(ch * 3 + sc) % len(locations)]
            start_bid = f"{sec_id}-b{b_ord}"
            for local_b in range(blocks_per_scene):
                bid = f"{sec_id}-b{b_ord}"
                if local_b == 0:
                    extra = " Nearby, the boy adjusted his glasses." if c1 == "Harry Potter" and sc == 0 else ""
                    text = (
                        f"In {loc}, {c1}, an adult traveler, met {c2}, a quiet scholar, "
                        f"under the tall arches of {loc} during chapter {ch + 1} scene {sc + 1}.{extra}"
                    )
                elif local_b == 1:
                    text = (
                        f"{c1} lifted a brass lantern while {c2} pointed toward the old doorway "
                        f"where {minor} paused beside the stone steps of {loc}."
                    )
                elif local_b == 2:
                    text = (
                        f"Rain tapped against the windows of {loc} as {c1} unfolded a sealed letter "
                        f"and spoke softly to {c2} about the journey ahead."
                    )
                else:
                    text = (
                        f"Shadows lengthened across {loc} while {c1} and {c2} stepped forward "
                        f"into the dim corridor together."
                    )
                sec_blocks.append(
                    DocumentBlock(
                        id=bid, section_id=sec_id, type=BlockType.PARAGRAPH, order=b_ord,
                        text=text, source_reference=SourceReference(f"Text/ch{ch}.xhtml", f"p[{b_ord}]"),
                        support_status=SupportStatus.SUPPORTED,
                    )
                )
                b_ord += 1
            sec_scenes.append(
                QuotedSceneResponse(
                    start_block_id=start_bid, end_block_id=f"{sec_id}-b{b_ord - 1}",
                    summary=f"Сцена {sc + 1} в {loc}", location=loc,
                    participants=(c1, c2),
                )
            )
        sections.append(
            DocumentSection(
                id=sec_id, document_id=book_id, title=f"Chapter {ch + 1}", order=ch,
                source_resource_path=f"Text/ch{ch}.xhtml", blocks=tuple(sec_blocks),
            )
        )
        narratives[sec_id] = NarrativeAnalysisResponse(
            translation_instructions="Естественный русский.",
            chapter_summary=f"Chapter {ch + 1} summary.",
            scenes=tuple(sec_scenes),
        )

    doc = CanonicalDocument(
        id=book_id, metadata=BookMetadata(title="Six Chapter Novel"),
        source_language="en", target_language="ru", sections=tuple(sections),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible", base_url="https://api.openai.com/v1",
            model="gpt-5-mini", api_key="k", staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    epub_six = tmp_path / "six.epub"
    epub_six.write_bytes(b"fake-epub")
    book = BookRecord(
        id=book_id, metadata=doc.metadata, source_language="en", target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW, source_epub_path=str(epub_six),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(id=conditions_id, book_id=book_id, revision=1, payload=cond_payload, created_at=datetime(2026, 12, 27, tzinfo=UTC))
        )
        for idx, (src, ru) in enumerate(recurring_chars):
            tx.glossary.save(
                TermConcept(
                    id=f"c-{idx}", book_id=book_id, type=ConceptType.PERSON,
                    canonical_source_text=src, status=TermStatus.APPROVED,
                    variants=(TermVariant(concept_id=f"c-{idx}", language="ru", text=ru, status=TermStatus.APPROVED),),
                )
            )
        for sec in sections:
            enc = encode_pass(narratives[sec.id])
            enc["input_suggestions"] = []
            enc["input_context"] = {
                "schema_version": 1, "sequential_analysis": False, "parallel_batch": False,
                "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            in_sha = ctx_builder.narrative_input_sha256(
                doc, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}", book_id=book_id, section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE, scope_key="",
                    input_sha256=in_sha, output_sha256=canonical_sha(enc),
                    conditions_id=conditions_id, attempt_id=None, payload=enc,
                )
            )

    calls_by_kind: Counter[LLMResponseKind] = Counter()
    alias_pairs_seen: list[tuple[str, str, str]] = []
    cand_wire_inputs: list[dict[str, Any]] = []
    sel_wire_inputs: list[dict[str, Any]] = []
    all_extracted_v1_like_mentions: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        calls_by_kind[req.kind] += 1
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for unit in data["units"]:
                for blk in unit["blocks"]:
                    text, bid = str(blk["text"]), str(blk["block_id"])
                    if int(blk["block_order"]) % blocks_per_scene == 0:
                        for name, _ in recurring_chars:
                            if name in text:
                                form = IllustrationFormEvidenceDTO(
                                    "human", "person", "adult", TextEvidenceDTO(bid, text, name, 1)
                                )
                                mentions.append(
                                    IllustrationMentionV2DTO(
                                        f"m-{len(mentions)}-{bid}", name, "person", None,
                                        TextEvidenceDTO(bid, text, name, 1), form,
                                    )
                                )
                        if "the boy" in text:
                            mentions.append(
                                IllustrationMentionV2DTO(
                                    f"m-boy-{bid}", "the boy", "person", None,
                                    TextEvidenceDTO(bid, text, "the boy", 1), None,
                                )
                            )
                    elif int(blk["block_order"]) % blocks_per_scene == 1:
                        for m_name in minor_chars:
                            if m_name in text:
                                mentions.append(
                                    IllustrationMentionV2DTO(
                                        f"m-min-{len(mentions)}-{bid}", m_name, "person", None,
                                        TextEvidenceDTO(bid, text, m_name, 1), None,
                                    )
                                )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions = []
            for p in data["pairs"]:
                ln, rn, kind = p["left"]["name"], p["right"]["name"], p["entity_kind"]
                alias_pairs_seen.append((kind, ln, rn))
                verdict = (
                    "same_entity"
                    if (ln == rn or {ln, rn} == {"the boy", "Harry Potter"})
                    else "different"
                )
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], verdict, ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            part = (IllustrationVisualPartDTO(("silhouette",), "Crisp dark coat", "design_assumption", (), "Силуэт"),)
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], part) for c in data["cards"]
                ))
            return IllustrationDesignV2Response(data["form_key"], part)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            cand_wire_inputs.append(data)
            gloss = data.get("glossary_terms_ru", {})
            events = []
            # Pick up to max_candidates blocks from distinct scenes (first block of each 4-block scene).
            for blk in data["blocks"]:
                if int(blk["block_order"]) % blocks_per_scene != 0:
                    continue
                if len(events) >= int(data["max_candidates"]):
                    break
                text, bid = str(blk["text"]), str(blk["block_id"])
                p_names = sorted((n for n, _ in recurring_chars if n in text), key=text.index)[:2]
                ru_p1 = gloss.get(p_names[0], p_names[0])
                ru_p2 = gloss.get(p_names[1], p_names[1])
                events.append(
                    IllustrationCandidateEventV2DTO(
                        event_id=f"ev-{bid}",
                        title_ru=f"Встреча: {ru_p1} и {ru_p2}",
                        event_ru=f"{ru_p1} встречает {ru_p2} под арками.",
                        significance_ru=f"Важная встреча {ru_p1}.",
                        event_kind="encounter",
                        action=TextEvidenceDTO(bid, text, f"met {p_names[1]}", 1),
                        participants=tuple(TextEvidenceDTO(bid, text, n, 1) for n in p_names),
                        location_names=(),
                        insert_after_block_id=bid,
                    )
                )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events), zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            sel_wire_inputs.append(data)
            gloss = data.get("glossary_terms_ru", {})
            cands = data["candidates"]
            chosen = cands[: data["group_cap"]]
            reasons = []
            for c in chosen:
                p0 = c["participant_names"][0]
                ru_p0 = gloss.get(p0, p0)
                reasons.append(IllustrationSelectionReasonDTO(c["candidate_id"], f"Яркий момент с {ru_p0}."))
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(c["candidate_id"] for c in chosen),
                selection_reasons_ru=tuple(reasons),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                action_en="Subject 1 and Subject 2 meet under tall stone arches.",
                staging_en="Balanced two-figure staging in the foreground.",
                setting_en="Dim arched hall with rain-streaked windows.",
                camera_en="Medium eye-level shot.",
                lighting_en="Crisp ink crosshatching and lantern glow.",
                caption_en="Two figures meet under tall stone arches",
            )
        raise AssertionError(req.kind)

    source = IllustrationSource(language_detector=Py3LangidDetector(), source_digest_fn=lambda _p: source_sha)
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)

    async def _noop_sleep(_: float) -> None:
        return None

    ch_svc = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    ref_svc = IllustrationReference(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    coord = IllustrationCoordinator(uow, source=source, plan_reference_scopes=ref_svc.plan_scopes, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    svc = IllustrationService(
        uow, provider_ready_fn=runtime.is_provider_ready, default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot, reconcile_in_tx_fn=coord.reconcile_in_transaction,
    )
    rev = svc.save_settings(
        book_id, expected_revision=0,
        settings=IllustrationSettings(enabled=True, max_per_chapter=3, model_reference="gpt-5-mini", model_prompts="gpt-5-mini"),
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision)
    assert view0.active_generation_id is not None
    await _drain(uow, book_id, ref_svc, ch_svc)

    final_view = svc.get(book_id)
    assert final_view.state == "ready"

    # Compute exact old-profile baseline call count on the IDENTICAL 6-chapter book & mentions!
    with uow.read_transaction() as tx:
        snap = source.snapshot(tx, book_id)
        policy = rev.settings.policy
        sizer = runtime.sizer_for(rev, LLMCallStage.ILLUSTRATION_REFERENCE)
        old_extract_calls = 0
        for entry, sec in zip(snap.entries, sections, strict=True):
            units = _section_extract_units(entry, sec)
            old_pages = _pack_extract_section_units(
                units,
                build_request=lambda pu: IllustrationContext.build_for_kind(
                    kind=LLMResponseKind.ILLUSTRATION_EXTRACT, stage=IllustrationScopeStage.EXTRACT,
                    input_payload={"units": list(pu)}, book_id=book_id, conditions_id=conditions_id, policy=policy,
                ),
                sizer=sizer,
                target_bytes=min(policy.initial_target_bytes, _MAX_EXTRACT_TARGET_BYTES),
                max_units=_MAX_EXTRACT_SCENE_UNITS_PER_PAGE,
                max_blocks=_MAX_EXTRACT_BLOCKS_PER_PAGE,
            )
            old_extract_calls += len(old_pages)
        # Reconstruct exact baseline ALIAS pairs (including locations & without deterministic pre-merge)
        extract_scopes = tx.illustrations.list_scopes(view0.active_generation_id, stage=IllustrationScopeStage.EXTRACT)
        for es in extract_scopes:
            for m in (es.payload or {}).get("mentions", ()):
                all_extracted_v1_like_mentions.append(thaw(m))
        for ch_idx, _sec in enumerate(sections):
            for sc_idx in range(scenes_per_chapter):
                loc = locations[(ch_idx * 3 + sc_idx) % len(locations)]
                all_extracted_v1_like_mentions.append({
                    "mention_key": f"loc-{ch_idx}-{sc_idx}",
                    "name": loc,
                    "entity_kind": "location",
                    "position_key": format_position_key(ch_idx, sc_idx * blocks_per_scene, 0),
                })
        g_links = {glossary_key(src): f"c-{i}" for i, (src, _) in enumerate(recurring_chars)}
        old_alias_pairs = build_alias_candidate_pairs(all_extracted_v1_like_mentions, glossary_links=g_links)
        old_alias_calls = ceil(len(old_alias_pairs) / policy.identity_candidate_page_size)

    old_design_calls = calls_by_kind[LLMResponseKind.ILLUSTRATION_DESIGN]
    old_cand_calls = 6 * scenes_per_chapter  # 1 scope per scene (42)
    old_sel_calls = 6  # at least 1 round per chapter (even conservatively 1 cand/scene)
    old_prompt_calls = calls_by_kind[LLMResponseKind.ILLUSTRATION_PROMPT]
    baseline_total = (
        old_extract_calls + old_alias_calls + old_design_calls + old_cand_calls + old_sel_calls + old_prompt_calls
    )
    new_total = sum(calls_by_kind.values())

    # 1. Verified >=2x total LLM call reduction on the 6-chapter fixture!
    assert baseline_total / new_total >= 2.0, (
        f"Expected >=2x reduction: baseline={baseline_total} vs new={new_total} "
        f"(new breakdown={dict(calls_by_kind)}, old_extract={old_extract_calls}, old_alias={old_alias_calls})"
    )
    assert calls_by_kind[LLMResponseKind.ILLUSTRATION_CANDIDATES] == 6  # 1 batched call per chapter (was 42!)
    assert calls_by_kind[LLMResponseKind.ILLUSTRATION_EXTRACT] == 6     # 1 page/ch (12-scene / 64-block v2 cap; was 24!)

    # 2. ALIAS skipped all locations, exact-name glossary person pairs, and polar Mr vs Mrs conflicts, while keeping anonymous!
    assert all(kind == "person" for kind, _, _ in alias_pairs_seen)
    assert not any({ln, rn} == {"Mr Dursley", "Mrs Dursley"} for _, ln, rn in alias_pairs_seen)
    assert any({ln, rn} == {"the boy", "Harry Potter"} for _, ln, rn in alias_pairs_seen)

    # 3. CANDIDATES and SELECTION both received glossary_terms_ru + scene context, and moments obey glossary 100%!
    assert len(cand_wire_inputs) == 6
    assert all(w.get("glossary_terms_ru") and w.get("known_characters") and w.get("scene_summary") and w.get("location") for w in cand_wire_inputs)
    assert len(sel_wire_inputs) == 6
    assert all(w.get("glossary_terms_ru") for w in sel_wire_inputs)
    approved_ru_values = set(glossary_ru.values())
    for sec in sections:
        ch_view = svc.get(book_id, section_id=sec.id)
        assert ch_view.selected_chapter is not None and ch_view.selected_chapter.state == "ready"
        assert len(ch_view.selected_chapter.moments) == 3
        for moment in ch_view.selected_chapter.moments:
            assert any(ru in moment.title_ru for ru in approved_ru_values)
            assert any(ru in moment.event_ru for ru in approved_ru_values)
            assert any(ru in moment.reason_ru for ru in approved_ru_values)


async def test_mr3a_policy_v2_stops_unfinished_v1_isolates_cache_and_preserves_ready_history(
    tmp_path: Path,
) -> None:
    """MR 3a: policy bump stops unfinished anchors-v1, rejects v1 cache reuse, keeps READY v1 readable in history."""
    from linguary.adapters.db.illustration_models import IllustrationSettingsRow
    from linguary.application.illustrations import stop_unsupported_generation_in_tx
    from linguary.domain.illustrations import ILLUSTRATION_CHARACTER_ANCHORS_POLICY

    assert ILLUSTRATION_CHARACTER_ANCHORS_POLICY == "illustration-character-anchors-v2"

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        base = _ok_extract_and_design(req)
        if base is not None:
            return base
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=(), zero_reason_ru="Тихая сцена.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        raise AssertionError(req.kind)

    _engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(tmp_path, _handler)
    # 1. Create a completed READY generation and downgrade its settings policy_version to anchors-v1.
    v1_view = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    v1_ready_id = v1_view.active_generation_id
    assert v1_ready_id is not None
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"

    with uow.transaction() as tx:
        srow = tx.illustrations._session.get(IllustrationSettingsRow, rev.id)  # type: ignore[attr-defined]
        assert srow is not None
        pay = dict(srow.payload_json)
        pol = dict(pay["policy"])
        pol["policy_version"] = "illustration-character-anchors-v1"
        pay["policy"] = pol
        srow.payload_json = pay
        srow.settings_sha256 = IllustrationSettings.from_payload(pay).sha256()
        tx.illustrations._session.flush()  # type: ignore[attr-defined]

    # 2. Seed an unfinished RUNNING anchors-v1 generation and verify stop_unsupported_generation_in_tx stops it!
    with uow.transaction() as tx:
        tx.illustrations.revoke_generation(book_id, v1_ready_id, reason_code=None)
        # Keep v1_ready_id READY in history for read-only inspection!
        tx.illustrations.update_generation_state(book_id, v1_ready_id, state=IllustrationGenerationState.READY, reason_code=None)
        gen_v1_run, _ = tx.illustrations.create_or_get_generation(
            book_id, settings_id=rev.id, request_key="req-v1-running",
            source_sha256="c" * 64, source_authority={}, requested_sections=("sec-0",),
        )
        gen_v1_run = tx.illustrations.update_generation_state(
            book_id, gen_v1_run.id, state=IllustrationGenerationState.RUNNING
        )
        assert stop_unsupported_generation_in_tx(tx, gen_v1_run) is True
        stopped = tx.illustrations.get_generation(book_id, gen_v1_run.id)
        assert stopped is not None
        assert stopped.state is IllustrationGenerationState.FAILED
        assert stopped.reason_code == IllustrationReasonCode.POLICY_VERSION_UNSUPPORTED.value

    # 3. Start a new anchors-v2 generation: must NOT reuse any anchors-v1 scopes!
    v2_view = await svc.prepare(
        book_id, expected_revision=rev.revision,
        expected_generation_id=gen_v1_run.id, section_id="sec-0", force_new_generation=True,
    )
    v2_id = v2_view.active_generation_id
    assert v2_id is not None and v2_id != v1_ready_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"

    with uow.read_transaction() as tx:
        v2_scopes = tx.illustrations.list_scopes(v2_id)
        assert v2_scopes
        assert all("reused_from_scope_id" not in s.summary for s in v2_scopes)

    # 4. Completed READY anchors-v1 generation stays readable read-only in history!
    hist_view = svc.get(book_id, generation_id=v1_ready_id, section_id="sec-0")
    assert hist_view.is_history is True
    assert hist_view.selected_chapter is not None and hist_view.selected_chapter.state == "ready"


async def test_mr3a_soft_degradation_candidates_prompt_shortlist_generation_ready_and_retry_isolation(
    tmp_path: Path,
) -> None:
    """MR 3a end-to-end: partial CANDIDATES/PROMPT failure degrades gracefully, reaches READY, and retry skips accepted chapters."""
    import pytest

    from linguary.domain.illustrations import IllustrationConflictError

    db = tmp_path / "mr3a_degrade.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    book_id = "book-mr3a-degrade"
    source_sha = "8" * 64
    conditions_id = "88888888-8888-4888-8888-888888888888"

    # Chapter 0: 17 short scenes -> packs into 3 CANDIDATES batches ([0..7], [8..15], [16]) so 1 of 3 can fail!
    sec0_blocks = tuple(
        DocumentBlock(
            id=f"s0-b{i}", section_id="sec-0", type=BlockType.PARAGRAPH, order=i,
            text=f"Alice, a young woman, crossed courtyard {i} with a lantern.",
            source_reference=SourceReference("Text/ch0.xhtml", f"p[{i}]"), support_status=SupportStatus.SUPPORTED,
        )
        for i in range(17)
    )
    # Chapter 1: 2 scenes with Alice (has card) and Ghost (unresolved appearance -> no card, 1 valid moment remains!).
    sec1_blocks = (
        DocumentBlock(
            id="s1-b0", section_id="sec-1", type=BlockType.PARAGRAPH, order=0,
            text="Alice crossed the quiet wooden bridge at dusk.",
            source_reference=SourceReference("Text/ch1.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED,
        ),
        DocumentBlock(
            id="s1-b1", section_id="sec-1", type=BlockType.PARAGRAPH, order=1,
            text="Mysterious Stranger stood in the doorway silently.",
            source_reference=SourceReference("Text/ch1.xhtml", "p[1]"), support_status=SupportStatus.SUPPORTED,
        ),
    )
    # Chapter 2: 1 scene whose sole PROMPT initially fails (0 valid moments -> FAILED), then recovers on retry!
    sec2_blocks = (
        DocumentBlock(
            id="s2-b0", section_id="sec-2", type=BlockType.PARAGRAPH, order=0,
            text="Alice opened the heavy brass gate into the garden.",
            source_reference=SourceReference("Text/ch2.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED,
        ),
    )
    sections = (
        DocumentSection(id="sec-0", document_id=book_id, title="Ch 1", order=0, source_resource_path="Text/ch0.xhtml", blocks=sec0_blocks),
        DocumentSection(id="sec-1", document_id=book_id, title="Ch 2", order=1, source_resource_path="Text/ch1.xhtml", blocks=sec1_blocks),
        DocumentSection(id="sec-2", document_id=book_id, title="Ch 3", order=2, source_resource_path="Text/ch2.xhtml", blocks=sec2_blocks),
    )
    doc = CanonicalDocument(
        id=book_id, metadata=BookMetadata(title="Degradation Novel"),
        source_language="en", target_language="ru", sections=sections,
    )
    app_settings = AppSettings(
        llm=LLMSettings(provider="openai_compatible", base_url="https://api.openai.com/v1", model="gpt-5-mini", api_key="k", staged_analysis=True),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    epub_deg = tmp_path / "deg.epub"
    epub_deg.write_bytes(b"fake-epub")
    book = BookRecord(
        id=book_id, metadata=doc.metadata, source_language="en", target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW, source_epub_path=str(epub_deg),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])

    narr_map = {
        "sec-0": NarrativeAnalysisResponse(
            translation_instructions="Стиль.", chapter_summary="Ch 1.",
            scenes=tuple(
                QuotedSceneResponse(start_block_id=f"s0-b{i}", end_block_id=f"s0-b{i}", summary=f"Двор {i}", location="Двор", participants=("Alice",))
                for i in range(17)
            ),
        ),
        "sec-1": NarrativeAnalysisResponse(
            translation_instructions="Стиль.", chapter_summary="Ch 2.",
            scenes=(
                QuotedSceneResponse(start_block_id="s1-b0", end_block_id="s1-b0", summary="Мост", location="Мост", participants=("Alice",)),
                QuotedSceneResponse(start_block_id="s1-b1", end_block_id="s1-b1", summary="Дверь", location="Дверь", participants=("Mysterious Stranger",)),
            ),
        ),
        "sec-2": NarrativeAnalysisResponse(
            translation_instructions="Стиль.", chapter_summary="Ch 3.",
            scenes=(
                QuotedSceneResponse(start_block_id="s2-b0", end_block_id="s2-b0", summary="Сад", location="Сад", participants=("Alice",)),
            ),
        ),
    }
    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(id=conditions_id, book_id=book_id, revision=1, payload=cond_payload, created_at=datetime(2026, 12, 27, tzinfo=UTC))
        )
        for sec in sections:
            enc = encode_pass(narr_map[sec.id])
            enc["input_suggestions"] = []
            enc["input_context"] = {
                "schema_version": 1, "sequential_analysis": False, "parallel_batch": False,
                "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            in_sha = ctx_builder.narrative_input_sha256(
                doc, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}", book_id=book_id, section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE, scope_key="",
                    input_sha256=in_sha, output_sha256=canonical_sha(enc),
                    conditions_id=conditions_id, attempt_id=None, payload=enc,
                )
            )

    fail_sec2_prompt = {"active": True}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Alice" in text and len(mentions) < 30:
                        form = (
                            IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "a young woman", 1))
                            if "a young woman" in text
                            else None
                        )
                        mentions.append(
                            IllustrationMentionV2DTO(f"m-a-{bid}", "Alice", "person", None, TextEvidenceDTO(bid, text, "Alice", 1), form)
                        )
                    if "Mysterious Stranger" in text:
                        # No form evidence -> triggers APPEARANCE_UNRESOLVED when bound!
                        mentions.append(
                            IllustrationMentionV2DTO(f"m-s-{bid}", "Mysterious Stranger", "person", None, TextEvidenceDTO(bid, text, "Mysterious Stranger", 1), None)
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Slender silhouette", "design_assumption", (), "Силуэт"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            block_ids = [b["block_id"] for b in data["blocks"]]
            # Fail 1 of 3 CANDIDATES batches in sec-0 (the batch containing s0-b8..s0-b15)!
            if "s0-b8" in block_ids:
                raise LLMProviderError("provider error 502", status_code=502)
            events = []
            for blk in data["blocks"]:
                bid, text = blk["block_id"], blk["text"]
                if bid in {"s0-b0", "s0-b3", "s0-b6", "s0-b7", "s0-b16", "s1-b0", "s1-b1", "s2-b0"}:
                    pname = "Mysterious Stranger" if "Mysterious Stranger" in text else "Alice"
                    events.append(
                        IllustrationCandidateEventV2DTO(
                            event_id=f"ev-{bid}", title_ru=f"Кадр {bid}", event_ru=f"Событие в {bid}.",
                            significance_ru=f"Значимость {bid}", event_kind="action",
                            action=TextEvidenceDTO(bid, text, text, 1),
                            participants=(TextEvidenceDTO(bid, text, pname, 1),),
                            location_names=(), insert_after_block_id=bid,
                        )
                    )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events), zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cands = data["candidates"]
            # For sec-0: pick s0-b0, s0-b3, s0-b6 as winners (leaving s0-b7 [conflicts gap<2 with s0-b6!] and s0-b16 in shortlist!).
            chosen = cands[: min(data["group_cap"], len(cands))]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(c["candidate_id"] for c in chosen),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(c["candidate_id"], "Яркий кадр") for c in chosen),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            quote = data["action_evidence"][0]
            # Fail 1 of 3 PROMPT scopes in sec-0 (courtyard 3) -> shortlist must skip s0-b7 (conflict with s0-b6) and promote s0-b16!
            if "courtyard 3" in quote:
                return IllustrationPromptV2Response("Subject 9 bad", "C", "S", "Cam", "Light")
            # Fail sole PROMPT in sec-2 on first pass -> sec-2 fails with 0 valid moments!
            if "brass gate" in quote and fail_sec2_prompt["active"]:
                return IllustrationPromptV2Response("Subject 9 bad", "C", "S", "Cam", "Light")
            return IllustrationPromptV2Response(
                "Subject 1 moves with a lantern", "Centered figure", "Quiet stone yard", "Medium shot", "Crisp shadows",
                caption_en="A figure crosses the quiet stone yard",
            )
        raise AssertionError(req.kind)

    source = IllustrationSource(language_detector=Py3LangidDetector(), source_digest_fn=lambda _p: source_sha)
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)

    async def _noop_sleep(_: float) -> None:
        return None

    ch_svc = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    ref_svc = IllustrationReference(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    coord = IllustrationCoordinator(uow, source=source, plan_reference_scopes=ref_svc.plan_scopes, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    svc = IllustrationService(
        uow, provider_ready_fn=runtime.is_provider_ready, default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot, reconcile_in_tx_fn=coord.reconcile_in_transaction,
    )
    rev = svc.save_settings(
        book_id, expected_revision=0,
        settings=IllustrationSettings(enabled=True, max_per_chapter=3, model_reference="gpt-5-mini", model_prompts="gpt-5-mini"),
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen_id = view0.active_generation_id
    assert gen_id is not None

    await _drain(uow, book_id, ref_svc, ch_svc)

    # After pass 1: sec-0 READY (3 moments: s0-b0, s0-b6, s0-b16 via shortlist skipping conflicting s0-b7!),
    # sec-1 READY (1 moment: s1-b0 after s1-b1 failed APPEARANCE_UNRESOLVED with empty shortlist!),
    # sec-2 FAILED (0 valid moments), generation FAILED.
    v_mid = svc.get(book_id)
    assert v_mid.state == "failed"
    headers_mid = {h.section_id: h for h in v_mid.chapter_headers}
    assert headers_mid["sec-0"].state == "ready" and headers_mid["sec-0"].moment_count == 3
    assert headers_mid["sec-1"].state == "ready" and headers_mid["sec-1"].moment_count == 1
    assert headers_mid["sec-2"].state == "failed"

    sec0_view = svc.get(book_id, section_id="sec-0")
    assert sec0_view.selected_chapter is not None
    sec0_blocks_picked = [m.anchors[0].block_id for m in sec0_view.selected_chapter.moments]
    assert sec0_blocks_picked == ["s0-b0", "s0-b6", "s0-b16"]  # s0-b3 replaced by s0-b16; s0-b7 skipped by diversity!

    # Retry MUST requeue ONLY sec-2's failed PROMPT scope — NEVER sec-0's degraded FAILED CANDIDATES/PROMPT scopes!
    fail_sec2_prompt["active"] = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    with uow.read_transaction() as tx:
        pending_scopes = [
            s for s in tx.illustrations.list_scopes(gen_id, state=IllustrationScopeState.PENDING)
            if s.stage is not IllustrationScopeStage.CHAPTER
        ]
        assert len(pending_scopes) == 1
        assert pending_scopes[0].section_id == "sec-2"
        assert pending_scopes[0].stage is IllustrationScopeStage.PROMPT
        # sec-0's degraded FAILED scopes remain persisted untouched as FAILED (with reason_code),
        # while their tasks in processing_tasks were superseded cleanly by _accept_chapter_plan!
        sec0_failed = tx.illustrations.list_scopes(gen_id, state=IllustrationScopeState.FAILED, section_id="sec-0")
        assert {s.stage for s in sec0_failed} == {IllustrationScopeStage.CANDIDATES, IllustrationScopeStage.PROMPT}
        assert all(s.reason_code for s in sec0_failed)
        sec0_failed_ids = {s.id for s in sec0_failed}
        sec0_failed_tasks = [t for t in tx.tasks.list_for_book(book_id) if t.scope_id in sec0_failed_ids]
        assert sec0_failed_tasks and all(t.status is TaskStatus.SUPERSEDED for t in sec0_failed_tasks)

    await _drain(uow, book_id, ref_svc, ch_svc)

    # Entire generation is now READY both in DB and in IllustrationView (service.get), and retry raises NOTHING_TO_RETRY!
    with uow.read_transaction() as tx:
        gen_final = tx.illustrations.get_generation(book_id, gen_id)
        assert gen_final is not None and gen_final.state is IllustrationGenerationState.READY
    final_view = svc.get(book_id)
    assert final_view.state == "ready"
    assert final_view.reason_code is None
    assert "retry" not in final_view.allowed_actions
    assert all(h.state == "ready" for h in final_view.chapter_headers)

    # Idempotent prepare succeeds; retry raises NOTHING_TO_RETRY!
    await svc.prepare(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    with pytest.raises(IllustrationConflictError) as exc_info:
        await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    assert exc_info.value.reason_code == IllustrationReasonCode.NOTHING_TO_RETRY.value


async def test_mr3a_retry_reselects_recovered_candidates_after_empty_selection_and_appearance_unresolved(
    tmp_path: Path,
) -> None:
    """Blocker #2 regression: retry after partial CANDIDATES failure re-runs SELECTION with recovered candidates."""
    db = tmp_path / "mr3a_retry_reselect.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    book_id = "book-mr3a-reselect"
    source_sha = "9" * 64
    conditions_id = "99999999-9999-4999-8999-999999999999"

    # Both sections have 9 scenes -> pack into 2 CANDIDATES batches ([0..7], [8]).
    sec0_blocks = tuple(
        DocumentBlock(
            id=f"s0-b{i}", section_id="sec-0", type=BlockType.PARAGRAPH, order=i,
            text=f"Alice, a young woman, lit lantern {i} along the corridor.",
            source_reference=SourceReference("Text/ch0.xhtml", f"p[{i}]"), support_status=SupportStatus.SUPPORTED,
        )
        for i in range(9)
    )
    sec1_blocks = tuple(
        DocumentBlock(
            id=f"s1-b{i}", section_id="sec-1", type=BlockType.PARAGRAPH, order=i,
            text=(
                "Mysterious Stranger lingered silently by the dark arch."
                if i == 8
                else f"Alice opened heavy oak door {i} in the tower."
            ),
            source_reference=SourceReference("Text/ch1.xhtml", f"p[{i}]"), support_status=SupportStatus.SUPPORTED,
        )
        for i in range(9)
    )
    sections = (
        DocumentSection(id="sec-0", document_id=book_id, title="Ch 1", order=0, source_resource_path="Text/ch0.xhtml", blocks=sec0_blocks),
        DocumentSection(id="sec-1", document_id=book_id, title="Ch 2", order=1, source_resource_path="Text/ch1.xhtml", blocks=sec1_blocks),
    )
    doc = CanonicalDocument(
        id=book_id, metadata=BookMetadata(title="Retry Reselect Novel"),
        source_language="en", target_language="ru", sections=sections,
    )
    app_settings = AppSettings(
        llm=LLMSettings(provider="openai_compatible", base_url="https://api.openai.com/v1", model="gpt-5-mini", api_key="k", staged_analysis=True),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    epub_f = tmp_path / "reselect.epub"
    epub_f.write_bytes(b"fake-epub")
    book = BookRecord(
        id=book_id, metadata=doc.metadata, source_language="en", target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW, source_epub_path=str(epub_f),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])
    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(
            BookConditions(id=conditions_id, book_id=book_id, revision=1, payload=cond_payload, created_at=datetime(2026, 12, 27, tzinfo=UTC))
        )
        for sec in sections:
            narr = NarrativeAnalysisResponse(
                translation_instructions="Стиль.", chapter_summary=sec.title,
                scenes=tuple(
                    QuotedSceneResponse(
                        start_block_id=b.id, end_block_id=b.id, summary=f"Сцена {b.order}", location="Зал",
                        participants=("Mysterious Stranger",) if "Mysterious Stranger" in b.text else ("Alice",),
                    )
                    for b in sec.blocks
                ),
            )
            enc = encode_pass(narr)
            enc["input_suggestions"] = []
            enc["input_context"] = {
                "schema_version": 1, "sequential_analysis": False, "parallel_batch": False,
                "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [],
                "prompts_version": prompts_version,
            }
            in_sha = ctx_builder.narrative_input_sha256(
                doc, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}", book_id=book_id, section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE, scope_key="",
                    input_sha256=in_sha, output_sha256=canonical_sha(enc),
                    conditions_id=conditions_id, attempt_id=None, payload=enc,
                )
            )

    fail_first_batch = {"active": True}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Alice" in text and bid in {"s0-b0", "s0-b8", "s1-b0"}:
                        form = (
                            IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "a young woman", 1))
                            if "a young woman" in text
                            else None
                        )
                        mentions.append(IllustrationMentionV2DTO(f"m-a-{bid}", "Alice", "person", None, TextEvidenceDTO(bid, text, "Alice", 1), form))
                    if "Mysterious Stranger" in text:
                        mentions.append(IllustrationMentionV2DTO(f"m-s-{bid}", "Mysterious Stranger", "person", None, TextEvidenceDTO(bid, text, "Mysterious Stranger", 1), None))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Slender coat", "design_assumption", (), "Силуэт"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            bids = [b["block_id"] for b in data["blocks"]]
            if fail_first_batch["active"] and ("s0-b0" in bids or "s1-b0" in bids):
                raise LLMProviderError("temporary 502", status_code=502)
            events = []
            for blk in data["blocks"]:
                bid, text = blk["block_id"], blk["text"]
                if bid in {"s0-b0", "s0-b8", "s1-b0", "s1-b8"}:
                    pname = "Mysterious Stranger" if "Mysterious Stranger" in text else "Alice"
                    events.append(
                        IllustrationCandidateEventV2DTO(
                            event_id=f"ev-{bid}", title_ru=f"Кадр {bid}", event_ru=f"Событие {bid}.",
                            significance_ru=f"Значимость {bid}", event_kind="action",
                            action=TextEvidenceDTO(bid, text, text, 1),
                            participants=(TextEvidenceDTO(bid, text, pname, 1),),
                            location_names=(), insert_after_block_id=bid,
                        )
                    )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events), zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cands = data["candidates"]
            # Scenario A (sec-0): reject weak s0-b8 when alone; pick strong s0-b0 once recovered!
            if data["section_id"] == "sec-0":
                strong = [c for c in cands if "s0-b0" in c["title_ru"]]
                if not strong:
                    return IllustrationSelectionResponse(selected_candidate_ids=(), selection_reasons_ru=(), zero_reason_ru="Слабый кадр.")
                return IllustrationSelectionResponse(
                    selected_candidate_ids=(strong[0]["candidate_id"],),
                    selection_reasons_ru=(IllustrationSelectionReasonDTO(strong[0]["candidate_id"], "Сильный кадр"),),
                )
            # Scenario B (sec-1): pick Alice (s1-b0) when available, otherwise pick Stranger (s1-b8 -> APPEARANCE_UNRESOLVED).
            preferred = [c for c in cands if "s1-b0" in c["title_ru"]] or cands[:1]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(preferred[0]["candidate_id"],),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(preferred[0]["candidate_id"], "Ключевой кадр"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                "Subject 1 acts", "Centered", "Stone hall", "Medium shot", "Crisp ink",
                caption_en="Alice stands inside the stone hall",
            )
        raise AssertionError(req.kind)

    source = IllustrationSource(language_detector=Py3LangidDetector(), source_digest_fn=lambda _p: source_sha)
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)

    async def _noop_sleep(_: float) -> None:
        return None

    ch_svc = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    ref_svc = IllustrationReference(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    coord = IllustrationCoordinator(uow, source=source, plan_reference_scopes=ref_svc.plan_scopes, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    svc = IllustrationService(
        uow, provider_ready_fn=runtime.is_provider_ready, default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot, reconcile_in_tx_fn=coord.reconcile_in_transaction,
    )
    rev = svc.save_settings(
        book_id, expected_revision=0,
        settings=IllustrationSettings(enabled=True, max_per_chapter=2, model_reference="gpt-5-mini", model_prompts="gpt-5-mini"),
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen_id = view0.active_generation_id
    assert gen_id is not None

    await _drain(uow, book_id, ref_svc, ch_svc)
    mid = svc.get(book_id)
    assert mid.state == "failed"
    mid_headers = {h.section_id: h for h in mid.chapter_headers}
    assert mid_headers["sec-0"].state == "failed"
    assert mid_headers["sec-1"].state == "failed"

    # Retry recovers b000 in both sections -> fresh SELECTION runs and produces real moments (NOT 0 moments / stuck FAILED)!
    fail_first_batch["active"] = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    await _drain(uow, book_id, ref_svc, ch_svc)

    final_view = svc.get(book_id)
    assert final_view.state == "ready"
    for sid, expected_bid in (("sec-0", "s0-b0"), ("sec-1", "s1-b0")):
        sec_view = svc.get(book_id, section_id=sid)
        assert sec_view.selected_chapter is not None and sec_view.selected_chapter.state == "ready"
        assert len(sec_view.selected_chapter.moments) == 1
        assert sec_view.selected_chapter.moments[0].anchors[0].block_id == expected_bid
    with uow.read_transaction() as tx:
        assert has_unfinished_illustration_work(tx, book_id) is False


async def test_mr3a_retry_after_all_prompts_and_shortlist_fail_skips_orphan_shortlist_and_reaches_ready(
    tmp_path: Path,
) -> None:
    """Blocker #3 regression: when W1+W2+S1 fail and recover on retry, early W1+W2 success skips S1 with 0 wasted LLM calls."""
    from linguary.domain import TaskStatus

    prompt_quotes_after_retry: list[str] = []
    phase = {"pass": 1}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if bid in {"sec0-b0", "sec0-b1"}:
                        mentions.append(
                            IllustrationMentionV2DTO(
                                f"m-a-{bid}", "Alice", "person", None,
                                TextEvidenceDTO(bid, text, "Alice", 1),
                                IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "Alice", 1)),
                            )
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Dark coat", "design_assumption", (), "Плащ"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            events = []
            for blk in data["blocks"]:
                bid, text = blk["block_id"], blk["text"]
                if bid in {"sec0-b0", "sec0-b3", "sec0-b6"}:
                    events.append(
                        IllustrationCandidateEventV2DTO(
                            event_id=f"ev-{bid}", title_ru=f"Событие {bid}", event_ru=f"Алиса в {bid}.",
                            significance_ru=f"Важный момент {bid}", event_kind="action",
                            action=TextEvidenceDTO(bid, text, text, 1),
                            participants=(TextEvidenceDTO(bid, text, "Alice", 1),),
                            location_names=(), insert_after_block_id=bid,
                        )
                    )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events), zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cands = data["candidates"]
            # Winners: W1 (sec0-b0) & W2 (sec0-b3); shortlist runner-up: S1 (sec0-b6).
            winners = [c for c in cands if "sec0-b0" in c["title_ru"] or "sec0-b3" in c["title_ru"]]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(c["candidate_id"] for c in winners),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(c["candidate_id"], "Яркий кадр") for c in winners),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            quote = data["action_evidence"][0]
            if phase["pass"] == 1:
                raise LLMProviderError("provider 502 on pass 1", status_code=502)
            prompt_quotes_after_retry.append(quote)
            return IllustrationPromptV2Response(
                "Subject 1 crosses", "Centered", "Courtyard", "Medium shot", "Crisp ink",
                caption_en="A figure crosses the stone courtyard",
            )
        raise AssertionError(req.kind)

    _engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler, sec0_scenes=7
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen_id = view0.active_generation_id
    assert gen_id is not None

    # Pass 1: W1, W2, and promoted S1 all fail PROMPT -> 0 valid moments -> FAILED!
    await _drain(uow, book_id, ref, ch)
    with uow.read_transaction() as tx:
        p_failed = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")
        assert len(p_failed) == 3
        assert all(s.state is IllustrationScopeState.FAILED for s in p_failed)
    assert svc.get(book_id).state == "failed"

    # Pass 2: retry recovers W1+W2 -> CHAPTER accepts early, S1 becomes SKIPPED, task SUPERSEDED, 0 LLM calls on S1!
    phase["pass"] = 2
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    with uow.read_transaction() as tx:
        s1_scope_before = next(
            s for s in tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")
            if "scene 6" in str(s.summary.get("request_input", {}))
        )
        s1_task_before = tx.tasks.get(s1_scope_before.task_id) if s1_scope_before.task_id else None
        assert s1_task_before is not None

    await _drain(uow, book_id, ref, ch)

    # DB=READY, View="ready", has_unfinished_illustration_work=False, S1=SKIPPED, 0 LLM calls on S1!
    assert len(prompt_quotes_after_retry) == 2
    assert all("scene 6" not in q for q in prompt_quotes_after_retry)
    with uow.read_transaction() as tx:
        gen_final = tx.illustrations.get_generation(book_id, gen_id)
        assert gen_final is not None and gen_final.state is IllustrationGenerationState.READY
        assert has_unfinished_illustration_work(tx, book_id) is False
        s1_scope_after = tx.illustrations.get_scope(s1_scope_before.id)
        assert s1_scope_after is not None and s1_scope_after.state is IllustrationScopeState.SKIPPED
        s1_task_after = tx.tasks.get(s1_task_before.id)
        assert s1_task_after is not None and s1_task_after.status is TaskStatus.SUPERSEDED
    final_view = svc.get(book_id, section_id="sec-0")
    assert final_view.state == "ready"
    assert final_view.selected_chapter is not None and len(final_view.selected_chapter.moments) == 2

    # Even invoking S1's task manually after chapter acceptance exits before claim_scope with 0 extra LLM calls!
    await ch.run_task(s1_task_before)
    assert len(prompt_quotes_after_retry) == 2


async def test_per_stage_model_routing_provenance_and_selective_scope_reuse(
    tmp_path: Path,
) -> None:
    """MR 1B: all 6 stages route to per-stage models with synced provenance and selective cache invalidation."""
    seen_calls: list[tuple[LLMResponseKind, str | None]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        assigned = req.call_context.assigned_model if req.call_context is not None else None
        seen_calls.append((req.kind, assigned))
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if bid == "sec0-b0":
                        mentions.append(
                            IllustrationMentionV2DTO(
                                "m-alice-0", "Alice", "person", None,
                                TextEvidenceDTO(bid, text, "Alice", 1),
                                IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "Alice", 1)),
                            )
                        )
                    elif bid == "sec0-b1":
                        mentions.append(
                            IllustrationMentionV2DTO(
                                "m-alice-1", "young woman", "person", "Alice",
                                TextEvidenceDTO(bid, text, "young woman", 1),
                                IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "young woman", 1)),
                            )
                        )
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), "Dark wool cloak", "design_assumption", (), "Плащ"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            events = []
            for blk in data["blocks"]:
                bid, text = blk["block_id"], blk["text"]
                if bid in {"sec0-b0", "sec0-b1", "sec0-b2"}:
                    events.append(
                        IllustrationCandidateEventV2DTO(
                            event_id=f"ev-{bid}", title_ru=f"Событие {bid}", event_ru=f"Алиса в {bid}.",
                            significance_ru=f"Ключевой кадр {bid}", event_kind="action",
                            action=TextEvidenceDTO(bid, text, text, 1),
                            participants=(TextEvidenceDTO(bid, text, "Alice", 1),),
                            location_names=(), insert_after_block_id=bid,
                        )
                    )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events), zero_reason_ru=None,
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            first = data["candidates"][0]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(first["candidate_id"],),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(first["candidate_id"], "Главный кадр"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                "Subject 1 walks", "Centered", "Stone courtyard", "Medium shot", "Crisp ink",
                caption_en="Alice walks through the courtyard",
            )
        raise AssertionError(req.kind)

    engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev0 = _setup_two_chapter_app(
        tmp_path, _handler, sec0_scenes=3
    )
    stage_expected = {
        IllustrationScopeStage.EXTRACT.value: "m-extract",
        IllustrationScopeStage.ALIAS.value: "m-alias",
        IllustrationScopeStage.DESIGN.value: "m-design",
        IllustrationScopeStage.CANDIDATES.value: "m-candidates",
        IllustrationScopeStage.SELECTION.value: "m-selection",
        IllustrationScopeStage.PROMPT.value: "m-prompt",
    }
    rev1 = svc.save_settings(
        book_id,
        expected_revision=rev0.revision,
        settings=IllustrationSettings(
            enabled=True,
            max_per_chapter=1,
            model_reference="m-ref-fallback",
            model_prompts="m-prompts-fallback",
            model_extract="m-extract",
            model_alias="m-alias",
            model_design="m-design",
            model_candidates="m-candidates",
            model_selection="m-selection",
            model_prompt="m-prompt",
        ),
    )
    view1 = await svc.prepare(book_id, expected_revision=rev1.revision, section_id="sec-0")
    gen1_id = view1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"

    kind_to_expected = {
        LLMResponseKind.ILLUSTRATION_EXTRACT: "m-extract",
        LLMResponseKind.ILLUSTRATION_ALIAS: "m-alias",
        LLMResponseKind.ILLUSTRATION_DESIGN: "m-design",
        LLMResponseKind.ILLUSTRATION_CANDIDATES: "m-candidates",
        LLMResponseKind.ILLUSTRATION_SELECTION: "m-selection",
        LLMResponseKind.ILLUSTRATION_PROMPT: "m-prompt",
    }
    assert set(k for k, _ in seen_calls) == set(kind_to_expected.keys())
    for kind, assigned in seen_calls:
        assert assigned == kind_to_expected[kind]

    # Verify illustration_attempts.request_meta["model"] and llm_calls.model match per-stage model 100%!
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT a.id, s.stage, a.request_meta_json "
                "FROM illustration_attempts a "
                "JOIN illustration_scopes s ON s.id = a.scope_id "
                "WHERE s.generation_id = :gid"
            ),
            {"gid": gen1_id},
        ).all()
    assert len(rows) >= 6
    attempt_stage_by_id: dict[str, str] = {}
    for aid, st, meta_raw in rows:
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
        assert meta["model"] == stage_expected[st]
        attempt_stage_by_id[aid] = st
    assert set(attempt_stage_by_id.values()) == set(stage_expected.keys())

    with uow.read_transaction() as tx:
        logged_calls = tx.llm_calls.list_for_book(book_id)
    assert len(logged_calls) == len(rows)
    for call in logged_calls:
        assert call.attempt_id in attempt_stage_by_id
        assert call.model == stage_expected[attempt_stage_by_id[call.attempt_id]]

    # Generation 2: change ONLY model_prompt -> EXTRACT/ALIAS/DESIGN/CANDIDATES/SELECTION reuse cache,
    # while CHAPTER fingerprint + PROMPT invalidate and call the new model_prompt!
    seen_calls.clear()
    rev2 = svc.save_settings(
        book_id,
        expected_revision=rev1.revision,
        settings=IllustrationSettings(
            enabled=True,
            max_per_chapter=1,
            model_reference="m-ref-fallback",
            model_prompts="m-prompts-fallback",
            model_extract="m-extract",
            model_alias="m-alias",
            model_design="m-design",
            model_candidates="m-candidates",
            model_selection="m-selection",
            model_prompt="m-prompt-v2",
        ),
    )
    view2 = await svc.prepare(book_id, expected_revision=rev2.revision, section_id="sec-0")
    assert view2.active_generation_id is not None and view2.active_generation_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert seen_calls == [(LLMResponseKind.ILLUSTRATION_PROMPT, "m-prompt-v2")]


async def test_mr1_legacy_design_retry_recovers_via_assumption_skips_old_cache_and_keeps_confirmed_fact(
    tmp_path: Path,
) -> None:
    """MR 1: retry of a persisted pre-MR1 DESIGN scope skips old cache, rejects fake source_fact, recovers via assumption, and preserves confirmed registry fact."""
    from linguary.adapters.db.illustration_models import IllustrationScopeRow

    design_requests: list[dict[str, Any]] = []
    phase = {"mode": "fail_initial"}

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            facts = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if bid == "sec0-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a0", "Alice", "person", None, TextEvidenceDTO(bid, text, "Alice", 1),
                            IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "a young woman", 1)),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            "f-sil", "m-a0", "permanent", "Стройная молодая женщина", "Compact slender woman",
                            ("silhouette",), "set", TextEvidenceDTO(bid, text, "a young woman", 1),
                        ))
                    elif bid == "sec1-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a1", "young woman", "person", "Alice", TextEvidenceDTO(bid, text, "young woman", 1), None,
                        ))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            design_requests.append(data)
            if phase["mode"] == "fail_initial":
                # Fail initial activation so we can mutate the persisted scope to pre-MR1 legacy format.
                return IllustrationDesignV2Response(
                    data["form_key"],
                    (IllustrationVisualPartDTO(("silhouette",), "Alice walks", "design_assumption", (), "Невалидно"),),
                )
            # On retry attempt 1: send opposite text as fake source_fact referencing legacy descriptionless f1 -> rejected.
            if not req.repair_turns:
                return IllustrationDesignV2Response(
                    data["form_key"],
                    (IllustrationVisualPartDTO(("silhouette",), "Huge broad giant", "source_fact", ("f1",), None),),
                )
            # On retry repair turn: recover via design_assumption (with common noun "woman") -> accepted!
            return IllustrationDesignV2Response(
                data["form_key"],
                (
                    IllustrationVisualPartDTO(("silhouette",), "Small woman silhouette", "design_assumption", (), "Силуэт женщины"),
                    IllustrationVisualPartDTO(("face",), "Calm gentle features", "design_assumption", (), "Черты лица"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id="ev-0", title_ru="Алиса во дворе", event_ru="Алиса идёт по двору.",
                    significance_ru="Ключевая сцена", event_kind="action",
                    action=TextEvidenceDTO(blk["block_id"], blk["text"], blk["text"], 1),
                    participants=(TextEvidenceDTO(blk["block_id"], blk["text"], "Alice", 1),),
                    location_names=(), insert_after_block_id=blk["block_id"],
                ),),
                zero_reason_ru=None,
                covered_source_unit_ids=(blk["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Сильный кадр"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                "Subject 1 walks forward", "Centered", "Stone courtyard", "Medium shot", "Soft ink light",
                caption_en="A woman crosses the quiet courtyard",
            )
        raise AssertionError(req.kind)

    _engine, uow, source, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler, policy=IllustrationPolicy(max_repair_turns=2, max_calls_per_scope_activation=3),
    )
    view0 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen_id = view0.active_generation_id
    assert gen_id is not None
    await _drain(uow, book_id, ref, ch)

    # Check failed status is visible on GET when attempts are exhausted.
    failed_view = svc.get(book_id, section_id="sec-0")
    assert failed_view.state == "failed"
    assert failed_view.reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    assert failed_view.registry_progress.state == "failed"
    assert failed_view.registry_progress.reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    assert "retry" in failed_view.allowed_actions

    # Mutate persisted DESIGN scope into a pre-MR1 legacy request (no card_rules_version, descriptionless set f1)
    # AND seed an older revoked generation with an ACCEPTED old-rules card sharing the same legacy input_sha256!
    legacy_sha = "e" * 64
    with uow.transaction() as tx:
        design_scope = tx.illustrations.list_scopes(gen_id, stage=IllustrationScopeStage.DESIGN)[0]
        row = tx.illustrations._session.get(IllustrationScopeRow, design_scope.id)
        assert row is not None
        legacy_summary = dict(row.summary_json)
        legacy_summary.pop("card_rules_version", None)
        legacy_summary["entity_names"] = ["Alice", "young woman", "woman"]
        legacy_req = dict(legacy_summary["request_input"])
        legacy_req["facts"] = [{"fact_id": "f1", "slots": ["silhouette"], "operation": "set"}]
        legacy_summary["request_input"] = legacy_req
        row.input_sha256 = legacy_sha
        row.summary_json = legacy_summary

        # Seed an older generation's accepted old-rules card with the EXACT same legacy_sha (must be skipped on retry!).
        snap = source.snapshot(tx, book_id)
        old_gen = tx.illustrations.get_generation(book_id, gen_id)
        assert old_gen is not None
        from linguary.adapters.db.illustration_models import IllustrationGenerationRow
        stale_gen_id = str(uuid4())
        now = datetime.now(UTC)
        tx.illustrations._session.add(IllustrationGenerationRow(
            id=stale_gen_id, book_id=book_id, generation_number=99, settings_id=rev.id,
            request_key="legacy-old-cache-gen", source_sha256=snap.source_sha256 or "",
            source_authority_json=thaw(snap.source_authority or {}), requested_sections_json=["sec-0"],
            state=IllustrationGenerationState.REVOKED.value, reason_code="settings_changed",
            created_at=now, updated_at=now,
        ))
        tx.illustrations._session.flush()
        tx.illustrations.upsert_scopes(stale_gen_id, [IllustrationScopeSpec(
            stage=IllustrationScopeStage.DESIGN, scope_key=design_scope.scope_key,
            input_sha256=legacy_sha, state=IllustrationScopeState.ACCEPTED,
            summary=legacy_summary, output_sha256="f" * 64,
            payload={
                "schema_version": 2, "entity_id": legacy_summary["entity_id"], "form_key": legacy_req["form_key"],
                "family": legacy_req["family"], "age_band": legacy_req["age_band"], "form_class_en": legacy_req["form_class_en"],
                "design_cutoff_position_key": legacy_summary["design_cutoff_position_key"],
                "parts": [{"slots": ["silhouette"], "description_en": "Stale bad cached text", "origin": "source_fact",
                           "fact_ids": [legacy_summary["fact_aliases"]["f1"]], "assumption_ru": None}],
                "visual_anchor_en": "Stale bad cached text.",
            },
        )])

    # Retry active generation via real service: skips old-rules cache, preserves legacy request, rejects fake source_fact,
    # recovers via design_assumption, and chapter assembly gives priority to the confirmed registry fact!
    design_requests.clear()
    phase["mode"] = "retry_recover"
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    await _drain(uow, book_id, ref, ch)

    assert len(design_requests) == 2  # attempt 1 rejected fake source_fact; attempt 2 accepted design_assumption
    assert design_requests[0]["facts"] == [{"fact_id": "f1", "slots": ["silhouette"], "operation": "set"}]
    ready_view = svc.get(book_id, section_id="sec-0")
    assert ready_view.state == "ready"
    assert ready_view.selected_chapter is not None and ready_view.selected_chapter.state == "ready"
    moment = ready_view.selected_chapter.moments[0]
    assert "Compact slender woman" in moment.prompt_en
    assert "Calm gentle features" in moment.prompt_en
    assert "Huge broad giant" not in moment.prompt_en
    assert "Stale bad cached text" not in moment.prompt_en
    sil_part = next(p for p in moment.character_descriptions[0].parts if p.slots == ("silhouette",))
    assert sil_part.origin == "source_fact" and sil_part.sources


async def test_mr1_design_late_unsafe_set_excludes_stale_clear_in_request_and_resolves_chapter(
    tmp_path: Path,
) -> None:
    """MR 1: skipping a late unsafe set omits stale earlier clear from serialized DESIGN request and resolves chapter cleanly."""
    seen_design_requests: list[dict[str, Any]] = []

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions = []
            facts = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if bid == "sec0-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a0", "Alice", "person", None, TextEvidenceDTO(bid, text, "Alice", 1),
                            IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "scene 0", 1)),
                        ))
                        # Earlier clear on headwear ("Alice"), later unsafe set on headwear leaking proper name "Alice"!
                        facts.append(IllustrationFactV2DTO(
                            "f-clear-hat", "m-a0", "permanent", "Без шляпы", "No hat",
                            ("headwear",), "clear", TextEvidenceDTO(bid, text, "Alice", 1),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            "f-set-hat", "m-a0", "permanent", "Шляпа Алисы", "Alice wears a wool hood",
                            ("headwear",), "set", TextEvidenceDTO(bid, text, "walks through courtyard", 1),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            "f-sil", "m-a0", "permanent", "Стройная", "Slender woman",
                            ("silhouette",), "set", TextEvidenceDTO(bid, text, "a young woman", 1),
                        ))
                    elif bid == "sec1-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a1", "Alice", "person", None, TextEvidenceDTO(bid, text, "Alice", 1), None,
                        ))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ()) for p in data["pairs"])
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            seen_design_requests.append(data)
            sil_fid = next(f["fact_id"] for f in data["facts"] if f["slots"] == ["silhouette"])
            # Would FAIL validation if stale clear(headwear) had leaked into DESIGN request!
            return IllustrationDesignV2Response(
                data["form_key"],
                (
                    IllustrationVisualPartDTO(("silhouette",), "Slender woman", "source_fact", (sil_fid,), None),
                    IllustrationVisualPartDTO(("headwear",), "Simple cloth hood", "design_assumption", (), "Капюшон"),
                ),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id="ev-0", title_ru="Двор", event_ru="Алиса идёт по двору.",
                    significance_ru="Сцена", event_kind="action",
                    action=TextEvidenceDTO(blk["block_id"], blk["text"], blk["text"], 1),
                    participants=(TextEvidenceDTO(blk["block_id"], blk["text"], "Alice", 1),),
                    location_names=(), insert_after_block_id=blk["block_id"],
                ),),
                zero_reason_ru=None,
                covered_source_unit_ids=(blk["source_unit_id"],),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Кадр"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                "Subject 1 walks", "Centered", "Courtyard", "Medium shot", "Daylight",
                caption_en="A woman crosses the stone courtyard",
            )
        raise AssertionError(req.kind)

    _engine, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(tmp_path, _handler)
    await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    await _drain(uow, book_id, ref, ch)

    # Serialized DESIGN request must NOT contain stale clear(headwear) or unsafe set(headwear).
    assert len(seen_design_requests) == 1
    assert [f["slots"] for f in seen_design_requests[0]["facts"]] == [["silhouette"]]

    view = svc.get(book_id, section_id="sec-0")
    assert view.state == "ready"
    assert view.selected_chapter is not None
    prompt = view.selected_chapter.moments[0].prompt_en
    assert "Slender woman" in prompt
    assert "Alice wears a wool hood" in prompt
    assert "No hat" not in prompt


async def test_mr1_design_fingerprint_reuses_warm_card_and_matches_cold_after_glossary_change(
    tmp_path: Path,
) -> None:
    """MR 1: warm runs reuse verified v2 cards (plan & claim), while changing an approved glossary name matches cold run."""
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant

    def _make_handler(design_calls: list[int]) -> Callable[[LLMRequest[Any], int], Any]:
        def _handler(req: LLMRequest[Any], _n: int) -> Any:
            if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
                design_calls.append(1)
                data = json.loads(req.input_text)
                return IllustrationDesignV2Response(
                    data["form_key"],
                    (IllustrationVisualPartDTO(("silhouette",), "Slender figure", "design_assumption", (), "Силуэт Элис"),),
                )
            base = _ok_extract_and_design(req)
            if base is not None:
                return base
            data = json.loads(req.input_text)
            if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
                return IllustrationCandidatesV2Response(
                    scene_id=data["scene_id"], events=(), zero_reason_ru="Тихо.",
                    covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
                )
            raise AssertionError(req.kind)
        return _handler

    warm_design_calls: list[int] = []
    _e, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path / "warm", _make_handler(warm_design_calls),
    )
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-alice", book_id=book_id, type=ConceptType.PERSON, canonical_source_text="Alice",
            status=TermStatus.APPROVED,
            variants=(TermVariant(concept_id="c-alice", language="ru", text="Алиса", status=TermStatus.APPROVED),),
        ))

    # Gen 1 (cold): "Элис" is not yet an approved glossary name -> card accepted with 1 DESIGN call.
    v1 = await svc.prepare(book_id, expected_revision=rev.revision, section_id="sec-0")
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert len(warm_design_calls) == 1

    # Gen 2 (warm, glossary unchanged): reuses verified card at planning time with 0 DESIGN calls.
    v2 = await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen1_id,
        section_id="sec-0", force_new_generation=True,
    )
    gen2_id = v2.active_generation_id
    assert gen2_id is not None and gen2_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert len(warm_design_calls) == 1
    with uow.read_transaction() as tx:
        g2_design = tx.illustrations.list_scopes(gen2_id, stage=IllustrationScopeStage.DESIGN)[0]
        assert "reused_from_scope_id" in g2_design.summary

    # Verify reuse on claim as well: a PENDING compatible DESIGN scope accepts without calling LLM.
    with uow.transaction() as tx:
        g1_design = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.DESIGN)[0]
        from linguary.adapters.db.illustration_models import IllustrationScopeRow
        row = tx.illustrations._session.get(IllustrationScopeRow, g2_design.id)
        assert row is not None
        row.state = IllustrationScopeState.PENDING.value
        row.payload_json = None
        row.output_sha256 = None
        row.summary_json = {k: v for k, v in row.summary_json.items() if k != "reused_from_scope_id"}
        tx.illustrations._session.flush()
        from linguary.application.illustrations import dispatch_scope_task
        task = dispatch_scope_task(
            tx, tx.illustrations.get_scope(g2_design.id),  # type: ignore[arg-type]
            generation_id=gen2_id, task_type=TaskType.PREPARE_ILLUSTRATION_REFERENCE,
            id_factory=lambda: str(uuid4()), book_id=book_id,
        )
    await ref.run_task(task)
    assert len(warm_design_calls) == 1
    with uow.read_transaction() as tx:
        reclaimed = tx.illustrations.get_scope(g2_design.id)
        assert reclaimed is not None and reclaimed.state is IllustrationScopeState.ACCEPTED
        assert reclaimed.summary.get("reused_from_scope_id") == g1_design.id

    # Now update approved glossary translation to "Элис" -> warm Gen 3 MUST invalidate cache and match cold run!
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-alice", book_id=book_id, type=ConceptType.PERSON, canonical_source_text="Alice",
            status=TermStatus.APPROVED,
            variants=(TermVariant(concept_id="c-alice", language="ru", text="Элис", status=TermStatus.APPROVED),),
        ))
    warm_design_calls.clear()
    await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen2_id,
        section_id="sec-0", force_new_generation=True,
    )
    await _drain(uow, book_id, ref, ch)
    warm_after = svc.get(book_id, section_id="sec-0")

    # Cold run on a fresh DB with the exact same approved glossary name "Элис".
    cold_design_calls: list[int] = []
    _ec, uow_c, _sc, _rtc, ref_c, ch_c, _cc, svc_c, bid_c, rev_c = _setup_two_chapter_app(
        tmp_path / "cold", _make_handler(cold_design_calls),
    )
    with uow_c.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-alice", book_id=bid_c, type=ConceptType.PERSON, canonical_source_text="Alice",
            status=TermStatus.APPROVED,
            variants=(TermVariant(concept_id="c-alice", language="ru", text="Элис", status=TermStatus.APPROVED),),
        ))
    await svc_c.prepare(bid_c, expected_revision=rev_c.revision, section_id="sec-0")
    await _drain(uow_c, bid_c, ref_c, ch_c)
    cold_after = svc_c.get(bid_c, section_id="sec-0")

    assert warm_after.state == cold_after.state == "failed"
    assert warm_after.reason_code == cold_after.reason_code == IllustrationReasonCode.MODEL_OUTPUT_INVALID.value
    assert warm_after.registry_progress.state == cold_after.registry_progress.state == "failed"
    assert len(warm_design_calls) == len(cold_design_calls) == 2  # 1 initial + max_repair_turns=1


async def test_mr2_alias_reduction_preserves_participants_hot_retry_and_reused_different_verdicts(
    tmp_path: Path,
) -> None:
    """MR 2 E2E: verified narrative PERSON pre-merge + generic cross-chapter pruning preserves participants, hot retry, and reused different verdicts."""
    from linguary.application.illustration_dto import (
        IllustrationAliasDecisionDTO,
        IllustrationAliasResponse,
        IllustrationCandidateEventV2DTO,
        IllustrationCandidatesV2Response,
        IllustrationDesignV2Response,
        IllustrationExtractV2Response,
        IllustrationFactV2DTO,
        IllustrationFormEvidenceDTO,
        IllustrationMentionV2DTO,
        IllustrationPromptV2Response,
        IllustrationSelectionReasonDTO,
        IllustrationSelectionResponse,
        IllustrationVisualPartDTO,
        TextEvidenceDTO,
    )
    from linguary.application.llm_dto import GlossaryCandidateResponse
    from linguary.application.ports.llm import LLMProviderError
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.illustrations import IllustrationRegistryKind

    alias_pairs_seen: list[tuple[str, str]] = []
    alias_calls = 0
    fail_alias = True  # Exhaust first activation so svc.retry() exercises explicit hot retry!

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal alias_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid, text = str(blk["block_id"]), str(blk["text"])
                    if "Professor McGonagall" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-pm-{bid}", "Professor McGonagall", "person", None,
                            TextEvidenceDTO(bid, text, "Professor McGonagall", 1),
                            IllustrationFormEvidenceDTO("human", "woman", "adult", TextEvidenceDTO(bid, text, "Professor McGonagall", 1)),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            f"f-pm-{bid}", f"m-pm-{bid}", "permanent", "Тугой пучок чёрных волос", "Black hair in a tight bun",
                            ("hair",), "set", TextEvidenceDTO(bid, text, "tight bun", 1),
                        ))
                    elif "McGonagall" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-m-{bid}", "McGonagall", "person", None, TextEvidenceDTO(bid, text, "McGonagall", 1), None,
                        ))
                    if "Vernon Dursley" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-vd-{bid}", "Vernon Dursley", "person", None,
                            TextEvidenceDTO(bid, text, "Vernon Dursley", 1),
                            IllustrationFormEvidenceDTO("human", "man", "adult", TextEvidenceDTO(bid, text, "Vernon Dursley", 1)),
                        ))
                    if "Uncle Vernon" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-uv-{bid}", "Uncle Vernon", "person", None, TextEvidenceDTO(bid, text, "Uncle Vernon", 1), None,
                        ))
                    if "Mr Dursley" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-mr-{bid}", "Mr Dursley", "person", None, TextEvidenceDTO(bid, text, "Mr Dursley", 1), None,
                        ))
                    if "Mrs Dursley" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-mrs-{bid}", "Mrs Dursley", "person", None, TextEvidenceDTO(bid, text, "Mrs Dursley", 1), None,
                        ))
                    if "the boy" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-boy-{bid}", "the boy", "person", None, TextEvidenceDTO(bid, text, "the boy", 1), None,
                        ))
                    if "Harry Potter" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-hp-{bid}", "Harry Potter", "person", None,
                            TextEvidenceDTO(bid, text, "Harry Potter", 1),
                            IllustrationFormEvidenceDTO("human", "boy", "child", TextEvidenceDTO(bid, text, "Harry Potter", 1)),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            f"f-hp-{bid}", f"m-hp-{bid}", "permanent", "Растрёпанные тёмные волосы", "Untidy dark hair",
                            ("hair",), "set", TextEvidenceDTO(bid, text, "untidy dark hair", 1),
                        ))
                    elif "Harry" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-h-{bid}", "Harry", "person", None, TextEvidenceDTO(bid, text, "Harry", 1), None,
                        ))
                    if "John" in text:
                        mentions.append(IllustrationMentionV2DTO(
                            f"m-j-{bid}", "John", "person", None, TextEvidenceDTO(bid, text, "John", 1), None,
                        ))
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            alias_calls += 1
            if fail_alias:
                raise LLMProviderError("temporary 503", status_code=503)
            decisions = []
            for p in data["pairs"]:
                ln, rn = p["left"]["name"], p["right"]["name"]
                alias_pairs_seen.append((ln, rn))
                verdict = "same_entity" if {ln, rn} == {"the boy", "Harry Potter"} else "different"
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], verdict, ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            def _card_parts(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                parts: list[IllustrationVisualPartDTO] = [
                    IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
                    for f in card.get("facts", ()) if f.get("operation") == "set" and f.get("description_en")
                ]
                if "silhouette" not in {s for p in parts for s in p.slots}:
                    parts.append(IllustrationVisualPartDTO(("silhouette",), "Clear silhouette", "design_assumption", (), "Силуэт"))
                return tuple(parts)
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], _card_parts(c)) for c in data["cards"]
                ))
            return IllustrationDesignV2Response(data["form_key"], _card_parts(data))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            text = str(blk["text"])
            if "McGonagall spoke to Harry" in text:
                return IllustrationCandidatesV2Response(
                    scene_id=data["scene_id"],
                    events=(
                        IllustrationCandidateEventV2DTO(
                            event_id="ev-1", title_ru="Встреча", event_ru="Макгонагалл и Гарри у двери",
                            significance_ru="Ключевой момент", event_kind="action",
                            action=TextEvidenceDTO(blk["block_id"], text, "McGonagall spoke to Harry as the boy listened", 1),
                            participants=(
                                TextEvidenceDTO(blk["block_id"], text, "McGonagall", 1),
                                TextEvidenceDTO(blk["block_id"], text, "Harry", 1),
                                TextEvidenceDTO(blk["block_id"], text, "the boy", 1),
                            ),
                            location_names=(), insert_after_block_id=blk["block_id"],
                        ),
                    ),
                    zero_reason_ru=None,
                    covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
                )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=(), zero_reason_ru="Тихо.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cands = data["candidates"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(c["candidate_id"] for c in cands[:1]),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(c["candidate_id"], "Важный момент.") for c in cands[:1]),
                rejected_reasons_ru=(), zero_reason_ru=None,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                action_en="Subject 1 speaks with Subject 2 in the hall.",
                staging_en="Two figures facing each other in the foreground.",
                setting_en="Stone corridor with tall arched windows.",
                camera_en="Medium eye-level shot.",
                lighting_en="Crisp ink crosshatching from window light.",
                caption_en="A teacher speaks with a boy",
            )
        raise AssertionError(req.kind)

    narr0_cands = (
        GlossaryCandidateResponse("Harry Potter", ConceptType.PERSON, "Гарри Поттер", 0.95, False),
        GlossaryCandidateResponse("Professor McGonagall", ConceptType.PERSON, "Профессор Макгонагалл", 0.95, False),
        GlossaryCandidateResponse("Vernon Dursley", ConceptType.PERSON, "Вернон Дурсль", 0.95, False),
        GlossaryCandidateResponse("Petunia Dursley", ConceptType.PERSON, "Петуния Дурсль", 0.95, False),
    )
    narr1_cands = (
        GlossaryCandidateResponse("Harry", ConceptType.PERSON, "Гарри", 0.95, False),
        GlossaryCandidateResponse("McGonagall", ConceptType.PERSON, "Макгонагалл", 0.95, False),
        GlossaryCandidateResponse("Uncle Vernon", ConceptType.PERSON, "Дядя Вернон", 0.95, False),
    )
    _e, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path,
        _handler,
        sec0_text="Harry Potter had untidy dark hair while Professor McGonagall wore a tight bun near Vernon Dursley, Petunia Dursley, Mr Dursley, Mrs Dursley, John, and the boy.",
        sec1_text="McGonagall spoke to Harry as the boy listened near Uncle Vernon, Mr Dursley, Mrs Dursley, and John.",
        narr0_candidates=narr0_cands,
        narr1_candidates=narr1_cands,
        sec0_participants=("Harry Potter", "Professor McGonagall"),
        sec1_participants=("McGonagall", "Harry"),
        sec0_summary="Harry Potter meets Professor McGonagall near Vernon Dursley and Petunia Dursley.",
        sec1_summary="McGonagall speaks to Harry near Uncle Vernon.",
    )
    # Seed partial TermConcept (Mr/Mrs Dursley) alongside verified narrative.glossary_candidates (PERSON).
    with uow.transaction() as tx:
        for cid, src, ru in (
            ("c-mr", "Mr Dursley", "Мистер Дурсль"),
            ("c-mrs", "Mrs Dursley", "Миссис Дурсль"),
        ):
            tx.glossary.save(TermConcept(
                id=cid, book_id=book_id, type=ConceptType.PERSON, canonical_source_text=src,
                status=TermStatus.APPROVED, variants=(TermVariant(cid, "ru", ru, status=TermStatus.APPROVED),),
            ))

    # Cold run: ALIAS fails first activation -> mutate term_concepts -> svc.retry() hot retry succeeds
    # keeping pinned deterministic links + different verdicts + full participant resolution!
    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)
    failed_v1 = svc.get(book_id)
    assert failed_v1.state == "failed" and failed_v1.reason_code == IllustrationReasonCode.PROVIDER_ERROR.value

    # Mutate term_concepts before hot retry: add "John" as PERSON (must NOT merge John#1 and John#2!).
    with uow.transaction() as tx:
        tx.glossary.save(TermConcept(
            id="c-john", book_id=book_id, type=ConceptType.PERSON, canonical_source_text="John",
            status=TermStatus.APPROVED, variants=(TermVariant("c-john", "ru", "Джон", status=TermStatus.APPROVED),),
        ))

    fail_alias = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen1_id)
    await _drain(uow, book_id, ref, ch)

    final_v1 = svc.get(book_id, section_id="sec-1")
    assert final_v1.state == "ready"
    assert final_v1.selected_chapter is not None and final_v1.selected_chapter.state == "ready"
    assert len(final_v1.selected_chapter.moments) == 1  # McGonagall, Harry, and "the boy" all resolved without participant_unresolved!

    # Verify ALIAS never got consolidated pairs, cross-chapter generic "the boy <-> the boy", or polar Mr vs Mrs conflicts,
    # while John vs John went to ALIAS and stayed distinct via "different"!
    assert not any({ln, rn} == {"Professor McGonagall", "McGonagall"} for ln, rn in alias_pairs_seen)
    assert not any({ln, rn} == {"Harry Potter", "Harry"} for ln, rn in alias_pairs_seen)
    assert not any({ln, rn} == {"Vernon Dursley", "Uncle Vernon"} for ln, rn in alias_pairs_seen)
    assert not any(ln == rn == "the boy" for ln, rn in alias_pairs_seen)
    assert not any({ln, rn} == {"Mr Dursley", "Mrs Dursley"} for ln, rn in alias_pairs_seen)
    assert any(ln == rn == "John" for ln, rn in alias_pairs_seen)
    with uow.read_transaction() as tx:
        ents1, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.ENTITY)
        p1 = [item.raw_payload() for item in ents1]
        assert sum(1 for p in p1 if p["canonical_name"] == "John") == 2
        assert sum(1 for p in p1 if p["canonical_name"] == "Mr Dursley") == 1
        assert sum(1 for p in p1 if p["canonical_name"] == "Mrs Dursley") == 1
        assert sum(1 for p in p1 if p["canonical_name"] == "Professor McGonagall" and p["mention_count"] == 2) == 1
        assert sum(1 for p in p1 if p["canonical_name"] == "Vernon Dursley" and p["mention_count"] == 2) == 1

    # Remove the extra "John" TermConcept so Gen 2 produces the exact same ALIAS batch input_sha256 and reuses Gen 1's accepted ALIAS scope!
    with uow.transaction() as tx:
        from sqlalchemy import delete
        from linguary.adapters.db.models import TermConceptRow
        tx.illustrations._session.execute(delete(TermConceptRow).where(TermConceptRow.id == "c-john"))
        tx.illustrations._session.flush()

    # Warm Gen 2 (force_new_generation): reuses Gen 1's accepted ALIAS scope via find_reusable_scope with 0 new ALIAS calls
    # AND preserves all "different" verdicts (John != John, Mr Dursley != Mrs Dursley)!
    alias_calls_before_gen2 = alias_calls
    v2 = await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True,
    )
    gen2_id = v2.active_generation_id
    assert gen2_id is not None and gen2_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert alias_calls == alias_calls_before_gen2  # 0 new ALIAS LLM calls!
    with uow.read_transaction() as tx:
        g2_alias = tx.illustrations.list_scopes(gen2_id, stage=IllustrationScopeStage.ALIAS)
        assert g2_alias and all("reused_from_scope_id" in s.summary for s in g2_alias)
        ents2, _ = tx.illustrations.query_registry_items(gen2_id, kind=IllustrationRegistryKind.ENTITY)
        p2 = [item.raw_payload() for item in ents2]
        assert sum(1 for p in p2 if p["canonical_name"] == "John") == 2
        assert sum(1 for p in p2 if p["canonical_name"] == "Mr Dursley") == 1
        assert sum(1 for p in p2 if p["canonical_name"] == "Mrs Dursley") == 1
        assert sum(1 for p in p2 if p["canonical_name"] == "Professor McGonagall" and p["mention_count"] == 2) == 1


async def test_mr3_end_to_end_two_characters_adjacent_scenes_clothing_and_reuse(
    tmp_path: Path,
) -> None:
    """MR 3 E2E via IllustrationService.prepare + worker: cold run confirms state_change clothing persists across
    scenes while episodic expires, empty clothing slots stay isolated across two subjects, and warm run reuses
    verified card + PROMPT scopes by fingerprint."""
    sec0_text = "Leo put on a black school robe while Maya wore striped pyjamas in the compartment."
    sec1_text = "Leo and Maya stepped onto the stone platform side by side."

    prompt_calls = 0
    design_calls = 0

    def _ev(blk: Mapping[str, Any], excerpt: str) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, 1)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal prompt_calls, design_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "sec0-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-l0", "Leo", "person", None, _ev(blk, "Leo"),
                                                     IllustrationFormEvidenceDTO("human", "boy", "child", _ev(blk, "Leo"))),
                            IllustrationMentionV2DTO("m-m0", "Maya", "person", None, _ev(blk, "Maya"),
                                                     IllustrationFormEvidenceDTO("human", "girl", "child", _ev(blk, "Maya"))),
                        ])
                        facts.extend([
                            IllustrationFactV2DTO("f-l-robe", "m-l0", "state_change", "Чёрная школьная мантия",
                                                  "Black school robe", ("upper", "lower"), "set", _ev(blk, "black school robe")),
                            IllustrationFactV2DTO("f-m-pj", "m-m0", "episodic", "Полосатая пижама",
                                                  "Striped pyjamas", ("upper", "lower"), "set", _ev(blk, "striped pyjamas")),
                        ])
                    elif bid == "sec1-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-l1", "Leo", "person", None, _ev(blk, "Leo"), None),
                            IllustrationMentionV2DTO("m-m1", "Maya", "person", None, _ev(blk, "Maya"), None),
                        ])
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(
                        p["pair_id"],
                        "same_entity" if p["left"]["name"] == p["right"]["name"] else "different",
                        (),
                    )
                    for p in data["pairs"]
                )
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            design_calls += 1
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(
                        c["card_id"], c["form_key"],
                        (IllustrationVisualPartDTO(("silhouette",), "Slender boy frame" if c.get("form_class_en") == "boy" else "Tall girl frame", "design_assumption", (), "Силуэт"),),
                    )
                    for c in data["cards"]
                ))
            desc = "Slender boy frame" if data.get("form_class_en") == "boy" else "Tall girl frame"
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), desc, "design_assumption", (), "Силуэт"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Сцена", event_ru="Лео и Майя рядом.",
                    significance_ru="Ключевой кадр", event_kind="action",
                    action=_ev(blk, str(blk["text"])),
                    participants=(_ev(blk, "Leo"), _ev(blk, "Maya")),
                    location_names=(), insert_after_block_id=str(blk["block_id"]),
                ),),
                zero_reason_ru=None,
                covered_source_unit_ids=(str(blk["source_unit_id"]),),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_calls += 1
        # Verify composition repair triggers if model leaks clothing onto empty-slot Subject 2!
        if not req.repair_turns and prompt_calls == 2:
            return IllustrationPromptV2Response(
                "Subject 2 in black robes walks beside Subject 1", "Side by side",
                "Stone platform", "Medium shot", "Evening lantern light",
                caption_en="Two children walk along the platform",
            )
        return IllustrationPromptV2Response(
            "Subject 1 and Subject 2 step forward together", "Side by side",
            "Stone platform", "Medium shot", "Evening lantern light",
            caption_en="Two children walk along the platform",
        )

    _e, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler,
        sec0_text=sec0_text, sec1_text=sec1_text,
        sec0_participants=("Leo", "Maya"), sec1_participants=("Leo", "Maya"),
    )

    # Gen 1 (cold run): full pipeline EXTRACT -> ALIAS -> DESIGN -> CHAPTER -> PROMPT.
    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)

    ch0 = svc.get(book_id, section_id="sec-0").selected_chapter
    ch1 = svc.get(book_id, section_id="sec-1").selected_chapter
    assert ch0 is not None and ch0.state == "ready"
    assert ch1 is not None and ch1.state == "ready"
    assert "Subject 1 (boy, child): Slender boy frame, Black school robe. Subject 2 (girl, child): Tall girl frame, Striped pyjamas." in ch0.moments[0].prompt_en
    assert "Subject 1 (boy, child): Slender boy frame, Black school robe. Subject 2 (girl, child): Tall girl frame." in ch1.moments[0].prompt_en
    assert "Striped pyjamas" not in ch1.moments[0].prompt_en
    assert "Subject 2 in black robes" not in ch1.moments[0].prompt_en
    assert design_calls == 1
    assert prompt_calls == 3  # 1 for ch0 + 2 for ch1 (attempt 1 rejected clothing leak, attempt 2 accepted!)

    # Gen 2 (warm run via force_new_generation): reuses EXTRACT, DESIGN cards, CHAPTER/PROMPT with 0 new DESIGN or PROMPT calls!
    v2 = await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True,
    )
    gen2_id = v2.active_generation_id
    assert gen2_id is not None and gen2_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert design_calls == 1
    assert prompt_calls == 3
    with uow.read_transaction() as tx:
        g2_design = tx.illustrations.list_scopes(gen2_id, stage=IllustrationScopeStage.DESIGN)
        assert g2_design and all("reused_from_scope_id" in s.summary for s in g2_design)


async def test_mr9a_chapter_cache_invalidation_prompt_reuse_and_active_retry_consistency(
    tmp_path: Path,
) -> None:
    """MR 9A E2E: pre-MR9A accepted plan stays viewable as-is; force_new_generation with the same registry
    misses stale CHAPTER cache via appearance_rules_version, recomputes without clear text (preserving
    independent lower & persistent mark), reuses unchanged PROMPT scopes, warms CHAPTER cache for Gen 3,
    and retrying a persisted pre-MR9A active-generation PROMPT scope preserves request/result consistency."""
    from sqlalchemy import update

    from linguary.adapters.db.illustration_models import IllustrationScopeRow
    from linguary.application.illustration_source import compute_chapter_fingerprint
    from linguary.domain.illustrations import IllustrationRegistryKind

    sec0_text = "Alice stood quietly in the courtyard holding a lantern."
    sec1_text = "Alice took off her wide hat in dark wool trousers with a fresh scar."

    prompt_calls_by_section: list[str] = []
    fail_sec1_prompt = False

    def _ev(blk: Mapping[str, Any], excerpt: str) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, 1)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "sec0-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a0", "Alice", "person", None, _ev(blk, "Alice"),
                            IllustrationFormEvidenceDTO("human", "woman", "adult", _ev(blk, "Alice")),
                        ))
                        facts.append(IllustrationFactV2DTO(
                            "f-a-hat", "m-a0", "permanent", "Широкая шляпа", "Wide felt hat",
                            ("headwear",), "set", _ev(blk, "Alice"),
                        ))
                    elif bid == "sec1-b0":
                        mentions.append(IllustrationMentionV2DTO(
                            "m-a1", "Alice", "person", None, _ev(blk, "Alice"), None,
                        ))
                        facts.extend([
                            IllustrationFactV2DTO(
                                "f-a-clear-hat", "m-a1", "state_change", "Без шляпы", "No hat",
                                ("headwear",), "clear", _ev(blk, "took off her wide hat"),
                            ),
                            IllustrationFactV2DTO(
                                "f-a-trousers", "m-a1", "state_change", "Тёмные шерстяные брюки",
                                "Dark wool trousers", ("lower",), "set", _ev(blk, "dark wool trousers"),
                            ),
                            IllustrationFactV2DTO(
                                "f-a-scar", "m-a1", "state_change", "Свежий шрам",
                                "Fresh temple scar", ("mark",), "set", _ev(blk, "fresh scar"),
                            ),
                        ])
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(
                decisions=tuple(
                    IllustrationAliasDecisionDTO(p["pair_id"], "same_entity", ())
                    for p in data["pairs"]
                )
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            parts: list[IllustrationVisualPartDTO] = [
                IllustrationVisualPartDTO(("silhouette",), "Slender upright frame", "design_assumption", (), "Силуэт"),
            ]
            for f in data.get("facts", ()):
                if f.get("operation") == "set" and f.get("description_en"):
                    parts.append(
                        IllustrationVisualPartDTO(
                            tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None,
                        )
                    )
            return IllustrationDesignV2Response(data["form_key"], tuple(parts))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Кадр", event_ru="Алиса в сцене.",
                    significance_ru="Важный момент", event_kind="action",
                    action=_ev(blk, str(blk["text"])),
                    participants=(_ev(blk, "Alice"),),
                    location_names=(), insert_after_block_id=str(blk["block_id"]),
                ),),
                zero_reason_ru=None,
                covered_source_unit_ids=(str(blk["source_unit_id"]),),
                complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=(cid,),
                selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Ключевой кадр"),),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        is_sec1 = "dark wool trousers" in json.dumps(data)
        sec_tag = "sec-1" if is_sec1 else "sec-0"
        prompt_calls_by_section.append(sec_tag)
        if is_sec1 and fail_sec1_prompt:
            raise LLMProviderError("temporary 503", status_code=503)
        return IllustrationPromptV2Response(
            "Subject 1 stands quietly", "Centered", "Stone hall", "Medium shot", "Soft lantern light",
            caption_en="Alice stands quietly in the hall",
        )

    _e, uow, source, runtime, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler,
        sec0_text=sec0_text, sec1_text=sec1_text,
        sec0_participants=("Alice",), sec1_participants=("Alice",),
    )

    # Gen 1: run full pipeline and then rewrite Gen 1's CHAPTER + sec-1 PROMPT into pre-MR9A cache state
    # (legacy chapter input_sha256 without appearance_rules_version, and literal "No hat" in sec-1).
    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)
    assert prompt_calls_by_section == ["sec-0", "sec-1"]

    with uow.read_transaction() as tx:
        snap = source.snapshot(tx, book_id)
        gen1 = tx.illustrations.get_generation(book_id, gen1_id)
        assert gen1 is not None and gen1.registry_sha256 is not None
        g1_chapters = {
            s.section_id: s for s in tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.CHAPTER)
        }
        g1_p1 = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        stale_ch1_pay = thaw(g1_chapters["sec-1"].payload)
        stale_ch1_pay["moments"][0]["prompt_en"] = stale_ch1_pay["moments"][0]["prompt_en"].replace(
            "Dark wool trousers", "Dark wool trousers, No hat",
        )
        stale_ch1_pay["moments"][0]["character_descriptions"][0]["description_en"] = (
            "Slender upright frame, Dark wool trousers, No hat, Fresh temple scar."
        )
        stale_p1_pay = thaw(g1_p1.payload)
        stale_p1_pay["prompt_en"] = stale_ch1_pay["moments"][0]["prompt_en"]
        stale_p1_sum = thaw(g1_p1.summary)
        stale_p1_sum["characters"][0]["description_en"] = stale_ch1_pay["moments"][0]["character_descriptions"][0]["description_en"]
        stale_p1_sum["request_input"]["characters"][0]["description_en"] = stale_ch1_pay["moments"][0]["character_descriptions"][0]["description_en"]
        stale_p1_sha = canonical_sha({
            "stage": IllustrationScopeStage.PROMPT.value,
            "request_input": stale_p1_sum["request_input"],
            "model_prompts": rev.settings.model_for_stage(IllustrationScopeStage.PROMPT),
            "route_id": runtime.route_id(),
            "style": rev.settings.style,
            "policy": rev.settings.policy.to_payload(),
        })
        legacy_ch_fps = {
            e.section_id: compute_chapter_fingerprint(
                e, registry_sha256=gen1.registry_sha256,
                policy_payload=rev.settings.policy.to_payload(),
                model_prompts=rev.settings.model_prompts or "",
                route_id=runtime.route_id(), style=rev.settings.style,
                max_per_chapter=rev.settings.max_per_chapter,
            )
            for e in snap.entries if not e.skipped
        }

    with uow._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == g1_chapters["sec-0"].id)
            .values(input_sha256=legacy_ch_fps["sec-0"])
        )
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == g1_chapters["sec-1"].id)
            .values(input_sha256=legacy_ch_fps["sec-1"], payload_json=stale_ch1_pay)
        )
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == g1_p1.id)
            .values(input_sha256=stale_p1_sha, payload_json=stale_p1_pay, summary_json=stale_p1_sum)
        )
        session.commit()

    # 1. Existing pre-MR9A accepted plan remains viewable as-is before starting a new generation.
    pre_view = svc.get(book_id, section_id="sec-1")
    assert pre_view.state == "ready"
    assert pre_view.selected_chapter is not None
    assert "No hat" in pre_view.selected_chapter.moments[0].prompt_en

    # 2. Prepare Gen 2 (force_new_generation=True) with the SAME registry:
    #    - misses pre-MR9A CHAPTER cache on BOTH chapters (appearance_rules_version=2),
    #    - reuses sec-0 PROMPT (unchanged appearance -> 0 new PROMPT calls for sec-0!),
    #    - recomputes sec-1 PROMPT cleanly without "No hat" and without "Wide felt hat",
    #    - preserves independent lower ("wool trousers") and persistent mark ("Fresh temple scar").
    prompt_calls_by_section.clear()
    v2 = await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True,
    )
    gen2_id = v2.active_generation_id
    assert gen2_id is not None and gen2_id != gen1_id
    await _drain(uow, book_id, ref, ch)

    assert prompt_calls_by_section == ["sec-1"]  # sec-0 PROMPT reused; only changed sec-1 recomputed!
    v2_sec0 = svc.get(book_id, section_id="sec-0").selected_chapter
    v2_sec1 = svc.get(book_id, section_id="sec-1").selected_chapter
    assert v2_sec0 is not None and "Wide felt hat" in v2_sec0.moments[0].prompt_en
    assert v2_sec1 is not None and v2_sec1.state == "ready"
    p1_clean = v2_sec1.moments[0].prompt_en
    assert "No hat" not in p1_clean
    assert "Wide felt hat" not in p1_clean
    assert "wool trousers" in p1_clean
    assert "Fresh temple scar" in p1_clean
    with uow.read_transaction() as tx:
        gen2 = tx.illustrations.get_generation(book_id, gen2_id)
        assert gen2 is not None and gen2.registry_sha256 == gen1.registry_sha256
        g2_p0 = tx.illustrations.list_scopes(gen2_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-0")[0]
        assert g2_p0.summary.get("reused_from_scope_id") is not None

    # 3. Gen 3 (warm post-MR9A force_new_generation): hits Gen 2's CHAPTER cache -> 0 new PROMPT calls!
    prompt_calls_by_section.clear()
    v3 = await svc.prepare(
        book_id, expected_revision=rev.revision, expected_generation_id=gen2_id, force_new_generation=True,
    )
    gen3_id = v3.active_generation_id
    assert gen3_id is not None and gen3_id != gen2_id
    await _drain(uow, book_id, ref, ch)
    assert prompt_calls_by_section == []
    with uow.read_transaction() as tx:
        g3_ch1 = tx.illustrations.list_scopes(gen3_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        assert g3_ch1.summary.get("reused") is True

    # 4. Active generation retry preserves request/result consistency for a persisted pre-MR9A PROMPT scope
    #    even when that persisted scope contained pre-MR9A clear text (and its CHAPTER stays under legacy hash).
    fail_sec1_prompt = True
    _e2, uow2, src2, rt2, ref2, ch2, _c2, svc2, bid2, rev2 = _setup_two_chapter_app(
        tmp_path / "retry_consistency", _handler,
        sec0_text=sec0_text, sec1_text=sec1_text,
        sec0_participants=("Alice",), sec1_participants=("Alice",),
    )
    vr = await svc2.prepare(bid2, expected_revision=rev2.revision, section_id="sec-1")
    gen_r_id = vr.active_generation_id
    assert gen_r_id is not None
    await _drain(uow2, bid2, ref2, ch2)
    assert svc2.get(bid2, section_id="sec-1").state == "failed"

    # Mutate the failed PROMPT scope + pending CHAPTER scope into a pre-MR9A persisted state where
    # pre-MR9A persisted "No hat." referencing the clear fact in the PROMPT request + characters.
    with uow2.read_transaction() as tx:
        snap_r = src2.snapshot(tx, bid2)
        gen_r = tx.illustrations.get_generation(bid2, gen_r_id)
        assert gen_r is not None and gen_r.registry_sha256 is not None
        p_fail = tx.illustrations.list_scopes(gen_r_id, stage=IllustrationScopeStage.PROMPT, section_id="sec-1")[0]
        ch_pend = tx.illustrations.list_scopes(gen_r_id, stage=IllustrationScopeStage.CHAPTER, section_id="sec-1")[0]
        alice_card = tx.illustrations.query_registry_items(gen_r_id, kind=IllustrationRegistryKind.DESIGN)[0][0]
        alice_ent_id = alice_card.entity_id
        assert alice_ent_id is not None
        fact_items_r, _ = tx.illustrations.query_registry_items(gen_r_id, kind=IllustrationRegistryKind.FACT)
        clear_fact_item = next(
            fi for fi in fact_items_r if fi.raw_payload().get("operation") == "clear"
        )
        clear_fid = clear_fact_item.item_key
        legacy_p_sum = thaw(p_fail.summary)
        legacy_p_sum["characters"] = [{
            **legacy_p_sum["characters"][0],
            "entity_id": alice_ent_id,
            "description_en": "No hat.",
            "visual_anchor_en": "No hat.",
            "fact_ids": [clear_fid],
            "parts": [{"slots": ["headwear"], "description_en": "No hat", "origin": "source_fact", "fact_ids": [clear_fid], "assumption_ru": None, "sources": []}],
        }]
        legacy_p_sum["request_input"]["characters"] = [{
            "entity_id": alice_ent_id,
            "name_en": "Alice",
            "description_en": "No hat.",
        }]
        legacy_p_sha = canonical_sha({
            "stage": IllustrationScopeStage.PROMPT.value,
            "request_input": legacy_p_sum["request_input"],
            "model_prompts": rev2.settings.model_for_stage(IllustrationScopeStage.PROMPT),
            "route_id": rt2.route_id(),
            "style": rev2.settings.style,
            "policy": rev2.settings.policy.to_payload(),
        })
        e_sec1 = next(e for e in snap_r.entries if e.section_id == "sec-1")
        legacy_ch1_sha = compute_chapter_fingerprint(
            e_sec1, registry_sha256=gen_r.registry_sha256,
            policy_payload=rev2.settings.policy.to_payload(),
            model_prompts=rev2.settings.model_prompts or "",
            route_id=rt2.route_id(), style=rev2.settings.style,
            max_per_chapter=rev2.settings.max_per_chapter,
        )
    with uow2._session_factory() as session:
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == p_fail.id)
            .values(input_sha256=legacy_p_sha, summary_json=legacy_p_sum)
        )
        session.execute(
            update(IllustrationScopeRow)
            .where(IllustrationScopeRow.id == ch_pend.id)
            .values(input_sha256=legacy_ch1_sha)
        )
        session.commit()

    # Retry the active generation: succeeds and keeps request, prompt_en, and character_descriptions consistent!
    fail_sec1_prompt = False
    await svc2.retry(bid2, expected_revision=rev2.revision, expected_generation_id=gen_r_id)
    await _drain(uow2, bid2, ref2, ch2)
    retried_view = svc2.get(bid2, section_id="sec-1")
    assert retried_view.state == "ready"
    assert retried_view.selected_chapter is not None
    retried_moment = retried_view.selected_chapter.moments[0]
    assert "Subject 1 (woman, adult): No hat." in retried_moment.prompt_en
    assert retried_moment.character_descriptions[0].description_en == "No hat."

    # Starting a new generation afterwards misses the legacy retried CHAPTER cache and produces a clean MR9A plan!
    v_clean = await svc2.prepare(
        bid2, expected_revision=rev2.revision, expected_generation_id=gen_r_id,
        section_id="sec-1", force_new_generation=True,
    )
    assert v_clean.active_generation_id is not None and v_clean.active_generation_id != gen_r_id
    await _drain(uow2, bid2, ref2, ch2)
    clean_view = svc2.get(bid2, section_id="sec-1")
    assert clean_view.state == "ready"
    assert clean_view.selected_chapter is not None
    assert "No hat" not in clean_view.selected_chapter.moments[0].prompt_en
    assert "wool trousers" in clean_view.selected_chapter.moments[0].prompt_en
    assert "Fresh temple scar" in clean_view.selected_chapter.moments[0].prompt_en


@pytest.mark.parametrize("saved_pre_mr9b_extract", [False, True], ids=["new_extract", "saved_extract"])
async def test_mr9b_age_change_and_time_jump_chains_end_to_end(
    tmp_path: Path, saved_pre_mr9b_extract: bool,
) -> None:
    """MR 9B E2E: verify infant -> child (0 facts) -> age unspecified AND infant -> confirmed time jump ->
    age unspecified across BOTH new MR-9B EXTRACT and persisted pre-MR9B EXTRACT, checking facts, cards,
    and final prompt_en (plus adult preservation across time jump and warm reuse)."""
    from linguary.domain.illustration_appearance import (
        LEGACY_HUMAN_FORM_KEY,
        build_form_key,
    )
    from linguary.domain.illustrations import IllustrationRegistryKind

    sec0_text = "Baby Leo lay wrapped in a wool blanket while Baby Sam slept nearby, Mara stood tall, and Ivo had a broad nose."
    sec1_text = "Nearly ten years had passed since that night. Leo, a thin boy, stepped beside Mara and Ivo, a stern man, while Sam wore a dark wool cloak."
    sec2_text = "Leo adjusted his round taped glasses while Sam, Mara, and Ivo walked through the archway."

    sections = (
        DocumentSection(
            id="sec-0", document_id="book-mr9b-e2e", title="Ch 1", order=0, source_resource_path="Text/ch0.xhtml",
            blocks=(DocumentBlock(id="s0-b0", section_id="sec-0", type=BlockType.PARAGRAPH, order=0, text=sec0_text, source_reference=SourceReference("Text/ch0.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED),),
        ),
        DocumentSection(
            id="sec-1", document_id="book-mr9b-e2e", title="Ch 2", order=1, source_resource_path="Text/ch1.xhtml",
            blocks=(DocumentBlock(id="s1-b0", section_id="sec-1", type=BlockType.PARAGRAPH, order=0, text=sec1_text, source_reference=SourceReference("Text/ch1.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED),),
        ),
        DocumentSection(
            id="sec-2", document_id="book-mr9b-e2e", title="Ch 3", order=2, source_resource_path="Text/ch2.xhtml",
            blocks=(DocumentBlock(id="s2-b0", section_id="sec-2", type=BlockType.PARAGRAPH, order=0, text=sec2_text, source_reference=SourceReference("Text/ch2.xhtml", "p[0]"), support_status=SupportStatus.SUPPORTED),),
        ),
    )

    db = tmp_path / "mr9b_e2e.db"
    apply_migrations(db)
    uow = SqlAlchemyUnitOfWork.for_engine(create_database_engine(db))
    book_id = "book-mr9b-e2e"
    source_sha = "8" * 64
    conditions_id = "88888888-8888-4888-8888-888888888888"
    doc = CanonicalDocument(id=book_id, metadata=BookMetadata(title="Age Chains"), source_language="en", target_language="ru", sections=sections)
    app_settings = AppSettings(
        llm=LLMSettings(provider="openai_compatible", base_url="https://api.openai.com/v1", model="gpt-5-mini", api_key="k", staged_analysis=True),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    epub_f = tmp_path / "book.epub"
    epub_f.write_bytes(b"fake-epub")
    book = BookRecord(id=book_id, metadata=doc.metadata, source_language="en", target_language="ru", status=BookStatus.GLOSSARY_REVIEW, source_epub_path=str(epub_f), created_at=datetime(2026, 12, 29, tzinfo=UTC))
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = source_sha
    prompts_version = int(cond_payload["versions"]["prompts"])
    ctx_builder = ContextBuilder(content_plan_profile="content-plan-v3", name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND), reader_level="b1")
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])
    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(BookConditions(id=conditions_id, book_id=book_id, revision=1, payload=cond_payload, created_at=datetime(2026, 12, 29, tzinfo=UTC)))
        for sec in sections:
            b = sec.blocks[0]
            narr = NarrativeAnalysisResponse(
                translation_instructions="Стиль.", chapter_summary=sec.title,
                scenes=(QuotedSceneResponse(start_block_id=b.id, end_block_id=b.id, summary=f"Сцена {sec.order}", location="Дом", participants=("Leo", "Sam", "Mara", "Ivo")),),
            )
            enc = encode_pass(narr)
            enc["input_suggestions"] = []
            enc["input_context"] = {"schema_version": 1, "sequential_analysis": False, "parallel_batch": False, "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [], "prompts_version": prompts_version}
            in_sha = ctx_builder.narrative_input_sha256(doc, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag)
            tx.analyses.save_pass(AnalysisPassResult(id=f"pass-{sec.id}", book_id=book_id, section_id=sec.id, pass_kind=AnalysisPassKind.NARRATIVE, scope_key="", input_sha256=in_sha, output_sha256=canonical_sha(enc), conditions_id=conditions_id, attempt_id=None, payload=enc))

    llm_calls: dict[LLMResponseKind, int] = {}

    def _ev(blk: Mapping[str, Any], excerpt: str) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, 1)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        llm_calls[req.kind] = llm_calls.get(req.kind, 0) + 1
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "s0-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-leo-0", "Leo", "person", None, _ev(blk, "Leo"), IllustrationFormEvidenceDTO("human", "baby", "infant", _ev(blk, "Baby Leo"))),
                            IllustrationMentionV2DTO("m-sam-0", "Sam", "person", None, _ev(blk, "Sam"), IllustrationFormEvidenceDTO("human", "baby", "infant", _ev(blk, "Baby Sam"))),
                            IllustrationMentionV2DTO("m-mara-0", "Mara", "person", None, _ev(blk, "Mara"), IllustrationFormEvidenceDTO("human", "woman", "adult", _ev(blk, "Mara stood tall"))),
                            # Ivo: deferred age reveal (age_band=None in Ch.1, then adult in Ch.2) -> must create ONLY 1 card!
                            IllustrationMentionV2DTO("m-ivo-0", "Ivo", "person", None, _ev(blk, "Ivo"), IllustrationFormEvidenceDTO("human", "person", None, _ev(blk, "Ivo"))),
                        ])
                        facts.extend([
                            IllustrationFactV2DTO("f-leo-blanket", "m-leo-0", "permanent", "Одеяло", "Wrapped in wool blanket", ("upper", "lower"), "set", _ev(blk, "wrapped in a wool blanket")),
                            IllustrationFactV2DTO("f-sam-blanket", "m-sam-0", "permanent", "Одеяло", "Tiny swaddled infant", ("silhouette",), "set", _ev(blk, "Baby Sam slept")),
                            IllustrationFactV2DTO("f-ivo-nose", "m-ivo-0", "permanent", "Широкий нос", "Broad nose", ("face",), "set", _ev(blk, "broad nose")),
                        ])
                    elif bid == "s1-b0":
                        # Leo: explicit child with 0 facts!
                        # Sam: on new_extract, SINGLE realistic post-jump mention with f-sam-cloak attached directly to it!
                        # Mara: on new_extract, even if LLM mistakenly emits time jump for adult, adult card survives!
                        mentions.append(IllustrationMentionV2DTO("m-leo-1", "Leo", "person", None, _ev(blk, "Leo"), IllustrationFormEvidenceDTO("human", "boy", "child", _ev(blk, "a thin boy"))))
                        mentions.append(IllustrationMentionV2DTO(
                            "m-mara-1", "Mara", "person", None, _ev(blk, "Mara"),
                            IllustrationFormEvidenceDTO(None, "time jump", None, _ev(blk, "Nearly ten years had passed"))
                            if not saved_pre_mr9b_extract
                            else IllustrationFormEvidenceDTO("human", "woman", None, _ev(blk, "Mara")),
                        ))
                        mentions.append(IllustrationMentionV2DTO("m-ivo-1", "Ivo", "person", None, _ev(blk, "Ivo"), IllustrationFormEvidenceDTO("human", "man", "adult", _ev(blk, "a stern man"))))
                        mentions.append(IllustrationMentionV2DTO(
                            "m-sam-1", "Sam", "person", None, _ev(blk, "Sam"),
                            IllustrationFormEvidenceDTO(None, "time jump", None, _ev(blk, "Nearly ten years had passed"))
                            if not saved_pre_mr9b_extract
                            else IllustrationFormEvidenceDTO("human", "person", None, _ev(blk, "Sam wore")),
                        ))
                        facts.append(IllustrationFactV2DTO("f-sam-cloak", "m-sam-1", "permanent", "Тёмный плащ", "Dark wool cloak", ("upper",), "set", _ev(blk, "dark wool cloak")))
                    elif bid == "s2-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-leo-2", "Leo", "person", None, _ev(blk, "Leo"), IllustrationFormEvidenceDTO("human", "boy", None, _ev(blk, "Leo"))),
                            IllustrationMentionV2DTO("m-sam-2", "Sam", "person", None, _ev(blk, "Sam"), IllustrationFormEvidenceDTO("human", "person", None, _ev(blk, "Sam"))),
                            IllustrationMentionV2DTO("m-mara-2", "Mara", "person", None, _ev(blk, "Mara"), IllustrationFormEvidenceDTO("human", "woman", None, _ev(blk, "Mara"))),
                            IllustrationMentionV2DTO("m-ivo-2", "Ivo", "person", None, _ev(blk, "Ivo"), IllustrationFormEvidenceDTO("human", "man", None, _ev(blk, "Ivo"))),
                        ])
                        facts.append(IllustrationFactV2DTO("f-leo-glasses", "m-leo-2", "permanent", "Очки", "Round taped glasses", ("accessory",), "set", _ev(blk, "round taped glasses")))
            return IllustrationExtractV2Response(mentions=tuple(mentions), facts=tuple(facts), covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True)
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(p["pair_id"], "same_entity" if p["left"]["name"] == p["right"]["name"] else "different", ())
                for p in data["pairs"]
            ))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            def _age_parts(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                age = card.get("age_band")
                sil = "Compact infant frame" if age == "infant" else ("Slender boy frame" if age == "child" else ("Tall upright woman" if card.get("form_class_en") == "woman" else "Stout build"))
                parts: list[IllustrationVisualPartDTO] = [
                    IllustrationVisualPartDTO(("silhouette",), sil, "design_assumption", (), "Силуэт"),
                ]
                for f in card.get("facts", ()):
                    if f.get("operation") == "set" and f.get("description_en") and "silhouette" not in f["slots"]:
                        parts.append(IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None))
                    elif f.get("operation") == "set" and f.get("description_en") and "silhouette" in f["slots"]:
                        parts[0] = IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
                return tuple(parts)
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], _age_parts(c)) for c in data["cards"]
                ))
            return IllustrationDesignV2Response(data["form_key"], _age_parts(data))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Кадр", event_ru="Сцена.", significance_ru="Ключевой кадр", event_kind="action",
                    action=_ev(blk, str(blk["text"])),
                    participants=(_ev(blk, "Leo"), _ev(blk, "Sam"), _ev(blk, "Mara"), _ev(blk, "Ivo")),
                    location_names=(), insert_after_block_id=str(blk["block_id"]),
                ),),
                zero_reason_ru=None, covered_source_unit_ids=(str(blk["source_unit_id"]),), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Кадр"),))
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return IllustrationPromptV2Response("Subject 1, Subject 2, Subject 3, and Subject 4 appear together", "Balanced", "Stone hall", "Medium shot", "Crisp ink", caption_en="Four figures gather in the hall")

    source = IllustrationSource(language_detector=Py3LangidDetector(), source_digest_fn=lambda _p: source_sha)
    runtime = _LoggedStubRuntime(uow, _handler, debug_payloads=False)

    async def _noop_sleep(_: float) -> None:
        return None

    ch_svc = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep)
    ref_svc = IllustrationReference(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    coord = IllustrationCoordinator(uow, source=source, plan_reference_scopes=ref_svc.plan_scopes, plan_chapter_scopes=ch_svc.plan_chapter_scopes)
    svc = IllustrationService(uow, provider_ready_fn=runtime.is_provider_ready, default_model_fn=runtime.default_model, source_snapshot_fn=source.snapshot, reconcile_in_tx_fn=coord.reconcile_in_transaction)
    rev = svc.save_settings(book_id, expected_revision=0, settings=IllustrationSettings(enabled=True, max_per_chapter=1, model_reference="gpt-5-mini", model_prompts="gpt-5-mini"))
    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None

    if saved_pre_mr9b_extract:
        with uow.read_transaction() as tx:
            ext_tasks = [t for t in tx.tasks.list_for_book(book_id) if t.status is TaskStatus.PENDING]
        for t in ext_tasks:
            await ref_svc.run_task(t)
        with uow.read_transaction() as tx:
            ext_scopes = tx.illustrations.list_scopes(gen1_id, stage=IllustrationScopeStage.EXTRACT)
        with uow.transaction() as tx:
            from linguary.application.illustrations import revoke_active_in_transaction
            from linguary.domain.illustrations import IllustrationScopeSpec
            snap = source.snapshot(tx, book_id)
            assert snap.source_sha256 is not None and snap.manifest is not None and snap.manifest_sha256 is not None
            revoke_active_in_transaction(tx, book_id, reason_code="seed_legacy")
            gen_leg, _ = tx.illustrations.create_or_get_generation(book_id, settings_id=rev.id, request_key="req-legacy-extract", source_sha256=snap.source_sha256, source_authority=snap.source_authority or {}, requested_sections=snap.content_section_ids)
            gen_leg = tx.illustrations.seal_manifest(book_id, gen_leg.id, manifest=snap.manifest, manifest_sha256=snap.manifest_sha256)
            legacy_specs = []
            for s in ext_scopes:
                pay = thaw(s.payload)
                for m in pay["mentions"]:
                    if "form" in m and m["form"]["family"] == "human":
                        m["form"]["form_key"] = LEGACY_HUMAN_FORM_KEY
                for f in pay["facts"]:
                    if f.get("form_key") is not None:
                        f["form_key"] = LEGACY_HUMAN_FORM_KEY
                    f.pop("extract_rules_version", None)
                leg_sum = {k: v for k, v in thaw(s.summary).items() if k not in {"extract_rules_version", "form_key_rules_version", "instructions_sha256"}}
                legacy_specs.append(IllustrationScopeSpec(stage=IllustrationScopeStage.EXTRACT, scope_key=s.scope_key, input_sha256="2" * 64, section_id=s.section_id, summary=leg_sum, state=IllustrationScopeState.ACCEPTED, payload=pay, output_sha256=canonical_sha(pay)))
            tx.illustrations.upsert_scopes(gen_leg.id, legacy_specs)
            ref_svc._advance_reference_pipeline(tx, gen_leg, rev, snap, id_factory=lambda: str(uuid4()))
            gen1_id = gen_leg.id

    await _drain(uow, book_id, ref_svc, ch_svc)

    assert svc.get(book_id).state == "ready"
    fk_infant = build_form_key("human", "baby", "infant")
    fk_child = build_form_key("human", "boy", "child")
    fk_adult = build_form_key("human", "woman", "adult")

    with uow.read_transaction() as tx:
        entities = {i.raw_payload()["canonical_name"]: i.raw_payload() for i in tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.ENTITY)[0]}
        cards_by_ent: dict[str, list[dict[str, Any]]] = {}
        for ci in tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN)[0]:
            cards_by_ent.setdefault(ci.entity_id or "", []).append(ci.raw_payload())
        facts_by_desc = {i.raw_payload()["description_en"]: i.raw_payload() for i in tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.FACT)[0]}

        leo_id, sam_id, mara_id, ivo_id = (
            entities["Leo"]["entity_id"], entities["Sam"]["entity_id"], entities["Mara"]["entity_id"], entities["Ivo"]["entity_id"],
        )
        # Leo: 2 distinct cards under the SAME entity_id (infant + child), NO 3rd card for Ch.3 age=None!
        assert {c["form_key"] for c in cards_by_ent[leo_id]} == {fk_infant, fk_child}
        assert facts_by_desc["Wrapped in wool blanket"]["form_key"] == fk_infant
        assert facts_by_desc["Round taped glasses"]["form_key"] == fk_child
        # Sam: ONLY 1 card (infant) — no guessed post-jump card! On new_extract single jump mention, cloak is untagged (None).
        assert [c["form_key"] for c in cards_by_ent[sam_id]] == [fk_infant]
        assert facts_by_desc["Dark wool cloak"]["form_key"] == (LEGACY_HUMAN_FORM_KEY if saved_pre_mr9b_extract else None)
        # Mara (adult): 1 adult card preserved across the 10-year jump (even when LLM emits time jump on adult)!
        assert [c["form_key"] for c in cards_by_ent[mara_id]] == [fk_adult]
        # Ivo (deferred age reveal None -> adult -> None): ONLY 1 card (keeps Ch.1 Broad nose fact)!
        assert [c["form_key"] for c in cards_by_ent[ivo_id]] == [LEGACY_HUMAN_FORM_KEY]
        assert facts_by_desc["Broad nose"]["form_key"] == LEGACY_HUMAN_FORM_KEY

    ch0 = svc.get(book_id, section_id="sec-0").selected_chapter
    ch1 = svc.get(book_id, section_id="sec-1").selected_chapter
    ch2 = svc.get(book_id, section_id="sec-2").selected_chapter
    assert ch0 is not None and ch1 is not None and ch2 is not None
    p0, p1, p2 = ch0.moments[0].prompt_en, ch1.moments[0].prompt_en, ch2.moments[0].prompt_en

    # Ch 1 (before jump): Leo & Sam use infant cards/facts; Mara uses adult card; Ivo has Broad nose.
    assert "Compact infant frame, Wrapped in wool blanket" in p0
    assert "Tiny swaddled infant" in p0
    assert "Tall upright woman" in p0 and "Broad nose" in p0

    # Ch 2 (after 10-year jump):
    # - Leo (explicit child, 0 facts!): uses Slender boy frame (NO infant frame/blanket, NO appearance_unresolved!)
    # - Sam (single post-jump mention with attached Dark wool cloak): uses ONLY Dark wool cloak (NO Tiny swaddled infant!)
    # - Mara (adult): still uses Tall upright woman! Ivo (deferred adult): keeps Broad nose!
    assert "Slender boy frame" in p1 and "Wrapped in wool blanket" not in p1 and "Compact infant frame" not in p1
    assert "Dark wool cloak" in p1 and "Tiny swaddled infant" not in p1
    assert "Tall upright woman" in p1 and "Broad nose" in p1

    # Ch 3 (age unspecified for all four):
    # - Leo preserves Slender boy frame + gains Round taped glasses (NO infant!)
    # - Sam STILL keeps Dark wool cloak (NO infant!)
    # - Mara preserves Tall upright woman & Ivo preserves Broad nose!
    assert "Slender boy frame, Round taped glasses" in p2 and "Wrapped in wool blanket" not in p2 and "Compact infant frame" not in p2
    assert "Dark wool cloak" in p2 and "Tiny swaddled infant" not in p2
    assert "Tall upright woman" in p2 and "Broad nose" in p2

    # Warm consecutive generation on new_extract reuses EXTRACT, DESIGN, and CHAPTER with 0 extra LLM calls!
    if not saved_pre_mr9b_extract:
        calls_before_warm = dict(llm_calls)
        v2 = await svc.prepare(book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True)
        assert v2.active_generation_id is not None and v2.active_generation_id != gen1_id
        await _drain(uow, book_id, ref_svc, ch_svc)
        assert svc.get(book_id).state == "ready"
        assert llm_calls == calls_before_warm

    # Verify Sam's persisted post-jump forms & infant card resolve to empty (would trigger appearance_unresolved)
    # whenever no post-jump facts exist — never carrying over the infant card!
    from linguary.domain.illustration_appearance import (
        CharacterCard,
        FormEvidence,
        VisualPart,
        resolve_character_appearance,
    )
    from linguary.domain.illustrations import format_position_key

    sam_forms = [
        FormEvidence(f["form_key"], f["family"], f["age_band"], f["known_at_position_key"], form_class_en=f.get("form_class_en"))
        for f in entities["Sam"]["forms"]
    ]
    sam_cards = [
        CharacterCard(
            FormEvidence(c["form_key"], c["family"], c["age_band"], c["design_cutoff_position_key"], form_class_en=c.get("form_class_en")),
            tuple(VisualPart(tuple(p["slots"]), p["description_en"], p["origin"], tuple(p["fact_ids"]), p["assumption_ru"]) for p in c["parts"]),
        )
        for c in cards_by_ent[sam_id]
    ]
    resolved_empty = resolve_character_appearance(sam_forms, sam_cards, (), event_position=format_position_key(1, 0, len(sec1_text)))
    assert resolved_empty.parts == () and resolved_empty.visual_anchor_en == ""


async def test_mr25_e2e_anchor_hint_aggregation_and_nonhuman_form_consolidation_without_extract_reset(
    tmp_path: Path,
) -> None:
    """MR 2.5 E2E: Mr Dursley anchor aggregates Uncle Vernon hint for ALIAS, You-Know-Who/Uncle Vernon have 0 dup pairs,
    tabby cat + cat consolidate to 1 nonhuman DESIGN card keeping tabby markings in prompt, and warm Gen 2 reuses EXTRACT."""
    from linguary.domain.glossary import ConceptType, TermConcept, TermStatus, TermVariant
    from linguary.domain.illustration_appearance import FORM_KEY_RULES_VERSION, build_form_key
    from linguary.domain.illustrations import IllustrationRegistryKind

    assert FORM_KEY_RULES_VERSION == 2
    sec0_text = (
        "Mr Dursley spotted a tabby cat with square markings around its eyes while worrying about You-Know-Who. "
        "Later Mr Dursley saw the cat leap down and become Professor McGonagall."
    )
    sec1_text = (
        "Uncle Vernon shouted at the kitchen table about You-Know-Who while Uncle Vernon gripped his cup."
    )
    alias_pairs_wire: list[dict[str, Any]] = []
    design_forms_seen: list[tuple[str, str | None]] = []
    extract_calls = 0


    def _ev(blk: Mapping[str, Any], excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, occ)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        nonlocal extract_calls
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            extract_calls += 1
            mentions_out: list[IllustrationMentionV2DTO] = []
            facts_out: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "sec0-b0":
                        mentions_out.extend([
                            IllustrationMentionV2DTO("m-mr1", "Mr Dursley", "person", None, _ev(blk, "Mr Dursley", 1),
                                                     IllustrationFormEvidenceDTO("human", "man", "adult", _ev(blk, "Mr Dursley", 1))),
                            IllustrationMentionV2DTO("m-mr2", "Mr Dursley", "person", "Uncle Vernon", _ev(blk, "Mr Dursley", 2), None),
                            IllustrationMentionV2DTO("m-ykw1", "You-Know-Who", "person", None, _ev(blk, "You-Know-Who", 1), None),
                            IllustrationMentionV2DTO("m-tabby", "tabby cat", "person", None, _ev(blk, "tabby cat", 1),
                                                     IllustrationFormEvidenceDTO("nonhuman", "tabby cat", None, _ev(blk, "a tabby cat", 1))),
                            IllustrationMentionV2DTO("m-cat", "the cat", "person", None, _ev(blk, "the cat", 1),
                                                     IllustrationFormEvidenceDTO("nonhuman", "cat", None, _ev(blk, "the cat", 1))),
                            IllustrationMentionV2DTO("m-mcg", "Professor McGonagall", "person", None, _ev(blk, "Professor McGonagall", 1),
                                                     IllustrationFormEvidenceDTO("human", "woman", "adult", _ev(blk, "Professor McGonagall", 1))),
                        ])
                        facts_out.extend([
                            IllustrationFactV2DTO("f-mr", "m-mr1", "permanent", "Пышные усы", "Large bushy moustache", ("hair",), "set", _ev(blk, "Mr Dursley", 1)),
                            IllustrationFactV2DTO("f-tabby", "m-tabby", "permanent", "Квадратные отметины вокруг глаз", "Square markings around eyes", ("mark",), "set", _ev(blk, "square markings around its eyes", 1)),
                        ])
                    elif bid == "sec1-b0":
                        mentions_out.extend([
                            IllustrationMentionV2DTO("m-uv1", "Uncle Vernon", "person", None, _ev(blk, "Uncle Vernon", 1), None),
                            IllustrationMentionV2DTO("m-uv2", "Uncle Vernon", "person", None, _ev(blk, "Uncle Vernon", 2), None),
                            IllustrationMentionV2DTO("m-ykw2", "You-Know-Who", "person", None, _ev(blk, "You-Know-Who", 1), None),
                        ])
            return IllustrationExtractV2Response(
                mentions=tuple(mentions_out), facts=tuple(facts_out),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            decisions = []
            for p in data["pairs"]:
                alias_pairs_wire.append(p)
                names = {p["left"]["name"], p["right"]["name"]}
                if names in ({"Mr Dursley", "Uncle Vernon"}, {"tabby cat", "the cat"}, {"the cat", "Professor McGonagall"}, {"tabby cat", "Professor McGonagall"}):
                    verdict = "same_entity"
                else:
                    verdict = "different"
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], verdict, ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            def _mr25_parts(card: dict[str, Any]) -> tuple[IllustrationVisualPartDTO, ...]:
                design_forms_seen.append((card["form_key"], card.get("form_class_en")))
                parts = [
                    IllustrationVisualPartDTO(tuple(f["slots"]), f["description_en"], "source_fact", (f["fact_id"],), None)
                    for f in card.get("facts", ()) if f.get("operation") == "set" and f.get("description_en")
                ]
                if not any("silhouette" in p.slots for p in parts):
                    parts.append(IllustrationVisualPartDTO(("silhouette",), "Alert lean silhouette", "design_assumption", (), "Силуэт"))
                return tuple(parts)
            if "cards" in data:
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(c["card_id"], c["form_key"], _mr25_parts(c)) for c in data["cards"]
                ))
            return IllustrationDesignV2Response(data["form_key"], _mr25_parts(data))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            if blk["block_id"] == "sec0-b0":
                return IllustrationCandidatesV2Response(
                    scene_id=data["scene_id"],
                    events=(IllustrationCandidateEventV2DTO(
                        event_id="ev-cat", title_ru="Кошка на улице", event_ru="Кошка прыгает с ограды.",
                        significance_ru="Превращение", event_kind="action",
                        action=_ev(blk, "the cat leap down"),
                        participants=(_ev(blk, "the cat"),),
                        location_names=(), insert_after_block_id=blk["block_id"],
                    ),),
                    zero_reason_ru=None,
                    covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
                )
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=(), zero_reason_ru="Тихо.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cands = data["candidates"]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(c["candidate_id"] for c in cands[:1]),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(c["candidate_id"], "Важный кадр.") for c in cands[:1]),
                rejected_reasons_ru=(), zero_reason_ru=None,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_PROMPT:
            return IllustrationPromptV2Response(
                action_en="Subject 1 leaps down onto the pavement.",
                staging_en="Single figure mid-leap.",
                setting_en="Quiet brick street.",
                camera_en="Medium shot.",
                lighting_en="Soft ink crosshatching.",
                caption_en="A tabby cat leaps down",
            )
        raise AssertionError(req.kind)

    _e, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler, sec0_text=sec0_text, sec1_text=sec1_text,
        sec0_participants=("Mr Dursley", "Professor McGonagall"),
        sec1_participants=("Uncle Vernon",),
        sec0_summary="Mr Dursley sees a tabby cat turn into Professor McGonagall.",
        sec1_summary="Uncle Vernon shouts about You-Know-Who.",
    )
    with uow.transaction() as tx:
        for cid, src, ru, ctype in (
            ("c-mr", "Mr Dursley", "Мистер Дурсль", ConceptType.PERSON),
            ("c-mcg", "Professor McGonagall", "Профессор Макгонагалл", ConceptType.PERSON),
            ("c-ykw", "You-Know-Who", "Сам-Знаешь-Кто", ConceptType.FICTIONAL_CONCEPT),
        ):
            tx.glossary.save(TermConcept(
                id=cid, book_id=book_id, type=ctype, canonical_source_text=src,
                status=TermStatus.APPROVED, variants=(TermVariant(cid, "ru", ru, status=TermStatus.APPROVED),),
            ))

    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)

    view_ch0 = svc.get(book_id, section_id="sec-0")
    assert view_ch0.state == "ready"
    assert view_ch0.selected_chapter is not None and len(view_ch0.selected_chapter.moments) == 1

    # 1. Zero duplicate ALIAS pairs for Mr Dursley, Uncle Vernon, You-Know-Who;
    #    Mr Dursley anchor received aggregated alias_of_hint="Uncle Vernon" in ALIAS wire payload!
    assert not any(p["left"]["name"] == p["right"]["name"] in {"Mr Dursley", "Uncle Vernon", "You-Know-Who"} for p in alias_pairs_wire)
    mr_uv_pairs = [p for p in alias_pairs_wire if {p["left"]["name"], p["right"]["name"]} == {"Mr Dursley", "Uncle Vernon"}]
    assert len(mr_uv_pairs) == 1
    mr_side = mr_uv_pairs[0]["left"] if mr_uv_pairs[0]["left"]["name"] == "Mr Dursley" else mr_uv_pairs[0]["right"]
    assert mr_side.get("alias_of_hint") == "Uncle Vernon"

    # 2. McGonagall consolidated tabby cat + cat into 1 nonhuman card (2 cards total with woman, NOT 3!),
    #    and prompt at "the cat" preserves "(tabby cat)" + "Square markings around eyes"!
    fk_cat = build_form_key("nonhuman", "cat", None)
    fk_woman = build_form_key("human", "woman", "adult")
    with uow.read_transaction() as tx:
        ents, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.ENTITY)
        by_name = {item.raw_payload()["canonical_name"]: item.raw_payload() for item in ents}
        assert by_name["Mr Dursley"]["mention_count"] == 4  # 2 Mr Dursley + 2 Uncle Vernon
        assert by_name["You-Know-Who"]["mention_count"] == 2
        mcg_id = by_name["Professor McGonagall"]["entity_id"]
        mcg_cards, _ = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN, entity_id=mcg_id)
        assert {c.raw_payload()["form_key"] for c in mcg_cards} == {fk_cat, fk_woman}
        cat_card = next(c.raw_payload() for c in mcg_cards if c.raw_payload()["form_key"] == fk_cat)
        assert cat_card["form_class_en"] == "tabby cat"
    prompt_en = view_ch0.selected_chapter.moments[0].prompt_en
    assert "Subject 1 (tabby cat):" in prompt_en and "Square markings around eyes" in prompt_en

    # 3. Warm Gen 2 reuses EXTRACT with 0 new EXTRACT calls!
    extract_before = extract_calls
    v2 = await svc.prepare(book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True)
    assert v2.active_generation_id is not None and v2.active_generation_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert extract_calls == extract_before


async def test_mr3_batch_design_e2e_split_retry_partial_cache_and_chapter_prompts(tmp_path: Path) -> None:
    """MR 3 E2E: batch DESIGN (v3) -> cross-card name leak -> SPLIT to single leaves (v2) -> retry -> seal -> CHAPTER/PROMPT -> warm reuse (0 DESIGN calls)."""
    from linguary.domain.illustrations import IllustrationRegistryKind

    sec0_text = "Clara, a tall woman, greeted Marcus, a short man, in the hall."
    sec1_text = "Clara and Marcus crossed the courtyard together."
    design_calls: list[tuple[int, int]] = []
    fail_marcus_once = {"flag": True}


    def _ev(blk: Mapping[str, Any], excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, occ)

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "sec0-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-c0", "Clara", "person", None, _ev(blk, "Clara"),
                                                     IllustrationFormEvidenceDTO("human", "woman", "adult", _ev(blk, "a tall woman"))),
                            IllustrationMentionV2DTO("m-m0", "Marcus", "person", None, _ev(blk, "Marcus"),
                                                     IllustrationFormEvidenceDTO("human", "man", "adult", _ev(blk, "a short man"))),
                        ])
                    else:
                        mentions.extend([
                            IllustrationMentionV2DTO("m-c1", "Clara", "person", None, _ev(blk, "Clara"), None),
                            IllustrationMentionV2DTO("m-m1", "Marcus", "person", None, _ev(blk, "Marcus"), None),
                        ])
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=(),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            return IllustrationAliasResponse(decisions=tuple(
                IllustrationAliasDecisionDTO(p["pair_id"], "same_entity" if p["left"]["name"] == p["right"]["name"] else "different", ())
                for p in data["pairs"]
            ))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            if "cards" in data:
                design_calls.append((req.contract_version, len(data["cards"])))
                # Leak Clara's name into Marcus's card -> rejected across repairs -> SPLIT into single v2 leaves!
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(
                        c["card_id"], c["form_key"],
                        (IllustrationVisualPartDTO(
                            ("silhouette",),
                            "Standing beside Clara" if c["form_class_en"] == "man" else "Tall upright woman",
                            "design_assumption", (), "Силуэт",
                        ),),
                    )
                    for c in data["cards"]
                ))
            design_calls.append((req.contract_version, 1))
            if data["form_class_en"] == "man" and fail_marcus_once["flag"]:
                return IllustrationDesignV2Response(
                    data["form_key"],
                    (IllustrationVisualPartDTO(("upper",), "Invented jacket", "design_assumption", (), "Куртка"),),
                )
            desc = "Tall upright woman" if data["form_class_en"] == "woman" else "Compact sturdy man"
            return IllustrationDesignV2Response(
                data["form_key"],
                (IllustrationVisualPartDTO(("silhouette",), desc, "design_assumption", (), "Силуэт"),),
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            blk = data["blocks"][0]
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"],
                events=(IllustrationCandidateEventV2DTO(
                    event_id=f"ev-{blk['block_id']}", title_ru="Встреча", event_ru="Клара и Маркус рядом.",
                    significance_ru="Ключевая сцена", event_kind="action",
                    action=_ev(blk, str(blk["text"])),
                    participants=(_ev(blk, "Clara"), _ev(blk, "Marcus")),
                    location_names=(), insert_after_block_id=str(blk["block_id"]),
                ),),
                zero_reason_ru=None, covered_source_unit_ids=(str(blk["source_unit_id"]),), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            cid = data["candidates"][0]["candidate_id"]
            return IllustrationSelectionResponse(selected_candidate_ids=(cid,), selection_reasons_ru=(IllustrationSelectionReasonDTO(cid, "Кадр"),))
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        return IllustrationPromptV2Response(
            "Subject 1 greets Subject 2 in the hall", "Side by side", "Stone hall",
            "Medium shot", "Soft ink light", caption_en="Two figures meet in the hall",
        )

    _e, uow, _src, _rt, ref, ch, _coord, svc, book_id, rev = _setup_two_chapter_app(
        tmp_path, _handler,
        policy=IllustrationPolicy(max_repair_turns=1, max_calls_per_scope_activation=2),
        sec0_text=sec0_text, sec1_text=sec1_text,
        sec0_participants=("Clara", "Marcus"), sec1_participants=("Clara", "Marcus"),
    )

    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen1_id = v1.active_generation_id
    assert gen1_id is not None
    await _drain(uow, book_id, ref, ch)

    # Batch split into 2 singletons: Clara accepted, Marcus failed -> generation FAILED and retryable!
    failed_view = svc.get(book_id)
    assert failed_view.state == "failed" and "retry" in failed_view.allowed_actions
    assert (3, 2) in design_calls and (2, 1) in design_calls

    fail_marcus_once["flag"] = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen1_id)
    await _drain(uow, book_id, ref, ch)

    ready_view = svc.get(book_id, section_id="sec-0")
    assert ready_view.state == "ready"
    assert ready_view.selected_chapter is not None and ready_view.selected_chapter.state == "ready"
    prompt_en = ready_view.selected_chapter.moments[0].prompt_en
    assert "Tall upright woman" in prompt_en and "Compact sturdy man" in prompt_en

    with uow.read_transaction() as tx:
        gen1 = tx.illustrations.get_generation(book_id, gen1_id)
        assert gen1 is not None and gen1.registry_sha256 is not None
        cards1, total1 = tx.illustrations.query_registry_items(gen1_id, kind=IllustrationRegistryKind.DESIGN)
        assert total1 == 2 and all(c.raw_payload()["schema_version"] == 2 for c in cards1)

    # Warm Gen 2 reuses both accepted cards with 0 new DESIGN calls and produces identical registry_sha256!
    calls_before_gen2 = len(design_calls)
    v2 = await svc.prepare(book_id, expected_revision=rev.revision, expected_generation_id=gen1_id, force_new_generation=True)
    gen2_id = v2.active_generation_id
    assert gen2_id is not None and gen2_id != gen1_id
    await _drain(uow, book_id, ref, ch)
    assert svc.get(book_id).state == "ready"
    assert len(design_calls) == calls_before_gen2
    with uow.read_transaction() as tx:
        gen2 = tx.illustrations.get_generation(book_id, gen2_id)
        assert gen2 is not None and gen2.registry_sha256 == gen1.registry_sha256


async def test_mr1_to_mr4_combined_end_to_end_scenario(tmp_path: Path) -> None:
    """PLAN Scenario 1 (MR 1-4): 2-chapter book (long 60-block ch0 + short 6-block ch1) with 10-year jump,
    tabby cat -> cat -> Professor McGonagall, one-off tiny old man, brown owl in monochrome_ink,
    batch DESIGN v3 -> SPLIT -> retry, max_per_chapter=5, unified effective_min_block_gap,
    source_variant='uk', caption_name, lead-in insert_after shift, and legacy from_payload() == 3."""
    assert IllustrationSettings.from_payload({"enabled": False}).max_per_chapter == 3

    tmp_path.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "mr1_4.db"
    apply_migrations(db)
    engine = create_database_engine(db)
    uow = SqlAlchemyUnitOfWork.for_engine(engine)
    Diagnostics(uow, policy=DiagnosticsPolicy())

    book_id = "book-mr1-4"
    sec0_special = {
        0: "A tabby cat sat stiffly on the brick wall as a brown owl swooped overhead.",
        3: "The cat sprang down and became Professor McGonagall, a stern woman in a wool cloak.",
        6: "A tiny old man in a violet cloak bowed politely on the quiet lane.",
        15: "Baby Leo slept with black hair and a lightning scar on his forehead.",
        25: "Professor McGonagall paused beside the iron street lamp.",
        35: "The brown owl perched quietly above the garden gate.",
        45: "Professor McGonagall stood beneath the tall arch and whispered:",
        46: "'Wait until dawn,' she said softly.",
        47: "Professor McGonagall turned swiftly toward the shadow.",
        55: "Leo stirred softly in the quiet lane.",
    }
    sec0_blocks = tuple(
        DocumentBlock(
            id=f"sec0-b{i}",
            section_id="sec-0",
            type=BlockType.PARAGRAPH,
            order=i,
            text=sec0_special.get(i, f"Calm narration paragraph {i} along the quiet stone lane."),
            source_reference=SourceReference("Text/ch1.xhtml", f"p[{i}]"),
            support_status=SupportStatus.SUPPORTED,
        )
        for i in range(60)
    )
    sec1_texts = (
        "Ten years later, Leo stood in the doorway as a boy with a thick fringe.",
        "Leo studied the sealed letter by the window.",
        "The boy walked quietly down the narrow hall.",
        "Professor McGonagall greeted Leo near the stairs.",
        "Leo stepped out onto the stone porch.",
        "Professor McGonagall watched Leo cross the yard.",
    )
    sec1_blocks = tuple(
        DocumentBlock(
            id=f"sec1-b{i}",
            section_id="sec-1",
            type=BlockType.PARAGRAPH,
            order=i,
            text=txt,
            source_reference=SourceReference("Text/ch2.xhtml", f"p[{i}]"),
            support_status=SupportStatus.SUPPORTED,
        )
        for i, txt in enumerate(sec1_texts)
    )
    doc = CanonicalDocument(
        id=book_id,
        metadata=BookMetadata(title="Combined MR1-4 Novel"),
        source_language="en",
        target_language="ru",
        sections=(
            DocumentSection("sec-0", book_id, "Chapter 1", 0, "Text/ch1.xhtml", sec0_blocks),
            DocumentSection("sec-1", book_id, "Chapter 2", 1, "Text/ch2.xhtml", sec1_blocks),
        ),
    )
    epub_file = tmp_path / "mr1_4.epub"
    epub_file.write_bytes(b"fake-mr1-4-epub")
    book = BookRecord(
        id=book_id,
        metadata=doc.metadata,
        source_language="en",
        target_language="ru",
        status=BookStatus.GLOSSARY_REVIEW,
        source_epub_path=str(epub_file),
        created_at=datetime(2026, 12, 29, tzinfo=UTC),
    )
    app_settings = AppSettings(
        llm=LLMSettings(
            provider="openai_compatible", base_url="https://api.openai.com/v1",
            model="gpt-5-mini", api_key="test-key", max_output_tokens=16384, staged_analysis=True,
        ),
        checks=CheckSettings(sequential_analysis=False),
        reading=ReadingSettings(reader_level="b1", name_translation_strategy="sound"),
        storage=StorageSettings(data_root=str(tmp_path / "data")),
    )
    conditions_id = str(uuid4())
    cond_payload = conditions_payload(book, app_settings, revision=1, profile="content-plan-v3")
    cond_payload["source_sha256"] = "a" * 64
    cond_payload["pronunciation_help_enabled"] = True
    cond_payload["pronunciation_variant"] = "uk"
    cond_payload["pronunciation_versions"] = {"selection_policy": 1, "form_rules": 1, "source": "en_UK"}
    ctx_builder = ContextBuilder(
        content_plan_profile="content-plan-v3",
        name_translation_policy=NameTranslationPolicy(version=1, strategy=NameTranslationStrategy.SOUND),
        reader_level="b1",
    )
    model_deps = _pass_model_dependencies(cond_payload)
    max_frag = narrative_max_fragment_blocks_for(cond_payload["llm_parameters"])
    prompts_ver = int(cond_payload["versions"]["prompts"])

    with uow.transaction() as tx:
        tx.books.add(book)
        tx.documents.save(doc)
        tx.work.add_conditions(BookConditions(conditions_id, book_id, 1, cond_payload, datetime(2026, 12, 29, tzinfo=UTC)))
        sec0_scene_parts = (
            ("tabby cat", "Professor McGonagall", "brown owl", "tiny old man"),
            ("Leo",),
            ("Professor McGonagall",),
            ("brown owl",),
            ("Professor McGonagall",),
            ("Leo",),
        )
        narr0 = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй стиль.",
            chapter_summary="A quiet night unfolds across the stone lane.",
            scenes=tuple(
                QuotedSceneResponse(
                    start_block_id=f"sec0-b{s * 10}", end_block_id=f"sec0-b{s * 10 + 9}",
                    summary=f"Сцена {s}", location="Переулок",
                    participants=sec0_scene_parts[s],
                )
                for s in range(6)
            ),
        )
        narr1 = NarrativeAnalysisResponse(
            translation_instructions="Сохраняй стиль.",
            chapter_summary="Ten years later Leo wakes in the doorway.",
            scenes=(
                QuotedSceneResponse(
                    start_block_id="sec1-b0", end_block_id="sec1-b2",
                    summary="Сцена 0 гл. 2", location="Дом", participants=("Leo",),
                ),
                QuotedSceneResponse(
                    start_block_id="sec1-b3", end_block_id="sec1-b5",
                    summary="Сцена 1 гл. 2", location="Двор", participants=("Professor McGonagall", "Leo"),
                ),
            ),
        )
        for sec, narr in ((doc.ordered_sections[0], narr0), (doc.ordered_sections[1], narr1)):
            enc = encode_pass(narr)
            enc["input_suggestions"] = []
            enc["input_context"] = {
                "schema_version": 1, "sequential_analysis": False, "parallel_batch": False,
                "seed_active": False, "user_decisions": [], "nonbinding_suggestions": [],
                "prompts_version": prompts_ver,
            }
            in_sha = ctx_builder.narrative_input_sha256(
                doc, sec, (), (), (), model_dependencies=model_deps, max_fragment_blocks=max_frag,
            )
            tx.analyses.save_pass(
                AnalysisPassResult(
                    id=f"pass-{sec.id}",
                    book_id=book_id,
                    section_id=sec.id,
                    pass_kind=AnalysisPassKind.NARRATIVE,
                    scope_key="",
                    input_sha256=in_sha,
                    output_sha256=canonical_sha(enc),
                    conditions_id=conditions_id,
                    attempt_id=None,
                    payload=enc,
                )
            )

    design_calls: list[tuple[int, int]] = []
    prompt_inputs_seen: list[dict[str, Any]] = []
    fail_single_design_once = {"flag": True}

    from linguary.application.illustration_validation import monochrome_fact_description
    from linguary.domain.illustrations import IllustrationRegistryKind

    def _ev(blk: Mapping[str, Any], excerpt: str, occ: int = 1) -> TextEvidenceDTO:
        return TextEvidenceDTO(str(blk["block_id"]), str(blk["text"]), excerpt, occ)

    def _fact(fid: str, mid: str, slot: Any, desc_en: str, blk: Mapping[str, Any], excerpt: str) -> IllustrationFactV2DTO:
        return IllustrationFactV2DTO(fid, mid, "permanent", "Черта", desc_en, (slot,), "set", _ev(blk, excerpt))

    def _handler(req: LLMRequest[Any], _n: int) -> Any:
        data = json.loads(req.input_text)
        if req.kind is LLMResponseKind.ILLUSTRATION_EXTRACT:
            mentions: list[IllustrationMentionV2DTO] = []
            facts: list[IllustrationFactV2DTO] = []
            for u in data["units"]:
                for blk in u["blocks"]:
                    bid = str(blk["block_id"])
                    if bid == "sec0-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-tcat", "tabby cat", "person", None, _ev(blk, "tabby cat"),
                                                     IllustrationFormEvidenceDTO("nonhuman", "tabby cat", None, _ev(blk, "tabby cat"))),
                            IllustrationMentionV2DTO("m-owl0", "brown owl", "person", None, _ev(blk, "brown owl"),
                                                     IllustrationFormEvidenceDTO("nonhuman", "brown owl", None, _ev(blk, "brown owl"))),
                        ])
                        facts.append(_fact("f-owl0", "m-owl0", "surface", "Speckled brown feathers", blk, "brown owl"))
                    elif bid == "sec0-b3":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-cat", "cat", "person", "tabby cat", _ev(blk, "cat"),
                                                     IllustrationFormEvidenceDTO("nonhuman", "cat", None, _ev(blk, "cat"))),
                            IllustrationMentionV2DTO("m-mc0", "Professor McGonagall", "person", "cat", _ev(blk, "Professor McGonagall"),
                                                     IllustrationFormEvidenceDTO("human", "woman", "adult", _ev(blk, "a stern woman"))),
                        ])
                        facts.append(_fact("f-mc-cloak", "m-mc0", "upper", "Dark wool cloak", blk, "wool cloak"))
                    elif bid == "sec0-b6":
                        mentions.append(
                            IllustrationMentionV2DTO("m-old", "tiny old man", "person", None, _ev(blk, "tiny old man"),
                                                     IllustrationFormEvidenceDTO("human", "old man", "adult", _ev(blk, "tiny old man")))
                        )
                        facts.extend([
                            _fact("f-old-st", "m-old", "silhouette", "Tiny stature", blk, "tiny old man"),
                            _fact("f-old-cl", "m-old", "upper", "Dark heavy cloak", blk, "violet cloak"),
                        ])
                    elif bid == "sec0-b15":
                        mentions.append(
                            IllustrationMentionV2DTO("m-leo0", "Leo", "person", None, _ev(blk, "Leo"),
                                                     IllustrationFormEvidenceDTO("human", "baby", "infant", _ev(blk, "Baby Leo")))
                        )
                        facts.extend([
                            _fact("f-leo-hair", "m-leo0", "hair", "Black hair", blk, "black hair"),
                            _fact("f-leo-scar", "m-leo0", "mark", "Lightning scar on forehead", blk, "lightning scar"),
                        ])
                    elif bid == "sec0-b25":
                        mentions.append(IllustrationMentionV2DTO("m-mc25", "Professor McGonagall", "person", None, _ev(blk, "Professor McGonagall"), None))
                    elif bid == "sec0-b35":
                        mentions.append(IllustrationMentionV2DTO("m-owl35", "brown owl", "person", None, _ev(blk, "brown owl"), None))
                    elif bid == "sec0-b45":
                        mentions.append(IllustrationMentionV2DTO("m-mc45", "Professor McGonagall", "person", None, _ev(blk, "Professor McGonagall"), None))
                    elif bid == "sec0-b47":
                        mentions.append(IllustrationMentionV2DTO("m-mc47", "Professor McGonagall", "person", None, _ev(blk, "Professor McGonagall"), None))
                    elif bid == "sec0-b55":
                        mentions.append(IllustrationMentionV2DTO("m-leo55", "Leo", "person", None, _ev(blk, "Leo"), None))
                    elif bid == "sec1-b0":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-jump", "Leo", "person", None, _ev(blk, "Leo"),
                                                     IllustrationFormEvidenceDTO(None, "time jump", None, _ev(blk, "Ten years later"))),
                            IllustrationMentionV2DTO("m-leo1", "Leo", "person", None, _ev(blk, "Leo"),
                                                     IllustrationFormEvidenceDTO("human", "boy", "child", _ev(blk, "a boy"))),
                        ])
                        facts.append(_fact("f-leo-fringe", "m-leo1", "hair", "Thick fringe", blk, "thick fringe"))
                    elif bid == "sec1-b2":
                        mentions.append(IllustrationMentionV2DTO("m-boy", "The boy", "person", "Leo", _ev(blk, "The boy"), None))
                    elif bid == "sec1-b3":
                        mentions.extend([
                            IllustrationMentionV2DTO("m-mc-s1", "Professor McGonagall", "person", None, _ev(blk, "Professor McGonagall"), None),
                            IllustrationMentionV2DTO("m-leo-s1", "Leo", "person", None, _ev(blk, "Leo"), None),
                        ])
            return IllustrationExtractV2Response(
                mentions=tuple(mentions), facts=tuple(facts),
                covered_source_unit_ids=tuple(u["source_unit_id"] for u in data["units"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_ALIAS:
            mc_names = {"tabby cat", "cat", "Professor McGonagall"}
            leo_names = {"Leo", "The boy"}
            decisions = []
            for p in data["pairs"]:
                ln, rn = p["left"]["name"], p["right"]["name"]
                same = (ln == rn) or ({ln, rn} <= mc_names) or ({ln, rn} <= leo_names)
                decisions.append(IllustrationAliasDecisionDTO(p["pair_id"], "same_entity" if same else "different", ()))
            return IllustrationAliasResponse(decisions=tuple(decisions))
        if req.kind is LLMResponseKind.ILLUSTRATION_DESIGN:
            if "cards" in data:
                design_calls.append((req.contract_version, len(data["cards"])))
                # Force batch rejection via cross-card name leak -> triggers SPLIT down to single v2 leaves!
                return IllustrationDesignBatchV2Response(tuple(
                    IllustrationDesignBatchItemDTO(
                        c["card_id"], c["form_key"],
                        (IllustrationVisualPartDTO(("silhouette",), "Standing beside Leo", "design_assumption", (), "Силуэт"),),
                    )
                    for c in data["cards"]
                ))
            design_calls.append((req.contract_version, 1))
            if data["form_class_en"] == "boy" and fail_single_design_once["flag"]:
                return IllustrationDesignV2Response(
                    data["form_key"],
                    (IllustrationVisualPartDTO(("upper",), "Invented coat", "design_assumption", (), "Пальто"),),
                )
            parts: list[IllustrationVisualPartDTO] = []
            used_slots: set[str] = set()
            for f in data.get("facts", ()):
                f_slots = tuple(f["slots"])
                if used_slots.intersection(f_slots):
                    continue
                used_slots.update(f_slots)
                parts.append(
                    IllustrationVisualPartDTO(
                        f_slots, monochrome_fact_description(str(f["description_en"])), "source_fact", (str(f["fact_id"]),), None,
                    )
                )
            if "silhouette" not in used_slots:
                parts.append(
                    IllustrationVisualPartDTO(
                        ("silhouette",), f"Clean {data['family']} silhouette", "design_assumption", (), "Силуэт",
                    )
                )
            return IllustrationDesignV2Response(data["form_key"], tuple(parts))
        if req.kind is LLMResponseKind.ILLUSTRATION_CANDIDATES:
            events: list[IllustrationCandidateEventV2DTO] = []
            specs = {
                "sec0-b0": ("A tabby cat sat stiffly", ("tabby cat", "brown owl")),
                "sec0-b6": ("A tiny old man in a violet cloak bowed", ("tiny old man",)),
                "sec0-b25": ("Professor McGonagall paused beside the iron street lamp", ("Professor McGonagall",)),
                "sec0-b35": ("The brown owl perched quietly", ("brown owl",)),
                "sec0-b45": ("Professor McGonagall stood beneath the tall arch", ("Professor McGonagall",)),
                "sec0-b47": ("Professor McGonagall turned swiftly", ("Professor McGonagall",)),
                "sec0-b55": ("Leo stirred softly", ("Leo",)),
                "sec1-b0": ("Leo stood in the doorway", ("Leo",)),
                "sec1-b2": ("The boy walked quietly", ("The boy",)),
                "sec1-b3": ("Professor McGonagall greeted Leo", ("Professor McGonagall", "Leo")),
            }
            for blk in data["blocks"]:
                bid = str(blk["block_id"])
                if bid in specs:
                    act, parts = specs[bid]
                    events.append(IllustrationCandidateEventV2DTO(
                        event_id=f"ev-{bid}", title_ru=f"Событие {bid}", event_ru=f"Действие в {bid}.",
                        significance_ru=f"Значимость {bid}", event_kind=f"kind-{bid}",
                        action=_ev(blk, act), participants=tuple(_ev(blk, p) for p in parts),
                        location_names=(), insert_after_block_id=bid,
                    ))
            return IllustrationCandidatesV2Response(
                scene_id=data["scene_id"], events=tuple(events),
                zero_reason_ru=None if events else "Тихо.",
                covered_source_unit_ids=tuple(b["source_unit_id"] for b in data["blocks"]), complete=True,
            )
        if req.kind is LLMResponseKind.ILLUSTRATION_SELECTION:
            # Prefer picking b6 (old man), b35 (owl), b45 (lead-in), b47 (too close to b45 -> gap 3 drops it!), b0, b25, b55
            chosen = [c["candidate_id"] for c in data["candidates"][: data["group_cap"]]]
            return IllustrationSelectionResponse(
                selected_candidate_ids=tuple(chosen),
                selection_reasons_ru=tuple(IllustrationSelectionReasonDTO(cid, "Ключевой кадр") for cid in chosen),
            )
        assert req.kind is LLMResponseKind.ILLUSTRATION_PROMPT
        prompt_inputs_seen.append(data)
        subjects = " and ".join(data["participants"].keys())
        return IllustrationPromptV2Response(
            f"{subjects} appear in the quiet stone lane", "Clear foreground and background",
            "Stone lane with iron lamps", "Medium shot", "Soft moonlight",
            caption_en="Characters meet along the stone lane",
        )

    from linguary.application.retry_policy import RetryPolicy

    source = IllustrationSource(language_detector=Py3LangidDetector(), source_digest_fn=lambda _: "a" * 64)
    runtime = _LoggedStubRuntime(uow, _handler)
    async def _noop_sleep(_: float) -> None:
        return None
    policy = IllustrationPolicy(max_repair_turns=0, max_calls_per_scope_activation=1)
    ch = IllustrationChapter(uow, source=source, runtime=runtime, sleep_fn=_noop_sleep, retry_policy=RetryPolicy(max_attempts=1))
    ref = IllustrationReference(
        uow, source=source, runtime=runtime, sleep_fn=_noop_sleep,
        retry_policy=RetryPolicy(max_attempts=1), plan_chapter_scopes=ch.plan_chapter_scopes,
    )
    coord = IllustrationCoordinator(
        uow, source=source, plan_reference_scopes=ref.plan_scopes, plan_chapter_scopes=ch.plan_chapter_scopes,
    )
    svc = IllustrationService(
        uow,
        provider_ready_fn=runtime.is_provider_ready,
        default_model_fn=runtime.default_model,
        source_snapshot_fn=source.snapshot,
        reconcile_in_tx_fn=coord.reconcile_in_transaction,
    )

    rev = svc.save_settings(
        book_id,
        expected_revision=0,
        settings=IllustrationSettings(
            enabled=True, max_per_chapter=5, style="monochrome_ink",
            model_reference="gpt-5-mini", model_prompts="gpt-5-mini", policy=policy,
        ),
    )
    v1 = await svc.prepare(book_id, expected_revision=rev.revision)
    gen_id = v1.active_generation_id
    assert gen_id is not None
    await _drain(uow, book_id, ref, ch)

    # (a) Batch DESIGN v3 split into v2 singletons without deadlock; failed singleton is retryable!
    assert any(ver == 3 and cnt >= 2 for ver, cnt in design_calls)
    assert any(ver == 2 and cnt == 1 for ver, cnt in design_calls)
    failed_view = svc.get(book_id)
    assert failed_view.state == "failed" and "retry" in failed_view.allowed_actions

    fail_single_design_once["flag"] = False
    await svc.retry(book_id, expected_revision=rev.revision, expected_generation_id=gen_id)
    await _drain(uow, book_id, ref, ch)

    ready_view0 = svc.get(book_id, section_id="sec-0")
    ready_view1 = svc.get(book_id, section_id="sec-1")
    assert ready_view0.state == "ready"
    assert ready_view0.selected_chapter is not None and ready_view1.selected_chapter is not None
    ch0_moments = ready_view0.selected_chapter.moments
    ch1_moments = ready_view1.selected_chapter.moments

    # (a) Sealed DESIGN RegistryItems all use standard schema_version=2, and tabby cat + cat consolidated to 1 nonhuman form!
    with uow.read_transaction() as tx:
        cards, total_cards = tx.illustrations.query_registry_items(gen_id, kind=IllustrationRegistryKind.DESIGN)
        assert total_cards >= 2 and all(c.raw_payload()["schema_version"] == 2 for c in cards)
        mc_nonhuman_cards = [c for c in cards if c.raw_payload().get("family") == "nonhuman" and "cat" in str(c.raw_payload().get("form_class_en", ""))]
        assert len(mc_nonhuman_cards) == 1

    # (b) One-off tiny old man has `(old man, adult)`, brown owl passes monochrome_ink (`(owl)`, no "brown"),
    #     Leo after 10-year jump keeps Lightning scar AND merges Black hair + Thick fringe!
    old_man_m = next(m for m in ch0_moments if "old man" in m.prompt_en)
    assert "(old man, adult): Tiny stature, Dark heavy cloak." in old_man_m.prompt_en
    owl_m = next(m for m in ch0_moments if "(owl)" in m.prompt_en)
    assert "Speckled feathers" in owl_m.prompt_en and "brown" not in owl_m.prompt_en.casefold()
    leo_at_jump = next(m for m in ch1_moments if m.insert_after_block_id == "sec1-b0")
    assert "(human, child)" in leo_at_jump.prompt_en
    assert "Black hair" in leo_at_jump.prompt_en and "Lightning scar" in leo_at_jump.prompt_en
    leo_after_jump = next(m for m in ch1_moments if m.insert_after_block_id == "sec1-b2")
    assert "Lightning scar" in leo_after_jump.prompt_en
    assert "Black hair" in leo_after_jump.prompt_en and "Thick fringe" in leo_after_jump.prompt_en

    # (c) Long ch0 selects 5 moments with unified effective_min_block_gap(60, 5)==3 (sec0-b45 shifted to sec0-b46);
    #     short ch1 (6 blocks, 2 scenes) caps at <= 2 moments; PROMPT received source_variant="uk" & caption_name!
    assert len(ch0_moments) == 5
    ch0_orders = [int(m.insert_after_block_id.split("-b", 1)[1]) for m in ch0_moments]
    assert all(ch0_orders[i + 1] - ch0_orders[i] >= 3 for i in range(len(ch0_orders) - 1))
    assert "sec0-b46" in [m.insert_after_block_id for m in ch0_moments]
    assert len(ch1_moments) == 2
    assert all(p.get("source_variant") == "uk" for p in prompt_inputs_seen)
    # In sec1-b2 ("The boy"), source_name is "The boy" while caption_name resolves to "Leo"!
    boy_prompt = next(p for p in prompt_inputs_seen if "The boy walked quietly" in p["action_evidence"][0])
    assert boy_prompt["participants"]["Subject 1"]["source_name"] == "The boy"
    assert boy_prompt["participants"]["Subject 1"]["caption_name"] == "Leo"





